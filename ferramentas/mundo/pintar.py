"""Pinta um bloco do mapa (CH x CH px) a S px por unidade de mundo, com margem, usando a biblioteca.
Tudo que é por pixel vem de campos globais e ruído periódico; todo objeto tem semente própria.
Por isso blocos vizinhos encaixam sem emenda.
uso: python3 pintar.py ci cj [ci cj ...]"""
import sys, math, pickle, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import SAIDA, BLOCOS  # noqa: E402
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import skia
from core import C, mix, INK, SHD, paint as skpaint
import veg, relief, build, arch
import rot as rotlib
import city as citylib
import fey
import avalon
import aethra

WD = str(SAIDA)
WW = 2048
S = 8
CH = 1024
PAD = 176
N = CH + 2 * PAD
F = dict(np.load(f'{WD}/fields.npz'))
OFF = int(F.pop('OFF', 0))                     # índice do campo = coordenada de mundo + OFF (expandir.py)
WE = next(iter(F.values())).shape[0]
NZ = dict(np.load(f'{WD}/noise.npz'))
OBJ = pickle.load(open(f'{WD}/objects.pkl', 'rb'))
OBJ.sort(key=lambda o: (o.get('flat', False) is False, o['y']))
BB = np.array([o['bb'] for o in OBJ], np.float32)


def sm(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def H(name):
    return C(name) if isinstance(name, str) else name


class Chunk:
    def __init__(self, ci, cj):
        self.ci, self.cj = ci, cj
        self.gx0 = ci * CH - PAD; self.gy0 = cj * CH - PAD           # pixel global do canto do quadro com margem
        jj, ii = np.mgrid[0:N, 0:N].astype(np.float32)
        self.wx = (self.gx0 + ii + .5) / S; self.wy = (self.gy0 + jj + .5) / S
        x0, y0 = self.gx0 / S, self.gy0 / S
        self.tx0, self.ty0 = int(math.floor(x0)) - 4, int(math.floor(y0)) - 4
        self.tn = int(N / S) + 9

    def f(self, name, order=1):
        """amostra um campo global no grid do quadro (recorta a janela antes para ser rápido)."""
        a = F[name]
        ty0, tx0 = self.ty0 + OFF, self.tx0 + OFF
        ys, xs = slice(max(0, ty0), min(WE, ty0 + self.tn)), slice(max(0, tx0), min(WE, tx0 + self.tn))
        win = a[ys, xs]
        yy = np.clip(self.wy - .5 + OFF, 0, WE - 1) - ys.start; xx = np.clip(self.wx - .5 + OFF, 0, WE - 1) - xs.start
        return ndi.map_coordinates(win, [yy, xx], order=order, mode='nearest').astype(np.float32)

    def nz(self, name):
        T = NZ[name]; per = float(NZ[name + '_per']); n = T.shape[0]
        u = (self.wx / per * n) % n; v = (self.wy / per * n) % n
        return ndi.map_coordinates(T, [v - .5, u - .5], order=1, mode='grid-wrap').astype(np.float32)

    def fib(self):
        T = NZ['fib']; n = T.shape[0]
        gx = (self.gx0 + np.arange(N)) % n; gy = (self.gy0 + np.arange(N)) % n
        return T[np.ix_(gy, gx)]


def hrand(ix, iy, salt):
    a = (np.asarray(ix, np.int64) * 73856093) ^ (np.asarray(iy, np.int64) * 19349663) ^ (np.int64(salt) * 83492791)
    a = (a ^ (a >> 13)) * 1274126177
    a = a ^ (a >> 16)
    return ((a & 0xFFFFFF).astype(np.float64)) / 0x1000000


def line_a(d_px, w):
    return np.clip(w / 2 - np.abs(d_px) + .5, 0, 1)


def to_surface(arr):
    a = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
    s = skia.Surface(N, N)
    s.getCanvas().drawImage(skia.Image.fromarray(np.ascontiguousarray(a), colorType=skia.kRGBA_8888_ColorType), 0, 0)
    return s


def from_surface(s):
    return s.toarray(colorType=skia.kRGBA_8888_ColorType)[..., :3].astype(np.float32) / 255


def paint_chunk(ci, cj, out=None, quiet=False):
    t0 = time.time()
    K = Chunk(ci, cj)
    coast = K.f('coast', 3); riv = K.f('riv', 3); dMain = K.f('dMain', 3)
    land = coast > 0
    anyland = (coast > -12).any()
    nL, nM, nS, nXS = K.nz('L'), K.nz('M'), K.nz('S'), K.nz('XS')
    # ================= TERRA =================
    if anyland:
        dec, pine, mtn = K.f('dec'), K.f('pine'), K.f('mtn')
        mo, farm, hgt, shade, cliff = K.f('mo'), K.f('farm'), K.f('hgt'), K.f('shade'), K.f('cliff')
        rot, rotv, ash = K.f('rot', 3), K.f('rotv'), K.f('ash')
        sick = np.maximum(sm(.12, .45, rot), sm(.25, .6, ash))
        base = mix(H('#ede3bf'), H('#d4d9a2'), sm(-.6, .9, nL * .8 + nM * .3)[..., None])
        dry = sm(.34, .13, mo + nM * .03)
        base = mix(base, H('#dcbf92'), (dry * .7)[..., None])
        lush = (1 - sm(1, 30, riv)) * .5 * (1 - dry * .5) * (1 - sm(.02, .2, K.f('rot')))
        base = mix(base, mix(H('#d4d9a2'), H('#6b986e'), .35), lush[..., None])
        # relevo pintado: sombreamento pela altura
        Hh = ndi.gaussian_filter(hgt, 12) + .007 * nM
        gy, gx = np.gradient(ndi.gaussian_filter(Hh, 4))
        k = 190.0; nx_, ny_ = -gx * k, -gy * k
        Lv = np.array([-.5, -.6, .62]); Lv /= np.linalg.norm(Lv)
        hs = (nx_ * Lv[0] + ny_ * Lv[1] + Lv[2]) / np.sqrt(nx_ * nx_ + ny_ * ny_ + 1) / Lv[2] - 1
        hs = np.tanh(hs * 1.3) * .5 + shade * .6
        warm, cool = H('#fff1cc'), H('#4b5370')
        col = base * (1 + hs[..., None] * .4)
        col = mix(col, mix(col, cool, .55), (np.clip(-hs, 0, 1) * 1.1)[..., None])
        col = mix(col, mix(col, warm, .5), (np.clip(hs, 0, 1) * .9)[..., None])
        # veladuras de aquarela
        for i, (nn, th, cc, a) in enumerate([(nL, .3, '#c9cf8e', .09), (K.nz('blot'), .2, '#e6d2a0', .08)]):
            m = sm(th - .06, th + .06, nn)
            e = np.clip(np.hypot(*np.gradient(ndi.gaussian_filter(m, 1.2))) * 14, 0, 1)
            tint = H(cc)
            col = mix(col, col * (tint / tint.max()) * 1.02, (m * a * 2.2)[..., None])
            col *= (1 - e * a * .3)[..., None]
        # campos de cultivo: chão mais claro e quente
        col = mix(col, mix(col, H('#e2db96'), .35), (sm(.05, .4, farm) * .5)[..., None])
        # rocha das cordilheiras
        rockM = sm(-5, 5, mtn + nM * 4)
        rk = mix(mix(H('#c4bba8'), H('#dcbf92'), .35) * 1.04, mix(H('#c4bba8'), H('#4b5370'), .22), (sm(-1, 1.2, nS) * .5)[..., None])
        strata = np.abs(np.sin(ndi.gaussian_filter(hgt, 8) * 55 + nL * 1.1))
        rk = rk * (1 - (1 - sm(0, .1, strata)) * .07)[..., None]
        rk = rk * (1 + hs[..., None] * .5)
        rk = mix(rk, mix(rk, cool, .45), np.clip(-hs, 0, 1)[..., None])
        col = mix(col, rk, (rockM * .88)[..., None])
        # chão de floresta (sub-bosque): as copas cobrem, o que aparece entre elas é sombra
        decF = sm(-1.2, 1.2, dec + nS * .5) * (1 - sick)
        col = mix(col, mix(H('#38584a'), H('#4b5370'), .2) * (.92 + .1 * sm(-1, 1, nXS))[..., None], (decF * .9)[..., None])
        pf = sm(-2, 1.5, pine + nS * .6) * (1 - sick)
        col = mix(col, mix(H('#2b4842'), H('#4b5370'), .25) * (.9 + .12 * sm(-1, 1, nS))[..., None], (pf * .92)[..., None])
        lum = (col @ np.array([.299, .587, .114], np.float32))[..., None]
        # terras arruinadas: cinza de cinzas, sem cor, rachado
        a_ = sm(.04, .55, ash + nM * .06)
        col = mix(col, mix(lum * np.array([.92, .89, .85], np.float32), H('#8d8780'), .6), (a_ * .92)[..., None])
        col = mix(col, H('#5e5853'), (sm(.45, 1, ash) * sm(-.2, 1, nS * .6 + nM * .4) * .45)[..., None])
        col = mix(col, H('#3a3430'), (sm(.75, 1, ash) * sm(.3, 1.2, nM) * .35)[..., None])
        crA = line_a((np.abs(nS * .7 + nXS * .3) - .02) * 70, 1.5) * sm(.3, .7, ash)
        col = mix(col, H('#3c3836'), (crA * .55)[..., None])
        # PODRIDÃO CARMESIM: borda de capim morrendo, faixa de ferrugem, carne viva no centro
        r_ = np.clip(rot + nS * .035, 0, 1)
        col = mix(col, mix(H('#c8a454'), H('#a8743a'), sm(-1, 1, nM)[..., None] * .6), (sm(.02, .18, r_) * .6)[..., None])
        rustc = mix(H('#b9542f'), H('#d0733c'), sm(-1, 1, nS)[..., None]) * (.92 + .1 * sm(-1, 1, nXS))[..., None]
        col = mix(col, rustc, (sm(.14, .4, r_) * .92)[..., None])
        flesh = mix(H('#7c1824'), H('#a12c2c'), sm(-.6, 1.2, nM)[..., None])
        col = mix(col, flesh, (sm(.4, .72, r_) * .95)[..., None])
        col = mix(col, H('#4a0c14'), (sm(.78, .99, r_) * sm(-.5, 1, nS) * .6)[..., None])
        # rachaduras que brilham (onde o ruído cruza o zero)
        fz = np.abs(nS * .7 + nM * .3)
        crack = line_a(fz * S * 4, 2.4) * sm(.35, .7, r_)
        gl = np.clip(ndi.gaussian_filter(crack, 5) * 2.2, 0, 1)
        col = mix(col, H('#ff6a48'), (gl * .65)[..., None])
        col = mix(col, H('#2a070c'), (crack * .9)[..., None])
        col = mix(col, H('#ffb070'), (line_a(fz * S * 4, .9) * sm(.45, .8, r_) * .95)[..., None])
        # poças de sangue
        pv2 = nM * .55 + nS * .45
        pool = np.clip((pv2 - .95) * S * 3 + .5, 0, 1) * sm(.5, .78, r_)
        col = mix(col, mix(H('#8c0f1c'), H('#c0242e'), sm(.8, 1.6, pv2)[..., None] * .6), pool[..., None])
        col = mix(col, H('#ffb0a0'), (pool * sm(1.1, 1.6, nXS) * .45)[..., None])
        col = mix(col, INK, (line_a((pv2 - .95) * S * 3, 1.7) * sm(.5, .78, r_) * .85)[..., None])
        # gavinhas: veios escuros que avançam além da frente, com brilho
        vv = sm(.3, .7, rotv) * land
        col = mix(col, H('#ff4a3a'), (np.clip(ndi.gaussian_filter(vv, 3.5) * 1.6, 0, 1) * .4)[..., None])
        col = mix(col, H('#4a0c14'), (vv * .92)[..., None])
        # brejo
        sw = sm(.84, .95, mo) * land * (1 - decF) * (1 - np.maximum(sm(.03, .2, rot), sm(.1, .4, ash)))
        col = mix(col, mix(H('#71907a'), H('#38584a'), .2), (sw * .6)[..., None])
        pv = nS * .85 + nM * .15
        pools = sm(.6, .9, sw) * np.clip((pv - 1.2) * S * 3 + .5, 0, 1)
        col = mix(col, mix(H('#7cb1bf'), H('#71907a'), .25), (pools * .95)[..., None])
        col = mix(col, INK, (line_a((pv - 1.2) * S * 3, 1.6) * sm(.6, .9, sw) * .8)[..., None])
        # praia
        beach = sm(1.8, .3, coast) * land * (1 - rockM)
        col = mix(col, H('#f1e7c4'), (beach * .85)[..., None])
        # chão calçado da cidade (urb=1) e calçamento quebrado da cidade velha (urb~.5)
        urb = K.f('urb')
        if urb.max() > .01:
            full = sm(.6, .9, urb)
            patchy = sm(-.1, .5, nS * .7 + nXS * .3)
            wgt = sm(.05, .3, urb) * (full + (1 - full) * patchy * .75)
            pave = mix(H('#ddd3b8'), H('#cbbd9e'), sm(-1, 1, nM * .6 + nS * .4)[..., None] * .35) * (1 + .025 * nXS)[..., None]
            col = mix(col, pave, wgt[..., None])
        else:
            urb = np.zeros((N, N), np.float32)
        fe_, fn_ = K.f('fey_e'), K.f('fey_n')
        if np.abs(fe_).max() > .01:   # Eldarya: o chão de cada corte toma a cor da sua estação
            E_, W_, N_, S_ = np.clip(fe_, 0, 1), np.clip(-fe_, 0, 1), np.clip(fn_, 0, 1), np.clip(-fn_, 0, 1)
            m4 = {'inv': W_ * N_, 'ver': E_ * N_, 'out': W_ * S_, 'pri': E_ * S_}
            snow = mix(H('#f3f6f9'), H('#d9e3ee'), sm(-1, 1, nM * .7 + nS * .3)[..., None] * .6)
            gold = mix(H('#e2cf74'), H('#cdb85a'), sm(-1, 1, nM)[..., None] * .5)
            spring = mix(H('#b6d98a'), H('#ecc3cf'), (sm(.6, 1.1, nXS + .4 * nS) * .7)[..., None])
            fall = mix(H('#d29a52'), H('#b8673a'), sm(-1, 1, nM * .6 + nS * .4)[..., None] * .7)
            for key, colr in (('inv', snow), ('ver', gold), ('pri', spring), ('out', fall)):
                col = mix(col, colr, (sm(.05, .6, m4[key]) * .78)[..., None])
        col *= (1 + .035 * nS)[..., None]
    else:
        col = np.zeros((N, N, 3), np.float32); hs = np.zeros((N, N), np.float32)
        dry = np.zeros((N, N), np.float32); rockM = dry; farm = dry; pf = dry; decF = dry; mtn = dry - 99; hgt = dry; urb = dry
    # ================= MAR =================
    wd = K.f('wd'); lake = K.f('lake'); reef = K.f('reef')
    dc = np.maximum(-coast, 0)
    dist = np.where(dc < 55, dc, np.maximum(dc, wd))          # distância dentro d'água (campo suave perto da costa)
    sea = mix(H('#a9d4cb'), H('#6fadbf'), sm(0, 7, dist)[..., None])
    sea = mix(sea, H('#4583ad'), sm(5, 26, dist + 3 * nL)[..., None])
    sea = mix(sea, H('#2e5d8f'), sm(22, 70, dist + 8 * nL)[..., None])
    sea = mix(sea, H('#284f80'), (sm(60, 130, dist) * .6)[..., None])
    sea = mix(sea, mix(H('#5d9fb5'), H('#8cc4c4'), .4), (sm(.2, .6, lake) * (1 - sm(6, 30, dist)) * .7)[..., None])
    # aquarela: manchas largas e um leve acúmulo de pigmento na borda de cada mancha
    bl = sm(-.6, .6, nL * .7 + nM * .3)
    T_ = NZ['M']; n_ = T_.shape[0]; per_ = float(NZ['M_per'])
    streak = ndi.map_coordinates(T_, [(K.wy * 2.2 / per_ * n_) % n_, (K.wx * .22 / per_ * n_) % n_], order=1, mode='grid-wrap')
    deep_ = sm(6, 30, dist)
    sea *= (1 + (.09 * (bl - .5) + .035 * streak + .01 * nM) * (.4 + .6 * deep_))[..., None]
    sea = mix(sea, H('#5c97b8'), (sm(.9, 1.8, streak) * deep_ * .18)[..., None])
    rwS = K.f('rotw')
    sea = mix(sea, mix(H('#7a1626'), H('#a8303a'), sm(-1, 1, nM)[..., None] * .6) * (1 + .05 * nS)[..., None], (np.clip(rwS * 1.1, 0, 1) * .8)[..., None])
    sea = mix(sea, mix(H('#9fd2c8'), H('#eef6ea'), .3), (sm(.3, .7, reef) * sm(.2, .6, nXS) * .8)[..., None])
    col = np.where(land[..., None], col, sea) if anyland else sea
    # borda da costa sem serrilhado
    ca = np.clip(coast * S + .5, 0, 1)
    col = mix(sea, col, ca[..., None]) if anyland else col
    cpx = coast * S
    # linhas d'água: contornos desenhados à mão acompanhando a costa, cada vez mais finos e falhados
    dpx = dist * S
    for kx, (dd, w, a) in enumerate([(1.7, 2.2, .78), (3.7, 1.9, .6), (6.2, 1.7, .46), (9.2, 1.5, .34), (12.8, 1.35, .25), (17, 1.25, .17), (22, 1.15, .11)]):
        off = (dd + nM * .35 * (1 + kx * .4) + nS * .12) * S
        gap = 1 - (sm(.35, .75, K.nz('S') * .6 + nM * .4 + kx * .37 - 1.2 + kx * .12) if kx > 1 else 0)
        col = mix(col, H('#f2f8f1'), (line_a(dpx - off, w) * a * gap * (coast < 0) * (1 - sm(.1, .4, K.f('rotw'))))[..., None])
    col = mix(col, H('#f4f9f2'), (np.clip(1 - dpx / (1.0 * S), 0, 1) * .5 * (coast < 0))[..., None])
    surf = to_surface(col); cv = surf.getCanvas()
    cv.translate(-K.gx0, -K.gy0)            # a partir daqui o canvas fala em pixels globais
    if not quiet: print(f'  [{ci},{cj}] chão', round(time.time() - t0, 1))
    # ================= PINCELADAS =================
    if anyland:
        Hs = ndi.gaussian_filter(hgt, 14); gyH, gxH = np.gradient(Hs)
        flow = nL * 1.3
        cell = 10
        c0x, c0y = K.gx0 // cell, K.gy0 // cell
        IX, IY = np.meshgrid(np.arange(c0x, c0x + N // cell + 1), np.arange(c0y, c0y + N // cell + 1))
        IX, IY = IX.ravel(), IY.ravel()
        px = IX * cell + cell / 2 + (hrand(IX, IY, 1) - .5) * 10; py = IY * cell + cell / 2 + (hrand(IX, IY, 2) - .5) * 10
        lx = np.clip((px - K.gx0).astype(int), 0, N - 1); ly = np.clip((py - K.gy0).astype(int), 0, N - 1)
        okk = land[ly, lx] & (riv[ly, lx] > .5) & (pf[ly, lx] < .5) & (decF[ly, lx] < .5) & (dMain[ly, lx] > 1.3) & (urb[ly, lx] < .3)
        for k in np.nonzero(okk)[0]:
            x_, y_, i_, j_ = px[k], py[k], lx[k], ly[k]
            g = (gxH[j_, i_], gyH[j_, i_]); gl = math.hypot(*g)
            ang = (math.atan2(g[1], g[0]) + math.pi / 2) if gl > 2e-4 else flow[j_, i_]
            ang += (hrand(IX[k], IY[k], 3) - .5) * .5
            L_ = 18 + 26 * hrand(IX[k], IY[k], 4); w = 6 + 6 * hrand(IX[k], IY[k], 5)
            c = col[j_, i_] * (1 + (hrand(IX[k], IY[k], 6) - .5) * .06 + (.045 if hrand(IX[k], IY[k], 7) > .5 else -.045))
            dx, dy = math.cos(ang) * L_ / 2, math.sin(ang) * L_ / 2
            p = skia.Path(); p.moveTo(x_ - dx, y_ - dy); p.quadTo(x_ + (hrand(IX[k], IY[k], 8) - .5) * 6, y_ + (hrand(IX[k], IY[k], 9) - .5) * 6, x_ + dx, y_ + dy)
            pt = skpaint(np.clip(c, 0, 1), .14 + .16 * hrand(IX[k], IY[k], 10), stroke=w)
            pt.setStrokeCap(skia.Paint.kRound_Cap); cv.drawPath(p, pt)
        # hachuras nas encostas de rocha
        cell = 15
        c0x, c0y = K.gx0 // cell, K.gy0 // cell
        IX, IY = np.meshgrid(np.arange(c0x, c0x + N // cell + 1), np.arange(c0y, c0y + N // cell + 1)); IX, IY = IX.ravel(), IY.ravel()
        px = IX * cell + cell / 2 + (hrand(IX, IY, 21) - .5) * 14; py = IY * cell + cell / 2 + (hrand(IX, IY, 22) - .5) * 14
        lx = np.clip((px - K.gx0).astype(int), 0, N - 1); ly = np.clip((py - K.gy0).astype(int), 0, N - 1)
        for k in np.nonzero((rockM[ly, lx] > .35) & (hrand(IX, IY, 23) < .55))[0]:
            j_, i_ = ly[k], lx[k]
            g = np.array([gxH[j_, i_], gyH[j_, i_]]); gl = np.hypot(*g)
            if gl < 1e-4: continue
            d = -g / gl; shv = max(0., d[0] * .7 + d[1] * .7)
            if shv < .15 and hrand(IX[k], IY[k], 24) < .7: continue
            L_ = 5 + 12 * min(1, gl * 2500) * (.4 + shv)
            p = skia.Path(); p.moveTo(px[k], py[k]); p.lineTo(px[k] + d[0] * L_, py[k] + d[1] * L_)
            cv.drawPath(p, skpaint(mix(SHD, INK, .5), (.12 + .3 * shv) * rockM[j_, i_], stroke=1.2 + shv * .8))
        # terra seca: rachaduras curtas e pedrinhas
        cell = 22
        c0x, c0y = K.gx0 // cell, K.gy0 // cell
        IX, IY = np.meshgrid(np.arange(c0x, c0x + N // cell + 1), np.arange(c0y, c0y + N // cell + 1)); IX, IY = IX.ravel(), IY.ravel()
        px = IX * cell + cell * hrand(IX, IY, 31); py = IY * cell + cell * hrand(IX, IY, 32)
        lx = np.clip((px - K.gx0).astype(int), 0, N - 1); ly = np.clip((py - K.gy0).astype(int), 0, N - 1)
        for k in np.nonzero((dry[ly, lx] > .5) & land[ly, lx] & (riv[ly, lx] > 2) & (farm[ly, lx] < .2) & (hrand(IX, IY, 33) < .5 * dry[ly, lx]))[0]:
            a0 = hrand(IX[k], IY[k], 34) * 6.28; pts = [(px[k], py[k])]
            for s_ in range(3):
                a0 += (hrand(IX[k], IY[k], 35 + s_) - .5) * 1.6
                pts.append((pts[-1][0] + math.cos(a0) * 9, pts[-1][1] + math.sin(a0) * 9))
            p = skia.Path(); p.moveTo(*pts[0]); [p.lineTo(*q) for q in pts[1:]]
            cv.drawPath(p, skpaint(mix(H('#dcbf92'), INK, .55), .35 * dry[ly[k], lx[k]], stroke=1.3))
            if hrand(IX[k], IY[k], 40) < .3:
                r = 2 + 3 * hrand(IX[k], IY[k], 41); x_, y_ = pts[2]
                cv.drawOval(skia.Rect(x_ - r, y_ - r * .7, x_ + r, y_ + r * .7), skpaint(mix(H('#c4bba8'), H('#dcbf92'), .4), .9))
                cv.drawOval(skia.Rect(x_ - r, y_ - r * .7, x_ + r, y_ + r * .7), skpaint(mix(H('#dcbf92'), INK, .6), .7, stroke=1.1))
    # ================= OBJETOS =================
    wx0, wy0, wx1, wy1 = K.gx0 / S, K.gy0 / S, (K.gx0 + N) / S, (K.gy0 + N) / S
    sel = np.nonzero((BB[:, 2] > wx0) & (BB[:, 0] < wx1) & (BB[:, 3] > wy0) & (BB[:, 1] < wy1))[0]
    flat = [OBJ[i] for i in sel if OBJ[i].get('flat')]
    stand = [OBJ[i] for i in sel if not OBJ[i].get('flat')]
    for o in flat:
        if o['k'] == 'field':
            draw_field(cv, o)
    if not quiet: print(f'  [{ci},{cj}] pinceladas e campos', round(time.time() - t0, 1), 'objetos', len(sel))
    # ================= ÁGUA DOCE, ESTRADAS E NANQUIM (por pixel, por cima dos campos) =================
    col = from_surface(surf)
    if anyland:
        wNew, vNew, vOld = K.f('wNew', 1), K.f('vNew', 3), K.f('vOld', 3)
        rpx = riv * S
        wet = sm(2.6, 0, riv) * (riv > 0) * land
        col = mix(col, mix(col, mix(H('#6b986e'), H('#d4d9a2'), .4), .6), (wet * .55)[..., None])
        half = np.maximum(np.where(vNew < vOld, wNew + .6, 2.8), .8)
        depth = np.clip(-riv / half, 0, 1)
        wcol = mix(H('#7cb1bf'), mix(H('#6aaec0'), H('#33688f'), .45), depth[..., None])
        wcol *= (1 + .04 * nS + .012 * nXS)[..., None]
        streak = line_a((nS - .3) * 26, 1.4) * sm(.3, .7, depth)
        wcol = mix(wcol, H('#eef6ea'), (streak * .3)[..., None])
        rw_ = K.f('rotw')
        blood = mix(H('#b0232e'), H('#7a121e'), depth[..., None]) * (1 + .06 * nS + .03 * nXS)[..., None]
        blood = mix(blood, H('#e8857a'), (line_a((nS - .3) * 26, 1.3) * sm(.3, .7, depth) * .35)[..., None])
        wcol = mix(wcol, blood, (np.clip(rw_ * 1.3, 0, 1) * .9)[..., None])
        wa = np.clip(-rpx + .5, 0, 1) * (coast > -.5)
        col = mix(col, wcol, wa[..., None])
        inkw = np.clip(.9 + half * .75, 1.3, 3.3) * (1 + .22 * nS)
        rink = line_a(rpx + inkw * .1, inkw) * sm(-.2, .8, coast) * land
        # nanquim dos rios e da costa
        col = mix(col, INK, rink[..., None])
        cw = 4.0 * (1 + .3 * nS) + 2.5 * sm(.3, .8, cliff)
        cink = line_a(cpx - cw * .3, cw)
        col = mix(col, INK, cink[..., None])
        # falésias: faixa escura com hachura do lado da terra
        cl = sm(.35, .8, cliff) * line_a(cpx - 7, 12) * land
        col = mix(col, mix(col, H('#4b5370'), .5), (cl * .6)[..., None])
    # estradas e trilhas vetoriais numa camada à parte, apagadas onde há água
    m0 = sm(.15, .6, riv) * np.clip(coast * S, 0, 1)
    hide = K.f('oculta') if anyland else 0.
    for grp, mm in ((('trail',), m0 * (1 - sm(.3, .7, urb)) * (1 - hide)), (('road',), m0 * (1 - hide)), (('street',), m0)):
        roads = [o for o in flat if o['k'] in grp]
        if not (roads and anyland): continue
        ls = skia.Surface(N, N); lc = ls.getCanvas(); lc.clear(skia.Color4f(0, 0, 0, 0).toColor()); lc.translate(-K.gx0, -K.gy0)
        for o in sorted(roads, key=lambda o: o['k'] == 'road'):
            if o['k'] != 'street':
                draw_road(lc, o)
        st_items = []
        for o in roads:
            if o['k'] == 'street':
                pts = np.array(o['pts']) * S
                if o.get('worn'):
                    pts = pts + R(o).normal(0, 1.2, pts.shape)
                st_items.append((pts, o['w'] * S * (.75 if o.get('worn') else 1), o.get('style', 'pedra')))
        if st_items:
            citylib.streets(lc, st_items)
        la = ls.toarray(colorType=skia.kRGBA_8888_ColorType).astype(np.float32) / 255
        m = mm[..., None]
        col = col * (1 - la[..., 3:4] * m) + la[..., :3] * m
    surf = to_surface(col); cv = surf.getCanvas(); cv.translate(-K.gx0, -K.gy0)
    # ondas no mar: cristas curvas em pequenos grupos, só em água funda e aberta
    cell = 130
    c0x, c0y = K.gx0 // cell, K.gy0 // cell
    IX, IY = np.meshgrid(np.arange(c0x - 1, c0x + N // cell + 2), np.arange(c0y - 1, c0y + N // cell + 2)); IX, IY = IX.ravel(), IY.ravel()
    px = IX * cell + cell * hrand(IX, IY, 51); py = IY * cell + cell * hrand(IX, IY, 52)
    lx = np.clip((px - K.gx0).astype(int), 0, N - 1); ly = np.clip((py - K.gy0).astype(int), 0, N - 1)
    distP = dist[ly, lx]
    for k in np.nonzero((distP > 12) & (coast[ly, lx] < -6) & (lake[ly, lx] < .3) & (hrand(IX, IY, 53) < .5) & (K.f('rotw')[ly, lx] < .1))[0]:
        s0 = 18 + 14 * hrand(IX[k], IY[k], 54) * sm(12, 60, distP[k])
        n_ = 1 + int(hrand(IX[k], IY[k], 55) * 3)
        for j in range(n_):
            x_ = px[k] + j * s0 * 1.7 + (hrand(IX[k], IY[k], 60 + j) - .5) * s0 * .4; y_ = py[k] + (j % 2) * s0 * .55
            s_ = s0 * (1 - .18 * j)
            crest = skia.Path(); crest.moveTo(x_ - s_, y_)
            crest.quadTo(x_ - s_ * .35, y_ - s_ * .5, x_ + s_ * .12, y_ - s_ * .38)
            crest.quadTo(x_ + s_ * .42, y_ - s_ * .3, x_ + s_ * .28, y_ - s_ * .06)
            pt = skpaint(C('#1e3c66'), .62, stroke=max(1.4, s_ * .1)); pt.setStrokeCap(skia.Paint.kRound_Cap); cv.drawPath(crest, pt)
            hl = skia.Path(); hl.moveTo(x_ - s_ * .8, y_ - s_ * .12); hl.quadTo(x_ - s_ * .3, y_ - s_ * .5, x_ + s_ * .08, y_ - s_ * .45)
            pt2 = skpaint(C('#eef6f2'), .55, stroke=max(.9, s_ * .07)); pt2.setStrokeCap(skia.Paint.kRound_Cap); cv.drawPath(hl, pt2)
            tail = skia.Path(); tail.moveTo(x_ - s_ * 1.5, y_ + s_ * .22); tail.quadTo(x_ - s_ * .9, y_ - s_ * .05, x_ - s_ * .45, y_ + s_ * .12)
            cv.drawPath(tail, skpaint(C('#1e3c66'), .35, stroke=max(1., s_ * .08)))
    for o in flat:
        if o['k'] not in ('field', 'road', 'trail', 'street'):
            draw_obj(cv, o)
    # ================= OBJETOS EM PÉ, DE TRÁS PARA A FRENTE =================
    for o in stand:
        draw_obj(cv, o)
    if not quiet: print(f'  [{ci},{cj}] objetos', round(time.time() - t0, 1), len(stand))
    col = from_surface(surf)
    if anyland:
        hz = ndi.gaussian_filter(rot, 18)
        col = col * (1 + (np.array([1.06, .88, .86], np.float32) - 1) * sm(.04, .5, hz)[..., None])
        mo = K.f('morte')
        if mo.max() > .01:   # mana de morte: tira o verde e puxa para um cinza levemente lilás
            lum = (col @ np.array([.3, .55, .15], np.float32))[..., None]
            ash = lum * np.array([1.0, .97, 1.04], np.float32) * .96 + .03
            col = mix(col, ash, (mo * .62)[..., None])
    col = finish(K, col)
    img = (np.clip(col[PAD:PAD + CH, PAD:PAD + CH], 0, 1) * 255).astype(np.uint8)
    out = out or f'{BLOCOS}/c_{ci:02d}_{cj:02d}.png'
    Image.fromarray(img).save(out)
    if not quiet: print(f'  [{ci},{cj}] pronto', round(time.time() - t0, 1))
    return img


def finish(K, col):
    g = np.clip(.5 + (.55 * K.nz('XS') + .3 * K.nz('grain2') + .15 * K.nz('grain')) * .35, 0, 1)
    fib = K.fib()
    lum = col @ np.array([.299, .587, .114], np.float32)
    dens = np.clip(1 - lum, 0, 1)
    col = col * (1 - (.035 + .13 * dens) * (1 - g))[..., None]
    col = mix(col, np.minimum(col * 1.03 + .02, 1), (.4 * sm(.62, .92, g))[..., None])
    col = col * (1 - .35 * fib)[..., None] + fib[..., None] * .35 * C('#f6efdc')
    bm = K.nz('blot')
    m = sm(.32, .38, bm)
    e = np.clip(np.hypot(*np.gradient(ndi.gaussian_filter(m, 1.5))) * 10, 0, 1)
    col *= (1 - .025 * m - .09 * e)[..., None]
    gxw = ((K.wx / WW) - .5 + (K.wy / WW) - .5) * .7071
    warm = mix(np.array([1.05, 1.02, .94], np.float32), np.array([.94, .98, 1.06], np.float32), sm(-.5, .5, gxw)[..., None])
    return np.clip(col * warm, 0, 1)


# ------------------------------------------------------------------
def R(o):
    return np.random.default_rng(o['seed'])


def draw_field(cv, o):
    pts = np.array(o['pts']) * S
    rng = R(o)
    build.field(cv, pts, o['kind'], rng, ang=o['ang'])
    for e, hb in enumerate(o.get('hedge', [])):
        if hb:
            a, b = pts[e], pts[(e + 1) % 4]
            build.hedge(cv, a, b, rng, density=.8)


def draw_road(cv, o):
    pts = np.array(o['pts']) * S
    p = skia.Path(); p.moveTo(*pts[0])
    for q in pts[1:]: p.lineTo(*q)
    def st(c, a, w, dash=None, ph=0.):
        pt = skpaint(c, a, stroke=w); pt.setStrokeCap(skia.Paint.kRound_Cap); pt.setStrokeJoin(skia.Paint.kRound_Join)
        if dash: pt.setPathEffect(skia.DashPathEffect.Make(dash, ph))
        cv.drawPath(p, pt)
    if o['k'] == 'road':
        st(mix(C('#c6a882'), C('#f1e7c4'), .3), .45, 30)
        st(INK, .9, 19)
        st(mix(C('#dcbf92'), C('#c6a882'), .35), 1., 15)
        st(mix(C('#dcbf92'), C('#fff1cc'), .5), .7, 5)
        st(mix(C('#c6a882'), INK, .35), .45, 1.4, [7., 10.])
    else:
        st(mix(C('#f1e7c4'), C('#dcbf92'), .4), .35, 10)
        st(mix(C('#a3473b'), INK, .28), .95, 3.4, [11., 8.], float(o['seed'] % 19))


def draw_obj(cv, o):
    k = o['k']; x, y = o['x'] * S, o['y'] * S; rng = R(o)
    if k == 'tree':
        veg.tree(cv, x, y, o['r'] * S, rng, tint=o['tint'], shape='redonda' if rng.random() < .7 else 'larga', shadow=o['edge'], trunk=o.get('trunk', False) or o['edge'])
    elif k == 'pine':
        veg.pine(cv, x, y, o['h'] * S, rng, tint=str(rng.choice(['verde', 'verde', 'escuro', 'verde', 'azulado'])), shadow=o['edge'])
    elif k == 'mtn':
        Wp, Hp = o['W'] * S * .8, o['H'] * S * .8
        relief.mountain(cv, x, y, Wp, Hp, rng, snow=o['snow'] if o['big'] else False, detail=.85 if o['big'] else .6, lw=min(1., 4.2 / max(Wp * .013, 1e-3)))
    elif k == 'hill':
        relief.hill(cv, x, y, o['W'] * S, o['H'] * S, rng)
    elif k == 'house':
        arch.house(cv, x, y, o['s'] * S, rng, roof=o['roof'], kind=o['kind'], timber=o['timber'], smoky=(rng.random() < .2) if o.get('city') else True)
        if o.get('forge'):
            cv.drawCircle(x - o['s'] * S * .1, y - o['s'] * S * .1, o['s'] * S * .35, skpaint(C('#f08a3a'), .25, blur=o['s'] * S * .15))
            arch.smoke(cv, x + o['s'] * S * .25, y - o['s'] * S * .9, o['s'] * S * 1.6, rng)
    elif k == 'castle':
        arch.castle(cv, x, y, o['s'] * S * .9, rng)
    elif k == 'camelot':
        avalon.camelot(cv, x, y, o['s'] * S, rng)
    elif k == 'tavola':
        avalon.tavola(cv, x, y, o['s'] * S, rng)
    elif k == 'espada_pedra':
        avalon.espada_pedra(cv, x, y, o['s'] * S, rng)
    elif k == 'lica':
        avalon.lica(cv, x, y, o['w'] * S, o['d'] * S, rng, s=10 * S)
    elif k == 'ilha':
        avalon.ilha(cv, x, y, o['rx'] * S, o['ry'] * S, rng, s=10 * S)
    elif k == 'lirios':
        avalon.lirios(cv, x, y, o['s'] * S, rng)
    elif k == 'praca_el':
        aethra.praca(cv, x, y, o['rx'] * S, o['ry'] * S, rng, s=10 * S)
    elif k in ('colegio', 'torre_ar', 'torre_fogo', 'zigurate', 'torre_agua'):
        getattr(aethra, k)(cv, x, y, o['s'] * S, rng)
    elif k == 'excalibur':
        avalon.excalibur(cv, x, y, o['s'] * S, rng)
    elif k == 'tower':
        arch.tower(cv, x, y, o['s'] * S, rng, roof=o.get('roof', 'ardósia'), crenel=o.get('crenel', False), banner=True)
    elif k == 'temple':
        arch.temple(cv, x, y, o['s'] * S, rng)
    elif k == 'windmill':
        arch.windmill(cv, x, y, o['s'] * S, rng)
    elif k == 'mine':
        arch.mine(cv, x, y, o['s'] * S, rng)
    elif k == 'ruin':
        arch.ruin(cv, x, y, o['s'] * S, rng)
        if o.get('rotted'):
            for j in range(5): rotlib.bulb(cv, x + rng.normal(0, o['s'] * S * .3), y - rng.uniform(0, .5) * o['s'] * S, o['s'] * S * rng.uniform(.04, .08), rng)
    elif k == 'well':
        arch.well(cv, x, y, o['s'] * S, rng)
    elif k == 'haystack':
        build.haystack(cv, x, y, o['s'] * S, rng)
    elif k == 'dead':
        veg.dead_tree(cv, x, y, o['h'] * S, rng, color=mix(INK, C('#6f6a66'), .45) if o.get('grey') else mix(INK, C('#5a2a2e'), .4))
    elif k == 'rottree':
        rotlib.rot_tree(cv, x, y, o['h'] * S, rng)
    elif k == 'redtuft':
        rotlib.red_tuft(cv, x, y, o['s'] * S, rng)
    elif k == 'bloom':
        rotlib.rot_bloom(cv, x, y, o['s'] * S, rng)
    elif k == 'mound':
        rotlib.rot_mound(cv, x, y, o['s'] * S, rng)
    elif k == 'bones':
        rotlib.bones(cv, x, y, o['s'] * S, rng, skull=o.get('skull'))
    elif k == 'dragon':
        rotlib.dragon_skeleton(cv, x, y, o['s'] * S, rng, ang=o['ang'])
    elif k == 'consumed':
        rotlib.consumed_tower(cv, x, y, o['s'] * S, rng)
    elif k == 'stones':
        build.standing_stones(cv, x, y, o['R'] * S, rng)
    elif k == 'tuft':
        veg.tuft(cv, x, y, o['s'] * S, rng, dry=o.get('dry', False))
    elif k == 'bush':
        veg.bush(cv, x, y, o['r'] * S, rng)
    elif k == 'flowers':
        veg.flowers(cv, x, y, o['s'] * S, rng)
    elif k == 'rock':
        relief.rock(cv, x, y, o['r'] * S, rng)
    elif k == 'reeds':
        veg.reeds(cv, x, y, o['s'] * S, rng)
    elif k == 'bridge':
        if o['main']:
            build.stone_bridge(cv, x, y, o['L'] * S, 2.6 * S, o['ang'], rng)
        else:
            build.wood_bridge(cv, x, y, o['L'] * S, 1.7 * S, o['ang'], rng)
    elif k == 'pier':
        build.pier(cv, x, y, o.get('L', 15) * S, o['ang'], rng, boat=o.get('boat', True))
    elif k == 'wall':
        citylib.wall_seg(cv, np.array(o['A']) * S, np.array(o['B']) * S, o['h'] * S, 70, rng, broken=o['broken'])
    elif k == 'wtower':
        citylib.wall_tower(cv, x, y, o['s'] * S, rng, roof=o['roof'], cone=o['cone'], broken=o['broken'], h=o['s'] * S * o['h'] if 'h' in o else None)
    elif k == 'gate':
        citylib.gatehouse(cv, x, y, o['s'] * S, rng)
    elif k == 'quay':
        citylib.quay(cv, np.array(o['pts']) * S, o['w'] * S, rng, rough=o.get('rough', False))
    elif k == 'plaza':
        citylib.plaza(cv, x, y, o['rx'] * S, o['ry'] * S, rng)
    elif k == 'stall':
        citylib.stall(cv, x, y, o['s'] * S, rng, C(o['col']))
    elif k == 'chapel':
        citylib.chapel(cv, x, y, o['s'] * S, rng)
    elif k == 'watermill':
        citylib.watermill(cv, x, y, o['s'] * S, rng)
    elif k == 'worldtrunk':
        fey.trunk(cv, x, y, o['w'] * S, rng)
    elif k in ('runa', 'lanterna', 'cogumelo'):
        fey.desenhar(cv, o['peca'], x, y, h=o['s'] * S)
    elif k == 'elfpalace':
        fey.elfpalace(cv, x, y, o['s'] * S, rng, o['court'], banner=C(o['banner']))
    elif k == 'elfhouse':
        fey.elfhouse(cv, x, y, o['s'] * S, rng, o['court'])
    elif k == 'fairyring':
        fey.fairy_ring(cv, x, y, o['r'] * S, rng)
    elif k == 'elfcottage':
        fey.elfcottage(cv, x, y, o['s'] * S, rng, o['court'])
    elif k == 'treehouse':
        fey.elftreehouse(cv, x, y, o['s'] * S, rng, o['court'], o['tint'])
    elif k == 'jardim':
        fey.jardim(cv, x, y, o['w'] * S, o['d'] * S, rng, o['court'], s=10 * S, oval=o.get('oval', False))
    elif k == 'canteiro':
        fey.canteiro(cv, x, y, o['s'] * S, rng, o['court'])
    elif k == 'lago':
        fey.lago(cv, x, y, o['rx'] * S, o['ry'] * S, rng, o['tipo'], s=10 * S)
    elif k == 'cristal':
        fey.cristal(cv, x, y, o['s'] * S, rng)
    elif k == 'arco':
        fey.arco(cv, x, y, o['s'] * S, rng, o['court'])
    elif k == 'pomar':
        fey.pomar(cv, x, y, o['w'] * S, o['d'] * S, rng, s=10 * S)
    elif k == 'praca_sol':
        fey.praca_sol(cv, x, y, o['rx'] * S, o['ry'] * S, rng, s=10 * S)
    elif k == 'arena':
        citylib.arena(cv, x, y, o['rx'] * S, o['ry'] * S, o['h'] * S, rng)
    elif k == 'guildhall':
        citylib.guildhall(cv, x, y, o['s'] * S, rng)
    elif k == 'training':
        citylib.training_yard(cv, x, y, o['w'] * S, o['d'] * S, rng, 70)
    elif k == 'tent':
        build.tent(cv, x, y, o['s'] * S, rng, col=C(o['col']))
    elif k == 'foundation':
        citylib.foundation(cv, x, y, o['w'] * S, o['d'] * S, rng, 70)
    elif k == 'colonnade':
        citylib.colonnade(cv, x, y, o['s'] * S, rng)
    elif k == 'crater':
        citylib.crater(cv, x, y, o['r'] * S, rng)
    elif k == 'lighthouse':
        arch.lighthouse(cv, x, y, o['s'] * S, rng)


if __name__ == '__main__':
    args = list(map(int, sys.argv[1:]))
    for i in range(0, len(args), 2):
        out = f'{BLOCOS}/c_{args[i]:02d}_{args[i+1]:02d}.png'
        paint_chunk(args[i], args[i + 1])
