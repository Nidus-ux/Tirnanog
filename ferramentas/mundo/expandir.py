"""Completa o continente além da borda do mapa original.

O mapa antigo era um recorte: a terra encostava na borda a leste, ao sul e num trecho a oeste. Este passo aumenta o
mundo de 2048 para 2688 unidades (256 a mais a oeste e ao norte, 384 a leste e ao sul), sem mexer nas coordenadas de
nada que já existe: os campos passam a ser guardados com um deslocamento OFF (índice = coordenada + OFF).

Na faixa nova:
- a costa continua de onde a terra tocava a borda e se fecha: pouco a oeste, mais a leste e ao sul, sem virar outro
  continente; Tirnanog é quase uma grande ilha, então o resto é mar, com umas ilhotas;
- os rios que saíam pela borda seguem até o mar, e as trilhas que acabavam nela levam a vilarejos novos;
- mata, campo aberto, lavouras em volta das vilas e os detalhes de sempre (tufos, moitas, flores, pedras).
Os campos do mapa antigo continuam iguais; na faixa nova eles começam iguais à borda e passam aos poucos para os
valores novos, para não haver emenda.

Roda depois de cidades.py (que grava fields.npz e objects.pkl) e antes de efeitos.py e pintar.py."""
import sys, pickle, math, zlib
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import SAIDA  # noqa: E402

W0 = 2048
OFF, FIM = 256, 384                                # faixa nova a oeste/norte e a leste/sul (múltiplos de 128)
WE = W0 + OFF + FIM
Fd = dict(np.load(SAIDA / 'fields.npz'))
if 'OFF' in Fd:
    sys.exit('fields.npz já está expandido: rode cidades.py antes de expandir.py')
OBJ = pickle.load(open(SAIDA / 'objects.pkl', 'rb'))
NZ = dict(np.load(SAIDA / 'noise.npz'))
YY, XX = np.mgrid[0:WE, 0:WE].astype(np.float32) - OFF + .5        # coordenadas de mundo de cada célula
fora = (XX < 0) | (YY < 0) | (XX > W0) | (YY > W0)
d_borda = np.maximum.reduce([-XX, -YY, XX - W0, YY - W0])           # quanto a célula está além da borda antiga


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def nzg(name, X, Y):
    T = NZ[name]; per = float(NZ[name + '_per']); n = T.shape[0]
    return ndi.map_coordinates(T, [(Y / per * n) % n - .5, (X / per * n) % n - .5], order=1, mode='grid-wrap').astype(np.float32)


def h01(ix, iy, salt):
    a = (np.asarray(ix, np.int64) * 73856093) ^ (np.asarray(iy, np.int64) * 19349663) ^ (np.int64(salt) * 83492791)
    a = (a ^ (a >> 13)) * 1274126177
    a = a ^ (a >> 16)
    return ((a & 0xFFFFFF).astype(np.float64)) / 0x1000000


def estende(a):
    """o campo antigo no grid novo, repetindo o valor da borda para fora."""
    return np.pad(a, ((OFF, FIM), (OFF, FIM)), mode='edge')


def espelha(a):
    """o campo antigo no grid novo, espelhado na borda: continua sem emenda e sem listras."""
    return np.pad(a, ((OFF, FIM), (OFF, FIM)), mode='symmetric')


# ---------------- a terra nova ----------------
terra0 = Fd['coast'] > 0
rr = np.random.default_rng(2049)


def perfil(borda, base, salt):
    """quanto a terra avança além da borda em cada ponto dela: zero onde a borda é mar, arredondando perto das pontas."""
    s = ndi.distance_transform_edt(borda) if borda.any() else np.zeros(len(borda))
    t_ = np.arange(len(borda), dtype=np.float32)
    r_ = np.random.default_rng(int(salt))
    onda = sum(a_ * np.sin(2 * np.pi * t_ / L_ + r_.uniform(0, 6.3)) for a_, L_ in ((.28, r_.uniform(500, 800)), (.16, r_.uniform(220, 380)), (.08, r_.uniform(90, 150))))
    R = base * (1 + onda + .1 * nzg('L', t_ * 1.3 + salt, np.full_like(t_, salt)))
    R = np.maximum(R, base * .3)
    return R * np.sqrt(1 - (1 - np.clip(s / R, 0, 1)) ** 2)


LE = perfil(terra0[:, -1], 215., 11.)            # leste: ao longo de y
LS = perfil(terra0[-1, :], 175., 23.)            # sul: ao longo de x
LW = perfil(terra0[:, 0], 80., 37.)              # oeste
LN = perfil(terra0[0, :], 40., 41.)              # norte: a borda é toda mar, fica zero
rug = 1 + .1 * nzg('L', XX + 333, YY)                               # costa irregular, em curvas largas
_wx, _wy = 26 * nzg('L', XX + 77, YY + 501), 26 * nzg('L', XX + 640, YY + 33)   # torção: baías e cabos
iy = np.clip((YY + _wy).astype(int), 0, W0 - 1); ix = np.clip((XX + _wx).astype(int), 0, W0 - 1)
nova = np.zeros((WE, WE), bool)
for lado, faixa, prof, perf in (('E', (XX > W0) & (YY >= 0) & (YY < W0), XX - W0 + _wx, LE[iy]), ('S', (YY > W0) & (XX >= 0) & (XX < W0), YY - W0 + _wy, LS[ix]),
                                ('W', (XX < 0) & (YY >= 0) & (YY < W0), -XX - _wx, LW[iy]), ('N', (YY < 0) & (XX >= 0) & (XX < W0), -YY - _wy, LN[ix])):
    nova |= faixa & (perf > 1) & (prof < perf * rug)
velha = estende(terra0) & ~fora
nova = (ndi.gaussian_filter(ndi.gaussian_filter((nova | velha).astype(np.float32), 9) > .5, 3) > .5) & fora   # sem dedos finos

nova = ndi.binary_fill_holes(nova | velha) & fora
# ilhotas no mar novo
ilhas = []
for k in range(40):
    if len(ilhas) >= 6: break
    lado = rr.choice(['E', 'S', 'W'], p=[.5, .35, .15])
    if lado == 'E': c = (rr.uniform(W0 + 40, W0 + FIM - 40), rr.uniform(200, W0 + 200))
    elif lado == 'S': c = (rr.uniform(500, W0 + 200), rr.uniform(W0 + 40, W0 + FIM - 40))
    else: c = (rr.uniform(-OFF + 40, -30), rr.uniform(300, 1500))
    if any(math.hypot(c[0] - a, c[1] - b) < 160 for a, b, _ in ilhas): continue
    if nova[int(np.clip(c[1] + OFF, 0, WE - 1)), int(np.clip(c[0] + OFF, 0, WE - 1))]: continue
    ilhas.append((c[0], c[1], rr.uniform(9, 22)))
for (cx, cy, R) in ilhas:
    x0, x1, y0, y1 = int(cx - 2 * R) + OFF, int(cx + 2 * R) + OFF, int(cy - 2 * R) + OFF, int(cy + 2 * R) + OFF
    X_, Y_ = XX[y0:y1, x0:x1], YY[y0:y1, x0:x1]
    d_ = np.hypot(X_ - cx, (Y_ - cy) * 1.3) * (1 + .3 * nzg('S', X_, Y_))
    nova[y0:y1, x0:x1] |= (d_ < R) & fora[y0:y1, x0:x1]
_l, _n = ndi.label(nova); _t = ndi.sum(nova, _l, range(1, _n + 1))
nova = np.isin(_l, 1 + np.nonzero(_t > 60)[0]) & fora      # sem farelos soltos
nova |= ndi.binary_dilation(estende(terra0) & ~fora, iterations=2) & fora & ndi.binary_dilation(nova, iterations=2)
terra = estende(terra0) & ~fora | nova
# a costa nova não pode encostar na borda do mundo
terra[:24, :] = terra[-24:, :] = False; terra[:, :24] = terra[:, -24:] = False

# ---------------- rios que saíam pela borda ----------------
rivO = Fd['riv']
RIOS = []
for lado, linha in (('E', rivO[:, -1]), ('S', rivO[-1, :]), ('W', rivO[:, 0])):
    agua = (linha < 0) & ((Fd['coast'][:, -1] if lado == 'E' else Fd['coast'][-1, :] if lado == 'S' else Fd['coast'][:, 0]) > 0)
    lab, n = ndi.label(agua)
    for k in range(1, n + 1):
        pos = np.nonzero(lab == k)[0]; c = pos.mean(); hw = len(pos) / 2
        p0 = {'E': (W0 - .5, c + .5), 'S': (c + .5, W0 - .5), 'W': (.5, c + .5)}[lado]
        d0 = {'E': (1., 0.), 'S': (0., 1.), 'W': (-1., 0.)}[lado]
        ww = float({'E': Fd['wNew'][int(c), -1], 'S': Fd['wNew'][-1, int(c)], 'W': Fd['wNew'][int(c), 0]}[lado])
        RIOS.append((np.array(p0), np.array(d0), hw, ww))
caminhos_rio = []
for k, (p, d, hw, ww) in enumerate(RIOS):
    pts = [p.copy()]; ang = math.atan2(d[1], d[0]); a0 = ang
    for st in range(400):
        ang += rr.normal(0, .12); ang = a0 + np.clip(ang - a0, -.7, .7)
        p = p + 2. * np.array([math.cos(ang), math.sin(ang)]); pts.append(p.copy())
        i_, j_ = int(p[1] + OFF), int(p[0] + OFF)
        if not (0 <= i_ < WE and 0 <= j_ < WE) or not terra[i_, j_]:
            for e in range(4): p = p + 2. * np.array([math.cos(ang), math.sin(ang)]); pts.append(p.copy())
            break
    caminhos_rio.append((np.array(pts), hw, ww))


def dist_linhas(linhas, alcance=24.):
    """distância (unidades) de cada célula até a linha mais próxima, só perto delas; longe fica 'alcance'."""
    m = np.zeros((WE, WE), bool)
    for L in linhas:
        L = np.asarray(L, float)
        for a, b in zip(L[:-1], L[1:]):
            t = np.linspace(0, 1, max(2, int(np.hypot(*(b - a)) * 3)))[:, None]; q = (a + t * (b - a) + OFF).astype(int)
            ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < WE) & (q[:, 1] < WE); m[q[ok, 1], q[ok, 0]] = True
    if not m.any(): return np.full((WE, WE), alcance, np.float32)
    return np.minimum(ndi.distance_transform_edt(~m), alcance).astype(np.float32)


# ---------------- vilarejos no fim das trilhas e na foz dos rios ----------------
TRI = []
for o in OBJ:
    if o['k'] != 'trail' or not o['pts']: continue
    p = np.array(o['pts'])
    for fim, viz in ((p[-1], p[-2]), (p[0], p[1])):
        if fim[0] > W0 - 6 or fim[0] < 9:
            TRI.append((fim, fim - viz))
VILAS = []
novas_trilhas = []
for fim, d in TRI:
    lado = 1 if fim[0] > W0 / 2 else -1
    alvo = None
    for L in (110, 90, 70, 55, 42, 32):
        q = fim + np.array([lado * L, rr.normal(0, L * .15)])
        i_, j_ = int(q[1] + OFF), int(q[0] + OFF)
        if (ndi.distance_transform_edt(terra[max(0, i_ - 30):i_ + 30, max(0, j_ - 30):j_ + 30])[30, 30] > 14 if terra[i_, j_] else False):
            alvo = q; break
    if alvo is None: continue
    if any(np.hypot(*(alvo - v)) < 70 for v, _ in VILAS):
        alvo = min((v for v, _ in VILAS), key=lambda v: np.hypot(*(alvo - v)))
    else:
        VILAS.append((alvo, 'interior'))
    t_ = np.linspace(0, 1, 24)[:, None]
    meio = (fim + alvo) / 2 + np.array([0, rr.normal(0, 12)])
    novas_trilhas.append(((1 - t_) ** 2 * fim + 2 * (1 - t_) * t_ * meio + t_ ** 2 * alvo))
for pts, hw, ww in caminhos_rio:                   # vila de pescadores na foz, na margem
    k = max(0, len(pts) - 14); q = pts[k]; d = pts[k] - pts[max(0, k - 3)]; n_ = np.array([-d[1], d[0]]) / max(np.hypot(*d), 1e-6)
    for lado in (1, -1):
        c = q + n_ * lado * (hw + 16)
        i_, j_ = int(c[1] + OFF), int(c[0] + OFF)
        if terra[max(0, i_ - 8):i_ + 8, max(0, j_ - 12):j_ + 12].all() and not any(np.hypot(*(c - v)) < 90 for v, _ in VILAS):
            VILAS.append((c, 'foz')); break
print('terra nova', int(nova.sum()), '| ilhotas', len(ilhas), '| rios', len(caminhos_rio), '| vilas', len(VILAS), '| trilhas', len(novas_trilhas))

# ---------------- campos ----------------
w = sm(0, 40, d_borda)                              # 0 no mapa antigo, 1 a 40 unidades da borda
G = {}


def mistura(nome, novo):
    G[nome] = (estende(Fd[nome]) * (1 - w) + novo * w).astype(np.float32)


ESPELHA = ('dec', 'pine', 'mo', 'hgt', 'shade', 'phs', 'phc', 'wNew')   # textura da paisagem: continua espelhada
NEUTRO = ('lake', 'reef', 'rot', 'rotv', 'rotw', 'ash', 'morte', 'fey_e', 'fey_n', 'oculta', 'urb', 'blight', 'farm')   # some fora do mapa antigo


ed_t = ndi.distance_transform_edt(terra); ed_m = ndi.distance_transform_edt(~terra)
mistura('coast', np.clip(ndi.gaussian_filter(np.where(terra, ed_t - .5, -(ed_m - .5)), 1.6) + 1.1 * nzg('S', XX + 9, YY + 4) + .5 * nzg('M', XX + 3, YY + 70), -63.5, 63.5))   # sem degraus, com o recorte miúdo da costa antiga
mistura('wd', np.where(terra, 0, ed_m).astype(np.float32))
nL, nM, nS = nzg('L', XX + 71, YY + 13), nzg('M', XX, YY + 311), nzg('S', XX + 5, YY)
for nome in ESPELHA: G[nome] = espelha(Fd[nome]).astype(np.float32)
for nome in NEUTRO: mistura(nome, np.zeros((WE, WE), np.float32))
mistura('mtn', np.full((WE, WE), -127., np.float32))
dR = dist_linhas([p for p, _, _ in caminhos_rio], 40.)
hwR = np.full((WE, WE), 1., np.float32)
if caminhos_rio:
    rios_pts = np.vstack([np.c_[p, np.full(len(p), hw)] for p, hw, _ in caminhos_rio])
    kd = cKDTree(rios_pts[:, :2]); _, j_ = kd.query(np.c_[XX.ravel(), YY.ravel()], distance_upper_bound=60)
    j_ = np.minimum(j_, len(rios_pts) - 1); hwR = rios_pts[j_, 2].reshape(WE, WE).astype(np.float32)
    wwR = np.array([ww for p, hw, ww in caminhos_rio for _ in p])[j_].reshape(WE, WE).astype(np.float32)
else:
    wwR = np.ones((WE, WE), np.float32)
vNovo = np.minimum(15.88, dR - hwR * .55).astype(np.float32)
mistura('vNew', vNovo)
mistura('vOld', np.full((WE, WE), 15.88, np.float32))
G['wNew'] = np.where(fora & (dR < 30), wwR, G['wNew']).astype(np.float32)
G['riv'] = np.minimum(G['vNew'], G['vOld'])
dTr = dist_linhas(novas_trilhas, 15.94)
mistura('dT', dTr); mistura('trailD', dTr)
mistura('dMain', np.full((WE, WE), 15.94, np.float32))
mistura('cliff', np.clip(.1 + .25 * nzg('M', XX + 50, YY + 50), 0, 1))
for nome in Fd:
    if nome not in G and nome != 'OFF':
        G[nome] = estende(Fd[nome]).astype(np.float32)
# a lavoura em volta das vilas
fz = np.zeros((WE, WE), np.float32)
for c, tipo in VILAS:
    fz = np.maximum(fz, sm(70, 25, np.hypot(XX - c[0], YY - c[1])) * (1 if tipo == 'interior' else .6))
G['farm'] = np.maximum(G['farm'], fz * fora * terra)
G['rivBig'] = np.where(((G['vNew'] < .8) & (G['wNew'] > 1.1)) | ((G['vOld'] < .8) & (G['mtn'] < -3)), 0., 9.).astype(np.float32)
G['rivBigD'] = ndi.distance_transform_edt(G['rivBig'] > 0).astype(np.float32)


def at(nome, x, y):
    x = np.atleast_1d(np.asarray(x, float)); y = np.atleast_1d(np.asarray(y, float))
    return ndi.map_coordinates(G[nome], [np.clip(y + OFF - .5, 0, WE - 1), np.clip(x + OFF - .5, 0, WE - 1)], order=1, mode='nearest')


def dentro_novo(x, y):
    x = np.atleast_1d(x); y = np.atleast_1d(y)
    return (x < 1) | (y < 1) | (x > W0 - 1) | (y > W0 - 1)


# ---------------- objetos ----------------
NOVOS = []


def add(_k, x, y, bb, **kw):
    sd = int(h01(int(round(x * 16)), int(round(y * 16)), zlib.crc32(_k.encode()) % 100003) * 2 ** 30) + len(NOVOS) % 7
    NOVOS.append(dict(k=_k, x=float(x), y=float(y), bb=tuple(float(v) for v in bb), seed=sd, ext=True, **kw))


for pts in novas_trilhas:
    add('trail', pts[:, 0].mean(), pts[:, 1].mean(), (pts[:, 0].min() - 3, pts[:, 1].min() - 3, pts[:, 0].max() + 3, pts[:, 1].max() + 3), pts=pts.tolist(), flat=True)
ocup = []                                          # (x, y, r)


def livre(x, y, r): return all((x - a) ** 2 + (y - b) ** 2 > (r + c) ** 2 for a, b, c in ocup)


def casa_ok(x, y, s):
    pts = np.array([(x - s * .4, y), (x + s * .55, y), (x + s * .55, y - s * .9), (x - s * .4, y - s * .9)])
    return (at('riv', pts[:, 0], pts[:, 1]) > 1.6).all() and (at('coast', pts[:, 0], pts[:, 1]) > 2).all() and (at('dT', pts[:, 0], pts[:, 1]) > 1.6).all() and dentro_novo(pts[:, 0], pts[:, 1]).all()


for vi, (c, tipo) in enumerate(VILAS):
    rv = np.random.default_rng(7100 + vi)
    if tipo == 'interior':                         # lavouras em volta: lotes girados, como no resto do mapa
        ang = rv.uniform(-.5, .5); ca, sa = math.cos(ang), math.sin(ang)
        for fi in range(-3, 4):
            for fj in range(-3, 4):
                if abs(fi) <= 1 and abs(fj) <= 1: continue
                if rv.random() < .3: continue
                fw, fh = 15 + 3 * rv.random(), 10 + 2 * rv.random()
                cs = [(c[0] + ((fi + u) * fw - fw / 2) * ca - ((fj + v) * fh - fh / 2) * sa, c[1] + ((fi + u) * fw - fw / 2) * sa + ((fj + v) * fh - fh / 2) * ca)
                      for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]
                cs = [(a + (.6 if u == 0 else -.6), b + (.6 if v == 0 else -.6)) for (a, b), (u, v) in zip(cs, ((0, 0), (1, 0), (1, 1), (0, 1)))]
                xs_, ys_ = np.array([q[0] for q in cs]), np.array([q[1] for q in cs])
                if (at('coast', xs_, ys_) < 3).any() or (at('riv', xs_, ys_) < 1.5).any() or (at('dT', xs_, ys_) < 1.5).any() or not dentro_novo(xs_, ys_).all(): continue
                add('field', xs_.mean(), ys_.mean(), (xs_.min() - 1, ys_.min() - 1, xs_.max() + 1, ys_.max() + 1), pts=cs,
                    kind=str(rv.choice(['trigo', 'verde', 'arado', 'pasto', 'trigo', 'lavanda', 'pomar'])), ang=ang, hedge=[bool(rv.random() < .3) for e in range(4)], flat=True)
                ocup.append((xs_.mean(), ys_.mean(), max(fw, fh) * .6))
    n_alvo = 11 if tipo == 'interior' else 8; got = 0
    for t in range(500):
        if got >= n_alvo: break
        a = rv.uniform(0, 2 * np.pi); dd = rv.uniform(0, 16 if tipo == 'interior' else 13)
        x, y = c[0] + math.cos(a) * dd * 1.3, c[1] + math.sin(a) * dd * .8
        s = rv.uniform(5.6, 6.8)
        if not livre(x, y, s * .55) or not casa_ok(x, y, s): continue
        ocup.append((x, y, s * .55)); got += 1
        add('house', x, y, (x - s * .6, y - s * 1.4, x + s * 1.1, y + s * .2), s=s, roof=str(rv.choice(['palha', 'palha', 'telha', 'ardósia'])),
            kind=str(rv.choice(['gable', 'gable', 'long'])), timber=bool(rv.random() < .3))
    if tipo == 'interior':
        for t in range(40):
            x, y = c[0] + rv.uniform(-4, 4), c[1] + rv.uniform(-2, 3)
            if livre(x, y, 2.5) and casa_ok(x, y, 3): add('well', x, y, (x - 6, y - 7, x + 6, y + 4), s=4.5); ocup.append((x, y, 2.5)); break
    else:                                          # píer no mar mais próximo
        for t in range(60):
            a = rv.uniform(0, 2 * np.pi); q = c + np.array([math.cos(a), math.sin(a)]) * rv.uniform(14, 30)
            if -2 < at('coast', *q)[0] < 0:
                g = np.array([at('coast', q[0] + 1, q[1])[0] - at('coast', q[0] - 1, q[1])[0], at('coast', q[0], q[1] + 1)[0] - at('coast', q[0], q[1] - 1)[0]])
                add('pier', q[0], q[1], (q[0] - 22, q[1] - 22, q[0] + 22, q[1] + 22), ang=float(math.atan2(-g[1], -g[0])), flat=True); break
print('casas novas', sum(1 for o in NOVOS if o['k'] == 'house'), '| lotes', sum(1 for o in NOVOS if o['k'] == 'field'))
oc = np.array(ocup) if ocup else np.zeros((0, 3)); octree = cKDTree(oc[:, :2]) if len(oc) else None


def longe(x, y, extra=2.):
    if octree is None: return np.ones(len(x), bool)
    d, j = octree.query(np.stack([x, y], 1)); return d > oc[j, 2] + extra


def lattice(cell, salt):
    n0, n1 = int(-OFF / cell) - 1, int((W0 + FIM) / cell) + 1
    iy_, ix_ = np.mgrid[n0:n1, n0:n1]
    x = (ix_ + .15 + .7 * h01(ix_, iy_, salt)) * cell; y = (iy_ + .15 + .7 * h01(ix_, iy_, salt + 1)) * cell
    x, y, ix_, iy_ = x.ravel(), y.ravel(), ix_.ravel(), iy_.ravel()
    k = dentro_novo(x, y) & (x > -OFF) & (y > -OFF) & (x < W0 + FIM) & (y < W0 + FIM)
    return x[k], y[k], ix_[k], iy_[k]


# pinheiros e árvores de copa
x, y, ix_, iy_ = lattice(4.3, 11)
pv = at('pine', x, y); ok = (pv > -.6 + .8 * (h01(ix_, iy_, 12) - .5)) & (at('riv', x, y) > 1.3) & (at('coast', x, y) > .8) & (at('dT', x, y) > .9) & longe(x, y)
for k in np.nonzero(ok)[0]:
    h = (9 + 5 * h01(int(x[k] * 7), int(y[k] * 3), 13)) * (.82 if pv[k] < 1.8 else 1.)
    add('pine', x[k], y[k], (x[k] - h * .35, y[k] - h * 1.05, x[k] + h * .5, y[k] + h * .15), h=h, edge=bool(pv[k] < 1.8))
x, y, ix_, iy_ = lattice(4.0, 21)
dv = at('dec', x, y); ok = (dv > -.8 + .9 * (h01(ix_, iy_, 22) - .5)) & (at('riv', x, y) > 1.3) & (at('coast', x, y) > .8) & (at('dT', x, y) > .9) & (at('pine', x, y) < -.5) & longe(x, y)
TINT = ['verão', 'verão', 'escura', 'verão', 'clara', 'verão', 'oliva', 'escura']
for k in np.nonzero(ok)[0]:
    hh = h01(int(x[k] * 5), int(y[k] * 11), 23); r = 2.7 + hh
    nl_ = nzg('L', np.array([x[k]]), np.array([y[k]]))[0]
    tint = 'florida' if nl_ > 1.25 and hh > .45 else TINT[int(h01(int(x[k] * 3), int(y[k] * 7), 24) * len(TINT))]
    add('tree', x[k], y[k], (x[k] - r * 1.2, y[k] - r * 2.3, x[k] + r * 1.5, y[k] + r * .4), r=r, tint=tint, edge=bool(dv[k] < 1.6))
# campo aberto
x, y, ix_, iy_ = lattice(9.0, 31)
hv = h01(ix_, iy_, 32)
ok = (at('riv', x, y) > 1.8) & (at('coast', x, y) > 2) & (at('dec', x, y) < -1.5) & (at('pine', x, y) < -1.5) & (at('dT', x, y) > 1.2) & longe(x, y, 4)
edgeF = np.minimum(np.abs(at('dec', x, y)), 30)
for k in np.nonzero(ok)[0]:
    xx, yy, hk = x[k], y[k], hv[k]
    if at('farm', xx, yy)[0] > .3 and hk > .2: continue
    if (edgeF[k] < 9 and hk < .55) or hk < .07:
        r = 2.4 + .9 * h01(ix_[k], iy_[k], 33)
        add('tree', xx, yy, (xx - r * 1.2, yy - r * 2.6, xx + r * 1.5, yy + r * .4), r=r, tint=str(['verão', 'verão', 'escura', 'clara', 'oliva'][int(h01(ix_[k], iy_[k], 34) * 5)]), edge=True, trunk=True)
    elif hk < .2: add('bush', xx, yy, (xx - 2, yy - 2.5, xx + 2.5, yy + .5), r=1.1)
    elif hk < .55: add('tuft', xx, yy, (xx - 2, yy - 2.5, xx + 2, yy + .5), s=1.8, dry=bool(at('mo', xx, yy)[0] < .22))
    elif hk < .62: add('flowers', xx, yy, (xx - 2, yy - 2, xx + 2, yy + .5), s=1.6)
# pedras na margem dos rios novos
x, y, ix_, iy_ = lattice(14.0, 41)
rv_ = at('riv', x, y)
for k in np.nonzero((rv_ > 1.2) & (rv_ < 2.6) & (h01(ix_, iy_, 42) < .35) & (at('coast', x, y) > 2) & longe(x, y, 2))[0]:
    r = .6 + .7 * h01(ix_[k], iy_[k], 43)
    add('rock', x[k], y[k], (x[k] - r * 1.6, y[k] - r * 1.4, x[k] + r * 1.8, y[k] + r * .6), r=r)

OBJ = [o for o in OBJ if not o.get('ext')] + NOVOS
G['OFF'] = np.array(OFF, np.int32)
np.savez(SAIDA / 'fields.npz', **G)
pickle.dump(OBJ, open(SAIDA / 'objects.pkl', 'wb'))
nb = sorted({(i, j) for i in range(-OFF // 128, (W0 + FIM) // 128) for j in range(-OFF // 128, (W0 + FIM) // 128)
             if not (1 <= i <= 14 and 1 <= j <= 14)})
print('objetos novos', len(NOVOS), '| mundo', WE, 'x', WE)
print('repintar (faixa nova e a borda do mapa antigo):', ' '.join(f'{i} {j}' for i, j in nb))
