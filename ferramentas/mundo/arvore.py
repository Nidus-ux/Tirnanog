"""Árvore do Mundo (Grande Eldarya) a partir das ilustrações em ferramentas/fonte/arvore/.

- recorta a folha de detalhes em peças soltas (fonte/arvore/pecas/), que pintar.py usa;
- monta o tronco: a ilustração com as pontas dos contrafortes trocadas por raízes compridas e as dos galhos
  por galhos que sobem e somem na névoa, tudo no mesmo traço; grava a linha central de raízes e galhos em
  pecas/raizes.json (cidades.py usa para não pôr casas em cima) e o pé do tronco em pecas/tronco.json;
- trata a copa: tira pássaros e folhas soltas, apaga um pouco os frutos amarelos, dá volume com a luz
  do noroeste, troca o toco dela pelo tronco de verdade e grava fx/arvore.webp, que o visualizador põe
  por cima do mapa;
- grava fx/arvore_ordem.png (a ordem em que as moitas da copa somem ao aproximar) e, em data.json, onde a
  copa fica, os pontos que brilham à noite e a névoa dos galhos.
Roda antes de cidades.py."""
import sys, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.interpolate import splprep, splev
from scipy.spatial import cKDTree
import skia

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import FONTE, SITE  # noqa: E402
from core import ink, path_from, paint, col4  # noqa: E402

SRC = FONTE / 'arvore'
PECAS = SRC / 'pecas'
PECAS.mkdir(exist_ok=True)

# ---------------- geometria compartilhada com cidades.py ----------------
TRONCO = dict(base=(1350., 1072.), largura=72.)      # pé do tronco no mapa e largura da peça, em unidades
TRONCO_PE = (600, 1140)                               # pé do tronco na imagem tronco.png (px)
TRONCO_GALHOS = 600                                   # altura, na imagem, onde o tronco se divide em galhos
COPA_W = 400.                                         # largura da copa no mapa, em unidades


def recortar(folha, nomes, espelhar=()):
    """separa as peças de uma folha (componentes conexos) na ordem de leitura e grava cada uma recortada."""
    a = np.array(Image.open(SRC / folha).convert('RGBA'))
    m = a[..., 3] > 40
    lab, n = ndi.label(ndi.binary_dilation(m, iterations=6))
    objs = [(sl, ndi.sum(m, lab, i + 1)) for i, sl in enumerate(ndi.find_objects(lab))]
    objs = [sl for sl, sz in objs if sz > 300]
    objs.sort(key=lambda sl: (round(sl[0].start / 200), sl[1].start))
    assert len(objs) == len(nomes), (folha, len(objs))
    for k, (sl, nome) in enumerate(zip(objs, nomes)):
        y0, y1, x0, x1 = max(sl[0].start - 4, 0), sl[0].stop + 4, max(sl[1].start - 4, 0), sl[1].stop + 4
        lab_k = lab[y0:y1, x0:x1] == lab[sl][lab[sl] > 0][0]
        p = a[y0:y1, x0:x1].copy(); p[..., 3] = np.where(lab_k, p[..., 3], 0)
        im = Image.fromarray(p, 'RGBA')
        if nome in espelhar: im = im.transpose(Image.FLIP_LEFT_RIGHT)
        im.save(PECAS / f'{nome}.png', optimize=True)


recortar('detalhes_folha.png',
         ['musgo_a', 'musgo_b', 'musgo_c', 'veio_a', 'veio_b', 'veio_c', 'cogumelo_azul', 'cogumelo_lilas', 'lanterna_a', 'lanterna_b',
          'runa_pequena', 'runa_alta', 'escada'])
tr = Image.open(SRC / 'tronco.png').convert('RGBA')

# ---------------- tronco: raízes e galhos ----------------
# A ilustração tem contrafortes curtos embaixo e cinco galhos cortados em cima. Cada um é medido (linha central e
# bordas) e, a partir de um ponto, a ponta original é trocada por um trecho desenhado no mesmo traço: mesmas cores
# de casca, grão, sulcos e tracinhos no sentido do veio, contorno de nanquim com a mesma espessura. Nos primeiros px
# a casca da ilustração continua por baixo e some aos poucos, então não há emenda.
# Embaixo viram raízes compridas que afinam até a ponta; em cima viram galhos que sobem, se abrem em forquilhas e
# vão sumindo numa névoa clara, porque a copa fica lá no alto e, de perto, sai do quadro.
PADX, PADT, PADB = 640, 900, 360                         # margens em volta da ilustração (px)
OFF = np.array([PADX, PADT], float)
INKW = 7.                                                # espessura do contorno da ilustração, em px
LUZ = np.array([-.6, -.8])
NEVOA = np.array([.84, .87, .9])
RAIZES = {  # linha central aproximada do contraforte (de dentro para a ponta, px), rumo final, comprimento novo, curva
    'esq': ([(205, 1043), (170, 1055), (140, 1066), (110, 1080), (80, 1097), (55, 1113)], (-1, .1), 430, .25),
    'meio_e': ([(302, 1098), (290, 1103), (265, 1112), (240, 1122), (214, 1132)], (-.95, .32), 250, .15),
    'baixo_e': ([(380, 1170), (345, 1177), (315, 1186), (285, 1199), (260, 1214), (238, 1228)], (-.62, .78), 330, .1),
    'baixo_d': ([(865, 1150), (895, 1160), (920, 1173), (945, 1190), (970, 1207), (993, 1222)], (.66, .75), 350, -.1),
    'dir': ([(1000, 1052), (1035, 1062), (1065, 1075), (1095, 1089), (1125, 1106), (1153, 1119)], (1, .15), 430, -.2),
}
# galhos: linha central do galho da ilustração (de dentro para a ponta cortada), onde a troca começa, por onde o
# galho novo passa e as forquilhas (fração do galho onde nascem, por onde passam). Tudo em px da ilustração.
# Os galhos dos lados sobem logo, para não passar por cima dos palácios do Inverno e do Verão.
GALHOS = {
    'esq': ([(420, 470), (340, 460), (260, 452), (190, 445), (120, 420), (60, 395)], (215, 448),
            [(130, 412), (72, 345), (25, 258), (-30, 158), (-100, 35), (-190, -115), (-285, -285), (-365, -455)],
            [(.4, [(-235, -15), (-375, -95), (-505, -205)])]),
    'cima_e': ([(380, 360), (335, 310), (300, 268), (280, 235), (272, 212)], (300, 272),
               [(252, 192), (203, 108), (150, 8), (90, -122), (12, -287), (-73, -467), (-148, -652)],
               [(.5, [(52, -232), (72, -422), (78, -612)])]),
    'meio': ([(636, 380), (634, 330), (633, 280), (635, 235), (645, 195)], (633, 265),
             [(634, 170), (630, 70), (618, -70), (600, -240), (586, -430), (582, -630), (592, -830)],
             [(.42, [(688, -292), (764, -472), (830, -652)])]),
    'cima_d': ([(820, 400), (860, 360), (895, 325), (925, 290), (940, 255)], (905, 312),
               [(953, 235), (998, 150), (1043, 55), (1078, -75), (1103, -235), (1123, -420), (1133, -610)],
               [(.48, [(1185, -172), (1280, -322), (1360, -472)])]),
    'dir': ([(900, 505), (960, 495), (1020, 480), (1075, 452), (1115, 420), (1140, 395)], (1050, 470),
            [(1108, 412), (1158, 340), (1198, 250), (1228, 150), (1260, 30), (1298, -110), (1348, -270), (1398, -440)],
            [(.45, [(1360, -25), (1480, -70), (1600, -140), (1700, -230)])]),
}
src = np.array(tr).astype(np.float32)
H0, W0 = src.shape[:2]
A_ = src[..., 3] / 255
lum_ = src[..., :3] @ np.array([.3, .55, .15])
INK = src[(src[..., 3] > 240) & (lum_ < 28)][:, :3].mean(0) / 255
CLARO, MEIO, ESCURO = np.array([150, 120, 103]) / 255, np.array([132, 105, 92]) / 255, np.array([104, 84, 77]) / 255


def amostra(arr, x, y): return ndi.map_coordinates(arr, [y, x], order=1, mode='constant', cval=0)


def suave(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def quadros(C):
    t_ = np.gradient(C, axis=0); t_ /= np.hypot(t_[:, 0], t_[:, 1])[:, None]; return t_, np.c_[-t_[:, 1], t_[:, 0]]


def medir(pts, n=200):
    """linha central suavizada e, em cada ponto, a distância até o fundo transparente dos dois lados."""
    p = np.array(pts, float); tck, _ = splprep(p.T, s=len(p) * 2, k=min(3, len(p) - 1))
    C = np.array(splev(np.linspace(0, 1, n), tck)).T; t_, nv = quadros(C); ds = np.arange(0, 90, .5); e = []
    for c, nn in zip(C, nv):
        r = []
        for sg in (1, -1):
            q = c[None] + sg * ds[:, None] * nn[None]; a = amostra(A_, q[:, 0], q[:, 1])
            r.append(ds[np.argmax(a < .5)] if (a < .5).any() else 99)
        e.append(r)
    return C, t_, nv, np.array(e)


def reamostrar(P, passo=.5):
    """curva suave passando pelos pontos P, com amostras a cada `passo` px."""
    tck, _ = splprep(np.asarray(P, float).T, s=0, k=min(3, len(P) - 1))
    q = np.array(splev(np.linspace(0, 1, 4000), tck)).T
    s_ = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    u = np.arange(0, s_[-1], passo)
    return np.c_[np.interp(u, s_, q[:, 0]), np.interp(u, s_, q[:, 1])]


rr = np.random.default_rng(5)
OW, OH = W0 + 2 * PADX, PADT + H0 + PADB
ruido = rr.standard_normal((OH, OW)).astype(np.float32)
grao = 128 + ndi.gaussian_filter(rr.standard_normal(ruido.shape).astype(np.float32), 6) * 9 + np.clip(ndi.gaussian_filter(ruido, .9) * 3 - 1.35, 0, 1) * 38
grao -= np.clip(-ndi.gaussian_filter(rr.standard_normal(ruido.shape).astype(np.float32), .9) * 3 - 1.4, 0, 1) * 40
grao = np.clip(grao + ndi.gaussian_filter(ruido, .6) * 12, 0, 255).astype(np.uint8)
del ruido
GRAO = skia.Image.fromarray(np.dstack([grao, grao, grao, np.full(grao.shape, 255, np.uint8)]), colorType=skia.kRGBA_8888_ColorType)
del grao
MUSGO = [skia.Image.open(str(PECAS / f'musgo_{k}.png')) for k in 'ab']
t = np.zeros((OH, OW, 4), np.float32); t[PADT:PADT + H0, PADX:PADX + W0] = src
rng = np.random.default_rng(11)


CORES_RAIZ = (CLARO, MEIO, ESCURO)
CORES_GALHO = (np.array([163, 129, 108]) / 255, np.array([151, 119, 100]) / 255, np.array([128, 100, 87]) / 255)   # como a casca dos galhos da ilustração


def casca(Cn, hn, rng, sulcos=1., musgo=1., contorno=(0, .18), cores=CORES_RAIZ, risco=1.):
    """desenha um trecho de casca ao longo da linha central Cn (px da peça) com meia-largura hn.
    Devolve a camada RGBA (float, 0-255) do retângulo que a contém e o canto desse retângulo."""
    N = len(Cn); tn, nn = quadros(Cn); hJ = hn[:max(2, N // 20)].mean()
    m_ = hn.max() + INKW * 2 + 6
    ox, oy = int(max(Cn[:, 0].min() - m_, 0)), int(max(Cn[:, 1].min() - m_, 0))
    ex, ey = int(min(Cn[:, 0].max() + m_, OW)), int(min(Cn[:, 1].max() + m_, OH))
    lado = 1. if nn[0] @ LUZ > 0 else -1.                                   # qual lado (+nn ou -nn) recebe a luz
    sf = skia.Surface(ex - ox, ey - oy); cv = sf.getCanvas(); cv.clear(skia.Color4f(0, 0, 0, 0).toColor()); cv.translate(-ox, -oy)
    Ae, Be = Cn + nn * hn[:, None], Cn - nn * hn[:, None]
    cv.save(); cv.clipPath(path_from(np.vstack([Ae, Be[::-1]]), True), doAntiAlias=True)
    for k in range(0, N - 1, 2):                                            # casca: do lado claro para o escuro
        cl, es = (Ae[k], Be[k]) if lado > 0 else (Be[k], Ae[k])
        g = skia.GradientShader.MakeLinear([skia.Point(*cl), skia.Point(*es)], [col4(c_).toColor() for c_ in cores], [0, .45, 1])
        p_ = skia.Paint(AntiAlias=False); p_.setShader(g)
        cv.drawPath(path_from(np.array([Ae[k], Ae[min(k + 3, N - 1)], Be[min(k + 3, N - 1)], Be[k]]), True), p_)
    pg = skia.Paint(); pg.setShader(GRAO.makeShader(skia.TileMode.kClamp, skia.TileMode.kClamp)); pg.setBlendMode(skia.BlendMode.kOverlay)
    cv.drawRect(skia.Rect(ox, oy, ex, ey), pg)
    for f in range(int(hJ / 1.6 * sulcos * risco)):                         # sulcos ao longo do trecho
        v = rng.uniform(-.9, .9); a = rng.uniform(0, .7); b = min(.86, a + rng.uniform(.08, .6) / max(sulcos, 1) ** (.5 if risco >= 1 else 1))
        ia, ib = int(a * (N - 1)), int(b * (N - 1))
        if ib - ia < 12: continue
        wob = ndi.gaussian_filter1d(rng.standard_normal(ib - ia), 25) * 1.8
        P_ = Cn[ia:ib] + nn[ia:ib] * (v * np.maximum(hn[ia:ib] - INKW - 1, 0) + wob)[:, None]
        ink(cv, P_[::3], rng.uniform(1.6, 3.6) * (1.3 if v * lado < 0 else 1) * np.clip(hJ / 40, .6, 1.1) * np.sqrt(hn[(ia + ib) // 2] / hJ), rng,
            taper=(.3, .4), shade_side=False, color=INK * 1.15, alpha=rng.uniform(.6, .95))
    L_ = N / 2
    for f in range(int(L_ * hJ / 90 * risco ** .5)):                         # tracinhos no sentido do veio
        k = int(rng.uniform(0, .9) * (N - 1)); v = rng.uniform(-.85, .85)
        p0 = Cn[k] + nn[k] * v * max(hn[k] - INKW - 1, 0); an = np.arctan2(tn[k, 1], tn[k, 0]) + rng.normal(0, .12)
        p1 = p0 + np.array([np.cos(an), np.sin(an)]) * rng.uniform(5, 14) * min(1, hn[k] / hJ + .3)
        cv.drawLine(*p0, *p1, paint(INK * 1.3, rng.uniform(.35, .7), stroke=rng.uniform(1, 1.9)))
    for f in range(int(hJ / 14 * musgo)):                                   # um pouco de musgo perto da base, no lado da luz
        k = int(rng.uniform(.02, .3) * (N - 1)); im_ = MUSGO[f % 2]; w_ = hn[k] * rng.uniform(.7, 1.1); h_ = w_ * im_.height() / im_.width()
        c_ = Cn[k] + nn[k] * lado * hn[k] * rng.uniform(.15, .4)
        cv.save(); cv.translate(*c_); cv.rotate(np.degrees(np.arctan2(tn[k, 1], tn[k, 0])))
        pm = skia.Paint(AntiAlias=True); pm.setAlphaf(.85)
        cv.drawImageRect(im_, skia.Rect(-w_ / 2, -h_ / 2, w_ / 2, h_ / 2), skia.SamplingOptions(skia.FilterMode.kLinear), pm); cv.restore()
    P_ = Cn + nn * (.45 * lado * np.maximum(hn - INKW, 0))[:, None]         # luz no lombo
    cv.drawPath(path_from(P_[:int(N * .85)], False), paint(np.array([.95, .82, .7]), .18, stroke=max(2, hJ * .18), blur=hJ * .1))
    cv.restore()
    for sg in (1, -1):                                                      # contorno, afinando até a ponta
        Pb = Cn + sg * nn * np.maximum(hn - INKW / 2 * np.clip(hn / INKW, 0, 1), 0)[:, None]
        ink(cv, Pb[::2], INKW * (1.15 if sg * lado < 0 else .95), rng, taper=contorno, shade_side=False, color=INK, var=.15, smooth=False)
    return sf.toarray(colorType=skia.kRGBA_8888_ColorType).astype(np.float32), ox, oy


def por_cima(ys, xs, cor, al):
    """compõe (cor 0-255, alfa 0-1) por cima de t nos pixels (ys, xs)."""
    ta = t[ys, xs, 3] / 255; oa = al + ta * (1 - al)
    t[ys, xs, :3] = (cor * al[:, None] + t[ys, xs, :3] * (ta * (1 - al))[:, None]) / np.maximum(oa, 1e-6)[:, None]
    t[ys, xs, 3] = oa * 255


def enevoa(cor, al, x, nev):
    """clareia para a névoa e some entre as frações nev[0] e nev[1] do galho (nev[2]: quanto clareia)."""
    a_, b_, k_ = nev
    cor = cor + (NEVOA * 255 - cor) * (k_ * suave((x - a_ + .1) / (b_ - a_ + .1)))[:, None]
    return cor, al * (1 - suave((x - a_) / (b_ - a_)))


def trocar_ponta(pts, j_em, faz_caminho, nevoa=None):
    """mede um contraforte/galho da ilustração e troca a ponta a partir do ponto j_em (ou de onde ele se solta)
    pelo trecho que faz_caminho(cJ, tgJ, hJ) devolve: (linha central, meia-largura, kwargs de casca)."""
    C, tg, nv, e = medir(pts)
    if j_em is None: j = min(int(np.argmax((e[:, 0] < 60) & (e[:, 1] < 60))) + 4, 150)   # onde o contraforte se soltou
    else: j = int(np.argmin(np.hypot(*(C - j_em).T)))
    hJ = (e[j, 0] + e[j, 1]) / 2; cJ = C[j] + nv[j] * (e[j, 0] - e[j, 1]) / 2
    Cn, hn, kw = faz_caminho(cJ + OFF, tg[j], hJ)
    tn, nn = quadros(Cn); s = np.r_[0, np.cumsum(np.hypot(*np.diff(Cn, axis=0).T))]
    lay, ox, oy = casca(Cn, hn, rng, **kw)
    ly, lx = np.nonzero(lay[..., 3] > 0); ys, xs = ly + oy, lx + ox
    _, ii = cKDTree(Cn).query(np.c_[xs, ys]); sp = s[ii]
    borda = np.abs(((np.c_[xs, ys] - Cn[ii]) * nn[ii]).sum(1)) > hn[ii] - INKW - 1
    w = np.where(borda, suave(sp / 6), suave((sp - 8) / 45))
    w = np.where(t[ys, xs, 3] < 128, 1., w)
    Cs = C + OFF; _, io = cKDTree(Cs).query(np.c_[xs, ys]); dno = ((np.c_[xs, ys] - Cs[io]) * nv[io]).sum(1)
    w = np.where((io >= j) & (np.abs(dno) > np.where(dno > 0, e[io, 0], e[io, 1]) - INKW - 3), 1., w)
    cor = lay[ly, lx, :3]; al = lay[ly, lx, 3] / 255
    if nevoa is not None:                                                   # ponta que some na névoa
        cor, al = enevoa(cor, al, sp / s[-1], nevoa)
    if nevoa is None:                                                       # raízes: como antes
        la = al * w
        t[ys, xs, :3] = t[ys, xs, :3] * (1 - la[:, None]) + cor * la[:, None]
        t[ys, xs, 3] = np.maximum(t[ys, xs, 3], lay[ly, lx, 3] * np.where(sp < 20, 1, w))
    else:
        por_cima(ys, xs, cor, al * w)
    # apaga o que sobrou da ponta original fora do trecho novo
    mg = 40 if nevoa is None else 90
    x0_, y0_ = int(Cs[j:, 0].min() - mg), int(Cs[j:, 1].min() - mg); x1_, y1_ = int(Cs[j:, 0].max() + mg), int(Cs[j:, 1].max() + mg)
    yy, xx = np.mgrid[y0_:y1_, x0_:x1_]; Pp = np.c_[xx.ravel(), yy.ravel()].astype(float)
    _, i2 = cKDTree(Cs).query(Pp); rel = Pp - Cs[i2]; dnn = (rel * nv[i2]).sum(1); dt = (rel * tg[i2]).sum(1)
    folga = 2 + (0 if nevoa is None else 26 * suave((i2 - j) / max(len(C) - 1 - j, 1)))   # o corte reto dos galhos se abre na ponta
    velho = (i2 > j + (3 if nevoa is None else 14)) & (np.abs(dnn) < np.where(dnn > 0, e[i2, 0], e[i2, 1]) + folga) & ((i2 < len(C) - 1) | (dt < (14 if nevoa is None else 34)))
    if nevoa is not None:                                                   # e o resto do corte, que se abre além da ponta
        dj = ((Pp - Cs[j]) * tg[j]).sum(1); dl, _ = cKDTree(Cs[j:]).query(Pp)
        velho |= (dj > 25) & (dl < e[j:].max() + 45)
    cobre = np.zeros(len(Pp), bool); qy, qx = yy.ravel() - oy, xx.ravel() - ox
    dentro = (qy >= 0) & (qx >= 0) & (qy < lay.shape[0]) & (qx < lay.shape[1])
    cobre[dentro] = lay[qy[dentro], qx[dentro], 3] > 8
    apaga = velho & ~cobre
    t[yy.ravel()[apaga], xx.ravel()[apaga], 3] = 0
    emendas.append(cJ + OFF)
    return Cn, hn, s


def caminho_raiz(rumo, Lout, curva):
    def f(cJ, tgJ, hJ):
        N = int(Lout * 2); s = np.linspace(0, Lout, N); x = s / Lout
        th0 = np.arctan2(tgJ[1], tgJ[0]); dth = (np.arctan2(rumo[1], rumo[0]) - th0 + np.pi) % (2 * np.pi) - np.pi
        th = th0 + dth * suave(x * 1.25) + curva * np.sin(np.pi * x) * x
        Cn = cJ + np.c_[np.cumsum(np.cos(th)), np.cumsum(np.sin(th))] * (Lout / N)
        tn, nn = quadros(Cn)
        lat = ndi.gaussian_filter1d(rng.standard_normal(N), N / 10); lat = lat / max(np.abs(lat).max(), 1e-6) * hJ * .25 * suave(x * 3)
        Cn = Cn + nn * lat[:, None]
        bojo = 1 + .1 * ndi.gaussian_filter1d(rng.standard_normal(N), N / 18) / .25 * suave(x * 3) * (1 - x)
        hn = hJ * np.clip(1 - x, 0, 1) ** .62 * np.clip(bojo, .8, 1.25) + .4
        return Cn, hn, {}
    return f


def caminho_galho(pontos, garfo_em):
    def f(cJ, tgJ, hJ):
        Cn = reamostrar([cJ, cJ + tgJ * 30] + [np.array(p) + OFF for p in pontos])
        N = len(Cn); x = np.linspace(0, 1, N); tn, nn = quadros(Cn)
        lat = ndi.gaussian_filter1d(rng.standard_normal(N), N / 14); lat = lat / max(np.abs(lat).max(), 1e-6) * hJ * .15 * suave(x * 4)
        Cn = Cn + nn * lat[:, None]
        bojo = 1 + .07 * ndi.gaussian_filter1d(rng.standard_normal(N), N / 25) / .2 * suave(x * 4)
        hn = hJ * (1 - .5 * x ** 1.1) * np.clip(bojo, .85, 1.2) * (1 - .16 * suave((x - garfo_em) / .08)) + .4
        return Cn, hn, dict(sulcos=N / 900, musgo=.6, contorno=(0, .05), cores=CORES_GALHO, risco=.5)
    return f


def garfo(Cm, hm, sm, frac, pontos, nevoa_ini):
    """forquilha que nasce de dentro do galho (Cm, hm) na fração frac e passa pelos pontos; some na névoa junto com ele."""
    k = int(frac * (len(Cm) - 1)); tm, nm = quadros(Cm)
    alvo = np.array(pontos[0]) + OFF; d0 = alvo - Cm[k]; lado = np.sign(d0 @ nm[k])
    base = Cm[k] + nm[k] * lado * hm[k] * .25
    dir0 = tm[k] * .8 + nm[k] * lado * .6; dir0 /= np.hypot(*dir0)
    Cn = reamostrar([base, base + dir0 * hm[k] * .9] + [np.array(p) + OFF for p in pontos])
    N = len(Cn); x = np.linspace(0, 1, N); s = np.r_[0, np.cumsum(np.hypot(*np.diff(Cn, axis=0).T))]
    h0 = hm[k] * .66; hn = h0 * (1 - .5 * x ** 1.1) + .4
    lay, ox, oy = casca(Cn, hn, rng, sulcos=N / 900, musgo=0, contorno=(0, .05), cores=CORES_GALHO, risco=.5)
    tn, nn = quadros(Cn)
    ly, lx = np.nonzero(lay[..., 3] > 0); ys, xs = ly + oy, lx + ox
    _, ii = cKDTree(Cn).query(np.c_[xs, ys]); sp = s[ii]
    borda = np.abs(((np.c_[xs, ys] - Cn[ii]) * nn[ii]).sum(1)) > hn[ii] - INKW - 1
    dm, im = cKDTree(Cm).query(np.c_[xs, ys]); dentro = dm < hm[im] - INKW - 2       # ainda por dentro do galho-mãe
    w = np.where(dentro, np.where(borda, .5 * suave((sp - hm[k]) / 40), suave((sp - 4) / (hm[k] * .9))), 1.)
    cor = lay[ly, lx, :3]; al = lay[ly, lx, 3] / 255
    x_ = (sm[k] + sp) / sm[-1]
    cor, al = enevoa(cor, al, x_, nevoa_ini)
    por_cima(ys, xs, cor, al * w)
    return Cn, hn, s


pontas, linhas_galho, emendas, bracos = {}, {}, [], []
for nome, (pts, rumo, Lout, curva) in RAIZES.items():
    Cn, hn, s = trocar_ponta(pts, None, caminho_raiz(rumo, Lout, curva))
    pontas[nome] = (Cn[::max(1, len(Cn) // 24)] - OFF - [600, 1140]).tolist()   # linha central, relativa ao pé do tronco (px)
NEV = (.34, .98, .6)                                                        # onde a névoa começa e acaba (fração do galho) e quanto clareia
for nome, (pts, j_em, pontos, garfos) in GALHOS.items():
    Cn, hn, s = trocar_ponta(pts, j_em, caminho_galho(pontos, garfos[0][0] if garfos else 2.), nevoa=NEV)
    linhas_galho[nome] = (Cn[:int(len(Cn) * NEV[0]):max(1, len(Cn) // 40)] - OFF - [600, 1140]).tolist()
    bracos.append((Cn, hn, 0., s[-1]))
    for frac, pg_ in garfos:
        Cf, hf, _ = garfo(Cn, hn, s, frac, pg_, NEV)
        bracos.append((Cf, hf, s[int(frac * (len(Cn) - 1))], s[-1]))


# fecha frestas de fundo que sobram na emenda entre o contorno da ilustração e o contorno novo
for c_ in emendas:
    y0_, x0_ = int(c_[1] - 70), int(c_[0] - 70); bl = t[y0_:y0_ + 140, x0_:x0_ + 140]
    cheio_ = bl[..., 3] > 128; fecha = ndi.binary_closing(cheio_, iterations=3) & ~cheio_
    bl[fecha, :3] = INK * 255; bl[fecha, 3] = 255

# ---------------- copa ----------------
a = np.array(Image.open(SRC / 'copa_original.png').convert('RGBA')).astype(np.float32)
m = a[..., 3] > 40
lab, n = ndi.label(ndi.binary_dilation(m, iterations=4))
sizes = ndi.sum(m, lab, range(1, n + 1))
a[..., 3] *= (lab == 1 + int(np.argmax(sizes)))            # só a copa; pássaros e folhas soltas saem
rgb = a[..., :3] / 255
H_, W_ = m.shape

# encaixe: o ponto onde os galhos da copa se juntam (embaixo, no meio) vai onde o tronco se divide
col = np.nonzero(m[:, W_ // 2 - 40:W_ // 2 + 40].any(1))[0]
ay = col.max() - 40; ax = W_ / 2
esc_t = TRONCO['largura'] / 1167                       # unidades por px da imagem do tronco
gy = TRONCO['base'][1] - (TRONCO_PE[1] - TRONCO_GALHOS) * esc_t
esc_c = COPA_W / W_
x0, y0 = TRONCO['base'][0] - ax * esc_c, gy - ay * esc_c

# galhos da copa: mesma cor média da casca do tronco, para parecer a mesma árvore
mar = (rgb[..., 0] > rgb[..., 1] + .04) & (rgb[..., 1] > rgb[..., 2]) & (a[..., 3] > 200) & ~((rgb[..., 0] > .78) & (rgb[..., 2] < .45))
lum = rgb @ np.array([.3, .55, .15])
galho = mar | ((lum < .2) & (a[..., 3] > 60) & ndi.binary_dilation(mar, iterations=6))   # casca e o nanquim em volta
buraco = ndi.binary_fill_holes(ndi.binary_closing(a[..., 3] > 40, iterations=3)) & (a[..., 3] <= 40)
TINTA = rgb[(lum < .12) & (a[..., 3] > 240)].mean(0)
tm_ = np.array(tr)[600:900, 450:750]; tm_ = tm_[tm_[..., 3] > 200][:, :3].mean(0) / 255
if mar.any():
    rgb[mar] = np.clip(rgb[mar] * (tm_ / rgb[mar].mean(0)), 0, 1)
# frutos amarelos: acha, guarda o centro (para brilhar à noite) e puxa a cor para um dourado mais discreto
fr = (rgb[..., 0] > .78) & (rgb[..., 1] > .62) & (rgb[..., 2] < .45) & (a[..., 3] > 200)
lf, nf = ndi.label(fr)
cent = np.array(ndi.center_of_mass(fr, lf, range(1, nf + 1))) if nf else np.zeros((0, 2))
frs = ndi.gaussian_filter(fr.astype(np.float32), 1.)[..., None]
rgb = rgb * (1 - .65 * frs) + frs * .65 * np.array([.74, .66, .34])
# volume: luz dourada vinda do noroeste, sombra azulada embaixo e à direita
yy, xx = np.mgrid[0:H_, 0:W_]
u = (xx / W_ - .5) * .8 + (yy / H_ - .45) * 1.1
lit = np.clip(-u, 0, 1)[..., None]; dk = np.clip(u, 0, 1)[..., None]
rgb = rgb * (1 - .38 * dk * np.array([1, .9, .78])) + lit * .1 * np.array([1, .92, .6])
rgb = rgb * (1 - .18 * np.clip((yy / H_ - .7) / .25, 0, 1))[..., None]

# ---------------- folhas nos galhos ----------------
# De perto, sem a copa, os galhos do chão levam moitas recortadas da própria copa (mesmo traço, mesma luz), menores,
# que somem na névoa junto com eles: a árvore continua viva e a copa parece começar lá em cima.
lum_c = rgb @ np.array([.3, .55, .15])
tinta_c = (lum_c < .18) & (a[..., 3] > 60)
moita = (a[..., 3] > 200) & ~tinta_c & ~mar
lab_m, n_m = ndi.label(moita)
tam = ndi.sum(moita, lab_m, range(1, n_m + 1))
SPR = []
for i, sl in enumerate(ndi.find_objects(lab_m)):
    if not 1200 < tam[i] < 5200: continue
    h_, w_ = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
    if tam[i] / (h_ * w_) < .55 or sl[0].start < 8 or sl[1].start < 8 or sl[0].stop > H_ - 8 or sl[1].stop > W_ - 8: continue
    y0s, x0s = sl[0].start - 7, sl[1].start - 7; y1s, x1s = sl[0].stop + 7, sl[1].stop + 7
    cm_ = lab_m[y0s:y1s, x0s:x1s] == i + 1
    mk = cm_ | (ndi.binary_dilation(cm_, iterations=6) & tinta_c[y0s:y1s, x0s:x1s])
    sp_ = np.dstack([np.clip(rgb[y0s:y1s, x0s:x1s], 0, 1) * 255, a[y0s:y1s, x0s:x1s, 3] * mk])
    SPR.append(sp_.astype(np.float32))
rf = np.random.default_rng(23)
ESC_F = 1167 / TRONCO['largura'] * COPA_W / W_ * .55                     # px da peça por px da copa (moitas a 55%)
sff = skia.Surface(t.shape[1], t.shape[0]); cvf = sff.getCanvas(); cvf.clear(skia.Color4f(0, 0, 0, 0).toColor())
lugares = []
for Cb, hb, s0, Lb in bracos:
    sb = np.r_[0, np.cumsum(np.hypot(*np.diff(Cb, axis=0).T))]; tb, nb = quadros(Cb)
    pos = max(0., .36 * Lb - s0) + rf.uniform(0, 40)
    while pos < sb[-1]:
        k = min(int(np.searchsorted(sb, pos)), len(Cb) - 1); xf = (s0 + sb[k]) / Lb
        al_ = 1 - suave((xf - .4) / .6)
        if al_ < .05: break
        for _ in range(2):
            sp_ = SPR[rf.integers(len(SPR))]; e_ = ESC_F * rf.uniform(.8, 1.2)
            c_ = Cb[k] + nb[k] * rf.choice([-1, 1]) * rf.uniform(.1, 1.) * (hb[k] + sp_.shape[0] * e_ * .2) + tb[k] * rf.uniform(-30, 30)
            yw = TRONCO['base'][1] + (c_[1] + sp_.shape[0] * e_ * .5 - OFF[1] - 1140) * TRONCO['largura'] / 1167
            if yw > 1004: continue                                         # não cobre as torres dos palácios
            lugares.append((c_[1], c_, sp_, e_, al_, NEV[2] * suave((xf - .3) / .7), rf.uniform(-.25, .25), rf.random() < .5))
        pos += rf.uniform(95, 140)
mains = [(Cb, s0, Lb) for Cb, hb, s0, Lb in bracos if s0 == 0]          # os cinco galhos, da esquerda para a direita
for (C1, _, L1), (C2, _, L2) in zip(mains[:-1], mains[1:]):              # moitas entre um galho e o vizinho fecham a copa
    s1 = np.r_[0, np.cumsum(np.hypot(*np.diff(C1, axis=0).T))]; s2 = np.r_[0, np.cumsum(np.hypot(*np.diff(C2, axis=0).T))]
    for xf in np.arange(.44, .92, .07):
        p1 = C1[min(int(np.searchsorted(s1, xf * L1)), len(C1) - 1)]; p2 = C2[min(int(np.searchsorted(s2, xf * L2)), len(C2) - 1)]
        nq = int(np.hypot(*(p2 - p1)) // 170)
        for q in range(nq):
            sp_ = SPR[rf.integers(len(SPR))]; e_ = ESC_F * rf.uniform(.8, 1.2)
            c_ = p1 + (p2 - p1) * (q + 1) / (nq + 1) + rf.normal(0, 25, 2)
            yw = TRONCO['base'][1] + (c_[1] + sp_.shape[0] * e_ * .5 - OFF[1] - 1140) * TRONCO['largura'] / 1167
            al_ = 1 - suave((xf - .4) / .6)
            if yw > 1004 or al_ < .05: continue
            lugares.append((c_[1], c_, sp_, e_, al_, NEV[2] * suave((xf - .3) / .7), rf.uniform(-.25, .25), rf.random() < .5))
for _, c_, sp_, e_, al_, hz, ang, flip in sorted(lugares, key=lambda q: q[0]):   # de cima para baixo: as de baixo ficam na frente
    im_ = sp_.copy(); im_[..., :3] += (NEVOA * 255 - im_[..., :3]) * hz
    img = skia.Image.fromarray(np.ascontiguousarray(np.clip(im_, 0, 255).astype(np.uint8)), colorType=skia.kRGBA_8888_ColorType)
    w_, h_ = sp_.shape[1] * e_, sp_.shape[0] * e_
    cvf.save(); cvf.translate(*c_); cvf.rotate(np.degrees(ang))
    if flip: cvf.scale(-1, 1)
    pm = skia.Paint(AntiAlias=True); pm.setAlphaf(float(al_))
    cvf.drawImageRect(img, skia.Rect(-w_ / 2, -h_ / 2, w_ / 2, h_ / 2), skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kNone), pm)
    cvf.restore()
lf_ = sff.toarray(colorType=skia.kRGBA_8888_ColorType).astype(np.float32)
ys, xs = np.nonzero(lf_[..., 3] > 0)
por_cima(ys, xs, lf_[ys, xs, :3], lf_[ys, xs, 3] / 255)
del lf_, sff
print('moitas nos galhos:', len(lugares), 'de', len(SPR), 'recortes')

# recorta a peça e grava onde fica o pé do tronco
al_ = t[..., 3] > 2
ry, rx = np.nonzero(al_.any(1))[0], np.nonzero(al_.any(0))[0]
cy0, cy1, cx0, cx1 = max(ry[0] - 4, 0), min(ry[-1] + 5, OH), max(rx[0] - 4, 0), min(rx[-1] + 5, OW)
t = t[cy0:cy1, cx0:cx1]
PE = (600 + PADX - cx0, 1140 + PADT - cy0)                                  # pé do tronco em tronco.png (px)
json.dump({'escala_px': 1167, 'raizes': pontas, 'galhos': linhas_galho}, open(PECAS / 'raizes.json', 'w'))
json.dump({'pe': [int(PE[0]), int(PE[1])], 'escala_px': 1167, 'galhos_y': int(PE[1] - (1140 - 450))}, open(PECAS / 'tronco.json', 'w'))
Image.fromarray(np.clip(t, 0, 255).astype(np.uint8), 'RGBA').save(PECAS / 'tronco.png', optimize=True)
print('tronco:', t.shape[1], 'x', t.shape[0], 'pé em', PE)

# Encaixe com o tronco. O toco da copa (onde os galhos dela se juntam, embaixo e no meio) e o começo desses galhos
# saem; no lugar, por entre as folhas da frente, aparece o próprio tronco do chão com os cinco galhos dele. Assim
# não há duas árvores sobrepostas quando a copa some de perto. Os vãos entre as folhas viram folhagem funda e
# escura, para os galhos novos do chão (que seguem por baixo da copa) não aparecerem pelos buracos.
ZONA = [(520, 1024), (520, 842), (588, 802), (640, 792), (700, 764), (760, 748), (820, 772), (878, 800), (930, 826), (985, 852), (1010, 1024)]
zm = Image.new('L', (W_, H_), 0); ImageDraw.Draw(zm).polygon(ZONA, fill=255); zona = np.array(zm) > 0
alt = ndi.gaussian_filter(t[..., 3] / 255, 2.)
tx = (x0 + (xx + .5) * esc_c - TRONCO['base'][0]) / esc_t + PE[0]
ty = (y0 + (yy + .5) * esc_c - TRONCO['base'][1]) / esc_t + PE[1]
chao = ndi.map_coordinates(alt, [ty, tx], order=1, cval=0) > .45             # onde o tronco/galhos do chão ficam
folha = (a[..., 3] > 200) & ~galho & ~buraco
_, (iy, ix) = ndi.distance_transform_edt(~folha, return_indices=True)
fundo = np.roll(rgb[iy, ix], (23, 37), axis=(0, 1))
fundo = ndi.gaussian_filter(fundo, (1.2, 1.2, 0)) * np.array([.46, .54, .56])
gz = galho & zona
troca = gz | buraco
abre = troca & zona & chao
enche = troca & ~abre
d_in = ndi.distance_transform_edt(zona)
tt = np.where(gz, suave(d_in / 14), 1.)                                       # o galho velho escurece até sumir na borda da zona
rgb[enche] = rgb[enche] * (1 - tt[enche][:, None]) + fundo[enche] * tt[enche][:, None]
a[..., 3][enche] = 255
a[..., 3][abre] = a[..., 3][abre] * (1 - tt[abre])
rgb[abre] = np.where((tt[abre] < 1)[:, None], rgb[abre] * (1 - tt[abre][:, None]) + fundo[abre] * tt[abre][:, None], rgb[abre])
borda_f = (ndi.distance_transform_edt(~gz) <= 2.6) & ~troca & (a[..., 3] > 0)  # folhas que encostavam no galho apagado
rgb[borda_f] = rgb[borda_f] * .15 + TINTA * .85
a[..., :3] = np.clip(rgb, 0, 1) * 255
Image.fromarray(a.astype(np.uint8), 'RGBA').save(SITE / 'fx' / 'arvore.webp', 'WEBP', quality=90, method=6)

# ordem em que a copa some ao aproximar: moita por moita, de perto do tronco para fora (com um pouco de sorte no
# meio). Cada moita (área de folha cercada pelo nanquim) leva um valor só; o contorno e o resto vão com a moita
# mais próxima. O visualizador lê fx/arvore_ordem.png (meia resolução) e apaga o que fica abaixo do limiar.
lum_f = rgb @ np.array([.3, .55, .15])
fol = (a[..., 3] > 200) & ~((lum_f < .18) & (a[..., 3] > 60)) & ~mar
lab_o, n_o = ndi.label(fol)
tam_o = np.r_[0, ndi.sum(fol, lab_o, range(1, n_o + 1))]
raio = np.hypot((xx - ax) / (W_ * .5), (yy - ay) / (H_ * .62)); raio = np.clip(raio / raio[a[..., 3] > 40].max(), 0, 1)
ro = np.random.default_rng(7)
val_o = .82 * np.r_[0, ndi.mean(raio, lab_o, range(1, n_o + 1))] + .18 * ro.uniform(0, 1, n_o + 1)
grande = (lab_o > 0) & (tam_o[lab_o] > 200)
_, (iy, ix) = ndi.distance_transform_edt(~grande, return_indices=True)
ordem = val_o[lab_o[iy, ix]] + .05 * (lambda z: z / z.std())(ndi.gaussian_filter(ro.standard_normal((H_, W_)), 6))
vis = a[..., 3] > 40
ordem = np.clip((ordem - ordem[vis].min()) / (ordem[vis].max() - ordem[vis].min()), 0, 1)
Image.fromarray((ordem * 255).astype(np.uint8)).resize((W_ // 2, H_ // 2), Image.BILINEAR).save(SITE / 'fx' / 'arvore_ordem.png', optimize=True)

glow = [[round(float(x0 + c[1] * esc_c), 1), round(float(y0 + c[0] * esc_c), 1), round(float(ordem[int(c[0]), int(c[1])]), 3)] for c in cent]
# névoa onde os galhos somem: o visualizador põe um véu claro ali quando a copa sai de cena
nevoa = []
for Cb, _, s0, Lb in bracos:
    sb = np.r_[0, np.cumsum(np.hypot(*np.diff(Cb, axis=0).T))]
    for xf in (.78, .92):
        k = int(np.argmin(np.abs((s0 + sb) / Lb - xf)))
        if (s0 + sb[k]) / Lb < xf - .05: continue
        p_ = TRONCO['base'] + (Cb[k] - OFF - [600, 1140]) * esc_t
        nevoa.append([round(float(p_[0]), 1), round(float(p_[1]), 1), round(26 + 30 * xf, 1)])
d = json.load(open(SITE / 'data.json'))
d['fx_tree'] = dict(x0=round(float(x0), 1), y0=round(float(y0), 1), w=COPA_W, h=round(H_ * esc_c, 1), glow=glow,
                    trunk=list(TRONCO['base']), anc=[TRONCO['base'][0], round(float(gy), 1)], nevoa=nevoa)
json.dump(d, open(SITE / 'data.json', 'w'), separators=(',', ':'), ensure_ascii=False)
print('peças:', len(list(PECAS.glob('*.png'))), '| frutos que brilham:', len(glow), '| copa em', d['fx_tree']['x0'], d['fx_tree']['y0'])
