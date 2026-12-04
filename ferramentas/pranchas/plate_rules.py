"""Prancha da biblioteca: regras de posicionamento numa cena de teste. Grava um PNG em ferramentas/saida/pranchas (ou na pasta passada como argumento)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import *  # noqa: E402,F403
from place import *
from skimage.measure import find_contours
from relief import mountain, hill, rock
from veg import pine, tree, bush, tuft
from water import river_system, lake
from build import house, castle, windmill, field, royal_road, trail, stone_bridge, wood_bridge
from tex import forest_mass
from plate import *
OUT = sys.argv[1] if len(sys.argv) > 1 else str(PRANCHAS)
rng = np.random.default_rng(31)
W, H = 2400, 2900
s, cv = surface_from_array(meadow_ground(W, H, rng))
title(cv, 'Regras de posicionamento', 60, 80)
R = lambda k: np.random.default_rng(500 + k)
n = 1


def panel_label(x, y, ok):
    f = skia.Font(FONT, 30)
    txt = 'certo' if ok else 'errado'
    cv.drawString(txt, x, y, f, paint(C('#3d6b3a') if ok else C('#9a2f2f')))


# ---------- 1. montanha sobre o rio ----------
caption(cv, 'Montanha encostada no rio: a pegada inteira precisa ficar longe da água, não só a base', 1200, 150, 24)
for side, ox in ((0, 0), (1, 1200)):
    rv = [(ox + 560, 190), (ox + 520, 330), (ox + 600, 470), (ox + 560, 600)]
    m = river_system(cv, [(rv, 26, 34, 7)], R(1))
    occ = Occ(W, H); occ.add('agua', m > .3)
    x, y, Wm, Hm = ox + 470, 520, 320, 250
    if side == 0:
        mountain(cv, x, y, Wm, Hm, R(2))
    else:
        fp = lambda px, py, sc: fp_mountain(px, py, Wm * sc, Hm * sc)
        got = try_place(occ, fp, x, y, Wm, ['agua'], 14, R(3))
        if got:
            px, py, sc = got
            mountain(cv, px, py, Wm * sc, Hm * sc, R(2))
            cv.drawPath(path_from(fp(px, py, sc), True), paint(C('#3d6b3a'), .0, stroke=1))
    panel_label(ox + 90, 230, side == 1)
badge(cv, n, 60, 180); n += 1

# ---------- 2. árvores na estrada ----------
caption(cv, 'Árvores e estrada: a estrada abre uma faixa livre antes de espalhar vegetação', 1200, 690, 24)
for side, ox in ((0, 0), (1, 1200)):
    road = [(ox + 80, 900), (ox + 400, 820), (ox + 750, 880), (ox + 1100, 800)]
    royal_road(cv, road, 16, R(10))
    occ = Occ(W, H); occ.add('estrada', stroke_mask(W, H, road, 16))
    area = path_from([(ox + 80, 730), (ox + 1100, 730), (ox + 1100, 1000), (ox + 80, 1000)], True)
    pts = poisson(area, 46, R(11))
    for p in pts[np.argsort(pts[:, 1])]:
        r = 16
        if side == 1 and not occ.clear_of(fp_ellipse(p[0], p[1] - r * .6, r * 1.1, r * 1.2), ['estrada'], 6):
            continue
        tree(cv, p[0], p[1], r, R(int(p[0] + p[1])))
    panel_label(ox + 90, 770, side == 1)
badge(cv, n, 60, 720); n += 1

# ---------- 3. ordem de desenho ----------
caption(cv, 'Ordem de desenho: quem está mais embaixo na folha é desenhado por último', 1200, 1080, 24)
for side, ox in ((0, 0), (1, 1200)):
    items = [(1330, 'm', ox + 500, 360, 230), (1360, 'p', ox + 420, 90, 0), (1380, 'p', ox + 560, 80, 0), (1350, 't', ox + 650, 22, 0), (1300, 'h', ox + 300, 120, 0), (1395, 'h', ox + 800, 90, 0)]
    seq = sorted(items) if side == 1 else sorted(items, key=lambda t: -t[0])
    for y, k, x, a, b in seq:
        rr = R(int(x) % 97)
        if k == 'm': mountain(cv, x, y, a, b, rr)
        elif k == 'p': pine(cv, x, y, a, rr)
        elif k == 't': tree(cv, x, y, a, rr)
        else: house(cv, x, y, a, rr, roof='telha')
    panel_label(ox + 90, 1130, side == 1)
badge(cv, n, 60, 1110); n += 1

# ---------- 4. campos e rio ----------
caption(cv, 'Campos e rio: o campo para na margem, com uma faixa de mato e sebe', 1200, 1460, 24)
for side, ox in ((0, 0), (1, 1200)):
    rv = [(ox + 300, 1480), (ox + 480, 1580), (ox + 560, 1700), (ox + 820, 1780)]
    mask = stroke_mask(W, H, rv, 34)
    occ = Occ(W, H); occ.add('agua', mask)
    margin = mask_path(mask, 14)
    for i in range(3):
        for j in range(2):
            x0, y0 = ox + 140 + i * 300, 1500 + j * 150
            q = [(x0, y0), (x0 + 290, y0 + 5), (x0 + 285, y0 + 140), (x0 + 5, y0 + 145)]
            pth = path_from(np.array(q, float), True)
            if side == 1:
                pth = minus(pth, margin)
                if pth.computeTightBounds().width() < 60: continue
                cv.save(); cv.clipPath(pth, doAntiAlias=True)
            field(cv, q, ['trigo', 'verde', 'arado', 'lavanda', 'pasto', 'trigo'][i * 2 + j], R(40 + i * 2 + j))
            if side == 1: cv.restore()
    river_system(cv, [(rv, 30, 36, 8)], R(9))
    if side == 1:
        for c in find_contours(ndi.binary_dilation(mask, iterations=16).astype(np.float32), .5):
            pts = c[::14, ::-1]
            pts = pts[(pts[:, 0] > ox + 140) & (pts[:, 0] < ox + 1040) & (pts[:, 1] > 1495) & (pts[:, 1] < 1795)]
            for p in pts:
                bush(cv, p[0], p[1] + 4, R(int(p[0])).uniform(5, 8), R(int(p[1])), tint='verão')
    panel_label(ox + 90, 1500, side == 1)
badge(cv, n, 60, 1490); n += 1

# =================== CENA DE TESTE ===================
caption(cv, 'Cena de teste montada só com as regras: cordilheira, rio com afluente, estrada com pontes, vila, campos, floresta e lago', 1200, 1880, 24)
badge(cv, n, 60, 1860); n += 1
X0, Y0, X1, Y1 = 40, 1900, 2360, 2860
frame = path_from([(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)], True)
occ = Occ(W, H)
cv.save(); cv.clipPath(frame, doAntiAlias=True)
lk = (1980, 2690, 210, 95)
rivers = [([(560, 2050), (640, 2250), (900, 2440), (1200, 2560), (1520, 2660), (1790, 2690)], 10, 40, 21),
          ([(1420, 2030), (1360, 2250), (1300, 2420), (1390, 2600)], 3, 22, 22)]
# lago primeiro (para o rio desaguar nele)
lake(cv, *lk, R(20), reeds_n=8)
rmask = river_system(cv, rivers, R(23))
lkmask = np.zeros((H, W), bool); yy, xx = np.mgrid[:H, :W]
lkmask = ((xx - lk[0]) / lk[2]) ** 2 + ((yy - lk[1]) / lk[3]) ** 2 < 1
occ.add('agua', (rmask > .3) | lkmask)
vale = (rmask > .3) | lkmask
for (cpts, *_r) in rivers:
    sx_, sy_ = cpts[0]
    vale &= np.hypot(xx - sx_, yy - sy_) > 150
occ.add('agua_vale', vale)
road = [(X0, 2520), (500, 2470), (930, 2530), (1300, 2440), (1700, 2420), (2100, 2300), (X1, 2270)]
occ.add('estrada', stroke_mask(W, H, road, 18))
sprites = []
vx, vy = 1560, 2430
# vila: casas alinhadas dos dois lados da estrada, recuadas o bastante para a pegada não tocar o leito
rc = catmull(np.array(road, float), False, 10); rn = normals(rc)
near = np.where(np.hypot(rc[:, 0] - vx, rc[:, 1] - vy) < 260)[0]
k = 0
for i in near[::2]:
    for sgn in (-1, 1):
        sz = R(440 + k).uniform(40, 54)
        off = sz * (.55 if sgn > 0 else .25) + 16
        x, y = rc[i] + rn[i] * sgn * off
        fp = lambda px, py, sc, sz=sz: fp_box(px + sz * .15, py, sz * 1.1 * sc, sz * .9 * sc)
        got = try_place(occ, fp, x, y, sz, ['agua', 'estrada', 'casa'], 4, R(460 + k), tries=4, min_scale=.85)
        if got and R(470 + k).random() < .8:
            px, py, sc = got
            occ.stamp('casa', fp(px, py, sc))
            sprites.append((py, lambda px=px, py=py, sc=sc, sz=sz, k=k: house(cv, px, py, sz * sc, R(480 + k), roof=['telha', 'telha', 'ardósia', 'palha'][k % 4], kind=['gable', 'long'][k % 2])))
        k += 1
# campos ao redor da vila (antes da estrada, recortados pela água e pela estrada)
water_m = mask_path(occ.layers['agua'], 14); road_m = mask_path(occ.layers['estrada'], 8); house_m = mask_path(occ.layers['casa'], 10) if 'casa' in occ.layers else None
kinds = ['trigo', 'verde', 'arado', 'pasto', 'trigo', 'lavanda', 'verde', 'trigo', 'arado', 'pasto']
k = 0
for i in range(-3, 3):
    for j in range(-1, 3):
        x0, y0 = vx + i * 170 + j * 25, vy - 120 + j * 120
        q = np.array([(x0, y0), (x0 + 160, y0 + 8), (x0 + 152, y0 + 112), (x0 - 4, y0 + 106)], float) + R(60 + k).normal(0, 4, (4, 2))
        if np.hypot(x0 - vx, y0 - vy) > 600:
            k += 1; continue
        pth = minus(path_from(q, True), water_m, road_m, *([house_m] if house_m is not None else []))
        if pth.computeTightBounds().width() * pth.computeTightBounds().height() < 6000: k += 1; continue
        cv.save(); cv.clipPath(pth, doAntiAlias=True); field(cv, q, kinds[k % len(kinds)], R(70 + k)); cv.restore()
        occ.layers.setdefault('campo', np.zeros((H, W), bool))
        sf = skia.Surface(W, H); c2 = sf.getCanvas(); c2.clear(skia.ColorBLACK); c2.drawPath(pth, paint(np.ones(3))); occ.add('campo', sf.toarray()[..., 0] > 127)
        k += 1
royal_road(cv, road, 18, R(24))
for (c, a, L) in crossings(road, rmask):
    stone_bridge(cv, c[0], c[1], L + 40, 30, a, R(25))
TR = [(1700, 2420), (1830, 2330), (1960, 2260), (2050, 2225)]
trail(cv, TR, 3.5, R(26))
occ.add('estrada', stroke_mask(W, H, TR, 8))
for (c, a, L) in crossings(TR, rmask):
    wood_bridge(cv, c[0], c[1], L + 26, 14, a, R(27))

# castelo na colina da direita, moinho perto dos campos
for (fn, x, y, sz, nm) in [(lambda x, y, sc: castle(cv, x, y, 140 * sc, R(500)), 2080, 2215, 140, 'castelo'),
                           (lambda x, y, sc: windmill(cv, x, y, 95 * sc, R(501)), 760, 2330, 95, 'moinho')]:
    fp = lambda px, py, sc, sz=sz: fp_box(px, py, sz * 1.5 * sc, sz * 1.1 * sc)
    got = try_place(occ, fp, x, y, sz, ['agua', 'estrada', 'casa', 'campo'], 8, R(502), min_scale=.8)
    if got:
        px, py, sc = got; occ.stamp('casa', fp(px, py, sc))
        sprites.append((py, lambda px=px, py=py, sc=sc, fn=fn: fn(px, py, sc)))
# cordilheira no topo
for k in range(20):
    t = k / 19
    x = X0 + 60 + t * (X1 - X0 - 120) + R(100 + k).normal(0, 30)
    h = 130 + 120 * np.exp(-((t - .35) / .22) ** 2) + 70 * np.exp(-((t - .8) / .12) ** 2)
    y = Y0 + 25 + h + abs(R(120 + k).normal(0, 22))
    Wm = h * 1.25
    fp = lambda px, py, sc, Wm=Wm, h=h: fp_mountain(px, py, Wm * sc, h * sc)
    got = try_place(occ, fp, x, y, Wm, ['agua_vale', 'estrada', 'casa'], 12, R(140 + k))
    if got:
        px, py, sc = got
        occ.stamp('relevo', fp(px, py, sc))
        sprites.append((py, lambda px=px, py=py, sc=sc, Wm=Wm, h=h, k=k: mountain(cv, px, py, Wm * sc, h * sc, R(160 + k), detail=.8, shadow=False)))
# colinas no pé
for k in range(14):
    x, y = R(200 + k).uniform(X0 + 80, X1 - 80), R(220 + k).uniform(2170, 2260)
    Wh, Hh = R(240 + k).uniform(150, 230), R(260 + k).uniform(45, 75)
    fp = lambda px, py, sc, Wh=Wh, Hh=Hh: fp_ellipse(px, py - Hh * sc * .45, Wh * sc * .5, Hh * sc * .6)
    got = try_place(occ, fp, x, y, Wh, ['agua', 'estrada', 'relevo', 'casa', 'campo'], 8, R(280 + k), min_scale=.6)
    if got:
        px, py, sc = got
        occ.stamp('relevo', fp(px, py, sc))
        sprites.append((py, lambda px=px, py=py, sc=sc, Wh=Wh, Hh=Hh, k=k: hill(cv, px, py, Wh * sc, Hh * sc, R(300 + k))))
# florestas: forma livre menos água, estrada, campos e casas (com folga)
blockers = [mask_path(occ.layers[nm], 16) for nm in ('agua', 'estrada', 'casa') if nm in occ.layers]
if 'campo' in occ.layers: blockers.append(mask_path(occ.layers['campo'], 6))
from water import blob_pts
for (cx, cy, rx, ry, kind, sd) in [(320, 2330, 260, 110, 'misto', 1), (2150, 2520, 190, 95, 'decídua', 2), (1620, 2560, 170, 70, 'decídua', 3), (330, 2740, 250, 85, 'outono', 4), (950, 2760, 200, 70, 'decídua', 5)]:
    fpth = minus(blob_pts(cx, cy, rx, ry, R(600 + sd), n=12)[0], *blockers)
    b = fpth.computeTightBounds()
    sprites.append((b.top() + 20, lambda p=fpth, kind=kind, sd=sd: forest_mass(cv, p, R(620 + sd), kind, 13)))
    sf = skia.Surface(W, H); c2 = sf.getCanvas(); c2.clear(skia.ColorBLACK); c2.drawPath(fpth, paint(np.ones(3))); occ.add('floresta', sf.toarray()[..., 0] > 127)
# árvores soltas e moitas no campo aberto
area = path_from([(X0 + 20, 2150), (X1 - 20, 2150), (X1 - 20, Y1 - 20), (X0 + 20, Y1 - 20)], True)
for i, p in enumerate(poisson(area, 70, R(700))):
    fp = fp_ellipse(p[0], p[1] - 10, 16, 16)
    if not occ.clear_of(fp, ['agua', 'estrada', 'casa', 'campo', 'floresta', 'relevo'], 6): continue
    rr = R(720 + i)
    if rr.random() < .55:
        sprites.append((p[1], lambda p=p, rr=rr: tree(cv, p[0], p[1], rr.uniform(12, 17), rr, tint=rr.choice(['verão', 'verão', 'escura', 'florida']))))
    elif rr.random() < .6:
        sprites.append((p[1], lambda p=p, rr=rr: bush(cv, p[0], p[1], rr.uniform(6, 9), rr)))
    else:
        sprites.append((p[1], lambda p=p, rr=rr: tuft(cv, p[0], p[1], 14, rr)))
# pedras na margem do rio (perto, mas sem entrar)
D = occ.d('agua')
cand = np.argwhere((D > 8) & (D < 16) & (yy > 2150) & (yy < Y1 - 30))
for i in R(800).choice(len(cand), 10, replace=False):
    y, x = cand[i]
    sprites.append((y, lambda x=x, y=y, i=i: rock(cv, x, y, R(820 + i).uniform(6, 11), R(840 + i))))
for y, fn in sorted(sprites, key=lambda t: t[0]):
    fn()
cv.restore()
cv.drawPath(frame, paint(INK, 1, stroke=3))
save(s, f'{OUT}/prancha_regras.jpg', rng)
print('ok', n - 1)
