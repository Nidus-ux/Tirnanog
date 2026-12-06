"""Cidades desenhadas uma a uma, por cima do mundo gerado:
- Velha Pulchritus: cidade portuária murada, com a cidade velha em ruínas do outro lado do rio;
- Kálamos: vila de rio a sudoeste de Grande Arkadia;
- Antiga Capital das Estrelas: as ruínas da grande cidade arrasada, com a mana de morte em volta;
- Vilarejo da Constelação de Draco: povoado cujas casas e vielas desenham Draco (com o cinturão de Órion no corpo), que acende à noite;
- Cidade Aventureira de Roma: o polo dos aventureiros, com a sede da guilda, a arena de provas e o acampamento das companhias;
- Grande Eldarya: a cidade feérica das quatro cortes, em volta do tronco da Árvore do Mundo, até o rio.

Lê o que preparar.py gerou (fields_base.npz, objects_base.pkl), tira a vegetação e os objetos que
ficavam no lugar das cidades, acrescenta muralhas, ruas, casas, pontes etc., e grava fields.npz e
objects.pkl, que é o que pintar.py usa. Também ajusta os rótulos e os navios ancorados em data.json.
No fim, lista os blocos que precisam ser repintados."""
import sys, json, math, pickle, zlib
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from scipy.spatial import cKDTree
from matplotlib.path import Path as MPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import SAIDA, SITE, FONTE  # noqa: E402

WD = str(SAIDA)
F = dict(np.load(f'{WD}/fields_base.npz'))
OBJ = pickle.load(open(f'{WD}/objects_base.pkl', 'rb'))
WW = 2048


def at(name, x, y, order=1):
    x = np.atleast_1d(np.asarray(x, float)); y = np.atleast_1d(np.asarray(y, float))
    return ndi.map_coordinates(F[name], [np.clip(y - .5, 0, WW - 1), np.clip(x - .5, 0, WW - 1)], order=order, mode='nearest')


def h01(ix, iy, salt):
    a = (np.asarray(ix, np.int64) * 73856093) ^ (np.asarray(iy, np.int64) * 19349663) ^ (np.int64(salt) * 83492791)
    a = (a ^ (a >> 13)) * 1274126177
    a = a ^ (a >> 16)
    return ((a & 0xFFFFFF).astype(np.float64)) / 0x1000000


NEW = []
oid = [900000]   # contador próprio, para não mexer nas sementes dos objetos do resto do mapa


def add(_k, x, y, bb, **kw):
    oid[0] += 1
    sd = int(h01(int(round(x * 16)), int(round(y * 16)), zlib.crc32(_k.encode()) % 100003) * 2 ** 30) + oid[0] % 7
    NEW.append(dict(k=_k, x=float(x), y=float(y), bb=tuple(float(v) for v in bb), seed=sd, **kw))


rng = np.random.default_rng(77)

# =====================================================================================
# Velha Pulchritus: cidade portuária murada na costa oeste, com porto, molhe e farol, e a
# cidade velha em ruínas do outro lado do rio.
# =====================================================================================

# ---------------- geometria ----------------
# margem norte do rio, de leste para oeste (rio + 3 unidades)
bank = []
for x in np.arange(338, 217, -4.):
    col = F['riv'][1295:1360, int(x)]
    ys = np.nonzero(col < 0)[0]
    yb = 1295 + ys[0] - 3.2 if len(ys) else bank[-1][1]
    bank.append((x, yb))
bank = np.array(bank)
bank[:, 1] = ndi.gaussian_filter1d(bank[:, 1], 1.2, mode='nearest')
WALL = np.vstack([[(262, 1201), (275, 1197), (288, 1194.5), (304, 1193.5), (320, 1195), (336, 1202), (349, 1214), (356, 1230),
                   (358, 1248), (355, 1266), (349, 1284), (342, 1300), (338, 1313)], bank])
# o muro termina na água: corta pontos que caem fora da terra
while at('coast', *WALL[-1])[0] < 1.5: WALL = WALL[:-1]
GATES = {'N': (304, 1193.6), 'E': (357.6, 1250), 'SE': (342, 1300),
         'S': (290., float(np.interp(290, bank[::-1, 0], bank[::-1, 1])))}   # o portão sul fica na margem

poly = np.vstack([WALL, [(200, WALL[-1][1]), (200, 1190), (262, 1190)]])
ii, jj = np.mgrid[1150:1420, 180:420]
pts = np.c_[jj.ravel() + .5, ii.ravel() + .5]
inside = MPath(poly).contains_points(pts).reshape(ii.shape) & (F['coast'][1150:1420, 180:420] > 0) & (F['riv'][1150:1420, 180:420] > 0)
CITY = np.zeros((WW, WW), bool); CITY[1150:1420, 180:420] = inside

# cidade velha (ruínas) ao sul do rio
OLDW = np.array([(222, 1362), (230, 1378), (246, 1390), (268, 1397), (292, 1394), (310, 1382), (320, 1362), (322, 1342), (318, 1330)])
opoly = np.vstack([OLDW, [(300, 1322), (262, 1326), (246, 1345), (225, 1352), (200, 1352), (200, 1362)]])
OLD = np.zeros((WW, WW), bool)
OLD[1150:1420, 180:420] = MPath(opoly).contains_points(pts).reshape(ii.shape) & (F['coast'][1150:1420, 180:420] > 0) & (F['riv'][1150:1420, 180:420] > 1)

dC = ndi.distance_transform_edt(~CITY).astype(np.float32)      # distância até a cidade, do lado de fora
dO = ndi.distance_transform_edt(~OLD).astype(np.float32)


def dpoly(p, line):
    p = np.atleast_2d(p); best = np.full(len(p), 1e9)
    for a, b in zip(line[:-1], line[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; L2 = max(d @ d, 1e-9)
        t = np.clip(((p - a) @ d) / L2, 0, 1); q = a + t[:, None] * d
        best = np.minimum(best, np.hypot(*(p - q).T))
    return best


# ---------------- rios a leste da cidade ----------------
# o riacho que atravessa a cidade sai do rio grande, como um braço dele
yy_, xx_ = np.mgrid[1225:1300, 355:425]
box = (slice(1225, 1300), slice(355, 425))
thin = np.argwhere((F['vNew'][box] < .3) & (xx_ > 380) & (yy_ > 1276))
hy, hx = thin[np.argmax(thin[:, 1])]; head = np.array([355 + hx + .5, 1225 + hy + .5])
wide = np.argwhere(F['vOld'][box] < -1.8) + [1225.5, 355.5]
tgt = wide[np.argmin(np.hypot(*(wide[:, ::-1] - head).T))][::-1]
mid = (head + tgt) / 2 + [2.0, .5]
chan = np.array([head - [1.5, 0], mid, tgt])
pts_ = np.c_[xx_.ravel() + .5, yy_.ravel() + .5]
dch = dpoly(pts_, chan).reshape(xx_.shape)
F['vNew'][box] = np.minimum(F['vNew'][box], dch - 1.3)
F['wNew'][box] = np.where(dch < 4, np.maximum(F['wNew'][box], 1.4), F['wNew'][box])
# o rio largo nasce de uma lagoa ao sul da estrada
sh = np.array([381., 1258.]); dirv = np.array([9., 4.]) / np.hypot(9, 4)
along = (xx_ + .5 - sh[0]) * dirv[0] + (yy_ + .5 - sh[1]) * dirv[1]
near = np.hypot(xx_ + .5 - sh[0], yy_ + .5 - sh[1]) < 30
F['vOld'][box] = np.where(near & (along < 0), np.maximum(F['vOld'][box], 6.), F['vOld'][box])
pc = sh + [-1., 2.5]
ang_ = np.arctan2(yy_ + .5 - pc[1], xx_ + .5 - pc[0])
rpond = 7.2 + .8 * np.sin(3 * ang_ + 1.) + .5 * np.sin(5 * ang_ + 2.)
F['vOld'][box] = np.minimum(F['vOld'][box], np.hypot(xx_ + .5 - pc[0], (yy_ + .5 - pc[1]) * 1.3) - rpond)
F['riv'][box] = np.minimum(F['vOld'][box], F['vNew'][box])
RIVFIX = (355, 1225, 425, 1300)
print('riacho ligado de', head, 'até', tgt)

# ---------------- ruas ----------------
PZ = (300., 1252.)
STREETS = [
    [GATES['N'], (303, 1206), (301, 1222), (300, 1238), (300, 1245)],
    [(300, 1258), (301, 1272), (296, 1290), GATES['S']],
    [(310, 1252), (324, 1249), (340, 1249), GATES['E']],
    [(290, 1251), (280, 1247), (268, 1243)],
    [(307, 1257), (320, 1271), (332, 1287), GATES['SE']],
    [(270.2, 1199.3), (271, 1222), (270, 1240), (266, 1258), (255, 1272), (240, 1282), (229, 1296), (225, 1312), (226, 1328),
     (225.5, float(np.interp(225.5, bank[::-1, 0], bank[::-1, 1])) + .6)],                    # rua do cais, de muro a muro
    [(296, 1290), (276, 1292), (256, 1297), (238, 1304), (229, 1312)],
    [(301, 1222), (318, 1218), (330, 1222), (334, 1229)],                                     # termina sob o paço
    [(320, 1271), (306, 1282), (296, 1290)],
    [(255, 1272), (262, 1284), (276, 1292)],
]
STREETS = [np.array(s, float) for s in STREETS]
SW = 2.0   # meia largura da rua em unidades


def nearest_on(p, line):
    best, q_ = 1e9, None
    for a, b in zip(line[:-1], line[1:]):
        d = b - a; t = np.clip(((p - a) @ d) / max(d @ d, 1e-9), 0, 1); q = a + t * d
        if np.hypot(*(p - q)) < best: best, q_ = np.hypot(*(p - q)), q
    return best, q_


# toda ponta de rua que para perto de outra rua é esticada até encostar nela (senão aparece o corte)
for k, s in enumerate(STREETS):
    for end in (0, -1):
        p = s[end]
        others = [o for j, o in enumerate(STREETS) if j != k]
        if min(nearest_on(p, o)[0] for o in others) < .3: continue
        d, q = min((nearest_on(p, o) for o in others), key=lambda t: t[0])
        if d < 7:
            STREETS[k] = np.vstack([s, q]) if end == -1 else np.vstack([q, s]); s = STREETS[k]
for s in STREETS:
    add('street', s[:, 0].mean(), s[:, 1].mean(), (s[:, 0].min() - 3, s[:, 1].min() - 3, s[:, 0].max() + 3, s[:, 1].max() + 3), pts=s.tolist(), flat=True, w=SW * 2)

# estrada do portão sudeste: segue a trilha antiga até a ponte de (460,1351)


def passes(o, *pts):
    p = np.array(o['pts'])
    return all(np.hypot(*(p - q).T).min() < 2 for q in pts)


trail = next(np.array(o['pts']) for o in OBJ if o['k'] == 'trail' and passes(o, (343, 1305), (391, 1400)))
seg = np.array([q for q in trail if q[1] > 1303])
if np.hypot(*(seg[0] - GATES['SE'])) > np.hypot(*(seg[-1] - GATES['SE'])): seg = seg[::-1]
road = np.vstack([[GATES['SE']], seg])
for o in OBJ:
    if o['k'] == 'trail' and passes(o, (460, 1351), (391, 1400)):
        t2 = np.array(o['pts']); t2 = t2[t2[:, 0] <= 461]
        if np.hypot(*(t2[0] - road[-1])) > np.hypot(*(t2[-1] - road[-1])): t2 = t2[::-1]
        road = np.vstack([road, t2])
add('road', road[:, 0].mean(), road[:, 1].mean(), (road[:, 0].min() - 3, road[:, 1].min() - 3, road[:, 0].max() + 3, road[:, 1].max() + 3), pts=road.tolist(), flat=True)
# estrada leste: do portão até o subúrbio
east = np.array([GATES['E'], (367, 1249), (379, 1247), (389, 1248.2), (394.5, 1247.2)])   # termina no moinho
add('road', east[:, 0].mean(), east[:, 1].mean(), (east[:, 0].min() - 3, east[:, 1].min() - 3, east[:, 0].max() + 3, east[:, 1].max() + 3), pts=east.tolist(), flat=True)
ROADS = [road, east]


def bridge_at(x, y, ang, main=1):
    w = float(at('wNew', x, y)[0]) if at('vNew', x, y)[0] < 1 else 2.8
    w = max(w, 1.8); Lb = 2 * (w + .6) + 3.4; r_ = Lb * .6 + 2
    add('bridge', x, y, (x - r_, y - r_, x + r_, y + r_), ang=float(ang), L=Lb, main=main, flat=True)


# ponte do portão sul para a cidade velha
col = F['riv'][1300:1340, 290]; ys = np.nonzero(col < 0)[0]
bridge_at(290, 1300 + (ys[0] + ys[-1]) / 2 + .5, math.pi / 2)
# ponte da estrada onde a trilha cruzava o rio a vau
for k in range(1, len(road)):
    if at('riv', *road[k])[0] < 0:
        a = road[k - 1]; b = road[min(k + 3, len(road) - 1)]
        bridge_at(road[k][0], road[k][1] + 1, math.atan2(b[1] - a[1], b[0] - a[0])); break
oldst = np.array([(290, 1323), (286, 1336), (276, 1352), (262, 1366), (246, 1376)])
add('street', oldst[:, 0].mean(), oldst[:, 1].mean(), (oldst[:, 0].min() - 3, oldst[:, 1].min() - 3, oldst[:, 0].max() + 3, oldst[:, 1].max() + 3), pts=oldst.tolist(), flat=True, w=3.2, worn=True)

# ---------------- cais, molhe, píeres ----------------
cpts = []
for y in np.arange(1203, 1262, 3.):
    row = F['coast'][int(y), 240:280]; xs = np.nonzero(row > 0)[0]; cpts.append((240 + xs[0] - .2, y))
quayN = np.array(cpts); quayN[:, 0] = ndi.gaussian_filter1d(quayN[:, 0], 1.5, mode='nearest')
add('quay', quayN[:, 0].mean(), quayN[:, 1].mean(), (quayN[:, 0].min() - 4, quayN[:, 1].min() - 4, quayN[:, 0].max() + 4, quayN[:, 1].max() + 4), pts=quayN.tolist(), flat=True, w=2.2)
cpts = []
for y in np.arange(1288, 1336, 3.):
    row = F['coast'][int(y), 200:240]; xs = np.nonzero(row > 0)[0]; cpts.append((200 + xs[0] - .2, y))
quayW = np.array(cpts); quayW[:, 0] = ndi.gaussian_filter1d(quayW[:, 0], 1.5, mode='nearest')
add('quay', quayW[:, 0].mean(), quayW[:, 1].mean(), (quayW[:, 0].min() - 4, quayW[:, 1].min() - 4, quayW[:, 0].max() + 4, quayW[:, 1].max() + 4), pts=quayW.tolist(), flat=True, w=2.2)
mole = np.array([(253, 1270), (247, 1264), (241, 1259), (235, 1255), (230, 1253)])
add('quay', mole[:, 0].mean(), mole[:, 1].mean(), (mole[:, 0].min() - 4, mole[:, 1].min() - 4, mole[:, 0].max() + 4, mole[:, 1].max() + 4), pts=mole.tolist(), flat=True, w=3.0, rough=True)
add('lighthouse', 229, 1253.5, (229 - 9, 1253.5 - 17, 229 + 9, 1253.5 + 3), s=12)
PIERS = [(quayN[k][0] - .8, quayN[k][1]) for k in (2, 6, 10, 14, 18)] + [(quayW[k][0] - .8, quayW[k][1]) for k in (3, 8, 13)]
for i, (x, y) in enumerate(PIERS):
    add('pier', x, y, (x - 22, y - 22, x + 22, y + 22), ang=float(math.pi + (rng.normal(0, .05))), flat=True, L=11 + 4 * (i % 2), boat=bool(i % 3 != 1))

# ---------------- muralhas, torres e portões ----------------
S_WALL = 70 / 8   # escala das peças de muralha, em unidades


def wall_line(line, broken=False, h=2.6, tower_every=24., skip=()):
    segs = []
    for a, b in zip(line[:-1], line[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float); L = np.hypot(*(b - a)); n = max(1, int(L / 6))
        for k in range(n):
            p, q = a + (b - a) * k / n, a + (b - a) * (k + 1) / n
            mid = (p + q) / 2
            if any(np.hypot(*(mid - np.asarray(g))) < 4.2 for g in skip): continue
            if at('riv', *mid)[0] < .5 or at('coast', *mid)[0] < .5: continue
            segs.append((p, q))
    for p, q in segs:
        y_ = max(p[1], q[1])
        add('wall', (p[0] + q[0]) / 2, y_, (min(p[0], q[0]) - 2, min(p[1], q[1]) - 4, max(p[0], q[0]) + 2, y_ + 1),
            A=p.tolist(), B=q.tolist(), h=h * (.85 if broken else 1), broken=broken)
    # torres nos vértices, sem ficarem coladas umas nas outras
    last = None
    for v in line:
        v = np.asarray(v, float)
        if any(np.hypot(*(v - np.asarray(g))) < 6 for g in skip): continue
        if at('coast', *v)[0] < 1 or at('riv', *v)[0] < 1: continue
        if last is not None and np.hypot(*(v - last)) < tower_every * .6: continue
        add('wtower', v[0], v[1] + .3, (v[0] - 4, v[1] - 11, v[0] + 4, v[1] + 2), s=S_WALL, roof=str(rng.choice(['telha', 'telha', 'ardósia'])),
            cone=bool(rng.random() < .7), broken=broken)
        last = v


gate_pts = [GATES['N'], GATES['E'], GATES['SE'], GATES['S']]
wall_line(WALL, skip=gate_pts)
for g in gate_pts:
    add('gate', g[0], g[1] + .4, (g[0] - 7, g[1] - 9, g[0] + 7, g[1] + 2), s=S_WALL * 1.15)
wall_line(OLDW, broken=True, h=3.2, tower_every=30)

# ---------------- edifícios notáveis ----------------
LAND = []   # áreas reservadas: (x, y, meia largura, quanto sobe, quanto desce)


def reserve(x, y, rx, up, down):
    LAND.append((x, y, rx, up, down))


add('castle', 337, 1234, (337 - 19 * 1.2, 1234 - 19 * 2.0, 337 + 19 * 1.5, 1234 + 19 * .5), s=19)   # paço do governador
reserve(340, 1234, 20, 26, 5)
add('temple', 280, 1277, (280 - 14, 1277 - 21, 280 + 19, 1277 + 6), s=19)                           # catedral
reserve(282, 1277, 15, 18, 6)
add('plaza', PZ[0], PZ[1], (PZ[0] - 13, PZ[1] - 9, PZ[0] + 13, PZ[1] + 9), rx=11.5, ry=7.5, flat=True)
reserve(PZ[0], PZ[1], 12.5, 10, 8)
add('well', PZ[0], PZ[1] + 1, (PZ[0] - 5, PZ[1] - 6, PZ[0] + 5, PZ[1] + 3), s=6.5)
COLS = ['#b5473c', '#58698c', '#d9b24a', '#5f9c8c', '#a3473b', '#7d5a8c']
for k, (dx, dy) in enumerate([(-8, -3), (-5, 4.5), (6, -4), (8, 3.5), (-1, -5.5), (2, 5.5)]):
    add('stall', PZ[0] + dx, PZ[1] + dy, (PZ[0] + dx - 4, PZ[1] + dy - 5, PZ[0] + dx + 4, PZ[1] + dy + 2), s=4.2, col=COLS[k])
add('tower', 322, 1262, (322 - 6, 1262 - 24, 322 + 7, 1262 + 3), s=16, roof='cobre', crenel=False)        # torre da guilda
reserve(322, 1262, 4, 6, 3)
add('tower', 244, 1300, (244 - 6, 1300 - 22, 244 + 7, 1300 + 3), s=14, roof='ardósia', crenel=True)      # alfândega
reserve(244, 1300, 4, 6, 3)

# ---------------- casas ----------------
SPOTS = []


def free(x, y, r):
    return all((x - a) ** 2 + ((y - b) * 1.25) ** 2 > (r + c) ** 2 for a, b, c in SPOTS)


def reserved(x, y, s):
    for (cx, cy, rx, up, down) in LAND:
        if cx - rx - s * .7 < x < cx + rx + s * .3 and cy - up < y < cy + down + s * .2: return True
    return False


def ok_house(x, y, s, mask=CITY, wall=WALL, wallgap=2.3):
    foot = np.array([(x - s * .35, y), (x + s * .75, y), (x + s * .75, y - s * .35), (x - s * .35, y - s * .35)])
    if not mask[np.clip(foot[:, 1].astype(int), 0, WW - 1), np.clip(foot[:, 0].astype(int), 0, WW - 1)].all(): return False
    if (at('coast', foot[:, 0], foot[:, 1]) < 2.0).any() or (at('riv', foot[:, 0], foot[:, 1]) < 1.6).any(): return False
    if wall is not None and dpoly(foot, wall).min() < wallgap: return False
    for s_ in STREETS + ROADS + [oldst]:
        if dpoly(foot, s_).min() < SW + .25: return False
    for q in (quayN, quayW, mole):
        if dpoly(foot, q).min() < 3: return False
    if reserved(x, y, s): return False
    return True


ROOFS = ['telha'] * 7 + ['ardósia'] * 3
nh = 0
# primeira passada: fileiras desencontradas com um pouco de desvio, que dão cara de quarteirão
for row, y in enumerate(np.arange(1199, 1346, 3.6)):
    for x in np.arange(214 + (row % 2) * 2.7, 362, 5.4):
        xx = x + rng.normal(0, .9); yy = y + rng.normal(0, .6)
        s = rng.uniform(4.4, 6.0)
        core_ = math.hypot((xx - PZ[0]) / 40, (yy - PZ[1]) / 35) < 1
        if not free(xx, yy, s * .4) or not ok_house(xx, yy, s): continue
        near_port = at('coast', xx, yy)[0] < 9
        kind = str(rng.choice(['long', 'long', 'gable']) if near_port else rng.choice(['sobrado', 'sobrado', 'gable', 'long'] if core_ else ['gable', 'gable', 'long', 'sobrado']))
        roof = 'ardósia' if near_port and rng.random() < .55 else str(rng.choice(ROOFS))
        SPOTS.append((xx, yy, s * .4)); nh += 1
        add('house', xx, yy, (xx - s * .6, yy - s * 1.6, xx + s * 1.1, yy + s * .2), s=s * (1.12 if kind == 'sobrado' else 1), roof=roof, kind=kind,
            timber=bool(rng.random() < .28), city=True)
# segunda passada: casas menores preenchendo os vãos
for k in range(9000):
    xx, yy = rng.uniform(214, 360), rng.uniform(1197, 1346)
    if not CITY[int(yy), int(xx)]: continue
    s = rng.uniform(3.9, 5.0)
    if not free(xx, yy, s * .4) or not ok_house(xx, yy, s): continue
    near_port = at('coast', xx, yy)[0] < 9
    kind = str(rng.choice(['long', 'gable']) if near_port else rng.choice(['gable', 'gable', 'long', 'sobrado']))
    roof = 'ardósia' if near_port and rng.random() < .55 else str(rng.choice(ROOFS))
    SPOTS.append((xx, yy, s * .4)); nh += 1
    add('house', xx, yy, (xx - s * .6, yy - s * 1.6, xx + s * 1.1, yy + s * .2), s=s * (1.12 if kind == 'sobrado' else 1), roof=roof, kind=kind,
        timber=bool(rng.random() < .28), city=True)
print('casas na cidade', nh)
# subúrbio a leste e casas ao longo da estrada
for k in range(140):
    if k < 80:
        xx = rng.uniform(362, 400); yy = rng.uniform(1240, 1272)
        if math.hypot(xx - 362, (yy - 1254) * 1.4) > 34: continue
    else:
        t = rng.integers(2, min(len(road), 40)); xx, yy = road[t] + rng.normal(0, 5, 2)
    s = rng.uniform(4.6, 5.8)
    foot = np.array([(xx - s * .35, yy), (xx + s * .75, yy), (xx + s * .75, yy - s * .35), (xx - s * .35, yy - s * .35)])
    if CITY[int(yy), int(xx)] or dC[int(yy), int(xx)] < 4 or (at('riv', foot[:, 0], foot[:, 1]) < 2).any() or (at('coast', foot[:, 0], foot[:, 1]) < 2).any(): continue
    if min(dpoly(foot, r_).min() for r_ in ROADS) < 2.6 or not free(xx, yy, s * .5): continue
    if at('rot', xx, yy)[0] > .1 or at('ash', xx, yy)[0] > .1: continue
    SPOTS.append((xx, yy, s * .5)); nh += 1
    add('house', xx, yy, (xx - s * .6, yy - s * 1.4, xx + s * 1.1, yy + s * .2), s=s, roof=str(rng.choice(['telha', 'telha', 'palha'])), kind=str(rng.choice(['gable', 'long'])), timber=bool(rng.random() < .3))
add('windmill', 396, 1246, (396 - 6, 1246 - 22, 396 + 14, 1246 + 3), s=14)
SPOTS.append((397, 1246, 6))
print('casas', nh)

# ---------------- cidade velha: ruínas ----------------
nr = 0
RU = [(276, 1366, 19), (300, 1352, 15), (252, 1380, 14), (236, 1366, 12), (288, 1384, 13), (262, 1348, 11), (308, 1372, 12), (244, 1356, 10), (272, 1388, 10), (296, 1338, 10)]
for (x, y, s) in RU:
    if not OLD[int(y), int(x)] or at('riv', x, y)[0] < 3: continue
    add('ruin', x, y, (x - s * .9, y - s * 1.3, x + s * .9, y + s * .3), s=s)
    SPOTS.append((x, y, s * .55)); nr += 1
for k in range(90):
    x, y = rng.uniform(222, 322), rng.uniform(1326, 1398)
    if not OLD[int(y), int(x)] or at('riv', x, y)[0] < 2.5 or not free(x, y, 2): continue
    if dpoly(np.array([[x, y]]), oldst).min() < 2.2: continue
    r = rng.random()
    if r < .45:
        add('rock', x, y, (x - 3, y - 3, x + 3, y + 2), r=float(rng.uniform(.9, 1.8)))
    elif r < .75:
        s = rng.uniform(6, 9); add('ruin', x, y, (x - s * .9, y - s * 1.3, x + s * .9, y + s * .3), s=s); nr += 1
    else:
        add('stones', x, y, (x - 7, y - 6, x + 7, y + 4), R=float(rng.uniform(3.5, 5)))
    SPOTS.append((x, y, 2.5))
print('ruínas', nr)

# =====================================================================================
# Kálamos: vila de rio a sudoeste de Grande Arkadia (o nome vem do junco das margens).
# Sem muralha: praça de feira, capela, solar fortificado, moinho d'água, duas pontes,
# ruas de terra e lavouras em volta. Usa um gerador próprio para não mexer em Pulchritus.
# =====================================================================================
rk = np.random.default_rng(91)
NEW_K0 = len(NEW)
KP = np.array([893., 1690.])                      # praça
SWK = 1.5                                         # meia largura das ruas de terra


def crossing(a, b, n=80):
    """ponto de menor 'riv' no segmento a-b (onde a rua cruza o rio) e o ângulo da ponte."""
    t = np.linspace(0, 1, n)[:, None]; p = np.asarray(a, float) + t * (np.asarray(b, float) - a)
    r = at('riv', p[:, 0], p[:, 1]); i = int(np.argmin(r)); c = p[i]
    gx = at('riv', c[0] + 1, c[1])[0] - at('riv', c[0] - 1, c[1])[0]
    gy = at('riv', c[0], c[1] + 1)[0] - at('riv', c[0], c[1] - 1)[0]
    ang = math.atan2(gy, gx)
    w = float(at('wNew', *c)[0]) if at('vNew', *c)[0] < 1 else 2.8
    Lb = 2 * (max(w, 1.8) + .6) + 3.4
    u = np.array([math.cos(ang), math.sin(ang)])
    return c, ang, c - u * Lb / 2, c + u * Lb / 2


bS, angS, bS1, bS2 = crossing((902, 1712), (905, 1752))
if bS1[1] > bS2[1]: bS1, bS2 = bS2, bS1           # bS1 na margem norte (lado da vila)
bridge_at(*bS, angS)
bE, angE, bE1, bE2 = crossing((910, 1676), (940, 1642))
if bE1[0] > bE2[0]: bE1, bE2 = bE2, bE1           # bE1 no lado da vila
bridge_at(*bE, angE)

KSTREETS = [
    [bS1, (899, 1712), (895, 1700), KP + (0, 3.5)],
    [KP - (0, 3.5), (889, 1673), (884, 1657)],
    [KP + (5, -1.5), (906, 1682), bE1],
    [KP - (5.5, -1), (873, 1695), (856, 1700), (838, 1705)],
    [bS2, (897, 1752), (889, 1764), (880, 1772)],
]
KSTREETS = [np.array(s, float) for s in KSTREETS]
for s in KSTREETS:
    add('street', s[:, 0].mean(), s[:, 1].mean(), (s[:, 0].min() - 3, s[:, 1].min() - 3, s[:, 0].max() + 3, s[:, 1].max() + 3),
        pts=s.tolist(), flat=True, w=SWK * 2, style='terra')
# estrada real até Grande Arkadia, atravessando a mata
kroad = np.array([bE2, (945, 1644), (960, 1629), (974, 1613), (989, 1600), (1002, 1590), (1011, 1583.5), (1017, 1580.3)])   # emenda na estrada do castelo
add('road', kroad[:, 0].mean(), kroad[:, 1].mean(), (kroad[:, 0].min() - 3, kroad[:, 1].min() - 3, kroad[:, 0].max() + 3, kroad[:, 1].max() + 3),
    pts=kroad.tolist(), flat=True)
KROADS = KSTREETS + [kroad]

# praça com poço e barracas
add('plaza', KP[0], KP[1], (KP[0] - 9, KP[1] - 7, KP[0] + 9, KP[1] + 7), rx=6.5, ry=4.3, flat=True)
add('well', KP[0], KP[1] + .8, (KP[0] - 5, KP[1] - 6, KP[0] + 5, KP[1] + 3), s=5.5)
for k, (dx, dy) in enumerate([(-4, -1.5), (4, -1.8), (-2.5, 2.6), (3, 2.4)]):
    add('stall', KP[0] + dx, KP[1] + dy, (KP[0] + dx - 4, KP[1] + dy - 5, KP[0] + dx + 4, KP[1] + dy + 2), s=3.6,
        col=['#5f9c8c', '#d9b24a', '#a3473b', '#58698c'][k])
KRES = [(KP[0], KP[1], 8.5, 7, 6)]
# capela a leste da praça
add('chapel', 908, 1701, (908 - 9, 1701 - 22, 908 + 12, 1701 + 3), s=15)
KRES.append((909, 1701, 8, 14, 3))
# solar fortificado: torre e casa grande dentro de um pátio murado
yard = np.array([(861, 1667), (882, 1666), (884, 1683), (860, 1684), (861, 1667)])
for a, b in zip(yard[:-1], yard[1:]):
    n = max(1, int(np.hypot(*(b - a)) / 5))
    for kk in range(n):
        p, q = a + (b - a) * kk / n, a + (b - a) * (kk + 1) / n
        if b[1] > 1680 and a[1] > 1680 and kk == n // 2: continue        # portão do pátio, virado para a rua
        y_ = max(p[1], q[1])
        add('wall', (p[0] + q[0]) / 2, y_, (min(p[0], q[0]) - 2, min(p[1], q[1]) - 4, max(p[0], q[0]) + 2, y_ + 1),
            A=p.tolist(), B=q.tolist(), h=1.7, broken=False)
add('tower', 868, 1677, (868 - 6, 1677 - 22, 868 + 7, 1677 + 3), s=14, roof='telha', crenel=True)
add('house', 876, 1679, (876 - 4, 1679 - 9, 876 + 7, 1679 + 1.5), s=6.2, roof='telha', kind='sobrado', timber=False, city=True)
KRES.append((872, 1676, 14, 12, 9))
# moinho d'água na margem norte, com a roda dentro do rio
best = None
for yy in np.arange(1700, 1750, .5):
    for xx in np.arange(860, 925, .5):
        hs = 10 * .62
        if at('riv', xx + hs * .64, yy + .5)[0] > -.7: continue
        foot = np.array([(xx - hs * .35, yy), (xx + hs * .2, yy), (xx - hs * .35, yy - hs * .3), (xx + hs * .2, yy - hs * .3)])
        if (at('riv', foot[:, 0], foot[:, 1]) < .9).any(): continue
        if min(dpoly(foot, s_).min() for s_ in KSTREETS) < SWK + 1.2 or np.hypot(xx - bS[0], yy - bS[1]) < 10: continue
        d_ = np.hypot(xx - 893, yy - 1728)
        if best is None or d_ < best[0]: best = (d_, xx, yy)
_, mx, my = best
add('watermill', mx, my, (mx - 5, my - 10, mx + 7, my + 4), s=10)
KRES.append((mx + 1, my, 6, 8, 2))
SPOTS.append((mx + 1, my - 2, 5))

KSP = []


def kfree(x, y, r):
    return all((x - a) ** 2 + ((y - b) * 1.25) ** 2 > (r + c) ** 2 for a, b, c in KSP)


def kres(x, y, s):
    return any(cx - rx - s * .7 < x < cx + rx + s * .3 and cy - up < y < cy + dn + s * .2 for (cx, cy, rx, up, dn) in KRES)


def k_ok(x, y, s):
    foot = np.array([(x - s * .35, y), (x + s * .75, y), (x + s * .75, y - s * .35), (x - s * .35, y - s * .35)])
    if (at('riv', foot[:, 0], foot[:, 1]) < 2.2).any() or (at('coast', foot[:, 0], foot[:, 1]) < 3).any(): return False
    if min(dpoly(foot, s_).min() for s_ in KROADS) < SWK + 1.0: return False
    if kres(x, y, s): return False
    return True


nk = 0
for k in range(5000):
    r_ = abs(rk.normal(0, 13)); a_ = rk.uniform(0, 2 * np.pi)
    xx, yy = KP[0] + math.cos(a_) * r_ * 1.25, KP[1] + math.sin(a_) * r_ * .95
    s = rk.uniform(4.3, 5.6)
    if not kfree(xx, yy, s * .45) or not k_ok(xx, yy, s): continue
    kind = str(rk.choice(['sobrado', 'gable', 'long']) if r_ < 9 else rk.choice(['gable', 'gable', 'long']))
    roof = str(rk.choice(['palha', 'palha', 'telha', 'telha', 'ardósia']))
    KSP.append((xx, yy, s * .45)); nk += 1
    add('house', xx, yy, (xx - s * .6, yy - s * 1.6, xx + s * 1.1, yy + s * .2), s=s * (1.1 if kind == 'sobrado' else 1), roof=roof, kind=kind,
        timber=bool(rk.random() < .4), city=r_ < 12)
    if nk >= 72: break

# lavouras em volta, só em campo aberto
ang0 = .18
U, V = np.array([math.cos(ang0), math.sin(ang0)]), np.array([-math.sin(ang0), math.cos(ang0)])
KINDS = ['trigo', 'verde', 'arado', 'pasto', 'trigo', 'lavanda', 'pomar', 'verde']
nf = 0
KFIELDS = []
for (cx, cy, nu, nv) in [(893, 1650, 5, 2), (845, 1690, 3, 3), (865, 1764, 5, 2)]:
    for iu in range(nu):
        for iv in range(nv):
            w_, h_ = rk.uniform(8, 10.5), rk.uniform(6.5, 8.5)
            o_ = np.array([cx, cy]) + U * (iu - nu / 2) * 10.6 + V * (iv - nv / 2) * 8.6 + rk.normal(0, .5, 2)
            q = [o_, o_ + U * w_, o_ + U * w_ + V * h_, o_ + V * h_]
            q = np.array(q); c_ = q.mean(0)
            pts_q = np.vstack([q, c_])
            if (F['dec'][pts_q[:, 1].astype(int), pts_q[:, 0].astype(int)] > -.5).any(): continue
            if (at('riv', pts_q[:, 0], pts_q[:, 1]) < 2).any(): continue
            if min(dpoly(pts_q, s_).min() for s_ in KROADS) < SWK + 1: continue
            if any(np.hypot(c_[0] - a, c_[1] - b) < c + 6 for a, b, c in KSP): continue
            add('field', c_[0], c_[1], (q[:, 0].min() - 1, q[:, 1].min() - 1, q[:, 0].max() + 1, q[:, 1].max() + 1), pts=[tuple(p) for p in q],
                kind=str(rk.choice(KINDS)), ang=ang0, hedge=[bool(rk.random() < .35) for _ in range(4)], flat=True)
            KFIELDS.append(q); KSP.append((c_[0], c_[1], 5.5)); nf += 1
add('windmill', 852, 1712, (852 - 6, 1712 - 22, 852 + 14, 1712 + 3), s=13)
KSP.append((853, 1712, 6))
# sítios espalhados ao longo das estradas de saída
for k in range(400):
    s_ = KROADS[int(rk.integers(0, len(KROADS)))]
    i = int(rk.integers(0, len(s_))); xx, yy = s_[i] + rk.normal(0, 4, 2)
    if np.hypot(*(np.array([xx, yy]) - KP)) < 24: continue
    s = rk.uniform(4.2, 5.2)
    if 958 < xx < 1066 and 1458 < yy < 1614: continue                     # dentro de Grande Arkadia, que tem as suas
    if not kfree(xx, yy, s * .6) or not k_ok(xx, yy, s) or at('dec', xx, yy)[0] > -2: continue
    KSP.append((xx, yy, s * .6)); nk += 1
    add('house', xx, yy, (xx - s * .6, yy - s * 1.4, xx + s * 1.1, yy + s * .2), s=s, roof=str(rk.choice(['palha', 'telha'])), kind='gable', timber=bool(rk.random() < .4))
    if nk >= 86: break
print('Kálamos: casas', nk)
print('Kálamos: lavouras', nf)

# máscara de limpeza: miolo da vila, estradas, lavouras e tudo o que foi posto
NEWK = NEW[NEW_K0:]
KCLEAR = np.zeros((WW, WW), bool)
yyk, xxk = np.mgrid[1600:1800, 820:1020]
KCLEAR[1600:1800, 820:1020] = ((xxk - KP[0]) / 30) ** 2 + ((yyk - KP[1]) / 24) ** 2 < 1
for q in KFIELDS:
    KCLEAR[1600:1800, 820:1020] |= MPath(q).contains_points(np.c_[xxk.ravel() + .5, yyk.ravel() + .5]).reshape(xxk.shape)
dK = ndi.distance_transform_edt(~KCLEAR).astype(np.float32)
for a, b, c in KSP: SPOTS.append((a, b, c))
ROADS = ROADS + KROADS

# =====================================================================================
# Antiga Capital das Estrelas: a grande cidade que um cataclismo arrasou. Planta em estrela
# (oito avenidas saindo de uma praça central), anel de muralha quebrada, alicerces de casas,
# colunatas, o observatório partido e a cratera no lugar da praça. Em volta, mana de morte
# residual: a mata perde o verde e as árvores mais próximas secaram.
# =====================================================================================
re_ = np.random.default_rng(93)
NEW_E0 = len(NEW)
EC = np.array([1215., 1836.]); ERX, ERY = 46., 31.     # centro e raios do anel de muralha


def eok(x, y, r=2.5):
    return at('riv', x, y)[0] > r and ((x - EC[0]) / (ERX - 2)) ** 2 + ((y - EC[1]) / (ERY - 2)) ** 2 < 1


add('crater', EC[0], EC[1], (EC[0] - 15, EC[1] - 12, EC[0] + 15, EC[1] + 12), r=10.5, flat=True)
# avenidas em estrela e duas ruas em anel, tudo gasto e com falhas
EST = []
for k in range(8):
    a = k * np.pi / 4 + np.pi / 8
    pts = [EC + (np.cos(a) * 12, np.sin(a) * 9)]
    for t in np.linspace(.42, 1.0, 5):
        pts.append(EC + (np.cos(a) * ERX * t, np.sin(a) * ERY * t))
    pts = np.array([p for p in pts if at('riv', *p)[0] > 2.5])
    if len(pts) > 1: EST.append(pts)
for f_ in (.48, .76):
    ring = np.array([EC + (np.cos(a) * ERX * f_, np.sin(a) * ERY * f_) for a in np.linspace(0, 2 * np.pi, 49)])
    seg = []
    for p in ring:
        if at('riv', *p)[0] > 2.5: seg.append(p)
        elif len(seg) > 1: EST.append(np.array(seg)); seg = []
        else: seg = []
    if len(seg) > 1: EST.append(np.array(seg))
for s in EST:
    add('street', s[:, 0].mean(), s[:, 1].mean(), (s[:, 0].min() - 3, s[:, 1].min() - 3, s[:, 0].max() + 3, s[:, 1].max() + 3),
        pts=s.tolist(), flat=True, w=3.2, worn=True)
# muralha em anel, quebrada, com vãos nas avenidas
ewall = np.array([EC + (np.cos(a) * (ERX + 3), np.sin(a) * (ERY + 3)) for a in np.linspace(0, 2 * np.pi, 41)])
gates_ = [EC + (np.cos(k * np.pi / 4 + np.pi / 8) * (ERX + 3), np.sin(k * np.pi / 4 + np.pi / 8) * (ERY + 3)) for k in range(8)]
wall_line(ewall, broken=True, h=3.4, tower_every=26, skip=gates_)
# monumentos
ESP = [(EC[0], EC[1], 13)]
MON = [('wtower', EC + (-19, -13), dict(s=26., roof='ardósia', cone=False, broken=True, h=1.6)),   # observatório partido
       ('colonnade', EC + (17, -12), dict(s=17.)),
       ('colonnade', EC + (-15, 14), dict(s=14.)),
       ('ruin', EC + (22, 13), dict(s=19)),
       ('ruin', EC + (-30, -2), dict(s=15)),
       ('ruin', EC + (3, -22), dict(s=14)),
       ('ruin', EC + (31, -4), dict(s=13))]
for k_, p, kw in MON:
    if not eok(*p): continue
    s_ = kw['s']
    add(k_, p[0], p[1], (p[0] - s_ * 1.0, p[1] - s_ * 1.4, p[0] + s_ * 1.0, p[1] + s_ * .3), **kw)
    ESP.append((p[0], p[1], s_ * .45))


def efree(x, y, r):
    return all((x - a) ** 2 + ((y - b) * 1.25) ** 2 > (r + c) ** 2 for a, b, c in ESP)


ne = 0
for k in range(12000):
    x, y = re_.uniform(EC[0] - ERX, EC[0] + ERX), re_.uniform(EC[1] - ERY, EC[1] + ERY)
    if not eok(x, y, 3): continue
    if min(dpoly(np.array([[x, y]]), s_).min() for s_ in EST) < 2.3: continue
    r = re_.random()
    if r < .55:
        w_, d_ = re_.uniform(5, 8.5), re_.uniform(3.5, 6)
        if not efree(x, y, w_ * .38): continue
        add('foundation', x, y, (x - w_, y - d_, x + w_, y + 2), w=w_, d=d_, flat=True)
        ESP.append((x, y, w_ * .38))
    elif r < .9:
        s_ = re_.uniform(6, 11)
        if not efree(x, y, s_ * .38): continue
        add('ruin', x, y, (x - s_ * .9, y - s_ * 1.3, x + s_ * .9, y + s_ * .3), s=s_)
        ESP.append((x, y, s_ * .38))
    else:
        if not efree(x, y, 2.5): continue
        add('stones', x, y, (x - 7, y - 6, x + 7, y + 4), R=float(re_.uniform(3, 4.5)))
        ESP.append((x, y, 2.5))
    ne += 1
print('Capital das Estrelas: peças', ne)
# mana de morte: campo 'morte' (forte no miolo, some a ~120 unidades) e chão meio calçado nas ruínas
yy_, xx_ = np.mgrid[0:WW, 0:WW]
de = np.hypot((xx_ + .5 - EC[0]) / 1.25, yy_ + .5 - EC[1])
F['morte'] = (np.clip(1 - (de - 30) / 75, 0, 1) ** 1.3).astype(np.float32)
EIN = ((xx_ + .5 - EC[0]) / (ERX + 4)) ** 2 + ((yy_ + .5 - EC[1]) / (ERY + 4)) ** 2 < 1
dE = ndi.distance_transform_edt(~EIN[1650:2048, 1000:1450]).astype(np.float32)
dEf = np.full((WW, WW), 999., np.float32); dEf[1650:2048, 1000:1450] = dE
for a, b, c in ESP: SPOTS.append((a, b, c))
ROADS = ROADS + EST
del yy_, xx_, de

# =====================================================================================
# Vilarejo da Constelação de Draco: povoado no campo a leste das Fazendas Fulgrim.
# Cada estrela de Draco é um grupinho de casas, e as vielas seguem as linhas da constelação:
# a cabeça em losango, o pescoço, o corpo e a cauda. No meio do corpo, três estrelas iguais em
# linha reta fazem o cinturão de Órion. À noite (no visualizador) acendem as estrelas e as
# lanternas das vielas; as casas de fora do desenho ficam quase todas apagadas.
# =====================================================================================
rf = np.random.default_rng(97)
NEW_F0 = len(NEW)
FC = np.array([1910., 1605.])
FSTARS = np.array([(52, -30), (64, -22), (60, -9), (46, -16),          # cabeça
                   (34, -3), (24, 11),                                  # pescoço
                   (10, 18), (-5, 14), (-20, 10),                       # cinturão de Órion
                   (-32, 2), (-40, -14), (-54, -6), (-54, 12)]) * [.9, 1] + FC   # cauda, terminando na lagoa
FMAG = [2, 3, 2, 3, 2, 3, 1, 1, 1, 3, 2, 3, 2]   # 1 = mais brilhante
BELT = (6, 7, 8)
TAIL = 12
FLINES = [(0, 1), (1, 2), (2, 3), (3, 0), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10), (10, 11), (11, 12)]
# lagoa onde o riacho do norte terminava, ao lado da ponta da cauda
yy_, xx_ = np.mgrid[1590:1625, 1835:1868]
pbox = (slice(1590, 1625), slice(1835, 1868))
ang_ = np.arctan2(yy_ + .5 - 1606, xx_ + .5 - 1850)
rp_ = 4.6 + .6 * np.sin(3 * ang_ + .4) + .3 * np.sin(5 * ang_ + 1.7)
dp_ = np.hypot(xx_ + .5 - 1850, (yy_ + .5 - 1606) * 1.3) - rp_
F['vNew'][pbox] = np.minimum(F['vNew'][pbox], dp_)
F['wNew'][pbox] = np.where(dp_ < 3, np.maximum(F['wNew'][pbox], 2.6), F['wNew'][pbox])
F['riv'][pbox] = np.minimum(F['vOld'][pbox], F['vNew'][pbox])
# vielas pelas linhas da constelação, e uma trilha até as lavouras de Fulgrim
FST = [np.array([FSTARS[a], FSTARS[b]]) for a, b in FLINES]
FST.append(np.array([FSTARS[TAIL], (1840, 1624), (1818, 1627), (1798, 1630)]))
for s in FST:
    add('street', s[:, 0].mean(), s[:, 1].mean(), (s[:, 0].min() - 3, s[:, 1].min() - 3, s[:, 0].max() + 3, s[:, 1].max() + 3),
        pts=s.tolist(), flat=True, w=2.2, style='terra')
FSP = []
for i, (sx, sy) in enumerate(FSTARS):
    m = FMAG[i]
    if i == BELT[1]:      # a estrela do meio do cinturão: torre de vigia das estrelas
        add('tower', sx, sy, (sx - 6, sy - 22, sx + 7, sy + 3), s=12, roof='ardósia', crenel=False, nolight=True)
        FSP.append((sx, sy, 4))
    else:
        s_ = 5.6 if m == 1 else 5.0
        add('house', sx, sy, (sx - s_ * .6, sy - s_ * 1.6, sx + s_ * 1.1, sy + s_ * .2), s=s_ * (1.1 if m == 1 else 1),
            roof=str(rf.choice(['palha', 'telha'])), kind='sobrado' if m == 1 else 'gable', timber=bool(rf.random() < .5), nolight=True)
        FSP.append((sx, sy, s_ * .5))
    n_ = {1: 4, 2: 3, 3: 1}[m]
    for k in range(40):
        if n_ == 0: break
        a = rf.uniform(0, 2 * np.pi); r_ = rf.uniform(5.5, 9)
        x, y = sx + np.cos(a) * r_, sy + np.sin(a) * r_ * .8
        s_ = rf.uniform(4.0, 5.0)
        foot = np.array([(x - s_ * .35, y), (x + s_ * .75, y), (x + s_ * .75, y - s_ * .35), (x - s_ * .35, y - s_ * .35)])
        if any((x - a_) ** 2 + ((y - b_) * 1.25) ** 2 < (c_ + s_ * .45) ** 2 for a_, b_, c_ in FSP): continue
        if min(dpoly(foot, s__).min() for s__ in FST) < 2.2 or (at('riv', foot[:, 0], foot[:, 1]) < 2).any(): continue
        add('house', x, y, (x - s_ * .6, y - s_ * 1.4, x + s_ * 1.1, y + s_ * .2), s=s_, roof=str(rf.choice(['palha', 'palha', 'telha'])),
            kind=str(rf.choice(['gable', 'long'])), timber=bool(rf.random() < .4), nolight=True)
        FSP.append((x, y, s_ * .45)); n_ -= 1
wx_, wy_ = FSTARS[TAIL] + (6, 4)
add('well', wx_, wy_, (wx_ - 5, wy_ - 6, wx_ + 5, wy_ + 3), s=5, nolight=True)
FSP.append((wx_, wy_, 3))
# casas de fora da constelação, encostadas nas vielas; só algumas acendem, e fraquinho
nx = 0
for k in range(3000):
    s__ = FST[int(rf.integers(0, len(FST) - 1))]
    t = rf.uniform(.15, .85); p = s__[0] + (s__[-1] - s__[0]) * t
    u = (s__[-1] - s__[0]) / max(np.hypot(*(s__[-1] - s__[0])), 1e-6); nrm = np.array([-u[1], u[0]])
    x, y = p + nrm * rf.choice([-1, 1]) * rf.uniform(4.5, 8) + rf.normal(0, 1, 2)
    s_ = rf.uniform(3.9, 4.8)
    foot = np.array([(x - s_ * .35, y), (x + s_ * .75, y), (x + s_ * .75, y - s_ * .35), (x - s_ * .35, y - s_ * .35)])
    if any((x - a_) ** 2 + ((y - b_) * 1.25) ** 2 < (c_ + s_ * .45) ** 2 for a_, b_, c_ in FSP): continue
    if min(np.hypot(x - a_, y - b_) for a_, b_ in FSTARS) < 7: continue          # longe das estrelas, para não confundir o desenho
    if min(dpoly(foot, s___).min() for s___ in FST) < 2.2 or (at('riv', foot[:, 0], foot[:, 1]) < 2).any(): continue
    if F['dec'][int(y), int(x)] > -3: continue
    add('house', x, y, (x - s_ * .6, y - s_ * 1.4, x + s_ * 1.1, y + s_ * .2), s=s_, roof=str(rf.choice(['palha', 'palha', 'telha', 'ardósia'])),
        kind=str(rf.choice(['gable', 'long'])), timber=bool(rf.random() < .4), nolight=bool(rf.random() > .3))
    FSP.append((x, y, s_ * .45)); nx += 1
    if nx >= 28: break
NEW_F1 = len(NEW)
print('Constelação de Draco: casas', sum(1 for o in NEW[NEW_F0:] if o['k'] == 'house'), '(fora do desenho:', nx, ')')
FCLEAR = np.zeros((WW, WW), bool)
for a, b, c in FSP:
    FCLEAR[int(b - c - 4):int(b + c + 4), int(a - c - 5):int(a + c + 5)] = True
dF = ndi.distance_transform_edt(~FCLEAR[1540:1700, 1780:2010]).astype(np.float32)
dFf = np.full((WW, WW), 999., np.float32); dFf[1540:1700, 1780:2010] = dF
for a, b, c in FSP: SPOTS.append((a, b, c))
ROADS = ROADS + FST

# =====================================================================================
# Cidade Aventureira de Roma: o polo dos aventureiros do continente. Cresce para leste,
# longe das Ruínas de Devon, até o rio; muralha com cinco portões, praça da guilda,
# a arena de provas, campo de treino, capela, porto no litoral sul e, do outro lado
# do rio, o acampamento das companhias de mercenários.
# =====================================================================================
rr = np.random.default_rng(101)
NEW_R0 = len(NEW)
rbank = []
for y in np.arange(1512, 1601, 4.):
    row = F['riv'][int(y), 540:620]; xs = np.nonzero(row < 0)[0]
    if len(xs): rbank.append((540 + xs[0] - 3.5, y))
rbank = np.array(rbank); rbank[:, 0] = ndi.gaussian_filter1d(rbank[:, 0], 1.2, mode='nearest')
rcoast = []
for x in np.arange(rbank[-1][0] - 4, 500, -5.):
    col = F['coast'][1580:1640, int(x)]; ys = np.nonzero(col < 2.5)[0]
    rcoast.append((x, min(1580 + ys[0] - 1.0, 1613.) if len(ys) else 1613.))
RWALL = np.vstack([[(470, 1613.5), (440, 1610), (420, 1598), (414, 1572), (415, 1546), (428, 1524), (452, 1515), (480, 1512), (510, 1510.5), (rbank[0][0], 1511)],
                   rbank, rcoast, [(470, 1613.5)]])
rpoly = MPath(RWALL)
yy_, xx_ = np.mgrid[1500:1625, 405:600]
RIN = np.zeros((WW, WW), bool)
RIN[1500:1625, 405:600] = rpoly.contains_points(np.c_[xx_.ravel() + .5, yy_.ravel() + .5]).reshape(xx_.shape) & (F['coast'][1500:1625, 405:600] > 0) & (F['riv'][1500:1625, 405:600] > 0)
dR = ndi.distance_transform_edt(~RIN[1440:1700, 360:680]).astype(np.float32)
dRf = np.full((WW, WW), 999., np.float32); dRf[1440:1700, 360:680] = dR
ie = int(np.argmin(np.abs(rbank[:, 1] - 1538)))   # portão leste de frente para a ponte
RG = {'O': (414.3, 1566.), 'NO': (428., 1524.), 'N': (480., 1512.), 'L': tuple(rbank[ie]), 'S': tuple(rcoast[len(rcoast) // 3])}
RP = np.array([462., 1572.])                       # praça da guilda
RA = np.array([516., 1571.]); RARX, RARY = 15., 10.   # arena
RSTREETS = [np.array(s, float) for s in [
    [RG['O'], (432, 1569), (453, 1571)],
    [RP + (9, -2), (490, 1556), (515, 1550), (540, 1542), RG['L']],
    [RG['N'], (486, 1532), (486, 1554), RP + (7, -4)],
    [RG['NO'], (438, 1544), (446, 1562), RP + (-7, -4)],
    [RP + (2, 6), (470, 1590), (492, 1601), (520, 1603), RG['S']],
    [(490, 1556), (496, 1578), (492, 1601)],
    [(540, 1542), (545, 1566), (543, 1588), (520, 1603)],
    [RG['O'], (424, 1590), (450, 1600), (470, 1590)],
]]
for s in RSTREETS:
    add('street', s[:, 0].mean(), s[:, 1].mean(), (s[:, 0].min() - 3, s[:, 1].min() - 3, s[:, 0].max() + 3, s[:, 1].max() + 3), pts=s.tolist(), flat=True, w=4.)
wall_line(RWALL, skip=list(RG.values()), tower_every=22)
for g in RG.values():
    add('gate', g[0], g[1] + .4, (g[0] - 7, g[1] - 9, g[0] + 7, g[1] + 2), s=S_WALL * 1.15)
# marcos
RRES = []
add('plaza', RP[0], RP[1], (RP[0] - 11, RP[1] - 8, RP[0] + 11, RP[1] + 8), rx=9.5, ry=6.2, flat=True); RRES.append((RP[0], RP[1], 10, 8, 7))
add('well', RP[0], RP[1] + 1, (RP[0] - 5, RP[1] - 6, RP[0] + 5, RP[1] + 3), s=5.5)
for k, (dx, dy) in enumerate([(-6, -2), (5.5, -2.5), (-4, 3), (4.5, 3)]):
    add('stall', RP[0] + dx, RP[1] + dy, (RP[0] + dx - 4, RP[1] + dy - 5, RP[0] + dx + 4, RP[1] + dy + 2), s=3.8, col=['#a3473b', '#58698c', '#d9b24a', '#5f9c8c'][k])
add('guildhall', 467, 1562, (467 - 9, 1562 - 18, 467 + 14, 1562 + 2), s=17); RRES.append((469, 1562, 11, 16, 2))
add('arena', RA[0], RA[1], (RA[0] - RARX - 2, RA[1] - RARY - 8, RA[0] + RARX + 2, RA[1] + RARY + 2), rx=RARX, ry=RARY, h=4.5); RRES.append((RA[0], RA[1], RARX + 3, RARY + 8, RARY + 2))
add('training', 432, 1584, (432 - 9, 1584 - 9, 432 + 13, 1584 + 2), w=15., d=8.); RRES.append((436, 1584, 10, 9, 2))
add('chapel', 530, 1590, (530 - 9, 1590 - 22, 530 + 12, 1590 + 3), s=15); RRES.append((531, 1590, 8, 14, 3))
add('tower', 500, 1527, (500 - 6, 1527 - 24, 500 + 7, 1527 + 3), s=15, roof='telha', crenel=True); RRES.append((500, 1527, 4, 6, 3))
# porto no litoral sul, de fora da muralha
rq = np.array([(x, y + 2.2) for x, y in rcoast if x < rbank[-1][0] - 6 and at('coast', x, y + 3.5)[0] < .5])   # só onde a muralha encosta no mar
add('quay', rq[:, 0].mean(), rq[:, 1].mean(), (rq[:, 0].min() - 4, rq[:, 1].min() - 4, rq[:, 0].max() + 4, rq[:, 1].max() + 4), pts=rq.tolist(), flat=True, w=2.0)
for k in range(1, len(rq) - 1, 3):
    x, y = rq[k]
    add('pier', x, y + .8, (x - 16, y - 4, x + 16, y + 18), ang=float(np.pi / 2 + rr.normal(0, .06)), flat=True, L=9 + 3 * (k % 2), boat=bool(k % 2))
# acampamento das companhias, do outro lado do rio, dos dois lados da trilha que sai da ponte
rtrail = next(np.array(o['pts']) for o in OBJ if o['k'] == 'trail' and passes(o, (572, 1534)))
rtrail = rtrail[(rtrail[:, 0] > 566) & (rtrail[:, 0] < 625) & (np.abs(rtrail[:, 1] - 1530) < 25)]
RSP = []
for k in range(400):
    x, y = rr.uniform(592, 616), rr.uniform(1500, 1536)
    if at('riv', x, y)[0] < 3 or at('coast', x, y)[0] < 3 or dpoly(np.array([[x, y], [x, y - 4]]), rtrail).min() < 3: continue
    if any((x - a) ** 2 + ((y - b) * 1.3) ** 2 < (c + 3.4) ** 2 for a, b, c in RSP): continue
    add('tent', x, y, (x - 6, y - 7, x + 6, y + 1), s=float(rr.uniform(5.5, 7)), col=str(rr.choice(['#d8c8a8', '#b5473c', '#58698c', '#d9b24a', '#e8dfc8'])))
    RSP.append((x, y, 2.8))
    if len(RSP) >= 14: break


def rfree(x, y, r):
    return all((x - a) ** 2 + ((y - b) * 1.25) ** 2 > (r + c) ** 2 for a, b, c in RSP)


def rres(x, y, s):
    return any(cx - rx - s * .7 < x < cx + rx + s * .3 and cy - up < y < cy + dn + s * .2 for (cx, cy, rx, up, dn) in RRES)


def r_ok(x, y, s):
    foot = np.array([(x - s * .35, y), (x + s * .75, y), (x + s * .75, y - s * .35), (x - s * .35, y - s * .35)])
    if not RIN[np.clip(foot[:, 1].astype(int), 0, WW - 1), np.clip(foot[:, 0].astype(int), 0, WW - 1)].all(): return False
    if (at('coast', foot[:, 0], foot[:, 1]) < 2).any() or (at('riv', foot[:, 0], foot[:, 1]) < 2).any(): return False
    if dpoly(foot, RWALL).min() < 2.4: return False
    if min(dpoly(foot, s_).min() for s_ in RSTREETS) < 2.4: return False
    return not rres(x, y, s)


nr_ = 0
for row, y in enumerate(np.arange(1514, 1614, 3.6)):
    for x in np.arange(412 + (row % 2) * 2.7, 592, 5.4):
        xx, yy = x + rr.normal(0, .9), y + rr.normal(0, .6)
        s = rr.uniform(4.4, 6.0)
        if not rfree(xx, yy, s * .4) or not r_ok(xx, yy, s): continue
        core_ = np.hypot((xx - RP[0]) / 45, (yy - RP[1]) / 30) < 1
        kind = str(rr.choice(['sobrado', 'sobrado', 'gable', 'long'] if core_ else ['gable', 'long', 'sobrado']))
        roof = str(rr.choice(['telha'] * 6 + ['ardósia'] * 3 + ['palha']))
        RSP.append((xx, yy, s * .4)); nr_ += 1
        add('house', xx, yy, (xx - s * .6, yy - s * 1.6, xx + s * 1.1, yy + s * .2), s=s * (1.12 if kind == 'sobrado' else 1), roof=roof, kind=kind,
            timber=bool(rr.random() < .35), city=True)
for k in range(6000):
    xx, yy = rr.uniform(412, 592), rr.uniform(1514, 1614)
    if not RIN[int(yy), int(xx)]: continue
    s = rr.uniform(3.9, 5.0)
    if not rfree(xx, yy, s * .4) or not r_ok(xx, yy, s): continue
    RSP.append((xx, yy, s * .4)); nr_ += 1
    add('house', xx, yy, (xx - s * .6, yy - s * 1.6, xx + s * 1.1, yy + s * .2), s=s, roof=str(rr.choice(['telha', 'telha', 'ardósia', 'palha'])),
        kind=str(rr.choice(['gable', 'long', 'sobrado'])), timber=bool(rr.random() < .35), city=True)
NEW_R1 = len(NEW)
print('Roma: casas', nr_)
for a, b, c in RSP: SPOTS.append((a, b, c))
ROADS = ROADS + RSTREETS + [rtrail]   # a trilha leste também abre a mata

# =====================================================================================
# Grande Eldarya: a cidade feérica em volta da Árvore do Mundo, dentro da volta do rio.
# O tronco e as raízes ficam no chão; a copa, enorme, é posta por cima no visualizador.
# Quatro cortes em quadrantes: Inverno (noroeste) e Outono (sudoeste) do lado Unseelie, a
# oeste; Primavera (sudeste) e Verão (nordeste) do lado Seelie, a leste. A divisa entre os
# dois lados é a avenida norte-sul, marcada por menires de runas. O chão e a mata de cada
# quadrante tomam a cor da estação.
# A cidade vai até o rio: anel em volta do tronco, dois anéis largos e uma rua em diagonal por
# corte; casas-torre e casas de cúpula de folhas de frente para as ruas, jardins, canteiros e
# árvores entre elas, um marco por corte (lago congelado, praça do sol, nascente de lírios,
# pomar) e casas nas árvores na mata em volta.
# =====================================================================================
rl = np.random.default_rng(103)
NEW_L0 = len(NEW)
LT = np.array([1350., 1072.])                     # base do tronco
LC, LRX, LRY = LT + (6, 0), 112., 68.             # a cidade: uma elipse que vai até o rio dos três lados
JY0, JY1, JX0, JX1 = 930, 1220, 1200, 1540        # janela de trabalho em volta dela
yy_, xx_ = np.mgrid[JY0:JY1, JX0:JX1]
_el = (((xx_ + .5 - LC[0]) / LRX) ** 2 + ((yy_ + .5 - LC[1]) / LRY) ** 2 < 1) & (F['riv'][JY0:JY1, JX0:JX1] > 2.2)
_lb, _ = ndi.label(_el)
LIN = np.zeros((WW, WW), bool)
LIN[JY0:JY1, JX0:JX1] = _lb == _lb[int(LT[1]) - JY0, int(LT[0]) - JX0]     # só a margem do tronco; a outra fica de fora
dL = ndi.distance_transform_edt(~LIN[880:1280, 1160:1580]).astype(np.float32)
dLf = np.full((WW, WW), 999., np.float32); dLf[880:1280, 1160:1580] = dL
# campos das estações: e (leste +, oeste -) e n (norte +, sul -), já multiplicados pela força
str_ = np.clip(1 - (np.hypot((xx_ + .5 - LC[0]) / (LRX + 30), (yy_ + .5 - LC[1]) / (LRY + 25)) - .75) / .25, 0, 1)
fe = np.zeros((WW, WW), np.float32); fn = np.zeros((WW, WW), np.float32)
fe[JY0:JY1, JX0:JX1] = np.clip((xx_ + .5 - LT[0]) / 18, -1, 1) * str_
fn[JY0:JY1, JX0:JX1] = np.clip((LT[1] - yy_ - .5) / 12, -1, 1) * str_
F['fey_e'] = fe; F['fey_n'] = fn
GS = 4                                            # px por unidade das grades de distância (raízes, galhos, ruas)


def grade_dist(linhas):
    """distância (em unidades) de cada ponto da janela até a linha mais próxima."""
    m = np.zeros(((JY1 - JY0) * GS, (JX1 - JX0) * GS), bool)
    for L in linhas:
        L = np.asarray(L, float)
        for a, b in zip(L[:-1], L[1:]):
            t = np.linspace(0, 1, max(2, int(np.hypot(*(b - a)) * GS * 2)))[:, None]; q = ((a + t * (b - a)) - (JX0, JY0)) * GS
            q = q.astype(int); ok = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] < m.shape[1]) & (q[:, 1] < m.shape[0]); m[q[ok, 1], q[ok, 0]] = True
    return ndi.distance_transform_edt(~m).astype(np.float32) / GS


def em_grade(G, x, y):
    x = np.atleast_1d(np.asarray(x, float)); y = np.atleast_1d(np.asarray(y, float))
    return ndi.map_coordinates(G, [(y - JY0) * GS, (x - JX0) * GS], order=1, mode='nearest')


def court_at(x, y):
    e = x - LT[0]; n = LT[1] - y
    return ('verao' if n > 0 else 'primavera') if e > 0 else ('inverno' if n > 0 else 'outono')


# tronco, raízes e galhos: uma peça ilustrada só (fonte/arvore/pecas/tronco.png, montada por mundo/arvore.py).
# O tronco tem 72 unidades de largura; os galhos sobem ~120 unidades e somem na névoa.
TW = 72.
_tr = json.load(open(FONTE / 'arvore' / 'pecas' / 'tronco.json'))             # gravado por arvore.py
_k = TW / _tr['escala_px']; _sz = Image.open(FONTE / 'arvore' / 'pecas' / 'tronco.png').size
add('worldtrunk', LT[0], LT[1], (LT[0] - _tr['pe'][0] * _k, LT[1] - _tr['pe'][1] * _k, LT[0] + (_sz[0] - _tr['pe'][0]) * _k, LT[1] + (_sz[1] - _tr['pe'][1]) * _k), w=TW)
# a linha central de cada raiz e do trecho firme de cada galho vem de raizes.json, para as casas e os cogumelos
# saberem onde elas estão.
_rz = json.load(open(FONTE / 'arvore' / 'pecas' / 'raizes.json'))
RAIZ_LINHAS = [LT + np.array(r) * (TW / _rz['escala_px']) for r in _rz['raizes'].values()]
GALHO_LINHAS = [LT + np.array(r) * (TW / _rz['escala_px']) for r in _rz['galhos'].values()]
PONTAS_RAIZ = [r[-1] - LT for r in RAIZ_LINHAS]


D_RAIZ, D_GALHO = grade_dist(RAIZ_LINHAS), grade_dist(GALHO_LINHAS)


def sob_raizes(x, y, folga=0.):
    """dentro do pé do tronco ou perto demais de uma raiz ou de um galho (até ~3 unidades de meia largura)."""
    dx, dy = x - LT[0], y - LT[1] - 3
    if dy > -10 and (dx / (40 + folga)) ** 2 + (dy / (14 + folga)) ** 2 < 1: return True
    return em_grade(D_RAIZ, x, y)[0] < 3.6 + folga or em_grade(D_GALHO, x, y)[0] < 4.5 + folga


# anel em volta do tronco e as quatro avenidas das cortes
ring = np.array([LT + (np.cos(a) * 46, np.sin(a) * 17 + 3) for a in np.linspace(0, 2 * np.pi, 49)])
LST = [ring]
bN, angN, bN1, bN2 = crossing(LT + (0, -50), LT + (0, -75)); bridge_at(*bN, angN)
bS_, angS_, bSa, bSb = crossing(LT + (0, 70), LT + (0, 100)); bridge_at(*bS_, angS_)
bW, angW, bWa, bWb = crossing(LT + (-60, 0), LT + (-90, 0)); bridge_at(*bW, angW)
nN = bN1 if bN1[1] > bN2[1] else bN2
nS = bSa if bSa[1] < bSb[1] else bSb
nW = bWa if bWa[0] > bWb[0] else bWb
LST += [np.array([LT + (0, -14), (LT[0] + 1, (LT[1] - 14 + nN[1]) / 2), nN]),
        np.array([LT + (0, 20), (LT[0] - 1, (LT[1] + 20 + nS[1]) / 2), nS]),
        np.array([LT + (-46, 3), ((LT[0] - 46 + nW[0]) / 2, LT[1] + 2), nW]),
        np.array([LT + (46, 3), (LT[0] + 62, LT[1] + 2), (LT[0] + 82, LT[1] - 2)])]
for s in LST:
    add('street', s[:, 0].mean(), s[:, 1].mean(), (s[:, 0].min() - 3, s[:, 1].min() - 3, s[:, 0].max() + 3, s[:, 1].max() + 3), pts=s.tolist(), flat=True, w=3.6)
LSP = []
LFEY = [[float(LT[0]), float(LT[1] - 3), 'porta', 2]]
# pedras de runa na divisa Seelie / Unseelie (avenidas norte e sul) e nos portões
for s in LST[1:3]:
    L_ = np.hypot(*(s[-1] - s[0])); n_ = int(L_ / 9)
    for k in range(1, n_):
        p = s[0] + (s[-1] - s[0]) * k / n_
        for sd in (-1, 1):
            q = p + (sd * 3.6, 0)
            if at('riv', *q)[0] > 2.5 and not (abs(q[0] - LT[0]) < 40 and LT[1] - 68 < q[1] < LT[1] + 8) and not sob_raizes(*q, 2):
                add('runa', q[0], q[1], (q[0] - 3, q[1] - 6, q[0] + 3, q[1] + 1), s=6., peca='runa_alta' if k % 2 else 'runa_pequena')
                LSP.append((q[0], q[1], 1.5)); LFEY.append([round(float(q[0]), 1), round(float(q[1] - 3), 1), 'runa', 1])
for g in (LST[4][-1], nW):
    for sd in (-1, 1):
        q = g + (0, sd * 4.5)
        add('runa', q[0], q[1], (q[0] - 3, q[1] - 7, q[0] + 3, q[1] + 1), s=7.5, peca='runa_alta')
        LSP.append((q[0], q[1], 1.5)); LFEY.append([round(float(q[0]), 1), round(float(q[1] - 4), 1), 'runa', 1])
# lanternas pela frente do anel e cogumelos que brilham na ponta das raízes
for k, gd in enumerate((18, 52, 90, 128, 162)):
    a = np.radians(gd); q = LT + (np.cos(a) * 72, np.sin(a) * 27 + 3)
    if at('riv', *q)[0] < 2.5: continue
    add('lanterna', q[0], q[1], (q[0] - 3, q[1] - 8, q[0] + 3, q[1] + 1), s=6., peca='lanterna_a' if k % 2 else 'lanterna_b')
    LSP.append((q[0], q[1], 1.6)); LFEY.append([round(float(q[0] - 1), 1), round(float(q[1] - 2.2), 1), 'lanterna', 1])
for k, (dx, dy) in enumerate(PONTAS_RAIZ):
    q = LT + (dx + (2 if dx < 0 else -2), dy + 2.5)
    if at('riv', *q)[0] < 2.5: continue
    nome = 'cogumelo_azul' if k % 2 else 'cogumelo_lilas'
    add('cogumelo', q[0], q[1], (q[0] - 3, q[1] - 5, q[0] + 3, q[1] + 1), s=3.6, peca=nome)
    LSP.append((q[0], q[1], 2)); LFEY.append([round(float(q[0]), 1), round(float(q[1] - 2), 1), 'cog_azul' if k % 2 else 'cog_lilas', 1])
TINT_COURT = {'inverno': ['gelo', 'gelo', 'clara'], 'verao': ['verão', 'verão', 'clara'], 'primavera': ['florida', 'florida', 'clara'], 'outono': ['outono', 'ferrugem', 'outono']}
# palácios das quatro cortes, com estandarte Seelie (dourado) ou Unseelie (violeta), e o jardim de cada um na frente
PAL = {'inverno': LT + (-60, -30), 'verao': LT + (60, -30), 'outono': LT + (-54, 34), 'primavera': LT + (54, 34)}
for court, p in PAL.items():
    seelie = court in ('verao', 'primavera')
    add('elfpalace', p[0], p[1], (p[0] - 20, p[1] - 38, p[0] + 20, p[1] + 4), s=30., court=court, banner='#f2d36b' if seelie else '#4b3a6e')
    LSP.append((p[0], p[1] - 4, 16)); LFEY.append([float(p[0]), float(p[1] - 15), court, 3])
    q = p + (0, 10.5)
    add('jardim', q[0], q[1], (q[0] - 13, q[1] - 4, q[0] + 13, q[1] + 4), w=24., d=7., court=court, flat=True)
    LSP.append((q[0] - 7, q[1], 5)); LSP.append((q[0] + 7, q[1], 5)); LSP.append((q[0], q[1], 5))

# ruas de dentro: dois anéis largos em volta do anel do tronco e quatro ruas em diagonal, uma por corte.
# Uma rua para no rio; num riacho estreito ganha uma pontezinha de madeira.


def atras_do_tronco(x, y): return abs(x - LT[0]) < 44 and LT[1] - 75 < y < LT[1] - 6


def trechos(pts, seco=3.):
    ok = np.array([LIN[int(y), int(x)] and at('riv', x, y)[0] > seco and not atras_do_tronco(x, y) and not sob_raizes(x, y, 1.5) for x, y in pts])
    runs, cur, gap = [], [], []
    for p_, o_ in zip(pts, ok):
        if o_:
            if gap and cur:
                gp = np.array(gap); rv = at('riv', gp[:, 0], gp[:, 1])
                inside = all(((x - LC[0]) / LRX) ** 2 + ((y - LC[1]) / LRY) ** 2 < 1.05 for x, y in gp)
                if len(gap) <= 9 and rv.min() < 1 and inside and not any(atras_do_tronco(x, y) for x, y in gp):
                    i = int(np.argmin(rv)); d_ = gp[min(i + 1, len(gp) - 1)] - gp[max(i - 1, 0)]
                    bridge_at(*gp[i], math.atan2(d_[1], d_[0]) + math.pi / 2, main=0); cur += gap
                else:
                    runs.append(cur); cur = []
            gap = []; cur.append(p_)
        elif cur:
            gap.append(p_)
    runs.append(cur)
    return [np.array(r) for r in runs if len(r) >= 8]


LANES = []
for cx_, cy_, rx_, ry_ in ((LT[0], LT[1] + 4, 76, 36), (LT[0] + 4, LT[1] + 2, 104, 60)):
    a_ = np.linspace(0, 2 * np.pi, 361)
    LANES += trechos(np.c_[cx_ + np.cos(a_) * rx_, cy_ + np.sin(a_) * ry_])
for gd, sg in ((35, 1), (145, -1), (215, 1), (325, -1)):
    t_ = np.linspace(0, 1, 70); a_ = np.radians(gd + sg * 12 * t_)
    LANES += trechos(np.c_[LT[0] + np.cos(a_) * (46 + 62 * t_), LT[1] + 3 + np.sin(a_) * (17 + 47 * t_)])
for s in LANES:
    s = s[::2] if len(s) > 20 else s
    add('street', s[:, 0].mean(), s[:, 1].mean(), (s[:, 0].min() - 3, s[:, 1].min() - 3, s[:, 0].max() + 3, s[:, 1].max() + 3), pts=s.tolist(), flat=True, w=2.4)
LST += LANES
D_RUA = grade_dist(LST)

# marcos de cada corte
# Primavera: a nascente do riacho vira um laguinho de lírios com um arco florido
_w = np.argwhere((F['riv'][1080:1115, 1405:1450] < 0))
_h = _w[np.argmax(_w[:, 1] - _w[:, 0] * .3)] + (1080, 1405)                     # a ponta do riacho, a nordeste
NASC = np.array([_h[1] + 2., _h[0] - 1.])
add('lago', NASC[0], NASC[1], (NASC[0] - 8, NASC[1] - 5, NASC[0] + 8, NASC[1] + 5), rx=6.5, ry=3.8, tipo='nascente', flat=True)
LSP.append((NASC[0], NASC[1], 9))
q = NASC + (5.5, -3.2); add('arco', q[0], q[1], (q[0] - 3, q[1] - 7, q[0] + 3, q[1] + 1), s=7., court='primavera'); LSP.append((q[0], q[1], 2.5))
LFEY.append([round(float(NASC[0]), 1), round(float(NASC[1]), 1), 'primavera', 2])
# Inverno: lago congelado com cristais de gelo, no canto noroeste
GELO = np.array([1279., 1024.])
add('lago', GELO[0], GELO[1], (GELO[0] - 10, GELO[1] - 6, GELO[0] + 10, GELO[1] + 6), rx=8., ry=4.4, tipo='gelo', flat=True)
LSP.append((GELO[0], GELO[1], 10))
for dx, dy, sz in ((-10.5, -1, 6.5), (9.5, -3, 5.5), (4, 4.5, 4.5)):
    q = GELO + (dx, dy); add('cristal', q[0], q[1], (q[0] - 3, q[1] - 6, q[0] + 3, q[1] + 1), s=sz); LSP.append((q[0], q[1], 2.5))
    LFEY.append([round(float(q[0]), 1), round(float(q[1] - 2), 1), 'inverno', 1])
# Verão: praça do sol no fim da avenida leste
SOL = LST[4][-1] + (14, -2)
add('praca_sol', SOL[0], SOL[1], (SOL[0] - 10, SOL[1] - 6, SOL[0] + 10, SOL[1] + 6), rx=9., ry=5., flat=True)
LSP.append((SOL[0], SOL[1], 10)); LFEY.append([round(float(SOL[0]), 1), round(float(SOL[1]), 1), 'verao', 2])
# Outono: pomar de macieiras ruivas a sudoeste
POM = np.array([1318., 1128.])                          # entre os dois anéis de fora
add('pomar', POM[0], POM[1], (POM[0] - 15, POM[1] - 15, POM[0] + 15, POM[1] + 2), w=26., d=11.)
LSP.append((POM[0] - 7, POM[1] - 5, 8)); LSP.append((POM[0] + 7, POM[1] - 5, 8))

LSPa = [np.array(LSP, float)]


def l_ok(x, y, s, longe=2.6):
    foot = np.array([(x - s * .22, y), (x + s * .3, y), (x + s * .3, y - s * .15), (x - s * .22, y - s * .15)])
    if not LIN[np.clip(foot[:, 1].astype(int), 0, WW - 1), np.clip(foot[:, 0].astype(int), 0, WW - 1)].all(): return False
    if (at('riv', foot[:, 0], foot[:, 1]) < 2.2).any(): return False
    if em_grade(D_RUA, foot[:, 0], foot[:, 1]).min() < longe: return False
    if sob_raizes(x, y, 3) or sob_raizes(x + s * .3, y, 3): return False
    if atras_do_tronco(x, y + 5): return False                                   # pé do tronco e o que fica atrás dele
    if ((x - LT[0]) / 50) ** 2 + ((y - LT[1] - 3) / 21) ** 2 < 1: return False      # praça do anel, em volta do tronco
    A = LSPa[0]
    return bool(((x - A[:, 0]) ** 2 + ((y - A[:, 1]) * 1.25) ** 2 > (s * .26 + A[:, 2]) ** 2).all())


def ocupa(x, y, r):
    LSP.append((x, y, r)); LSPa[0] = np.vstack([LSPa[0], [x, y, r]])


nl = 0


def casa(x, y, s):
    global nl
    c_ = court_at(x, y)
    if rl.random() < .38:
        add('elfcottage', x, y, (x - s * .32, y - s * .52, x + s * .34, y + s * .05), s=float(s), court=c_)
    else:
        add('elfhouse', x, y, (x - s * .25, y - s * .9, x + s * .35, y + s * .05), s=float(s), court=c_)
    ocupa(x, y, s * .2); nl += 1
    if nl % 3 == 0: LFEY.append([round(float(x), 1), round(float(y - s * .25), 1), c_, 1])


# jardins redondos, dois por corte, antes das casas
nj = {c: 0 for c in PAL}
for k in range(4000):
    a = rl.uniform(0, 2 * np.pi); r_ = np.sqrt(rl.uniform(.15, .9))
    x, y = LC[0] + np.cos(a) * LRX * r_, LC[1] + np.sin(a) * LRY * r_; c_ = court_at(x, y)
    if nj[c_] >= 2: continue
    w_ = rl.uniform(11, 14); d_ = w_ * .52
    cant = [(x - w_ / 2, y), (x + w_ / 2, y), (x, y - d_ / 2), (x, y + d_ / 2), (x, y)]
    if all(LIN[int(b), int(a_)] and at('riv', a_, b)[0] > 2.5 for a_, b in cant) and em_grade(D_RUA, *np.array(cant).T).min() > 2.4 \
            and not any(sob_raizes(a_, b, 2) for a_, b in cant) and not atras_do_tronco(x, y) and l_ok(x, y + d_ / 2, w_ * 1.6, longe=1.8):
        add('jardim', x, y, (x - w_ / 2 - 1, y - d_ / 2 - 1, x + w_ / 2 + 1, y + d_ / 2 + 1), w=float(w_), d=float(d_), court=c_, flat=True, oval=True)
        ocupa(x - w_ * .25, y, w_ * .3); ocupa(x + w_ * .25, y, w_ * .3); nj[c_] += 1
# casas: primeiro de frente para as ruas, dos dois lados; depois o miolo das quadras
for L in LST:
    L = np.asarray(L, float); sL = np.r_[0, np.cumsum(np.hypot(*np.diff(L, axis=0).T))]
    pos = rl.uniform(2, 6)
    while pos < sL[-1]:
        k = min(int(np.searchsorted(sL, pos)), len(L) - 2); tg = L[k + 1] - L[k]; tg = tg / max(np.hypot(*tg), 1e-6); nv = np.array([-tg[1], tg[0]])
        for sd in (-1, 1):
            s_ = rl.uniform(8.5, 11)
            q = L[k] + nv * sd * rl.uniform(4.3, 5.2) + tg * rl.uniform(-1, 1) + (0, 1.2 if sd * nv[1] > 0 else 0)
            if l_ok(q[0], q[1], s_): casa(q[0], q[1], s_)
        pos += rl.uniform(6, 8)
print('Eldarya: casas na frente das ruas', nl)
# árvores da cor da corte entre as casas
na = 0
for k in range(8000):
    if na >= 34: break
    a = rl.uniform(0, 2 * np.pi); r_ = np.sqrt(rl.uniform(.1, 1))
    x, y = LC[0] + np.cos(a) * LRX * r_, LC[1] + np.sin(a) * LRY * r_
    r0 = rl.uniform(2.6, 3.6)
    if l_ok(x, y, r0 * 3.2, longe=2.):
        c_ = court_at(x, y)
        add('tree', x, y, (x - r0 * 1.4, y - r0 * 2.6, x + r0 * 1.4, y + r0 * .4), r=float(r0), tint=TINT_COURT[c_][int(rl.integers(3))], edge=True, trunk=True)
        ocupa(x, y, r0 * .8); na += 1
for k in range(60000):
    if nl >= 300: break
    a = rl.uniform(0, 2 * np.pi); r_ = np.sqrt(rl.uniform(.06, 1))
    x, y = LC[0] + np.cos(a) * LRX * r_, LC[1] + np.sin(a) * LRY * r_
    s_ = rl.uniform(8.5, 11.5)
    if l_ok(x, y, s_): casa(x, y, s_)
nc = 0
for k in range(6000):
    if nc >= 34: break
    L = LST[1 + rl.integers(len(LST) - 1)]; L = np.asarray(L, float); i = rl.integers(len(L) - 1)
    tg = L[i + 1] - L[i]; tg = tg / max(np.hypot(*tg), 1e-6); nv = np.array([-tg[1], tg[0]])
    q = L[i] + nv * rl.choice([-1, 1]) * 3.4
    if l_ok(q[0], q[1], 4, longe=2.):
        add('canteiro', q[0], q[1], (q[0] - 2.5, q[1] - 1.5, q[0] + 2.5, q[1] + 1.2), s=float(rl.uniform(3.4, 4.4)), court=court_at(*q), flat=True)
        ocupa(q[0], q[1], 1.6); nc += 1
# lanternas pelas ruas de dentro
for L in LANES:
    sL = np.r_[0, np.cumsum(np.hypot(*np.diff(L, axis=0).T))]
    for j, pos in enumerate(np.arange(12, sL[-1] - 6, 26)):
        k = min(int(np.searchsorted(sL, pos)), len(L) - 2); tg = L[k + 1] - L[k]; tg = tg / max(np.hypot(*tg), 1e-6); nv = np.array([-tg[1], tg[0]])
        q = L[k] + nv * (1 if j % 2 else -1) * 2.6
        if LIN[int(q[1]), int(q[0])] and not sob_raizes(*q, 1) and not atras_do_tronco(*q):
            add('lanterna', q[0], q[1], (q[0] - 3, q[1] - 8, q[0] + 3, q[1] + 1), s=5., peca='lanterna_a' if j % 2 else 'lanterna_b')
            ocupa(q[0], q[1], 1.4); LFEY.append([round(float(q[0] - .8), 1), round(float(q[1] - 1.9), 1), 'lanterna', 1])
# casas nas árvores, na mata da corte em volta da cidade
TREEH = []
for k in range(20000):
    if len(TREEH) >= 26: break
    a = rl.uniform(0, 2 * np.pi); r_ = rl.uniform(1.0, 1.25)
    x, y = LC[0] + np.cos(a) * (LRX + 6) * r_, LC[1] + np.sin(a) * (LRY + 4) * r_
    if not (JX0 + 5 < x < JX1 - 5 and JY0 + 5 < y < JY1 - 5): continue
    if dLf[int(y), int(x)] < 3 or dLf[int(y), int(x)] > 16 or at('riv', x, y)[0] < 4 or at('riv', x, y - 6)[0] < 2: continue
    if em_grade(D_RUA, x, y)[0] < 6 or sob_raizes(x, y, 4) or any(np.hypot(x - a_, y - b) < 13 for a_, b in TREEH): continue
    if min(np.hypot(*(np.array([x, y]) - q)) for q in (POM, NASC, GELO, SOL)) < 17: continue
    if min(dpoly(np.array([[x, y]]), r).min() for r in ROADS) < 5: continue
    c_ = court_at(x, y); s_ = rl.uniform(12.5, 15)
    add('treehouse', x, y, (x - s_ * .45, y - s_ * 1.05, x + s_ * .5, y + s_ * .1), s=float(s_), court=c_, tint=TINT_COURT[c_][0])
    TREEH.append((x, y)); SPOTS.append((x, y, 4.5)); LFEY.append([round(float(x + s_ * .05), 1), round(float(y - s_ * .55), 1), c_, 1])
for k in range(6):
    for t in range(40):
        x, y = LC[0] + rl.uniform(-LRX, LRX) * .9, LC[1] + rl.uniform(-LRY, LRY) * .9
        if LIN[int(y), int(x)] and l_ok(x, y, 14):
            add('fairyring', x, y, (x - 5, y - 4, x + 5, y + 3), r=3.2, flat=True); ocupa(x, y, 4); break
NEW_L1 = len(NEW)
print('Eldarya: casas', nl, '| jardins', sum(nj.values()), '| canteiros', nc, '| árvores', na, '| casas nas árvores', len(TREEH))
for a, b, c in LSP: SPOTS.append((a, b, c))
ROADS = ROADS + LST

# =====================================================================================
# Reino de Avalon: a maior capital humana do continente, fundada por Arthur. Fica na ilha
# que os dois rios fazem ao se encontrar; a muralha acompanha as margens e fecha no sopé
# das montanhas, a sudoeste. No alto da ponta norte, atrás de um muro próprio, Camelot e o
# salão da Távola Redonda; no meio, a praça da espada na pedra; a oeste, a liça dos
# torneios; a leste, do outro lado do rio, o Lago da Dama, com a ilha de Avalon e
# Excalibur saindo da água. Telhados de ardósia azul quase todos: de longe é a cidade azul.
# =====================================================================================
from skimage import measure  # noqa: E402
ra = np.random.default_rng(107)
NEW_A0 = len(NEW)
AY0, AY1, AX0, AX1 = 1000, 1260, 700, 1080
abox = (slice(AY0, AY1), slice(AX0, AX1))
yy_, xx_ = np.mgrid[AY0:AY1, AX0:AX1]
# lago da Dama: o rio leste se abre num lago depois da curva
LK = np.array([1024., 1160.]); LKR = np.array([24., 14.])
ang_ = np.arctan2((yy_ + .5 - LK[1]) / LKR[1], (xx_ + .5 - LK[0]) / LKR[0])
rl_ = 1 + .08 * np.sin(3 * ang_ + .7) + .05 * np.sin(5 * ang_ + 2.1)
dlk = (np.hypot((xx_ + .5 - LK[0]) / LKR[0], (yy_ + .5 - LK[1]) / LKR[1]) - rl_) * LKR.min()
F['vOld'][abox] = np.minimum(F['vOld'][abox], dlk)
F['riv'][abox] = np.minimum(F['vOld'][abox], F['vNew'][abox])
F['pine'][abox] = np.where(dlk < 3, np.minimum(F['pine'][abox], -5), F['pine'][abox])
LAKEBOX = (LK[0] - LKR[0] - 6, LK[1] - LKR[1] - 6, LK[0] + LKR[0] + 6, LK[1] + LKR[1] + 6)

# a terra entre os rios, cortada no sopé das montanhas; a muralha fica 4 unidades para dentro da margem
_l, _ = ndi.label(F['riv'][abox] > 2.2)
AVL = (_l == _l[1144 - AY0, 882 - AX0]) & ((yy_ + .5 - 1160) < (xx_ + .5 - 775) * .3)
CIA = ndi.binary_opening(ndi.binary_erosion(AVL, iterations=4), iterations=3)
_l, _ = ndi.label(CIA); CIA = _l == _l[1144 - AY0, 882 - AX0]
_c = max(measure.find_contours(CIA.astype(float), .5), key=len)
_c = np.c_[_c[:, 1] + AX0 + .5, _c[:, 0] + AY0 + .5]
_s = np.r_[0, np.cumsum(np.hypot(*np.diff(_c, axis=0).T))]
_u = np.arange(0, _s[-1], 5.)
AWALL = np.c_[np.interp(_u, _s, _c[:, 0]), np.interp(_u, _s, _c[:, 1])]
AWALL = np.c_[ndi.gaussian_filter1d(AWALL[:, 0], 1., mode='wrap'), ndi.gaussian_filter1d(AWALL[:, 1], 1., mode='wrap')]
AWALL = np.vstack([AWALL, AWALL[:1]])
CITYA = np.zeros((WW, WW), bool)
CITYA[abox] = MPath(AWALL).contains_points(np.c_[xx_.ravel() + .5, yy_.ravel() + .5]).reshape(xx_.shape)
dA = ndi.distance_transform_edt(~CITYA[940:1320, 640:1140]).astype(np.float32)
dAf = np.full((WW, WW), 999., np.float32); dAf[940:1320, 640:1140] = dA


def no_muro(alvo):
    return tuple(AWALL[int(np.argmin(np.hypot(*(AWALL - alvo).T)))])


AG = {'NE': no_muro((938, 1098)), 'O': no_muro((790, 1158)), 'S': no_muro((895, 1198)), 'L': no_muro((993, 1152))}
# cidadela: um muro em arco fecha a ponta norte, com Camelot e a Távola dentro
_yc = 1126.
_w = AWALL[(np.abs(AWALL[:, 1] - _yc) < 3) & (AWALL[:, 0] < 893)]; _e = AWALL[(np.abs(AWALL[:, 1] - _yc) < 3) & (AWALL[:, 0] > 893)]
CW, CE = _w[np.argmax(_w[:, 0])], _e[np.argmin(_e[:, 0])]
_t = np.linspace(0, 1, 9)
CWALL = np.c_[CW[0] + (CE[0] - CW[0]) * _t, CW[1] + (CE[1] - CW[1]) * _t + np.sin(np.pi * _t) * 7]
CG = tuple(CWALL[4])
CIT = CITYA & np.zeros((WW, WW), bool)
CIT[abox] = CITYA[abox] & ((yy_ + .5) < np.interp(xx_ + .5, CWALL[:, 0], CWALL[:, 1]))
PA = np.array([890., 1156.])                      # praça da espada na pedra
ASTREETS = [np.array(s_, float) for s_ in [
    [AG['O'], (812, 1163), (840, 1163), (862, 1160), PA + (-12, 1)],
    [AG['S'], (894, 1184), (891, 1172), PA + (0, 8)],
    [AG['L'], (968, 1162), (944, 1163), (918, 1160), PA + (12, 1)],
    [AG['NE'], (928, 1112), (912, 1130), (900, 1144), PA + (6, -6)],
    [PA + (-2, -7.5), (891, 1142), CG],
    [(840, 1163), (842, 1176), (852, 1188), (870, 1192)],
    [(918, 1160), (926, 1176), (944, 1186), (966, 1184)],
    [(862, 1160), (866, 1146), (878, 1140), (891, 1142)],
]]
for k, s_ in enumerate(ASTREETS):                 # ponta que para perto de outra rua encosta nela
    for end in (0, -1):
        p = s_[end]; others = [o for j, o in enumerate(ASTREETS) if j != k]
        if min(nearest_on(p, o)[0] for o in others) < .3: continue
        d_, q = min((nearest_on(p, o) for o in others), key=lambda t: t[0])
        if d_ < 7: ASTREETS[k] = np.vstack([s_, q]) if end == -1 else np.vstack([q, s_]); s_ = ASTREETS[k]
for s_ in ASTREETS:
    add('street', s_[:, 0].mean(), s_[:, 1].mean(), (s_[:, 0].min() - 3, s_[:, 1].min() - 3, s_[:, 0].max() + 3, s_[:, 1].max() + 3), pts=s_.tolist(), flat=True, w=4.)
wall_line(AWALL, skip=list(AG.values()), tower_every=26, h=2.9)
for g in AG.values():
    add('gate', g[0], g[1] + .4, (g[0] - 7, g[1] - 9, g[0] + 7, g[1] + 2), s=S_WALL * 1.25)
wall_line(CWALL, skip=[CG], tower_every=14, h=3.2)
add('gate', CG[0], CG[1] + .4, (CG[0] - 7, CG[1] - 9, CG[0] + 7, CG[1] + 2), s=S_WALL * 1.15)
# estradas de fora e as pontes
AROADS = []


def estrada(pts):
    pts = np.array(pts, float); AROADS.append(pts)
    add('road', pts[:, 0].mean(), pts[:, 1].mean(), (pts[:, 0].min() - 3, pts[:, 1].min() - 3, pts[:, 0].max() + 3, pts[:, 1].max() + 3), pts=pts.tolist(), flat=True)
    for k in range(1, len(pts)):
        a, b = pts[k - 1], pts[k]
        q = a + (b - a) * np.linspace(0, 1, 40)[:, None]; rv = at('riv', q[:, 0], q[:, 1])
        if rv.min() < 0:
            i = int(np.argmin(rv)); bridge_at(*q[i], math.atan2(b[1] - a[1], b[0] - a[0])); break


estrada([AG['NE'], (946, 1090), (956, 1072), (964, 1058)])
estrada([AG['O'], (776, 1163), (758, 1167), (742, 1170)])
estrada([AG['S'], (895, 1212), (890, 1230)])
estrada([AG['L'], (1001, 1151), (1006, 1148)])
# marcos
ARES = []                                          # (x, y, meia largura, quanto sobe, quanto desce)
add('camelot', 902, 1117, (902 - 22, 1117 - 40, 902 + 22, 1117 + 5), s=28.); ARES.append((902, 1117, 24, 40, 5))
add('tavola', 866, 1121, (866 - 10, 1121 - 15, 866 + 10, 1121 + 3), s=22.); ARES.append((866, 1121, 11, 15, 3))
add('plaza', PA[0], PA[1], (PA[0] - 14, PA[1] - 9, PA[0] + 14, PA[1] + 9), rx=12.5, ry=7.5, flat=True); ARES.append((PA[0], PA[1], 13, 9, 8))
add('espada_pedra', PA[0], PA[1] + 1, (PA[0] - 5, PA[1] - 6, PA[0] + 5, PA[1] + 3), s=7.)
for k, (dx, dy) in enumerate([(-8, -3), (-6, 4), (7, -3.5), (8, 3.5)]):
    add('stall', PA[0] + dx, PA[1] + dy, (PA[0] + dx - 4, PA[1] + dy - 5, PA[0] + dx + 4, PA[1] + dy + 2), s=4., col=['#3f5f9c', '#b3322c', '#e0b341', '#3f5f9c'][k])
add('temple', 938, 1151, (938 - 14, 1151 - 21, 938 + 19, 1151 + 6), s=19.); ARES.append((940, 1151, 15, 18, 6))
LI = np.array([823., 1151.])
add('lica', LI[0], LI[1], (LI[0] - 16, LI[1] - 13, LI[0] + 16, LI[1] + 1), w=28., d=9., flat=False); ARES.append((LI[0], LI[1], 16, 13, 2))
for k, (dx, dy) in enumerate([(-19, -2), (19, -3), (-19, -9), (19, -10)]):
    q = LI + (dx, dy); add('tent', q[0], q[1], (q[0] - 6, q[1] - 7, q[0] + 6, q[1] + 1), s=6., col=['#b3322c', '#3f5f9c', '#e0b341', '#e8e2d0'][k])
    ARES.append((q[0], q[1], 4, 5, 1))
add('tower', 958, 1183, (958 - 6, 1183 - 26, 958 + 7, 1183 + 3), s=16., roof='cobre', crenel=False); ARES.append((958, 1183, 4, 6, 3))   # torre de Merlin
add('chapel', 852, 1182, (852 - 9, 1182 - 22, 852 + 12, 1182 + 3), s=14.); ARES.append((853, 1182, 8, 14, 3))
add('tower', 882, 1106, (882 - 5, 1106 - 20, 882 + 6, 1106 + 3), s=12., roof='ardósia', crenel=True); ARES.append((882, 1106, 4, 6, 3))
# dentro da cidadela: jardim real, cavalariças e o bosque da ponta norte
add('jardim', 872, 1103, (872 - 9, 1103 - 4, 872 + 9, 1103 + 4), w=16., d=7., court='verao', flat=True); ARES.append((872, 1103, 9, 4, 4))
for k, (x, y) in enumerate([(924, 1124.5), (931, 1121.5)]):
    add('house', x, y, (x - 4, y - 8, x + 7, y + 1), s=6.2, roof='ardósia', kind='long', timber=False); ARES.append((x, y, 4, 6, 1))
_nt = 0
for k in range(3000):
    if _nt >= 34: break
    x, y = ra.uniform(840, 960), ra.uniform(1058, 1128)
    if not CIT[int(y), int(x)] or dpoly(np.array([[x, y]]), AWALL).min() < 3 or dpoly(np.array([[x, y]]), CWALL).min() < 3: continue
    if dpoly(np.array([[x, y]]), ASTREETS[4]).min() < 3: continue
    if any(cx - rx - 3 < x < cx + rx + 3 and cy - up - 2 < y < cy + dn + 4 for (cx, cy, rx, up, dn) in ARES): continue
    if any(np.hypot(x - a, (y - b) * 1.2) < 4.2 for a, b in [(o['x'], o['y']) for o in NEW[NEW_A0:] if o['k'] == 'tree']): continue
    r0 = ra.uniform(2.4, 3.4)
    add('tree', x, y, (x - r0 * 1.4, y - r0 * 2.6, x + r0 * 1.4, y + r0 * .4), r=float(r0), tint=str(ra.choice(['clara', 'clara', 'verão'])), edge=True, trunk=True); _nt += 1
# no lago: a ilha de Avalon e o braço com Excalibur
add('ilha', LK[0] + 5, LK[1] - 1, (LK[0] - 10, LK[1] - 19, LK[0] + 20, LK[1] + 9), rx=12., ry=7.)
EXC = LK + (-12, 6)
add('excalibur', EXC[0], EXC[1], (EXC[0] - 5, EXC[1] - 11, EXC[0] + 5, EXC[1] + 2), s=11.)
# beira do lago: juncos na água rasa e folhas de lírio
_nb = 0
for a_ in np.linspace(0, 2 * np.pi, 60, endpoint=False):
    if _nb >= 14: break
    q = LK + np.array([np.cos(a_) * LKR[0], np.sin(a_) * LKR[1]]) * .93
    if at('riv', *q)[0] > -.3 or ra.random() < .55 or np.hypot(*(q - EXC)) < 6 or abs(q[0] - 1004) < 6 and abs(q[1] - 1150) < 5: continue
    add('reeds', q[0], q[1], (q[0] - 2, q[1] - 3, q[0] + 2, q[1] + 1), s=2.2); _nb += 1
for q in (LK + (-6, -8), LK + (13, 8), LK + (-16, -3), LK + (2, 9.5)):
    if at('riv', *q)[0] < -1: add('lirios', q[0], q[1], (q[0] - 3, q[1] - 2, q[0] + 3, q[1] + 2), s=6., flat=True)
add('pier', 1004.5, 1149.5, (1004.5 - 6, 1149.5 - 6, 1004.5 + 16, 1149.5 + 8), ang=float(.35), flat=True, L=8., boat=True)   # o barco para a ilha


def a_ok(x, y, s):
    foot = np.array([(x - s * .35, y), (x + s * .75, y), (x + s * .75, y - s * .35), (x - s * .35, y - s * .35)])
    fi = (np.clip(foot[:, 1].astype(int), 0, WW - 1), np.clip(foot[:, 0].astype(int), 0, WW - 1))
    if not CITYA[fi].all() or CIT[fi].any(): return False
    if (at('riv', foot[:, 0], foot[:, 1]) < 1.6).any(): return False
    if dpoly(foot, AWALL).min() < 2.4 or dpoly(foot, CWALL).min() < 2.4: return False
    if min(dpoly(foot, s_).min() for s_ in ASTREETS) < 2.4: return False
    return not any(cx - rx - s * .7 < x < cx + rx + s * .3 and cy - up < y < cy + dn + s * .2 for (cx, cy, rx, up, dn) in ARES)


ASP = []


def afree(x, y, r):
    return all((x - a) ** 2 + ((y - b) * 1.25) ** 2 > (r + c) ** 2 for a, b, c in ASP)


na_ = 0
TELHADOS = ['ardósia'] * 12 + ['telha'] * 6 + ['cobre']
ax0_, ay0_, ax1_, ay1_ = AWALL[:, 0].min(), AWALL[:, 1].min(), AWALL[:, 0].max(), AWALL[:, 1].max()
for row, y in enumerate(np.arange(ay0_, ay1_, 3.6)):
    for x in np.arange(ax0_ + (row % 2) * 2.7, ax1_, 5.4):
        xx, yy = x + ra.normal(0, .9), y + ra.normal(0, .6)
        s = ra.uniform(4.4, 6.0)
        if not afree(xx, yy, s * .4) or not a_ok(xx, yy, s): continue
        core_ = np.hypot((xx - PA[0]) / 45, (yy - PA[1]) / 30) < 1
        kind = str(ra.choice(['sobrado', 'sobrado', 'gable', 'long'] if core_ else ['gable', 'long', 'sobrado']))
        ASP.append((xx, yy, s * .4)); na_ += 1
        add('house', xx, yy, (xx - s * .6, yy - s * 1.6, xx + s * 1.1, yy + s * .2), s=s * (1.12 if kind == 'sobrado' else 1), roof=str(ra.choice(TELHADOS)), kind=kind,
            timber=bool(ra.random() < .25), city=True)
for k in range(8000):
    xx, yy = ra.uniform(ax0_, ax1_), ra.uniform(ay0_, ay1_)
    if not CITYA[int(yy), int(xx)]: continue
    s = ra.uniform(3.9, 5.0)
    if not afree(xx, yy, s * .4) or not a_ok(xx, yy, s): continue
    ASP.append((xx, yy, s * .4)); na_ += 1
    add('house', xx, yy, (xx - s * .6, yy - s * 1.6, xx + s * 1.1, yy + s * .2), s=s, roof=str(ra.choice(TELHADOS)),
        kind=str(ra.choice(['gable', 'long', 'sobrado'])), timber=bool(ra.random() < .25), city=True)
NEW_A1 = len(NEW)
print('Avalon: casas', na_)
for a, b, c in ASP: SPOTS.append((a, b, c))
for (cx, cy, rx, up, dn) in ARES: SPOTS.append((cx, cy - up * .4, rx))
SPOTS.append((LK[0] + 6, LK[1] - 1, 8))
ROADS = ROADS + ASTREETS + AROADS
AV_NEVOA = [[round(float(LK[0] + np.cos(a) * LKR[0] * r), 1), round(float(LK[1] + np.sin(a) * LKR[1] * r), 1), round(float(ra.uniform(9, 15)), 1)]
            for a, r in zip(np.linspace(0, 2 * np.pi, 11, endpoint=False), ra.uniform(.2, .95, 11))]

# =====================================================================================
# Grande Arkadia: a cidade do castelo no meio da mata, na terra entre o rio grande (oeste)
# e o riacho (leste). Cresce para o norte a partir do castelo: muralha que acompanha as
# margens, três portões onde chegam a estrada de Kálamos e as duas trilhas, a rua real do
# castelo até a praça do carvalho e, no norte, a igreja com o bosque. Telhado vermelho e
# casas de enxaimel; árvores ladeando a rua real, porque a mata entra na cidade.
# =====================================================================================
rg = np.random.default_rng(109)
NEW_G0 = len(NEW)
GY0, GY1, GX0, GX1 = 1430, 1630, 930, 1090
gbox = (slice(GY0, GY1), slice(GX0, GX1))
yy_, xx_ = np.mgrid[GY0:GY1, GX0:GX1]
_l, _ = ndi.label(F['riv'][gbox] > 2.2)
GLAND = (_l == _l[1560 - GY0, 1011 - GX0]) & ((yy_ + .5) < 1609) & ((yy_ + .5) > 1463) & ~(((yy_ + .5) < 1500) & ((xx_ + .5) > 1061))
_m = ndi.binary_opening(ndi.binary_erosion(GLAND, iterations=4), iterations=3)
_l, _ = ndi.label(_m); _m = _l == _l[1560 - GY0, 1011 - GX0]
_c = max(measure.find_contours(_m.astype(float), .5), key=len)
_c = np.c_[_c[:, 1] + GX0 + .5, _c[:, 0] + GY0 + .5]
_s = np.r_[0, np.cumsum(np.hypot(*np.diff(_c, axis=0).T))]
_u = np.arange(0, _s[-1], 5.)
GWALL = np.c_[np.interp(_u, _s, _c[:, 0]), np.interp(_u, _s, _c[:, 1])]
GWALL = np.c_[ndi.gaussian_filter1d(GWALL[:, 0], 1.2, mode='wrap'), ndi.gaussian_filter1d(GWALL[:, 1], 1.2, mode='wrap')]
GWALL = np.vstack([GWALL, GWALL[:1]])
CITYG = np.zeros((WW, WW), bool)
CITYG[gbox] = MPath(GWALL).contains_points(np.c_[xx_.ravel() + .5, yy_.ravel() + .5]).reshape(xx_.shape)
dG = ndi.distance_transform_edt(~CITYG[1380:1680, 880:1140]).astype(np.float32)
dGf = np.full((WW, WW), 999., np.float32); dGf[1380:1680, 880:1140] = dG


def cruza_muro(a, b):
    """ponto onde o segmento a-b cruza a muralha (o da muralha mais perto da travessia)."""
    q = np.asarray(a, float) + np.linspace(0, 1, 200)[:, None] * (np.asarray(b, float) - np.asarray(a, float))
    dentro = MPath(GWALL).contains_points(q); i = int(np.argmax(dentro != dentro[0]))
    return tuple(GWALL[int(np.argmin(np.hypot(*(GWALL - q[i]).T)))])


# a estrada de Kálamos termina no portão sudoeste; as trilhas, nos portões noroeste e nordeste
_kr = next(o for o in NEW if o['k'] == 'road' and o['pts'][-1] == [1017, 1580.3])
GG = {'SO': cruza_muro((974, 1613), (1011, 1583.5)), 'NO': cruza_muro((956, 1503), (992, 1536)), 'NE': cruza_muro((1072, 1525), (1036, 1563))}
_p = [p for p in _kr['pts'] if not CITYG[int(p[1]), int(p[0])]] + [list(GG['SO'])]
_kr.update(pts=_p, x=float(np.mean([p[0] for p in _p])), y=float(np.mean([p[1] for p in _p])))
GCAST = np.array([1012., 1597.])                  # castelo, na ponta sul
GPL = np.array([1006., 1536.])                    # praça do carvalho
GIG = np.array([1012., 1487.])                    # igreja, no norte
GSTREETS = [np.array(s_, float) for s_ in [
    [(1012, 1563), (1009, 1552), GPL + (1, 6.5)],                                      # rua real, do castelo à praça
    [GPL + (2, -6.5), (1009, 1516), (1011, 1500), (1013, 1492)],                       # e da praça à igreja
    [GG['NO'], (985, 1527), GPL + (-10, 0)],
    [GG['NE'], (1040, 1533), GPL + (10, 0)],
    [GG['SO'], (982, 1586), (983, 1563), (991, 1546), GPL + (-8, 4)],
    [(1040, 1533), (1046, 1552), (1048, 1572)],                                        # rua de dentro, leste
    [(985, 1527), (988, 1506), (996, 1494), (1004, 1490)],                             # e as do norte
    [(1040, 1533), (1041, 1510), (1032, 1495), (1022, 1491)],
    [(988, 1506), (1009, 1508), (1041, 1510)],
]]
for k, s_ in enumerate(GSTREETS):                 # ponta que para perto de outra rua encosta nela
    for end in (0, -1):
        p = s_[end]; others = [o for j, o in enumerate(GSTREETS) if j != k]
        if min(nearest_on(p, o)[0] for o in others) < .3 or min(np.hypot(*(p - np.asarray(g))) for g in GG.values()) < .5: continue
        d_, q = min((nearest_on(p, o) for o in others), key=lambda t: t[0])
        if d_ < 7: GSTREETS[k] = np.vstack([s_, q]) if end == -1 else np.vstack([q, s_]); s_ = GSTREETS[k]
for s_ in GSTREETS:
    add('street', s_[:, 0].mean(), s_[:, 1].mean(), (s_[:, 0].min() - 3, s_[:, 1].min() - 3, s_[:, 0].max() + 3, s_[:, 1].max() + 3), pts=s_.tolist(), flat=True, w=3.4)
wall_line(GWALL, skip=list(GG.values()), tower_every=24, h=2.8)
for g in GG.values():
    add('gate', g[0], g[1] + .4, (g[0] - 7, g[1] - 9, g[0] + 7, g[1] + 2), s=S_WALL * 1.2)
# a trilha do nordeste ganha ponte no riacho
_q = np.array(GG['NE']) + np.linspace(0, 1, 60)[:, None] * (np.array([1072., 1525.]) - GG['NE'])
_rv = at('riv', _q[:, 0], _q[:, 1])
if _rv.min() < 0:
    _i = int(np.argmin(_rv)); bridge_at(*_q[_i], math.atan2(1525 - GG['NE'][1], 1072 - GG['NE'][0]), main=0)
# o riacho do leste nasce numa lagoa, logo acima da cidade
_w = np.argwhere(F['riv'][1470:1510, 1050:1085] < 0); _h = _w[np.argmin(_w[:, 0])] + (1470, 1050)
GNASC = np.array([_h[1] + .5, _h[0] - 2.])
add('lago', GNASC[0], GNASC[1], (GNASC[0] - 7, GNASC[1] - 5, GNASC[0] + 7, GNASC[1] + 4), rx=5., ry=3., tipo='nascente', flat=True)
# marcos. Cada um guarda a caixa que ocupa no desenho, onde nada mais pode ficar.
GFOOT = []


def marco(k, x, y, caixa_, **kw):
    add(k, x, y, (caixa_[0] - 1, caixa_[1] - 1, caixa_[2] + 1, caixa_[3] + 1), **kw); GFOOT.append(caixa_)


marco('castle', GCAST[0], GCAST[1], (GCAST[0] - 19, GCAST[1] - 33, GCAST[0] + 32, GCAST[1] + 5.5), s=24.)
marco('plaza', GPL[0], GPL[1], (GPL[0] - 10.5, GPL[1] - 6.8, GPL[0] + 10.5, GPL[1] + 6.8), rx=10., ry=6.5, flat=True)
marco('tree', GPL[0] - 3.5, GPL[1] + 1.5, (GPL[0] - 10, GPL[1] - 12, GPL[0] + 3, GPL[1] + 2.5), r=5., tint='clara', edge=True, trunk=True)   # o carvalho da praça
marco('well', GPL[0] + 5, GPL[1] + 3, (GPL[0] + 3, GPL[1] - 1, GPL[0] + 7.5, GPL[1] + 3.6), s=5.)
for k, (dx, dy) in enumerate([(4.5, -3.5), (8, -1.2), (-8.5, 3.5), (7.5, 4.8)]):
    q = GPL + (dx, dy); marco('stall', q[0], q[1], (q[0] - 1.8, q[1] - 3, q[0] + 2, q[1] + .6), s=3.8, col=['#a3473b', '#d9b24a', '#58698c', '#5f9c8c'][k])
marco('chapel', GIG[0], GIG[1], (GIG[0] - 5.5, GIG[1] - 20, GIG[0] + 15, GIG[1] + 1.5), s=17.)
GPARK = [(995, 1486), (1003, 1478), (1036, 1484), (1044, 1494), (1029, 1478), (991, 1496)]   # bosque em volta da igreja

GHP = []                                           # pegadas das casas (o chão que ocupam)


def bate(caixa_, lista, folga=(.6, 1.)):
    x0, y0, x1, y1 = caixa_
    return any(x0 < a[2] + folga[0] and a[0] < x1 + folga[0] and y0 < a[3] + folga[1] and a[1] < y1 + folga[1] for a in lista)


def pontos(caixa_, n=5):
    x0, y0, x1, y1 = caixa_
    return np.array([(x0 + (x1 - x0) * i / (n - 1), y0 + (y1 - y0) * j / 2) for i in range(n) for j in range(3)])


def g_ok(chao, vista, rua=2.):
    q = pontos(chao)
    if not CITYG[q[:, 1].astype(int), q[:, 0].astype(int)].all(): return False
    if (at('riv', q[:, 0], q[:, 1]) < 2).any(): return False
    if dpoly(q, GWALL).min() < 2.8: return False
    v = pontos(vista, 6)                           # nem o chão nem o telhado podem ficar em cima de uma rua
    return min(dpoly(v, s_).min() for s_ in GSTREETS) > rua


ng = 0
TEL = ['telha'] * 7 + ['ardósia'] * 2 + ['palha']


def g_casa(x, y, s, kind):
    global ng
    chao = (x - .5 * s, y - .45 * s, x + 1.12 * s, y + .05 * s)
    vista = (x - .5 * s, y - (1.3 if kind == 'sobrado' else 1.05) * s, x + 1.12 * s, y + .05 * s)
    if not g_ok(chao, vista) or bate(chao, GHP, (.35, .55)) or bate(vista, GFOOT, (.4, .4)): return False
    GHP.append(chao); ng += 1
    add('house', x, y, (x - s * .6, y - s * 1.4, x + s * 1.2, y + s * .2), s=float(s), roof=str(rg.choice(TEL)), kind=kind, timber=bool(rg.random() < .45), city=True)
    return True


# 1) casas de frente para as ruas, dos dois lados, do centro para fora
for s_ in sorted(GSTREETS, key=lambda s_: np.hypot(*(s_.mean(0) - GPL))):
    sL = np.r_[0, np.cumsum(np.hypot(*np.diff(s_, axis=0).T))]
    for sd in (-1, 1):
        pos = rg.uniform(1, 3)
        while pos < sL[-1]:
            k = min(int(np.searchsorted(sL, pos)), len(s_) - 2); tg = s_[k + 1] - s_[k]; tg = tg / max(np.hypot(*tg), 1e-6); nv = np.array([-tg[1], tg[0]]) * sd
            s = rg.uniform(4.8, 5.8); kind = str(rg.choice(['sobrado', 'gable', 'long'] if np.hypot(*(s_[k] - GPL)) < 30 else ['gable', 'long', 'long', 'sobrado']))
            c = s_[k] + tg * (pos - sL[k])
            placed = False
            for dist in np.arange(2.6, 9, .6):     # a casa mais perto da rua que couber, sem o telhado passar por cima dela
                q = c + nv * dist
                if g_casa(q[0] - .31 * s, q[1] + (.2 * s if nv[1] < 0 else 1.15 * s) * (1 if abs(nv[1]) > .5 else .5) + rg.normal(0, .2), s, kind):
                    placed = True; break
            pos += s * 1.62 if placed else 1.2
print('Arkadia: casas de frente para a rua', ng)
# 2) árvores: ladeando a rua real e no bosque da igreja, só onde não cobrem casa nenhuma
ngt = 0


def g_arvore(x, y, r):
    global ngt
    chao = (x - r * .8, y - r * .5, x + r * .8, y + r * .3)
    vista = (x - r * 1.3, y - r * 2.4, x + r * 1.3, y + r * .3)
    if not g_ok(chao, chao, 1.1) or bate(chao, GHP + GFOOT, (.3, .3)): return False
    for a in GHP:                                  # a copa não pode cobrir a frente de uma casa que fica atrás
        if vista[0] < a[2] and a[0] < vista[2] and vista[1] < a[3] and a[3] < y: return False
    GFOOT.append((x - r * .9, y - r * 1.2, x + r * .9, y + r * .3)); ngt += 1
    add('tree', x, y, (x - r * 1.4, y - r * 2.6, x + r * 1.4, y + r * .4), r=float(r), tint=str(rg.choice(['clara', 'clara', 'verão'])), edge=True, trunk=True)
    return True


for s_ in GSTREETS[:2]:
    sL = np.r_[0, np.cumsum(np.hypot(*np.diff(s_, axis=0).T))]
    for pos in np.arange(3, sL[-1] - 2, 5.5):
        k = min(int(np.searchsorted(sL, pos)), len(s_) - 2); tg = s_[k + 1] - s_[k]; tg = tg / max(np.hypot(*tg), 1e-6); nv = np.array([-tg[1], tg[0]])
        for sd in (-1, 1):
            q = s_[k] + tg * (pos - sL[k]) + nv * sd * 3.3
            g_arvore(q[0], q[1], rg.uniform(1.8, 2.2))
for p in GPARK:
    for t in range(20):
        if g_arvore(p[0] + rg.normal(0, 3), p[1] + rg.normal(0, 2), rg.uniform(2.3, 3.)): break
# 3) o miolo das quadras, em fileiras
for y in np.arange(1470, 1610, 2.):
    for x in np.arange(968, 1064, 1.8):
        s = rg.uniform(4.4, 5.3)
        g_casa(x + rg.normal(0, .4), y + rg.normal(0, .3), s, str(rg.choice(['gable', 'long', 'long'])))
# 4) e árvores de quintal no que sobrou
for t in range(3000):
    if ngt >= 95: break
    g_arvore(rg.uniform(968, 1062), rg.uniform(1468, 1606), rg.uniform(1.9, 2.6))
NEW_G1 = len(NEW)
print('Arkadia: casas', ng, '| árvores', ngt)
for a in GFOOT + GHP: SPOTS.append(((a[0] + a[2]) / 2, (a[1] + a[3]) / 2, max(a[2] - a[0], a[3] - a[1]) * .6))
SPOTS.append((GNASC[0], GNASC[1], 6))
ROADS = ROADS + GSTREETS

# =====================================================================================
# Reino de Aethra: o reino da magia elemental e da harmonia entre a
# cidade e a natureza. Sem muralha: um anel de pedras de runa marca o limite, e a mata e
# as lavouras chegam até as casas. No centro, o Colégio dos Quatro Elementos; em volta, um
# santuário por elemento, cada um no fim de uma avenida: o Ar ao norte, junto ao rio; o
# Fogo a leste; a Terra a oeste, olhando as montanhas; e a Água ao sul, na fonte de onde
# nasce o riacho. Telhados de musgo e palha, muitas árvores e jardins entre as casas.
# =====================================================================================
rx_ = np.random.default_rng(113)
NEW_X0 = len(NEW)
XC = np.array([1540., 1842.])                     # o Colégio
XRX, XRY = 72., 47.
XY0, XY1, XX0, XX1 = 1780, 1910, 1460, 1630
xbox = (slice(XY0, XY1), slice(XX0, XX1))
yy_, xx_ = np.mgrid[XY0:XY1, XX0:XX1]
_el = (((xx_ + .5 - XC[0]) / XRX) ** 2 + ((yy_ + .5 - XC[1] - 2) / XRY) ** 2 < 1) & (F['riv'][xbox] > 3.)
_l, _ = ndi.label(_el)
XIN = np.zeros((WW, WW), bool); XIN[xbox] = _l == _l[int(XC[1]) - XY0, int(XC[0]) - XX0]
dX = ndi.distance_transform_edt(~XIN[1720:1970, 1400:1690]).astype(np.float32)
dXf = np.full((WW, WW), 999., np.float32); dXf[1720:1970, 1400:1690] = dX
# os santuários
XSAN = {'ar': np.array([1556., 1818.]), 'fogo': np.array([1592., 1858.]), 'terra': np.array([1490., 1848.]), 'agua': np.array([1522., 1876.])}
XLAGO = np.array([1538., 1877.])                   # a fonte: o riacho nasce dela
# avenidas do Colégio aos santuários, o anel e as ruas que levam às estradas
_anel_t = np.linspace(0, 2 * np.pi, 181)
_anel = np.c_[XC[0] + 2 + np.cos(_anel_t) * 40, XC[1] + 3 + np.sin(_anel_t) * 23]
XSTREETS = [np.array(s_, float) for s_ in [
    [XC + (17, -6), (1551, 1830), XSAN['ar'] + (0, 4)],
    [XC + (10, 12), (1566, 1854), XSAN['fogo'] + (-10, 0)],
    [XC + (-10, 12), (1514, 1851), XSAN['terra'] + (15, 0)],
    [XC + (-2, 17.5), (1535, 1864), XLAGO + (-2, -5.5)],
]]


def anel_trechos(P):
    ok = XIN[P[:, 1].astype(int), P[:, 0].astype(int)] & (at('riv', P[:, 0], P[:, 1]) > 4)
    for c_ in list(XSAN.values()) + [XLAGO]:
        ok &= np.hypot(*(P - c_).T) > 10
    out, cur = [], []
    for p_, o_ in zip(P, ok):
        if o_: cur.append(p_)
        elif cur: out.append(np.array(cur)); cur = []
    if cur: out.append(np.array(cur))
    if len(out) > 1 and ok[0] and ok[-1]: out[0] = np.vstack([out[-1], out[0]]); out = out[:-1]
    return [o for o in out if len(o) > 6]


XSTREETS += [s_[::2] if len(s_) > 12 else s_ for s_ in anel_trechos(_anel)]
for k, s_ in enumerate(XSTREETS):                 # ponta que para perto de outra rua encosta nela
    for end in (0, -1):
        p = s_[end]; others = [o for j, o in enumerate(XSTREETS) if j != k]
        if min(nearest_on(p, o)[0] for o in others) < .3: continue
        d_, q = min((nearest_on(p, o) for o in others), key=lambda t: t[0])
        if d_ < 6: XSTREETS[k] = np.vstack([s_, q]) if end == -1 else np.vstack([q, s_]); s_ = XSTREETS[k]
# estradas e trilhas de fora: param na beira da cidade e seguem até o anel
XROADS = []
for o in OBJ:
    if o['k'] not in ('road', 'trail'): continue
    pts = np.array(o['pts'], float)
    dentro = XIN[np.clip(pts[:, 1].astype(int), 0, WW - 1), np.clip(pts[:, 0].astype(int), 0, WW - 1)]
    if not dentro.any(): continue
    fora = pts[~dentro]
    if len(fora) < 4:                              # trilha que fica toda dentro da cidade
        o['pts'] = []; continue
    i = int(np.argmax(~dentro)) if dentro[0] else len(pts) - 1 - int(np.argmax(~dentro[::-1]))
    q = min((nearest_on(pts[i], s_) for s_ in XSTREETS), key=lambda t: t[0])[1]
    novo = np.vstack([[q], fora]) if dentro[0] else np.vstack([fora, [q]])
    o.update(pts=novo.tolist(), x=float(novo[:, 0].mean()), y=float(novo[:, 1].mean()),
             bb=(novo[:, 0].min() - 3, novo[:, 1].min() - 3, novo[:, 0].max() + 3, novo[:, 1].max() + 3))
    XROADS.append(novo)
    ini = novo if dentro[0] else novo[::-1]        # o trecho de dentro vira rua da cidade (a estrada some no gramado)
    din = XIN[np.clip(ini[:, 1].astype(int), 0, WW - 1), np.clip(ini[:, 0].astype(int), 0, WW - 1)]
    n_ = int(np.argmax(~din)) if (~din).any() else len(ini)
    if n_ >= 1: XSTREETS.append(ini[:n_ + 1])
OBJ[:] = [o for o in OBJ if not (o['k'] in ('road', 'trail') and len(o['pts']) == 0)]
for s_ in XSTREETS:
    add('street', s_[:, 0].mean(), s_[:, 1].mean(), (s_[:, 0].min() - 3, s_[:, 1].min() - 3, s_[:, 0].max() + 3, s_[:, 1].max() + 3), pts=s_.tolist(), flat=True, w=3.)
# marcos, cada um com a caixa que ocupa no desenho
XFOOT = []


def xmarco(k, x, y, caixa_, **kw):
    add(k, x, y, (caixa_[0] - 1, caixa_[1] - 1, caixa_[2] + 1, caixa_[3] + 1), **kw); XFOOT.append(caixa_)


xmarco('praca_el', XC[0], XC[1] + 12, (XC[0] - 11, XC[1] + 5.5, XC[0] + 11, XC[1] + 18.5), rx=10., ry=5.8, flat=True)
xmarco('colegio', XC[0], XC[1] - 1, (XC[0] - 21, XC[1] - 46, XC[0] + 22, XC[1] + 3), s=40.)
xmarco('torre_ar', *XSAN['ar'], (XSAN['ar'][0] - 5, XSAN['ar'][1] - 38, XSAN['ar'][0] + 7, XSAN['ar'][1] + 2), s=27.)
xmarco('torre_fogo', *XSAN['fogo'], (XSAN['fogo'][0] - 5, XSAN['fogo'][1] - 17, XSAN['fogo'][0] + 6, XSAN['fogo'][1] + 2.5), s=19.)
xmarco('zigurate', *XSAN['terra'], (XSAN['terra'][0] - 13, XSAN['terra'][1] - 17, XSAN['terra'][0] + 15, XSAN['terra'][1] + 1.5), s=30.)
xmarco('lago', *XLAGO, (XLAGO[0] - 9.5, XLAGO[1] - 5.5, XLAGO[0] + 9.5, XLAGO[1] + 5.5), rx=8.5, ry=4.8, tipo='nascente', flat=True)
xmarco('torre_agua', *XSAN['agua'], (XSAN['agua'][0] - 4, XSAN['agua'][1] - 14, XSAN['agua'][0] + 4, XSAN['agua'][1] + 2.5), s=17.)
for c_ in XSAN.values():                           # pracinha de cada santuário
    add('plaza', c_[0], c_[1] + 1, (c_[0] - 7, c_[1] - 4, c_[0] + 7, c_[1] + 5), rx=6., ry=3.6, flat=True)
# o anel de pedras de runa que marca o limite, no lugar da muralha
_b = max(measure.find_contours(XIN[xbox].astype(float), .5), key=len)
_b = np.c_[_b[:, 1] + XX0 + .5, _b[:, 0] + XY0 + .5]
_sb = np.r_[0, np.cumsum(np.hypot(*np.diff(_b, axis=0).T))]
nr_ = 0
for k, u in enumerate(np.arange(4, _sb[-1], 17.)):
    q = np.array([np.interp(u, _sb, _b[:, 0]), np.interp(u, _sb, _b[:, 1])])
    if at('riv', *q)[0] < 9 or min(dpoly(q[None], s_).min() for s_ in XSTREETS + XROADS) < 4: continue   # só do lado da terra
    add('runa', q[0], q[1], (q[0] - 2.5, q[1] - 5, q[0] + 2.5, q[1] + 1), s=4.5, peca='runa_alta' if k % 2 else 'runa_pequena'); XFOOT.append((q[0] - 1.2, q[1] - 3.6, q[0] + 1.2, q[1] + .4)); nr_ += 1

# casas, árvores e jardins: mesma regra de Arkadia (pela área que ocupam no desenho, telhado incluído)
XHP = []


def xbate(caixa_, lista, folga=(.6, 1.)):
    x0, y0, x1, y1 = caixa_
    return any(x0 < a[2] + folga[0] and a[0] < x1 + folga[0] and y0 < a[3] + folga[1] and a[1] < y1 + folga[1] for a in lista)


def x_ok(chao, vista, rua=2.):
    q = pontos(chao)
    if not XIN[q[:, 1].astype(int), q[:, 0].astype(int)].all(): return False
    if (at('riv', q[:, 0], q[:, 1]) < 2.5).any(): return False
    return min(dpoly(pontos(vista, 6), s_).min() for s_ in XSTREETS) > rua


nx = 0
XTEL = ['musgo'] * 5 + ['palha'] * 3 + ['telha'] * 2


def x_casa(x, y, s, kind):
    global nx
    chao = (x - .5 * s, y - .45 * s, x + 1.12 * s, y + .05 * s)
    vista = (x - .5 * s, y - (1.3 if kind == 'sobrado' else 1.05) * s, x + 1.12 * s, y + .05 * s)
    if not x_ok(chao, vista) or xbate(chao, XHP, (.5, .7)) or xbate(vista, XFOOT, (.5, .5)): return False
    XHP.append(chao); nx += 1
    add('house', x, y, (x - s * .6, y - s * 1.4, x + s * 1.2, y + s * .2), s=float(s), roof=str(rx_.choice(XTEL)), kind=kind, timber=bool(rx_.random() < .35), city=True)
    return True


nxt = 0


def x_arvore(x, y, r, tint):
    global nxt
    chao = (x - r * .8, y - r * .5, x + r * .8, y + r * .3)
    vista = (x - r * 1.3, y - r * 2.4, x + r * 1.3, y + r * .3)
    if not x_ok(chao, chao, 1.1) or xbate(chao, XHP + XFOOT, (.3, .3)): return False
    for a in XHP + XFOOT:                          # a copa não cobre a frente do que fica atrás
        if vista[0] < a[2] and a[0] < vista[2] and vista[1] < a[3] and a[3] < y: return False
    XFOOT.append((x - r * .9, y - r * 1.2, x + r * .9, y + r * .3)); nxt += 1
    add('tree', x, y, (x - r * 1.4, y - r * 2.6, x + r * 1.4, y + r * .4), r=float(r), tint=tint, edge=True, trunk=True)
    return True


# jardins redondos antes das casas
nxj = 0
for t in range(4000):
    if nxj >= 4: break
    a = rx_.uniform(0, 2 * np.pi); r_ = np.sqrt(rx_.uniform(.2, .85))
    x, y = XC[0] + np.cos(a) * XRX * r_, XC[1] + np.sin(a) * XRY * r_; w_ = rx_.uniform(9, 11); d_ = w_ * .52
    caixa_ = (x - w_ / 2, y - d_ / 2, x + w_ / 2, y + d_ / 2)
    if not x_ok(caixa_, caixa_, 1.6) or xbate(caixa_, XFOOT, (2, 2)): continue
    add('jardim', x, y, (caixa_[0] - 1, caixa_[1] - 1, caixa_[2] + 1, caixa_[3] + 1), w=float(w_), d=float(d_), court=str(rx_.choice(['primavera', 'verao', 'outono'])), flat=True, oval=True)
    XFOOT.append(caixa_); nxj += 1
# avenidas com árvores floridas dos dois lados
for s_ in XSTREETS[:4]:
    sL = np.r_[0, np.cumsum(np.hypot(*np.diff(s_, axis=0).T))]
    for pos in np.arange(5, sL[-1] - 4, 9.):
        k = min(int(np.searchsorted(sL, pos)), len(s_) - 2); tg = s_[k + 1] - s_[k]; tg = tg / max(np.hypot(*tg), 1e-6); nv = np.array([-tg[1], tg[0]])
        for sd in (-1, 1):
            q = s_[k] + tg * (pos - sL[k]) + nv * sd * 3.
            x_arvore(q[0], q[1], rx_.uniform(1.8, 2.2), 'florida')
# casas de frente para as ruas
for s_ in sorted(XSTREETS, key=lambda s_: np.hypot(*(s_.mean(0) - XC))):
    sL = np.r_[0, np.cumsum(np.hypot(*np.diff(s_, axis=0).T))]
    for sd in (-1, 1):
        pos = rx_.uniform(1, 3)
        while pos < sL[-1]:
            k = min(int(np.searchsorted(sL, pos)), len(s_) - 2); tg = s_[k + 1] - s_[k]; tg = tg / max(np.hypot(*tg), 1e-6); nv = np.array([-tg[1], tg[0]]) * sd
            s = rx_.uniform(4.6, 5.6); kind = str(rx_.choice(['gable', 'long', 'long', 'sobrado']))
            c = s_[k] + tg * (pos - sL[k]); placed = False
            for dist in np.arange(2.6, 8, .6):
                q = c + nv * dist
                if x_casa(q[0] - .31 * s, q[1] + (.2 * s if nv[1] < 0 else 1.15 * s) * (1 if abs(nv[1]) > .5 else .5) + rx_.normal(0, .2), s, kind):
                    placed = True; break
            pos += s * 1.9 if placed else 1.3
# o miolo das quadras e, no que sobrar, árvores: a cidade fica dentro de um bosque
for y in np.arange(1795, 1905, 2.):
    for x in np.arange(1465, 1620, 1.8):
        x_casa(x + rx_.normal(0, .5), y + rx_.normal(0, .3), rx_.uniform(4.3, 5.2), str(rx_.choice(['gable', 'long', 'long'])))
for t in range(6000):
    if nxt >= 140: break
    x_arvore(rx_.uniform(1465, 1620), rx_.uniform(1795, 1905), rx_.uniform(1.9, 2.8), str(rx_.choice(['clara', 'clara', 'florida', 'verão'])))
NEW_X1 = len(NEW)
print('Aethra: casas', nx, '| árvores', nxt, '| jardins', nxj, '| runas', nr_)
for a in XFOOT + XHP: SPOTS.append(((a[0] + a[2]) / 2, (a[1] + a[3]) / 2, max(a[2] - a[0], a[3] - a[1]) * .6))
ROADS = ROADS + XSTREETS
# à noite: o brilho dos cristais (posição medida em cada peça) e as janelas do Colégio
XLUZ = [[round(float(XC[0]), 1), round(float(XC[1] - 1 - .95 * 40), 1), 'colegio'],
        [round(float(XSAN['ar'][0]), 1), round(float(XSAN['ar'][1] - 1.39 * 27), 1), 'ar'],
        [round(float(XSAN['fogo'][0]), 1), round(float(XSAN['fogo'][1] - .8 * 19), 1), 'fogo'],
        [round(float(XSAN['terra'][0] + .04 * 26), 1), round(float(XSAN['terra'][1] - .5 * 26), 1), 'terra'],
        [round(float(XSAN['agua'][0]), 1), round(float(XSAN['agua'][1] - .7 * 17), 1), 'agua']]

# ---------------- campos globais ----------------
# urb: 1 em Pulchritus (chão calçado), .5 na cidade velha e .45 na Capital das Estrelas (calçamento quebrado)
urb = np.zeros((WW, WW), np.float32)
urb[CITY] = 1.
urb = np.maximum(urb, OLD * .5)
urb = np.maximum(urb, EIN * .45)
urb[RIN] = 1.
urb[CITYA] = 1.
urb[CIT] = .35                                  # dentro da cidadela, gramado com caminhos
urb[CITYG] = .9
urb[XIN] = .35                                  # Aethra: gramado com caminhos, sem calçamento
F['oculta'] = ndi.gaussian_filter((EIN | LIN | CITYA | CITYG | XIN).astype(np.float32), 1.5)   # trilhas somem nas ruínas e dentro das cidades que têm ruas próprias
urb = ndi.gaussian_filter(urb, .9)
urb[~(F['coast'] > 0)] = 0
F['urb'] = urb.astype(np.float32)
clear = np.maximum(np.clip(1 - (dC - 2) / 6, 0, 1), np.clip(1 - dO / 3, 0, 1) * .45)
clear = np.maximum(clear, np.clip(1 - (dK - 1) / 5, 0, 1))
clear = np.maximum(clear, np.clip(1 - (dEf - 2) / 6, 0, 1))
clear = np.maximum(clear, np.clip(1 - (dRf - 2) / 6, 0, 1))
clear = np.maximum(clear, np.clip(1 - (dLf - 2) / 6, 0, 1))
clear = np.maximum(clear, np.clip(1 - (dAf - 2) / 6, 0, 1))
clear = np.maximum(clear, np.clip(1 - (dGf - 2) / 6, 0, 1))
clear = np.maximum(clear, np.clip(1 - (dXf - 1) / 4, 0, 1))
F['dec'] = (F['dec'] - clear * 40).astype(np.float32)
F['pine'] = (F['pine'] - clear * 40).astype(np.float32)
F['farm'] = (F['farm'] * (1 - np.clip(1 - dC / 4, 0, 1))).astype(np.float32)

# ---------------- objetos que saem para dar lugar às cidades ----------------
NAT = {'tree', 'pine', 'bush', 'flowers', 'tuft', 'rock', 'reeds', 'field', 'house', 'ruin', 'dead', 'well', 'haystack', 'stones'}
spt = np.array([(a, b, c) for a, b, c in SPOTS])
kd = cKDTree(spt[:, :2])
rs = []
for r_ in ROADS:
    for a, b in zip(r_[:-1], r_[1:]):
        n = max(2, int(np.hypot(*(np.asarray(b) - a)) / .4))
        rs.append(np.asarray(a) + np.linspace(0, 1, n)[:, None] * (np.asarray(b) - np.asarray(a)))
kdr = cKDTree(np.vstack(rs))
keep = []; removed = []
for o in OBJ:
    if o['k'] in ('tower', 'castle') and (RIN[int(o['y']), int(o['x'])] or LIN[int(o['y']), int(o['x'])] or CITYA[int(o['y']), int(o['x'])] or CITYG[int(o['y']), int(o['x'])] or XIN[int(o['y']), int(o['x'])]):
        removed.append(o); continue
    if o['k'] in NAT:
        x, y = o['x'], o['y']; xi, yi = int(np.clip(x, 0, WW - 1)), int(np.clip(y, 0, WW - 1))
        drop = dC[yi, xi] < 5 or dK[yi, xi] < 1.5 or dEf[yi, xi] < 3 or dFf[yi, xi] < 1 or dRf[yi, xi] < 5 or dLf[yi, xi] < 3 or dAf[yi, xi] < 5 or dGf[yi, xi] < 5 or dXf[yi, xi] < 2
        if not drop and LAKEBOX[0] - 8 < x < LAKEBOX[2] + 8 and LAKEBOX[1] - 8 < y < LAKEBOX[3] + 8 and np.hypot((x - LK[0]) / (LKR[0] + 7), (y - LK[1]) / (LKR[1] + 7)) < 1:
            drop = at('riv', x, y)[0] < 1.5 or o['k'] == 'pine'   # o que ficou dentro do lago e os pinheiros da beira
        if not drop and OLD[yi, xi]:
            d, j = kd.query([x, y]); drop = d < spt[j, 2] + 3.5 or h01(int(x * 4), int(y * 4), 991) < .5 or o['k'] in ('field', 'house', 'ruin')
        if not drop and RIVFIX[0] < x < RIVFIX[2] and RIVFIX[1] < y < RIVFIX[3] and at('riv', x, y)[0] < 1.2:
            drop = True
        if not drop:
            if kdr.query([x, y])[0] < 3.2: drop = True
            elif dC[yi, xi] < 40 or dK[yi, xi] < 40 or dEf[yi, xi] < 40 or dFf[yi, xi] < 40 or dRf[yi, xi] < 40 or dLf[yi, xi] < 40 or dAf[yi, xi] < 40 or dGf[yi, xi] < 40 or dXf[yi, xi] < 40:
                d, j = kd.query([x, y]); drop = d < spt[j, 2] + 2.5
        if drop:
            removed.append(o); continue
        if o['k'] == 'tree' and dLf[yi, xi] < 60:
            hh = h01(int(x * 4), int(y * 4), 919); c_ = court_at(x, y)
            if h01(int(x * 4), int(y * 4), 921) < np.clip(1 - (dLf[yi, xi] - 28) / 32, 0, 1):   # a cor da corte se dissolve na mata
                removed.append(o); o = dict(o, k='tree', r=float(o.get('r', o.get('h', 6) * .45)), tint=TINT_COURT[c_][int(hh * 3) % 3], edge=o.get('edge', False))
                NEW.append(o); continue
        m_ = F['morte'][yi, xi]
        if o['k'] in ('tree', 'pine') and m_ > .05:
            hh = h01(int(x * 4), int(y * 4), 917)
            if hh < m_ * .75 - .1:
                removed.append(o)
                o = dict(o, k='dead', h=float(o.get('h', o.get('r', 3) * 2.2)) * .8, grey=True)
                NEW.append(o); continue
            elif o['k'] == 'tree' and hh < m_ * 1.3:
                removed.append(o); o = dict(o, tint='cinza'); NEW.append(o); continue
    keep.append(o)
print('removidos', len(removed), {k: sum(1 for o in removed if o['k'] == k) for k in NAT})
OBJ2 = keep + NEW
pickle.dump(OBJ2, open(f'{WD}/objects.pkl', 'wb'))
np.savez(f'{WD}/fields.npz', **F)
print('novos', len(NEW), 'total', len(OBJ2))

# ---------------- visualizador: rótulos, navios ancorados, mana e constelação ----------------
dj = SITE / 'data.json'
d = json.load(open(dj))
for p in d['places']:
    if p['n'] == 'Velha Pulchritus':
        p.update(t='porto', x=298.0, y=1286.0)
if not any(p['n'] == 'Kálamos' for p in d['places']):
    d['places'].append({'n': 'Kálamos', 't': 'cidade', 'x': 0, 'y': 0})
for p in d['places']:
    if p['n'] == 'Kálamos':
        p.update(t='cidade', x=float(KP[0]), y=float(KP[1] + 20))
for p in d['places']:
    if p['n'] == 'Antiga Capital das Estrelas':
        p.update(x=float(EC[0]), y=float(EC[1] + ERY + 6))
d['places'] = [p for p in d['places'] if p['n'] != 'Vila da Constelação de Fraco']
if not any(p['n'] == 'Vilarejo da Constelação de Draco' for p in d['places']):
    d['places'].append({'n': 'Vilarejo da Constelação de Draco', 't': 'vila', 'x': 0, 'y': 0})
for p in d['places']:
    if p['n'] == 'Vilarejo da Constelação de Draco':
        p.update(t='vila', x=float(FC[0]), y=float(FC[1] + 32))
d['fx_const'] = {'stars': [[round(float(x), 1), round(float(y) - 3, 1), m, int(i in BELT)] for i, ((x, y), m) in enumerate(zip(FSTARS, FMAG))],
                 'lines': [list(l) for l in FLINES]}
for p in d['places']:
    if p['n'] == 'Cidade Aventureira de Roma':
        p.update(t='porto', x=480.0, y=1592.0)
for p in d['places']:
    if p['n'] == 'Reino de Avalon':
        p.update(t='castelo', x=890.0, y=1200.0)
if not any(p['n'] == 'Lago da Dama' for p in d['places']):
    d['places'].append({'n': 'Lago da Dama', 't': 'lago', 'x': 0, 'y': 0})
for p in d['places']:
    if p['n'] == 'Lago da Dama':
        p.update(t='lago', x=float(LK[0] + 2), y=float(LK[1] - LKR[1] - 8))
d['fx_avalon'] = {'nevoa': AV_NEVOA, 'espada': [float(EXC[0]), float(EXC[1] - 7)]}
for p in d['places']:
    if p['n'] in ('Reino Ixtal', 'Reino de Aethra'):
        p.update(n='Reino de Aethra', t='castelo', x=float(XC[0]), y=float(XC[1] + XRY + 10))
d['fx_aethra'] = XLUZ
for p in d['places']:
    if p['n'] == 'Grande Arkadia':
        p.update(t='castelo', x=1014.0, y=1618.0)
for p in d['places']:
    if p['n'] == 'Grande Eldarya':
        p.update(t='porto', x=float(LT[0]), y=float(LT[1] + 60))
d['fx_fey'] = LFEY
d['fx_mana'] = {'c': [float(EC[0]), float(EC[1])], 'pts': [[round(float(a), 1), round(float(b), 1)] for a, b, _ in ESP[1:]][:60]}
d['harbor'] = [[243, 1213, 3.1], [239, 1236, 0.2], [219, 1270, 2.9], [205, 1302, 3.3], [203, 1326, 0.1], [251, 1190, 3.0]]
json.dump(d, open(dj, 'w'), ensure_ascii=False, separators=(',', ':'))

# ---------------- blocos afetados, cidade por cidade ----------------


def blocos(boxes):
    return sorted({(i, j) for (x0, y0, x1, y1) in boxes for i in range(int(x0 // 128), int(x1 // 128) + 1) for j in range(int(y0 // 128), int(y1 // 128) + 1)})


def perto(o, dist, lim=45):
    return dist[int(np.clip(o['y'], 0, WW - 1)), int(np.clip(o['x'], 0, WW - 1))] < lim


def caixa(mask):
    ys, xs = np.nonzero(mask)
    return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)


pb = [o['bb'] for o in NEW[:NEW_K0]] + [o['bb'] for o in removed if perto(o, dC) or (RIVFIX[0] < o['x'] < RIVFIX[2] and RIVFIX[1] < o['y'] < RIVFIX[3])]
pb += [caixa(CITY | OLD), RIVFIX]
kb = [o['bb'] for o in NEWK] + [o['bb'] for o in removed if perto(o, dK)] + [caixa(dK < 6)]
eb = [o['bb'] for o in NEW[NEW_E0:NEW_F0]] + [o['bb'] for o in removed if perto(o, dEf) or F['morte'][int(np.clip(o['y'], 0, WW - 1)), int(np.clip(o['x'], 0, WW - 1))] > 0]
eb += [caixa(F['morte'] > 0)]
fb = [o['bb'] for o in NEW[NEW_F0:NEW_F1]] + [o['bb'] for o in removed if perto(o, dFf)] + [(1835, 1590, 1868, 1625)]
rb = [o['bb'] for o in NEW[NEW_R0:NEW_R1]] + [o['bb'] for o in removed if perto(o, dRf)] + [caixa(RIN)]
lb = [o['bb'] for o in NEW[NEW_L0:NEW_L1]] + [o['bb'] for o in removed if perto(o, dLf)] + [caixa(dLf < 61)]
ab = [o['bb'] for o in NEW[NEW_A0:NEW_A1]] + [o['bb'] for o in removed if perto(o, dAf) or (LAKEBOX[0] < o['x'] < LAKEBOX[2] and LAKEBOX[1] < o['y'] < LAKEBOX[3])]
ab += [caixa(CITYA), (LAKEBOX[0] - 10, LAKEBOX[1] - 10, LAKEBOX[2] + 10, LAKEBOX[3] + 10)]
gb = [o['bb'] for o in NEW[NEW_G0:NEW_G1]] + [o['bb'] for o in removed if perto(o, dGf) or o['k'] == 'castle' and abs(o['x'] - 1012) < 3] + [caixa(dGf < 8)]
gb += [b for b in (o['bb'] for o in NEW if o['k'] == 'road' and o['pts'][-1] == list(GG['SO']))]
xb = [o['bb'] for o in NEW[NEW_X0:NEW_X1]] + [o['bb'] for o in removed if perto(o, dXf)] + [caixa(dXf < 6)]
for nome, bx in (('Velha Pulchritus', pb), ('Kálamos', kb), ('Capital das Estrelas', eb), ('Draco', fb), ('Roma', rb), ('Eldarya', lb), ('Avalon', ab), ('Arkadia', gb), ('Aethra', xb)):
    print(f'repintar {nome}:', ' '.join(f'{i} {j}' for i, j in blocos(bx)))
