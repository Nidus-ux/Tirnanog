"""Cidades desenhadas uma a uma, por cima do mundo gerado:
- Velha Pulchritus: cidade portuária murada, com a cidade velha em ruínas do outro lado do rio;
- Kálamos: vila de rio a sudoeste de Grande Arkadia;
- Antiga Capital das Estrelas: as ruínas da grande cidade arrasada, com a mana de morte em volta;
- Vilarejo da Constelação de Draco: povoado cujas casas e vielas desenham Draco (com o cinturão de Órion no corpo), que acende à noite.

Lê o que preparar.py gerou (fields_base.npz, objects_base.pkl), tira a vegetação e os objetos que
ficavam no lugar das cidades, acrescenta muralhas, ruas, casas, pontes etc., e grava fields.npz e
objects.pkl, que é o que pintar.py usa. Também ajusta os rótulos e os navios ancorados em data.json.
No fim, lista os blocos que precisam ser repintados."""
import sys, json, math, pickle, zlib
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from matplotlib.path import Path as MPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import SAIDA, SITE  # noqa: E402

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
# o riacho que atravessa a cidade nascia do nada; agora sai do rio grande, como um braço dele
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
# o rio largo nascia rombudo colado na estrada; agora nasce de uma lagoa ao sul dela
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
# lagoa onde o riacho do norte terminava, ao lado da primeira estrela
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

# ---------------- campos globais ----------------
# urb: 1 na cidade (chão calçado), .5 na cidade velha (calçamento quebrado)
urb = np.zeros((WW, WW), np.float32)
urb[CITY] = 1.
urb = np.maximum(urb, OLD * .5)
urb = np.maximum(urb, EIN * .45)
F['oculta'] = ndi.gaussian_filter(EIN.astype(np.float32), 1.5)   # trilhas e estradas somem dentro das ruínas
urb = ndi.gaussian_filter(urb, .9)
urb[~(F['coast'] > 0)] = 0
F['urb'] = urb.astype(np.float32)
clear = np.maximum(np.clip(1 - (dC - 2) / 6, 0, 1), np.clip(1 - dO / 3, 0, 1) * .45)
clear = np.maximum(clear, np.clip(1 - (dK - 1) / 5, 0, 1))
clear = np.maximum(clear, np.clip(1 - (dEf - 2) / 6, 0, 1))
F['dec'] = (F['dec'] - clear * 40).astype(np.float32)
F['pine'] = (F['pine'] - clear * 40).astype(np.float32)
F['farm'] = (F['farm'] * (1 - np.clip(1 - dC / 4, 0, 1))).astype(np.float32)

# ---------------- objetos que saem para dar lugar à cidade ----------------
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
    if o['k'] in NAT:
        x, y = o['x'], o['y']; xi, yi = int(np.clip(x, 0, WW - 1)), int(np.clip(y, 0, WW - 1))
        drop = dC[yi, xi] < 5 or dK[yi, xi] < 1.5 or dEf[yi, xi] < 3 or dFf[yi, xi] < 1
        if not drop and OLD[yi, xi]:
            d, j = kd.query([x, y]); drop = d < spt[j, 2] + 3.5 or h01(int(x * 4), int(y * 4), 991) < .5 or o['k'] in ('field', 'house', 'ruin')
        if not drop and RIVFIX[0] < x < RIVFIX[2] and RIVFIX[1] < y < RIVFIX[3] and at('riv', x, y)[0] < 1.2:
            drop = True
        if not drop:
            if kdr.query([x, y])[0] < 3.2: drop = True
            elif dC[yi, xi] < 40 or dK[yi, xi] < 40 or dEf[yi, xi] < 40 or dFf[yi, xi] < 40:
                d, j = kd.query([x, y]); drop = d < spt[j, 2] + 2.5
        if drop:
            removed.append(o); continue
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

# ---------------- visualizador: rótulo da cidade e navios ancorados ----------------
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
d['fx_mana'] = {'c': [float(EC[0]), float(EC[1])], 'pts': [[round(float(a), 1), round(float(b), 1)] for a, b, _ in ESP[1:]][:60]}
d['harbor'] = [[243, 1213, 3.1], [239, 1236, 0.2], [219, 1270, 2.9], [205, 1302, 3.3], [203, 1326, 0.1], [251, 1190, 3.0]]
json.dump(d, open(dj, 'w'), ensure_ascii=False, separators=(',', ':'))

# ---------------- blocos afetados ----------------
boxes = [o['bb'] for o in removed + NEW]
ys, xs = np.nonzero(urb > 1e-4)
boxes.append((xs.min() - 1, ys.min() - 1, xs.max() + 2, ys.max() + 2))
blocos = sorted({(i, j) for (x0, y0, x1, y1) in boxes for i in range(int(x0 // 128), int(x1 // 128) + 1) for j in range(int(y0 // 128), int(y1 // 128) + 1)})
print('repintar:', ' '.join(f'{i} {j}' for i, j in blocos))
kb = [o['bb'] for o in NEWK] + [o['bb'] for o in removed if dK[int(np.clip(o['y'], 0, WW - 1)), int(np.clip(o['x'], 0, WW - 1))] < 45]
ys, xs = np.nonzero(dK < 6)
kb.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
kbl = sorted({(i, j) for (x0, y0, x1, y1) in kb for i in range(int(x0 // 128), int(x1 // 128) + 1) for j in range(int(y0 // 128), int(y1 // 128) + 1)})
print('repintar Kálamos:', ' '.join(f'{i} {j}' for i, j in kbl))
eb = [o['bb'] for o in NEW[NEW_E0:NEW_F0]] + [o['bb'] for o in removed if F['morte'][int(np.clip(o['y'], 0, WW - 1)), int(np.clip(o['x'], 0, WW - 1))] > 0 or dEf[int(np.clip(o['y'], 0, WW - 1)), int(np.clip(o['x'], 0, WW - 1))] < 45]
ys, xs = np.nonzero(F['morte'] > 0)
eb.append((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
ebl = sorted({(i, j) for (x0, y0, x1, y1) in eb for i in range(int(x0 // 128), int(x1 // 128) + 1) for j in range(int(y0 // 128), int(y1 // 128) + 1)})
print('repintar Estrelas:', ' '.join(f'{i} {j}' for i, j in ebl))
fb = [o['bb'] for o in NEW[NEW_F0:NEW_F1]] + [o['bb'] for o in removed if dFf[int(np.clip(o['y'], 0, WW - 1)), int(np.clip(o['x'], 0, WW - 1))] < 45]
fb.append((1835, 1590, 1868, 1625))
fbl = sorted({(i, j) for (x0, y0, x1, y1) in fb for i in range(int(x0 // 128), int(x1 // 128) + 1) for j in range(int(y0 // 128), int(y1 // 128) + 1)})
print('repintar Draco:', ' '.join(f'{i} {j}' for i, j in fbl))
