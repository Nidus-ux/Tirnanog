"""Pré-processamento do mundo inteiro (2048 x 2048 unidades).

Gera os campos globais (fields_base.npz), as texturas de ruído periódico (noise.npz) e a lista de objetos
(objects_base.pkl), tudo em coordenadas de mundo e com sementes fixas, para que qualquer bloco pintado
encaixe no vizinho. Depois deste passo vem cidade.py."""
import sys, json, pickle, math, time, zlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import FONTE, SAIDA  # noqa: E402
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ERA, OUT = str(FONTE), str(SAIDA)
WW = 2048
t0 = time.time()
L = lambda f: np.array(Image.open(f'{ERA}/{f}').convert('RGB')).astype(np.float32)
A, B, Cc, D, E, F, G = [L(f'tex{c}.png') for c in 'ABCDEFG']
fl = dict(
    coast=(A[..., 0] - 128) / 2, wd=A[..., 1] * 1.6, dec=(A[..., 2] - 128) / 2,
    pine=(B[..., 0] - 128) / 2, mtn=B[..., 1] - 128, vOld=(B[..., 2] - 128) / 8,
    trailD=Cc[..., 0] / 16, lake=Cc[..., 1] / 255, mo=Cc[..., 2] / 255,
    farm=D[..., 0] / 255, blight=D[..., 1] / 255, dMain=D[..., 2] / 16,
    vNew=(E[..., 0] - 128) / 8, wNew=E[..., 1] / 60, reef=E[..., 2] / 255,
    shade=(F[..., 0] - 128) / 200, hgt=F[..., 1] / 255, cliff=F[..., 2] / 255,
    dT=G[..., 0] / 16, phs=G[..., 1] / 127.5 - 1, phc=G[..., 2] / 127.5 - 1)
fl['riv'] = np.minimum(fl['vOld'], fl['vNew'])
# rio "grande" (bloqueia relevo): rio novo largo, ou rio antigo fora da zona de montanha
fl['rivBig'] = np.where(((fl['vNew'] < .8) & (fl['wNew'] > 1.1)) | ((fl['vOld'] < .8) & (fl['mtn'] < -3)), 0., 9.).astype(np.float32)
fl['rivBigD'] = ndi.distance_transform_edt(fl['rivBig'] > 0).astype(np.float32)
print('campos', round(time.time() - t0, 1))


def at(name, x, y, order=1):
    a = fl[name]
    sc_ = np.ndim(x) == 0
    x = np.atleast_1d(np.asarray(x, float)); y = np.atleast_1d(np.asarray(y, float))
    r = ndi.map_coordinates(a, [np.clip(y - .5, 0, WW - 1), np.clip(x - .5, 0, WW - 1)], order=order, mode='nearest')
    return float(r[0]) if sc_ else r


# ---------------- ruído periódico ----------------
def pnoise(n, feat, seed):
    """ruído periódico n x n com tamanho de feição ~feat texels (FFT + passa-baixa gaussiano)."""
    r = np.random.default_rng(seed)
    w = r.standard_normal((n, n))
    fy = np.fft.fftfreq(n)[:, None]; fx = np.fft.fftfreq(n)[None, :]
    k = np.exp(-(fx * fx + fy * fy) * (np.pi * feat) ** 2 / 2)
    z = np.real(np.fft.ifft2(np.fft.fft2(w) * k))
    return ((z - z.mean()) / z.std()).astype(np.float32)


NZ = {}
# nome: (tamanho da textura, período em unidades de mundo, feição em texels)
specs = {'L': (1024, 2048, 26), 'M': (1024, 1024, 15), 'S': (1024, 256, 12), 'XS': (1024, 128, 6),
         'grain': (1024, 64, 1.2), 'grain2': (1024, 128, 2.5), 'blot': (1024, 2048, 32), 'flow': (512, 2048, 30)}
for i, (k, (n, per, feat)) in enumerate(specs.items()):
    NZ[k] = pnoise(n, feat, 100 + i); NZ[k + '_per'] = np.float32(per)
# fibras do papel: traços finos numa textura periódica
import skia
n = 2048; s = skia.Surface(n, n); c = s.getCanvas(); c.clear(skia.ColorWHITE)
r = np.random.default_rng(5)
for k in range(9000):
    x, y = r.uniform(0, n), r.uniform(0, n); a = r.uniform(0, 6.28); Lf = r.uniform(10, 40)
    for ox in (-n, 0, n):
        for oy in (-n, 0, n):
            if not (-50 < x + ox < n + 50 and -50 < y + oy < n + 50): continue
            p = skia.Path(); p.moveTo(x + ox, y + oy)
            p.quadTo(x + ox + math.cos(a) * Lf / 2 + r.normal(0, 4), y + oy + math.sin(a) * Lf / 2 + r.normal(0, 4), x + ox + math.cos(a) * Lf, y + oy + math.sin(a) * Lf)
            c.drawPath(p, skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=float(r.uniform(.6, 1.4)), Color4f=skia.Color4f(0, 0, 0, float(r.uniform(.05, .14)))))
NZ['fib'] = (1 - s.toarray()[..., 0].astype(np.float32) / 255); NZ['fib_per'] = np.float32(2048 / 8)  # período 256 unidades = 2048 px a S=8
np.savez(f'{OUT}/noise.npz', **NZ)
print('ruído', round(time.time() - t0, 1))


# =============== PODRIDÃO CARMESIM e TERRAS ARRUINADAS ===============
def nzg(name, X, Y):
    T = NZ[name]; per = float(NZ[name + '_per']); n = T.shape[0]
    return ndi.map_coordinates(T, [(Y / per * n) % n - .5, (X / per * n) % n - .5], order=1, mode='grid-wrap').astype(np.float32)


def sm_(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)


YY, XX = np.mgrid[0:WW, 0:WW].astype(np.float32) + .5
landF = sm_(-.3, 1.2, fl['coast'])
_places = json.load(open(f'{ERA}/data.json'))['places']
rot_p = [q for q in _places if q['t'] == 'caveira' and q['n']]
ash_p = [q for q in _places if q['t'] == 'caveira' and not q['n']]
rr_ = np.random.default_rng(77)
cxR, cyR = rot_p[0]['x'], rot_p[0]['y']
WX = XX + 40 * nzg('L', XX, YY) + 9 * nzg('M', XX + 91, YY); WY = YY + 40 * nzg('L', XX + 517, YY + 211) + 9 * nzg('M', XX, YY + 77)
_c = np.array([[cyR]], np.float32), np.array([[cxR]], np.float32)
WX -= float((40 * nzg('L', _c[1], _c[0]) + 9 * nzg('M', _c[1] + 91, _c[0])).ravel()[0]); WY -= float((40 * nzg('L', _c[1] + 517, _c[0] + 211) + 9 * nzg('M', _c[1], _c[0] + 77)).ravel()[0])
dR = np.hypot(WX - cxR, WY - cyR); th = np.arctan2(WY - cyR, WX - cxR)
ph = rr_.uniform(0, 6.28, 5)
lob = 1 + .3 * np.sin(3 * th + ph[0]) + .2 * np.sin(5 * th + ph[1]) + .13 * np.sin(8 * th + ph[2]) + .1 * np.sin(2 * th + ph[3])
R0 = 122.
core = sm_(R0 * lob, R0 * lob * .3, dR)
# gavinhas: caminhadas aleatórias que se ramificam a partir do corpo, como infecção
import skia
ts = skia.Surface(WW, WW); tc = ts.getCanvas(); tc.clear(skia.ColorBLACK)
vs = skia.Surface(WW, WW); vc = vs.getCanvas(); vc.clear(skia.ColorBLACK)


def walk(x, y, a, L, w, inten, depth):
    steps = int(L / 5)
    for i in range(steps):
        a += rr_.normal(0, .22)
        nx, ny = x + math.cos(a) * 5, y + math.sin(a) * 5
        f = 1 - i / steps
        wi = max(.8, w * (.35 + .65 * f))
        for cv_, ww, col in ((tc, wi, inten * (.45 + .55 * f)), (vc, max(.9, wi * .22), 1.)):
            p = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=float(ww),
                           Color4f=skia.Color4f(float(col), float(col), float(col), 1)); p.setStrokeCap(skia.Paint.kRound_Cap)
            cv_.drawLine(float(x), float(y), float(nx), float(ny), p)
        x, y = nx, ny
        if depth < 3 and rr_.random() < .07 and f > .25:
            walk(x, y, a + rr_.choice([-1, 1]) * rr_.uniform(.5, 1.1), L * f * rr_.uniform(.4, .7), wi * .7, inten * .9, depth + 1)
    return x, y


tips = []
for k in range(16):
    a = k / 16 * 2 * np.pi + rr_.normal(0, .18)
    l0 = 1 + .3 * math.sin(3 * a + ph[0]) + .2 * math.sin(5 * a + ph[1]) + .13 * math.sin(8 * a + ph[2]) + .1 * math.sin(2 * a + ph[3])
    r0 = R0 * l0 * .55
    tips.append(walk(cxR + math.cos(a) * r0, cyR + math.sin(a) * r0, a, rr_.uniform(120, 250) * (.8 + .4 * l0), rr_.uniform(15, 24), 1., 0))
tend = ndi.gaussian_filter(ts.toarray()[..., 0].astype(np.float32) / 255, 1.8)
veins = ndi.gaussian_filter(vs.toarray()[..., 0].astype(np.float32) / 255, .6)
spots = np.zeros((WW, WW), np.float32)
cand = [(tx + rr_.normal(0, 25), ty + rr_.normal(0, 25)) for tx, ty in tips]
for k in range(26):
    a = rr_.uniform(0, 6.28); l0 = 1 + .3 * math.sin(3 * a + ph[0]) + .2 * math.sin(5 * a + ph[1])
    cand.append((cxR + math.cos(a) * R0 * l0 * rr_.uniform(1.05, 1.9), cyR + math.sin(a) * R0 * l0 * rr_.uniform(1.05, 1.9)))
for (sx_, sy_) in cand:
    r_ = rr_.uniform(5, 15)
    x0, x1, y0, y1 = int(max(0, sx_ - 3 * r_)), int(min(WW, sx_ + 3 * r_)), int(max(0, sy_ - 3 * r_)), int(min(WW, sy_ + 3 * r_))
    if x1 <= x0 or y1 <= y0: continue
    d_ = np.hypot(XX[y0:y1, x0:x1] - sx_, YY[y0:y1, x0:x1] - sy_) * (1 + .25 * nzg('S', XX[y0:y1, x0:x1], YY[y0:y1, x0:x1]))
    spots[y0:y1, x0:x1] = np.maximum(spots[y0:y1, x0:x1], sm_(r_, r_ * .3, d_) * rr_.uniform(.55, .8))
rot0 = np.maximum.reduce([core, np.clip(tend, 0, 1) * .85, spots])
rot0 = np.maximum(rot0, np.clip(ndi.gaussian_filter(rot0, 14) * 1.1, 0, .42))
# a podridão desce pelos rios (e tinge a foz)
water = (fl['riv'] < .4) | (fl['coast'] < 0)
seed_ = (rot0 > .45) & water
g = np.full((WW, WW), 1e9, np.float32); g[seed_] = 0
front = seed_.copy(); seen = seed_.copy()
st = ndi.generate_binary_structure(2, 2)
y0b, y1b, x0b, x1b = int(cyR - 700), int(cyR + 700), int(cxR - 700), int(cxR + 700)
y0b, x0b = max(0, y0b), max(0, x0b)
sub = (slice(y0b, min(WW, y1b)), slice(x0b, min(WW, x1b)))
f_, sn_, w_ = front[sub], seen[sub], water[sub]; gs = g[sub]
for it in range(1, 420):
    nf = ndi.binary_dilation(f_, st) & w_ & ~sn_
    if not nf.any(): break
    gs[nf] = it; sn_ |= nf; f_ = nf
g[sub] = gs
isSea = fl['coast'] < 0
taint = np.where(isSea, np.exp(-g / 13), np.exp(-g / 95)).astype(np.float32) * water
taint[g > 1e8] = 0
river_t = taint * ~isSea
dist_, (iy_, ix_) = ndi.distance_transform_edt(~(river_t > .05), return_indices=True)
bank = np.clip((river_t[iy_, ix_] - .12) / .88, 0, 1) * sm_(9, 0, dist_) * (fl['coast'] > 0)
rot = np.maximum(rot0, .62 * bank)
rot = np.clip(rot * (1 + (.22 * nzg('M', XX + 300, YY) + .1 * nzg('S', XX, YY)) * (1 - core)), 0, 1) * landF
fl['rot'] = rot.astype(np.float32); fl['rotv'] = (veins * (1 - core * .6) * landF).astype(np.float32); fl['rotw'] = taint.astype(np.float32)
# terras arruinadas: manchas cinzentas de contorno irregular, sem gavinhas
ash = np.zeros((WW, WW), np.float32)
for q in ash_p:
    R_ = rr_.uniform(40, 54); ph2 = rr_.uniform(0, 6.28, 3)
    x0, x1, y0, y1 = int(max(0, q['x'] - 3 * R_)), int(min(WW, q['x'] + 3 * R_)), int(max(0, q['y'] - 3 * R_)), int(min(WW, q['y'] + 3 * R_))
    X_, Y_ = XX[y0:y1, x0:x1], YY[y0:y1, x0:x1]
    WX_ = X_ + 18 * nzg('L', X_ + 33, Y_) + 5 * nzg('M', X_, Y_); WY_ = Y_ + 18 * nzg('L', X_, Y_ + 71) + 5 * nzg('M', X_ + 5, Y_)
    qx_, qy_ = np.array([[q['x']]], np.float32), np.array([[q['y']]], np.float32)
    WX_ -= float((18 * nzg('L', qx_ + 33, qy_) + 5 * nzg('M', qx_, qy_)).ravel()[0]); WY_ -= float((18 * nzg('L', qx_, qy_ + 71) + 5 * nzg('M', qx_ + 5, qy_)).ravel()[0])
    d_ = np.hypot(WX_ - q['x'], WY_ - q['y']); t_ = np.arctan2(WY_ - q['y'], WX_ - q['x'])
    l_ = 1 + .25 * np.sin(3 * t_ + ph2[0]) + .15 * np.sin(5 * t_ + ph2[1]) + .1 * np.sin(7 * t_ + ph2[2])
    ash[y0:y1, x0:x1] = np.maximum(ash[y0:y1, x0:x1], sm_(R_ * l_, R_ * l_ * .35, d_))
fl['ash'] = (ash * landF).astype(np.float32)
np.savez(f'{OUT}/fields_base.npz', **{k: v.astype(np.float32) for k, v in fl.items()})
print('podridão', round(float((fl['rot'] > .1).sum())), 'arruinadas', round(float((fl['ash'] > .1).sum())), round(time.time() - t0, 1))


# ---------------- hash determinístico ----------------
def h01(ix, iy, salt):
    a = (np.asarray(ix, np.int64) * 73856093) ^ (np.asarray(iy, np.int64) * 19349663) ^ (np.int64(salt) * 83492791)
    a = (a ^ (a >> 13)) * 1274126177
    a = a ^ (a >> 16)
    return ((a & 0xFFFFFF).astype(np.float64)) / 0x1000000


OBJ = []
oid = [0]


def add(_k, x, y, bb, **kw):
    """bb: (x0, y0, x1, y1) em unidades de mundo — usado para saber quais blocos desenham o objeto."""
    oid[0] += 1
    sd = int(h01(int(round(x * 16)), int(round(y * 16)), zlib.crc32(_k.encode()) % 100003) * 2 ** 30) + oid[0] % 7
    OBJ.append(dict(k=_k, x=float(x), y=float(y), bb=tuple(float(v) for v in bb), seed=sd, **kw))


data = json.load(open(f'{ERA}/data.json'))
places = data['places']

# ---------------- montanhas e colinas, com a regra da pegada ----------------
from place import fp_mountain, fp_ellipse


def fp_ok(pts, margin_riv=1.2, margin_coast=1.0):
    pts = np.asarray(pts)
    rb = at('rivBigD', pts[:, 0], pts[:, 1])
    cs = at('coast', pts[:, 0], pts[:, 1])
    rd = at('dMain', pts[:, 0], pts[:, 1])
    return (rb > margin_riv).all() and (cs > margin_coast).all() and (rd > 1.6).all()


moved = dropped = 0
M = sorted(data['mountains'], key=lambda m: m[1])
for i, (x, y, s, v) in enumerate(M):
    rr = np.random.default_rng(1000 + i)
    if v >= 8:
        Wm, Hm = 2.5 * s, .9 * s; fp = lambda px, py, sc: fp_ellipse(px, py - Hm * sc * .4, Wm * sc * .5, Hm * sc * .55)
    else:
        Wm, Hm = 2.05 * s * (.95 if v < 3 else 1.08), 1.62 * s * (.95 if v < 3 else 1.08)
        fp = lambda px, py, sc: fp_mountain(px, py, Wm * sc * .92, Hm * sc)
    got = None; sc = 1.
    while sc >= .55 and got is None:
        px, py = x, y
        for t in range(6):
            if fp_ok(fp(px, py, sc)):
                got = (px, py, sc); break
            # empurra para longe do rio grande (gradiente da distância)
            gx = (at('rivBigD', px + 1, py) - at('rivBigD', px - 1, py)); gy = (at('rivBigD', px, py + 1) - at('rivBigD', px, py - 1))
            g = np.array([float(gx), float(gy)]); nrm = np.hypot(*g)
            step = Wm * sc * .12
            if nrm > 1e-6:
                px += g[0] / nrm * step; py += g[1] / nrm * step * .5
            else:
                px += rr.normal(0, step); py += rr.normal(0, step * .4)
        sc *= .85
    if got is None:
        dropped += 1; continue
    px, py, sc = got
    if (px, py, sc) != (x, y, 1.):
        moved += 1
    W_, H_ = Wm * sc, Hm * sc
    if v >= 8:
        add('hill', px, py, (px - W_ * .6, py - H_ * 1.2, px + W_ * .6, py + H_ * .3), W=W_, H=H_)
    else:
        snow = s * sc > 24 and at('hgt', px, py - H_ * .5) > .55
        add('mtn', px, py, (px - W_ * .65, py - H_ * 1.15, px + W_ * .75, py + H_ * .25), W=W_, H=H_, snow=bool(snow), big=v >= 3)
print('montanhas', len(M), 'movidas', moved, 'descartadas', dropped, round(time.time() - t0, 1))


# ---------------- estradas e trilhas como linhas (reconstruídas do grafo de pontos do mapa antigo) ----------------
from scipy.spatial import cKDTree as _KD
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
dots = json.load(open(f'{ERA}/dots.json'))
D0 = np.array(dots, float); tree_ = _KD(D0); pairs = np.array(sorted(tree_.query_pairs(22)))
PL = [q for q in places if q['n'] and q['t'] != 'caveira']
Dall = np.vstack([D0, [[q['x'], q['y']] for q in PL]]); nD = len(D0)
pe = []
for k_, q in enumerate(PL):
    for i in tree_.query_ball_point([q['x'], q['y']], 68): pe.append((i, nD + k_))
allp = np.vstack([pairs, np.array(pe)])
wts = np.hypot(*(Dall[allp[:, 0]] - Dall[allp[:, 1]]).T)
Gm = coo_matrix((np.r_[wts, wts], (np.r_[allp[:, 0], allp[:, 1]], np.r_[allp[:, 1], allp[:, 0]])), shape=(len(Dall), len(Dall))).tocsr()
majors = [k_ for k_, q in enumerate(PL) if q['t'] == 'castelo' or q['n'].startswith('Capital') or q['n'].startswith('Antiga')]
src = [nD + k_ for k_ in majors]
dist, pred = dijkstra(Gm, indices=src, return_predecessors=True)
mainE = set()
for a_, s_ in enumerate(src):
    for b_, t_ in enumerate(src):
        if b_ <= a_ or not np.isfinite(dist[a_, t_]) or dist[a_, t_] > 1300: continue
        c_ = t_
        while c_ != s_ and c_ >= 0:
            p_ = pred[a_, c_]
            if p_ < 0: break
            mainE.add((min(c_, p_), max(c_, p_))); c_ = p_
mainDots = {i for e in mainE for i in e}
mk_ = np.array([not (i in mainDots and j in mainDots) for i, j in pairs])
pp = pairs[mk_]; w_ = np.hypot(*(D0[pp[:, 0]] - D0[pp[:, 1]]).T)
Tm = minimum_spanning_tree(coo_matrix((w_, (pp[:, 0], pp[:, 1])), shape=(nD, nD)).tocsr()).tocoo()
trailE = set((min(i, j), max(i, j)) for i, j in zip(Tm.row, Tm.col))


def chains(edges):
    adj = {}
    for i, j in edges:
        adj.setdefault(i, []).append(j); adj.setdefault(j, []).append(i)
    used = set(); out = []
    starts = [n for n, v in adj.items() if len(v) != 2] + list(adj.keys())
    for s0 in starts:
        for nb in adj[s0]:
            e = (min(s0, nb), max(s0, nb))
            if e in used: continue
            path = [s0, nb]; used.add(e); prev, cur = s0, nb
            while len(adj[cur]) == 2:
                nxt = adj[cur][0] if adj[cur][1] == prev else adj[cur][1]
                e = (min(cur, nxt), max(cur, nxt))
                if e in used: break
                used.add(e); path.append(nxt); prev, cur = cur, nxt
            out.append(path)
    return out


from core import catmull as _cm
for kind_, E_ in (('road', mainE), ('trail', trailE)):
    for ch in chains(E_):
        pts = Dall[ch]
        if len(pts) < 2: continue
        sm_ = _cm(pts, False, 6) if len(pts) > 2 else pts
        xs_, ys_ = sm_[:, 0], sm_[:, 1]
        add(kind_, xs_.mean(), ys_.mean(), (xs_.min() - 3, ys_.min() - 3, xs_.max() + 3, ys_.max() + 3), pts=sm_.tolist(), flat=True)
print('estradas', len(mainE), 'trilhas', len(trailE), round(time.time() - t0, 1))

# ---------------- lugares: núcleos e vilas ----------------
P_objs = []
RAD = {'castelo': 22, 'cidade': 20, 'vila': 12, 'templo': 10, 'torre': 7, 'forja': 9, 'fazenda': 14, 'mina': 8, 'ruina': 9, 'caveira': 10}
occupied = []  # (x, y, r) para as casas não se sobreporem


def free_spot(x, y, r):
    return all((x - a) ** 2 + (y - b) ** 2 > (r + c) ** 2 for a, b, c in occupied)


def house_ok(x, y, sz):
    pts = np.array([(x - sz * .4, y), (x + sz * .55, y), (x + sz * .55, y - sz * .9), (x - sz * .4, y - sz * .9), (x, y - sz * .45)])
    return (at('riv', pts[:, 0], pts[:, 1]) > 1.3).all() and (at('coast', pts[:, 0], pts[:, 1]) > 1.5).all() and \
           (at('dMain', pts[:, 0], pts[:, 1]) > 2.2).all() and (at('dT', pts[:, 0], pts[:, 1]) > 1.4).all() and (at('mtn', pts[:, 0], pts[:, 1]) < -1).all()


def scatter_houses(px, py, n, rmin, rmax, rng, sz=(6.2, 7.6), roofs=('telha', 'telha', 'ardósia', 'palha'), road_bias=True):
    got = 0
    for tries in range(n * 40):
        if got >= n: break
        a = rng.uniform(0, 2 * np.pi); d = rng.uniform(rmin, rmax) * (1 + .25 * rng.random())
        x, y = px + math.cos(a) * d * 1.25, py + math.sin(a) * d * .8
        if road_bias and rng.random() < .6:  # puxa para a estrada mais próxima, se houver
            fld = 'dMain' if at('dMain', x, y) < at('dT', x, y) else 'dT'
            dm = float(at(fld, x, y))
            if dm < 10:
                gx = float(at(fld, x + 1, y) - at(fld, x - 1, y)); gy = float(at(fld, x, y + 1) - at(fld, x, y - 1))
                g = np.hypot(gx, gy)
                if g > 1e-6:
                    pull = dm - rng.uniform(2.4, 3.4)
                    x -= gx / g * pull; y -= gy / g * pull
        s_ = rng.uniform(*sz)
        if not free_spot(x, y, s_ * .55) or not house_ok(x, y, s_): continue
        occupied.append((x, y, s_ * .55)); got += 1
        if at('rot', x, y) > .25 or at('ash', x, y) > .35:
            add('ruin', x, y, (x - s_ * .9, y - s_ * 1.3, x + s_ * .9, y + s_ * .3), s=s_ * .9, rotted=bool(at('rot', x, y) > .25)); continue
        add('house', x, y, (x - s_ * .6, y - s_ * 1.4, x + s_ * 1.1, y + s_ * .2), s=s_, roof=str(rng.choice(roofs)),
            kind=str(rng.choice(['gable', 'gable', 'long', 'sobrado'] if s_ > 6.8 else ['gable', 'long'])), timber=bool(rng.random() < .3))
    return got


for i, p in enumerate(places):
    x, y, t = p['x'], p['y'], p['t']; rng = np.random.default_rng(5000 + i)
    named = bool(p['n'])
    if t == 'castelo':
        sz = 22 if named else 16
        occupied.append((x, y - 4, sz * .95))
        add('castle', x, y, (x - sz * 1.2, y - sz * 2.0, x + sz * 1.5, y + sz * .5), s=sz)
        scatter_houses(x, y, 16 if named else 8, sz * .9, sz * 2.4, rng)
    elif t == 'cidade':
        occupied.append((x, y - 3, 9))
        add('tower', x - 3, y, (x - 9, y - 26, x + 8, y + 4), s=14, roof='telha', crenel=False)
        add('temple', x + 9, y + 2, (x - 2, y - 14, x + 22, y + 6), s=10.5) if rng.random() < .5 else None
        scatter_houses(x, y, 22 if named else 10, 7, 30, rng, sz=(6, 8))
    elif t == 'vila':
        scatter_houses(x, y, 8 if named else 5, 0, 16, rng, sz=(5.8, 7.0))
        if rng.random() < .6:
            add('well', x + rng.uniform(-4, 4), y + rng.uniform(-2, 3), (x - 6, y - 7, x + 6, y + 4), s=4.5)
    elif t == 'templo':
        occupied.append((x, y - 3, 12))
        add('temple', x, y, (x - 12, y - 18, x + 16, y + 5), s=17)
        scatter_houses(x, y, 6, 14, 26, rng)
    elif t == 'torre':
        occupied.append((x, y - 2, 6))
        add('tower', x, y, (x - 8, y - 32, x + 10, y + 4), s=19, roof='ardósia', crenel=bool(rng.random() < .5))
        scatter_houses(x, y, 2, 8, 14, rng)
    elif t == 'mina':
        occupied.append((x, y - 3, 12))
        add('mine', x, y, (x - 16, y - 12, x + 18, y + 6), s=17)
    elif t == 'forja':
        occupied.append((x, y - 2, 8))
        add('house', x, y, (x - 8, y - 16, x + 12, y + 3), s=10, roof='ardósia', kind='long', timber=False, forge=True)
        scatter_houses(x, y, 4, 9, 18, rng)
    elif t == 'fazenda':
        add('windmill', x + 6, y - 2, (x - 6, y - 24, x + 20, y + 4), s=14)
        occupied.append((x + 6, y - 3, 7))
        scatter_houses(x, y, 5, 6, 18, rng, roofs=('palha', 'palha', 'telha'))
        for k in range(6):
            hx, hy = x + rng.uniform(-24, 24), y + rng.uniform(-10, 14)
            if free_spot(hx, hy, 2) and at('riv', hx, hy) > 2: add('haystack', hx, hy, (hx - 3, hy - 5, hx + 4, hy + 2), s=4.5); occupied.append((hx, hy, 2))
    elif t == 'ruina':
        occupied.append((x, y - 3, 10))
        add('ruin', x, y, (x - 14, y - 22, x + 14, y + 5), s=17)
    elif t == 'caveira' and named:
        # coração da podridão: torre engolida, montes de carne em volta e a ossada de um dragão
        occupied.append((x, y - 3, 16))
        add('consumed', x, y, (x - 18, y - 26, x + 20, y + 8), s=20)
        for k in range(7):
            a = rng.uniform(0, 6.28); d = rng.uniform(16, 42)
            hx, hy = x + math.cos(a) * d, y + math.sin(a) * d * .75
            if at('riv', hx, hy) > 3 and at('coast', hx, hy) > 2:
                sz = rng.uniform(8, 15); occupied.append((hx, hy, sz * .6))
                add('mound', hx, hy, (hx - sz * 1.2, hy - sz * .9, hx + sz * 1.3, hy + sz * .4), s=sz)
        best = None
        for tries in range(200):
            a = rng.uniform(0, 6.28); d = rng.uniform(45, 85)
            hx, hy = x + math.cos(a) * d * 1.4, y + math.sin(a) * d
            pts_ = np.array([(hx + u * 50, hy + v * 42) for u in np.linspace(-1, 1, 7) for v in np.linspace(-1, 1, 7)])
            if (at('riv', pts_[:, 0], pts_[:, 1]) > 2.5).all() and (at('coast', pts_[:, 0], pts_[:, 1]) > 3).all() and (at('mtn', pts_[:, 0], pts_[:, 1]) < -2).all():
                best = (hx, hy); break
        if best:
            hx, hy = best; occupied.append((hx, hy, 30))
            add('dragon', hx, hy, (hx - 45, hy - 40, hx + 45, hy + 40), s=52, ang=float(rng.uniform(-.5, .5)))
    elif t == 'caveira':
        # terras arruinadas: pedras de pé no centro, uma ruína e árvores mortas cinzentas
        occupied.append((x, y - 2, 9))
        add('stones', x, y, (x - 11, y - 8, x + 11, y + 5), R=7)
        a = rng.uniform(0, 6.28); hx, hy = x + math.cos(a) * 18, y + math.sin(a) * 12
        if at('riv', hx, hy) > 2: add('ruin', hx, hy, (hx - 12, hy - 18, hx + 12, hy + 4), s=13); occupied.append((hx, hy, 8))
print('lugares e casas', len(OBJ), round(time.time() - t0, 1))

# ---------------- pontes e píeres ----------------
for (x, y, ang, main) in data['bridges']:
    w = max(float(at('wNew', x, y)) if at('vNew', x, y) < 1 else 2.8, 1.6)
    Lb = 2 * (w + .6) + 3.2
    r_ = Lb * .6 + 2
    add('bridge', x, y, (x - r_, y - r_, x + r_, y + r_), ang=float(ang), L=Lb, main=int(main), flat=True)
for (x, y, ang) in data['docks']:
    add('pier', x, y, (x - 22, y - 22, x + 22, y + 22), ang=float(ang), flat=True)

# ---------------- florestas (grade com jitter por hash) ----------------
def lattice(cell, salt):
    n = int(WW / cell) + 1
    iy, ix = np.mgrid[0:n, 0:n]
    x = (ix + .15 + .7 * h01(ix, iy, salt)) * cell; y = (iy + .15 + .7 * h01(ix, iy, salt + 1)) * cell
    return x.ravel(), y.ravel(), ix.ravel(), iy.ravel()


occ = np.array([(a, b, c) for a, b, c in occupied]) if occupied else np.zeros((0, 3))
from scipy.spatial import cKDTree
octree = cKDTree(occ[:, :2]) if len(occ) else None


def far_from_places(x, y, extra=2.):
    if octree is None: return np.ones(len(x), bool)
    d, j = octree.query(np.stack([x, y], 1))
    return d > occ[j, 2] + extra


def nzw(name, x, y):
    T = NZ[name]; per = float(NZ[name + '_per']); n = T.shape[0]
    return float(ndi.map_coordinates(T, [[(y / per * n) % n - .5], [(x / per * n) % n - .5]], order=1, mode='grid-wrap')[0])


# pinheiros
x, y, ix, iy = lattice(4.3, 11)
pv = at('pine', x, y); ok = (pv > -.6 + .8 * (h01(ix, iy, 12) - .5)) & (at('riv', x, y) > 1.3) & (at('dMain', x, y) > 1.8) & (at('coast', x, y) > .8) & (at('dT', x, y) > .9)
ok &= far_from_places(x, y)
xs, ys = x[ok], y[ok]; edge = pv[ok] < 1.8
rotP = at('rot', xs, ys); ashP = at('ash', xs, ys)
for k in range(len(xs)):
    h = (9 + 5 * h01(int(xs[k] * 7), int(ys[k] * 3), 13)) * (.82 if edge[k] else 1.)
    hk = h01(int(xs[k] * 13), int(ys[k] * 17), 14)
    if rotP[k] > .2 or ashP[k] > .3:
        if hk < (.35 if rotP[k] > .2 else .3):
            add('rottree' if rotP[k] > .2 else 'dead', xs[k], ys[k], (xs[k] - 5, ys[k] - 10, xs[k] + 5, ys[k] + 1), h=h * .6, grey=True)
        continue
    add('pine', xs[k], ys[k], (xs[k] - h * .35, ys[k] - h * 1.05, xs[k] + h * .5, ys[k] + h * .15), h=h, edge=bool(edge[k]))
n_p = len(xs)
# árvores de copa
x, y, ix, iy = lattice(4.0, 21)
dv = at('dec', x, y); ok = (dv > -.8 + .9 * (h01(ix, iy, 22) - .5)) & (at('riv', x, y) > 1.3) & (at('dMain', x, y) > 1.8) & (at('coast', x, y) > .8) & (at('dT', x, y) > .9) & (at('pine', x, y) < -.5)
ok &= far_from_places(x, y)
xs, ys = x[ok], y[ok]; edge = dv[ok] < 1.6; moist = at('mo', xs, ys); blt = at('blight', xs, ys); hg = at('hgt', xs, ys)
rotT = at('rot', xs, ys); ashT = at('ash', xs, ys)
for k in range(len(xs)):
    hh = h01(int(xs[k] * 5), int(ys[k] * 11), 23)
    r = 2.7 + 1.0 * hh
    if rotT[k] > .45 or ashT[k] > .4:
        if hh < .3:
            add('rottree' if rotT[k] > .45 else 'dead', xs[k], ys[k], (xs[k] - 5, ys[k] - 10, xs[k] + 5, ys[k] + 1), h=5 + 3 * hh, grey=True)
        continue
    if rotT[k] > .05 and not (rotT[k] > .15 or ashT[k] > .15):
        add('tree', xs[k], ys[k], (xs[k] - r * 1.2, ys[k] - r * 2.3, xs[k] + r * 1.5, ys[k] + r * .4), r=r, tint=str(['ferrugem', 'ferrugem', 'outono'][int(hh * 3)]), edge=bool(edge[k])); continue
    if rotT[k] > .15 or ashT[k] > .15:
        tint = 'ferrugem' if rotT[k] > .15 else 'oliva'
        if hh < .35:
            add('rottree' if rotT[k] > .15 else 'dead', xs[k], ys[k], (xs[k] - 5, ys[k] - 10, xs[k] + 5, ys[k] + 1), h=5 + 3 * hh, grey=True); continue
    elif blt[k] > 9:
        tint = 'ferrugem' if hh < .5 else 'outono'
    elif hg[k] > .55:
        tint = 'escura' if hh < .6 else 'verão'
    elif moist[k] < .25:
        tint = 'oliva' if hh < .5 else 'verão'
    else:
        v = nzw('M', xs[k], ys[k]) * .75 + nzw('S', xs[k], ys[k]) * .25 + (hh - .5) * .6
        if nzw('L', xs[k], ys[k]) > 1.25 and hh > .45:
            tint = 'florida'                      # bosques floridos em manchas, não salpicados
        elif v > .75:
            tint = 'escura'
        elif v < -.8:
            tint = 'clara'
        else:
            tint = 'verão'
    add('tree', xs[k], ys[k], (xs[k] - r * 1.2, ys[k] - r * 2.3, xs[k] + r * 1.5, ys[k] + r * .4), r=r, tint=tint, edge=bool(edge[k]))
n_t = len(xs)
print('pinheiros', n_p, 'árvores', n_t, round(time.time() - t0, 1))

# ---------------- campo aberto: árvores soltas, moitas, tufos, pedras, flores ----------------
x, y, ix, iy = lattice(9.0, 31)
hv = h01(ix, iy, 32)
base_ok = (at('riv', x, y) > 1.8) & (at('dMain', x, y) > 2.2) & (at('coast', x, y) > 2) & (at('dec', x, y) < -1.5) & (at('pine', x, y) < -1.5) & \
          (at('mtn', x, y) < -3) & (at('farm', x, y) < .08) & (at('dT', x, y) > 1.2) & far_from_places(x, y, 4)
edgeF = np.minimum(np.abs(at('dec', x, y)), 30)
rotO = at('rot', x, y); ashO = at('ash', x, y)
for k in np.nonzero(base_ok)[0]:
    xx, yy, hk = x[k], y[k], hv[k]
    if rotO[k] > .12 or ashO[k] > .2:
        if hk < .45:
            add('redtuft' if rotO[k] > .12 else 'tuft', xx, yy, (xx - 2, yy - 2.5, xx + 2, yy + .5), s=2.0, dry=True)
        continue
    near_forest = edgeF[k] < 9
    if (near_forest and hk < .55) or hk < .07:
        r = 2.4 + .9 * h01(ix[k], iy[k], 33)
        add('tree', xx, yy, (xx - r * 1.2, yy - r * 2.6, xx + r * 1.5, yy + r * .4), r=r, tint=str(['verão', 'verão', 'escura', 'verão', 'clara', 'verão', 'escura', 'verão', 'oliva', 'verão'][int(h01(ix[k], iy[k], 34) * 10)]), edge=True, trunk=True)
    elif hk < .2:
        add('bush', xx, yy, (xx - 2, yy - 2.5, xx + 2.5, yy + .5), r=1.1)
    elif hk < .55:
        add('tuft', xx, yy, (xx - 2, yy - 2.5, xx + 2, yy + .5), s=1.8, dry=bool(at('mo', xx, yy) < .22))
    elif hk < .62:
        add('flowers', xx, yy, (xx - 2, yy - 2, xx + 2, yy + .5), s=1.6)
for (x_, y_, v_) in data['tufts']:
    if at('riv', x_, y_) > 1.5:
        add('tuft', x_, y_, (x_ - 2.2, y_ - 2.6, x_ + 2.2, y_ + .5), s=2.1, dry=False)
# pedras na margem dos rios
x, y, ix, iy = lattice(14.0, 41)
rv = at('riv', x, y)
for k in np.nonzero((rv > 1.2) & (rv < 2.6) & (h01(ix, iy, 42) < .35) & (at('coast', x, y) > 2) & far_from_places(x, y, 2))[0]:
    r = .6 + .7 * h01(ix[k], iy[k], 43)
    add('rock', x[k], y[k], (x[k] - r * 1.6, y[k] - r * 1.4, x[k] + r * 1.8, y[k] + r * .6), r=r)
# juncos no brejo
x, y, ix, iy = lattice(6.0, 51)
for k in np.nonzero((at('mo', x, y) > .86) & (at('coast', x, y) > 1) & (at('riv', x, y) > .8) & (h01(ix, iy, 52) < .45) & (at('dec', x, y) < -1))[0]:
    add('reeds', x[k], y[k], (x[k] - 1.5, y[k] - 3, x[k] + 1.5, y[k] + .3), s=2.2)
# árvores mortas na terra arruinada
x, y, ix, iy = lattice(11.0, 61)
for k in np.nonzero((at('ash', x, y) > .3) & (h01(ix, iy, 62) < .45) & (at('riv', x, y) > 1.5) & (at('dec', x, y) < -1) & far_from_places(x, y, 3))[0]:
    add('dead', x[k], y[k], (x[k] - 4, y[k] - 8, x[k] + 4, y[k] + 1), h=5 + 3 * h01(ix[k], iy[k], 63), grey=True)
# ossos nas terras arruinadas
x, y, ix, iy = lattice(13.0, 64)
for k in np.nonzero((at('ash', x, y) > .35) & (h01(ix, iy, 65) < .3) & (at('riv', x, y) > 1.5) & far_from_places(x, y, 3))[0]:
    add('bones', x[k], y[k], (x[k] - 3, y[k] - 2, x[k] + 3, y[k] + 1.5), s=2.4, skull=bool(h01(ix[k], iy[k], 66) < .4))
# podridão: flores de carne, montes, ossos, capim vermelho, árvores retorcidas
x, y, ix, iy = lattice(8.0, 81)
rv_ = at('rot', x, y); hz = h01(ix, iy, 82); ok_ = (at('riv', x, y) > 1.2) & (at('coast', x, y) > 1) & far_from_places(x, y, 2) & (at('mtn', x, y) < -1)
for k in np.nonzero(ok_ & (rv_ > .22))[0]:
    xx, yy, r_, z_ = x[k], y[k], rv_[k], hz[k]
    if z_ < .07 + .1 * r_:
        sz = 2.5 + 3.5 * h01(ix[k], iy[k], 83) * (.5 + r_)
        add('bloom', xx, yy, (xx - sz * 1.3, yy - sz * 1.2, xx + sz * 1.3, yy + sz * .4), s=sz)
    elif z_ < .2 and r_ > .6:
        sz = 6 + 6 * h01(ix[k], iy[k], 84)
        add('mound', xx, yy, (xx - sz * 1.3, yy - sz * .9, xx + sz * 1.3, yy + sz * .4), s=sz)
    elif z_ < .28:
        add('bones', xx, yy, (xx - 3, yy - 2, xx + 3, yy + 1.5), s=2.6, skull=bool(h01(ix[k], iy[k], 85) < .3))
    elif z_ < .4:
        add('rottree', xx, yy, (xx - 5, yy - 10, xx + 5, yy + 1), h=5 + 3 * h01(ix[k], iy[k], 86))
    elif z_ < .7:
        add('redtuft', xx, yy, (xx - 2, yy - 2.5, xx + 2, yy + .5), s=2.0)
print('detalhes', len(OBJ), round(time.time() - t0, 1))

# ---------------- lotes de cultivo (sementes de Voronoi, grade girada) ----------------
seeds = {}
CELL = 80
for gi in range(-1, WW // CELL + 2):
    for gj in range(-1, WW // CELL + 2):
        seeds[(gi, gj)] = ((gi + .15 + .7 * float(h01(gi, gj, 71))) * CELL, (gj + .15 + .7 * float(h01(gi, gj, 72))) * CELL)


def cell_of(x, y):
    best, bd = None, 1e18
    gi, gj = int(x // CELL), int(y // CELL)
    for i in range(gi - 1, gi + 2):
        for j in range(gj - 1, gj + 2):
            sx, sy = seeds[(i, j)]; d = (sx - x) ** 2 + (sy - y) ** 2
            if d < bd: bd, best = d, (i, j)
    return best


farmMax = ndi.maximum_filter(fl['farm'], size=241)
KINDS = ['trigo', 'verde', 'arado', 'pasto', 'trigo', 'verde', 'pasto', 'lavanda', 'pomar']
nF = NZ['M']
nparc = 0
for m, (sx, sy) in seeds.items():
    if farmMax[int(np.clip(sy, 0, WW - 1)), int(np.clip(sx, 0, WW - 1))] < .05:
        continue
    ang = (float(h01(*m, 75)) - .5) * 1.3
    ca, sa = math.cos(ang), math.sin(ang)
    fw, fh = 16. + 4 * float(h01(*m, 76)), 11. + 3 * float(h01(*m, 77))
    for fi in range(-7, 8):
        for fj in range(-9, 10):
            corners = []
            for (u, v) in [(0, 0), (1, 0), (1, 1), (0, 1)]:
                qx, qy = (fi + u) * fw + .6, (fj + v) * fh + .6
                qx2, qy2 = (fi + u) * fw - .6 * (2 * u - 1), (fj + v) * fh - .6 * (2 * v - 1)
                corners.append((sx + qx2 * ca - qy2 * sa, sy + qx2 * sa + qy2 * ca))
            cx = sum(c[0] for c in corners) / 4; cy = sum(c[1] for c in corners) / 4
            if not (0 < cx < WW and 0 < cy < WW): continue
            if cell_of(cx, cy) != m: continue
            fm = float(at('farm', cx, cy))
            th = .1 + .1 * float(h01(int(cx), int(cy), 78)) + .1 * float(h01(fi, fj, m[0] * 31 + m[1]))
            if fm < th: continue
            cxs = np.array([c[0] for c in corners] + [cx]); cys = np.array([c[1] for c in corners] + [cy])
            if at('coast', cxs, cys).min() < 2 or at('riv', cxs, cys).min() < 1.0 or at('pine', cxs, cys).max() > -1 or at('dec', cxs, cys).max() > 0: continue
            if at('dMain', cx, cy) < 2.5: continue
            if at('rot', cxs, cys).max() > .08 or at('ash', cxs, cys).max() > .1: continue
            if octree is not None and not far_from_places(cxs, cys, 1.).all(): continue
            kind = KINDS[int(h01(fi, fj, 79 + m[0]) * len(KINDS))]
            xs_ = [c[0] for c in corners]; ys_ = [c[1] for c in corners]
            add('field', cx, cy, (min(xs_) - 1, min(ys_) - 1, max(xs_) + 1, max(ys_) + 1), pts=corners, kind=kind, ang=ang,
                hedge=[bool(h01(fi, fj, 80 + e) < .3) for e in range(4)], flat=True)
            nparc += 1
print('lotes', nparc, round(time.time() - t0, 1))

pickle.dump(OBJ, open(f'{OUT}/objects_base.pkl', 'wb'))
print('objetos', len(OBJ), 'tempo', round(time.time() - t0, 1))
