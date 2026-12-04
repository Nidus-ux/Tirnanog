"""Texturas e preenchimentos de área: massas de floresta, capim, chão seco, areia, neve, pedregulho, brejo."""
from core import *
from veg import tree, pine, reeds, dead_tree
from place import poisson


def _clip(cv, path):
    cv.save(); cv.clipPath(path, doAntiAlias=True)


def forest_mass(cv, path, rng, kind='decídua', r=14, tints=None, edge_shadow=True):
    """Floresta como massa: sombra contínua por baixo (os vãos entre copas viram sombra, não buraco),
    copas em grade de Poisson ordenadas por y, e uma sombra projetada da massa inteira para SE."""
    if edge_shadow:
        cv.save(); cv.translate(r * .5, r * .45)
        cv.drawPath(path, paint(mix(SHD, INK, .3), .35, blur=r * .6)); cv.restore()
    base = {'decídua': P['fdk'], 'pinheiro': mix(P['pdk'], P['fdk'], .3), 'misto': mix(P['fdk'], P['pdk'], .5), 'outono': mix(P['fdk'], P['autumn2'], .35)}[kind]
    # sombra do sub-bosque: deslocada para baixo, porque as copas são plantadas abaixo do ponto e cobririam a borda de cima
    cv.save(); cv.translate(0, r * .55); wash(cv, path, base, rng, light=.1, edge=.3, bloom=True); cv.restore()
    pine_k = kind == 'pinheiro'
    pts = poisson(path, r * (1.0 if pine_k else 1.05), rng)
    if not len(pts): return
    pts = pts[np.argsort(pts[:, 1])]
    tints = tints or {'decídua': ['verão'] * 5 + ['escura', 'clara'], 'outono': ['outono', 'outono', 'ferrugem', 'verão'], 'misto': ['verão', 'verão', 'escura']}.get(kind, [])
    for p in pts:
        x, y = p + rng.normal(0, r * .12, 2)
        if pine_k or (kind == 'misto' and rng.random() < .45):
            pine(cv, x, y + r * 1.3, r * rng.uniform(2.9, 3.5), rng, tint=rng.choice(['verde', 'escuro', 'verde', 'verde', 'azulado']), shadow=False)
        else:
            tree(cv, x, y + r * .55, r * rng.uniform(.9, 1.15), rng, tint=rng.choice(tints), shape=rng.choice(['redonda', 'redonda', 'larga']), shadow=False, trunk=False)


def grass_strokes(cv, path, rng, density=1., color=None):
    col = mix(P['meadow'], P['fdk'], .7) if color is None else color
    b = path.computeTightBounds(); _clip(cv, path)
    n = int(b.width() * b.height() / 650 * density)
    for _ in range(n):
        x, y = rng.uniform(b.left(), b.right()), rng.uniform(b.top(), b.bottom())
        for k in range(int(rng.integers(2, 4))):
            a = np.radians(rng.uniform(-30, 30) - 90); L = rng.uniform(5, 9)
            ink(cv, [(x + k * 2, y), (x + k * 2 + np.cos(a) * L, y + np.sin(a) * L)], 1.5, rng, color=col, alpha=.75, taper=(0, .8), shade_side=False)
    cv.restore()


def dry_cracks(cv, path, rng, scale=40):
    """Chão rachado: células de Voronoi aproximadas por pontos perturbados, só as arestas."""
    from scipy.spatial import Voronoi
    b = path.computeTightBounds(); _clip(cv, path)
    pts = np.stack([rng.uniform(b.left() - scale, b.right() + scale, 400), rng.uniform(b.top() - scale, b.bottom() + scale, 400)], 1)
    keep = []
    for p in pts:
        if all(np.hypot(*(p - q)) > scale for q in keep): keep.append(p)
    vor = Voronoi(np.array(keep))
    for (i, j) in vor.ridge_vertices:
        if i < 0 or j < 0: continue
        a, c = vor.vertices[i], vor.vertices[j]
        if rng.random() < .25: continue
        m = (a + c) / 2 + rng.normal(0, scale * .08, 2)
        ink(cv, [a, m, c], rng.uniform(.8, 1.6), rng, color=mix(P['dry'], INK, .45), alpha=.55, taper=(.3, .3), shade_side=False)
    cv.restore()


def sand_stipple(cv, path, rng, density=1.):
    b = path.computeTightBounds(); _clip(cv, path)
    for _ in range(int(b.width() * b.height() / 120 * density)):
        x, y = rng.uniform(b.left(), b.right()), rng.uniform(b.top(), b.bottom())
        cv.drawCircle(x, y, rng.uniform(.6, 1.4), paint(mix(P['sand'], INK, .4), rng.uniform(.25, .55)))
    # ondulações de duna
    for k in range(int(b.height() / 26)):
        y0 = b.top() + k * 26 + rng.uniform(0, 10)
        xs = np.linspace(b.left(), b.right(), 12)
        ink(cv, np.stack([xs, y0 + 5 * np.sin(xs / 37 + k)], 1), 1.2, rng, color=mix(P['sand'], P['warm'], .5), alpha=.8, taper=(.2, .2), shade_side=False)
        ink(cv, np.stack([xs, y0 + 3 + 5 * np.sin(xs / 37 + k)], 1), 1., rng, color=mix(P['sand'], SHD, .4), alpha=.35, taper=(.2, .2), shade_side=False)
    cv.restore()


def snowfield(cv, path, rng):
    wash(cv, path, mix(P['snow'], P['paper'], .35), rng, light=.25, edge=.3, bloom=True)
    b = path.computeTightBounds(); _clip(cv, path)
    for _ in range(int(b.width() * b.height() / 3500)):
        x, y = rng.uniform(b.left(), b.right()), rng.uniform(b.top(), b.bottom())
        L = rng.uniform(20, 50)
        pts = np.array([(x, y), (x + L * .5, y - 4), (x + L, y + 1)])
        ink(cv, pts, 1.4, rng, color=mix(P['snow'], SHD, .5), alpha=.5, taper=(.4, .4), shade_side=False)
        cv.drawOval(skia.Rect(x + L * .2, y, x + L * .9, y + 6), paint(mix(P['snow'], SHD, .4), .25, blur=3))
    cv.restore()


def pebbles(cv, path, rng, density=1.):
    b = path.computeTightBounds(); _clip(cv, path)
    for _ in range(int(b.width() * b.height() / 500 * density)):
        x, y = rng.uniform(b.left(), b.right()), rng.uniform(b.top(), b.bottom()); r = rng.uniform(1.5, 4)
        cv.drawOval(skia.Rect(x - r + 1, y - r * .5 + 1.5, x + r + 1, y + r * .6 + 1.5), paint(SHD, .3))
        cv.drawOval(skia.Rect(x - r, y - r * .6, x + r, y + r * .5), paint(mix(P['rock'], P['warm'], rng.uniform(0, .4))))
        cv.drawOval(skia.Rect(x - r, y - r * .6, x + r, y + r * .5), paint(INK, .7, stroke=.8))
    cv.restore()


def bog(cv, path, rng):
    wash(cv, path, mix(P['meadow'], P['fdk'], .35), rng, light=.1, edge=.2)
    b = path.computeTightBounds(); _clip(cv, path)
    for _ in range(int(b.width() * b.height() / 2500)):
        x, y = rng.uniform(b.left(), b.right()), rng.uniform(b.top(), b.bottom())
        w = rng.uniform(10, 26)
        cv.drawOval(skia.Rect(x - w, y - w * .35, x + w, y + w * .35), paint(mix(P['shal'], P['fdk'], .3), .9))
        ink(cv, [(x - w * .6, y + w * .1), (x + w * .5, y + w * .15)], 1., rng, color=P['foam'], alpha=.6, taper=(.3, .3), shade_side=False)
        ink(cv, [(x - w, y), (x - w * .3, y + w * .35), (x + w * .6, y + w * .3), (x + w, y)], 1.3, rng, alpha=.7, taper=(.1, .1), shade_side=False)
    for _ in range(int(b.width() * b.height() / 3000)):
        reeds(cv, rng.uniform(b.left(), b.right()), rng.uniform(b.top(), b.bottom()), rng.uniform(14, 20), rng)
    cv.restore()


def blight(cv, path, rng):
    """Podridão Carmesim: terra doente, veios vermelhos, árvores mortas."""
    wash(cv, path, mix(P['dry'], C('#8c3a3a'), .35), rng, light=.1, edge=.35, bloom=True)
    b = path.computeTightBounds(); _clip(cv, path)
    for _ in range(int(b.width() * b.height() / 9000)):
        x, y = rng.uniform(b.left(), b.right()), rng.uniform(b.top(), b.bottom())
        cv.drawCircle(x, y, rng.uniform(10, 22), paint(C('#c2464a'), .3, blur=8))
    def vein(p, ang, L, w, depth):
        q = [p]
        for k in range(5):
            ang += rng.normal(0, .35); q.append(q[-1] + np.array([np.cos(ang), np.sin(ang)]) * L / 5)
        ink(cv, np.array(q), w, rng, color=C('#6d1a24'), alpha=.75, taper=(.1, .8), shade_side=False)
        ink(cv, np.array(q), w * .35, rng, color=C('#e0605a'), alpha=.5, taper=(.1, .8), shade_side=False)
        if depth > 0:
            for j in (1, 3):
                vein(q[j + 1], ang + rng.choice([-1, 1]) * rng.uniform(.5, 1.), L * .55, w * .6, depth - 1)
    for _ in range(int(b.width() * b.height() / 14000)):
        vein(np.array([rng.uniform(b.left(), b.right()), rng.uniform(b.top(), b.bottom())]), rng.uniform(0, 2 * np.pi), rng.uniform(60, 110), 2.6, 2)
    cv.restore()
    pts = poisson(path, 85, rng)
    for p in pts[np.argsort(pts[:, 1])] if len(pts) else []:
        dead_tree(cv, p[0], p[1], rng.uniform(40, 62), rng, color=mix(INK, C('#5a2a2e'), .4))
