"""Vegetação: pinheiros, árvores de copa, arbustos, tufos, juncos, árvores mortas, flores."""
from core import *


def _union(paths):
    out = paths[0]
    for p in paths[1:]:
        r = skia.Op(out, p, skia.PathOp.kUnion_PathOp)
        out = r if r is not None else out
    return out


def _inter(a, b):
    r = skia.Op(a, b, skia.PathOp.kIntersect_PathOp)
    return r if r is not None else skia.Path()


def _shift(p, dx, dy):
    q = skia.Path(p); q.offset(dx, dy); return q


def blob(cx, cy, r, rng, n=18, amp=.08):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = r * (1 + amp * ndi.gaussian_filter1d(rng.standard_normal(n), 1.2, mode='wrap') / .6)
    pts = np.stack([cx + np.cos(a) * rr, cy + np.sin(a) * rr], 1)
    return path_from(catmull(pts, True, 5), True), pts


# ======================= PINHEIRO =======================
PINE_TINTS = {
    'verde': (P['plt'], P['pdk']), 'escuro': (mix(P['plt'], P['pdk'], .45), mix(P['pdk'], INK, .2)),
    'claro': (mix(P['plt'], P['flt'], .35), P['plt']), 'azulado': (mix(P['plt'], P['msh'], .3), mix(P['pdk'], SHD, .3)),
    'neve': (P['plt'], P['pdk']), 'outono': (mix(P['autumn'], P['plt'], .35), mix(P['autumn2'], P['pdk'], .4)),
}


def pine(cv, x, y, h, rng, tint='verde', tiers=None, snow=False, shadow=True):
    lit, dark = PINE_TINTS[tint]
    snow = snow or tint == 'neve'
    w = h * rng.uniform(.44, .54)
    tiers = tiers or int(rng.integers(3, 6))
    trunk_h = h * .1
    if shadow:
        sp = path_from([(x - w * .4, y), (x + w * .4, y), (x + h * .42, y + h * .12), (x + h * .12, y + h * .15)], True)
        cv.drawPath(sp, paint(mix(SHD, INK, .3), .3, blur=h * .025))
    tr = path_from([(x - h * .035, y - trunk_h * 1.6), (x + h * .035, y - trunk_h * 1.6), (x + h * .045, y + h * .01), (x - h * .045, y + h * .01)], True)
    cv.drawPath(tr, paint(P['wood'])); ink(cv, [(x + h * .045, y - trunk_h), (x + h * .045, y)], h * .018, rng, taper=(0, 0), var=.1, shade_side=False)
    top = y - h; bottom = y - trunk_h
    shapes = []
    span = bottom - top
    for i in range(tiers):  # i=0 topo
        f = i / max(1, tiers - 1)
        apex = top + span * (i / tiers) * .82
        base = apex + span * (.36 + .1 * (1 - f)) if i < tiers - 1 else bottom
        if i == tiers - 1:
            apex = min(apex, base - span * .3)
        hw = w * (.28 + .72 * ((i + 1) / tiers) ** .9) * .5 * rng.uniform(.92, 1.08)
        ax = x + rng.normal(0, h * .006)
        left = [(ax, apex), (ax - hw * .35, apex + (base - apex) * .45), (ax - hw * .8, apex + (base - apex) * .8), (ax - hw, base)]
        nb = int(rng.integers(3, 6))
        bottom_pts = []
        for k in range(1, nb + 1):
            tx = ax - hw + 2 * hw * k / nb
            sag = (1 - abs(2 * k / nb - 1)) * h * .018
            bottom_pts.append((tx - hw / nb, base - h * .022 + sag + rng.normal(0, h * .004)))
            if k < nb: bottom_pts.append((tx, base + sag * .6 + rng.normal(0, h * .005)))
        bottom_pts.append((ax + hw, base))
        right = [(ax + hw * .8, apex + (base - apex) * .8), (ax + hw * .35, apex + (base - apex) * .45)]
        pts = catmull(np.array(left + bottom_pts + right), True, 5)
        shapes.append((pts, ax, apex, base, hw))
    drawn = skia.Path()
    for i in range(tiers - 1, -1, -1):
        pts, ax, apex, base, hw = shapes[i]
        pth = path_from(pts, True)
        # sombra do andar de cima sobre o de baixo
        if not drawn.isEmpty():
            cv.save(); cv.clipPath(drawn, doAntiAlias=True)
            cv.drawPath(_shift(pth, h * .02, h * .04), paint(mix(dark, INK, .45), .55, blur=h * .02))
            cv.restore()
        cv.drawPath(pth, paint(dark))
        cv.save(); cv.clipPath(pth, doAntiAlias=True)
        litp = path_from([(ax - hw * 1.2, apex - 5), (ax + hw * .08, apex - 5), (ax + hw * .02, base + h * .05), (ax - hw * 1.2, base + h * .05)], True)
        g = skia.GradientShader.MakeLinear([skia.Point(ax, apex), skia.Point(ax, base)], [col4(mix(lit, P['warm'], .22)).toColor(), col4(lit).toColor()])
        pp = skia.Paint(AntiAlias=True); pp.setShader(g); cv.drawPath(litp, pp)
        # galhos: traços claros e escuros em leque
        for k in range(int(hw / (h * .045)) + 2):
            sx = ax - hw * rng.uniform(.1, .9); sy = apex + (base - apex) * rng.uniform(.4, .85)
            ink(cv, [(sx, sy), (sx - h * .05, sy + h * .04)], h * .012, rng, color=mix(lit, P['warm'], .45), alpha=.7, shade_side=False)
        for k in range(int(hw / (h * .06)) + 1):
            sx = ax + hw * rng.uniform(.15, .8); sy = apex + (base - apex) * rng.uniform(.45, .85)
            ink(cv, [(sx, sy), (sx + h * .05, sy + h * .045)], h * .011, rng, color=mix(dark, INK, .5), alpha=.6, shade_side=False)
        if snow:
            sn = path_from([(ax, apex - 2), (ax - hw * .45, apex + (base - apex) * .5), (ax - hw * .15, apex + (base - apex) * .42),
                            (ax + hw * .05, apex + (base - apex) * .55), (ax + hw * .4, apex + (base - apex) * .45)], True)
            cv.drawPath(sn, paint(P['snow'], .95)); cv.drawPath(sn, paint(mix(P['snow'], P['msh'], .3), .9, stroke=1))
        cv.restore()
        ink(cv, pts, h * .02, rng, closed=True, var=.15, smooth=False)
        drawn = _union([drawn, pth]) if not drawn.isEmpty() else pth


# ======================= ÁRVORE DE COPA =======================
TREE_TINTS = {
    'verão': (P['fmd'], P['flt'], P['fdk']), 'escura': (mix(P['fmd'], P['fdk'], .4), P['fmd'], mix(P['fdk'], INK, .2)),
    'clara': (mix(P['fmd'], P['flt'], .45), mix(P['flt'], P['warm'], .3), P['fmd']),
    'outono': (P['autumn'], mix(P['autumn'], P['warm'], .45), P['autumn2']), 'ferrugem': (P['autumn2'], P['autumn'], mix(P['autumn2'], INK, .3)),
    'florida': (mix(P['bloom'], P['fmd'], .25), mix(P['bloom'], P['warm'], .5), mix(P['bloom'], P['shd'], .45)),
    'oliva': (mix(P['fmd'], P['dry'], .35), mix(P['flt'], P['dry'], .4), mix(P['fdk'], P['shd'], .3)),
    'mundo': (mix(P['fmd'], C('#2f8a68'), .45), mix(P['flt'], C('#d8ec8a'), .4), mix(P['fdk'], C('#174848'), .45)),   # copa da Árvore do Mundo
    'gelo': (mix(P['fmd'], C('#dfe9f0'), .6), C('#f7fbff'), mix(P['fdk'], C('#7d95ac'), .55)),                          # mata da Corte do Inverno
    'cinza': (mix(P['fmd'], C('#9b9a97'), .55), mix(P['flt'], C('#cdc9c2'), .5), mix(P['fdk'], C('#5e5a64'), .5)),   # mata tocada pela mana de morte
}


def tree(cv, x, y, r, rng, tint='verão', shape='redonda', shadow=True, trunk=True):
    base, light, dark = TREE_TINTS[tint]
    if shape == 'alta':
        rx, ry, cyo = r * .72, r * 1.25, r * 1.55
    elif shape == 'larga':
        rx, ry, cyo = r * 1.35, r * .85, r * 1.15
    else:
        rx, ry, cyo = r, r, r * 1.25
    cx, cy = x, y - cyo
    if shadow:
        ground_shadow(cv, x + r * .35, y + r * .03, rx * .9, r * .22, .32)
    if trunk:
        tw = r * .16
        tp = path_from([(x - tw * .5, cy + ry * .3), (x + tw * .5, cy + ry * .3), (x + tw * .6, y - r * .06), (x + tw * 1.1, y + r * .02),
                        (x - tw * 1.0, y + r * .02), (x - tw * .6, y - r * .06)], True)
        cv.drawPath(tp, paint(P['wood']))
        cv.drawPath(path_from([(x + tw * .05, cy + ry * .3), (x + tw * .5, cy + ry * .3), (x + tw * .6, y - r * .06), (x + tw * .1, y)], True), paint(mix(P['wood'], INK, .4), .7))
        ink(cv, [(x - tw * .5, cy + ry * .5), (x - tw * .6, y - r * .05), (x - tw * 1.0, y + r * .02)], r * .045, rng, taper=(0, .3), var=.1)
        ink(cv, [(x + tw * .5, cy + ry * .5), (x + tw * .6, y - r * .05), (x + tw * 1.1, y + r * .02)], r * .06, rng, taper=(0, .3), var=.1)
    # lóbulos
    nl = int(rng.integers(5, 9))
    lobes = []
    for k in range(nl):
        a = k / nl * 2 * np.pi + rng.normal(0, .3)
        d = rng.uniform(.35, .55)
        lr = rng.uniform(.42, .58) * (rx + ry) / 2
        lobes.append((cx + np.cos(a) * rx * d, cy + np.sin(a) * ry * d, lr))
    lobes.append((cx, cy, (rx + ry) / 2 * .55))
    paths = [blob(lx, ly, lr, rng, 14, .06)[0] for lx, ly, lr in lobes]
    can = _union(paths)
    cv.drawPath(can, paint(dark))
    mid = _inter(can, _shift(can, LIGHT[0] * r * .22, LIGHT[1] * r * .22))
    cv.drawPath(mid, paint(base))
    top = _inter(can, _shift(can, LIGHT[0] * r * .5, LIGHT[1] * r * .5))
    cv.save(); cv.clipPath(can, doAntiAlias=True)
    cv.drawPath(top, paint(light, .85, blur=r * .05))
    # tufos internos: arcos no lado da sombra de cada lóbulo
    for lx, ly, lr in sorted(lobes, key=lambda l: l[1]):
        if rng.random() < .25:
            continue
        a0 = rng.uniform(-10, 40)
        arc = skia.Path(); arc.addArc(skia.Rect(lx - lr * .8, ly - lr * .8, lx + lr * .8, ly + lr * .8), a0, rng.uniform(70, 120))
        cv.drawPath(arc, paint(mix(dark, INK, .55), .55, stroke=r * .045))
    # folhas: pequenos toques claros no lado iluminado
    for k in range(int(r * .3)):
        a = rng.uniform(np.pi * .95, np.pi * 1.65); d = rng.uniform(.3, .85)
        px, py = cx + np.cos(a) * rx * d, cy + np.sin(a) * ry * d
        arc = skia.Path(); arc.addArc(skia.Rect(px - r * .09, py - r * .07, px + r * .09, py + r * .07), 200, 110)
        cv.drawPath(arc, paint(mix(light, P['warm'], .45), .75, stroke=r * .028))
    if tint == 'florida':
        for k in range(int(r * 1.2)):
            a = rng.uniform(0, 2 * np.pi); d = rng.uniform(0, .9)
            cv.drawCircle(cx + np.cos(a) * rx * d, cy + np.sin(a) * ry * d, r * .035, paint(np.array([1, .97, .97]), .9))
    cv.restore()
    # contorno: amostra a borda da copa
    for pts in contour_pts(can, 2.5):
        ink(cv, pts, r * .065, rng, closed=True, var=.3, smooth=False)


def contour_pts(path, step=2.):
    out = []
    pm = skia.PathMeasure(path, False)
    while True:
        L = pm.getLength()
        if L > 1:
            n = max(8, int(L / step)); pts = []
            for i in range(n):
                r = pm.getPosTan(L * i / n)
                pos = r[0] if isinstance(r, tuple) else r
                pts.append((pos.x(), pos.y()))
            out.append(np.array(pts))
        if not pm.nextContour():
            break
    return out


def bush(cv, x, y, r, rng, tint='verão', berries=False):
    base, light, dark = TREE_TINTS[tint]
    ground_shadow(cv, x + r * .4, y, r * 1.1, r * .28, .3)
    nl = int(rng.integers(3, 6)); paths = []; lobes = []
    for k in range(nl):
        lx = x + (k - (nl - 1) / 2) * r * .55 + rng.normal(0, r * .1); ly = y - r * rng.uniform(.45, .75); lr = r * rng.uniform(.45, .65)
        lobes.append((lx, ly, lr)); paths.append(blob(lx, ly, lr, rng, 12, .07)[0])
    can = _union(paths)
    cv.drawPath(can, paint(dark))
    cv.drawPath(_inter(can, _shift(can, LIGHT[0] * r * .2, LIGHT[1] * r * .2)), paint(base))
    cv.save(); cv.clipPath(can, doAntiAlias=True)
    cv.drawPath(_inter(can, _shift(can, LIGHT[0] * r * .45, LIGHT[1] * r * .45)), paint(light, .8, blur=r * .05))
    for lx, ly, lr in lobes:
        arc = skia.Path(); arc.addArc(skia.Rect(lx - lr * .75, ly - lr * .75, lx + lr * .75, ly + lr * .75), rng.uniform(0, 40), 90)
        cv.drawPath(arc, paint(mix(dark, INK, .5), .5, stroke=r * .05))
    if berries:
        for k in range(7):
            cv.drawCircle(x + rng.normal(0, r * .6), y - r * rng.uniform(.4, .9), r * .07, paint(C('#c0392b')))
    cv.restore()
    for pts in contour_pts(can, 2.):
        ink(cv, pts, r * .08, rng, closed=True, var=.3, smooth=False)


# ======================= CAPIM, JUNCOS, FLORES =======================
def tuft(cv, x, y, s, rng, tint='verão', dry=False):
    n = int(rng.integers(5, 10))
    c1 = mix(P['fmd'], P['dry'], .55) if dry else P['fmd']
    c2 = mix(P['fdk'], P['dry'], .4) if dry else P['fdk']
    cv.drawOval(skia.Rect(x - s * .35, y - s * .06, x + s * .55, y + s * .08), paint(mix(SHD, INK, .3), .22, blur=s * .06))
    blades = []
    for b in range(n):
        f = (b - (n - 1) / 2) / max(1, (n - 1) / 2)
        a = -np.pi / 2 + f * .75 + rng.normal(0, .08)
        L = s * rng.uniform(.6, 1.05) * (1 - .3 * abs(f))
        bx = x + f * s * .18
        tip = (bx + np.cos(a) * L, y + np.sin(a) * L)
        mid = (bx + np.cos(a) * L * .45 + f * s * .05, y + np.sin(a) * L * .55)
        blades.append(((bx, y), mid, tip, f))
    for (b0, m, t, f) in sorted(blades, key=lambda q: abs(q[3])):
        col = c1 if rng.random() < .5 else c2
        ink(cv, [b0, m, t], s * .085, rng, taper=(0, .9), color=col, var=.15, shade_side=False)
    for (b0, m, t, f) in blades[::2]:
        ink(cv, [b0, m, t], s * .035, rng, taper=(0, .9), var=.2, shade_side=False)


def reeds(cv, x, y, s, rng):
    cv.drawOval(skia.Rect(x - s * .4, y - s * .06, x + s * .6, y + s * .08), paint(mix(SHD, INK, .3), .25, blur=s * .06))
    for k in range(int(rng.integers(4, 7))):
        bx = x + rng.normal(0, s * .15); L = s * rng.uniform(.8, 1.3); lean = rng.normal(0, .1)
        tip = (bx + lean * L, y - L)
        ink(cv, [(bx, y), (bx + lean * L * .5, y - L * .5), tip], s * .035, rng, taper=(0, .6), var=.1, shade_side=False, color=mix(P['fdk'], INK, .3))
        if rng.random() < .6:
            hx, hy = bx + lean * L * .85, y - L * .85
            cv.drawRoundRect(skia.Rect(hx - s * .045, hy - s * .12, hx + s * .045, hy + s * .04), s * .04, s * .04, paint(C('#7a4a2a')))
            cv.drawRoundRect(skia.Rect(hx - s * .045, hy - s * .12, hx + s * .045, hy + s * .04), s * .04, s * .04, paint(INK, 1, stroke=s * .018))
    for k in range(3):
        a = -np.pi / 2 + rng.normal(0, .6); L = s * rng.uniform(.5, .8)
        ink(cv, [(x, y), (x + np.cos(a) * L * .5 + s * .1, y + np.sin(a) * L * .6), (x + np.cos(a) * L, y + np.sin(a) * L)], s * .06, rng,
            taper=(0, .9), color=P['fmd'], shade_side=False)


def dead_tree(cv, x, y, h, rng, color=None):
    col = mix(P['rockd'], INK, .55) if color is None else color
    ground_shadow(cv, x + h * .2, y, h * .25, h * .05, .3)

    def branch(x0, y0, ang, L, w, depth):
        x1, y1 = x0 + np.cos(ang) * L, y0 + np.sin(ang) * L
        mx, my = (x0 + x1) / 2 + rng.normal(0, L * .08), (y0 + y1) / 2 + rng.normal(0, L * .08)
        ink(cv, [(x0, y0), (mx, my), (x1, y1)], w, rng, taper=(0, .7), color=col, var=.15, shade_side=False)
        if depth == 0 or w < 1.2:
            return
        k_ = int(rng.integers(2, 4))
        for k in range(k_):
            t = rng.uniform(.55, 1.) if k else 1.
            bx, by = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            na = ang + (rng.uniform(-.25, .25) if k == 0 else rng.choice([-1, 1]) * rng.uniform(.4, .75))
            na = -np.pi / 2 + (na + np.pi / 2) * .9
            branch(bx, by, na, L * rng.uniform(.5, .75), w * .62, depth - 1)
    branch(x, y, -np.pi / 2 + rng.normal(0, .06), h * .38, h * .055, 4)
    ink(cv, [(x - h * .08, y + 1), (x + h * .1, y + 1)], h * .02, rng, var=.1)


def flowers(cv, x, y, s, rng, color=None):
    col = color if color is not None else P['bloom']
    for k in range(int(rng.integers(6, 12))):
        fx, fy = x + rng.normal(0, s * .45), y + rng.normal(0, s * .22)
        ink(cv, [(fx, fy + s * .14), (fx, fy)], s * .03, rng, taper=(0, .5), color=P['fdk'], shade_side=False)
        cv.drawCircle(fx, fy, s * .065, paint(col)); cv.drawCircle(fx - s * .015, fy - s * .015, s * .025, paint(np.array([1, 1, .95]), .8))
