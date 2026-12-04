"""Ocupação humana: campos, cercas, estradas, pontes, píer, barracas e pequenos detalhes.
As construções (casa, torre, castelo etc.) moram em arch.py e são reexportadas aqui no fim."""
from core import *
from veg import _inter, _shift, contour_pts, bush, tree

ROOFS = {'telha': (P['roof'], mix(P['roof'], P['warm'], .3)), 'ardósia': (P['roof2'], mix(P['roof2'], P['warm'], .25)),
         'palha': (P['thatch'], mix(P['thatch'], P['warm'], .4)), 'musgo': (mix(P['roof2'], P['fmd'], .55), mix(P['fmd'], P['warm'], .3))}


_G = {'rng': np.random.default_rng(0)}


def poly(cv, pts, col, a=1., flat=False):
    """Preenche com aquarela (degradê NO→SE + borda seca), não com cor chapada."""
    p = path_from(np.asarray(pts, float), True)
    if flat:
        cv.drawPath(p, paint(col, a))
    else:
        wash(cv, p, col, _G['rng'], light=.14, edge=.14, bloom=False, alpha=a)
    return p


def smoke(cv, x, y, s, rng):
    """Fumaça em fiapos: manchas suaves subindo e inclinando com o vento, e um traço curvo."""
    pts = []
    for k in range(5):
        px, py = x + k * s * .06 + np.sin(k * 1.3) * s * .03, y - k * s * .09
        pts.append((px, py))
        r = s * (.035 + k * .018)
        cv.drawCircle(px, py, r, paint(np.array([.95, .94, .92]), .5 - k * .08, blur=r * .45))
    ink(cv, catmull(np.array(pts), False, 5), max(.6, s * .008), rng, color=mix(SHD, INK, .2), alpha=.35, taper=(.1, .9), shade_side=False)


def edge(cv, pts, w, rng, closed=False, alpha=1.):
    ink(cv, np.asarray(pts, float), w, rng, closed=closed, taper=(0, 0) if closed else (.05, .05), var=.12, shade_side=False, smooth=False, alpha=alpha)


CROPS = {'trigo': P['crop1'], 'verde': P['crop2'], 'arado': P['crop3'], 'pasto': mix(P['plb'], P['crop2'], .4), 'lavanda': C('#a896c8'), 'pomar': mix(P['plb'], P['crop2'], .5)}


def field(cv, pts, kind, rng, ang=None):
    pts = np.asarray(pts, float)
    cx, cy = pts.mean(0)
    if ang is None:
        d = pts[1] - pts[0]; ang = np.arctan2(d[1], d[0])
    base = mix(CROPS[kind], P['meadow'], .3) * (1 + rng.normal(0, .025, 3))
    wp = []
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        wp += [a + rng.normal(0, 1.2, 2), (a + b) / 2 + rng.normal(0, 1.6, 2)]
    path = path_from(catmull(np.array(wp), True, 3), True)
    wash(cv, path, base, rng, light=.12, edge=.15, bloom=False)
    cv.save(); cv.clipPath(path, doAntiAlias=True)
    ca, sa = np.cos(ang), np.sin(ang)
    R = np.hypot(*(pts.max(0) - pts.min(0)))
    if kind in ('trigo', 'verde', 'arado', 'lavanda'):
        sp = {'trigo': 9, 'verde': 10, 'arado': 7, 'lavanda': 13}[kind]
        rowc = mix(base, INK, .22 if kind != 'lavanda' else .3)
        for t in np.arange(-R, R, sp):
            ox, oy = cx - sa * t, cy + ca * t
            line = [(ox - ca * R, oy - sa * R), (ox + rng.normal(0, 1), oy + rng.normal(0, 1)), (ox + ca * R, oy + sa * R)]
            if kind == 'trigo':
                p = path_from(catmull(np.array(line), False, 6)); pr = paint(rowc, .55, stroke=2.2)
                pr.setPathEffect(skia.DashPathEffect.Make([5., 4.], float(rng.uniform(0, 9)))); cv.drawPath(p, pr)
            elif kind == 'lavanda':
                p = path_from(catmull(np.array(line), False, 6))
                cv.drawPath(p, paint(mix(base, P['fdk'], .5), .7, stroke=5.5))
                pr = paint(mix(base, P['warm'], .2), .9, stroke=3.5); pr.setPathEffect(skia.DashPathEffect.Make([3., 3.], float(rng.uniform(0, 6)))); cv.drawPath(p, pr)
            else:
                ink(cv, line, 1.8 if kind == 'arado' else 2.4, rng, color=rowc if kind == 'arado' else mix(P['fmd'], base, .4), alpha=.6, taper=(0, 0), shade_side=False)
    elif kind == 'pasto':
        for k in range(int(R / 8)):
            cv.drawCircle(cx + rng.normal(0, R * .25), cy + rng.normal(0, R * .18), rng.uniform(1.4, 2.4), paint(mix(base, INK, .3), .5))
        for k in range(int(rng.integers(1, 4))):  # ovelhas
            sx, sy = cx + rng.normal(0, R * .2), cy + rng.normal(0, R * .14)
            cv.drawOval(skia.Rect(sx - 5, sy - 3.5, sx + 5, sy + 3.5), paint(np.array([.97, .96, .93])))
            cv.drawOval(skia.Rect(sx - 5, sy - 3.5, sx + 5, sy + 3.5), paint(INK, 1, stroke=1.2)); cv.drawCircle(sx + 5, sy - 1, 1.8, paint(INK))
    elif kind == 'pomar':
        for i in np.arange(-R, R, 34):
            for j in np.arange(-R, R, 30):
                px_, py_ = cx + ca * i - sa * j + rng.normal(0, 1.5), cy + sa * i + ca * j + rng.normal(0, 1.5)
                tree(cv, px_, py_ + 6, rng.uniform(7, 9), rng, tint=rng.choice(['verão', 'florida', 'clara']))
    cv.restore()
    cv.drawPath(path, paint(mix(base, INK, .35), .55, stroke=1.6))
    return path


def hedge(cv, a, b, rng, density=1.):
    a, b = np.asarray(a, float), np.asarray(b, float); L = np.hypot(*(b - a)); t = 0
    while t < 1:
        p = a + (b - a) * t
        r = rng.uniform(3.5, 6) if rng.random() > .1 else rng.uniform(7, 9)
        bush(cv, p[0] + rng.normal(0, 1), p[1] + r * .6, r, rng, tint=rng.choice(['verão', 'escura']))
        t += (r * 1.6 + rng.uniform(0, 8) / density) / L


def fence(cv, pts, rng):
    pts = np.asarray(pts, float)
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        n = int(np.hypot(*(b - a)) / 14) + 1
        for t in np.linspace(0, 1, n + 1):
            p = a + (b - a) * t
            ink(cv, [p, p + [0, -9]], 2.2, rng, color=P['wood'], taper=(0, 0), shade_side=False)
            ink(cv, [p, p + [0, -9]], .8, rng, taper=(0, 0), shade_side=False, alpha=.7)
        for h in (-3, -7):
            ink(cv, [a + [0, h], b + [0, h]], 1.4, rng, color=mix(P['wood'], INK, .3), taper=(0, 0), shade_side=False)


# ======================= ESTRADAS E PONTES =======================
def royal_road(cv, pts, w, rng):
    c = catmull(np.asarray(pts, float), False, 8)
    p = path_from(c)
    cv.drawPath(p, paint(mix(P['dry'], P['crop3'], .35), 1, stroke=w))
    cv.drawPath(p, paint(mix(P['dry'], P['warm'], .4), .5, stroke=w * .35))
    pr = paint(mix(P['crop3'], INK, .35), .5, stroke=w * .06); pr.setPathEffect(skia.DashPathEffect.Make([w * .4, w * .5], 0.)); cv.drawPath(p, pr)
    nr = normals(c)
    for sgn in (1, -1):
        ink(cv, c + nr * sgn * w / 2, max(1.2, w * .1), rng, taper=(.02, .02), var=.3, shade_side=False, alpha=.85, smooth=False)


def trail(cv, pts, w, rng, color=None):
    c = catmull(np.asarray(pts, float), False, 8)
    col = mix(P['road'], INK, .4) if color is None else color
    p = path_from(c)
    cv.drawPath(p, paint(mix(P['sand'], P['pla'], .3), .5, stroke=w * 2.4, blur=w * .5))
    pr = paint(col, .95, stroke=w); pr.setPathEffect(skia.DashPathEffect.Make([w * 3.2, w * 2.2], float(rng.uniform(0, 5)))); cv.drawPath(p, pr)


def stone_bridge(cv, x, y, L, Wd, ang, rng):
    cv.save(); cv.translate(x, y); cv.rotate(np.degrees(ang))
    body = skia.Rect(-L / 2, -Wd / 2, L / 2, Wd / 2)
    cv.drawRect(skia.Rect(-L / 2 + 4, -Wd / 2 + 6, L / 2 + 4, Wd / 2 + 8), paint(mix(SHD, INK, .3), .4, blur=4))
    stone = mix(P['rock'], P['wall'], .45)
    cv.drawRoundRect(body, 4, 4, paint(stone))
    cv.save(); cv.clipRect(body)
    for i in np.arange(-L / 2, L / 2, 9):
        for j, yy in enumerate(np.arange(-Wd / 2 + 4, Wd / 2 - 4, 6)):
            r_ = skia.Rect(i + (j % 2) * 4.5, yy, i + (j % 2) * 4.5 + 8, yy + 5)
            cv.drawRect(r_, paint(stone * rng.uniform(.9, 1.06))); cv.drawRect(r_, paint(mix(stone, INK, .45), .5, stroke=.8))
    cv.restore()
    cv.drawRect(skia.Rect(-L / 2, -Wd / 2, L / 2, -Wd / 2 + 4), paint(mix(stone, P['warm'], .4)))
    cv.drawRect(skia.Rect(-L / 2, Wd / 2 - 4, L / 2, Wd / 2), paint(mix(stone, SHD, .35)))
    ink(cv, [(-L / 2, -Wd / 2), (L / 2, -Wd / 2)], 2.4, rng, taper=(0, 0), shade_side=False)
    ink(cv, [(-L / 2, Wd / 2), (L / 2, Wd / 2)], 3., rng, taper=(0, 0), shade_side=False)
    for sx in (-L / 2, L / 2):
        ink(cv, [(sx, -Wd / 2 - 2), (sx, Wd / 2 + 2)], 2.6, rng, taper=(0, 0), shade_side=False)
    cv.restore()


def wood_bridge(cv, x, y, L, Wd, ang, rng):
    cv.save(); cv.translate(x, y); cv.rotate(np.degrees(ang))
    cv.drawRect(skia.Rect(-L / 2 + 3, -Wd / 2 + 5, L / 2 + 3, Wd / 2 + 7), paint(mix(SHD, INK, .3), .4, blur=3))
    for i in np.arange(-L / 2, L / 2, 5):
        r_ = skia.Rect(i, -Wd / 2 + rng.normal(0, .6), i + 4.4, Wd / 2 + rng.normal(0, .6))
        cv.drawRect(r_, paint(P['wood'] * rng.uniform(.9, 1.12)))
        cv.drawRect(r_, paint(mix(P['wood'], INK, .5), .7, stroke=.9))
    for sy in (-Wd / 2, Wd / 2):
        ink(cv, [(-L / 2, sy), (L / 2, sy)], 2.2, rng, taper=(0, 0), shade_side=False)
        for px_ in np.linspace(-L / 2, L / 2, 4):
            cv.drawCircle(px_, sy, 2.4, paint(mix(P['wood'], INK, .3))); cv.drawCircle(px_, sy, 2.4, paint(INK, 1, stroke=1))
    cv.restore()


def pier(cv, x, y, L, ang, rng, boat=True):
    cv.save(); cv.translate(x, y); cv.rotate(np.degrees(ang))
    for i in np.arange(0, L, 5):
        r_ = skia.Rect(i, -7, i + 4.4, 7)
        cv.drawRect(r_, paint(P['wood'] * rng.uniform(.9, 1.1))); cv.drawRect(r_, paint(mix(P['wood'], INK, .5), .7, stroke=.9))
    for px_ in np.arange(4, L, 18):
        for sy in (-8, 8):
            cv.drawCircle(px_, sy, 2.6, paint(mix(P['wood'], INK, .3))); cv.drawCircle(px_, sy, 2.6, paint(INK, 1, stroke=1))
            cv.drawOval(skia.Rect(px_ - 5, sy + 1, px_ + 5, sy + 5), paint(P['foam'], .6, stroke=1))
    cv.restore()
    if boat:
        d = np.array([np.cos(ang), np.sin(ang)]); nn = np.array([-d[1], d[0]])
        bx, by = np.array([x, y]) + d * L * .75 + nn * 26
        hull = path_from(catmull(np.array([(bx - 20, by), (bx - 10, by - 7), (bx + 14, by - 6), (bx + 22, by - 1), (bx + 10, by + 6), (bx - 12, by + 6)]), True, 4), True)
        cv.drawOval(skia.Rect(bx - 26, by + 3, bx + 28, by + 11), paint(P['foam'], .6, stroke=1.3))
        cv.drawPath(hull, paint(mix(SHD, INK, .3), .3, blur=3))
        wash(cv, hull, mix(P['wood'], P['warm'], .1), rng, bloom=False)
        cv.drawPath(path_from(np.array([(bx - 12, by - 2), (bx + 12, by - 2), (bx + 10, by + 3), (bx - 10, by + 3)]), True), paint(mix(P['wood'], INK, .35)))
        ink(cv, contour_pts(hull, 2)[0], 1.8, rng, closed=True, smooth=False)


# ======================= PEQUENOS DETALHES =======================
def haystack(cv, x, y, s, rng):
    _G['rng'] = rng
    ground_shadow(cv, x + s * .15, y, s * .4, s * .08, .3)
    pts = catmull(np.array([(x - s * .35, y), (x - s * .3, y - s * .3), (x - s * .05, y - s * .55), (x + s * .1, y - s * .52), (x + s * .3, y - s * .3), (x + s * .36, y)]), False, 6)
    p = path_from(np.vstack([pts, [(x, y + s * .04)]]), True)
    wash(cv, p, mix(P['crop1'], P['thatch'], .5), rng, light=.25, bloom=False)
    cv.save(); cv.clipPath(p, doAntiAlias=True)
    for k in range(14):
        t = rng.uniform(-.3, .3); yy = y - rng.uniform(.05, .45) * s
        ink(cv, [(x + t * s, yy), (x + t * s * 1.15 + s * .03, yy + s * .14)], max(.6, s * .012), rng, color=mix(P['thatch'], INK, .45), alpha=.55, taper=(.2, .6), shade_side=False)
    cv.restore()
    ink(cv, pts, max(1.1, s * .03), rng, taper=(.05, .05))


def tent(cv, x, y, s, rng, col=None):
    _G['rng'] = rng; lw = max(1.1, s * .03)
    col = P['wall'] if col is None else col
    ground_shadow(cv, x + s * .2, y, s * .45, s * .07, .28)
    apex = np.array([x, y - s * .55]); back = apex + [s * .35, -s * .1]
    poly(cv, [apex, back, (x + s * .7, y - s * .08), (x + s * .3, y)], mix(col, SHD, .3))
    poly(cv, [(x - s * .32, y), (x + s * .32, y), apex], col)
    poly(cv, [(x - s * .08, y), (x + s * .1, y), (x + s * .02, y - s * .3)], mix(INK, P['shd'], .2), flat=True)
    edge(cv, [(x - s * .32, y), apex, (x + s * .32, y)], lw, rng); edge(cv, [apex, back, (x + s * .7, y - s * .08), (x + s * .32, y)], lw, rng)
    edge(cv, [apex, apex + [0, -s * .12]], lw * .7, rng)


def campfire(cv, x, y, s, rng):
    cv.drawCircle(x, y - s * .1, s * .5, paint(C('#f3b45a'), .3, blur=s * .25))
    for k in range(6):
        a = k * np.pi / 3
        cv.drawCircle(x + np.cos(a) * s * .18, y + np.sin(a) * s * .08, s * .05, paint(P['rockd']))
    flame = path_from(catmull(np.array([(x - s * .1, y), (x - s * .08, y - s * .15), (x, y - s * .32), (x + s * .07, y - s * .14), (x + s * .1, y)]), True, 4), True)
    cv.drawPath(flame, paint(C('#f08a3a'))); cv.drawPath(flame, paint(INK, 1, stroke=max(.8, s * .025)))
    smoke(cv, x + s * .03, y - s * .4, s * 1.3, rng)


def standing_stones(cv, x, y, R, rng, n=7):
    cv.drawOval(skia.Rect(x - R * 1.1, y - R * .5, x + R * 1.1, y + R * .5), paint(mix(P['meadow'], P['dry'], .3), .4, blur=R * .1))
    pos = [(x + np.cos(a) * R, y + np.sin(a) * R * .42, a) for a in np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(0, 1)]
    for px_, py_, a in sorted(pos, key=lambda t: t[1]):
        h = R * rng.uniform(.22, .34) * (1.1 if np.sin(a) > 0 else .95); w = R * rng.uniform(.07, .1)
        lean = rng.normal(0, w * .35)
        pts = [(px_ - w, py_), (px_ - w * .8 + lean, py_ - h * rng.uniform(.7, .9)), (px_ - w * .2 + lean, py_ - h), (px_ + w * .6 + lean, py_ - h * rng.uniform(.8, .95)), (px_ + w * 1.05, py_)]
        ground_shadow(cv, px_ + w * .9, py_, w * 1.6, w * .3, .3)
        pp = path_from(catmull(np.array(pts), False, 3).tolist() + [(px_, py_ + w * .25)], True)
        cv.drawPath(pp, paint(mix(P['rock'], SHD, .4)))
        cv.drawPath(_inter(pp, _shift(pp, -w * .7, -w * .3)), paint(mix(P['rock'], P['warm'], .25)))
        if rng.random() < .5:
            cv.save(); cv.clipPath(pp, doAntiAlias=True); cv.drawCircle(px_ - w * .3, py_ - h * .2, w * .7, paint(P['fmd'], .55, blur=w * .3)); cv.restore()
        ink(cv, catmull(np.array(pts), False, 3), max(1., w * .2), rng, taper=(.05, .05))
    cv.drawCircle(x, y, R * .08, paint(P['rock']))
    cv.drawCircle(x, y, R * .08, paint(INK, 1, stroke=1.2))


def graveyard(cv, x, y, s, rng, n=7):
    for k in range(n):
        gx_, gy_ = x + (k % 4) * s * .3 + (k // 4) * s * .12 - s * .5, y + (k // 4) * s * .22 - s * .1
        ground_shadow(cv, gx_ + s * .05, gy_, s * .08, s * .02, .3)
        if rng.random() < .4:
            for seg in ([(gx_, gy_), (gx_, gy_ - s * .2)], [(gx_ - s * .065, gy_ - s * .13), (gx_ + s * .065, gy_ - s * .13)]):
                ink(cv, seg, s * .045, rng, color=mix(P['rock'], P['warm'], .2), taper=(0, 0), shade_side=False)
            for seg in ([(gx_ + s * .022, gy_), (gx_ + s * .022, gy_ - s * .11)],):
                ink(cv, seg, s * .02, rng, color=mix(P['rock'], SHD, .4), taper=(0, 0), shade_side=False)
            ink(cv, [(gx_ - s * .022, gy_), (gx_ - s * .022, gy_ - s * .11), (gx_ - s * .085, gy_ - s * .11), (gx_ - s * .085, gy_ - s * .152), (gx_ - s * .022, gy_ - s * .152), (gx_ - s * .022, gy_ - s * .222), (gx_ + s * .022, gy_ - s * .222), (gx_ + s * .022, gy_ - s * .152), (gx_ + s * .085, gy_ - s * .152), (gx_ + s * .085, gy_ - s * .11), (gx_ + s * .022, gy_ - s * .11), (gx_ + s * .022, gy_)], max(.8, s * .012), rng, taper=(0, 0), shade_side=False, smooth=False)
        else:
            hw, hh = s * .055, s * .15
            pts = [(gx_ - hw, gy_)] + [(gx_ + np.cos(t) * hw, gy_ - hh + hw - np.sin(t) * hw * 1.1) for t in np.linspace(np.pi, 0, 9)] + [(gx_ + hw, gy_)]
            pp = path_from(np.array(pts), True)
            cv.drawPath(pp, paint(mix(P['rock'], SHD, .35)))
            cv.drawPath(_inter(pp, _shift(pp, -hw * .6, 0)), paint(mix(P['rock'], P['warm'], .25)))
            ink(cv, [(gx_ - hw * .5, gy_ - hh * .55), (gx_ + hw * .3, gy_ - hh * .55)], max(.6, s * .008), rng, alpha=.6, taper=(0, 0), shade_side=False)
            ink(cv, np.array(pts), max(.8, s * .014), rng, closed=True, taper=(0, 0), smooth=False)
    fence(cv, [(x - s * .7, y + s * .3), (x + s * .7, y + s * .3)], rng)


def signpost(cv, x, y, s, rng):
    lw = max(1., s * .03)
    ink(cv, [(x, y), (x, y - s * .7)], s * .06, rng, color=P['wood'], taper=(0, 0), shade_side=False); edge(cv, [(x, y), (x, y - s * .7)], lw * .5, rng)
    for k, (dy, sgn) in enumerate([(.6, 1), (.45, -1)]):
        yy = y - s * dy
        b = [(x, yy - s * .05), (x + sgn * s * .32, yy - s * .05), (x + sgn * s * .4, yy), (x + sgn * s * .32, yy + s * .05), (x, yy + s * .05)]
        poly(cv, b, mix(P['wood'], P['warm'], .3), flat=True); edge(cv, b, lw * .6, rng, closed=True)


from arch import house, tower, castle, windmill, temple, ruin, mine, lighthouse, well  # noqa: E402,F401
