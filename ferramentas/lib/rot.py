"""Podridão Carmesim e terras arruinadas: peças de perigo.
Paleta própria (vermelho de carne, ferrugem, osso) mas com o mesmo nanquim, a mesma luz NO e a mesma aquarela."""
from core import *
from veg import dead_tree, _inter, _shift

ROT = dict(core=C('#5a0f18'), deep=C('#7c1824'), flesh=C('#b3262e'), hot=C('#ff5a44'), pale=C('#f3a08a'),
           rust=C('#b9542f'), ochre=C('#c8a454'), bone=C('#efe6d2'), bone2=C('#b8ab90'), ash=C('#9a948a'))


def glow(cv, x, y, r, col=None, a=.3):
    cv.drawCircle(x, y, r, paint(ROT['hot'] if col is None else col, a, blur=r * .45))


def bulb(cv, x, y, r, rng, col=None, lw=None):
    """um bulbo carnudo: esfera com sombra, brilho úmido e nanquim."""
    col = ROT['flesh'] if col is None else col
    lw = max(.8, r * .14) if lw is None else lw
    a = np.linspace(0, 2 * np.pi, 9, endpoint=False)
    pts = np.stack([x + np.cos(a) * r * rng.uniform(.9, 1.08, 9), y + np.sin(a) * r * .88 * rng.uniform(.9, 1.08, 9)], 1)
    pts = catmull(pts, True, 4); p = path_from(pts, True)
    cv.drawPath(p, paint(mix(col, ROT['core'], .45)))
    cv.drawPath(_inter(p, _shift(p, -r * .35, -r * .4)), paint(col))
    cv.drawPath(_inter(p, _shift(p, -r * .75, -r * .8)), paint(mix(col, ROT['hot'], .45)))
    cv.drawCircle(x - r * .38, y - r * .38, r * .16, paint(ROT['pale'], .9))
    cv.drawCircle(x - r * .42, y - r * .42, r * .07, paint(np.ones(3), .9))
    ink(cv, pts, lw, rng, closed=True, taper=(0, 0), var=.25, smooth=False)


def roots(cv, x, y, s, rng, n=5, col=None):
    col = ROT['deep'] if col is None else col
    for k in range(n):
        a = rng.uniform(0, 2 * np.pi); L = s * rng.uniform(.6, 1.3)
        pts = [np.array([x, y])]
        for j in range(5):
            a += rng.normal(0, .5)
            pts.append(pts[-1] + np.array([np.cos(a), np.sin(a) * .5]) * L / 5)
        ink(cv, np.array(pts), max(.8, s * .05), rng, color=col, alpha=.85, taper=(.05, .9), shade_side=False)


def rot_bloom(cv, x, y, s, rng):
    """flor de podridão: cacho de bulbos escarlates com raízes que se espalham pelo chão."""
    glow(cv, x, y - s * .2, s * 1.1, a=.22)
    cv.drawOval(skia.Rect(x - s * .55, y - s * .05, x + s * .75, y + s * .18), paint(mix(SHD, ROT['core'], .5), .35, blur=s * .08))
    roots(cv, x, y, s, rng, n=int(rng.integers(4, 7)))
    n = int(rng.integers(3, 7))
    items = []
    for k in range(n):
        r = s * rng.uniform(.17, .32)
        items.append((y - s * rng.uniform(.05, .45) - r * .3, x + rng.normal(0, s * .25), r))
    for yy, xx, r in sorted(items):
        stalk = [(xx + rng.normal(0, r * .3), y), (xx, yy + r * .6)]
        ink(cv, stalk, max(.8, r * .25), rng, color=ROT['deep'], taper=(0, .3), shade_side=False)
        bulb(cv, xx, yy, r, rng)
    for k in range(int(rng.integers(3, 7))):  # pústulas pequenas no chão
        px, py = x + rng.normal(0, s * .45), y + rng.normal(0, s * .1)
        bulb(cv, px, py, s * rng.uniform(.05, .09), rng)


def rot_mound(cv, x, y, s, rng):
    """inchaço de carne no chão, coberto de pústulas e rachaduras que brilham."""
    glow(cv, x, y - s * .25, s * 1.2, a=.25)
    pts = catmull(np.array([(x - s, y), (x - s * .75, y - s * .35), (x - s * .3, y - s * .6), (x + s * .25, y - s * .55),
                            (x + s * .7, y - s * .3), (x + s, y)]) + rng.normal(0, s * .03, (6, 2)), False, 6)
    p = path_from(np.vstack([pts, [(x, y + s * .15)]]), True)
    cv.save(); cv.translate(s * .15, s * .05); cv.drawPath(p, paint(mix(SHD, ROT['core'], .4), .35, blur=s * .08)); cv.restore()
    wash(cv, p, ROT['deep'], rng, light=.3, edge=.4, bloom=False)
    cv.save(); cv.clipPath(p, doAntiAlias=True)
    cv.drawPath(_shift(p, -s * .2, -s * .18), paint(mix(ROT['flesh'], ROT['hot'], .15), .55, blur=s * .12))
    for k in range(5):  # rachaduras incandescentes
        c0 = np.array([x + rng.uniform(-.7, .7) * s, y - rng.uniform(.05, .4) * s])
        q = [c0]
        for j in range(4):
            q.append(q[-1] + rng.normal(0, s * .08, 2))
        ink(cv, np.array(q), max(1., s * .04), rng, color=ROT['core'], taper=(.2, .2), shade_side=False)
        ink(cv, np.array(q), max(.6, s * .015), rng, color=ROT['hot'], alpha=.9, taper=(.3, .3), shade_side=False)
    cv.restore()
    ink(cv, pts, max(1.2, s * .035), rng, taper=(.08, .08))
    for k in range(int(rng.integers(5, 9))):
        t = rng.uniform(.1, .9); q = pts[int(t * (len(pts) - 1))]
        bulb(cv, q[0] + rng.normal(0, s * .05), q[1] + s * rng.uniform(.02, .25), s * rng.uniform(.07, .16), rng)


def rot_tree(cv, x, y, h, rng):
    """árvore morta retorcida com bulbos pendurados."""
    dead_tree(cv, x, y, h, rng, color=mix(INK, ROT['core'], .5))
    for k in range(int(rng.integers(2, 5))):
        bulb(cv, x + rng.normal(0, h * .18), y - h * rng.uniform(.45, .85), h * rng.uniform(.05, .08), rng)


def red_tuft(cv, x, y, s, rng, col=None):
    col = mix(mix(ROT['rust'], ROT['flesh'], rng.uniform(.2, .7)), ROT['core'], .25) if col is None else col
    for k in range(int(rng.integers(5, 9))):
        a = np.radians(rng.uniform(-35, 35) - 90); L = s * rng.uniform(.5, 1.)
        bx = x + rng.normal(0, s * .15)
        ink(cv, [(bx, y), (bx + np.cos(a) * L * .5 + rng.normal(0, s * .05), y + np.sin(a) * L * .5), (bx + np.cos(a) * L, y + np.sin(a) * L)],
            max(1.1, s * .13), rng, color=col, taper=(0, .9), shade_side=False)
    ink(cv, [(x - s * .25, y), (x + s * .25, y)], max(.6, s * .05), rng, color=ROT['core'], alpha=.5, taper=(.3, .3), shade_side=False)


def bones(cv, x, y, s, rng, skull=None):
    lw = max(.7, s * .05)
    for k in range(int(rng.integers(2, 5))):
        a = rng.uniform(0, np.pi); L = s * rng.uniform(.4, .8)
        c = np.array([x + rng.normal(0, s * .35), y + rng.normal(0, s * .12)])
        d = np.array([np.cos(a), np.sin(a) * .45]) * L / 2
        ink(cv, [c - d, c + d], max(1., s * .1), rng, color=ROT['bone'], taper=(0, 0), shade_side=False)
        for e in (c - d, c + d):
            cv.drawCircle(*e, s * .07, paint(ROT['bone']))
        ink(cv, [c - d, c + d], lw * .6, rng, alpha=.5, taper=(0, 0), shade_side=False)
    if skull if skull is not None else rng.random() < .5:
        sx, sy = x + rng.normal(0, s * .2), y - s * .05
        cv.drawOval(skia.Rect(sx - s * .2, sy - s * .22, sx + s * .2, sy + s * .12), paint(ROT['bone']))
        cv.drawOval(skia.Rect(sx - s * .2, sy - s * .22, sx + s * .2, sy + s * .12), paint(INK, 1, stroke=lw))
        for ex in (-.08, .08):
            cv.drawCircle(sx + s * ex, sy - s * .06, s * .05, paint(INK))
        cv.drawRect(skia.Rect(sx - s * .08, sy + s * .08, sx + s * .08, sy + s * .16), paint(ROT['bone']))
        for t in (-.04, 0, .04):
            ink(cv, [(sx + s * t, sy + s * .08), (sx + s * t, sy + s * .16)], lw * .5, rng, taper=(0, 0), shade_side=False)


def bone_line(cv, pts, w, lw, rng, col=None, taper=(0, .6)):
    """osso com contorno: traço largo de nanquim por baixo, osso por cima, e um fio de sombra."""
    pts = np.asarray(pts, float)
    ink(cv, pts, w + lw * 2, rng, taper=taper, var=.15, shade_side=False)
    ink(cv, pts, w, rng, color=ROT['bone'] if col is None else col, taper=taper, var=.15, shade_side=False)
    ink(cv, pts + [w * .18, w * .22], w * .3, rng, color=ROT['bone2'], alpha=.8, taper=taper, var=.15, shade_side=False)


def dragon_skeleton(cv, x, y, s, rng, ang=0.):
    """ossada de dragão: coluna, gaiola de costelas, asas abertas dos dois lados e crânio com mandíbula aberta."""
    lw = max(1., s * .007)
    t = np.linspace(0, 1, 48)
    spine = np.stack([(t - .5) * s * 1.7, np.sin(t * np.pi * 1.4 + .3) * s * .1], 1)
    ca, sa = np.cos(ang), np.sin(ang)
    spine = spine @ np.array([[ca, sa], [-sa, ca]]) + [x, y]
    nrm = normals(spine)
    # sombra e mancha de carne apodrecida sob o corpo
    for i in range(8, 40, 4):
        cv.drawCircle(*(spine[i] + [s * .04, s * .05]), s * .12, paint(mix(SHD, ROT['core'], .5), .18, blur=s * .05))
    # asas
    for side in (-1, 1):
        root = spine[30]; elbow = root + nrm[30] * side * s * .42 + (spine[22] - spine[30]) * .5
        wrist = elbow + nrm[30] * side * s * .18 + (spine[10] - spine[30]) * .35
        bone_line(cv, [root, (root + elbow) / 2 + nrm[30] * side * s * .02, elbow], s * .026, lw, rng, taper=(0, 0))
        bone_line(cv, [elbow, wrist], s * .02, lw, rng, taper=(0, 0))
        base_a = np.arctan2(*(wrist - elbow)[::-1])
        for k in range(4):
            a = base_a + side * (k * .38 - .3)
            L = s * (.55 - k * .07) * rng.uniform(.9, 1.1)
            tip = wrist + np.array([np.cos(a), np.sin(a)]) * L
            mid = (wrist + tip) / 2 + np.array([-np.sin(a), np.cos(a)]) * side * s * .03
            bone_line(cv, catmull(np.array([wrist, mid, tip]), False, 5), s * .013, lw * .8, rng, taper=(0, .85))
    # costelas (gaiola)
    for i in range(14, 34, 2):
        L = s * (.26 - abs(i - 24) * .011)
        for side in (-1, 1):
            p0 = spine[i]; back = (spine[i - 3] - spine[i]) * .9
            p1 = p0 + nrm[i] * side * L * .55 + back * .2
            p2 = p0 + nrm[i] * side * L + back
            bone_line(cv, catmull(np.array([p0, p1, p2]), False, 6), s * .014, lw * .8, rng, taper=(0, .8))
    # coluna e vértebras
    bone_line(cv, spine[:46], s * .03, lw, rng, taper=(.9, 0))
    for i in range(2, 46, 2):
        r = s * .028 * (.35 + .65 * i / 46)
        d = spine[min(i + 1, 47)] - spine[i - 1]; d /= np.hypot(*d) + 1e-9; n = np.array([-d[1], d[0]])
        plate = [spine[i] + n * r * 1.3 + d * r * .3, spine[i] + n * r * 1.3 - d * r * .3, spine[i] - n * r * 1.3 - d * r * .3, spine[i] - n * r * 1.3 + d * r * .3]
        cv.drawPath(path_from(np.array(plate), True), paint(ROT['bone']))
        ink(cv, np.array(plate), lw * .7, rng, closed=True, taper=(0, 0), var=.2, shade_side=False, smooth=False)
    # crânio
    h = spine[-2]; d = spine[-1] - spine[-5]; d /= np.hypot(*d) + 1e-9; n2 = np.array([-d[1], d[0]])
    S = s * .3
    up = [h + n2 * S * .28, h + d * S * .35 + n2 * S * .3, h + d * S * .75 + n2 * S * .12, h + d * S * 1.05 + n2 * S * .02,
          h + d * S * .95 - n2 * S * .06, h + d * S * .4 - n2 * S * .05, h - n2 * S * .18]
    jaw = [h + d * S * .1 - n2 * S * .1, h + d * S * .95 - n2 * S * .35, h + d * S * .85 - n2 * S * .42, h + d * S * .05 - n2 * S * .3]
    for poly_, c in ((jaw, ROT['bone2']), (up, ROT['bone'])):
        pp = catmull(np.array(poly_), True, 3); p = path_from(pp, True)
        cv.drawPath(p, paint(c)); cv.drawPath(_inter(p, _shift(p, S * .06, S * .08)), paint(ROT['bone2'], .6))
        ink(cv, pp, lw * 1.2, rng, closed=True, taper=(0, 0), smooth=False)
    for k in range(5):  # dentes
        q = h + d * S * (.35 + k * .13) - n2 * S * .05
        ink(cv, [q, q - n2 * S * .1], lw * .9, rng, color=ROT['bone'], taper=(0, 1), shade_side=False)
    eye = h + d * S * .42 + n2 * S * .14
    cv.drawOval(skia.Rect(eye[0] - S * .1, eye[1] - S * .07, eye[0] + S * .1, eye[1] + S * .07), paint(INK))
    cv.drawCircle(*eye, S * .03, paint(ROT['hot'], .9))
    for sg, k in ((1, 1.), (1, .7)):  # chifres para trás
        base = h + n2 * S * .25 + d * S * .15 * k
        horn = catmull(np.array([base, base - d * S * .45 + n2 * S * .25 * k, base - d * S * .9 + n2 * S * .15 * k]), False, 5)
        bone_line(cv, horn, S * .07 * k, lw, rng, taper=(0, 1))
    # podridão brotando dos ossos
    for k in range(6):
        bulb(cv, *(spine[int(rng.integers(8, 40))] + rng.normal(0, s * .07, 2)), s * rng.uniform(.025, .045), rng)


def consumed_tower(cv, x, y, s, rng):
    """torre arruinada sendo engolida pela podridão."""
    import arch
    arch.ruin(cv, x, y, s, rng)
    rot_mound(cv, x - s * .35, y + s * .08, s * .45, rng)
    rot_mound(cv, x + s * .4, y + s * .1, s * .35, rng)
    for k in range(6):
        bulb(cv, x + rng.normal(0, s * .25), y - s * rng.uniform(.1, .6), s * rng.uniform(.04, .08), rng)
