"""Construções com cara de desenho à mão: casas, torres, castelo, moinho, templo, ruína, mina, farol e poço.

Como o traço funciona:
- cada aresta é um traço próprio, levemente curvo, que passa um pouco do canto (como a caneta faz);
- a cor de aquarela entra um pouco fora do registro, deixando um fio de papel no lado da luz;
- sombra é hachura, não degradê: faces viradas para leste, beirais e vãos escuros;
- pedra, telha e madeira são sugeridas (mais perto das bordas e da base), nunca uma grade completa;
- tudo encosta no chão: sombra projetada em forma de polígono, tufos e pedrinhas na base.
"""
from core import *
from veg import tuft

ROOF = {'telha': C('#b0553f'), 'ardósia': C('#58698c'), 'palha': C('#c9a25e'), 'musgo': C('#6f7d5a'), 'cobre': C('#5f9c8c')}
STONE = mix(P['rock'], P['wall'], .55)
PLASTER = P['wall']
WOOD = P['wood']
GLOW = C('#f4c45e')


# ============================== traço ==============================
def _v(p):
    return np.asarray(p, float)


def bowed(a, b, rng, amp, n=6):
    a, b = _v(a), _v(b); d = b - a; L = np.hypot(*d) + 1e-9; nr = np.array([-d[1], d[0]]) / L
    t = np.linspace(0, 1, n)
    off = np.sin(np.pi * t) * rng.normal(0, amp) + rng.normal(0, amp * .3, n) * np.sin(np.pi * t)
    return a + np.outer(t, d) + np.outer(off, nr)


def stroke(cv, a, b, w, rng, over=None, alpha=1., color=None, bow=None, taper=.15):
    """uma aresta: levemente curva e passando do canto numa ponta ou nas duas."""
    a, b = _v(a), _v(b); d = b - a; L = np.hypot(*d)
    if L < .5: return
    u = d / L
    over = w * 1.6 if over is None else over
    a2 = a - u * over * rng.uniform(-.3, 1); b2 = b + u * over * rng.uniform(-.3, 1)
    amp = min(L * .012, w * .7) if bow is None else bow
    ink(cv, bowed(a2, b2, rng, amp, max(3, min(8, int(L / 6)))), w, rng, taper=(taper, taper), var=.28,
        shade_side=False, smooth=True, color=color, alpha=alpha)


def outline(cv, pts, w, rng, closed=True, **kw):
    pts = _v(pts); m = len(pts)
    for i in range(m if closed else m - 1):
        stroke(cv, pts[i], pts[(i + 1) % m], w, rng, **kw)


def fill(cv, pts, col, rng, s, light=.16, edge=.14, shift=True, a=1.):
    """aquarela fora do registro: desce um pouco para SE e deixa um fio de papel no lado da luz."""
    q = _v(pts)
    if shift:
        q = q + np.array([.55, .7]) * max(.6, s * .011) + rng.normal(0, max(.2, s * .003), q.shape)
    wash(cv, path_from(q, True), col, rng, light=light, edge=edge, bloom=False, alpha=a)
    return path_from(_v(pts), True)


def hatch(cv, clip, ang, gap, w, rng, alpha=.55, color=None, fade=None, jit=.15):
    """hachura paralela recortada numa forma. fade: vetor unitário — a hachura rareia nessa direção."""
    b = clip.computeTightBounds(); c0 = np.array([b.centerX(), b.centerY()])
    R = np.hypot(b.width(), b.height()) / 2 + 2
    d = np.array([np.cos(ang), np.sin(ang)]); nr = np.array([-d[1], d[0]])
    cv.save(); cv.clipPath(clip, doAntiAlias=True)
    for t in np.arange(-R, R, gap):
        if fade is not None:
            pr = (t / R) * float(np.dot(nr, fade))
            if rng.random() > np.clip(.75 - pr * .9, .05, 1): continue
        c = c0 + nr * (t + rng.normal(0, gap * jit))
        l0, l1 = -R * rng.uniform(.8, 1.1), R * rng.uniform(.8, 1.1)
        ink(cv, [c + d * l0, c + d * (l0 + l1) / 2 + nr * rng.normal(0, gap * .08), c + d * l1], w, rng, taper=(.25, .25), var=.2,
            shade_side=False, color=color, alpha=alpha * rng.uniform(.65, 1))
    cv.restore()


def face_stones(cv, o, U, V, rng, s, w, density=1., course=None, clip=None, tone=STONE, edge_bias=True):
    """pedras sugeridas numa face plana: o = canto inferior esquerdo, U = ao longo da base, V = da base ao topo."""
    o, U, V = _v(o), _v(U), _v(V)
    Lu, Lv = np.hypot(*U), np.hypot(*V)
    hr = course or s * .085
    nrows = max(2, int(round(Lv / hr)))
    if clip is not None:
        cv.save(); cv.clipPath(clip, doAntiAlias=True)
    for j in range(nrows):
        v0, v1 = j / nrows, (j + 1) / nrows
        x = -rng.uniform(0, .6) * hr * 1.6 / Lu
        while x < 1:
            wu = rng.uniform(1.1, 2.2) * hr / Lu
            u0, u1 = max(x, 0), min(x + wu, 1)
            x += wu
            if u1 - u0 < .015: continue
            p = density * (np.clip(1.3 - 4.5 * min(u0, 1 - u1) - 1.3 * v0, .1, 1) if edge_bias else .8)
            if rng.random() > p: continue
            gx, gy = .1 * (u1 - u0), .12 / nrows
            q = [(u0 + gx, v0 + gy), (u1 - gx, v0 + gy * .6), (u1 - gx * 1.2, v1 - gy), (u0 + gx * .8, v1 - gy * .8)]
            pts = np.array([o + U * a + V * b_ for a, b_ in q])
            pts = catmull(pts + rng.normal(0, w * .25, pts.shape), True, 3)
            if rng.random() < .45:
                cv.drawPath(path_from(pts, True), paint(mix(tone, SHD if rng.random() < .6 else P['warm'], .3), .35))
            ink(cv, pts, w, rng, closed=True, taper=(0, 0), var=.35, shade_side=True, alpha=.6)
    if clip is not None:
        cv.restore()


def planks(cv, o, U, V, rng, w, n, alpha=.5, knots=True):
    """tábuas: linhas paralelas a V, distribuídas ao longo de U."""
    o, U, V = _v(o), _v(U), _v(V)
    for k in range(1, n):
        a = o + U * k / n
        stroke(cv, a, a + V, w, rng, over=0, alpha=alpha, bow=w * .3)
    if knots:
        for _ in range(n // 2):
            c = o + U * rng.uniform(.1, .9) + V * rng.uniform(.2, .8)
            cv.drawOval(skia.Rect(c[0] - w, c[1] - w * .6, c[0] + w, c[1] + w * .6), paint(INK, alpha * .6, stroke=w * .5))


def ground(cv, pts_base, s, rng, tufts=3, pebbles=3):
    """ancora no chão: tufos de capim e pedrinhas encostados na base."""
    pts_base = _v(pts_base)
    for _ in range(tufts):
        i = rng.integers(0, len(pts_base))
        p = pts_base[i] + [rng.normal(0, s * .05), rng.uniform(0, s * .03)]
        tuft(cv, p[0], p[1], max(6, s * rng.uniform(.1, .16)), rng)
    for _ in range(pebbles):
        p = pts_base[rng.integers(0, len(pts_base))] + [rng.normal(0, s * .12), rng.uniform(s * .01, s * .05)]
        r = max(1.2, s * rng.uniform(.012, .025))
        cv.drawOval(skia.Rect(p[0] - r, p[1] - r * .6, p[0] + r, p[1] + r * .5), paint(mix(P['rock'], P['warm'], .2)))
        cv.drawOval(skia.Rect(p[0] - r, p[1] - r * .6, p[0] + r, p[1] + r * .5), paint(INK, .7, stroke=max(.6, r * .35)))


def cast(cv, base_pts, sh, a=.32):
    """sombra projetada: a pegada arrastada pelo vetor da sombra, com borda suave."""
    b = _v(base_pts)
    poly_ = np.vstack([b, (b + sh)[::-1]])
    from scipy.spatial import ConvexHull
    hull = poly_[ConvexHull(poly_).vertices]
    cv.drawPath(path_from(hull, True), paint(mix(SHD, INK, .25), a, blur=max(1.5, np.hypot(*sh) * .12)))


def smoke(cv, x, y, s, rng):
    pts = []
    for k in range(6):
        px, py = x + k * s * .055 + np.sin(k * 1.4) * s * .025, y - k * s * .08
        pts.append((px, py)); r = s * (.03 + k * .014)
        cv.drawCircle(px, py, r, paint(np.array([.96, .95, .92]), .45 - k * .06, blur=r * .5))
    ink(cv, catmull(np.array(pts), False, 5), max(.7, s * .009), rng, color=mix(SHD, INK, .3), alpha=.4, taper=(.05, .9), shade_side=False)
    ink(cv, catmull(np.array(pts[1:]) + [s * .03, 0], False, 5), max(.5, s * .006), rng, color=mix(SHD, INK, .3), alpha=.25, taper=(.05, .9), shade_side=False)


def flag(cv, top, s, rng, col=None, w=None):
    """bandeira tremulando: borda ondulada, dobra sombreada."""
    col = C('#a8443c') if col is None else col
    top = _v(top); L = s * .34; Hh = s * .14
    t = np.linspace(0, 1, 9)
    upper = np.stack([top[0] + t * L, top[1] + np.sin(t * 5) * s * .025 + t * s * .02], 1)
    lower = np.stack([top[0] + t * L * .92, top[1] + Hh + np.sin(t * 5 + .5) * s * .025 + t * s * .015], 1)
    tail = [upper[-1], upper[-1] + [-s * .07, Hh * .5], lower[-1]]
    pts = np.vstack([upper, tail[1:2], lower[::-1]])
    p = path_from(pts, True)
    cv.drawPath(p, paint(col))
    cv.save(); cv.clipPath(p, doAntiAlias=True)
    for k in range(3):
        x0 = top[0] + L * (.25 + k * .25)
        cv.drawRect(skia.Rect(x0, top[1] - s, x0 + L * .1, top[1] + s), paint(mix(col, SHD, .5), .45, blur=s * .02))
    cv.restore()
    ink(cv, pts, w or max(.8, s * .012), rng, closed=True, taper=(0, 0), var=.2, shade_side=False)


# ============================== aberturas ==============================
def door(cv, c, w, h, rng, s, arch=True, lw=1.):
    """porta de tábuas com arco, dobradiças e soleira de pedra."""
    c = _v(c); x0, x1 = c[0] - w / 2, c[0] + w / 2
    if arch:
        t = np.linspace(np.pi, 0, 9)
        top = np.stack([c[0] + np.cos(t) * w / 2, c[1] - h + w / 2 - np.sin(t) * w / 2], 1)
        pts = np.vstack([[(x0, c[1])], top, [(x1, c[1])]])
    else:
        pts = np.array([(x0, c[1]), (x0, c[1] - h), (x1, c[1] - h), (x1, c[1])])
    p = fill(cv, pts, mix(WOOD, INK, .25), rng, s, shift=False)
    cv.save(); cv.clipPath(p, doAntiAlias=True)
    planks(cv, (x0, c[1]), (w, 0), (0, -h), rng, lw * .45, 3, alpha=.6, knots=False)
    cv.drawRect(skia.Rect(x0, c[1] - h, x0 + w * .3, c[1]), paint(SHD, .25))
    cv.restore()
    for hy in (.3, .7):
        stroke(cv, (x0, c[1] - h * hy), (x0 + w * .45, c[1] - h * hy), lw * .5, rng, over=0, alpha=.8)
    ink(cv, pts, lw * .9, rng, closed=False, taper=(0, 0), var=.2, shade_side=False, smooth=False)
    stroke(cv, (x0 - w * .2, c[1] + lw * .6), (x1 + w * .2, c[1] + lw * .6), lw * .9, rng, over=0)


def win(cv, c, w, h, rng, s, lit=None, arch=False, shutters=None, lw=1., box=False):
    """janela de quatro vidros com moldura; às vezes acesa, às vezes com venezianas, às vezes com floreira."""
    lit = (rng.random() < .3) if lit is None else lit
    shutters = (rng.random() < .4) if shutters is None else shutters
    c = _v(c); x0, x1, y0, y1 = c[0] - w / 2, c[0] + w / 2, c[1] - h / 2, c[1] + h / 2
    if arch:
        t = np.linspace(np.pi, 0, 7)
        pts = np.vstack([[(x0, y1)], np.stack([c[0] + np.cos(t) * w / 2, y0 + w / 2 - np.sin(t) * w / 2], 1), [(x1, y1)]])
    else:
        pts = np.array([(x0, y1), (x0, y0), (x1, y0), (x1, y1)])
    if lit:
        cv.drawCircle(c[0], c[1], max(w, h) * 1.2, paint(GLOW, .25, blur=max(w, h) * .7))
    glass = mix(GLOW, P['warm'], .2) if lit else mix(INK, P['roof2'], .3)
    p = path_from(pts, True); cv.drawPath(p, paint(glass))
    if not lit:
        cv.save(); cv.clipPath(p, doAntiAlias=True)
        stroke(cv, (x0 + w * .15, y1), (x1, y0 + h * .2), lw * .6, rng, over=0, color=mix(P['wall'], P['warm'], .3), alpha=.5)
        cv.restore()
    if w > 4:
        stroke(cv, (c[0], y0 + (w * .3 if arch else 0)), (c[0], y1), lw * .4, rng, over=0, color=mix(WOOD, INK, .3) if lit else mix(P['wall'], INK, .2), alpha=.9)
        stroke(cv, (x0, c[1]), (x1, c[1]), lw * .4, rng, over=0, color=mix(WOOD, INK, .3) if lit else mix(P['wall'], INK, .2), alpha=.9)
    ink(cv, pts, lw * .7, rng, closed=not arch, taper=(0, 0), var=.2, shade_side=False, smooth=False)
    stroke(cv, (x0 - w * .15, y1 + lw * .5), (x1 + w * .15, y1 + lw * .5), lw * .9, rng, over=0)  # peitoril
    if shutters and not arch:
        for sx in (x0 - w * .45, x1 + w * .05):
            q = [(sx, y0), (sx + w * .4, y0), (sx + w * .4, y1), (sx, y1)]
            fill(cv, q, mix(C('#5d7a6a'), P['wall'], .2), rng, s, shift=False)
            stroke(cv, (sx + w * .05, c[1]), (sx + w * .35, c[1]), lw * .35, rng, over=0, alpha=.6)
            outline(cv, q, lw * .5, rng, over=0)
    if box or (rng.random() < .25 and not arch):
        by = y1 + lw
        q = [(x0 - w * .1, by), (x1 + w * .1, by), (x1 + w * .05, by + h * .25), (x0 - w * .05, by + h * .25)]
        fill(cv, q, WOOD, rng, s, shift=False); outline(cv, q, lw * .5, rng, over=0)
        for k in range(5):
            fx = x0 + w * (k + .5) / 5
            cv.drawCircle(fx, by - lw * .3, max(1., w * .09), paint(rng.choice([C('#d8584c'), C('#e9c046'), C('#c56aa0')])))
            cv.drawCircle(fx + w * .05, by - lw * .1, max(.8, w * .07), paint(P['fmd'], .9))


# ============================== telhados ==============================
def roof_tex(cv, clip, kind, ridge_a, ridge_b, eave_dir, depth, rng, s, w, shade=0.):
    """textura de telhado em fileiras paralelas à cumeeira, descendo na direção do beiral.
    ridge_a/b: cumeeira (ou linha de topo); eave_dir: vetor unitário que desce até o beiral; depth: comprimento do caimento."""
    a, b = _v(ridge_a), _v(ridge_b); e = _v(eave_dir); e = e / (np.hypot(*e) + 1e-9)
    d = b - a; L = np.hypot(*d); u = d / (L + 1e-9)
    cv.save(); cv.clipPath(clip, doAntiAlias=True)
    if kind in ('telha', 'cobre'):
        row = max(3., s * .07); nrows = int(depth / row) + 2
        for j in range(nrows):
            base = a + e * row * (j + .7) - u * row * (j % 2) * .5
            n = int(L / row) + 3
            pts = []
            for k in range(-1, n):
                p0 = base + u * k * row
                for t in np.linspace(0, np.pi, 5):
                    pts.append(p0 + u * row * (1 - np.cos(t)) / 2 + e * np.sin(t) * row * .3)
            ink(cv, pts, w * .5, rng, taper=(0, 0), var=.3, shade_side=False, smooth=False, alpha=.55 + .25 * shade)
    elif kind in ('ardósia', 'musgo'):
        row = max(2.6, s * .055); nrows = int(depth / row) + 2
        for j in range(nrows):
            p0 = a + e * row * (j + 1)
            stroke(cv, p0 - u * row, p0 + u * (L + row), w * .45, rng, over=0, alpha=.5 + .25 * shade, bow=w * .2)
            off = rng.uniform(0, row * 1.3)
            for k in range(int(L / (row * 1.3)) + 1):
                q = p0 + u * (off + k * row * 1.3)
                if rng.random() < .7:
                    stroke(cv, q, q - e * row * .9, w * .35, rng, over=0, alpha=.45 + .2 * shade)
        if kind == 'musgo':
            for _ in range(int(L * depth / (s * s * .02))):
                q = a + u * rng.uniform(0, L) + e * rng.uniform(0, depth)
                r = s * rng.uniform(.025, .06)
                cv.drawCircle(*q, r, paint(mix(P['fmd'], P['meadow'], rng.uniform(0, .5)), .75))
                cv.drawCircle(*q, r, paint(INK, .35, stroke=w * .3))
    elif kind == 'palha':
        n = int(L / max(1.5, s * .022)) + 4
        for k in range(-2, n):
            q = a + u * k * L / (n - 4) + rng.normal(0, s * .01, 2)
            ln = depth * rng.uniform(.25, .55); st = rng.uniform(0, depth - ln * .5)
            stroke(cv, q + e * st, q + e * (st + ln), w * rng.uniform(.3, .5), rng, over=0,
                   color=mix(ROOF['palha'], INK, .55), alpha=.5 + .2 * shade, taper=.4)
        for j in range(1, 3):  # amarrações horizontais
            p0 = a + e * depth * j / 3
            stroke(cv, p0 - u * s * .05, p0 + u * (L + s * .05), w * .5, rng, over=0, color=mix(ROOF['palha'], INK, .5), alpha=.35, bow=s * .01)
    cv.restore()
    if shade > 0:
        hatch(cv, clip, np.arctan2(e[1], e[0]) + .25, max(2.2, s * .03), w * .35, rng, alpha=.25 + .3 * shade)


def chimney(cv, base, s, rng, lw, smoky=True):
    base = _v(base); cw, ch = s * .085, s * .22
    front = [base + [-cw, 0], base + [cw, 0], base + [cw, -ch], base + [-cw, -ch]]
    side = [base + [cw, 0], base + [cw + s * .05, -s * .025], base + [cw + s * .05, -ch - s * .025], base + [cw, -ch]]
    fill(cv, side, mix(STONE, SHD, .35), rng, s)
    p = fill(cv, front, STONE, rng, s)
    face_stones(cv, front[0], [2 * cw, 0], [0, -ch], rng, s, lw * .4, density=.8, course=s * .05, clip=p, edge_bias=False)
    cap = [base + [-cw * 1.2, -ch], base + [cw * 1.2 + s * .05, -ch], base + [cw * 1.2 + s * .05, -ch - s * .035], base + [-cw * 1.2, -ch - s * .035]]
    fill(cv, cap, mix(STONE, P['warm'], .2), rng, s, shift=False)
    outline(cv, front, lw * .8, rng); outline(cv, side[1:3], lw * .6, rng, closed=False); outline(cv, cap, lw * .7, rng)
    if smoky:
        smoke(cv, base[0] + s * .02, base[1] - ch - s * .06, s, rng)


# ============================== CASAS ==============================
def house(cv, x, y, s, rng, roof='telha', kind='gable', chimney_=None, smoky=True, timber=False, stone_base=None, **kw):
    """Casa em vista 3/4 desenhada à mão.
    kind: 'gable' (empena de frente), 'long' (cumeeira paralela à frente), 'sobrado' (dois pisos, andar de cima em balanço)."""
    if 'smoke' in kw: smoky = kw['smoke']
    if 'chimney' in kw: chimney_ = kw['chimney']
    lw = max(1.1, s * .022); det = np.clip(s / 110, .45, 1.4)
    stone_base = (rng.random() < .35) if stone_base is None else stone_base
    roofc = ROOF[roof] * (1 + rng.normal(0, .03, 3))
    wallc = mix(PLASTER, P['warm'], rng.uniform(0, .25)) if not timber else mix(PLASTER, C('#f1e3c4'), .5)
    dv = np.array([s * .4, -s * .19])
    lean = rng.normal(0, s * .006)
    if kind == 'gable':
        fw, wh, gh = s * .6, s * .46, s * .36
        A = np.array([x - fw / 2, y]); B = A + [fw, 0]; At = A + [lean, -wh]; Bt = B + [lean, -wh]; apex = (At + Bt) / 2 + [0, -gh]
        ov = np.array([s * .055, s * .03]); fwd = -dv * .07
        eL, eR, ap = At - ov * [1, -1] + fwd, Bt + ov + fwd, apex + fwd + [0, -s * .02]
        cast(cv, [A, B, B + dv], np.array([s * .42, s * .05]))
        # água esquerda (fio iluminado acima da empena)
        fill(cv, [ap, eL, eL + dv, ap + dv], mix(roofc, P['warm'], .35), rng, s, light=.25)
        # parede lateral (sombra)
        side = [B, B + dv, Bt + dv, Bt]
        sp = fill(cv, side, mix(wallc, SHD, .38), rng, s)
        if det > .6: hatch(cv, sp, np.radians(-62), max(2.4, s * .028), lw * .4, rng, alpha=.45)
        win(cv, B + dv * .5 + [0, -wh * .55], s * .07, s * .1, rng, s, lw=lw * .8, shutters=False)
        # água direita (telhado principal, em sombra)
        rp = [ap, eR, eR + dv, ap + dv]
        rpp = fill(cv, rp, mix(roofc, SHD, .22), rng, s)
        roof_tex(cv, rpp, roof, ap, ap + dv, (eR - ap), np.hypot(*(eR - ap)), rng, s, lw, shade=.5)
        # fachada
        front = [A, B, Bt, apex, At]
        fp = fill(cv, front, wallc, rng, s)
        if stone_base:
            face_stones(cv, A, B - A, [0, -wh * .35], rng, s, lw * .4, density=.9, course=s * .06, clip=fp)
        elif det > .5:
            face_stones(cv, A, B - A, At - A, rng, s, lw * .35, density=.35, course=s * .06, clip=fp)
        if timber:
            wt = lw * 1.1
            for t in (0, .5, 1):
                stroke(cv, A + (B - A) * t + [0, -wh * .05], At + (Bt - At) * t, wt, rng, over=0, color=mix(WOOD, INK, .45))
            stroke(cv, At, Bt, wt, rng, over=0, color=mix(WOOD, INK, .45))
            stroke(cv, A + (B - A) * .5 + [0, -wh * .5], At + (Bt - At) * .1, wt * .8, rng, over=0, color=mix(WOOD, INK, .45))
            stroke(cv, At + (Bt - At) * .5, apex, wt * .8, rng, over=0, color=mix(WOOD, INK, .45))
        # sombra do beiral na fachada
        cv.save(); cv.clipPath(fp, doAntiAlias=True)
        band = [ap + [0, s * .02], eL + [0, s * .05], eL + [s * .02, s * .09], ap + [0, s * .09], eR + [-s * .02, s * .09], eR + [0, s * .05]]
        cv.drawPath(path_from(np.array(band), True), paint(SHD, .35, blur=s * .02))
        cv.restore()
        door(cv, A + (B - A) * .62, s * .14, s * .25, rng, s, lw=lw)
        win(cv, At + (Bt - At) * .22 + [0, s * .12], s * .1, s * .12, rng, s, lw=lw)
        win(cv, apex + [0, gh * .55], s * .07, s * .09, rng, s, lw=lw, arch=True, shutters=False)
        # bordas do telhado (beiral com espessura) e contornos
        for e_ in (eL, eR):
            stroke(cv, ap, e_, lw * 1.25, rng)
            stroke(cv, ap + [0, s * .03], e_ + [0, s * .03], lw * .6, rng, over=0, alpha=.8)
        stroke(cv, ap, ap + dv, lw * 1.1, rng); stroke(cv, eR, eR + dv, lw, rng); stroke(cv, eR + dv, ap + dv, lw, rng)
        stroke(cv, eL + dv, ap + dv, lw * .7, rng, alpha=.8)
        stroke(cv, A, B, lw * 1.4, rng); stroke(cv, B, B + dv, lw * 1.4, rng); stroke(cv, B + dv, Bt + dv + [0, s * .03], lw, rng)
        stroke(cv, A, At + [0, s * .04], lw * 1.1, rng); stroke(cv, B, Bt + [0, s * .02], lw * .9, rng)
        chim = ap + dv * .65 + [s * .12, s * .12]
        base_pts = [A, B, B + dv]
    else:
        two = kind == 'sobrado'
        fw = s * (.9 if not two else .8); wh = s * (.4 if not two else .34); rh = s * .32
        A = np.array([x - fw / 2, y]); B = A + [fw, 0]
        jet = s * .05 if two else 0
        At = A + [lean, -wh]; Bt = B + [lean, -wh]
        if two:
            uA, uB = At + [-jet, s * .02], Bt + [jet, s * .02]
            At2, Bt2 = uA + [0, -wh], uB + [0, -wh]
        else:
            uA, uB, At2, Bt2 = A, B, At, Bt
        ridgeL = At2 + dv * .5 + [0, -rh]; ridgeR = Bt2 + dv * .5 + [0, -rh]
        ov = np.array([s * .06, s * .035])
        eL, eR = At2 + [-ov[0], ov[1]], Bt2 + ov
        cast(cv, [A, B, B + dv], np.array([s * .45, s * .05]))
        # parede lateral + empena lateral
        side = [B, B + dv, Bt2 + dv, Bt2] if not two else [B, B + dv, Bt + dv, Bt]
        sp = fill(cv, side, mix(wallc, SHD, .38), rng, s)
        if two:
            sp2 = fill(cv, [uB, uB + dv, Bt2 + dv, Bt2], mix(wallc, SHD, .38), rng, s)
            hatch(cv, sp2, np.radians(-62), max(2.4, s * .028), lw * .4, rng, alpha=.45)
        gab = [Bt2, Bt2 + dv, ridgeR]
        gp = fill(cv, gab, mix(wallc, SHD, .3), rng, s)
        if det > .6:
            hatch(cv, sp, np.radians(-62), max(2.4, s * .028), lw * .4, rng, alpha=.45)
            hatch(cv, gp, np.radians(-62), max(2.4, s * .028), lw * .4, rng, alpha=.35)
        if timber:
            stroke(cv, Bt2 + dv * .5, ridgeR, lw * .9, rng, over=0, color=mix(WOOD, INK, .45))
        # telhado da frente
        rp = [eL, eR, ridgeR + [ov[0] * .7, 0], ridgeL - [ov[0] * .7, 0]]
        if roof == 'palha':
            th_ = s * .06
            lip = [eL + [-s * .02, th_ * .2], eR + [s * .02, th_ * .2], eR + [s * .01, th_ * 1.1], eL + [-s * .01, th_ * 1.1]]
            fill(cv, catmull(np.array(lip), True, 3), mix(roofc, SHD, .45), rng, s, shift=False)
            rp = [eL + [-s * .02, th_ * .2], eR + [s * .02, th_ * .2], rp[2] + [s * .02, -s * .015], rp[3] + [-s * .02, -s * .015]]
            rp = catmull(np.array(rp), True, 4)
            rpp = fill(cv, rp, mix(roofc, P['warm'], .12), rng, s, light=.2)
            roof_tex(cv, rpp, roof, rp[len(rp) * 3 // 4], rp[len(rp) // 2], (eL - rp[len(rp) * 3 // 4]), np.hypot(*(eL - rp[3])), rng, s, lw, shade=.1)
            ink(cv, rp, lw * 1.2, rng, closed=True, taper=(0, 0), var=.3, shade_side=True)
            stroke(cv, eL + [-s * .01, th_ * 1.1], eR + [s * .01, th_ * 1.1], lw * .9, rng)
            rp = [eL, eR, ridgeR + [ov[0] * .7, 0], ridgeL - [ov[0] * .7, 0]]
        else:
            rpp = fill(cv, rp, mix(roofc, P['warm'], .12), rng, s, light=.2)
            roof_tex(cv, rpp, roof, rp[3], rp[2], (eL - rp[3]), np.hypot(*(eL - rp[3])), rng, s, lw, shade=.1)
        # fachada
        fp = fill(cv, [A, B, Bt, At], wallc, rng, s)
        if two:
            fp2 = fill(cv, [uA, uB, Bt2, At2], wallc, rng, s)
            jp = [At, Bt, uB, uA]
            cv.drawPath(path_from(np.array(jp), True), paint(mix(WOOD, INK, .4)))
        if stone_base or two:
            face_stones(cv, A, B - A, At - A, rng, s, lw * .4, density=.9 if stone_base else .5, course=s * .065, clip=fp)
        elif det > .5:
            face_stones(cv, A, B - A, At - A, rng, s, lw * .35, density=.35, course=s * .06, clip=fp)
        if timber or two:
            T0, T1, Tt0, Tt1 = (uA, uB, At2, Bt2) if two else (A, B, At, Bt)
            wt = lw * 1.1; wc = mix(WOOD, INK, .45)
            for t in np.linspace(0, 1, 5):
                stroke(cv, T0 + (T1 - T0) * t, Tt0 + (Tt1 - Tt0) * t, wt, rng, over=0, color=wc)
            for k in range(4):
                if k % 2 == 0:
                    stroke(cv, T0 + (T1 - T0) * (k / 4), Tt0 + (Tt1 - Tt0) * ((k + 1) / 4), wt * .8, rng, over=0, color=wc)
            stroke(cv, Tt0, Tt1, wt, rng, over=0, color=wc); stroke(cv, T0, T1, wt, rng, over=0, color=wc)
        cv.save(); cv.clipPath(fp2 if two else fp, doAntiAlias=True)
        top0, top1 = (At2, Bt2)
        cv.drawPath(path_from(np.array([top0 + [-s, 0], top1 + [s, 0], top1 + [s, s * .07], top0 + [-s, s * .07]]), True), paint(SHD, .35, blur=s * .02))
        cv.restore()
        if two:
            cv.save(); cv.clipPath(fp, doAntiAlias=True)
            cv.drawPath(path_from(np.array([At + [-s, 0], Bt + [s, 0], Bt + [s, s * .06], At + [-s, s * .06]]), True), paint(SHD, .4, blur=s * .015))
            cv.restore()
        dpos = rng.uniform(.38, .6)
        door(cv, A + (B - A) * dpos, s * .13, s * (.24 if not two else .22), rng, s, lw=lw)
        for t in (.17, .83) if not two else (.17, .83):
            if abs(t - dpos) > .15:
                win(cv, A + (B - A) * t + [0, -wh * .55], s * .1, s * .12, rng, s, lw=lw)
        if two:
            for t in (.2, .5, .8):
                win(cv, uA + (uB - uA) * t + [0, -wh * .5], s * .09, s * .11, rng, s, lw=lw)
        if det > .7 and rng.random() < .5:  # trapeira
            dc = ridgeL + (ridgeR - ridgeL) * rng.uniform(.3, .6) + (eL - ridgeL) * .45
            dw = s * .14
            dfront = [dc + [-dw / 2, 0], dc + [dw / 2, 0], dc + [dw / 2, -s * .1], dc + [0, -s * .17], dc + [-dw / 2, -s * .1]]
            fill(cv, dfront, wallc, rng, s)
            win(cv, dc + [0, -s * .06], dw * .45, s * .07, rng, s, lw=lw * .8, shutters=False)
            outline(cv, dfront, lw * .8, rng)
            droof = [dc + [-dw * .65, -s * .08], dc + [0, -s * .19], dc + [dw * .65, -s * .08]]
            ink(cv, droof, lw * 1.2, rng, taper=(.1, .1), var=.2, shade_side=False, smooth=False)
        # contornos
        if roof != 'palha':
            stroke(cv, eL, eR, lw * 1.25, rng)
            stroke(cv, eL + [0, s * .03], eR + [0, s * .03], lw * .55, rng, over=0, alpha=.8)
            stroke(cv, eL, rp[3], lw * 1.1, rng); stroke(cv, rp[3], rp[2], lw * 1.2, rng); stroke(cv, rp[2], eR, lw * 1.1, rng)
        stroke(cv, Bt2 + dv, ridgeR, lw, rng); stroke(cv, B + dv, Bt2 + dv, lw, rng)
        stroke(cv, A, B, lw * 1.4, rng); stroke(cv, B, B + dv, lw * 1.4, rng)
        stroke(cv, A, At, lw * 1.1, rng); stroke(cv, B, Bt, lw * .9, rng)
        if two:
            stroke(cv, uA, At2, lw * 1.1, rng); stroke(cv, uB, Bt2, lw * .9, rng); stroke(cv, uA, uB, lw, rng)
            stroke(cv, At, uA, lw * .8, rng); stroke(cv, Bt, uB, lw * .8, rng)
        chim = ridgeL + (ridgeR - ridgeL) * .78 + (eL - ridgeL) * .12
        base_pts = [A, B, B + dv]
    if chimney_ is None:
        chimney_ = rng.random() < .75
    if chimney_:
        chimney(cv, chim, s, rng, lw, smoky=smoky)
    ground(cv, base_pts, s, rng, tufts=int(2 + det * 2), pebbles=int(1 + det * 2))


# ============================== TORRE REDONDA ==============================
def _arc(cx, y, rx, ry, n=16, a0=0, a1=np.pi):
    t = np.linspace(a0, a1, n)
    return np.stack([cx + np.cos(t) * rx, y + np.sin(t) * ry], 1)


def round_body(cv, x, y, rx, h, rng, s, lw, col=STONE, taper=0., courses=True, slits=2, band=None):
    """corpo cilíndrico (levemente cônico com taper): pedra em fiadas curvas, hachura vertical do lado da sombra."""
    ry = rx * .3; rt = rx * (1 - taper)
    bottom = _arc(x, y, rx, ry, 18)
    topf = _arc(x, y - h, rt, ry, 18)
    body = np.vstack([[(x - rt, y - h)], [(x - rx, y)], bottom[1:-1], [(x + rx, y)], [(x + rt, y - h)], topf[::-1][1:-1]])
    bp = fill(cv, body, col, rng, s, light=.2)
    cv.save(); cv.clipPath(bp, doAntiAlias=True)
    # sombra do lado direito: degradê + hachura vertical cada vez mais densa
    g = skia.GradientShader.MakeLinear([skia.Point(x - rx * .1, 0), skia.Point(x + rx, 0)],
                                       [col4(SHD, 0).toColor(), col4(SHD, .45).toColor()], [0, 1])
    pg = skia.Paint(AntiAlias=True); pg.setShader(g); cv.drawPath(bp, pg)
    for t in np.linspace(.25, .98, 9):
        xx = x + rx * t
        if rng.random() < .85:
            stroke(cv, (xx, y + ry * np.sqrt(max(0, 1 - t * t))), (xx - rx * taper * t, y - h), lw * .4, rng, over=0, alpha=.35 + .3 * t, bow=lw * .3)
    if courses:
        hr = max(3., s * .075); n = int(h / hr)
        for j in range(1, n):
            yy = y - j * hr; f = 1 - taper * (j * hr / h)
            arc = _arc(x, yy, rx * f, ry * f, 14)
            # fiada: só nas bordas e na base, some no meio iluminado
            keep = (np.abs(arc[:, 0] - x) > rx * f * rng.uniform(.25, .55)) | (j < 3)
            for sg in np.split(arc, np.where(~keep)[0]):
                if len(sg) > 2:
                    ink(cv, sg, lw * .38, rng, taper=(.2, .2), var=.3, shade_side=False, alpha=.55)
            # juntas verticais
            for t in rng.uniform(-1, 1, 3):
                if abs(t) < .35 and j > 2: continue
                px = x + t * rx * f; py = yy + np.sqrt(max(0, 1 - t * t)) * ry * f
                stroke(cv, (px, py), (px, py - hr), lw * .35, rng, over=0, alpha=.5)
    if band is not None:
        yb = y - h * band
        cv.drawPath(path_from(np.vstack([_arc(x, yb, rx * 1.02, ry, 14), _arc(x, yb - s * .05, rx * 1.02, ry, 14)[::-1]]), True), paint(mix(col, SHD, .2), .5))
    cv.restore()
    for k_ in range(slits):
        sy = y - h * (.3 + .38 * k_); sx = x - rx * .2
        win(cv, (sx, sy), max(2., rx * .14), max(4., rx * .38), rng, s, lit=(rng.random() < .3), arch=True, shutters=False, lw=lw * .8)
    ink(cv, bottom, lw * 1.4, rng, taper=(.05, .05), var=.3, shade_side=False)
    stroke(cv, (x - rx, y), (x - rt, y - h), lw * 1.1, rng); stroke(cv, (x + rx, y), (x + rt, y - h), lw * 1.4, rng)
    return rt, ry


def cone_roof(cv, x, ytop, rt, rng, s, lw, roof='ardósia', hgt=None, ov=1.18):
    rx = rt * ov; ry = rx * .3; hgt = hgt or rx * 2.2
    apex = np.array([x + rng.normal(0, rx * .03), ytop - hgt])
    base = _arc(x, ytop + ry * .2, rx, ry, 18)
    pts = np.vstack([[apex], base])
    col = ROOF[roof] * (1 + rng.normal(0, .03, 3))
    p = fill(cv, pts, col, rng, s, light=.25)
    cv.save(); cv.clipPath(p, doAntiAlias=True)
    g = skia.GradientShader.MakeLinear([skia.Point(x - rx * .2, 0), skia.Point(x + rx, 0)], [col4(SHD, 0).toColor(), col4(SHD, .5).toColor()], [0, 1])
    pg = skia.Paint(AntiAlias=True); pg.setShader(g); cv.drawPath(p, pg)
    for t in np.linspace(.1, .95, 8):  # hachura radial do lado da sombra
        q = base[int(len(base) * (1 - t) * .5)] if False else np.array([x + rx * t, ytop + ry * .2 + ry * np.sqrt(max(0, 1 - t * t))])
        stroke(cv, apex + (q - apex) * .15, q, lw * .4, rng, over=0, alpha=.25 + .35 * t)
    for f in np.linspace(.25, .9, 4):  # fiadas de telha
        arc = apex + (base - apex) * f
        ink(cv, arc, lw * .4, rng, taper=(.1, .1), var=.3, shade_side=False, alpha=.45)
    cv.restore()
    ink(cv, base, lw * 1.2, rng, taper=(.05, .05), var=.25, shade_side=False)
    stroke(cv, base[0], apex, lw * 1.2, rng); stroke(cv, base[-1], apex, lw * 1.4, rng)
    cv.drawCircle(*apex, lw * .9, paint(INK))
    return apex


def crown(cv, x, ytop, rt, rng, s, lw, col=STONE):
    """coroa com ameias sobre mísulas."""
    rx = rt * 1.12; ry = rx * .3; hb = s * .06
    # mísulas
    for t in np.linspace(-.9, .9, 7):
        px = x + t * rt; py = ytop + np.sqrt(1 - t * t) * rt * .3
        stroke(cv, (px, py + s * .03), (px, py - hb * .2), lw * .5, rng, over=0, alpha=.7)
    band = np.vstack([_arc(x, ytop, rx, ry, 18), _arc(x, ytop - hb, rx, ry, 18)[::-1]])
    bp = fill(cv, band, col, rng, s)
    cv.save(); cv.clipPath(bp, doAntiAlias=True)
    cv.drawRect(skia.Rect(x + rx * .3, ytop - s, x + rx * 1.2, ytop + s), paint(SHD, .3)); cv.restore()
    ink(cv, _arc(x, ytop, rx, ry, 18), lw, rng, taper=(.05, .05), var=.3, shade_side=False)
    # interior da coroa (vazio escuro) e merlões
    cv.drawPath(path_from(np.vstack([_arc(x, ytop - hb, rx, ry, 18, np.pi, 2 * np.pi), _arc(x, ytop - hb, rx, ry, 18)]), True), paint(mix(col, SHD, .5)))
    for t in np.linspace(-.85, .85, 6):
        px = x + t * rx; py = ytop - hb + np.sqrt(1 - t * t) * ry
        mw = rx * .14; mh = s * .07
        q = [(px - mw, py), (px + mw, py), (px + mw, py - mh), (px - mw, py - mh)]
        fill(cv, q, mix(col, SHD, .35 if t > .2 else 0), rng, s, shift=False)
        outline(cv, q, lw * .6, rng, over=lw * .4)
    stroke(cv, (x - rx, ytop), (x - rx, ytop - hb), lw, rng); stroke(cv, (x + rx, ytop), (x + rx, ytop - hb), lw * 1.2, rng)


def tower(cv, x, y, s, rng, roof='ardósia', crenel=False, banner=True, hgt=1.):
    lw = max(1.1, s * .02); rx = s * .22; h = s * 1.05 * hgt
    cast(cv, [(x - rx, y), (x + rx, y)], np.array([s * .55, s * .08]), a=.3)
    rt, ry = round_body(cv, x, y, rx, h, rng, s, lw, taper=.06, slits=2 if h > s * .6 else 1)
    if crenel:
        crown(cv, x, y - h, rt, rng, s, lw)
        top = np.array([x, y - h - s * .1])
    else:
        top = cone_roof(cv, x, y - h, rt, rng, s, lw, roof=roof)
    if banner:
        pole = top + [0, -s * .3]
        stroke(cv, top, pole, lw * .7, rng, over=0)
        flag(cv, pole, s, rng, w=lw * .6)
    ground(cv, [(x - rx, y), (x, y + ry), (x + rx, y)], s, rng, tufts=2, pebbles=2)


# ============================== MURALHAS E CASTELO ==============================
def wall_face(cv, A, B, h, rng, s, lw, shaded=False, merlons=True, col=STONE, top_depth=None):
    """muralha plana de A a B (pontos da base), altura h, com adarve e ameias."""
    A, B = _v(A), _v(B)
    At, Bt = A + [0, -h], B + [0, -h]
    td = np.array([s * .07, -s * .035]) if top_depth is None else top_depth
    # adarve (topo, visto de cima)
    fill(cv, [At, Bt, Bt + td, At + td], mix(col, P['warm'], .1), rng, s, shift=False)
    face = [A, B, Bt, At]
    c = mix(col, SHD, .35) if shaded else col
    fp = fill(cv, face, c, rng, s, light=.1)
    face_stones(cv, A, B - A, [0, -h], rng, s, lw * .38, density=.75, course=s * .07, clip=fp, tone=c)
    if shaded:
        hatch(cv, fp, np.radians(-62), max(2.4, s * .03), lw * .4, rng, alpha=.4)
    if merlons:
        L = np.hypot(*(B - A)); u = (B - A) / L
        mw = max(3, s * .065); k = 0; t = mw * .5
        while t + mw < L:
            p0 = A + u * t + [0, -h]
            q = [p0, p0 + u * mw, p0 + u * mw + [0, -s * .065], p0 + [0, -s * .065]]
            top = [q[3], q[2], q[2] + td * .6, q[3] + td * .6]
            fill(cv, top, mix(col, P['warm'], .15), rng, s, shift=False)
            fill(cv, q, c, rng, s, shift=False)
            outline(cv, q, lw * .6, rng, over=lw * .3)
            stroke(cv, q[2], q[2] + td * .6, lw * .5, rng, over=0)
            t += mw * 1.8; k += 1
    stroke(cv, A, B, lw * 1.3, rng); stroke(cv, At, Bt, lw, rng); stroke(cv, At, At + td, lw * .6, rng, over=0)
    stroke(cv, A, At, lw, rng); stroke(cv, B, Bt, lw * 1.1, rng)
    return fp


def mound(cv, x, y, w, h, rng, s):
    """morro rochoso que serve de base (castelo, farol)."""
    from relief import rock
    pts = catmull(np.array([(x - w * .55, y + h * .1), (x - w * .4, y - h * .4), (x - w * .1, y - h * .6), (x + w * .25, y - h * .55),
                            (x + w * .5, y - h * .25), (x + w * .6, y + h * .1)]), False, 6)
    pts = pts + np.c_[np.zeros(len(pts)), rng.normal(0, h * .03, len(pts))]
    p = path_from(np.vstack([pts, [(x, y + h * .25)]]), True)
    cv.save(); cv.translate(s * .12, s * .04); cv.drawPath(p, paint(mix(SHD, INK, .3), .3, blur=s * .05)); cv.restore()
    wash(cv, p, mix(P['meadow'], P['rock'], .45), rng, light=.25, bloom=False)
    cv.save(); cv.clipPath(p, doAntiAlias=True)
    hatch(cv, p, np.radians(-60), max(3, s * .035), max(.6, s * .006), rng, alpha=.35, fade=np.array([-1., 0]))
    cv.restore()
    ink(cv, pts, max(1.2, s * .014), rng, taper=(.1, .1))
    for _ in range(5):
        t = rng.uniform(.15, .85); q = pts[int(t * (len(pts) - 1))]
        rock(cv, q[0] + rng.normal(0, w * .05), q[1] + h * rng.uniform(.15, .4), s * rng.uniform(.03, .05), rng)
    return pts


def castle(cv, x, y, s, rng, mound_=True):
    """castelo: pátio em 3/4 com torres redondas nos cantos, torre de menagem e portão com torres gêmeas."""
    lw = max(1.2, s * .016)
    W_ = s * 1.3; D = np.array([s * .55, -s * .32])
    if mound_:
        mound(cv, x + s * .2, y + s * .12, s * 2.0, s * .45, rng, s)
    FL, FR = np.array([x - W_ / 2, y]), np.array([x + W_ / 2, y])
    BL, BR = FL + D, FR + D
    cast(cv, [FL, FR, BR], np.array([s * .5, s * .07]), a=.28)
    wh = s * .32; th = s * .55; rx = s * .13
    # fundo: torres de trás e muralha do fundo
    tower_part(cv, BL[0], BL[1], rx * .9, th * .95, rng, s * .9, lw, roof='ardósia', cone=True)
    wall_face(cv, BL, BR, wh * 1.05, rng, s, lw, merlons=True)
    tower_part(cv, BR[0], BR[1], rx * .9, th * .95, rng, s * .9, lw, roof='ardósia', cone=False)
    # torre de menagem (caixa 3/4)
    kx, ky = x + s * .3, y - s * .1 + D[1] * .55
    kw, kh, kd = s * .42, s * .95, np.array([s * .2, -s * .1])
    KA, KB = np.array([kx - kw / 2, ky]), np.array([kx + kw / 2, ky])
    side = [KB, KB + kd, KB + kd + [0, -kh], KB + [0, -kh]]
    sp = fill(cv, side, mix(STONE, SHD, .4), rng, s)
    face_stones(cv, KB, kd, [0, -kh], rng, s, lw * .38, density=.6, course=s * .07, clip=sp)
    hatch(cv, sp, np.radians(-62), max(2.4, s * .03), lw * .4, rng, alpha=.45)
    fr = [KA, KB, KB + [0, -kh], KA + [0, -kh]]
    fp = fill(cv, fr, STONE, rng, s)
    face_stones(cv, KA, KB - KA, [0, -kh], rng, s, lw * .38, density=.7, course=s * .07, clip=fp)
    for t, hh in ((.3, .55), (.7, .55), (.5, .78)):
        win(cv, KA + (KB - KA) * t + [0, -kh * hh], s * .05, s * .11, rng, s, arch=True, shutters=False, lw=lw * .8)
    # topo da menagem com ameias
    top = [KA + [0, -kh], KB + [0, -kh], KB + kd + [0, -kh], KA + kd + [0, -kh]]
    fill(cv, top, mix(STONE, SHD, .5), rng, s, shift=False)
    for i_, (a, b) in enumerate([(top[0], top[1]), (top[1], top[2])]):
        L = np.hypot(*(b - a)); u = (b - a) / L; mw = s * .05; t = mw * .4
        while t + mw <= L:
            p0 = a + u * t
            q = [p0, p0 + u * mw, p0 + u * mw + [0, -s * .06], p0 + [0, -s * .06]]
            fill(cv, q, mix(STONE, SHD, .35 * i_), rng, s, shift=False); outline(cv, q, lw * .55, rng, over=lw * .3)
            t += mw * 1.8
    outline(cv, fr, lw * 1.1, rng); stroke(cv, KB + kd, KB + kd + [0, -kh], lw * 1.2, rng); stroke(cv, KB + [0, -kh], KB + kd + [0, -kh], lw, rng)
    pole = (top[0] + top[2]) / 2 + [0, -s * .06]
    stroke(cv, pole, pole + [0, -s * .38], lw * .8, rng, over=0)
    flag(cv, pole + [0, -s * .38], s * 1.1, rng, w=lw * .7)
    # muralha lateral direita (recuando, em sombra)
    wall_face(cv, FR, BR, wh, rng, s, lw, shaded=True, merlons=True, top_depth=np.array([-s * .07, -s * .02]))
    # muralha da frente com portão
    fp = wall_face(cv, FL, FR, wh, rng, s, lw, merlons=True)
    g0 = np.array([x, y])
    gate = np.vstack([[(x - s * .08, y)], _arc(x, y - wh * .55, s * .08, s * .08, 9, np.pi, 2 * np.pi), [(x + s * .08, y)]])
    gp = fill(cv, gate, mix(INK, P['shd'], .3), rng, s, shift=False)
    cv.save(); cv.clipPath(gp, doAntiAlias=True)
    for t in np.linspace(-.06, .06, 4):
        stroke(cv, (x + s * t, y), (x + s * t, y - wh), lw * .5, rng, over=0, color=mix(P['rock'], P['warm'], .2), alpha=.8)
    for t in np.linspace(.1, .6, 4):
        stroke(cv, (x - s * .1, y - wh * t), (x + s * .1, y - wh * t), lw * .5, rng, over=0, color=mix(P['rock'], P['warm'], .2), alpha=.8)
    cv.restore()
    ink(cv, gate, lw, rng, taper=(0, 0), var=.2, shade_side=False, smooth=False)
    # torres gêmeas do portão e torres da frente
    tower_part(cv, x - s * .17, y + s * .01, rx * .62, wh * 1.35, rng, s * .7, lw, roof='telha', cone=True)
    tower_part(cv, x + s * .17, y + s * .01, rx * .62, wh * 1.35, rng, s * .7, lw, roof='telha', cone=True)
    tower_part(cv, FL[0], FL[1] + s * .02, rx, th, rng, s, lw, roof='ardósia', cone=True, flag_=True)
    tower_part(cv, FR[0], FR[1] + s * .02, rx, th * 1.1, rng, s, lw, roof='ardósia', cone=False)
    ground(cv, [FL, g0 + [0, s * .02], FR], s, rng, tufts=4, pebbles=3)


def tower_part(cv, x, y, rx, h, rng, s, lw, roof='ardósia', cone=True, flag_=False):
    rt, ry = round_body(cv, x, y, rx, h, rng, s, lw, taper=.05, slits=1 if h < s * .5 else 2)
    if cone:
        ap = cone_roof(cv, x, y - h, rt, rng, s, lw, roof=roof, hgt=rt * 2.6)
        if flag_:
            stroke(cv, ap, ap + [0, -s * .25], lw * .7, rng, over=0); flag(cv, ap + [0, -s * .25], s * .8, rng, w=lw * .6)
    else:
        crown(cv, x, y - h, rt, rng, s, lw)


# ============================== MOINHO ==============================
def windmill(cv, x, y, s, rng, angle=None):
    lw = max(1.1, s * .02)
    angle = rng.uniform(10, 35) if angle is None else angle
    rx = s * .2; h = s * .72
    cast(cv, [(x - rx, y), (x + rx, y)], np.array([s * .5, s * .07]))
    rt, ry = round_body(cv, x, y, rx, h, rng, s, lw, col=mix(PLASTER, STONE, .4), taper=.32, courses=True, slits=1)
    door(cv, (x - rx * .15, y + ry * .9), s * .1, s * .17, rng, s, lw=lw)
    # chapéu de palha
    capb = _arc(x, y - h, rt * 1.25, rt * .35, 16)
    cap = np.vstack([capb, catmull(np.array([(x + rt * 1.25, y - h), (x + rt * .8, y - h - s * .14), (x, y - h - s * .2), (x - rt * .8, y - h - s * .14), (x - rt * 1.25, y - h)]), False, 5)])
    cp = fill(cv, cap, ROOF['palha'], rng, s, light=.25)
    roof_tex(cv, cp, 'palha', (x - rt * 1.3, y - h - s * .2), (x + rt * 1.3, y - h - s * .2), (0, 1), s * .25, rng, s, lw, shade=.3)
    ink(cv, cap, lw * 1.1, rng, closed=True, taper=(0, 0), var=.25, shade_side=False)
    # velas: armação em treliça, duas com lona
    hub = np.array([x - rt * .15, y - h - s * .04])
    for k in range(4):
        a = np.radians(angle + k * 90); d = np.array([np.cos(a), np.sin(a)]); n = np.array([-d[1], d[0]])
        p0 = hub + d * s * .06; p1 = hub + d * s * .62
        stroke(cv, hub, p1, lw * 1.1, rng, over=0, color=mix(WOOD, INK, .3))
        frame = [p0 + n * s * .015, p1 + n * s * .015, p1 + n * s * .13, p0 + d * s * .1 + n * s * .13]
        if k % 2 == 0:
            cloth = np.array(frame) + rng.normal(0, s * .004, (4, 2))
            cp_ = path_from(catmull(cloth, True, 3), True)
            cv.drawPath(cp_, paint(mix(PLASTER, P['warm'], .3), .95))
            cv.save(); cv.clipPath(cp_, doAntiAlias=True)
            stroke(cv, p0 + n * s * .07, p1 + n * s * .08, lw * .4, rng, over=0, alpha=.4)
            cv.restore()
        for t in np.linspace(.15, 1, 6):
            q = p0 + (p1 - p0) * t
            stroke(cv, q + n * s * .015, q + n * s * .13, lw * .45, rng, over=0, alpha=.85)
        stroke(cv, frame[1], frame[2], lw * .6, rng, over=0); stroke(cv, frame[3], frame[2], lw * .7, rng, over=0)
    cv.drawCircle(*hub, s * .03, paint(mix(WOOD, INK, .3))); cv.drawCircle(*hub, s * .03, paint(INK, 1, stroke=lw * .7))
    ground(cv, [(x - rx, y), (x, y + ry), (x + rx, y)], s, rng, tufts=3, pebbles=2)


# ============================== TEMPLO ==============================
def temple(cv, x, y, s, rng):
    lw = max(1.1, s * .016)
    w = s * 1.05; dv = np.array([s * .28, -s * .14])
    cast(cv, [(x - w / 2, y), (x + w / 2, y), (x + w / 2 + dv[0], y + dv[1])], np.array([s * .5, s * .06]))
    # degraus
    for k in range(3):
        sy = y - k * s * .04; inset = k * s * .035
        a, b = np.array([x - w / 2 - s * .08 + inset, sy]), np.array([x + w / 2 + s * .08 - inset, sy])
        top = [a + [0, -s * .04], b + [0, -s * .04], b + dv + [0, -s * .04], a + dv + [0, -s * .04]]
        fill(cv, top, mix(STONE, P['warm'], .2), rng, s, shift=False)
        fr = [a, b, b + [0, -s * .04], a + [0, -s * .04]]
        fill(cv, fr, mix(STONE, SHD, .15), rng, s, shift=False)
        sd = [b, b + dv, b + dv + [0, -s * .04], b + [0, -s * .04]]
        fill(cv, sd, mix(STONE, SHD, .4), rng, s, shift=False)
        outline(cv, fr, lw * .7, rng); stroke(cv, b + [0, -s * .04], b + dv + [0, -s * .04], lw * .6, rng)
    yb = y - s * .12; ch = s * .58
    # cela interna escura com hachura cruzada
    cp = fill(cv, [(x - w / 2, yb), (x + w / 2, yb), (x + w / 2, yb - ch), (x - w / 2, yb - ch)], mix(INK, P['shd'], .45), rng, s, shift=False)
    hatch(cv, cp, np.radians(-60), max(2.2, s * .025), lw * .4, rng, alpha=.45)
    hatch(cv, cp, np.radians(30), max(2.6, s * .03), lw * .4, rng, alpha=.3)
    door(cv, (x, yb), s * .16, s * .3, rng, s, lw=lw)
    cv.drawCircle(x, yb - s * .22, s * .05, paint(GLOW, .35, blur=s * .04))
    # lateral (colunata em sombra recuando)
    for k in range(4):
        t = (k + .5) / 4
        cx = x + w / 2 - s * .04 + dv[0] * t; cyb = yb + dv[1] * t
        col_ = [(cx - s * .025, cyb), (cx + s * .025, cyb), (cx + s * .025, cyb - ch), (cx - s * .025, cyb - ch)]
        fill(cv, col_, mix(STONE, SHD, .45), rng, s, shift=False); outline(cv, col_, lw * .5, rng, over=0)
    # colunas da frente
    nc = 6
    for k in range(nc):
        cx = x - w / 2 + s * .06 + (w - s * .12) * k / (nc - 1)
        r = s * .042
        col_ = [(cx - r, yb), (cx + r, yb), (cx + r * .9, yb - ch), (cx - r * .9, yb - ch)]
        cp_ = fill(cv, col_, mix(STONE, P['warm'], .15), rng, s, light=.2)
        cv.save(); cv.clipPath(cp_, doAntiAlias=True)
        cv.drawRect(skia.Rect(cx + r * .15, yb - ch, cx + r, yb), paint(SHD, .35))
        for f in (-.45, 0, .45):
            stroke(cv, (cx + r * f, yb - s * .02), (cx + r * f * .9, yb - ch + s * .02), lw * .3, rng, over=0, alpha=.45)
        cv.restore()
        outline(cv, col_, lw * .7, rng, over=lw * .3)
        for yy, ww in ((yb - ch, r * 1.4), (yb, r * 1.3)):  # capitel e base
            q = [(cx - ww, yy), (cx + ww, yy), (cx + ww, yy + (-s * .025 if yy < yb else -s * .02)), (cx - ww, yy + (-s * .025 if yy < yb else -s * .02))]
            fill(cv, q, mix(STONE, P['warm'], .2), rng, s, shift=False); outline(cv, q, lw * .55, rng, over=0)
    # entablamento
    ey = yb - ch - s * .02
    ent = [(x - w / 2 - s * .03, ey), (x + w / 2 + s * .03, ey), (x + w / 2 + s * .03, ey - s * .09), (x - w / 2 - s * .03, ey - s * .09)]
    fill(cv, ent, STONE, rng, s)
    for t in np.linspace(.05, .95, 14):
        px = ent[0][0] + (ent[1][0] - ent[0][0]) * t
        stroke(cv, (px, ey - s * .05), (px, ey - s * .085), lw * .4, rng, over=0, alpha=.6)
    stroke(cv, (ent[0][0], ey - s * .045), (ent[1][0], ey - s * .045), lw * .5, rng, over=0)
    es = [ent[1], np.array(ent[1]) + dv, np.array(ent[2]) + dv, ent[2]]
    fill(cv, es, mix(STONE, SHD, .4), rng, s); outline(cv, es[1:3], lw * .7, rng, closed=False)
    outline(cv, ent, lw, rng)
    # frontão + água do telhado recuando
    py = ey - s * .09
    ap = np.array([x, py - s * .3])
    L0, R0 = np.array([x - w / 2 - s * .05, py]), np.array([x + w / 2 + s * .05, py])
    rp = [ap, R0, R0 + dv, ap + dv]
    rpp = fill(cv, rp, mix(ROOF['telha'], SHD, .2), rng, s)
    roof_tex(cv, rpp, 'telha', ap, ap + dv, R0 - ap, np.hypot(*(R0 - ap)), rng, s, lw, shade=.5)
    ped = [L0, R0, ap]
    fill(cv, ped, STONE, rng, s)
    inner = [L0 + [s * .08, -s * .025], R0 + [-s * .08, -s * .025], ap + [0, s * .05]]
    fill(cv, inner, mix(STONE, SHD, .2), rng, s, shift=False)
    cv.drawCircle(x, py - s * .1, s * .05, paint(GLOW, .9)); cv.drawCircle(x, py - s * .1, s * .05, paint(INK, 1, stroke=lw * .6))
    for k in range(8):
        a = k * np.pi / 4
        stroke(cv, (x + np.cos(a) * s * .065, py - s * .1 + np.sin(a) * s * .065), (x + np.cos(a) * s * .09, py - s * .1 + np.sin(a) * s * .09), lw * .45, rng, over=0)
    outline(cv, inner, lw * .5, rng, over=0)
    stroke(cv, L0, ap, lw * 1.3, rng); stroke(cv, ap, R0, lw * 1.3, rng); stroke(cv, L0, R0, lw, rng)
    stroke(cv, ap, ap + dv, lw * 1.1, rng); stroke(cv, R0, R0 + dv, lw, rng); stroke(cv, R0 + dv, ap + dv, lw, rng)
    ground(cv, [(x - w / 2 - s * .08, y), (x + w / 2 + s * .08, y)], s, rng, tufts=4, pebbles=2)


# ============================== RUÍNA ==============================
def ruin(cv, x, y, s, rng):
    lw = max(1.1, s * .02)
    cast(cv, [(x - s * .55, y), (x + s * .5, y)], np.array([s * .4, s * .05]), a=.22)
    pieces = [(-s * .55, s * .26, s * .45), (-s * .2, s * .42, s * .9), (s * .3, s * .2, s * .32)]
    for ox, ww, hh in pieces:
        x0 = x + ox
        tops = [(x0, y - hh * rng.uniform(.6, .8))]
        for k in range(1, 6):
            tops.append((x0 + ww * k / 6, y - hh * rng.uniform(.45, 1.)))
        tops.append((x0 + ww, y - hh * rng.uniform(.3, .6)))
        # recorte em degraus (pedras caídas deixam bordas quadradas)
        jag = [tops[0]]
        for a, b in zip(tops[:-1], tops[1:]):
            jag += [(b[0], a[1]), b]
        face = [(x0, y)] + jag + [(x0 + ww, y)]
        fp = fill(cv, face, STONE, rng, s)
        face_stones(cv, (x0, y), (ww, 0), (0, -hh), rng, s, lw * .4, density=.95, course=s * .075, clip=fp, edge_bias=True)
        cv.save(); cv.clipPath(fp, doAntiAlias=True)
        cv.drawRect(skia.Rect(x0 + ww * .72, y - hh * 1.1, x0 + ww, y), paint(SHD, .3)); cv.restore()
        cv.save(); cv.clipPath(fp, doAntiAlias=True)
        hatch(cv, path_from(np.array([(x0 + ww * .72, y), (x0 + ww * .72, y - hh * 1.1), (x0 + ww, y - hh * 1.1), (x0 + ww, y)]), True),
              np.radians(-62), max(2.4, s * .022), lw * .35, rng, alpha=.4)
        cv.restore()
        if ww > s * .3:
            arch = np.vstack([[(x0 + ww * .3, y - hh * .12)], _arc(x0 + ww * .5, y - hh * .42, ww * .2, ww * .22, 9, np.pi, 2 * np.pi), [(x0 + ww * .7, y - hh * .12)]])
            ap_ = fill(cv, arch, mix(INK, P['shd'], .45), rng, s, shift=False)
            hatch(cv, ap_, np.radians(-60), max(2., s * .025), lw * .4, rng, alpha=.4)
            ink(cv, arch, lw * .8, rng, taper=(0, 0), var=.2, shade_side=False, smooth=False)
            for t in np.linspace(np.pi, 2 * np.pi, 6):  # aduelas
                c = np.array([x0 + ww * .5, y - hh * .42])
                stroke(cv, c + np.array([np.cos(t), np.sin(t)]) * ww * .2, c + np.array([np.cos(t), np.sin(t)]) * ww * .29, lw * .5, rng, over=0)
        for a_, b_ in zip(face[:-1], face[1:-1]):
            stroke(cv, a_, b_, lw * .75, rng, over=lw * .6)
        stroke(cv, (x0 + ww, y), jag[-1], lw * 1.1, rng); stroke(cv, (x0, y), (x0 + ww, y), lw * 1.3, rng)
        # hera escorrendo
        for _ in range(int(rng.integers(1, 3))):
            hx = x0 + ww * rng.uniform(.1, .9); hy = y - hh * rng.uniform(.4, .8)
            vine = np.array([(hx + np.sin(k * .9) * s * .02, hy + k * s * .035) for k in range(8)])
            ink(cv, vine, lw * .35, rng, color=mix(P['fdk'], INK, .3), alpha=.8, taper=(.1, .6), shade_side=False)
            for k in range(14):
                c = vine[min(7, k // 2)] + rng.normal(0, s * .02, 2); a = rng.uniform(0, 2 * np.pi); r = s * rng.uniform(.012, .02)
                leaf = np.array([c, c + [np.cos(a) * r * 2, np.sin(a) * r * 2]])
                d = leaf[1] - leaf[0]; nn = np.array([-d[1], d[0]]) * .35
                lp = np.array([leaf[0], (leaf[0] + leaf[1]) / 2 + nn, leaf[1], (leaf[0] + leaf[1]) / 2 - nn])
                cv.drawPath(path_from(catmull(lp, True, 3), True), paint(mix(P['fmd'], P['meadow'], rng.uniform(0, .5))))
                ink(cv, catmull(lp, True, 3), max(.5, lw * .25), rng, closed=True, taper=(0, 0), var=.2, shade_side=False, alpha=.7)
    from relief import rock
    for _ in range(6):
        rock(cv, x + rng.uniform(-s * .6, s * .6), y + rng.uniform(s * .01, s * .07), s * rng.uniform(.03, .055), rng, color=STONE)
    ground(cv, [(x - s * .55, y), (x + s * .55, y)], s, rng, tufts=5, pebbles=3)


# ============================== MINA ==============================
def mine(cv, x, y, s, rng):
    lw = max(1.1, s * .02)
    from relief import rock
    sl = catmull(np.array([(x - s * .85, y + s * .02), (x - s * .55, y - s * .38), (x - s * .15, y - s * .62), (x + s * .3, y - s * .58),
                           (x + s * .62, y - s * .3), (x + s * .9, y + s * .02)]), False, 7)
    sl[:, 1] += rng.normal(0, s * .015, len(sl))
    hp = path_from(np.vstack([sl, [(x, y + s * .08)]]), True)
    cv.save(); cv.translate(s * .1, s * .03); cv.drawPath(hp, paint(mix(SHD, INK, .3), .28, blur=s * .05)); cv.restore()
    wash(cv, hp, mix(P['rock'], P['dry'], .35), rng, light=.25, bloom=False)
    hatch(cv, hp, np.radians(-58), max(2.6, s * .032), lw * .4, rng, alpha=.4, fade=np.array([-1., 0]))
    ink(cv, sl, lw * 1.3, rng, taper=(.1, .1))
    from veg import bush as _bush, pine as _pine
    from relief import rock as _rock
    for t in sorted(rng.uniform(.08, .92, 11)):
        q = sl[int(t * (len(sl) - 1))] + [0, s * rng.uniform(.03, .1)]
        if abs(q[0] - x) < s * .28: continue
        r_ = rng.random()
        if r_ < .4: _pine(cv, q[0], q[1] + s * .04, s * rng.uniform(.17, .24), rng, shadow=False)
        elif r_ < .7: _bush(cv, q[0], q[1], s * .04, rng)
        else: _rock(cv, q[0], q[1] + s * .03, s * rng.uniform(.035, .05), rng)
    for k in range(4):  # estratos
        t0 = rng.uniform(.15, .6)
        a = sl[int(t0 * len(sl))] + [0, s * rng.uniform(.06, .15)]
        stroke(cv, a, a + [s * rng.uniform(.15, .3), s * .05], lw * .5, rng, over=0, alpha=.6)
    # boca do túnel
    mw, mh = s * .2, s * .32
    hole = np.vstack([[(x - mw, y)], _arc(x, y - mh + mw * .6, mw, mw * .7, 11, np.pi, 2 * np.pi), [(x + mw, y)]])
    hp2 = fill(cv, hole, mix(INK, P['shd'], .2), rng, s, shift=False)
    hatch(cv, hp2, np.radians(-60), max(2., s * .02), lw * .4, rng, alpha=.5, color=mix(P['shd'], P['paper'], .2))
    # escoras
    wc = mix(WOOD, P['warm'], .1)
    for post in ([(x - mw * 1.05, y), (x - mw * 1.0, y - mh * .95)], [(x + mw * 1.05, y), (x + mw, y - mh * .95)]):
        ink(cv, post, s * .055, rng, color=wc, taper=(0, 0), var=.15, shade_side=False)
        outline(cv, [np.array(post[0]) + [-s * .028, 0], np.array(post[1]) + [-s * .028, 0]], lw * .6, rng, closed=False)
        outline(cv, [np.array(post[0]) + [s * .028, 0], np.array(post[1]) + [s * .028, 0]], lw * .6, rng, closed=False)
    beam = [(x - mw * 1.35, y - mh * .95), (x + mw * 1.35, y - mh * .98)]
    ink(cv, beam, s * .06, rng, color=wc, taper=(0, 0), var=.15, shade_side=False)
    stroke(cv, np.array(beam[0]) + [0, -s * .03], np.array(beam[1]) + [0, -s * .03], lw * .6, rng, over=0)
    stroke(cv, np.array(beam[0]) + [0, s * .03], np.array(beam[1]) + [0, s * .03], lw * .7, rng, over=0)
    cv.drawCircle(x + mw * .6, y - mh * .75, s * .03, paint(GLOW, .7, blur=s * .02))  # lampião
    # trilhos com dormentes saindo da boca
    for k in range(6):
        q = np.array([x - s * .02, y + s * .02]) + np.array([-s * .09, s * .045]) * k
        stroke(cv, q + [-s * .07, 0], q + [s * .07, 0], lw * .8, rng, over=0, color=mix(WOOD, INK, .2))
    for o in (-s * .045, s * .045):
        stroke(cv, (x + o, y + s * .01), (x + o - s * .5, y + s * .27), lw * .6, rng, over=0)
    # carrinho
    cx, cy = x - s * .38, y + s * .2
    cart = [(cx - s * .1, cy), (cx + s * .1, cy), (cx + s * .13, cy - s * .1), (cx - s * .13, cy - s * .1)]
    fill(cv, cart, mix(WOOD, INK, .1), rng, s); planks(cv, cart[0], [s * .2, 0], [0, -s * .1], rng, lw * .4, 3, knots=False)
    for k in range(4):
        rock(cv, cx + rng.uniform(-s * .08, s * .08), cy - s * .1, s * .025, rng, color=P['rockd'])
    outline(cv, cart, lw * .8, rng)
    for wx in (-.06, .06):
        cv.drawCircle(cx + s * wx, cy + s * .015, s * .025, paint(INK)); cv.drawCircle(cx + s * wx, cy + s * .015, s * .01, paint(P['rock']))
    # monte de entulho
    for k in range(10):
        t = rng.uniform(-1, 1)
        rock(cv, x + s * (.42 + t * .2), y + s * (.03 + abs(t) * .04) - s * .08 * (1 - abs(t)), s * rng.uniform(.03, .055), rng, color=P['rockd'])
    ground(cv, [(x - s * .8, y), (x + s * .8, y)], s, rng, tufts=4, pebbles=2)


# ============================== FAROL E POÇO ==============================
def lighthouse(cv, x, y, s, rng, night=True):
    lw = max(1.1, s * .02)
    rx = s * .17; h = s * .95
    mound(cv, x + s * .05, y + s * .08, s * .9, s * .22, rng, s)
    cast(cv, [(x - rx, y), (x + rx, y)], np.array([s * .5, s * .08]))
    if night:
        for ang, a in ((-12, .22), (192, .14)):
            cv.save(); cv.translate(x, y - h - s * .1); cv.rotate(ang)
            cv.drawPath(path_from([(0, -s * .04), (s * 1.3, -s * .24), (s * 1.3, s * .2), (0, s * .04)], True), paint(GLOW, a, blur=s * .05)); cv.restore()
    rt, ry = round_body(cv, x, y, rx, h, rng, s, lw, col=PLASTER, taper=.3, courses=False, slits=2)
    # faixas vermelhas
    for k in range(3):
        y0 = y - h * (.12 + k * .3); y1 = y0 - h * .13
        f0, f1 = 1 - .3 * (y - y0) / h, 1 - .3 * (y - y1) / h
        band = np.vstack([_arc(x, y0, rx * f0, rx * f0 * .3, 14), _arc(x, y1, rx * f1, rx * f1 * .3, 14)[::-1]])
        cv.drawPath(path_from(band, True), paint(C('#b5473c'), .85))
        cv.save(); cv.clipPath(path_from(band, True), doAntiAlias=True)
        cv.drawRect(skia.Rect(x + rx * .3, y1 - 5, x + rx, y0 + 5), paint(SHD, .35)); cv.restore()
        ink(cv, _arc(x, y0, rx * f0, rx * f0 * .3, 14), lw * .5, rng, taper=(.1, .1), var=.3, shade_side=False, alpha=.7)
    # galeria e lanterna
    gy = y - h
    gal = np.vstack([_arc(x, gy, rt * 1.5, rt * .45, 16), _arc(x, gy - s * .03, rt * 1.5, rt * .45, 16)[::-1]])
    fill(cv, gal, STONE, rng, s, shift=False); ink(cv, _arc(x, gy, rt * 1.5, rt * .45, 16), lw, rng, taper=(.05, .05), var=.2, shade_side=False)
    for t in np.linspace(-.9, .9, 7):
        px = x + t * rt * 1.45; py = gy - s * .03 + np.sqrt(1 - t * t) * rt * .43
        stroke(cv, (px, py), (px, py - s * .07), lw * .45, rng, over=0)
    ink(cv, _arc(x, gy - s * .1, rt * 1.45, rt * .43, 16), lw * .5, rng, taper=(.05, .05), var=.2, shade_side=False)
    cv.drawCircle(x, gy - s * .14, s * .2, paint(GLOW, .45, blur=s * .08))
    lamp = [(x - rt * .8, gy - s * .03), (x + rt * .8, gy - s * .03), (x + rt * .8, gy - s * .22), (x - rt * .8, gy - s * .22)]
    cv.drawPath(path_from(np.array(lamp), True), paint(mix(GLOW, P['paper'], .2)))
    for t in (-.4, 0, .4):
        stroke(cv, (x + rt * .8 * t, gy - s * .03), (x + rt * .8 * t, gy - s * .22), lw * .45, rng, over=0)
    outline(cv, lamp, lw * .8, rng)
    cone_roof(cv, x, gy - s * .22, rt * .8, rng, s, lw, roof='cobre', hgt=s * .18, ov=1.35)
    ground(cv, [(x - rx, y), (x + rx, y)], s, rng, tufts=2, pebbles=1)


def well(cv, x, y, s, rng):
    lw = max(1., s * .022)
    rx = s * .24; ry = rx * .35
    cast(cv, [(x - rx, y), (x + rx, y)], np.array([s * .3, s * .05]))
    rt, _ = round_body(cv, x, y, rx, s * .16, rng, s, lw, courses=True, slits=0)
    top = _arc(x, y - s * .16, rx, ry, 18, 0, 2 * np.pi)
    fill(cv, top, mix(STONE, P['warm'], .2), rng, s, shift=False)
    cv.drawOval(skia.Rect(x - rx * .75, y - s * .16 - ry * .7, x + rx * .75, y - s * .16 + ry * .7), paint(mix(P['deep'], INK, .35)))
    ink(cv, top, lw, rng, closed=True, taper=(0, 0), var=.25, shade_side=False)
    for px in (x - rx * .92, x + rx * .92):
        ink(cv, [(px, y - s * .12), (px, y - s * .6)], s * .04, rng, color=WOOD, taper=(0, 0), var=.15, shade_side=False)
        outline(cv, [(px - s * .02, y - s * .12), (px - s * .02, y - s * .6)], lw * .5, rng, closed=False)
        outline(cv, [(px + s * .02, y - s * .12), (px + s * .02, y - s * .6)], lw * .5, rng, closed=False)
    stroke(cv, (x - rx, y - s * .5), (x + rx, y - s * .5), s * .025, rng, over=0, color=mix(WOOD, INK, .3))
    stroke(cv, (x, y - s * .5), (x, y - s * .3), lw * .5, rng, over=0)
    bucket = [(x - s * .04, y - s * .3), (x + s * .04, y - s * .3), (x + s * .03, y - s * .22), (x - s * .03, y - s * .22)]
    fill(cv, bucket, WOOD, rng, s, shift=False); outline(cv, bucket, lw * .6, rng, over=0)
    rf = [(x - rx * 1.35, y - s * .55), (x, y - s * .8), (x + rx * 1.35, y - s * .55)]
    rd = [rf[1], rf[2], np.array(rf[2]) + [s * .1, -s * .05], np.array(rf[1]) + [s * .1, -s * .05]]
    rpp = fill(cv, rd, mix(ROOF['telha'], SHD, .2), rng, s)
    roof_tex(cv, rpp, 'telha', rd[0], rd[3], np.array(rf[2]) - rf[1], np.hypot(*(np.array(rf[2]) - rf[1])), rng, s, lw, shade=.4)
    lp = [rf[0], rf[1], np.array(rf[1]) + [s * .1, -s * .05], np.array(rf[0]) + [s * .1, -s * .05]]
    fill(cv, lp, mix(ROOF['telha'], P['warm'], .3), rng, s)
    stroke(cv, rf[0], rf[1], lw * 1.2, rng); stroke(cv, rf[1], rf[2], lw * 1.2, rng); stroke(cv, rf[1], rd[3], lw, rng); stroke(cv, rf[2], rd[2], lw, rng)
    ground(cv, [(x - rx, y), (x + rx, y)], s, rng, tufts=2, pebbles=2)
