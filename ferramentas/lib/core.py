"""Biblioteca de pintura do mapa de Tirnanog: primitivas compartilhadas por todas as peças.
Convenções: luz vem do noroeste (cima-esquerda); toda sombra usa a mesma cor fria (SHD);
contornos em nanquim com espessura variável, mais grossos no lado da sombra (direita/baixo)."""
import math, numpy as np, skia
from scipy import ndimage as ndi

# ---------------- paleta (Verão) ----------------
HEX = dict(
    paper='#f3ecd6', pla='#ede3bf', plb='#d4d9a2', meadow='#c9d494', sand='#f1e7c4', dry='#dcbf92',
    rock='#c9bfa9', rockd='#a59a86', mlt='#f1ead6', msh='#8a8fa6', snow='#ffffff',
    fdk='#38584a', fmd='#6b986e', flt='#abc98f', pdk='#2b4842', plt='#567f67',
    autumn='#d08a3c', autumn2='#b85c34', bloom='#e8a0b4', ink='#211d24', shd='#4b5370',
    riv='#6aaec0', shal='#86bcc4', midw='#3d7196', deep='#22406a', foam='#eef6ea',
    wall='#efe6d0', wall2='#d9c9a6', roof='#b8573e', roof2='#56628e', thatch='#c9a35c', wood='#8a5e3c',
    road='#a3473b', crop1='#e2d48a', crop2='#b2cc8c', crop3='#c6a882', crop4='#d9c27a', warm='#fff0c8')


def C(h):
    return np.array([int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)], np.float32) / 255


P = {k: C(v) for k, v in HEX.items()}
INK = P['ink']; SHD = P['shd']
LIGHT = np.array([-.55, -.65]) / np.hypot(.55, .65)  # direção de onde vem a luz (no plano)


def mix(a, b, t):
    return np.asarray(a) * (1 - t) + np.asarray(b) * t


def col4(c, a=1.):
    c = np.clip(c, 0, 1); return skia.Color4f(float(c[0]), float(c[1]), float(c[2]), float(a))


def paint(c, a=1., stroke=None, blur=None, aa=True):
    p = skia.Paint(AntiAlias=aa, Color4f=col4(c, a))
    if stroke is not None:
        p.setStyle(skia.Paint.kStroke_Style); p.setStrokeWidth(stroke)
        p.setStrokeCap(skia.Paint.kRound_Cap); p.setStrokeJoin(skia.Paint.kRound_Join)
    if blur:
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    return p


# ---------------- geometria ----------------
def catmull(pts, closed=False, n=6):
    """Curva suave passando pelos pontos."""
    pts = np.asarray(pts, float)
    if len(pts) < 3:
        return pts
    P_ = np.vstack([pts[-1], pts, pts[0], pts[1]]) if closed else np.vstack([pts[0], pts, pts[-1]])
    out = []
    rng = range(1, len(P_) - 2)
    for i in rng:
        p0, p1, p2, p3 = P_[i - 1], P_[i], P_[i + 1], P_[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    if not closed:
        out.append(pts[-1])
    return np.array(out)


def wobble(pts, amp, rng, closed=False, step=None):
    """Subdivide e perturba levemente: tremor de mão."""
    pts = np.asarray(pts, float)
    segs = []
    m = len(pts) if closed else len(pts) - 1
    for i in range(m):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        L = np.hypot(*(b - a)); k = max(1, int(L / (step or max(2, amp * 4))))
        for t in np.linspace(0, 1, k, endpoint=False):
            segs.append(a + (b - a) * t)
    if not closed:
        segs.append(pts[-1])
    segs = np.array(segs)
    n = len(segs)
    # ruído suave ao longo do traço
    noise = ndi.gaussian_filter1d(rng.standard_normal((n, 2)), 2, axis=0, mode='wrap' if closed else 'nearest')
    noise /= (noise.std() + 1e-6)
    out = segs + noise * amp
    if not closed:
        out[0], out[-1] = segs[0], segs[-1]
    return out


def path_from(pts, closed=False):
    p = skia.Path(); p.moveTo(*pts[0])
    for q in pts[1:]:
        p.lineTo(*q)
    if closed:
        p.close()
    return p


def normals(pts, closed=False):
    pts = np.asarray(pts, float)
    if closed:
        d = np.roll(pts, -1, 0) - np.roll(pts, 1, 0)
    else:
        d = np.gradient(pts, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)


# ---------------- traço de nanquim ----------------
def ink(cv, pts, w, rng, taper=(.25, .25), closed=False, var=.3, shade_side=True, color=None, alpha=1., smooth=True):
    """Traço de espessura variável. Mais grosso onde a normal aponta para longe da luz."""
    pts = np.asarray(pts, float)
    if smooth and len(pts) > 2:
        pts = catmull(pts, closed, 4)
    n = len(pts)
    if n < 2:
        return
    nr = normals(pts, closed)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    L = s[-1] + 1e-6
    t = s / L
    width = np.full(n, w, float)
    if not closed:
        a, b = taper
        if a > 0: width *= np.clip(t / a, 0, 1) ** .6
        if b > 0: width *= np.clip((1 - t) / b, 0, 1) ** .6
        width = np.maximum(width, w * .12)
    pres = ndi.gaussian_filter1d(rng.standard_normal(n), max(2, n / 12), mode='wrap' if closed else 'nearest')
    pres /= (np.abs(pres).max() + 1e-6)
    width *= 1 + var * pres
    if shade_side:
        away = -(nr @ LIGHT)  # >0 quando a normal aponta para a sombra
        width *= .75 + .55 * np.clip(away * .5 + .5, 0, 1)
    left = pts + nr * width[:, None] / 2
    right = pts - nr * width[:, None] / 2
    if closed:
        p = path_from(left, True)
        p.addPath(path_from(right[::-1], True))
        p.setFillType(skia.PathFillType.kEvenOdd)
    else:
        p = path_from(np.vstack([left, right[::-1]]), True)
    cv.drawPath(p, paint(INK if color is None else color, alpha))
    if not closed:
        cv.drawCircle(*pts[0], width[0] / 2, paint(INK if color is None else color, alpha))
        cv.drawCircle(*pts[-1], width[-1] / 2, paint(INK if color is None else color, alpha))


# ---------------- aquarela ----------------
def wash(cv, path, base, rng, light=.12, edge=.22, edge_w=None, bloom=True, alpha=1.):
    """Preenchimento de aquarela: degradê de luz NO→SE, borda que secou mais escura e manchas internas."""
    b = path.computeTightBounds()
    cx, cy = b.centerX(), b.centerY(); R = max(b.width(), b.height()) * .6 + 1
    c0 = np.clip(mix(base, P['warm'], light * .9) * (1 + light * .4), 0, 1)
    c1 = np.clip(mix(base, SHD, light * .9), 0, 1)
    g = skia.GradientShader.MakeLinear([skia.Point(cx + LIGHT[0] * R, cy + LIGHT[1] * R), skia.Point(cx - LIGHT[0] * R, cy - LIGHT[1] * R)],
                                       [col4(c0, alpha).toColor(), col4(base, alpha).toColor(), col4(c1, alpha).toColor()], [0, .5, 1])
    p = skia.Paint(AntiAlias=True); p.setShader(g); cv.drawPath(path, p)
    cv.save(); cv.clipPath(path, doAntiAlias=True)
    if bloom:
        for _ in range(max(1, int(R / 40))):
            x, y = rng.uniform(b.left(), b.right()), rng.uniform(b.top(), b.bottom())
            r = rng.uniform(.15, .4) * R
            tone = mix(base, SHD if rng.random() < .5 else P['warm'], .18)
            cv.drawCircle(x, y, r, paint(tone, .22 * alpha, blur=r * .35))
    ew = edge_w or max(1.5, R * .05)
    cv.drawPath(path, paint(mix(base, INK, .45), edge * alpha, stroke=ew, blur=ew * .45))
    cv.restore()


def cast_shadow(cv, path, dx, dy, a=.35, blur=4, scale_y=1., origin=None):
    cv.save()
    if origin is not None:
        cv.translate(origin[0], origin[1]); cv.scale(1, scale_y); cv.translate(-origin[0], -origin[1])
    cv.translate(dx, dy)
    cv.drawPath(path, paint(mix(SHD, INK, .3), a, blur=blur))
    cv.restore()


def ground_shadow(cv, x, y, rx, ry, a=.35):
    cv.drawOval(skia.Rect(x - rx * .7 + rx * .35, y - ry, x + rx + rx * .35, y + ry), paint(mix(SHD, INK, .3), a, blur=max(1.5, ry * .8)))


# ---------------- superfície e acabamento ----------------
def new_surface(w, h, bg=None):
    s = skia.Surface(w, h); cv = s.getCanvas()
    cv.clear(col4(P['paper'] if bg is None else bg).toColor())
    return s, cv


def to_array(s):
    return s.toarray(colorType=skia.kRGBA_8888_ColorType)[..., :3].astype(np.float32) / 255


def smooth_noise(shape, scale, rng, octaves=3):
    out = np.zeros(shape, np.float32); amp = 1.; tot = 0.; sc = scale
    for _ in range(octaves):
        h, w = int(shape[0] / sc) + 3, int(shape[1] / sc) + 3
        g = ndi.gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), .8)
        z = ndi.zoom(g, (shape[0] / (h - 2), shape[1] / (w - 2)), order=3)[:shape[0], :shape[1]]
        out += amp * z; tot += amp; amp *= .5; sc /= 2.03
    out /= tot
    return (out - out.mean()) / (out.std() + 1e-6)


def paper_finish(img, rng, strength=1.):
    """Papel prensado a frio: grão + fibras + granulação do pigmento nos vales."""
    h, w = img.shape[:2]
    g = .55 * smooth_noise((h, w), 5, rng, 2) + .3 * smooth_noise((h, w), 14, rng, 2) + .15 * smooth_noise((h, w), 2.2, rng, 1)
    g = (g - g.min()) / (g.max() - g.min())
    lum = img @ np.array([.299, .587, .114], np.float32)
    dens = np.clip(1 - lum, 0, 1)
    img = img * (1 - strength * (.03 + .12 * dens) * (1 - g))[..., None]
    img = mix(img, np.minimum(img * 1.03 + .02, 1), strength * .35 * np.clip((g - .62) / .3, 0, 1)[..., None])
    return np.clip(img, 0, 1)
