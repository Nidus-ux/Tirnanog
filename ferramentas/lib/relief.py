"""Relevo: montanhas, colinas, rochedos e falésias, no mesmo traço das demais peças."""
from core import *
from veg import _inter, _shift, tuft


def _displace(pts, rng, levels=3, rough=.16, lock_y_max=None):
    pts = [np.array(p, float) for p in pts]
    for lv in range(levels):
        out = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            L = np.hypot(*(b - a))
            m = (a + b) / 2
            n = np.array([-(b - a)[1], (b - a)[0]]) / (L + 1e-9)
            m = m + n * rng.normal(0, L * rough / (1 + lv * .6))
            out += [m, b]
        pts = out
    return np.array(pts)


def _peak(cv, px, y, w, h, rng, lit0, lit1, sh0, sh1, snow, detail, lw_scale=1.):
    """Um pico: silhueta, face clara à esquerda, face escura à direita da crista, hachuras, ravinas e neve."""
    lx, rx = px - w * rng.uniform(.5, .6), px + w * rng.uniform(.45, .55)
    top = (px + rng.normal(0, w * .02), y - h)
    sL = (lx + (top[0] - lx) * rng.uniform(.45, .6), y - h * rng.uniform(.38, .55))
    sR = (top[0] + (rx - top[0]) * rng.uniform(.4, .55), y - h * rng.uniform(.42, .6))
    left = _displace([(lx, y), sL, top], rng, 3, .07)
    right = _displace([top, sR, (rx, y)], rng, 3, .07)
    sil = np.vstack([left, right[1:]])
    sil[:, 1] = np.minimum(sil[:, 1], y)
    silp = path_from(np.vstack([sil, [(rx, y + 3), (lx, y + 3)]]), True)
    g = skia.GradientShader.MakeLinear([skia.Point(px, y - h), skia.Point(px, y)], [col4(mix(lit0, P['warm'], .2)).toColor(), col4(lit0).toColor(), col4(lit1).toColor()], [0, .5, 1])
    pp = skia.Paint(AntiAlias=True); pp.setShader(g); cv.drawPath(silp, pp)
    # crista principal: do topo descendo para a direita
    foot = top[0] + w * rng.uniform(.02, .14)
    ridge = _displace([top, (top[0] + (foot - top[0]) * .45 + rng.normal(0, w * .03), y - h * .55), (foot, y + 2)], rng, 3, .05)
    shp = path_from(np.vstack([right, [(rx + 2, y + 3), (foot, y + 3)], ridge[::-1]]), True)
    cv.save(); cv.clipPath(silp, doAntiAlias=True)
    cv.drawOval(skia.Rect(px - w * .1, y - h * .55, px + w * .7, y + h * .3), paint(mix(lit1, SHD, .35), .35, blur=w * .12))
    g2 = skia.GradientShader.MakeLinear([skia.Point(px, y - h), skia.Point(px, y)], [col4(sh0).toColor(), col4(sh1).toColor()])
    p2 = skia.Paint(AntiAlias=True); p2.setShader(g2); cv.drawPath(shp, p2)
    # hachuras na face escura, paralelas à crista
    cv.save(); cv.clipPath(shp, doAntiAlias=True)
    d = np.array([foot - top[0], y - top[1]]); d /= np.hypot(*d)
    nrm = np.array([d[1], -d[0]])
    if nrm[0] < 0: nrm = -nrm
    step = max(5., w * .032)
    for k in range(1, int(w * .7 / step)):
        o = np.array(top) + nrm * step * k
        L = h * rng.uniform(.2, .75)
        s0 = o + d * h * rng.uniform(.05, .35)
        ink(cv, [s0, s0 + d * L], max(1.1, w * .007), rng, taper=(.4, .8), color=mix(sh1, INK, .5), alpha=.5 * detail, var=.2, shade_side=False)
    cv.restore()
    # ravinas na face clara: pequenas linhas descendo para a esquerda
    for k in range(int(rng.integers(2, 4))):
        t = rng.uniform(.25, .75)
        i = int(t * (len(left) - 1)); sx, sy = left[i]
        L = h * rng.uniform(.15, .3)
        ink(cv, [(sx + w * .03, sy + h * .02), (sx + w * .01 - L * .25, sy + L)], max(1., w * .007), rng, taper=(.2, .9), color=mix(lit1, INK, .55), alpha=.55, shade_side=False)
    # neve
    if snow:
        dh = h * rng.uniform(.22, .32)
        jag = [(top[0] - w * .45, y - h + dh * 1.6)]
        for k in range(1, 7):
            tt = k / 7
            jag.append((top[0] - w * .45 + w * .9 * tt, y - h + dh * (1.05 if k % 2 else .7) + rng.normal(0, dh * .08) + (tt * dh * .5)))
        jag.append((top[0] + w * .45, y - h + dh * 1.9))
        sn = path_from(np.vstack([[(top[0] - w, y - h - 20), (top[0] + w, y - h - 20)], jag[::-1]]), True)
        cv.save(); cv.clipPath(sn, doAntiAlias=True)
        cv.drawPath(silp, paint(P['snow']))
        cv.drawPath(shp, paint(mix(P['snow'], P['msh'], .45)))
        cv.restore()
        ink(cv, jag[1:-1], max(1., w * .006), rng, taper=(.5, .5), alpha=.55, shade_side=False)
    cv.restore()
    ink(cv, ridge[: int(len(ridge) * .8)], max(1.4, w * .011) * lw_scale, rng, taper=(.05, .9), var=.2, shade_side=False)
    ink(cv, sil, max(2., w * .013) * lw_scale, rng, taper=(.1, .1), var=.2)
    return sil


def mountain(cv, x, y, W, H, rng, snow=None, peaks=None, color='pedra', fade=True, shadow=True, detail=1., lw=1.):
    """Maciço: picos de trás menores, pico principal na frente; base que se dissolve no chão."""
    lit0, lit1 = (P['mlt'], mix(P['rock'], P['dry'], .25)) if color == 'pedra' else (mix(P['dry'], P['warm'], .45), mix(P['dry'], P['rockd'], .3))
    sh0, sh1 = mix(P['msh'], P['mlt'], .12), mix(P['msh'], SHD, .5)
    if snow is None:
        snow = H > 160
    nsec = peaks if peaks is not None else int(rng.integers(0, 3))
    back = []
    for k in range(nsec):
        side = -1 if k % 2 == 0 else 1
        back.append((x + side * W * rng.uniform(.22, .36), W * rng.uniform(.6, .8), H * rng.uniform(.5, .75)))
    if shadow:
        for (px, w, h) in back + [(x, W, H)]:
            sk = path_from([(px - w * .5, y), (px + w * .1 + h * .5, y + h * .22), (px + w * .6, y)], True)
            cv.drawPath(sk, paint(mix(SHD, INK, .35), .25, blur=h * .03))
    cv.saveLayer(None, None)
    for (px, w, h) in back:
        _peak(cv, px, y - H * .03, w, h, rng, mix(lit0, SHD, .08), lit1, sh0, sh1, snow and h > H * .6, detail * .8, .85 * lw)
    _peak(cv, x, y, W, H, rng, lit0, lit1, sh0, sh1, snow, detail, lw)
    if fade:
        g3 = skia.GradientShader.MakeLinear([skia.Point(x, y - H * .16), skia.Point(x, y + 2)], [skia.ColorBLACK, skia.Color4f(0, 0, 0, 0).toColor()])
        pm = skia.Paint(); pm.setShader(g3); pm.setBlendMode(skia.BlendMode.kDstIn)
        cv.drawRect(skia.Rect(x - W * 2, y - H * .16, x + W * 2, y + 10), pm)
    cv.restore()
    if fade:
        for k in range(int(5 * detail * W / 200)):
            sx = x + rng.uniform(-W * .45, W * .45); sy = y - rng.uniform(0, H * .05)
            rr = W * rng.uniform(.012, .022)
            cv.drawOval(skia.Rect(sx - rr, sy - rr * .65, sx + rr, sy + rr * .65), paint(mix(lit1, P['rockd'], .3)))
            ink(cv, [(sx - rr, sy), (sx, sy - rr * .6), (sx + rr, sy)], max(1., rr * .25), rng, taper=(.3, .3), shade_side=False)


def hill(cv, x, y, W, H, rng, color=None, tufts=True):
    base = P['meadow'] if color is None else color
    pts = [(x - W / 2, y)]
    for t in np.linspace(0, 1, 9)[1:-1]:
        pts.append((x - W / 2 + W * t, y - H * np.sin(np.pi * t) ** .85 * (1 + rng.normal(0, .05))))
    pts.append((x + W / 2, y))
    top = catmull(np.array(pts), False, 6)
    hp = path_from(np.vstack([top, [(x + W / 2, y + 2), (x - W / 2, y + 2)]]), True)
    sk = np.vstack([top, [(x + W / 2, y), (x - W / 2, y)]]).copy(); hh = y - sk[:, 1]; sk[:, 0] += hh * .6; sk[:, 1] = y + hh * .18
    cv.drawPath(path_from(sk, True), paint(mix(SHD, INK, .35), .22, blur=H * .12))
    cv.saveLayer(None, None)
    wash(cv, hp, base, rng, light=.25, edge=.0)
    cv.save(); cv.clipPath(hp, doAntiAlias=True)
    cv.drawOval(skia.Rect(x + W * .05, y - H * .9, x + W * .85, y + H * .5), paint(mix(base, SHD, .45), .55, blur=H * .2))
    for k in range(int(W / 14)):
        sx = x + rng.uniform(-W * .4, W * .4); sy = y - rng.uniform(H * .1, H * .8) * np.cos((sx - x) / W * np.pi)
        ink(cv, [(sx, sy), (sx + W * .03, sy + H * .05)], 1.4, rng, color=mix(base, INK, .5), alpha=.45, taper=(.3, .6), shade_side=False)
    cv.restore()
    ink(cv, top[int(len(top) * .06): int(len(top) * .97)], max(1.8, W * .012), rng, taper=(.4, .3), var=.2)
    g3 = skia.GradientShader.MakeLinear([skia.Point(x, y - H * .35), skia.Point(x, y + 2)], [skia.ColorBLACK, skia.Color4f(0, 0, 0, 0).toColor()])
    pm = skia.Paint(); pm.setShader(g3); pm.setBlendMode(skia.BlendMode.kDstIn)
    cv.drawRect(skia.Rect(x - W, y - H * .35, x + W, y + 10), pm)
    cv.restore()
    if tufts:
        for k in range(int(rng.integers(1, 3))):
            tuft(cv, x + rng.uniform(-W * .25, W * .25), y - H * rng.uniform(.4, .8), W * .09, rng)


def rock(cv, x, y, r, rng, color=None, moss=False):
    """Pedra arredondada com facetas: topo claro, lado direito na sombra, uma rachadura."""
    base = P['rock'] if color is None else color
    n = int(rng.integers(7, 10))
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.uniform(0, 1)
    rr = r * rng.uniform(.8, 1.08, n)
    pts = np.stack([x + np.cos(a) * rr * rng.uniform(1.05, 1.3), y - r * .55 + np.sin(a) * rr * .62], 1)
    pts[:, 1] = np.minimum(pts[:, 1], y)
    pts = catmull(pts, True, 3)
    rp = path_from(pts, True)
    ground_shadow(cv, x + r * .45, y - r * .05, r * 1.1, r * .2, .35)
    cv.drawPath(rp, paint(mix(base, SHD, .45)))
    cv.drawPath(_inter(rp, _shift(rp, LIGHT[0] * r * .35, LIGHT[1] * r * .35)), paint(base))
    cv.drawPath(_inter(rp, _shift(rp, LIGHT[0] * r * .8, LIGHT[1] * r * .8)), paint(mix(base, P['warm'], .45)))
    cv.save(); cv.clipPath(rp, doAntiAlias=True)
    if moss:
        cv.drawOval(skia.Rect(x - r * 1.2, y - r * 1.25, x + r * .1, y - r * .75), paint(P['fmd'], .85, blur=r * .06))
    cv.restore()
    ink(cv, [(x + r * .15, y - r * 1.0), (x + r * .35, y - r * .6), (x + r * .2, y - r * .3)], max(1., r * .06), rng, taper=(.2, .7), shade_side=False, alpha=.7)
    ink(cv, pts, max(1.4, r * .09), rng, closed=True, var=.25, smooth=False)


def cliff(cv, pts, rng, depth=40, color=None):
    """Falésia: borda de terreno alto vista de cima — paredão com estratos e sombra."""
    base = P['rock'] if color is None else color
    top = np.asarray(pts, float)
    top = catmull(top, False, 6)
    bot = top + np.array([0, 1.]) * depth * (1 + .3 * ndi.gaussian_filter1d(rng.standard_normal(len(top)), 4))[:, None]
    wall = path_from(np.vstack([top, bot[::-1]]), True)
    g = skia.GradientShader.MakeLinear([skia.Point(0, top[:, 1].min()), skia.Point(0, bot[:, 1].max())], [col4(mix(base, P['warm'], .2)).toColor(), col4(mix(base, SHD, .45)).toColor()])
    pg = skia.Paint(AntiAlias=True); pg.setShader(g); cv.drawPath(wall, pg)
    cv.save(); cv.clipPath(wall, doAntiAlias=True)
    for i in range(0, len(top), 3):
        a, b = top[i], bot[i]
        ink(cv, [a, a + (b - a) * rng.uniform(.6, 1.)], 1.6, rng, color=mix(base, INK, .5), alpha=.6, taper=(.1, .7), shade_side=False)
    for t in (.33, .66):
        ink(cv, top + (bot - top) * t + rng.normal(0, 1.5, top.shape), 1.3, rng, color=mix(base, INK, .45), alpha=.5, shade_side=False)
    cv.restore()
    ink(cv, top, 3.2, rng, taper=(.05, .05), var=.2, shade_side=False)
    ink(cv, bot, 2.2, rng, taper=(.05, .05), var=.3, shade_side=False, alpha=.85)
