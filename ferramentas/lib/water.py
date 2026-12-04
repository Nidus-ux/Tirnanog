"""Água: rios (com afinamento na nascente), confluências, lagos, costa com linhas d'água, pântano."""
from core import *
from veg import _shift, reeds
from skimage.measure import find_contours


def river_poly(center, w0, w1, rng, smooth=True):
    c = catmull(np.asarray(center, float), False, 8) if smooth else np.asarray(center, float)
    n = len(c)
    t = np.linspace(0, 1, n)
    w = (w0 + (w1 - w0) * t ** .8) * (1 + .12 * ndi.gaussian_filter1d(rng.standard_normal(n), 6))
    nr = normals(c)
    L = c + nr * w[:, None] / 2; R = c - nr * w[:, None] / 2
    return c, w, L, R, path_from(np.vstack([L, R[::-1]]), True)


def river(cv, center, w0, w1, rng, clip_out=None, ink_w=None, foam=True):
    c, w, Lb, Rb, poly = river_poly(center, w0, w1, rng)
    iw = ink_w or max(1.6, np.median(w) * .12)
    # margem úmida (verde mais escuro) por baixo
    cv.drawPath(poly, paint(mix(P['fmd'], P['plb'], .4), .45, stroke=w1 * .55 + 6, blur=w1 * .15))
    # água: raso nas bordas, fundo no meio
    cv.drawPath(poly, paint(P['shal']))
    cv.save(); cv.clipPath(poly, doAntiAlias=True)
    for k in range(3):
        cv.drawPath(path_from(c), paint(mix(P['riv'], P['midw'], .2 + k * .2), .55, stroke=max(1, np.median(w) * (.75 - k * .2)), blur=np.median(w) * .15))
    # reflexos e correnteza
    for k in range(int(len(c) / 3)):
        i = int(rng.integers(2, len(c) - 3)); o = rng.uniform(-.3, .3)
        nr = normals(c)[i]; d = c[i + 2] - c[i - 2]; d /= np.hypot(*d) + 1e-6
        p0 = c[i] + nr * w[i] * o
        Ls = w[i] * rng.uniform(.4, 1.)
        ink(cv, [p0 - d * Ls / 2, p0 + nr * w[i] * .04 + d * 0, p0 + d * Ls / 2], max(.8, w[i] * .045), rng, taper=(.4, .4), color=P['foam'], alpha=rng.uniform(.45, .8), shade_side=False)
    if foam:
        cv.drawPath(poly, paint(P['foam'], .5, stroke=max(1.5, np.median(w) * .12), blur=1.2))
    cv.restore()
    # nanquim nas duas margens (afinando na nascente)
    if clip_out is not None:
        cv.save(); cv.clipPath(clip_out, skia.ClipOp.kDifference, True)
    taper0 = .25 if w0 < w1 * .4 else .0
    ink(cv, Lb, iw, rng, taper=(taper0, 0), var=.25)
    ink(cv, Rb, iw, rng, taper=(taper0, 0), var=.25)
    if clip_out is not None:
        cv.restore()
    return poly


def lake(cv, x, y, rx, ry, rng, reeds_n=6, pads=True):
    n = 22
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 1 + .14 * ndi.gaussian_filter1d(rng.standard_normal(n), 1.5, mode='wrap') / .5
    pts = np.stack([x + np.cos(a) * rx * r, y + np.sin(a) * ry * r], 1)
    pts = catmull(pts, True, 6)
    lp = path_from(pts, True)
    cv.drawPath(lp, paint(mix(P['fmd'], P['plb'], .4), .45, stroke=16, blur=6))
    g = skia.GradientShader.MakeRadial(skia.Point(x, y), max(rx, ry), [col4(mix(P['riv'], P['midw'], .45)).toColor(), col4(P['riv']).toColor(), col4(P['shal']).toColor()], [0, .55, 1])
    pg = skia.Paint(AntiAlias=True); pg.setShader(g); cv.drawPath(lp, pg)
    cv.save(); cv.clipPath(lp, doAntiAlias=True)
    for k, sc in enumerate([.86, .72, .58]):
        q = (pts - [x, y]) * sc + [x, y]
        q = q + rng.normal(0, 1.2, q.shape)
        cv.drawPath(path_from(q, True), paint(P['foam'], .55 - k * .13, stroke=2.2 - k * .4))
    if pads:
        for k in range(int(rng.integers(4, 8))):
            aa = rng.uniform(0, 2 * np.pi); d = rng.uniform(.55, .85)
            px_, py_ = x + np.cos(aa) * rx * d, y + np.sin(aa) * ry * d
            rr = rng.uniform(5, 9)
            pad = skia.Path(); pad.addArc(skia.Rect(px_ - rr, py_ - rr * .7, px_ + rr, py_ + rr * .7), rng.uniform(0, 360), 310); pad.lineTo(px_, py_); pad.close()
            cv.drawPath(pad, paint(P['fmd'])); cv.drawPath(pad, paint(INK, .8, stroke=1.3))
            if rng.random() < .3:
                cv.drawCircle(px_ + rr * .2, py_ - rr * .2, 2.4, paint(P['bloom']))
    cv.restore()
    ink(cv, pts, 3.2, rng, closed=True, var=.25, smooth=False)
    for k in range(reeds_n):
        aa = rng.uniform(np.pi * .1, np.pi * .9) if k % 2 else rng.uniform(np.pi * 1.1, np.pi * 1.9)
        reeds(cv, x + np.cos(aa) * rx * 1.02, y + np.sin(aa) * ry * 1.02 + 6, rng.uniform(34, 50), rng)
    return lp


def coast_raster(land, rng, scale=1.):
    """Recebe máscara booleana de terra, devolve (cor RGB do mar com linhas d'água, distância) — a terra fica em branco."""
    from scipy.ndimage import distance_transform_edt as edt
    h, w = land.shape
    dsea = edt(~land).astype(np.float32)
    dl = edt(land).astype(np.float32)
    sd = np.where(land, dl, -dsea)
    nz = smooth_noise((h, w), 140, rng, 3)
    t = np.clip(dsea / (260 * scale), 0, 1) ** .7
    sea = mix(P['shal'], P['midw'], t[..., None]); sea = mix(sea, P['deep'], (np.clip(dsea / (520 * scale), 0, 1) ** 1.4)[..., None])
    sea = sea * (1 + .04 * nz)[..., None]
    return sea, sd


def coast_lines(cv, sd, rng, scale=1., land_col=None, exclude=None):
    """Linha de costa em nanquim e linhas d'água paralelas que se afastam e enfraquecem."""
    for k, d in enumerate([10, 22, 38, 58]):
        for c in find_contours(sd, -d * scale):
            if len(c) < 20: continue
            pts = c[:, ::-1]
            pts = pts[::3]
            cv.drawPath(path_from(pts, False), paint(P['foam'], .75 - k * .17, stroke=max(1., 2.6 - k * .45) * scale))
    for c in find_contours(sd, -3 * scale):
        if len(c) < 10: continue
        cv.drawPath(path_from(c[::2, ::-1], False), paint(P['foam'], .85, stroke=5 * scale, blur=2))
    for c in find_contours(sd, 0):
        if len(c) < 10: continue
        pts = c[::3, ::-1]
        if exclude is not None:
            ex = ndi.binary_dilation(exclude, iterations=6)
            keep = ~ex[np.clip(pts[:, 1].astype(int), 0, ex.shape[0] - 1), np.clip(pts[:, 0].astype(int), 0, ex.shape[1] - 1)]
            for sg in np.split(np.arange(len(pts)), np.where(~keep)[0]):
                sg = sg[keep[sg]]
                if len(sg) > 3: ink(cv, pts[sg], 4.2 * scale, rng, taper=(.08, .08), var=.25, smooth=False)
            continue
        closed = np.hypot(*(pts[0] - pts[-1])) < 6
        ink(cv, pts, 4.2 * scale, rng, closed=closed, taper=(0, 0), var=.25, smooth=False)


def waves(cv, x, y, s, rng, n=1):
    for k in range(n):
        ox, oy = x + k * s * 1.4, y + (k % 2) * s * .3
        p = [(ox - s, oy), (ox - s * .5, oy - s * .28), (ox, oy), (ox + s * .5, oy - s * .28), (ox + s, oy)]
        ink(cv, p, max(1.2, s * .09), rng, taper=(.4, .4), color=P['foam'], alpha=.8, shade_side=False)


def marsh(cv, x, y, w, h, rng):
    for k in range(int(w * h / 3500)):
        px_, py_ = x + rng.uniform(-w / 2, w / 2), y + rng.uniform(-h / 2, h / 2)
        rr = rng.uniform(10, 26)
        bp, pts = blob_pts(px_, py_, rr, rr * .6, rng)
        cv.drawPath(bp, paint(mix(P['riv'], P['shal'], .4)))
        cv.save(); cv.clipPath(bp, doAntiAlias=True); cv.drawPath(_shift(bp, 3, 3), paint(P['foam'], .6, stroke=2)); cv.restore()
        ink(cv, pts, 2., rng, closed=True, var=.2, smooth=False)
    for k in range(int(w * h / 2500)):
        reeds(cv, x + rng.uniform(-w / 2, w / 2), y + rng.uniform(-h / 2, h / 2), rng.uniform(24, 38), rng)


def blob_pts(x, y, rx, ry, rng, n=14):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 1 + .15 * ndi.gaussian_filter1d(rng.standard_normal(n), 1.2, mode='wrap') / .5
    pts = catmull(np.stack([x + np.cos(a) * rx * r, y + np.sin(a) * ry * r], 1), True, 5)
    return path_from(pts, True), pts


def river_system(cv, rivers, rng, land=None, foam=True, ink_scale=1.):
    """Desenha vários rios de uma vez: a água é a união dos traçados (confluências limpas, sem margens cruzadas),
    e o nanquim segue o contorno da união. rivers = [(centro, largura_inicio, largura_fim, seed)].
    land: máscara booleana opcional — a água e o nanquim ficam só dentro da terra."""
    Wc, Hc = cv.imageInfo().width(), cv.imageInfo().height()
    m = skia.Surface(Wc, Hc); mc = m.getCanvas(); mc.clear(skia.ColorBLACK)
    deep = skia.Surface(Wc, Hc); dc = deep.getCanvas(); dc.clear(skia.ColorBLACK)
    ends = []; geo = []
    for (center, w0, w1, sd) in rivers:
        r = np.random.default_rng(sd)
        c = catmull(np.asarray(center, float), False, 10)
        n = len(c); t = np.linspace(0, 1, n)
        w = (w0 + (w1 - w0) * t ** .8) * (1 + .1 * ndi.gaussian_filter1d(r.standard_normal(n), 6))
        for i in range(n - 1):
            ww = (w[i] + w[i + 1]) / 2
            mc.drawLine(*c[i], *c[i + 1], paint(np.ones(3), 1, stroke=ww))
            dc.drawLine(*c[i], *c[i + 1], paint(np.ones(3), 1, stroke=ww * .45))
        ends += [(c[0], w[0]), (c[-1], w[-1])]
        geo.append((c, w, r))
    mask = m.toarray()[..., 0].astype(np.float32) / 255
    dmask = ndi.gaussian_filter(deep.toarray()[..., 0].astype(np.float32) / 255, 3)
    if land is not None:
        mask = mask * land; dmask = dmask * land
    mask = ndi.gaussian_filter(mask, .8)
    # margem úmida
    wet = ndi.gaussian_filter(mask, 7) * (1 - mask)
    img = to_array_canvas(cv)
    img = mix(img, mix(P['fmd'], P['plb'], .4), np.clip(wet * 1.6, 0, .5)[..., None])
    water = mix(P['shal'], mix(P['riv'], P['midw'], .45), np.clip(dmask * 1.2, 0, 1)[..., None])
    img = mix(img, water, np.clip(mask, 0, 1)[..., None])
    blit(cv, img)
    clip = path_from_mask(mask)
    cv.save(); cv.clipPath(clip, doAntiAlias=True)
    for (c, w, r) in geo:
        nr = normals(c)
        for k in range(int(len(c) / 4)):
            i = int(r.integers(2, len(c) - 3)); o = r.uniform(-.3, .3)
            d = c[i + 2] - c[i - 2]; d /= np.hypot(*d) + 1e-6
            p0 = c[i] + nr[i] * w[i] * o; Ls = w[i] * r.uniform(.4, 1.)
            if w[i] < 6: continue
            ink(cv, [p0 - d * Ls / 2, p0, p0 + d * Ls / 2], max(.8, w[i] * .045), r, taper=(.4, .4), color=P['foam'], alpha=r.uniform(.45, .8), shade_side=False)
    cv.restore()
    for cont in find_contours(mask, .5):
        pts = cont[:, ::-1]
        keep = np.ones(len(pts), bool)
        for (e, we) in ends:
            if land is not None and not land[int(np.clip(e[1], 0, Hc - 1)), int(np.clip(e[0], 0, Wc - 1))]:
                continue
            keep &= np.hypot(pts[:, 0] - e[0], pts[:, 1] - e[1]) > we / 2 + 2.5
        if land is not None:
            keep &= land[np.clip(pts[:, 1].astype(int), 0, Hc - 1), np.clip(pts[:, 0].astype(int), 0, Wc - 1)]
        # largura local do rio para engrossar o nanquim nos rios largos e afinar nos córregos
        segs = np.split(np.arange(len(pts)), np.where(~keep)[0])
        for sg in segs:
            sg = sg[keep[sg]] if len(sg) else sg
            if len(sg) < 6: continue
            q = pts[sg][::2]
            closed = len(sg) == len(pts) and np.hypot(*(q[0] - q[-1])) < 4
            ink(cv, q, 3.0 * ink_scale, rng, closed=closed, taper=(0, 0) if closed else (.06, .06), var=.25, smooth=False)
    return mask


def to_array_canvas(cv):
    info = cv.imageInfo(); bm = skia.Bitmap(); bm.allocPixels(skia.ImageInfo.MakeN32Premul(info.width(), info.height()))
    cv.readPixels(bm, 0, 0)
    a = np.array(bm, copy=False)
    a = a[..., [2, 1, 0]] if bm.colorType() == skia.kBGRA_8888_ColorType else a[..., :3]
    return a.astype(np.float32) / 255


def blit(cv, img):
    a = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
    cv.drawImage(skia.Image.fromarray(np.ascontiguousarray(a), colorType=skia.kRGBA_8888_ColorType), 0, 0)


def path_from_mask(mask, level=.5):
    p = skia.Path()
    for c in find_contours(mask, level):
        if len(c) < 3: continue
        q = c[:, ::-1]
        p.moveTo(*q[0])
        for z in q[1:]: p.lineTo(*z)
        p.close()
    p.setFillType(skia.PathFillType.kEvenOdd)
    return p
