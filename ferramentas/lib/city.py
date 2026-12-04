"""Peças de cidade grande: muralha em trechos, torres de muralha, portão, cais, molhe e ruas.
Mesmo traço da arch.py (luz do noroeste, nanquim que passa do canto, aquarela fora de registro)."""
from core import *
import arch
from arch import wall_face, tower_part, fill, stroke, outline, cast, _arc, STONE, ROOF


def wall_seg(cv, A, B, h, s, rng, broken=False):
    """trecho de muralha de A a B (pixels). Sombreado quando a face olha para o sudeste."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    if A[0] > B[0]: A, B = B, A
    d = B - A; L = np.hypot(*d)
    if L < 1: return
    shaded = d[1] < -.25 * L          # sobe para a direita: face vira para sudeste, fica na sombra
    lw = max(1.1, s * .016)
    steep = abs(d[1]) > .75 * L
    td = np.array([s * .07, -s * .035]) if not steep else np.array([s * .09, 0.])
    if not broken:
        cast(cv, [A, B, B + [s * .1, 0]], np.array([s * .3, s * .04]), a=.22)
        wall_face(cv, A, B, h, rng, s, lw, shaded=shaded, merlons=True, top_depth=td)
        return
    # muralha em ruína: pedaços de altura irregular, com vãos e entulho
    n = max(2, int(L / (s * .22)))
    for k in range(n):
        if rng.random() < .3: continue
        a = A + d * (k / n); b = A + d * ((k + rng.uniform(.6, 1.)) / n)
        hh = h * rng.uniform(.25, .9)
        wall_face(cv, a, b, hh, rng, s, lw, shaded=shaded, merlons=rng.random() < .25, top_depth=td)
    for k in range(int(L / (s * .12))):
        t = rng.uniform(0, 1); p = A + d * t + [rng.normal(0, s * .05), rng.uniform(0, s * .08)]
        r = s * rng.uniform(.015, .035)
        cv.drawOval(skia.Rect(p[0] - r, p[1] - r * .7, p[0] + r, p[1] + r * .7), paint(mix(STONE, P['warm'], .1)))
        cv.drawOval(skia.Rect(p[0] - r, p[1] - r * .7, p[0] + r, p[1] + r * .7), paint(INK, .7, stroke=max(.7, lw * .5)))


def wall_tower(cv, x, y, s, rng, roof='telha', cone=True, h=None, broken=False):
    lw = max(1.1, s * .016)
    h = s * .5 if h is None else h
    cast(cv, [(x - s * .14, y), (x + s * .14, y)], np.array([s * .35, s * .05]), a=.25)
    if broken:
        rt, ry = arch.round_body(cv, x, y, s * .13, h * rng.uniform(.35, .6), rng, s, lw, taper=.05, slits=1)
        return
    tower_part(cv, x, y, s * .13, h, rng, s, lw, roof=roof, cone=cone, flag_=cone and rng.random() < .35)


def gatehouse(cv, x, y, s, rng, roof='telha'):
    """portão da cidade: bloco com arco escuro e duas torres redondas."""
    lw = max(1.2, s * .016)
    w, h = s * .42, s * .42
    A, B = np.array([x - w / 2, y]), np.array([x + w / 2, y])
    cast(cv, [A, B, B + [s * .1, 0]], np.array([s * .4, s * .05]), a=.25)
    wall_face(cv, A, B, h, rng, s, lw, merlons=True)
    gate = np.vstack([[(x - s * .075, y)], _arc(x, y - h * .5, s * .075, s * .08, 9, np.pi, 2 * np.pi), [(x + s * .075, y)]])
    gp = fill(cv, gate, mix(INK, P['shd'], .3), rng, s, shift=False)
    cv.save(); cv.clipPath(gp, doAntiAlias=True)
    for t in np.linspace(-.06, .06, 4):
        stroke(cv, (x + s * t, y), (x + s * t, y - h), lw * .5, rng, over=0, color=mix(P['rock'], P['warm'], .2), alpha=.8)
    cv.restore()
    ink(cv, gate, lw, rng, taper=(0, 0), var=.2, shade_side=False, smooth=False)
    for sx in (-1, 1):
        tower_part(cv, x + sx * w * .55, y + s * .01, s * .11, h * 1.4, rng, s * .8, lw, roof=roof, cone=True, flag_=sx < 0)


def _band(pts):
    p = skia.Path(); p.moveTo(*pts[0])
    for q in pts[1:]: p.lineTo(*q)
    return p


def quay(cv, pts, w, rng, rough=False):
    """cais de pedra (ou molhe de blocos, se rough) ao longo de uma linha."""
    pts = np.asarray(pts, float)
    p = _band(pts)

    def st(c, a, ww, cap=True):
        pt = paint(c, a, stroke=ww); pt.setStrokeJoin(skia.Paint.kRound_Join)
        pt.setStrokeCap(skia.Paint.kRound_Cap if cap else skia.Paint.kButt_Cap); cv.drawPath(p, pt)
    stone = mix(P['rock'], P['wall'], .45)
    cv.save(); cv.translate(w * .12, w * .2); st(mix(SHD, INK, .3), .35, w * 1.1); cv.restore()
    st(P['foam'], .55, w * 1.5)
    st(INK, .95, w + 3.2)
    st(stone, 1, w)
    st(mix(stone, P['warm'], .35), .8, w * .35)
    # juntas dos blocos, perpendiculares à linha
    seg = np.diff(pts, axis=0); Ls = np.hypot(seg[:, 0], seg[:, 1]); cum = np.r_[0, np.cumsum(Ls)]
    step = w * (.7 if not rough else .55); t = step * .5
    while t < cum[-1]:
        i = min(np.searchsorted(cum, t) - 1, len(seg) - 1); i = max(i, 0)
        u = seg[i] / max(Ls[i], 1e-6); nrm = np.array([-u[1], u[0]])
        c = pts[i] + u * (t - cum[i])
        if rough:
            r = w * rng.uniform(.18, .3); c2 = c + nrm * rng.uniform(-.3, .3) * w
            cv.drawOval(skia.Rect(c2[0] - r, c2[1] - r * .75, c2[0] + r, c2[1] + r * .75), paint(stone * rng.uniform(.88, 1.08)))
            cv.drawOval(skia.Rect(c2[0] - r, c2[1] - r * .75, c2[0] + r, c2[1] + r * .75), paint(INK, .75, stroke=1.1))
        else:
            a, b = c - nrm * w * .48, c + nrm * w * .48
            stroke(cv, a, b, 1.0, rng, over=0, color=mix(stone, INK, .5), alpha=.6)
        t += step * rng.uniform(.8, 1.2)


STREET_STYLE = {   # borda, opacidade da borda, miolo
    'pedra': (mix(C('#a08a62'), INK, .35), .72, mix(C('#ebe0c2'), C('#dccca6'), .35)),
    'terra': (mix(C('#8c6f48'), INK, .3), .55, mix(C('#d9c193'), C('#c9ad7c'), .4)),
}


def streets(cv, items):
    """todas as ruas de uma vez: primeiro a borda de todas, depois o miolo de todas.
    Assim os cruzamentos se fundem, sem a borda de uma rua aparecer por cima da outra.
    items: lista de (pontos em px, largura em px, estilo 'pedra' ou 'terra')."""
    groups = {}
    for pts, w, style in items:
        groups.setdefault((round(w, 1), style), skia.Path()).addPath(_band(np.asarray(pts, float)))

    def st(p, c, a, ww):
        pt = paint(c, a, stroke=ww); pt.setStrokeCap(skia.Paint.kRound_Cap); pt.setStrokeJoin(skia.Paint.kRound_Join)
        cv.drawPath(p, pt)
    for (w, style), p in groups.items():
        st(p, STREET_STYLE[style][0], STREET_STYLE[style][1], w + 3.2)
    for (w, style), p in groups.items():
        st(p, STREET_STYLE[style][2], 1, w)


def plaza(cv, x, y, rx, ry, rng):
    """praça calçada em elipse, com borda de pedra."""
    p = skia.Path(); p.addOval(skia.Rect(x - rx, y - ry, x + rx, y + ry))
    cv.drawPath(p, paint(mix(C('#e8dcbc'), C('#f4ead0'), .4)))
    cv.save(); cv.clipPath(p, doAntiAlias=True)
    for r in np.arange(rx * .2, rx, 9):
        q = skia.Path(); q.addOval(skia.Rect(x - r, y - r * ry / rx, x + r, y + r * ry / rx))
        cv.drawPath(q, paint(mix(C('#b9a47f'), INK, .15), .22, stroke=1.))
    cv.restore()
    cv.drawPath(p, paint(mix(C('#b9a47f'), INK, .3), .8, stroke=2.4))


def stall(cv, x, y, s, rng, col):
    """barraca de feira: tampo de madeira e toldo listrado."""
    lw = max(1., s * .03)
    cast(cv, [(x - s * .35, y), (x + s * .35, y)], np.array([s * .3, s * .05]), a=.25)
    for px in (x - s * .3, x + s * .3):
        stroke(cv, (px, y), (px, y - s * .45), lw, rng, over=0, color=mix(P['wood'], INK, .3))
    tbl = [(x - s * .34, y - s * .12), (x + s * .34, y - s * .12), (x + s * .3, y - s * .2), (x - s * .3, y - s * .2)]
    fill(cv, tbl, P['wood'], rng, s, shift=False); outline(cv, tbl, lw * .8, rng, over=0)
    aw = [(x - s * .42, y - s * .4), (x + s * .42, y - s * .4), (x + s * .32, y - s * .62), (x - s * .32, y - s * .62)]
    ap = fill(cv, aw, col, rng, s, shift=False)
    cv.save(); cv.clipPath(ap, doAntiAlias=True)
    for t in np.linspace(-.42, .42, 7)[::2]:
        q = [(x + s * t, y - s * .4), (x + s * (t + .12), y - s * .4), (x + s * (t + .09), y - s * .62), (x + s * (t - .03), y - s * .62)]
        cv.drawPath(path_from(np.array(q), True), paint(P['wall'], .85))
    cv.restore()
    outline(cv, aw, lw, rng)
    for k in range(3):
        cx = x + s * rng.uniform(-.25, .25)
        cv.drawCircle(cx, y - s * .24, s * .04, paint(rng.choice([C('#c96b3c'), C('#d9b24a'), C('#8aa05a'), C('#b5473c')])))


def chapel(cv, x, y, s, rng):
    """capela: nave comprida com campanário quadrado de agulha na frente, à esquerda."""
    arch.house(cv, x + s * .14, y - s * .02, s * .62, rng, roof='ardósia', kind='long', timber=False, smoky=False, stone_base=True, chimney_=False)
    lw = max(1.1, s * .02)
    w, h = s * .17, s * .62
    tx = x - s * .16
    A, B = np.array([tx - w / 2, y + s * .02]), np.array([tx + w / 2, y + s * .02])
    dv = np.array([w * .5, -w * .28])
    cast(cv, [A, B, B + dv], np.array([s * .45, s * .06]), a=.3)
    wall_face(cv, B, B + dv, h, rng, s * .5, lw, shaded=True, merlons=False)
    wall_face(cv, A, B, h, rng, s * .5, lw, merlons=False)
    # janela do sino e porta
    bx, by = tx, y + s * .02 - h * .8
    bel = np.vstack([[(bx - w * .2, by + w * .32)], _arc(bx, by, w * .2, w * .2, 7, np.pi, 2 * np.pi), [(bx + w * .2, by + w * .32)]])
    fill(cv, bel, mix(INK, P['shd'], .3), rng, s, shift=False); ink(cv, bel, lw * .8, rng, taper=(0, 0), shade_side=False, smooth=False)
    cv.drawCircle(bx, by + w * .12, w * .07, paint(C('#d9b24a')))
    dr = np.vstack([[(tx - w * .16, y + s * .02)], _arc(tx, y + s * .02 - w * .42, w * .16, w * .16, 7, np.pi, 2 * np.pi), [(tx + w * .16, y + s * .02)]])
    fill(cv, dr, mix(P['wood'], INK, .35), rng, s, shift=False); ink(cv, dr, lw * .7, rng, taper=(0, 0), shade_side=False, smooth=False)
    # agulha
    At, Bt = A + [0, -h], B + [0, -h]; apex = (At + Bt + dv) / 2 + [0, -h * .75]
    rc = ROOF['ardósia']
    fill(cv, [Bt, Bt + dv, apex], mix(rc, SHD, .3), rng, s)
    fill(cv, [At - [w * .06, 0], Bt + [w * .06, 0], apex], mix(rc, P['warm'], .15), rng, s, light=.3)
    outline(cv, [At - [w * .06, 0], Bt + [w * .06, 0], Bt + dv, apex], lw, rng)
    stroke(cv, Bt + [w * .06, 0], apex, lw, rng, over=0)
    stroke(cv, apex, apex + [0, -s * .09], lw * 1.1, rng, over=0)
    stroke(cv, apex + [-s * .03, -s * .06], apex + [s * .03, -s * .06], lw, rng, over=0)


def watermill(cv, x, y, s, rng):
    """moinho d'água: casa de empena com a roda de pás na parede lateral, mergulhada no rio."""
    hs = s * .62
    arch.house(cv, x, y, hs, rng, roof='palha', kind='gable', timber=True, smoky=False, stone_base=True)
    lw = max(1.1, s * .02)
    cx, cy = x + hs * .64, y - hs * .12
    rx, ry = hs * .13, hs * .36
    # espuma onde a roda bate na água
    for k in range(5):
        cv.drawOval(skia.Rect(cx - rx * 2.2 + k * rx * .6, cy + ry * .55 + k % 2 * 2, cx - rx * 1.2 + k * rx * .7, cy + ry * .9 + k % 2 * 2), paint(P['foam'], .55))
    rim = skia.Path(); rim.addOval(skia.Rect(cx - rx, cy - ry, cx + rx, cy + ry))
    cv.drawPath(rim, paint(mix(P['wood'], SHD, .25)))
    inner = skia.Path(); inner.addOval(skia.Rect(cx - rx * .62, cy - ry * .62, cx + rx * .62, cy + ry * .62))
    cv.drawPath(inner, paint(mix(SHD, INK, .2), .55))
    for k in range(12):
        a = k * np.pi / 6 + .2
        p0 = np.array([cx + np.cos(a) * rx * .15, cy + np.sin(a) * ry * .15]); p1 = np.array([cx + np.cos(a) * rx, cy + np.sin(a) * ry])
        stroke(cv, p0, p1, lw * .7, rng, over=0, color=mix(P['wood'], INK, .4))
        q = np.array([cx + np.cos(a) * rx * 1.18, cy + np.sin(a) * ry * 1.18])
        stroke(cv, p1, q, lw * 1.6, rng, over=0, color=mix(P['wood'], INK, .2))
    cv.drawPath(rim, paint(INK, .9, stroke=lw * 1.1))
    cv.drawPath(inner, paint(INK, .6, stroke=lw * .7))
    cv.drawCircle(cx, cy, max(1.5, rx * .14), paint(INK))
