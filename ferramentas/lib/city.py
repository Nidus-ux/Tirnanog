"""Peças das cidades desenhadas à mão: muralha, torres, portão, cais e molhe, ruas, praça, barracas,
capela, moinho d'água e as peças de ruína (alicerces, colunata, cratera).
Mesmo traço da arch.py (luz do noroeste, nanquim que passa do canto, aquarela fora de registro)."""
from core import *
import arch
from arch import wall_face, tower_part, fill, stroke, outline, cast, _arc, STONE, ROOF, PLASTER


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


def foundation(cv, x, y, w, d, rng, s):
    """alicerce de casa desaparecida: contorno baixo de pedra, com falhas, visto de cima em 3/4."""
    lw = max(1., s * .02)
    dv = np.array([d * .55, -d * .45])
    q = np.array([(x - w / 2, y), (x + w / 2, y), (x + w / 2, y) + dv, (x - w / 2, y) + dv])
    fp = path_from(q, True)
    cv.drawPath(fp, paint(mix(P['dry'], SHD, .25), .35))
    hh = max(2., s * .05)
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        n = max(2, int(np.hypot(*(b - a)) / (s * .08)))
        for k in range(n):
            if rng.random() < .22: continue
            p0 = a + (b - a) * k / n; p1 = a + (b - a) * (k + .9) / n
            h_ = hh * rng.uniform(.5, 1.3)
            blk = [p0, p1, p1 + [0, -h_], p0 + [0, -h_]]
            fill(cv, blk, mix(STONE, P['warm'], .1) * rng.uniform(.9, 1.05), rng, s, shift=False)
            outline(cv, blk, lw * .7, rng, over=0)


def colonnade(cv, x, y, s, rng, n=6):
    """colunata quebrada: base de degraus, colunas de alturas diferentes, um pedaço de arquitrave e tambores caídos."""
    lw = max(1.1, s * .02)
    W = s * .9; base = [(x - W / 2, y), (x + W / 2, y), (x + W / 2 + s * .08, y - s * .05), (x - W / 2 + s * .08, y - s * .05)]
    cast(cv, [(x - W / 2, y), (x + W / 2, y)], np.array([s * .35, s * .05]), a=.25)
    fill(cv, [(x - W / 2, y), (x + W / 2, y), (x + W / 2, y - s * .05), (x - W / 2, y - s * .05)], mix(STONE, P['warm'], .15), rng, s)
    fill(cv, base[3:] + base[2:3] + [(x + W / 2 + s * .08, y - s * .09), (x - W / 2 + s * .08, y - s * .09)], mix(STONE, P['warm'], .3), rng, s, light=.3)
    outline(cv, [(x - W / 2, y), (x + W / 2, y), (x + W / 2 + s * .08, y - s * .09), (x - W / 2 + s * .08, y - s * .09)], lw, rng)
    cw = s * .07
    hs = []
    for i in range(n):
        cx = x - W / 2 + s * .1 + i * (W - s * .12) / (n - 1)
        full = s * .62
        h = full if rng.random() < .45 else full * rng.uniform(.15, .75)
        hs.append((cx, h))
        col_ = [(cx - cw / 2, y - s * .07), (cx + cw / 2, y - s * .07), (cx + cw / 2, y - s * .07 - h), (cx - cw / 2, y - s * .07 - h)]
        fill(cv, col_, mix(PLASTER, STONE, .35), rng, s, shift=False)
        cv.save(); cv.clipPath(path_from(np.array(col_), True), doAntiAlias=True)
        for t in (-.25, .05, .3):
            stroke(cv, (cx + cw * t, y - s * .07), (cx + cw * t, y - s * .07 - h), lw * .4, rng, over=0, color=mix(STONE, INK, .4), alpha=.55)
        cv.drawRect(skia.Rect(cx + cw * .15, y - s * .07 - h, cx + cw / 2, y - s * .07), paint(SHD, .25))
        cv.restore()
        top = [(cx - cw / 2, y - s * .07 - h), (cx - cw * .1, y - s * .07 - h - cw * rng.uniform(.1, .5)), (cx + cw / 2, y - s * .07 - h)]
        outline(cv, col_[:2] + [top[2], top[1], top[0]], lw * .8, rng)
        if h == full:
            cap = [(cx - cw * .8, y - s * .07 - h), (cx + cw * .8, y - s * .07 - h), (cx + cw * .8, y - s * .07 - h - cw * .5), (cx - cw * .8, y - s * .07 - h - cw * .5)]
            fill(cv, cap, mix(PLASTER, STONE, .25), rng, s, shift=False); outline(cv, cap, lw * .8, rng, over=0)
    full_ = [c for c, h in hs if h == s * .62]
    if len(full_) >= 2 and full_[1] - full_[0] < W * .45:
        a, b = full_[0], full_[1]; yt = y - s * .07 - s * .62 - cw * .5
        arc_ = [(a - cw, yt), (b + cw, yt), (b + cw, yt - s * .08), (a - cw, yt - s * .08)]
        fill(cv, arc_, mix(PLASTER, STONE, .3), rng, s); outline(cv, arc_, lw, rng)
    for k in range(3):                              # tambores caídos
        px = x + rng.uniform(-W * .6, W * .6); py = y + s * rng.uniform(.04, .16); r = cw * .55
        drum = [(px - r * 1.6, py - r), (px + r * 1.6, py - r), (px + r * 1.6, py + r * .2), (px - r * 1.6, py + r * .2)]
        fill(cv, drum, mix(PLASTER, STONE, .4), rng, s, shift=False); outline(cv, drum, lw * .7, rng, over=0)
        cv.drawOval(skia.Rect(px + r * 1.2, py - r, px + r * 2, py + r * .2), paint(mix(STONE, SHD, .3)))
        cv.drawOval(skia.Rect(px + r * 1.2, py - r, px + r * 2, py + r * .2), paint(INK, .8, stroke=lw * .6))


def crater(cv, x, y, r, rng):
    """cratera do cataclismo: borda de terra revirada, fundo cinza-arroxeado, rachaduras em raio e estilhaços de cristal."""
    lw = max(1.2, r * .025)
    ry = r * .62
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    wob = 1 + .07 * np.sin(3 * ang + rng.uniform(0, 6)) + .05 * np.sin(5 * ang + rng.uniform(0, 6)) + rng.normal(0, .02, len(ang))
    rim = np.c_[x + np.cos(ang) * r * wob, y + np.sin(ang) * ry * wob]
    rimO = np.c_[x + np.cos(ang) * r * wob * 1.18, y + np.sin(ang) * ry * wob * 1.2]
    for k in range(16):                             # rachaduras saindo da borda
        a = rng.uniform(0, 2 * np.pi); L = r * rng.uniform(.4, 1.1)
        p = [(x + np.cos(a) * r * 1.1, y + np.sin(a) * ry * 1.1)]
        for j in range(4):
            a += rng.normal(0, .3); q = p[-1]
            p.append((q[0] + np.cos(a) * L / 4, q[1] + np.sin(a) * L / 4 * .62))
        ink(cv, p, lw * rng.uniform(1., 1.8), rng, taper=(.05, .95), shade_side=False, color=mix(INK, C('#4a3f55'), .3), alpha=.75)
    op = path_from(rimO, True); ip = path_from(rim, True)
    cv.drawPath(op, paint(mix(C('#bdb29c'), C('#d9cfb8'), .4), .95))      # anel de terra revirada
    cv.save(); cv.clipPath(op, doAntiAlias=True)
    for k in range(int(r / 2)):
        a = rng.uniform(0, 2 * np.pi); rr = rng.uniform(1.02, 1.16)
        px, py = x + np.cos(a) * r * rr, y + np.sin(a) * ry * rr
        cv.drawCircle(px, py, rng.uniform(.8, 2.) * lw, paint(mix(C('#8d8270'), INK, .2), .6))
    cv.restore()
    cv.drawPath(ip, paint(C('#8f889a')))
    cv.save(); cv.clipPath(ip, doAntiAlias=True)
    # parede de dentro: o lado de cima (noroeste) fica na sombra, o de baixo recebe luz
    cv.drawOval(skia.Rect(x - r * 1.05, y - ry * 1.3, x + r * .85, y + ry * .2), paint(C('#5b5266'), .7, blur=r * .18))
    cv.drawOval(skia.Rect(x - r * .5, y + ry * .25, x + r * 1.1, y + ry * 1.25), paint(C('#c2bace'), .55, blur=r * .15))
    cv.drawOval(skia.Rect(x - r * .45, y - ry * .3, x + r * .5, y + ry * .45), paint(C('#6f6782'), .5, blur=r * .1))
    for t in (.78, .55):                            # degraus de terra na parede
        cv.drawPath(path_from(np.c_[x + np.cos(ang) * r * wob * t, y + np.sin(ang) * ry * wob * t + ry * (1 - t) * .25], True), paint(mix(C('#3b3445'), INK, .2), .35, stroke=lw * .8))
    cv.restore()
    ink(cv, rim, lw * 1.7, rng, closed=True, var=.35, shade_side=False)
    cv.drawPath(op, paint(INK, .35, stroke=lw * .8))
    # estilhaços de cristal estelar no fundo
    for k in range(8):
        a = rng.uniform(0, 2 * np.pi); rr = rng.uniform(0, .45)
        px, py = x + np.cos(a) * r * rr, y + np.sin(a) * ry * rr + ry * .1
        hgt = r * rng.uniform(.1, .24); w_ = hgt * .3; tilt = rng.normal(0, .35)
        sh = np.array([(px - w_, py), (px + w_, py), (px + w_ * .3 + tilt * hgt, py - hgt)])
        col = C('#bfe3f0') if k % 2 else C('#d6c8f2')
        cv.drawPath(path_from(sh, True), paint(C('#e8f6ff'), .35, blur=hgt * .6))
        fill(cv, sh, col, rng, r, shift=False, light=.35)
        outline(cv, sh, lw * .6, rng, over=0)


def arena(cv, x, y, rx, ry, h, rng):
    """arena de provas: anel oval de pedra com duas fileiras de arcos, arquibancadas descendo até a areia."""
    lw = max(1.3, rx * .012)
    n = 72
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    bot = np.c_[x + np.cos(ang) * rx, y + np.sin(ang) * ry]
    top = bot - [0, h]
    cast(cv, [(x - rx, y), (x + rx, y)], np.array([rx * .35, ry * .12]), a=.3)
    # parede de fora, metade da frente
    fr = ang <= np.pi
    face = np.vstack([bot[fr], top[fr][::-1]])
    fill(cv, face, mix(STONE, P['warm'], .2), rng, rx)
    cv.save(); cv.clipPath(path_from(face, True), doAntiAlias=True)
    for row, (f0, f1) in enumerate(((.12, .48), (.56, .9))):          # duas fileiras de arcos
        for k in range(26):
            a = (k + .5) / 26 * np.pi
            c, sn = np.cos(a), np.sin(a)
            w = rx * .045 * sn ** .5
            if w < 1.2: continue
            px = x + c * rx; py0 = y + sn * ry
            yb, yt = py0 - h * f0, py0 - h * f1
            arch_ = np.vstack([[(px - w, yb)], _arc(px, yt + w, w, w * .9, 7, np.pi, 2 * np.pi), [(px + w, yb)]])
            shade = .55 + .35 * max(0, c)
            cv.drawPath(path_from(arch_, True), paint(mix(SHD, INK, .35), shade))
        yy = np.c_[bot[fr][:, 0], bot[fr][:, 1] - h * (.52 if row == 0 else .95)]
        cv.drawPath(path_from(yy, False), paint(mix(STONE, INK, .45), .7, stroke=lw * .8))
    for xs_, a_ in ((x + rx * .25, .0), (x + rx, .3)):                 # sombra no lado leste
        pass
    g = skia.GradientShader.MakeLinear([skia.Point(x, 0), skia.Point(x + rx, 0)], [col4(SHD, 0).toColor(), col4(SHD, .45).toColor()])
    pt = skia.Paint(AntiAlias=True); pt.setShader(g); cv.drawRect(skia.Rect(x, y - h - ry, x + rx * 1.05, y + ry + 2), pt)
    cv.restore()
    ink(cv, np.vstack([bot[fr], top[fr][::-1]]), lw * 1.3, rng, closed=True, var=.25, smooth=False)
    # topo e arquibancadas
    tp = path_from(top, True)
    cv.drawPath(tp, paint(mix(STONE, P['warm'], .35)))
    cv.save(); cv.clipPath(tp, doAntiAlias=True)
    for t in np.linspace(.92, .58, 6):
        ring = np.c_[x + np.cos(ang) * rx * t, y - h + np.sin(ang) * ry * t + h * (1 - t) * .55]
        cv.drawPath(path_from(ring, True), paint(mix(STONE, P['warm'], .1) * (.9 + .1 * t)))
        cv.drawPath(path_from(ring, True), paint(mix(STONE, INK, .5), .55, stroke=lw * .7))
    fl = .52
    sand = np.c_[x + np.cos(ang) * rx * fl, y - h + np.sin(ang) * ry * fl + h * (1 - fl) * .55]
    cv.drawPath(path_from(sand, True), paint(C('#e3cf9f')))
    cv.drawOval(skia.Rect(x - rx * .5, y - h - ry * .55 + h * .26, x + rx * .5, y - h + h * .26), paint(SHD, .25, blur=rx * .06))
    cv.drawPath(path_from(sand, True), paint(INK, .8, stroke=lw))
    cv.drawOval(skia.Rect(x - rx * .9, y - h - ry * 1.05, x + rx * .9, y - h + ry * .1), paint(SHD, .3, blur=rx * .1))   # sombra da parede norte
    cv.restore()
    ink(cv, top, lw * 1.2, rng, closed=True, var=.25, smooth=False, shade_side=False)
    for k in range(6):                                              # mastros com flâmulas no topo
        a = np.pi + (k + .5) / 6 * np.pi
        px, py = x + np.cos(a) * rx * .98, y - h + np.sin(a) * ry * .98
        stroke(cv, (px, py), (px, py - h * .45), lw * .8, rng, over=0)
        arch.flag(cv, np.array([px, py - h * .45]), rx * .5, rng, col=[C('#b5473c'), C('#d9b24a'), C('#58698c')][k % 3])


def guildhall(cv, x, y, s, rng):
    """sede da guilda de aventureiros: salão comprido de dois pisos, torre do sino, brasão de espadas cruzadas e estandartes."""
    lw = max(1.1, s * .02)
    arch.house(cv, x + s * .2, y, s * .78, rng, roof='telha', kind='long', timber=True, smoky=True, stone_base=True)
    tower_part(cv, x - s * .26, y + s * .01, s * .11, s * .62, rng, s * .8, lw, roof='telha', cone=True, flag_=True)
    # brasão na fachada: escudo com duas espadas cruzadas
    cx, cy = x + s * .15, y - s * .3
    sh = np.array([(cx - s * .06, cy - s * .06), (cx + s * .06, cy - s * .06), (cx + s * .06, cy + s * .01), (cx, cy + s * .07), (cx - s * .06, cy + s * .01)])
    fill(cv, sh, C('#a3473b'), rng, s, shift=False); outline(cv, sh, lw * .8, rng, over=0)
    for d_ in (-1, 1):
        stroke(cv, (cx - d_ * s * .05, cy + s * .05), (cx + d_ * s * .05, cy - s * .06), lw * .9, rng, over=0, color=C('#eef0f2'))
    # estandartes pendurados
    for k, px in enumerate((x - s * .05, x + s * .42)):
        b = [(px - s * .03, y - s * .42), (px + s * .03, y - s * .42), (px + s * .03, y - s * .24), (px, y - s * .21), (px - s * .03, y - s * .24)]
        fill(cv, b, [C('#58698c'), C('#d9b24a')][k], rng, s, shift=False); outline(cv, b, lw * .6, rng, over=0)


def training_yard(cv, x, y, w, d, rng, s):
    """campo de treino: pátio de terra cercado, bonecos de palha e alvos de tiro."""
    lw = max(1., s * .02)
    q = np.array([(x - w / 2, y), (x + w / 2, y), (x + w / 2 + d * .4, y - d), (x - w / 2 + d * .4, y - d)])
    cv.drawPath(path_from(q, True), paint(mix(C('#c9ad7c'), C('#b89a6a'), .4)))
    for k in range(int(w / 4)):
        px, py = x + rng.uniform(-w / 2, w / 2) + rng.uniform(0, d * .4), y - rng.uniform(0, d)
        cv.drawOval(skia.Rect(px - 3, py - 1, px + 3, py + 1), paint(mix(C('#a88a5a'), INK, .1), .4))
    for a, b in zip(q, np.roll(q, -1, axis=0)):                     # cerca de mourões
        n = max(2, int(np.hypot(*(b - a)) / (s * .09)))
        for k in range(n + 1):
            p = a + (b - a) * k / n
            stroke(cv, p, p + [0, -s * .06], lw * .9, rng, over=0, color=mix(P['wood'], INK, .35))
        stroke(cv, a + [0, -s * .045], b + [0, -s * .045], lw * .7, rng, over=0, color=mix(P['wood'], INK, .3))
    for k in range(4):                                              # bonecos de palha
        px, py = x - w * .3 + k * w * .17 + d * .25, y - d * .6
        stroke(cv, (px, py), (px, py - s * .14), lw, rng, over=0, color=mix(P['wood'], INK, .4))
        stroke(cv, (px - s * .045, py - s * .1), (px + s * .045, py - s * .1), lw, rng, over=0, color=mix(P['wood'], INK, .4))
        cv.drawCircle(px, py - s * .16, s * .025, paint(C('#d9c08a'))); cv.drawCircle(px, py - s * .16, s * .025, paint(INK, .8, stroke=lw * .6))
    for k in range(2):                                              # alvos
        px, py = x + w * .3 + k * w * .12 + d * .3, y - d * .45
        stroke(cv, (px, py), (px, py - s * .07), lw * .8, rng, over=0)
        for r_, c_ in ((.05, '#eef0f2'), (.035, '#b5473c'), (.018, '#eef0f2'), (.008, '#b5473c')):
            cv.drawOval(skia.Rect(px - s * r_, py - s * .1 - s * r_, px + s * r_, py - s * .1 + s * r_), paint(C(c_)))
        cv.drawOval(skia.Rect(px - s * .05, py - s * .15, px + s * .05, py - s * .05), paint(INK, .8, stroke=lw * .6))
