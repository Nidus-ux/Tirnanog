"""Peças do Reino de Aethra: o reino da magia elemental e da harmonia entre a cidade e a natureza.
O Colégio dos Quatro Elementos no centro e um santuário para cada elemento: a torre do Ar (a mais alta, com anéis
flutuando em volta da ponta), a torre do Fogo (braseiro aceso no alto), o zigurate da Terra (degraus de pedra
tomados de musgo) e a torre da Água (a fonte que dá origem ao riacho). Mesmo traço da arch.py."""
from core import *
from arch import fill, stroke, outline, cast, _arc, round_body, cone_roof, crown, win, door, face_stones, hatch, STONE, PLASTER, WOOD

BRANCA = mix(PLASTER, STONE, .25)
ELEM = {'fogo': (C('#e0602e'), C('#ffc65a')), 'agua': (C('#3f86c4'), C('#bfe6ff')),
        'terra': (C('#5f9c4a'), C('#d6f0a0')), 'ar': (C('#e8f0f6'), C('#ffffff'))}


def cristal(cv, x, y, h, rng, cores, lw, flutua=0.):
    """cristal facetado em pé (losango comprido), com halo; flutua acima de (x, y) se flutua > 0."""
    c0, c1 = cores; yb = y - flutua; w = h * .32
    cv.drawCircle(x, yb - h * .5, h * .9, paint(c1, .35, blur=h * .5))
    pts = np.array([(x, yb - h), (x + w, yb - h * .55), (x, yb), (x - w, yb - h * .55)])
    fill(cv, pts, mix(c0, c1, .35), rng, h * 4, shift=False, light=.45)
    fill(cv, np.array([pts[0], pts[1], pts[2], (x, yb - h * .5)]), mix(c0, INK, .15), rng, h * 4, shift=False, a=.55)
    stroke(cv, pts[3] + (w * .3, 0), pts[0] + (0, h * .15), lw * .6, rng, over=0, color=C('#ffffff'), alpha=.85)
    outline(cv, pts, lw * .8, rng)
    if flutua > 0:
        cv.drawOval(skia.Rect(x - w * 1.2, y - w * .25, x + w * 1.2, y + w * .25), paint(c1, .4, blur=w * .3))


def _base(cv, x, y, r, rng, s, lw):
    """plataforma redonda de pedra com degrau."""
    for k, (rr, dy) in enumerate(((1., 0), (.82, -s * .025))):
        rect = skia.Rect(x - r * rr, y + dy - r * rr * .3, x + r * rr, y + dy + r * rr * .3)
        cv.drawOval(rect.makeOffset(0, s * .02), paint(mix(STONE, SHD, .5)))
        cv.drawOval(rect, paint(mix(BRANCA, STONE, .3 + .2 * k))); cv.drawOval(rect, paint(INK, .85, stroke=lw * .7))


def torre_ar(cv, x, y, s, rng):
    """torre do Ar: a mais alta e fina, de pedra clara, com galerias abertas, flâmulas brancas ao vento e três
    anéis flutuando em volta do cristal da ponta."""
    lw = max(1.1, s * .014)
    cast(cv, [(x - s * .1, y), (x + s * .1, y)], np.array([s * .5, s * .1]), a=.25)
    _base(cv, x, y, s * .16, rng, s, lw)
    rx = s * .085; h = s * 1.05
    rt, ry = round_body(cv, x, y - s * .02, rx, h, rng, s, lw, col=BRANCA, taper=.3, courses=True, slits=3)
    top = y - s * .02 - h
    for f in (.35, .7):                                          # galerias em balanço
        yy = y - s * .02 - h * f; rr = rx * (1 - .3 * f) * 1.35
        cv.drawOval(skia.Rect(x - rr, yy - rr * .3, x + rr, yy + rr * .3), paint(BRANCA)); cv.drawOval(skia.Rect(x - rr, yy - rr * .3, x + rr, yy + rr * .3), paint(INK, .85, stroke=lw * .7))
    ap = cone_roof(cv, x, top, rt, rng, s, lw, roof='ardósia', hgt=rt * 3.2)
    cristal(cv, ap[0], ap[1] - s * .05, s * .11, rng, ELEM['ar'], lw, flutua=s * .03)
    cc = ap + (0, -s * .1)
    for k, (rr, inc) in enumerate(((.13, .3), (.18, .25), (.23, .2))):  # anéis em volta da ponta
        rect = skia.Rect(cc[0] - s * rr, cc[1] - s * rr * inc + k * s * .03, cc[0] + s * rr, cc[1] + s * rr * inc + k * s * .03)
        a_ = skia.Path(); a_.addArc(rect, 200 + k * 25, 300)
        cv.drawPath(a_, paint(C('#ffffff'), .8, stroke=lw * .9)); cv.drawPath(a_, paint(mix(C('#8fb0c8'), INK, .3), .6, stroke=lw * .35))
    for k, f in enumerate((.32, .67)):                           # flâmulas compridas ao vento, ondulando
        p = np.array([x + rx * (1 - .3 * f) * 1.3, y - s * .02 - h * f])
        t = np.linspace(0, 1, 14); L = s * .2; wv = np.sin(t * np.pi * 2.2 + k) * s * .012
        topo = np.c_[p[0] + t * L, p[1] + wv - t * s * .01]; baixo = np.c_[p[0] + t * L, p[1] + wv + s * .028 * (1 - t) + s * .002]
        q = np.vstack([topo, baixo[::-1]])
        fill(cv, q, C('#f4f6f8'), rng, s, shift=False); outline(cv, q, lw * .6, rng)
    win(cv, (x, y - s * .02 - h * .15), s * .025, s * .06, rng, s, arch=True, shutters=False, lw=lw * .7, lit=False)


def torre_fogo(cv, x, y, s, rng):
    """torre do Fogo: robusta, de pedra avermelhada com faixas escuras, ameias e o braseiro sempre aceso no alto."""
    lw = max(1.1, s * .015)
    pedra = mix(STONE, C('#c27a5a'), .35)
    cast(cv, [(x - s * .14, y), (x + s * .14, y)], np.array([s * .4, s * .09]), a=.28)
    _base(cv, x, y, s * .2, rng, s, lw)
    rx = s * .12; h = s * .55
    rt, ry = round_body(cv, x, y - s * .02, rx, h, rng, s, lw, col=pedra, taper=.12, courses=True, slits=2, band=.35)
    top = y - s * .02 - h
    crown(cv, x, top, rt, rng, s, lw, col=pedra)
    yb = top - s * .08                                           # braseiro: taça de bronze e as chamas
    bowl = np.vstack([_arc(x, yb, rt * .8, rt * .3, 12, 0, np.pi), [(x - rt * .8, yb)]])
    cv.drawCircle(x, yb - s * .12, s * .2, paint(C('#ff9a3c'), .4, blur=s * .12))
    for k, (dx, hh, c) in enumerate(((-.35, .22, '#d9482a'), (.3, .2, '#d9482a'), (0, .3, '#ef7a2e'), (-.12, .2, '#ffb347'), (.12, .17, '#ffd36b'))):
        bx = x + rt * dx; fw = rt * (.45 if k < 3 else .3)
        fl = np.array([(bx - fw, yb), (bx - fw * .6, yb - s * hh * .45), (bx - fw * .15, yb - s * hh * .7), (bx + fw * .1, yb - s * hh), (bx + fw * .35, yb - s * hh * .55), (bx + fw, yb)])
        fl = catmull(fl, False, 4)
        cv.drawPath(path_from(np.vstack([fl, [(bx, yb + s * .01)]]), True), paint(C(c)))
    fill(cv, bowl, mix(C('#b5803a'), INK, .1), rng, s, shift=False, light=.35); outline(cv, bowl, lw, rng)
    stroke(cv, (x - rt * .8, yb), (x + rt * .8, yb), lw, rng, over=0)
    for k in range(6):                                           # brasas subindo
        cv.drawCircle(x + rng.normal(0, rt * .6), yb - s * rng.uniform(.3, .5), max(1., s * .007), paint(C('#ffcf5a'), .9))
    door(cv, (x, y - s * .02 + ry * .9), s * .05, s * .09, rng, s, lw=lw)
    for k, sx in enumerate((-1, 1)):                             # estandartes vermelhos
        p = np.array([x + sx * rx * .55, top + s * .1])
        q = np.array([p, p + (s * .045, 0), p + (s * .045, s * .14), p + (s * .022, s * .11), p + (0, s * .14)])
        fill(cv, q, C('#b3322c'), rng, s, shift=False); outline(cv, q, lw * .6, rng)
        cv.drawCircle(p[0] + s * .022, p[1] + s * .05, s * .012, paint(C('#ffc65a')))


def zigurate(cv, x, y, s, rng):
    """santuário da Terra: zigurate de quatro degraus de pedra, escadaria no meio, musgo e trepadeiras descendo,
    árvores no alto e um cristal verde no topo."""
    from veg import tree
    lw = max(1.1, s * .015)
    pedra = mix(STONE, C('#a49572'), .4)
    cast(cv, [(x - s * .4, y), (x + s * .4, y), (x + s * .5, y - s * .15)], np.array([s * .4, s * .08]), a=.3)
    dv = np.array([s * .1, -s * .06])
    W, H = s * .4, s * .09
    yy = y
    for k in range(4):
        w = W * (1 - .2 * k); A = np.array([x - w, yy]); B = np.array([x + w, yy])
        side = [B, B + dv * (1 - .15 * k), B + dv * (1 - .15 * k) + (0, -H), B + (0, -H)]
        sp = fill(cv, side, mix(pedra, SHD, .4), rng, s); hatch(cv, sp, np.radians(-60), max(2.4, s * .02), lw * .4, rng, alpha=.4)
        front = [A, B, B + (0, -H), A + (0, -H)]
        fp = fill(cv, front, pedra, rng, s)
        face_stones(cv, A, B - A, (0, -H), rng, s, lw * .35, density=.6, course=s * .03, clip=fp)
        cv.save(); cv.clipPath(fp, doAntiAlias=True)            # musgo caindo dos degraus
        for j in range(int(w / s * 14)):
            mx = A[0] + rng.uniform(0, 2 * w); mh = H * rng.uniform(.2, .8)
            cv.drawOval(skia.Rect(mx - s * .02, yy - H - mh * .3, mx + s * .02, yy - H + mh), paint(mix(P['fmd'], P['flt'], rng.uniform(0, .5)), .85))
        cv.restore()
        outline(cv, front, lw, rng); outline(cv, side, lw * .9, rng)
        top = [A + (0, -H), B + (0, -H), B + dv * (1 - .15 * k) + (0, -H), A + dv * (1 - .15 * k) + (0, -H)]
        fill(cv, top, mix(P['meadow'], P['flt'], .3), rng, s, shift=False); outline(cv, top, lw * .7, rng)
        yy -= H
    # escadaria no meio da frente
    st = np.array([(x - s * .06, y), (x + s * .06, y), (x + s * .04, yy + s * .01), (x - s * .04, yy + s * .01)])
    fill(cv, st, mix(pedra, P['wall'], .4), rng, s, shift=False)
    for k in range(12):
        t = k / 12; ys_ = y + (yy - y) * t; hw = s * (.06 - .02 * t)
        stroke(cv, (x - hw, ys_), (x + hw, ys_), lw * .45, rng, over=0, alpha=.7)
    outline(cv, st, lw * .8, rng)
    for sx in (-1, 1):                                           # árvores no último degrau
        tree(cv, x + sx * W * .38, yy - s * .01, s * .07, rng, tint='clara', shape='redonda', shadow=False, trunk=True)
    yc = yy + dv[1] * .4
    _base(cv, x + dv[0] * .4, yc, s * .07, rng, s, lw)
    cristal(cv, x + dv[0] * .4, yc - s * .02, s * .13, rng, ELEM['terra'], lw)


def torre_agua(cv, x, y, s, rng):
    """torre da Água: torre redonda de pedra clara com cúpula azul e cristal; de uma bica na frente cai a água
    numa bacia que transborda para o lago (a fonte do riacho)."""
    lw = max(1.1, s * .015)
    cast(cv, [(x - s * .1, y), (x + s * .1, y)], np.array([s * .35, s * .07]), a=.25)
    rx = s * .14; h = s * .5
    rt, ry = round_body(cv, x, y, rx, h, rng, s, lw, col=BRANCA, taper=.1, courses=True, slits=2, band=.5)
    top = y - h
    th = np.linspace(np.pi, 0, 16); R = rt * 1.12
    dome = np.c_[x + np.cos(th) * R, top - np.sin(th) * R * .95]
    fill(cv, np.vstack([dome, [(x + R, top), (x - R, top)]]), C('#4f86b8'), rng, s, light=.35)
    for f in (.35, .7):
        stroke(cv, (x - R * f, top - R * .3 * (1 - f)), (x - R * f * .3, top - R * .9), lw * .5, rng, over=0, color=C('#bfe0f5'), alpha=.6)
    outline(cv, np.vstack([dome, [(x - R, top)]]), lw, rng)
    cv.drawOval(skia.Rect(x - R, top - R * .3, x + R, top + R * .3), paint(mix(C('#4f86b8'), INK, .4), .7, stroke=lw * .8))
    cristal(cv, x, top - R * .95, s * .1, rng, ELEM['agua'], lw)
    by = top + h * .38                                           # bica com cabeça de peixe e a queda d'água
    cv.drawCircle(x - rx * .35, by, s * .02, paint(mix(STONE, INK, .2)))
    cv.drawCircle(x - rx * .35, by, s * .03, paint(mix(STONE, INK, .2))); cv.drawCircle(x - rx * .35, by, s * .03, paint(INK, .8, stroke=lw * .6))
    fall = np.array([(x - rx * .5, by + s * .015), (x - rx * .2, by + s * .015), (x - rx * .12, y + s * .05), (x - rx * .6, y + s * .05)])
    fill(cv, fall, C('#bfe6ff'), rng, s, shift=False, a=.9)
    for k in range(3):
        stroke(cv, (x - rx * (.42 - .05 * k), by + s * .02), (x - rx * (.4 - .05 * k), y + s * .03), lw * .4, rng, over=0, color=C('#ffffff'), alpha=.7)
    bowl = skia.Rect(x - rx * 1.1, y + s * .02, x + rx * .4, y + s * .1)
    cv.drawOval(bowl, paint(mix(BRANCA, STONE, .3))); cv.drawOval(bowl.makeInset(s * .01, s * .008), paint(C('#7fb7e0')))
    cv.drawOval(bowl, paint(INK, .85, stroke=lw * .7))
    win(cv, (x + rx * .3, top + h * .3), s * .025, s * .06, rng, s, arch=True, shutters=False, lw=lw * .7, lit=False)


def colegio(cv, x, y, s, rng):
    """Colégio dos Quatro Elementos: salão redondo de pedra clara com cúpula de cobre verde e janelas em arco, quatro
    torrinhas com as cores dos elementos e, no meio, a torre alta com o grande cristal das quatro cores."""
    lw = max(1.3, s * .013)
    cast(cv, [(x - s * .45, y), (x + s * .45, y), (x + s * .55, y - s * .2)], np.array([s * .55, s * .1]), a=.3)
    _base(cv, x, y + s * .02, s * .5, rng, s, lw)
    def torrinha(tx, ty, elem):
        rt, _ = round_body(cv, tx, ty, s * .05, s * .3, rng, s, lw * .9, col=BRANCA, taper=.05, courses=True, slits=1)
        ap = cone_roof(cv, tx, ty - s * .3, rt, rng, s, lw * .9, roof='cobre', hgt=rt * 2.6)
        cristal(cv, ap[0], ap[1] - s * .01, s * .05, rng, ELEM[elem], lw * .7)
    torrinha(x - s * .3, y - s * .14, 'terra'); torrinha(x + s * .3, y - s * .14, 'ar')   # as de trás
    rx = s * .32; h = s * .22
    rt, ry = round_body(cv, x, y, rx, h, rng, s, lw, col=BRANCA, taper=.02, courses=True, slits=0)
    for a in np.linspace(.25, np.pi - .25, 6):
        win(cv, (x + np.cos(a) * rx * .9, y - h * .5 + np.sin(a) * ry * .85), s * .03 * (.4 + .6 * np.sin(a)), s * .08, rng, s, arch=True, shutters=False, lw=lw * .6, lit=bool(rng.random() < .5))
    door(cv, (x, y + ry * .95), s * .07, s * .12, rng, s, lw=lw)
    top = y - h; R = rt * 1.08
    th = np.linspace(np.pi, 0, 20)
    dome = np.c_[x + np.cos(th) * R, top - np.sin(th) * R * .45]
    dp = fill(cv, np.vstack([dome, [(x - R, top)]]), C('#5f9c8c'), rng, s, light=.35)
    cv.save(); cv.clipPath(dp, doAntiAlias=True)
    for t in np.linspace(-.8, .8, 7):
        stroke(cv, (x + R * t, top), (x + R * t * .2, top - R * .45), lw * .45, rng, over=0, color=mix(C('#5f9c8c'), INK, .4), alpha=.6)
    cv.restore()
    outline(cv, np.vstack([dome, [(x - R, top)]]), lw, rng)
    # torre do meio e o cristal das quatro cores
    tr, _ = round_body(cv, x, top - R * .3, s * .08, s * .42, rng, s, lw, col=BRANCA, taper=.08, courses=True, slits=2)
    tt = top - R * .3 - s * .42
    crown(cv, x, tt, tr, rng, s, lw, col=BRANCA)
    cy = tt - s * .14
    cv.drawCircle(x, cy, s * .2, paint(C('#fff6d8'), .35, blur=s * .12))
    for k, (e, ang) in enumerate(zip(('terra', 'agua', 'fogo', 'ar'), (-.9, -.3, .3, .9))):
        c0, c1 = ELEM[e]; w = s * .045
        px_ = x + ang * s * .045
        pts = np.array([(px_, cy - s * .19 + abs(ang) * s * .04), (px_ + w, cy - s * .07), (px_, cy + s * .03), (px_ - w, cy - s * .07)])
        fill(cv, pts, mix(c0, c1, .3), rng, s, shift=False, light=.45); outline(cv, pts, lw * .6, rng)
    cv.drawOval(skia.Rect(x - s * .1, tt - s * .05, x + s * .1, tt - s * .01), paint(C('#fff6d8'), .5, blur=s * .02))
    torrinha(x - s * .36, y + s * .06, 'fogo'); torrinha(x + s * .36, y + s * .06, 'agua')   # as da frente


def praca(cv, x, y, rx, ry, rng, s=80.):
    """praça dos elementos: calçamento claro em anéis com um mosaico de quatro cores (terra, água, fogo, ar) e, no
    meio, um círculo de pedra com a rosa dos elementos."""
    lw = max(1., s * .016)
    p = skia.Path(); p.addOval(skia.Rect(x - rx, y - ry, x + rx, y + ry))
    cv.drawPath(p, paint(mix(C('#ece4cc'), C('#f6f0de'), .4)))
    cv.save(); cv.clipPath(p, doAntiAlias=True)
    for r in np.arange(rx * .3, rx, s * .06):
        q = skia.Path(); q.addOval(skia.Rect(x - r, y - r * ry / rx, x + r, y + r * ry / rx))
        cv.drawPath(q, paint(mix(C('#c9b98f'), INK, .1), .25, stroke=lw * .5))
    for k, e in enumerate(('ar', 'fogo', 'agua', 'terra')):      # quatro pétalas, uma por direção
        a = -np.pi / 2 + k * np.pi / 2
        for j, (r0, r1, w) in enumerate(((.25, .78, .22), (.3, .62, .12))):
            pts = np.array([(x + np.cos(a - w) * rx * r0, y + np.sin(a - w) * ry * r0), (x + np.cos(a) * rx * r1, y + np.sin(a) * ry * r1),
                            (x + np.cos(a + w) * rx * r0, y + np.sin(a + w) * ry * r0), (x + np.cos(a) * rx * r0 * .6, y + np.sin(a) * ry * r0 * .6)])
            cor = ELEM[e][j] if e != 'ar' else (C('#b9cbd9'), C('#f4f8fb'))[j]
            cv.drawPath(path_from(pts, True), paint(cor)); cv.drawPath(path_from(pts, True), paint(mix(cor, INK, .5), .7, stroke=lw * .5))
    cv.restore()
    c = skia.Rect(x - rx * .22, y - ry * .22, x + rx * .22, y + ry * .22)
    cv.drawOval(c, paint(mix(STONE, PLASTER, .5))); cv.drawOval(c, paint(INK, .85, stroke=lw * .7))
    cv.drawPath(p, paint(mix(C('#b9a47f'), INK, .3), .8, stroke=lw * 1.3))
