"""Peças de Grande Eldarya: casas-torre, casas de cúpula, casas nas árvores e palácios élficos (cores de cada corte),
jardins, canteiros, os marcos das cortes (lago congelado e cristais, nascente com arco, praça do sol, pomar), anéis de
cogumelos e as peças ilustradas da Árvore do Mundo (tronco com raízes e galhos, pedras de runa, cogumelos, lanternas).
Mesmo traço do resto do mapa."""
from core import *
import arch
from arch import fill, stroke, outline, cast, round_body, _arc

# cores das quatro cortes: telhado, parede, estandarte
COURT = {
    'inverno': (C('#bcd6ea'), C('#f2f5f8'), C('#5a7fa8')),
    'outono': (C('#c4612e'), C('#efe2cc'), C('#7a2f2a')),
    'primavera': (C('#e7a2b7'), C('#f6f0e2'), C('#6fa05a')),
    'verao': (C('#e0b03c'), C('#f7eccf'), C('#d98a2a')),
}
WALL_FEY = C('#efe9df')


def _spire(cv, x, y, rx, h, rng, s, lw, roof, wall, tip=1.0):
    """torre fina élfica: corpo claro levemente afunilado e telhado alto, curvo, de ponta virada."""
    rt, ry = round_body(cv, x, y, rx, h, rng, s, lw, col=wall, taper=.12, courses=False, slits=1)
    top = y - h
    H = rx * 3.4 * tip
    curl = rx * .45
    t = np.linspace(0, 1, 9)
    L = np.c_[x - rx * 1.18 + (rx * 1.18) * t ** 1.6, top - H * t + np.sin(t * np.pi) * rx * .1]
    R = np.c_[x + rx * 1.18 - (rx * 1.18) * t ** 1.6, top - H * t]
    tipp = np.array([[x + curl, top - H * 1.06]])
    body = np.vstack([L, tipp, R[::-1]])
    fill(cv, body, mix(roof, P['warm'], .1), rng, s, light=.3)
    fill(cv, np.vstack([[(x, top - H)], R[::-1][1:], [(x, top)]]), mix(roof, SHD, .3), rng, s, shift=False)
    outline(cv, body, lw, rng)
    cv.drawOval(skia.Rect(x - rx * 1.2, top - ry * .9, x + rx * 1.2, top + ry * .9), paint(mix(roof, INK, .35), .9))
    cv.drawOval(skia.Rect(x - rx * 1.2, top - ry * .9, x + rx * 1.2, top + ry * .9), paint(INK, .9, stroke=lw * .8))
    return np.array([x + curl, top - H * 1.06])


def elfhouse(cv, x, y, s, rng, court):
    """casa élfica: uma ou duas torres finas ligadas, porta em arco ogival e janelinha acesa."""
    roof, wall, ban = COURT[court]
    lw = max(1.1, s * .022)
    cast(cv, [(x - s * .2, y), (x + s * .2, y)], np.array([s * .35, s * .05]), a=.25)
    if rng.random() < .55:
        _spire(cv, x + s * .14, y - s * .02, s * .09, s * .32, rng, s, lw, roof, wall, tip=.9)
    _spire(cv, x, y, s * .12, s * .38, rng, s, lw, roof, wall)
    dr = np.vstack([[(x - s * .035, y + s * .005)], [(x - s * .035, y - s * .07)], [(x, y - s * .11)], [(x + s * .035, y - s * .07)], [(x + s * .035, y + s * .005)]])
    fill(cv, dr, mix(P['wood'], INK, .35), rng, s, shift=False); outline(cv, dr, lw * .7, rng, over=0)
    cv.drawOval(skia.Rect(x - s * .025, y - s * .26, x + s * .025, y - s * .2), paint(C('#ffe7a0')))
    cv.drawOval(skia.Rect(x - s * .025, y - s * .26, x + s * .025, y - s * .2), paint(INK, .8, stroke=lw * .6))


def elfpalace(cv, x, y, s, rng, court, banner=None):
    """palácio de uma corte: terraço em degraus, galeria de arcos e cinco torres de alturas diferentes."""
    roof, wall, ban = COURT[court]
    ban = ban if banner is None else banner
    lw = max(1.2, s * .016)
    W = s * .95
    cast(cv, [(x - W / 2, y), (x + W / 2, y)], np.array([s * .4, s * .06]), a=.3)
    for k, f in enumerate((1.0, .86)):                       # terraço em dois degraus
        w = W * f; yy = y - k * s * .045
        q = [(x - w / 2, yy), (x + w / 2, yy), (x + w / 2 + s * .05, yy - s * .045), (x - w / 2 + s * .05, yy - s * .045)]
        fill(cv, [(x - w / 2, yy), (x + w / 2, yy), (x + w / 2, yy - s * .03), (x - w / 2, yy - s * .03)], mix(wall, SHD, .12), rng, s, shift=False)
        fill(cv, [(x - w / 2, yy - s * .03), (x + w / 2, yy - s * .03), q[2], q[3]], wall, rng, s, shift=False, light=.3)
        outline(cv, [(x - w / 2, yy), (x + w / 2, yy), q[2], q[3]], lw, rng, over=0)
    base = y - s * .09
    spec = [(-.3, .5, .085), (.32, .55, .08), (-.15, .78, .1), (.14, .72, .095), (0, 1.0, .12)]
    tips = []
    for ox, hh, rr in sorted(spec, key=lambda t: t[1]):      # as mais baixas atrás
        yb = base - s * .02 * (1 - hh)
        tips.append(_spire(cv, x + ox * s, yb, s * rr * .6, s * hh * .55, rng, s, lw, roof, wall))
    # galeria de arcos na frente
    gw, gh = W * .62, s * .14
    A = np.array([x - gw / 2, base]); B = np.array([x + gw / 2, base])
    fill(cv, [A, B, B + [0, -gh], A + [0, -gh]], wall, rng, s, light=.2)
    for k in range(5):
        cx = x - gw / 2 + gw * (k + .5) / 5; w = gw / 5 * .28
        a_ = np.vstack([[(cx - w, base)], _arc(cx, base - gh * .55, w, w * 1.3, 7, np.pi, 2 * np.pi), [(cx + w, base)]])
        fill(cv, a_, mix(SHD, INK, .3), rng, s, shift=False)
    outline(cv, [A, B, B + [0, -gh], A + [0, -gh]], lw, rng)
    stroke(cv, A + [-s * .01, -gh], B + [s * .01, -gh], lw * 1.4, rng, over=0, color=mix(roof, INK, .3))
    t0 = max(tips, key=lambda p: -p[1])
    stroke(cv, t0, t0 + [0, -s * .12], lw, rng, over=0)
    arch.flag(cv, t0 + [0, -s * .12], s * .45, rng, col=ban)


# flores de cada corte: cor principal e cor de toque
FLOR = {'inverno': (C('#f4f8ff'), C('#8fb8e0')), 'verao': (C('#f2c641'), C('#e4842c')),
        'primavera': (C('#f19bb8'), C('#fff3f6')), 'outono': (C('#d9692e'), C('#9e2f28'))}
SEBE = (mix(P['fmd'], P['fdk'], .35), mix(P['flt'], P['fmd'], .4))      # cerca viva: corpo e topo iluminado


def elfcottage(cv, x, y, s, rng, court):
    """casa redonda baixa com telhado em cúpula de folhas sobrepostas e ponta enrolada, porta redonda."""
    roof, wall, ban = COURT[court]
    lw = max(1.1, s * .022)
    rx, h = s * .2, s * .15
    cast(cv, [(x - rx, y), (x + rx, y)], np.array([s * .32, s * .05]), a=.25)
    rt, ry = round_body(cv, x, y, rx, h, rng, s, lw, col=wall, taper=.04, courses=False, slits=0)
    top = y - h; R = rx * 1.45; H = s * (.27 + rng.uniform(0, .05))
    th = np.linspace(np.pi, 0, 25)
    dome = np.c_[x + R * np.cos(th) * (1 - .1 * np.sin(th) ** 2), top + ry * .4 - H * np.sin(th) ** .8]
    tip = np.array([x + R * .12, top + ry * .4 - H * 1.08])
    body = np.vstack([dome[:12], [tip], dome[13:]])
    fill(cv, body, mix(roof, P['warm'], .08), rng, s, light=.3)
    bp = path_from(body, True)
    cv.save(); cv.clipPath(bp, doAntiAlias=True)
    g = skia.GradientShader.MakeLinear([skia.Point(x - R * .1, 0), skia.Point(x + R, 0)], [col4(SHD, 0).toColor(), col4(SHD, .4).toColor()], [0, 1])
    pg = skia.Paint(AntiAlias=True); pg.setShader(g); cv.drawPath(bp, pg)
    for j, f in enumerate((.22, .45, .68)):                     # fiadas de folhas: arquinhos virados para baixo
        yr = top + ry * .4 - H * f; wr = R * np.sqrt(max(0, 1 - f ** 1.7)) * .95; n = max(2, int(5 - j * 1.2))
        for k in range(n):
            cxk = x - wr + wr * 2 * (k + .5) / n + rng.normal(0, s * .004); w_ = wr / n * 1.05
            a_ = skia.Path(); a_.addArc(skia.Rect(cxk - w_, yr - w_ * .9, cxk + w_, yr + w_ * .5), 15, 150)
            cv.drawPath(a_, paint(mix(roof, INK, .55), .55, stroke=lw * .55))
    cv.restore()
    outline(cv, body, lw, rng)
    cv.drawOval(skia.Rect(x - R, top + ry * .4 - ry * .55, x + R, top + ry * .4 + ry * .55), paint(mix(roof, INK, .4), .55))
    stroke(cv, tip, tip + [s * .05, -s * .03], lw * .9, rng, over=0, color=mix(roof, INK, .3))
    dr = np.vstack([_arc(x - rx * .25, y - s * .055, s * .04, s * .045, 9, np.pi, 2 * np.pi), [(x - rx * .25 + s * .04, y + s * .006)], [(x - rx * .25 - s * .04, y + s * .006)]])
    fill(cv, dr, mix(P['wood'], INK, .3), rng, s, shift=False); outline(cv, dr, lw * .7, rng, over=0)
    wx, wy = x + rx * .35, y - h * .55
    cv.drawCircle(wx, wy, s * .03, paint(C('#ffe7a0'))); cv.drawCircle(wx, wy, s * .03, paint(INK, .85, stroke=lw * .6))


def elftreehouse(cv, x, y, s, rng, court, tint):
    """casa na árvore: árvore da cor da corte, deque de madeira na frente da copa com uma torrezinha e escada até o chão."""
    from veg import tree
    roof, wall, ban = COURT[court]
    lw = max(1.1, s * .02)
    r = s * .5
    tree(cv, x, y, r, rng, tint=tint, shape='redonda', shadow=True, trunk=True)
    yp = y - r * .98; dw, dh = r * .62, r * .17
    lx = x - r * .42                                            # escada, do deque ao chão
    for sx_ in (-1, 1):
        stroke(cv, (lx + sx_ * s * .025, y), (lx + sx_ * s * .025 + r * .05, yp + dh * .3), lw * .8, rng, over=0, color=mix(P['wood'], INK, .3))
    for k in range(1, 7):
        t_ = k / 7; yy_ = y + (yp + dh * .3 - y) * t_; xx_ = lx + r * .05 * t_
        stroke(cv, (xx_ - s * .025, yy_), (xx_ + s * .025, yy_), lw * .6, rng, over=0, color=mix(P['wood'], INK, .4))
    deck = np.vstack([_arc(x, yp, dw, dh, 16, 0, np.pi), _arc(x, yp, dw, dh, 16, np.pi, 2 * np.pi)])
    fill(cv, deck, mix(P['wood'], P['warm'], .2), rng, s, shift=False, light=.2)
    for t_ in np.linspace(-.8, .8, 6):
        stroke(cv, (x + dw * t_, yp - dh * np.sqrt(1 - t_ * t_) * .9), (x + dw * t_ + dh * .2, yp + dh * np.sqrt(1 - t_ * t_) * .9), lw * .35, rng, over=0, alpha=.5)
    fill(cv, np.vstack([_arc(x, yp, dw, dh, 16, 0, np.pi), _arc(x, yp + dh * .55, dw, dh, 16, 0, np.pi)[::-1]]), mix(P['wood'], INK, .35), rng, s, shift=False)
    outline(cv, deck, lw * .8, rng)
    for t_ in np.linspace(-.9, .9, 7):                         # grade
        px_ = x + dw * t_; py_ = yp + dh * np.sqrt(1 - t_ * t_)
        stroke(cv, (px_, py_), (px_, py_ - s * .05), lw * .5, rng, over=0, color=mix(P['wood'], INK, .4))
    ink(cv, _arc(x, yp - s * .05, dw, dh, 16, 0, np.pi), lw * .5, rng, taper=(.1, .1), shade_side=False, color=mix(P['wood'], INK, .4))
    _spire(cv, x + dw * .15, yp - dh * .1, s * .07, s * .17, rng, s, lw, roof, wall, tip=.85)
    cv.drawCircle(x + dw * .15 - s * .015, yp - s * .1, s * .018, paint(C('#ffe7a0')))
    cv.drawCircle(x - dw * .6, yp - s * .03, s * .03, paint(C('#ffd889'), .5, blur=s * .02))


def jardim(cv, x, y, w, d, rng, court, s=80., oval=False):
    """jardim élfico visto de cima-frente: cerca viva (retangular arredondada na frente dos palácios, oval nos
    bairros), gramado, caminho em cruz, canteiros e espelho d'água."""
    lw = max(1., s * .016)
    fl, tq = FLOR[court]
    rr = d * .5 if oval else d * .35; m_ = s * .05
    outer = skia.Path(); outer.addRoundRect(skia.Rect(x - w / 2, y - d / 2, x + w / 2, y + d / 2), w / 2 if oval else rr, rr)
    inner = skia.Path(); inner.addRoundRect(skia.Rect(x - w / 2 + m_, y - d / 2 + m_ * .8, x + w / 2 - m_, y + d / 2 - m_ * .8), (w / 2 - m_) if oval else rr * .8, rr * .8)
    cv.drawPath(outer, paint(mix(SHD, INK, .2), .25, blur=s * .03))
    cv.drawPath(outer, paint(SEBE[0]))
    top = skia.Path(); top.addRoundRect(skia.Rect(x - w / 2, y - d / 2 - s * .015, x + w / 2, y + d / 2 - s * .03), w / 2 if oval else rr, rr)
    cv.drawPath(top, paint(SEBE[1], .8))
    cv.drawPath(inner, paint(mix(P['meadow'], P['flt'], .35)))
    cv.save(); cv.clipPath(inner, doAntiAlias=True)
    pw = s * .045
    cv.drawRect(skia.Rect(x - w / 2, y - pw / 2, x + w / 2, y + pw / 2), paint(mix(P['sand'], P['wall'], .5)))
    cv.drawRect(skia.Rect(x - pw, y - d / 2, x + pw, y + d / 2), paint(mix(P['sand'], P['wall'], .5)))
    for sx_ in (-1, 1):
        for sy_ in (-1, 1):
            cx_, cy_ = x + sx_ * w * .26, y + sy_ * d * .24
            for k in range(int(w * d / (s * s) * 26) + 6):
                fx, fy = cx_ + rng.normal(0, w * .08), cy_ + rng.normal(0, d * .07)
                cv.drawCircle(fx, fy, s * rng.uniform(.012, .02), paint(fl if rng.random() < .7 else tq, .95))
    cv.restore()
    cv.drawPath(inner, paint(mix(SEBE[0], INK, .5), .7, stroke=lw * .7))
    cv.drawPath(outer, paint(INK, .9, stroke=lw))
    po = skia.Rect(x - s * .07, y - s * .035, x + s * .07, y + s * .035)
    cv.drawOval(po, paint(mix(P['wall'], P['rock'], .5))); cv.drawOval(po.makeInset(s * .015, s * .01), paint(P['riv']))
    cv.drawOval(po, paint(INK, .85, stroke=lw * .7))


def canteiro(cv, x, y, s, rng, court):
    """canteiro de flores da corte com uma beirinha de sebe."""
    fl, tq = FLOR[court]
    rx, ry = s * .5, s * .22
    p = skia.Path(); p.addOval(skia.Rect(x - rx, y - ry, x + rx, y + ry))
    cv.drawPath(p, paint(SEBE[0]))
    cv.drawPath(p, paint(mix(SEBE[0], INK, .4), .8, stroke=max(1., s * .03)))
    for k in range(int(rng.integers(14, 22))):
        a = rng.uniform(0, 2 * np.pi); r_ = np.sqrt(rng.uniform(0, 1)) * .85
        fx, fy = x + np.cos(a) * rx * r_, y + np.sin(a) * ry * r_ - s * .04
        cv.drawCircle(fx, fy, s * rng.uniform(.04, .065), paint(fl if rng.random() < .72 else tq))
        cv.drawCircle(fx - s * .012, fy - s * .012, s * .02, paint(np.array([1, 1, .95]), .7))


def lago(cv, x, y, rx, ry, rng, kind, s=80.):
    """lago pequeno: 'gelo' (congelado, com rachaduras e beira de neve) ou 'nascente' (água, folhas de lírio e flores)."""
    from veg import blob
    lw = max(1., s * .016)
    _, pts = blob(x, y, 1., rng, 22, .1)
    p = path_from(catmull((pts - [x, y]) * [rx, ry] + [x, y], True, 5), True)
    rim = path_from(catmull((pts - [x, y]) * [rx * 1.12, ry * 1.2] + [x, y], True, 5), True)
    if kind == 'gelo':
        cv.drawPath(rim, paint(C('#f7fbff'))); cv.drawPath(rim, paint(mix(C('#9db6cc'), INK, .2), .6, stroke=lw * .7))
        g = skia.GradientShader.MakeLinear([skia.Point(x - rx, y - ry), skia.Point(x + rx, y + ry)], [col4(C('#eaf4fb')).toColor(), col4(C('#b9d3e6')).toColor(), col4(C('#8fb0cc')).toColor()], [0, .5, 1])
        pg = skia.Paint(AntiAlias=True); pg.setShader(g); cv.drawPath(p, pg)
        cv.save(); cv.clipPath(p, doAntiAlias=True)
        for k in range(5):                                      # reflexos
            yy_ = y - ry * .5 + k * ry * .25; xx_ = x - rx * .6 + rng.uniform(0, rx * .3)
            stroke(cv, (xx_, yy_), (xx_ + rx * rng.uniform(.3, .6), yy_ - ry * .15), lw * 1.2, rng, over=0, color=C('#ffffff'), alpha=.6)
        for k in range(6):                                      # rachaduras
            a0 = rng.uniform(0, 2 * np.pi); c0 = np.array([x + rng.normal(0, rx * .3), y + rng.normal(0, ry * .3)]); pts_ = [c0]
            for j in range(4):
                a0 += rng.normal(0, .6); pts_.append(pts_[-1] + np.array([np.cos(a0) * rx * .22, np.sin(a0) * ry * .22]))
            ink(cv, np.array(pts_), lw * .5, rng, taper=(.1, .6), shade_side=False, color=C('#5d7f9e'), alpha=.7)
        cv.restore()
        cv.drawPath(p, paint(mix(C('#6f8fae'), INK, .3), .85, stroke=lw))
    else:
        cv.drawPath(rim, paint(mix(P['rock'], P['wall'], .4)))
        for t_ in np.linspace(0, 2 * np.pi, int(rx / s * 40) + 8, endpoint=False):   # pedrinhas da beira
            px_, py_ = x + np.cos(t_) * rx * 1.06, y + np.sin(t_) * ry * 1.1
            r_ = s * rng.uniform(.025, .04)
            cv.drawOval(skia.Rect(px_ - r_, py_ - r_ * .7, px_ + r_, py_ + r_ * .7), paint(mix(P['rock'], P['wall'], rng.uniform(0, .5))))
            cv.drawOval(skia.Rect(px_ - r_, py_ - r_ * .7, px_ + r_, py_ + r_ * .7), paint(INK, .55, stroke=lw * .5))
        g = skia.GradientShader.MakeLinear([skia.Point(x - rx, y - ry), skia.Point(x + rx, y + ry)], [col4(P['shal']).toColor(), col4(P['riv']).toColor(), col4(P['midw']).toColor()], [0, .45, 1])
        pg = skia.Paint(AntiAlias=True); pg.setShader(g); cv.drawPath(p, pg)
        cv.save(); cv.clipPath(p, doAntiAlias=True)
        for k in range(3):
            yy_ = y - ry * .3 + k * ry * .3
            stroke(cv, (x - rx * .5, yy_), (x + rx * .1, yy_ - ry * .05), lw * .8, rng, over=0, color=P['foam'], alpha=.5)
        cv.restore()
        for k in range(int(rx * ry / (s * s) * 40) + 4):        # folhas de lírio com flor
            a = rng.uniform(0, 2 * np.pi); r_ = np.sqrt(rng.uniform(.1, .8))
            fx, fy = x + np.cos(a) * rx * r_, y + np.sin(a) * ry * r_; rr_ = s * rng.uniform(.035, .055)
            lp = skia.Path(); lp.addArc(skia.Rect(fx - rr_, fy - rr_ * .6, fx + rr_, fy + rr_ * .6), rng.uniform(0, 360), 320); lp.lineTo(fx, fy); lp.close()
            cv.drawPath(lp, paint(mix(P['fmd'], P['flt'], .3))); cv.drawPath(lp, paint(mix(P['fdk'], INK, .3), .7, stroke=lw * .45))
            if rng.random() < .45:
                cv.drawCircle(fx + rr_ * .2, fy - rr_ * .2, rr_ * .45, paint(C('#f4b6c8'))); cv.drawCircle(fx + rr_ * .2, fy - rr_ * .2, rr_ * .18, paint(C('#fff2a8')))
        cv.drawPath(p, paint(mix(P['midw'], INK, .35), .8, stroke=lw))


def cristal(cv, x, y, s, rng):
    """cristais de gelo saindo do chão: lascas finas, translúcidas, com fio de luz."""
    lw = max(1., s * .02)
    cast(cv, [(x - s * .2, y), (x + s * .2, y)], np.array([s * .25, s * .04]), a=.18)
    for k in sorted(range(int(rng.integers(3, 6))), key=lambda _: rng.random()):
        ox = rng.normal(0, s * .1); h = s * rng.uniform(.35, .75) * (1 - abs(ox) / s); w = s * rng.uniform(.05, .09); lean = rng.normal(0, s * .06)
        b = np.array([x + ox, y + rng.uniform(-s * .02, s * .02)])
        pts_ = np.array([b + (-w, 0), b + (lean - w * .5, -h * .85), b + (lean, -h), b + (lean + w * .5, -h * .85), b + (w, 0)])
        fill(cv, pts_, mix(C('#d8ecfa'), C('#9ec4e2'), rng.uniform(0, .5)), rng, s, shift=False, light=.35)
        fill(cv, np.array([pts_[2], pts_[3], pts_[4], b]), C('#86a9c8'), rng, s, shift=False, a=.55)
        stroke(cv, b + (-w * .4, -h * .05), pts_[1] + (w * .2, 0), lw * .7, rng, over=0, color=C('#ffffff'), alpha=.85)
        outline(cv, pts_, lw * .8, rng, color=mix(C('#3f5f80'), INK, .4))


def arco(cv, x, y, s, rng, court):
    """arco élfico de duas colunas finas com trepadeira florida (marca a nascente e os portões dos jardins)."""
    roof, wall, ban = COURT[court]; fl, tq = FLOR[court]
    lw = max(1., s * .022); w = s * .32; h = s * .55
    for sx_ in (-1, 1):
        stroke(cv, (x + sx_ * w, y), (x + sx_ * w, y - h), lw * 2.2, rng, over=0, color=wall)
        stroke(cv, (x + sx_ * w + lw, y), (x + sx_ * w + lw, y - h), lw * .8, rng, over=0, color=INK, alpha=.8)
    arc_ = _arc(x, y - h, w, w * .9, 14, np.pi, 2 * np.pi)
    ink(cv, arc_, lw * 2.4, rng, taper=(0, 0), shade_side=False, color=wall)
    ink(cv, arc_ + [0, lw], lw * .8, rng, taper=(0, 0), shade_side=False, color=INK, alpha=.8)
    cv.drawCircle(x + w * .35, y - h - w * .7, s * .03, paint(roof))
    for k in range(18):                                         # trepadeira
        t_ = rng.uniform(0, 1)
        if rng.random() < .5: px_, py_ = x + (1 if rng.random() < .5 else -1) * w + rng.normal(0, s * .02), y - h * t_
        else: q = arc_[int(t_ * (len(arc_) - 1))]; px_, py_ = q[0] + rng.normal(0, s * .02), q[1] + rng.normal(0, s * .02)
        cv.drawCircle(px_, py_, s * .028, paint(mix(P['fmd'], P['fdk'], .3)))
        if rng.random() < .5: cv.drawCircle(px_ + s * .01, py_ - s * .01, s * .018, paint(fl))


def pomar(cv, x, y, w, d, rng, s=80.):
    """pomar da Corte do Outono: fileiras de macieiras ruivas, abóboras entre as fileiras."""
    from veg import tree
    nr = 3; nc = max(3, int(w / (s * .34)))
    for i in range(nr):                                         # de trás para a frente
        yy_ = y - d + d * (i + .5) / nr
        for j in range(nc):
            xx_ = x - w / 2 + w * (j + .5) / nc + rng.normal(0, s * .012) + (i % 2) * w / nc * .3
            if rng.random() < .55:
                for _ in range(2):
                    px_, py_ = xx_ + rng.normal(0, s * .08), yy_ + d / nr * .3 + rng.normal(0, s * .015); r_ = s * rng.uniform(.03, .042)
                    cv.drawOval(skia.Rect(px_ - r_, py_ - r_ * .75, px_ + r_, py_ + r_ * .75), paint(C('#e0782c')))
                    cv.drawOval(skia.Rect(px_ - r_, py_ - r_ * .75, px_ + r_, py_ + r_ * .75), paint(INK, .8, stroke=max(.8, s * .008)))
            tree(cv, xx_, yy_, s * rng.uniform(.13, .16), rng, tint='outono' if rng.random() < .6 else 'ferrugem', shape='redonda', shadow=True, trunk=True)


def praca_sol(cv, x, y, rx, ry, rng, s=80.):
    """praça da Corte do Verão: calçamento claro com um sol de mosaico dourado e uma bacia d'água no meio."""
    lw = max(1., s * .016)
    p = skia.Path(); p.addOval(skia.Rect(x - rx, y - ry, x + rx, y + ry))
    cv.drawPath(p, paint(mix(C('#efe4c4'), C('#f7efd6'), .4)))
    cv.save(); cv.clipPath(p, doAntiAlias=True)
    for r in np.arange(rx * .35, rx, s * .07):
        q = skia.Path(); q.addOval(skia.Rect(x - r, y - r * ry / rx, x + r, y + r * ry / rx))
        cv.drawPath(q, paint(mix(C('#c9b07a'), INK, .1), .25, stroke=lw * .6))
    n = 16
    for k in range(n):
        a = k / n * 2 * np.pi; a1, a2 = a - np.pi / n * .45, a + np.pi / n * .45
        r0, r1 = rx * .3, rx * (.78 if k % 2 else .62)
        tri = np.array([(x + np.cos(a1) * r0, y + np.sin(a1) * r0 * ry / rx), (x + np.cos(a) * r1, y + np.sin(a) * r1 * ry / rx), (x + np.cos(a2) * r0, y + np.sin(a2) * r0 * ry / rx)])
        cv.drawPath(path_from(tri, True), paint(mix(C('#e8b542'), C('#f2d36b'), (k % 2) * .5)))
        cv.drawPath(path_from(tri, True), paint(mix(C('#a8731e'), INK, .2), .7, stroke=lw * .5))
    cv.restore()
    cv.drawOval(skia.Rect(x - rx * .3, y - ry * .3, x + rx * .3, y + ry * .3), paint(C('#f2d36b')))
    b = skia.Rect(x - rx * .2, y - ry * .2, x + rx * .2, y + ry * .2)
    cv.drawOval(b, paint(mix(P['wall'], P['rock'], .4))); cv.drawOval(b.makeInset(rx * .04, ry * .04), paint(P['riv']))
    cv.drawOval(b, paint(INK, .85, stroke=lw * .7))
    cv.drawPath(p, paint(mix(C('#b9a47f'), INK, .3), .8, stroke=lw * 1.3))


# ---------------- peças ilustradas (ferramentas/fonte/arvore/pecas, recortadas por mundo/arvore.py) ----------------
from pathlib import Path
PECAS = Path(__file__).resolve().parents[1] / 'fonte' / 'arvore' / 'pecas'
_SPR = {}


def peca(nome):
    if nome not in _SPR:
        _SPR[nome] = skia.Image.open(str(PECAS / f'{nome}.png')).withDefaultMipmaps()
    return _SPR[nome]


def desenhar(cv, nome, x, y, h=None, w=None, ancora=(.5, 1.), ang=0., espelhar=False, sombra=.3):
    """põe uma peça no mapa: (x, y) é o ponto de ancoragem; h ou w em px; ang em radianos.
    A sombra é a própria silhueta, borrada e deslocada para o sudeste."""
    img = peca(nome)
    if h is None: h = w * img.height() / img.width()
    if w is None: w = h * img.width() / img.height()
    dst = skia.Rect(-ancora[0] * w, -ancora[1] * h, (1 - ancora[0]) * w, (1 - ancora[1]) * h)
    smp = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
    for k in ((0, 1) if sombra else (1,)):
        cv.save(); cv.translate(x, y)
        if k == 0: cv.translate(h * .05 + 2, h * .06 + 1)
        cv.rotate(np.degrees(ang))
        if espelhar: cv.scale(-1, 1)
        if k == 0:
            pt = skia.Paint(AntiAlias=True)
            pt.setColorFilter(skia.ColorFilters.Blend(col4(mix(SHD, INK, .4), sombra).toColor(), skia.BlendMode.kSrcIn))
            pt.setImageFilter(skia.ImageFilters.Blur(max(1.5, h * .04), max(1.5, h * .04)))
            cv.drawImageRect(img, dst, smp, pt)
        else:
            cv.drawImageRect(img, dst, smp)
        cv.restore()


def trunk(cv, x, y, w, rng):
    """tronco da Árvore do Mundo: a peça ilustrada (com raízes e galhos), com o pé em (x, y) e a largura w em px.
    A sombra é só do tronco e das raízes: os galhos sobem para a copa e a sombra deles cai longe."""
    import json
    cast(cv, [(x - w * .42, y), (x + w * .42, y)], np.array([w * .55, w * .08]), a=.3)
    img = peca('tronco'); inf = json.load(open(PECAS / 'tronco.json'))
    k = w / inf['escala_px']                          # px do mapa por px da peça
    dst = skia.Rect(x - inf['pe'][0] * k, y - inf['pe'][1] * k, x + (img.width() - inf['pe'][0]) * k, y + (img.height() - inf['pe'][1]) * k)
    smp = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
    hs = w * 1672 / 1167                              # altura do tronco com as raízes, sem os galhos novos
    dx, dy = hs * .05 + 2, hs * .06 + 1
    cv.saveLayer()
    pt = skia.Paint(AntiAlias=True)
    pt.setColorFilter(skia.ColorFilters.Blend(col4(mix(SHD, INK, .4), .22).toColor(), skia.BlendMode.kSrcIn))
    pt.setImageFilter(skia.ImageFilters.Blur(max(1.5, hs * .04), max(1.5, hs * .04)))
    cv.save(); cv.translate(dx, dy); cv.drawImageRect(img, dst, smp, pt); cv.restore()
    gy = y - (inf['pe'][1] - inf['galhos_y']) * k + dy
    g = skia.GradientShader.MakeLinear([skia.Point(x, gy - 110 * k), skia.Point(x, gy + 70 * k)], [skia.Color4f(0, 0, 0, 0).toColor(), skia.Color4f(0, 0, 0, 1).toColor()])
    pm = skia.Paint(); pm.setShader(g); pm.setBlendMode(skia.BlendMode.kDstIn)
    cv.drawRect(dst.makeOffset(dx, dy).makeOutset(hs * .2, hs * .2), pm)
    cv.restore()
    cv.drawImageRect(img, dst, smp)


def fairy_ring(cv, x, y, r, rng):
    """anel de cogumelos: chapéus vermelhos de pinta branca numa roda no capim."""
    for k in range(int(r * .6) + 8):
        a = k / (int(r * .6) + 8) * 2 * np.pi + rng.normal(0, .05)
        px, py = x + np.cos(a) * r, y + np.sin(a) * r * .55
        m = r * rng.uniform(.06, .1)
        stroke(cv, (px, py), (px, py - m), max(1., m * .35), rng, over=0, color=C('#efe6d2'))
        cap = skia.Rect(px - m * .9, py - m * 1.5, px + m * .9, py - m * .7)
        cv.drawOval(cap, paint(C('#c0453a'))); cv.drawOval(cap, paint(INK, .8, stroke=max(.8, m * .15)))
        cv.drawCircle(px - m * .25, py - m * 1.2, m * .14, paint(C('#ffffff'), .9))
