"""Peças do Reino de Avalon: Camelot, o salão da Távola Redonda, a espada na pedra, a liça de torneio, a ilha de
Avalon (o monte com a torre e as macieiras) e o braço da Dama do Lago erguendo Excalibur.
Mesmo traço da arch.py; a pedra de Camelot é mais clara e os telhados são de ardósia azul, com estandartes
vermelhos e dourados do dragão."""
from core import *
from arch import (fill, stroke, outline, cast, _arc, round_body, cone_roof, crown, wall_face, flag, win, door, mound,
                  face_stones, hatch, ground, STONE, PLASTER, ROOF, WOOD)

BRANCA = mix(PLASTER, STONE, .3)           # pedra clara de Camelot
DRAGAO = C('#b3322c'); OURO = C('#e0b341'); AZUL = C('#3f5f9c')
CAVALEIROS = [C(c_) for c_ in ('#b3322c', '#3f5f9c', '#e0b341', '#2f6b4a', '#7d4f8c', '#e8e2d0', '#c0602f', '#24345e', '#9e2f28', '#5f9c8c', '#d9b24a', '#4b3a6e')]


def _torre(cv, x, y, rx, h, rng, s, lw, cone=True, hgt=2.8, bandeira=None, ponta=True):
    """torre redonda de pedra clara com telhado cônico de ardósia, ponta dourada e, às vezes, estandarte."""
    rt, ry = round_body(cv, x, y, rx, h, rng, s, lw, col=BRANCA, taper=.05, courses=True, slits=1 if h < s * .5 else 2)
    if not cone:
        crown(cv, x, y - h, rt, rng, s, lw, col=BRANCA); return np.array([x, y - h - s * .06])
    ap = cone_roof(cv, x, y - h, rt, rng, s, lw, roof='ardósia', hgt=rt * hgt)
    if ponta:
        stroke(cv, ap, ap + [0, -s * .035], lw * .8, rng, over=0, color=OURO)
        cv.drawCircle(*(ap + [0, -s * .04]), max(1., s * .007), paint(OURO))
    if bandeira is not None:
        stroke(cv, ap, ap + [0, -s * .16], lw * .6, rng, over=0)
        flag(cv, ap + [0, -s * .16], s * .42, rng, col=bandeira, w=lw * .5)
    return ap


def camelot(cv, x, y, s, rng):
    """Camelot: muralha clara com portão de torres gêmeas; atrás, o grande salão de telhado azul e um feixe de torres
    finas de cones azuis em volta da torre de menagem, a mais alta, com o estandarte do dragão."""
    lw = max(1.3, s * .013)
    mound(cv, x + s * .05, y + s * .1, s * 2.3, s * .4, rng, s)
    cast(cv, [(x - s * .7, y), (x + s * .7, y), (x + s * .85, y - s * .3)], np.array([s * .7, s * .08]), a=.3)
    # muralha do fundo e torres de trás
    wall_face(cv, (x - s * .56, y - s * .36), (x + s * .62, y - s * .4), s * .22, rng, s, lw, merlons=True, col=BRANCA)
    _torre(cv, x - s * .58, y - s * .36, s * .075, s * .55, rng, s, lw, hgt=3.)
    _torre(cv, x + s * .64, y - s * .4, s * .075, s * .5, rng, s, lw, hgt=3., bandeira=OURO)
    _torre(cv, x - s * .14, y - s * .45, s * .045, s * .95, rng, s, lw, hgt=4.2, bandeira=DRAGAO)
    _torre(cv, x + s * .36, y - s * .47, s * .045, s * .88, rng, s, lw, hgt=4.2)
    # grande salão: caixa clara com janelas altas em arco e telhado de ardósia em duas águas
    A = np.array([x - s * .46, y - s * .16]); W_ = s * .5; H_ = s * .36; dv = np.array([s * .14, -s * .09]); rh = s * .2
    B = A + [W_, 0]
    side = [B, B + dv, B + dv + [0, -H_], B + [0, -H_]]
    sp = fill(cv, side, mix(BRANCA, SHD, .38), rng, s); hatch(cv, sp, np.radians(-62), max(2.4, s * .02), lw * .4, rng, alpha=.4)
    front = [A, B, B + [0, -H_], A + [0, -H_]]
    fp = fill(cv, front, BRANCA, rng, s)
    face_stones(cv, A, B - A, [0, -H_], rng, s, lw * .35, density=.5, course=s * .05, clip=fp)
    for t in np.linspace(.12, .88, 5):
        win(cv, A + (B - A) * t + [0, -H_ * .5], s * .035, s * .1, rng, s, arch=True, shutters=False, lw=lw * .7, lit=bool(rng.random() < .4))
    outline(cv, front, lw, rng); outline(cv, side, lw, rng)
    rf = [A + [-s * .02, -H_], B + [s * .02, -H_], B + dv * .5 + [0, -H_ - rh], A + dv * .5 + [-s * .02, -H_ - rh]]
    rp = fill(cv, rf, mix(ROOF['ardósia'], P['warm'], .12), rng, s, light=.25)
    hatch(cv, rp, np.radians(90), max(2.6, s * .018), lw * .35, rng, alpha=.35)
    outline(cv, rf, lw, rng)
    rs = [B + [s * .02, -H_], B + dv + [0, -H_], B + dv * .5 + [0, -H_ - rh]]
    fill(cv, rs, mix(ROOF['ardósia'], SHD, .3), rng, s); outline(cv, rs, lw, rng)
    # torre de menagem: a maior, redonda, com cone alto e o dragão
    _torre(cv, x + s * .2, y - s * .2, s * .13, s * 1.0, rng, s, lw, hgt=3.2, bandeira=DRAGAO)
    _torre(cv, x - s * .5, y - s * .12, s * .085, s * .66, rng, s, lw, hgt=3.2, bandeira=AZUL)
    _torre(cv, x + s * .43, y - s * .16, s * .07, s * .72, rng, s, lw, hgt=3.4)
    # muralha da frente com o portão
    wall_face(cv, (x - s * .66, y), (x + s * .68, y - s * .02), s * .26, rng, s, lw, merlons=True, col=BRANCA)
    gate = np.vstack([[(x - s * .07, y)], _arc(x, y - s * .14, s * .07, s * .07, 9, np.pi, 2 * np.pi), [(x + s * .07, y)]])
    fill(cv, gate, mix(INK, P['shd'], .3), rng, s, shift=False); outline(cv, gate, lw, rng, over=0)
    for t in np.linspace(-.05, .05, 4):
        stroke(cv, (x + s * t, y - s * .02), (x + s * t, y - s * .17), lw * .45, rng, over=0, color=mix(P['rock'], P['warm'], .2), alpha=.8)
    _torre(cv, x - s * .13, y + s * .01, s * .06, s * .38, rng, s, lw, hgt=2.6)
    _torre(cv, x + s * .13, y + s * .01, s * .06, s * .38, rng, s, lw, hgt=2.6)
    _torre(cv, x - s * .68, y + s * .01, s * .09, s * .48, rng, s, lw, hgt=2.8, bandeira=DRAGAO)
    _torre(cv, x + s * .7, y - s * .01, s * .09, s * .52, rng, s, lw, hgt=2.8, bandeira=OURO)
    ground(cv, [(x - s * .66, y), (x, y + s * .02), (x + s * .68, y)], s, rng, tufts=5, pebbles=4)


def tavola(cv, x, y, s, rng):
    """salão da Távola Redonda: rotunda de pedra clara com janelas em arco, cúpula baixa de ardósia com lanterna
    e, em volta, os estandartes dos doze cavaleiros, cada um de uma cor."""
    lw = max(1.2, s * .02)
    rx, h = s * .36, s * .26
    cast(cv, [(x - rx, y), (x + rx, y)], np.array([s * .45, s * .07]), a=.28)
    rt, ry = round_body(cv, x, y, rx, h, rng, s, lw, col=BRANCA, taper=.02, courses=True, slits=0)
    for a in np.linspace(.2, np.pi - .2, 7):                    # janelas em arco na frente
        px_ = x + np.cos(a) * rx * .92; py_ = y - h * .48 + np.sin(a) * ry * .9
        win(cv, (px_, py_), s * .03 * (.4 + .6 * np.sin(a)), s * .085, rng, s, arch=True, shutters=False, lw=lw * .6, lit=bool(rng.random() < .5))
    door(cv, (x - rx * .1, y + ry * .95), s * .07, s * .13, rng, s, lw=lw)
    poles = [(a, np.array([x + np.cos(a) * rt * 1.18, y - h + np.sin(a) * ry * 1.18])) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
    def estandarte(k, a, p):
        top = p + [0, -s * .2]
        stroke(cv, p, top, lw * .5, rng, over=0, color=mix(WOOD, INK, .3))
        flag(cv, top, s * .45, rng, col=CAVALEIROS[k], w=lw * .45)
    for k, (a, p) in enumerate(poles):                           # os de trás antes da cúpula
        if np.sin(a) < 0: estandarte(k, a, p)
    ap = cone_roof(cv, x, y - h, rt, rng, s, lw, roof='ardósia', hgt=rt * .7, ov=1.12)
    lt, _ = round_body(cv, ap[0], ap[1] + s * .03, s * .06, s * .07, rng, s, lw * .8, col=BRANCA, taper=0, courses=False, slits=0)
    a2 = cone_roof(cv, ap[0], ap[1] + s * .03 - s * .07, lt, rng, s, lw * .8, roof='ardósia', hgt=lt * 2.2)
    stroke(cv, a2, a2 + [0, -s * .05], lw * .8, rng, over=0, color=OURO); cv.drawCircle(*(a2 + [0, -s * .055]), max(1., s * .012), paint(OURO))
    for k, (a, p) in enumerate(poles):
        if np.sin(a) >= 0: estandarte(k, a, p)
    ground(cv, [(x - rx, y), (x, y + ry), (x + rx, y)], s, rng, tufts=3, pebbles=3)


def espada_pedra(cv, x, y, s, rng):
    """a espada na pedra: um bloco de pedra cinza com a espada cravada até o meio, a guarda dourada brilhando."""
    lw = max(1., s * .03)
    for k, (rx_, ry_, dy_) in enumerate(((.62, .2, 0), (.48, .15, -.06))):    # degraus redondos de pedra
        st = skia.Rect(x - s * rx_, y + s * dy_ - s * ry_ + s * .08, x + s * rx_, y + s * dy_ + s * ry_ + s * .08)
        cv.drawOval(st, paint(mix(STONE, P['wall'], .3 + .2 * k))); cv.drawOval(st, paint(INK, .85, stroke=lw * .7))
    y = y - s * .02
    cast(cv, [(x - s * .3, y), (x + s * .3, y)], np.array([s * .35, s * .06]), a=.3)
    rock = catmull(np.array([(x - s * .32, y), (x - s * .3, y - s * .14), (x - s * .12, y - s * .24), (x + s * .14, y - s * .25),
                             (x + s * .3, y - s * .16), (x + s * .33, y)]), False, 4)
    rp = fill(cv, np.vstack([rock, [(x - s * .32, y)]]), mix(P['rock'], STONE, .5), rng, s, light=.3)
    hatch(cv, rp, np.radians(-60), max(2., s * .05), lw * .45, rng, alpha=.4)
    outline(cv, np.vstack([rock, [(x - s * .32, y)]]), lw, rng)
    b0 = np.array([x + s * .02, y - s * .22]); gq = b0 + [0, -s * .4]        # a ponta está dentro da pedra; a guarda, no alto
    blade = np.array([b0 + [-s * .022, 0], gq + [-s * .022, 0], gq + [s * .022, 0], b0 + [s * .022, 0]])
    fill(cv, blade, C('#e8eef4'), rng, s, shift=False, light=.4)
    stroke(cv, b0 + [-s * .005, 0], gq + [-s * .005, s * .01], lw * .5, rng, over=0, color=C('#9aa8b8'))
    outline(cv, blade, lw * .8, rng)
    stroke(cv, gq + [-s * .1, 0], gq + [s * .1, 0], lw * 1.6, rng, over=0, color=OURO)
    stroke(cv, gq, gq + [0, -s * .12], lw * 1.3, rng, over=0, color=mix(WOOD, INK, .3))
    cv.drawCircle(*(gq + [0, -s * .14]), s * .03, paint(OURO)); cv.drawCircle(*(gq + [0, -s * .14]), s * .03, paint(INK, .8, stroke=lw * .5))
    cv.drawCircle(*(gq + [s * .04, -s * .02]), s * .05, paint(C('#fff6c8'), .6, blur=s * .03))


def lica(cv, x, y, w, d, rng, s=80.):
    """liça de torneio: campo de areia cercado, a barreira listrada no meio e a tribuna coberta no fundo."""
    lw = max(1., s * .015)
    cast(cv, [(x - w / 2, y), (x + w / 2, y)], np.array([w * .1, s * .03]), a=.15)
    field = skia.Path(); field.addRoundRect(skia.Rect(x - w / 2, y - d, x + w / 2, y), d * .18, d * .18)
    cv.drawPath(field, paint(mix(P['sand'], P['wall'], .35)))
    cv.save(); cv.clipPath(field, doAntiAlias=True)
    for k in range(int(w * d / (s * s) * 60)):                   # marcas de casco na areia
        px_, py_ = x + rng.uniform(-w / 2, w / 2), y - rng.uniform(0, d)
        cv.drawOval(skia.Rect(px_ - s * .01, py_ - s * .006, px_ + s * .01, py_ + s * .006), paint(mix(P['sand'], INK, .3), .35))
    cv.restore()
    cv.drawPath(field, paint(mix(P['sand'], INK, .4), .7, stroke=lw * .8))
    # tribuna no fundo, de madeira com toldo listrado
    tx0, tx1, ty = x - w * .18, x + w * .18, y - d
    plat = [(tx0, ty), (tx1, ty), (tx1, ty - s * .1), (tx0, ty - s * .1)]
    fill(cv, plat, mix(WOOD, P['warm'], .25), rng, s, shift=False); outline(cv, plat, lw, rng)
    for t in np.linspace(0, 1, 5):
        stroke(cv, (tx0 + (tx1 - tx0) * t, ty - s * .1), (tx0 + (tx1 - tx0) * t, ty - s * .26), lw * .7, rng, over=0, color=mix(WOOD, INK, .3))
    n = 8; aw = (tx1 - tx0 + s * .06) / n
    for k in range(n):
        q = [(tx0 - s * .03 + k * aw, ty - s * .26), (tx0 - s * .03 + (k + 1) * aw, ty - s * .26), (tx0 - s * .03 + (k + 1) * aw + s * .02, ty - s * .33), (tx0 - s * .03 + k * aw + s * .02, ty - s * .33)]
        fill(cv, q, DRAGAO if k % 2 else C('#f1e8d4'), rng, s, shift=False)
    outline(cv, [(tx0 - s * .03, ty - s * .26), (tx1 + s * .03, ty - s * .26), (tx1 + s * .05, ty - s * .33), (tx0 - s * .01, ty - s * .33)], lw, rng)
    for t in (.1, .5, .9):
        p = (tx0 + (tx1 - tx0) * t + s * .01, ty - s * .33)
        stroke(cv, p, (p[0], p[1] - s * .12), lw * .5, rng, over=0); flag(cv, (p[0], p[1] - s * .12), s * .4, rng, col=[DRAGAO, OURO, AZUL][int(t * 2.2)], w=lw * .45)
    # cerca: trilho de trás, barreira listrada no meio, trilho da frente
    def cerca(yy_, alt):
        for xx_ in np.arange(x - w / 2, x + w / 2 + 1, s * .12):
            stroke(cv, (xx_, yy_), (xx_, yy_ - alt), lw * 1.1, rng, over=0, color=mix(WOOD, INK, .5))
        stroke(cv, (x - w / 2, yy_ - alt), (x + w / 2, yy_ - alt), lw * 1.3, rng, over=0, color=mix(WOOD, INK, .45))
        stroke(cv, (x - w / 2, yy_ - alt * .5), (x + w / 2, yy_ - alt * .5), lw * .9, rng, over=0, color=mix(WOOD, INK, .5), alpha=.85)
    cerca(y - d + s * .02, s * .07)
    ym = y - d * .5; bx0, bx1 = x - w * .38, x + w * .38
    bar = [(bx0, ym), (bx1, ym), (bx1, ym - s * .07), (bx0, ym - s * .07)]
    fill(cv, bar, C('#f1e8d4'), rng, s, shift=False)
    for k, xx_ in enumerate(np.arange(bx0, bx1, s * .1)):
        if k % 2: fill(cv, [(xx_, ym), (min(xx_ + s * .1, bx1), ym), (min(xx_ + s * .1, bx1), ym - s * .07), (xx_, ym - s * .07)], DRAGAO, rng, s, shift=False)
    outline(cv, bar, lw * .8, rng)
    cerca(y, s * .08)


def ilha(cv, x, y, rx, ry, rng, s=80.):
    """a ilha de Avalon: costa de pedras e uma prainha, juncos, macieiras na parte baixa e o monte comprido (tor)
    com terraços que seguem o relevo, a trilha subindo em zigue-zague e a torre de pedra quadrada no alto."""
    from veg import tree, blob, reeds, tuft
    lw = max(1., s * .016)
    _, pts = blob(x, y, 1., rng, 22, .16)
    contorno = catmull((pts - [x, y]) * [rx, ry] + [x, y], True, 5)
    # reflexo escuro na água e a beira de areia
    sh = path_from(catmull((pts - [x, y]) * [rx * 1.1, ry * 1.16] + [x + s * .02, y + s * .03], True, 5), True)
    cv.drawPath(sh, paint(mix(P['midw'], INK, .2), .35, blur=s * .03))
    beira = path_from(catmull((pts - [x, y]) * [rx * 1.06, ry * 1.1] + [x, y], True, 5), True)
    cv.drawPath(beira, paint(mix(P['sand'], P['wall'], .3)))
    isl = path_from(contorno, True)
    verde = mix(P['fmd'], P['meadow'], .45)
    cv.drawPath(isl, paint(verde))
    cv.save(); cv.clipPath(isl, doAntiAlias=True)
    cv.drawOval(skia.Rect(x - rx * .2, y - ry * .2, x + rx * 1.3, y + ry * 1.4), paint(mix(verde, SHD, .35), .5, blur=s * .08))
    for k in range(int(rx * ry / (s * s) * 90)):                 # tracinhos de capim
        px_, py_ = x + rng.uniform(-rx, rx), y + rng.uniform(-ry, ry)
        stroke(cv, (px_, py_), (px_ + s * .012, py_ - s * .025), lw * .5, rng, over=0, color=mix(verde, INK, .45), alpha=.5)
    cv.restore()
    cv.drawPath(beira, paint(INK, .85, stroke=lw))
    cv.drawPath(isl, paint(mix(verde, INK, .45), .6, stroke=lw * .6))
    # pedras na beira leste
    for a in np.sort(rng.uniform(0, 2 * np.pi, 22)):
        if np.cos(a) < .35: continue
        px_, py_ = x + np.cos(a) * rx * 1.05, y + np.sin(a) * ry * 1.08; r_ = s * rng.uniform(.014, .024)
        st = skia.Rect(px_ - r_, py_ - r_ * .7, px_ + r_, py_ + r_ * .7)
        cv.drawOval(st, paint(mix(STONE, P['wall'], rng.uniform(.1, .5)))); cv.drawOval(st, paint(INK, .8, stroke=lw * .55))
    # o monte: comprido, mais íngreme a leste, de topo largo; o pé fica um pouco à frente do centro da ilha
    hx, hy = x - rx * .02, y + ry * .32; hw, hh = rx * .8, ry * 1.15
    perfil = np.array([(-1, 0), (-.82, .14), (-.62, .38), (-.42, .66), (-.22, .88), (0, .97), (.2, 1.), (.38, .95), (.54, .76), (.7, .46), (.86, .18), (1, 0)])
    perfil[1:-1, 1] *= 1 + rng.normal(0, .03, len(perfil) - 2)
    macieiras = sorted([(a, x + np.cos(a) * rx * rng.uniform(.7, .84), y + np.sin(a) * ry * rng.uniform(.55, .72))
                        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False) + rng.uniform(0, .5)], key=lambda q: q[2])
    def pomar(atras):
        for a, px_, py_ in macieiras:
            if (py_ < hy - ry * .05) != atras: continue
            if abs(px_ - hx) < hw * .8 and (atras or py_ < hy + ry * .25): continue
            r_ = s * rng.uniform(.12, .15)
            tree(cv, px_, py_, r_, rng, tint='clara', shape='redonda', shadow=True, trunk=True)
            for j in range(4):
                cv.drawCircle(px_ + rng.normal(0, r_ * .35), py_ - r_ * 1.4 + rng.normal(0, r_ * .3), max(1.2, s * .013), paint(DRAGAO))
    pomar(True)
    top = catmull(np.c_[hx + perfil[:, 0] * hw, hy - perfil[:, 1] * hh], False, 6)
    sk = np.vstack([top, [(hx + hw, hy)]]).copy(); h_ = hy - sk[:, 1]; sk[:, 0] += h_ * .5; sk[:, 1] = hy + h_ * .12
    cv.drawPath(path_from(sk, True), paint(mix(SHD, INK, .3), .25, blur=hh * .1))
    corpo = np.vstack([top, np.c_[np.linspace(hx + hw, hx - hw, 30), hy + np.sin(np.linspace(np.pi, 0, 30)) * hh * .1]])
    hp = path_from(corpo, True)
    base = mix(P['meadow'], P['sand'], .25)
    cv.drawPath(hp, paint(base))
    cv.save(); cv.clipPath(hp, doAntiAlias=True)
    g = skia.GradientShader.MakeLinear([skia.Point(hx - hw * .1, 0), skia.Point(hx + hw, 0)], [col4(SHD, 0).toColor(), col4(SHD, .42).toColor()], [0, 1])
    pg = skia.Paint(AntiAlias=True); pg.setShader(g); cv.drawRect(skia.Rect(hx - hw, hy - hh * 1.1, hx + hw, hy + 2), pg)
    cv.drawOval(skia.Rect(hx - hw * 1.1, hy - hh * 1.2, hx + hw * .1, hy - hh * .4), paint(mix(base, P['warm'], .5), .45, blur=hh * .25))
    im_ = int(np.argmin(top[:, 1]))
    for k, f in enumerate((.2, .42, .62, .8)):                  # terraços: curvas de nível que contornam o monte pela frente
        yl = hy - f * hh
        xl = np.interp(yl, top[:im_ + 1, 1][::-1], top[:im_ + 1, 0][::-1]); xr = np.interp(yl, top[im_:, 1], top[im_:, 0])
        t_ = np.linspace(0, 1, 30); sag = (xr - xl) * .16
        seg = np.c_[xl + (xr - xl) * t_, yl + sag * np.sin(np.pi * t_) + rng.normal(0, s * .002, 30)]
        ink(cv, seg + [0, s * .012], lw * 2.2, rng, taper=(.3, .3), shade_side=False, color=mix(base, SHD, .7), alpha=.6)
        ink(cv, seg, lw * 1., rng, taper=(.3, .3), shade_side=False, color=mix(base, C('#fffbe8'), .65), alpha=.95)
    for k in range(int(hw / s * 26)):                           # hachura do lado da sombra
        sx = hx + rng.uniform(.05, .95) * hw; sy = hy - rng.uniform(.05, .8) * hh * (1 - ((sx - hx) / hw) ** 2)
        stroke(cv, (sx, sy), (sx + s * .02, sy + s * .035), lw * .55, rng, over=0, color=mix(base, INK, .5), alpha=.5)
    cv.restore()
    # trilha em zigue-zague da praia até o topo
    tr = np.array([(hx + hw * .55, hy + ry * .05), (hx + hw * .1, hy - hh * .12), (hx + hw * .55, hy - hh * .3), (hx - hw * .05, hy - hh * .5),
                   (hx + hw * .3, hy - hh * .68), (hx - hw * .05, hy - hh * .88)])
    ink(cv, catmull(tr, False, 5), lw * 1.2, rng, taper=(.1, .5), shade_side=False, color=mix(P['sand'], P['wall'], .4), alpha=.95)
    pe = np.c_[np.linspace(hx - hw, hx + hw, 30), hy + np.sin(np.linspace(0, np.pi, 30)) * hh * .1]
    ink(cv, pe, lw * 1.6, rng, taper=(.5, .5), shade_side=False, color=mix(verde, INK, .5), alpha=.6)   # pé do monte
    ink(cv, top[int(len(top) * .03):int(len(top) * .97)], lw * 1.4, rng, taper=(.4, .3), var=.2)
    for k in range(4): tuft(cv, hx + rng.uniform(-hw * .7, hw * .7), hy - rng.uniform(.05, .35) * hh, s * .05, rng)
    # a torre quadrada de pedra no topo, sem telhado, com o arco da porta
    tx, ty = hx - hw * .02, hy - hh * .99; tw, th = s * .075, s * .2; d_ = np.array([s * .035, -s * .02])
    fr = [(tx - tw, ty), (tx + tw, ty), (tx + tw, ty - th), (tx - tw, ty - th)]
    ld = [(tx + tw, ty), (tx + tw + d_[0], ty + d_[1]), (tx + tw + d_[0], ty - th + d_[1]), (tx + tw, ty - th)]
    tp = [(tx - tw, ty - th), (tx + tw, ty - th), (tx + tw + d_[0], ty - th + d_[1]), (tx - tw + d_[0], ty - th + d_[1])]
    cast(cv, [(tx - tw, ty), (tx + tw, ty), (tx + tw + d_[0], ty + d_[1])], np.array([s * .1, s * .02]), a=.3)
    fill(cv, ld, mix(STONE, SHD, .45), rng, s); fp = fill(cv, fr, mix(STONE, P['wall'], .3), rng, s)
    face_stones(cv, (tx - tw, ty), (2 * tw, 0), (0, -th), rng, s, lw * .3, density=.6, course=s * .03, clip=fp)
    fill(cv, tp, mix(STONE, SHD, .65), rng, s, shift=False)
    ar = np.vstack([[(tx - tw * .35, ty)], _arc(tx, ty - th * .45, tw * .35, tw * .35, 7, np.pi, 2 * np.pi), [(tx + tw * .35, ty)]])
    fill(cv, ar, mix(INK, P['shd'], .3), rng, s, shift=False)
    cv.drawRect(skia.Rect(tx - tw * .15, ty - th * .85, tx + tw * .15, ty - th * .68), paint(mix(INK, P['shd'], .3)))
    for q in (fr, ld, tp): outline(cv, q, lw * .8, rng)
    pomar(False)
    for a in (rng.uniform(1.9, 2.4), rng.uniform(.7, 1.2)):     # juncos na beira sul
        reeds(cv, x + np.cos(a) * rx * 1.02, y + np.sin(a) * ry * 1.06, s * .1, rng)
    # cais de pedra pequeno virado para a cidade (oeste)
    cx_, cy_ = x - rx * .98, y + ry * .2
    q = [(cx_, cy_ - s * .02), (cx_ - s * .14, cy_ - s * .01), (cx_ - s * .14, cy_ + s * .035), (cx_, cy_ + s * .03)]
    fill(cv, q, mix(STONE, P['wall'], .3), rng, s, shift=False); outline(cv, q, lw * .7, rng)


def lirios(cv, x, y, s, rng):
    """um punhado de folhas de lírio na água, algumas com flor branca."""
    lw = max(.8, s * .02)
    for k in range(int(rng.integers(3, 6))):
        fx, fy = x + rng.normal(0, s * .25), y + rng.normal(0, s * .1); r_ = s * rng.uniform(.07, .11)
        lp = skia.Path(); lp.addArc(skia.Rect(fx - r_, fy - r_ * .55, fx + r_, fy + r_ * .55), rng.uniform(0, 360), 320); lp.lineTo(fx, fy); lp.close()
        cv.drawPath(lp, paint(mix(P['fmd'], P['flt'], .3))); cv.drawPath(lp, paint(mix(P['fdk'], INK, .3), .8, stroke=lw))
        if rng.random() < .4:
            cv.drawCircle(fx + r_ * .2, fy - r_ * .25, r_ * .42, paint(C('#f7f3ea'))); cv.drawCircle(fx + r_ * .2, fy - r_ * .25, r_ * .15, paint(C('#f2d36b')))


def excalibur(cv, x, y, s, rng):
    """o braço da Dama do Lago saindo da água, manga branca, erguendo Excalibur; anéis na água em volta."""
    lw = max(1., s * .025)
    for k, r in enumerate((.42, .3, .18)):
        cv.drawOval(skia.Rect(x - s * r, y - s * r * .3, x + s * r, y + s * r * .3), paint(C('#f4f8fb'), .35 + k * .15, stroke=lw * .8))
    arm = np.array([(x - s * .05, y), (x - s * .045, y - s * .18), (x - s * .03, y - s * .3), (x + s * .035, y - s * .3), (x + s * .05, y - s * .16), (x + s * .055, y)])
    fill(cv, arm, C('#f4f1ea'), rng, s, shift=False, light=.35)
    stroke(cv, (x + s * .02, y), (x + s * .015, y - s * .28), lw * .5, rng, over=0, color=mix(C('#f4f1ea'), SHD, .4))
    outline(cv, arm, lw * .8, rng)
    hand = (x, y - s * .33)
    cv.drawCircle(*hand, s * .04, paint(C('#f0d2b8'))); cv.drawCircle(*hand, s * .04, paint(INK, .85, stroke=lw * .6))
    b0 = np.array([x, y - s * .38]); bt = b0 + [0, -s * .5]
    blade = np.array([b0 + [-s * .024, 0], bt + [-s * .024, s * .05], bt, bt + [s * .024, s * .05], b0 + [s * .024, 0]])
    fill(cv, blade, C('#eef3f8'), rng, s, shift=False, light=.5); outline(cv, blade, lw * .7, rng)
    stroke(cv, b0 + [-s * .11, s * .01], b0 + [s * .11, s * .01], lw * 1.5, rng, over=0, color=OURO)
    cv.drawCircle(*(bt + [0, s * .12]), s * .12, paint(C('#fffbe0'), .45, blur=s * .07))
