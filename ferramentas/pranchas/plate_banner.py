"""Faixa do título (fita com pontas dobradas), no mesmo traço do mapa. Saída: banner.png com fundo transparente.
O nome é escrito por cima no visualizador, com a fonte do site."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import *  # noqa: E402,F403
from core import *
from arch import hatch

W, H = 1800, 540
rng = np.random.default_rng(11)
s = skia.Surface(W, H); cv = s.getCanvas(); cv.clear(skia.Color4f(0, 0, 0, 0).toColor())

PARCH = C('#efe2bd'); PARCH2 = mix(C('#d8c391'), SHD, .08); FOLD = mix(C('#8c7650'), SHD, .35)
X0, X1, Y0, Y1 = 330, 1470, 150, 372      # painel da frente
ARCH = 16                                    # o painel sobe um pouco no meio


def arc_edge(y, n=40, x0=X0, x1=X1):
    xs = np.linspace(x0, x1, n); t = (xs - x0) / (x1 - x0)
    return np.c_[xs, y - ARCH * np.sin(np.pi * t)]


top = arc_edge(Y0); bot = arc_edge(Y1)
panel = np.vstack([top, bot[::-1]])
DROP = 64   # quanto as pontas descem atrás do painel


def tail(side):
    sx = 1 if side > 0 else -1
    xin = X1 - 70 if side > 0 else X0 + 70          # começa escondida atrás do painel
    xout = X1 + 270 if side > 0 else X0 - 270
    ya, yb = Y0 + DROP, Y1 + DROP
    notch = xout - sx * 78
    pts = np.array([(xin, ya), (xout, ya + 4), (notch, (ya + yb) / 2 + 3), (xout, yb + 2), (xin, yb)])
    return pts


def fold(side):
    if side > 0:
        return np.array([(X1, Y1), (X1, Y1 + DROP), (X1 - 70, Y1 + DROP)])
    return np.array([(X0, Y1), (X0, Y1 + DROP), (X0 + 70, Y1 + DROP)])


# sombra de tudo, para a faixa desgrudar do mapa
allp = path_from(panel, True)
for sd in (-1, 1): allp.addPath(path_from(tail(sd), True))
cv.save(); cv.translate(14, 18); cv.drawPath(allp, paint(mix(SHD, INK, .4), .38, blur=10)); cv.restore()

# pontas de trás
for sd in (-1, 1):
    tp = tail(sd); p = path_from(tp, True)
    wash(cv, p, PARCH2, rng, light=.2, bloom=True)
    cv.save(); cv.clipPath(p, doAntiAlias=True)
    hatch(cv, p, np.radians(-58), 10, 1.3, rng, alpha=.2)
    cv.restore()
    ink(cv, wobble(tp, 1.6, rng, closed=True, step=14), 4.2, rng, closed=True, var=.35, smooth=False)
    # fios de desgaste perto do recorte
    for k in range(3):
        y = Y0 + DROP + 40 + k * 55
        xa = tp[1][0] - sd * rng.uniform(30, 60)
        ink(cv, [(xa, y), (xa - sd * rng.uniform(25, 45), y + rng.normal(0, 3))], 1.6, rng, color=mix(INK, PARCH2, .35), taper=(.3, .3))
# dobras (o avesso da fita, em sombra)
for sd in (-1, 1):
    fp = fold(sd); p = path_from(fp, True)
    cv.drawPath(p, paint(FOLD))
    cv.save(); cv.clipPath(p, doAntiAlias=True); hatch(cv, p, np.radians(-58), 5, 1.4, rng, alpha=.5); cv.restore()
    ink(cv, wobble(fp, 1.2, rng, closed=True, step=12), 3.6, rng, closed=True, var=.3, smooth=False)

# painel da frente
pp = path_from(panel, True)
wash(cv, pp, PARCH, rng, light=.28, bloom=True)
cv.save(); cv.clipPath(pp, doAntiAlias=True)
# manchas de papel velho e luz na borda de cima
for k in range(26):
    x, y = rng.uniform(X0, X1), rng.uniform(Y0, Y1); r = rng.uniform(20, 70)
    cv.drawCircle(x, y, r, paint(mix(PARCH, C('#c9a96a'), .5), .07, blur=r * .5))
cv.drawPath(path_from(arc_edge(Y0 + 10), False), paint(P['warm'], .55, stroke=12, blur=5))
cv.drawPath(path_from(arc_edge(Y1 - 8), False), paint(mix(PARCH, SHD, .5), .35, stroke=14, blur=6))
# leve curvatura: sombra nas extremidades do painel
for xe, d in ((X0, 1), (X1, -1)):
    g = skia.GradientShader.MakeLinear([skia.Point(xe, 0), skia.Point(xe + d * 140, 0)],
                                       [col4(mix(PARCH, SHD, .55), .4).toColor(), col4(PARCH, 0).toColor()])
    pt = skia.Paint(AntiAlias=True); pt.setShader(g); cv.drawRect(skia.Rect(min(xe, xe + d * 140), 0, max(xe, xe + d * 140), H), pt)
cv.restore()
# filete duplo por dentro
for inset, w, a in ((18, 2.0, .55), (26, 1.1, .4)):
    t_ = arc_edge(Y0 + inset, x0=X0 + inset + 10, x1=X1 - inset - 10)
    b_ = arc_edge(Y1 - inset, x0=X0 + inset + 10, x1=X1 - inset - 10)
    ink(cv, np.vstack([t_, b_[::-1]]), w, rng, closed=True, var=.2, shade_side=False, alpha=a, smooth=False)
ink(cv, wobble(panel, 1.8, rng, closed=True, step=16), 5, rng, closed=True, var=.35, smooth=False)


# ornamentos: losango com volutas dos dois lados do nome
def ornament(cx, cy, sd):
    d = np.array([(cx - 13, cy), (cx, cy - 13), (cx + 13, cy), (cx, cy + 13)])
    cv.drawPath(path_from(d, True), paint(C('#a3473b'), .9)); ink(cv, d, 2.2, rng, closed=True, var=.2, smooth=False, shade_side=False)
    ink(cv, [(cx + sd * 20, cy), (cx + sd * 95, cy)], 3, rng, taper=(.05, .95), shade_side=False, alpha=.85)
    for dd, r in ((24, 3.2), (34, 2.2)):
        cv.drawCircle(cx - sd * dd, cy, r, paint(INK, .85))


ornament(X0 + 78, (Y0 + Y1) / 2 - ARCH * .35, 1)
ornament(X1 - 78, (Y0 + Y1) / 2 - ARCH * .35, -1)
# estrelinhas nas pontas
for sd in (-1, 1):
    tp = tail(sd); cx = (tp[0][0] + tp[1][0]) / 2 + sd * 20; cy = Y0 + DROP + (Y1 - Y0) / 2
    star = []
    for k in range(8):
        a_ = k * np.pi / 4; r_ = 20 if k % 2 == 0 else 6
        star.append((cx + np.cos(a_ - np.pi / 2) * r_, cy + np.sin(a_ - np.pi / 2) * r_))
    cv.drawPath(path_from(np.array(star), True), paint(C('#d9b24a')))
    ink(cv, star, 1.8, rng, closed=True, var=.2, smooth=False, shade_side=False)

img = s.toarray(colorType=skia.kRGBA_8888_ColorType)
from PIL import Image
im = Image.fromarray(img, 'RGBA')
im.save(SITE / 'banner.png', optimize=True)
print('ok', im.size, 'painel', X0, X1, Y0, Y1)
