"""Montagem de pranchas: fundo pintado, numeração e títulos."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import *  # noqa: E402,F403
from core import *
from PIL import Image

FONT = skia.Typeface('DejaVu Serif', skia.FontStyle.Bold())
FONTR = skia.Typeface('DejaVu Sans')


def meadow_ground(w, h, rng, base=None):
    base = P['pla'] if base is None else base
    n1 = smooth_noise((h, w), 380, rng, 3); n2 = smooth_noise((h, w), 90, rng, 3)
    img = mix(base, P['plb'], np.clip(.4 + .15 * n1, 0, 1)[..., None])
    img = img * (1 + .02 * n2)[..., None]
    return img.astype(np.float32)


def surface_from_array(arr):
    a = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
    s = skia.Surface(arr.shape[1], arr.shape[0])
    s.getCanvas().drawImage(skia.Image.fromarray(np.ascontiguousarray(a), colorType=skia.kRGBA_8888_ColorType), 0, 0)
    return s, s.getCanvas()


def badge(cv, n, x, y, r=22):
    cv.drawCircle(x + 2, y + 3, r, paint(INK, .25, blur=3))
    cv.drawCircle(x, y, r, paint(P['paper']))
    cv.drawCircle(x, y, r, paint(INK, 1, stroke=2.5))
    f = skia.Font(FONT, r * 1.05)
    t = str(n); wdt = f.measureText(t)
    cv.drawString(t, x - wdt / 2, y + r * .38, f, paint(INK))


def caption(cv, text, x, y, size=22, color=None):
    f = skia.Font(FONTR, size)
    cv.drawString(text, x - f.measureText(text) / 2, y, f, paint(mix(INK, P['shd'], .3) if color is None else color))


def title(cv, text, x, y, size=44):
    f = skia.Font(FONT, size)
    cv.drawString(text, x, y, f, paint(INK))


def save(s, path, rng, finish=True):
    img = to_array(s)
    if finish:
        img = paper_finish(img, rng)
    Image.fromarray((img * 255).astype(np.uint8)).save(path, quality=92)
    return img
