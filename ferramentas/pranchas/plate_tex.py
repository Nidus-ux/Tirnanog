"""Prancha da biblioteca: texturas de área. Grava um PNG em ferramentas/saida/pranchas (ou na pasta passada como argumento)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import *  # noqa: E402,F403
from tex import *
from water import blob_pts
from plate import *
OUT = sys.argv[1] if len(sys.argv) > 1 else str(PRANCHAS)
rng = np.random.default_rng(21)
W, H = 2400, 2350
s, cv = surface_from_array(meadow_ground(W, H, rng))
title(cv, 'Texturas e massas', 60, 80)
R = lambda k: np.random.default_rng(300 + k)


def blob(cx, cy, rx, ry, k):
    return blob_pts(cx, cy, rx, ry, R(k), n=12)[0]


cells = [
    ('Floresta decídua', lambda p, r: forest_mass(cv, p, r, 'decídua', 15)),
    ('Floresta de pinheiros', lambda p, r: forest_mass(cv, p, r, 'pinheiro', 13)),
    ('Floresta mista', lambda p, r: forest_mass(cv, p, r, 'misto', 14)),
    ('Floresta de outono', lambda p, r: forest_mass(cv, p, r, 'outono', 15)),
    ('Capim alto', lambda p, r: (wash(cv, p, mix(P['meadow'], P['plb'], .5), r, bloom=True, edge=.15), grass_strokes(cv, p, r, 1.4))),
    ('Chão seco rachado', lambda p, r: (wash(cv, p, P['dry'], r, bloom=True, edge=.25), dry_cracks(cv, p, r, 34))),
    ('Areia e dunas', lambda p, r: (wash(cv, p, P['sand'], r, bloom=True, edge=.2), sand_stipple(cv, p, r))),
    ('Neve', lambda p, r: snowfield(cv, p, r)),
    ('Pedregulho', lambda p, r: (wash(cv, p, mix(P['rock'], P['dry'], .4), r, bloom=True, edge=.25), pebbles(cv, p, r))),
    ('Brejo', lambda p, r: bog(cv, p, r)),
    ('Podridão Carmesim', lambda p, r: blight(cv, p, r)),
]
n = 1
for i, (name, fn) in enumerate(cells):
    col, row = i % 3, i // 3
    cx, cy = 420 + col * 780, 380 + row * 520
    p = blob(cx, cy, 300, 175, i)
    fn(p, R(50 + i))
    caption(cv, name, cx, cy + 250, 24)
    badge(cv, n, cx - 320, cy - 170); n += 1
# papel: sem e com acabamento (metade/metade)
cx, cy = 420 + 2 * 780, 380 + 3 * 520
caption(cv, 'Papel: cru | com grão e granulação', cx, cy + 250, 24)
badge(cv, n, cx - 320, cy - 170); n += 1
img = to_array(s)
patch = img[cy - 170:cy + 170, cx:cx + 320]
img[cy - 170:cy + 170, cx:cx + 320] = paper_finish(patch.copy(), R(99), strength=2.)
s2, cv2 = surface_from_array(img)
cv2.drawLine(cx, cy - 175, cx, cy + 175, paint(INK, .6, stroke=2)); cv2.drawRect(skia.Rect(cx - 320, cy - 170, cx + 320, cy + 170), paint(INK, .6, stroke=2))
save(s2, f'{OUT}/prancha_texturas.jpg', rng)
print('ok', n - 1)
