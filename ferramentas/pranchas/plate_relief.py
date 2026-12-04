"""Prancha da biblioteca: relevo. Grava um PNG em ferramentas/saida/pranchas (ou na pasta passada como argumento)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import *  # noqa: E402,F403
from relief import *
from veg import pine
from plate import *
OUT = sys.argv[1] if len(sys.argv) > 1 else str(PRANCHAS)
rng = np.random.default_rng(5)
W, H = 2400, 2500
s, cv = surface_from_array(meadow_ground(W, H, rng))
title(cv, 'Relevo', 60, 80)
n = 1
caption(cv, 'Montanhas: picos únicos, maciços, nevadas e de terra', 560, 150, 26)
specs = [(330, 330, 0, None, 'pedra'), (380, 300, 1, None, 'pedra'), (440, 360, 2, True, 'pedra'), (360, 260, 2, False, 'pedra'), (300, 210, 1, False, 'terra'), (420, 230, 3, False, 'terra')]
for i, (w, h, pk, sn, colr) in enumerate(specs):
    x, y = 230 + (i % 3) * 760, 600 + (i // 3) * 470
    mountain(cv, x + 120, y, w, h, np.random.default_rng(20 + i), snow=sn, peaks=pk, color=colr)
    badge(cv, n, x - 120, y - h - 20); n += 1
caption(cv, 'Colinas e rochedos', 400, 1210, 26)
for i in range(4):
    x, y = 200 + i * 300, 1420
    hill(cv, x, y, rng.uniform(220, 300), rng.uniform(70, 110), np.random.default_rng(40 + i), color=[P['meadow'], mix(P['meadow'], P['dry'], .6), mix(P['meadow'], P['fmd'], .3), P['meadow']][i])
    badge(cv, n, x - 120, 1270); n += 1
for i in range(4):
    x, y = 1430 + i * 230, 1420
    for k in range(int(rng.integers(1, 4))):
        rock(cv, x + rng.normal(0, 40), y + rng.normal(0, 10), rng.uniform(22, 55), np.random.default_rng(60 + i * 5 + k), moss=(i == 3))
    badge(cv, n, x - 60, 1290); n += 1
caption(cv, 'Falésia sobre o mar', 400, 1560, 26)
# mar + falésia
sea = path_from([(60, 1760), (1100, 1760), (1100, 1950), (60, 1950)], True)
cv.drawPath(sea, paint(P['shal']))
cliff(cv, [(60, 1690), (300, 1680), (520, 1705), (760, 1690), (1000, 1712), (1100, 1700)], np.random.default_rng(70), depth=70)
for k in range(30):
    fx = 70 + k * 35
    ink(cv, [(fx, 1772 + rng.normal(0, 3)), (fx + 22, 1774 + rng.normal(0, 3))], 3, rng, color=P['foam'], alpha=.85, shade_side=False)
badge(cv, n, 60, 1620); n += 1
# cordilheira composta
caption(cv, 'Cordilheira composta: espinha alta no centro, picos menores nas bordas, colinas no pé', 1200, 1580, 24)
items = []
cx0, cy0 = 1750, 2300
for k in range(24):
    t = rng.uniform(-1, 1)
    x = cx0 + t * 560 + rng.normal(0, 40)
    y = cy0 - 140 + abs(t) * 120 + rng.normal(0, 60)
    sc_ = (1 - abs(t)) ** 1.2
    items.append((y, 'm', x, 170 + 300 * sc_, 80 + 260 * sc_))
for k in range(9):
    t = rng.uniform(-1.1, 1.1)
    items.append((cy0 + 40 + rng.normal(0, 30), 'h', cx0 + t * 620, rng.uniform(140, 200), rng.uniform(40, 60)))
for k in range(10):
    items.append((cy0 + rng.uniform(40, 130), 'p', cx0 + rng.uniform(-650, 650), 0, 0))
for y, kind, x, w, h in sorted(items):
    rr = np.random.default_rng(int(x * 13 + y))
    if kind == 'm': mountain(cv, x, y, w, h, rr, detail=.7)
    elif kind == 'h': hill(cv, x, y, w, h, rr)
    else: pine(cv, x, y, rr.uniform(70, 100), rr)
badge(cv, n, 1180, 1640); n += 1
save(s, f'{OUT}/prancha_relevo.jpg', rng)
print('ok', n - 1)
