"""Prancha da biblioteca: vegetação. Grava um PNG em ferramentas/saida/pranchas (ou na pasta passada como argumento)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import *  # noqa: E402,F403
from veg import *
from plate import *
OUT = sys.argv[1] if len(sys.argv) > 1 else str(PRANCHAS)
import os; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(3)
W, H = 2400, 2600
s, cv = surface_from_array(meadow_ground(W, H, rng))
title(cv, 'Vegetação', 60, 80)
n = 1
# --- pinheiros ---
caption(cv, 'Pinheiros: verde, escuro, claro, azulado, neve, outono e um bosque', 600, 150, 26)
tints = ['verde', 'escuro', 'claro', 'azulado', 'neve', 'outono']
for i, t in enumerate(tints):
    x, y = 170 + i * 300, 560
    pine(cv, x, y, 330, np.random.default_rng(10 + i), tint=t)
    badge(cv, n, x - 110, 230); caption(cv, t, x, y + 70); n += 1
# bosque
bx, by = 2050, 330
pts = [(bx + rng.normal(0, 80), by + rng.uniform(0, 240)) for _ in range(14)]
for (x, y) in sorted(pts, key=lambda p: p[1]):
    pine(cv, x, y, rng.uniform(120, 170), np.random.default_rng(int(x * 7 + y)), tint=rng.choice(['verde', 'verde', 'escuro', 'claro']))
badge(cv, n, 1900, 230); caption(cv, 'bosque', 2050, 630); n += 1
# --- árvores de copa ---
caption(cv, 'Árvores de copa: formatos e estações', 600, 760, 26)
specs = [('verão', 'redonda'), ('escura', 'larga'), ('clara', 'alta'), ('outono', 'redonda'), ('ferrugem', 'larga'), ('florida', 'redonda'), ('oliva', 'alta')]
for i, (t, sh) in enumerate(specs):
    x, y = 170 + i * 320, 1230
    tree(cv, x, y, 105, np.random.default_rng(40 + i), tint=t, shape=sh)
    badge(cv, n, x - 120, 840); caption(cv, f'{t}, {sh}', x, y + 60); n += 1
# --- arbustos ---
caption(cv, 'Arbustos e sebes', 420, 1400, 26)
for i, (t, b) in enumerate([('verão', False), ('escura', False), ('clara', True), ('outono', False), ('oliva', False)]):
    x, y = 140 + i * 220, 1620
    bush(cv, x, y, 62, np.random.default_rng(70 + i), tint=t, berries=b)
    badge(cv, n, x - 80, 1470); n += 1
# sebe
for k in range(12):
    bush(cv, 1250 + k * 52 + rng.normal(0, 4), 1620 + rng.normal(0, 4), rng.uniform(26, 36), np.random.default_rng(90 + k), tint=rng.choice(['verão', 'escura']))
badge(cv, n, 1220, 1470); caption(cv, 'sebe', 1540, 1700); n += 1
# --- chão: capim, juncos, flores, mortas ---
caption(cv, 'Capim, juncos, flores e árvores mortas', 520, 1820, 26)
for i in range(5):
    x, y = 120 + i * 150, 2050
    tuft(cv, x, y, 90, np.random.default_rng(100 + i), dry=(i >= 3))
    if i in (0, 3): badge(cv, n, x - 40, 1900); n += 1
for i in range(3):
    reeds(cv, 950 + i * 140, 2060, 120, np.random.default_rng(120 + i))
badge(cv, n, 900, 1900); n += 1
for i, c in enumerate([P['bloom'], C('#f2efe0'), C('#9b86c9'), C('#e7c75a')]):
    flowers(cv, 1430 + i * 130, 2040, 110, np.random.default_rng(130 + i), color=c)
badge(cv, n, 1380, 1900); n += 1
for i in range(3):
    dead_tree(cv, 1980 + i * 140, 2100, rng.uniform(210, 260), np.random.default_rng(140 + i))
badge(cv, n, 1930, 1880); n += 1
# --- borda de mata (teste de transição) ---
caption(cv, 'Transição: campo → orla → mata', 520, 2230, 26)
items = []
for k in range(140):
    x = rng.uniform(80, W - 80); y = rng.uniform(2300, 2560)
    dens = (x / W)
    r = rng.random()
    if r < dens * .9:
        items.append((y, 'pine' if x > W * .62 else 'tree', x))
    elif r < dens * .9 + .1:
        items.append((y, 'bush', x))
    elif r < dens + .25:
        items.append((y, 'tuft', x))
for y, kind, x in sorted(items):
    rr = np.random.default_rng(int(x * 3 + y))
    if kind == 'pine': pine(cv, x, y, rr.uniform(110, 150), rr, tint=rr.choice(['verde', 'escuro']))
    elif kind == 'tree': tree(cv, x, y, rr.uniform(36, 48), rr, tint=rr.choice(['verão', 'escura', 'clara']))
    elif kind == 'bush': bush(cv, x, y, rr.uniform(22, 30), rr)
    else: tuft(cv, x, y, rr.uniform(30, 45), rr)
badge(cv, n, 60, 2280); n += 1
save(s, f'{OUT}/prancha_vegetacao.jpg', rng)
print('ok', n - 1)
