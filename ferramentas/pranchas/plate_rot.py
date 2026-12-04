"""Prancha da biblioteca: Podridão Carmesim e terras arruinadas. Grava um PNG em ferramentas/saida/pranchas (ou na pasta passada como argumento)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import *  # noqa: E402,F403
from rot import *
from veg import dead_tree
from build import standing_stones
import arch
from plate import *
OUT = sys.argv[1] if len(sys.argv) > 1 else str(PRANCHAS)
rng = np.random.default_rng(61)
W, H = 2400, 1900
g = meadow_ground(W, H, rng)
xx = np.linspace(0, 1, W)[None, :, None]
rotc = mix(mix(ROT['rust'], ROT['deep'], .35), ROT['flesh'], .1)
g = mix(g, rotc, np.clip(xx * 1.0 * np.ones((H, 1, 1)), 0, 1) * 0 + .82)
yy = np.linspace(0, 1, H)[:, None, None]
ashc = mix(ROT['ash'], C('#7d776f'), .3)
g = np.where(yy > .78, mix(g, ashc, .0) * 0 + mix(meadow_ground(W, H, np.random.default_rng(2)), ashc, .85), g)
s, cv = surface_from_array(g)
title(cv, 'Podridão Carmesim e terras arruinadas', 60, 80)
R = lambda k: np.random.default_rng(700 + k)
n = 1
caption(cv, 'Flores de podridão, monte de carne, árvore retorcida, capim vermelho, ossos', 1200, 150, 26)
rot_bloom(cv, 200, 420, 120, R(1)); badge(cv, n, 90, 200); n += 1
rot_mound(cv, 560, 430, 170, R(2)); badge(cv, n, 400, 200); n += 1
rot_tree(cv, 900, 440, 150, R(3)); rot_tree(cv, 1010, 440, 110, R(4)); badge(cv, n, 830, 200); n += 1
for k in range(8): red_tuft(cv, 1150 + k * 28, 420 + (k % 2) * 16, 30, R(10 + k))
badge(cv, n, 1130, 200); n += 1
bones(cv, 1560, 420, 90, R(20), skull=True); bones(cv, 1720, 430, 70, R(21)); badge(cv, n, 1500, 200); n += 1
consumed_tower(cv, 2080, 460, 260, R(22)); badge(cv, n, 1900, 200); n += 1
caption(cv, 'Ossada de dragão', 1200, 560, 26)
dragon_skeleton(cv, 1250, 980, 500, R(30), ang=-.12); badge(cv, n, 600, 600); n += 1
caption(cv, 'Terras arruinadas: árvores mortas cinzentas, ossos, pedras de pé e ruína', 1200, 1500, 26)
for k in range(5): dead_tree(cv, 180 + k * 95, 1790 + (k % 2) * 20, 110 + (k % 3) * 20, R(40 + k), color=mix(INK, C('#6f6a66'), .45))
badge(cv, n, 120, 1560); n += 1
for k in range(3): bones(cv, 820 + k * 110, 1780, 60, R(50 + k), skull=k == 1)
badge(cv, n, 760, 1560); n += 1
standing_stones(cv, 1380, 1760, 190, R(60)); badge(cv, n, 1180, 1560); n += 1
arch.ruin(cv, 2000, 1810, 300, R(61)); badge(cv, n, 1760, 1560); n += 1
save(s, f'{OUT}/prancha_podridao.jpg', rng)
print('ok', n - 1)
