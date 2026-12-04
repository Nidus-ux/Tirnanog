"""Prancha da biblioteca: construções. Grava um PNG em ferramentas/saida/pranchas (ou na pasta passada como argumento)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import *  # noqa: E402,F403
from arch import *
from plate import *
OUT = sys.argv[1] if len(sys.argv) > 1 else str(PRANCHAS)
rng = np.random.default_rng(41)
W, H = 2400, 3300
s, cv = surface_from_array(meadow_ground(W, H, rng))
title(cv, 'Construções', 60, 80)
R = lambda k: np.random.default_rng(900 + k)
n = 1

caption(cv, 'Casas: empena, comprida, sobrado · telha, ardósia, palha, musgo · enxaimel e base de pedra', 1200, 150, 26)
row1 = [(220, 'telha', 'gable', False, None), (520, 'ardósia', 'gable', True, None), (870, 'palha', 'long', False, None), (1260, 'telha', 'long', True, True),
        (1650, 'musgo', 'gable', False, True), (2040, 'ardósia', 'sobrado', True, None)]
for i, (x, rf, kd, tb, sb) in enumerate(row1):
    house(cv, x, 520, 200 if kd != 'long' else 190, R(i), roof=rf, kind=kd, timber=tb, stone_base=sb)
    badge(cv, n, x - 120, 200); n += 1

caption(cv, 'Na escala do mapa (mesmas funções, detalhe reduzido automaticamente)', 1200, 640, 26)
pts = [(140 + k * 95 + (k % 2) * 20, 790 + (k % 3) * 34) for k in range(22)]
for k, (px, py) in enumerate(sorted(pts, key=lambda t: t[1])):
    house(cv, px, py, R(30 + k).uniform(48, 62), R(30 + k), roof=['telha', 'telha', 'ardósia', 'palha', 'musgo'][k % 5], kind=['gable', 'long', 'gable', 'sobrado'][k % 4])
badge(cv, n, 80, 680); n += 1

caption(cv, 'Torres, moinho e farol', 1200, 930, 26)
tower(cv, 220, 1500, 260, R(50)); badge(cv, n, 100, 980); n += 1
tower(cv, 520, 1500, 230, R(51), crenel=True, banner=True, hgt=.85); badge(cv, n, 400, 980); n += 1
windmill(cv, 900, 1500, 300, R(52)); badge(cv, n, 740, 980); n += 1
lighthouse(cv, 1350, 1500, 300, R(53)); badge(cv, n, 1180, 980); n += 1
well(cv, 1750, 1490, 200, R(54)); badge(cv, n, 1640, 980); n += 1
tower(cv, 2100, 1500, 170, R(55), roof='telha', banner=False, hgt=.7); badge(cv, n, 2000, 980); n += 1

caption(cv, 'Castelo e templo', 1200, 1620, 26)
castle(cv, 640, 2300, 400, R(60)); badge(cv, n, 100, 1680); n += 1
temple(cv, 1750, 2280, 420, R(61)); badge(cv, n, 1320, 1680); n += 1

caption(cv, 'Ruína e mina', 1200, 2480, 26)
ruin(cv, 600, 3050, 420, R(70)); badge(cv, n, 200, 2560); n += 1
mine(cv, 1700, 3050, 400, R(71)); badge(cv, n, 1240, 2560); n += 1
save(s, f'{OUT}/prancha_construcoes.jpg', rng)
print('ok', n - 1)
