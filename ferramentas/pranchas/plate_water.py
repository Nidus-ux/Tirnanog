"""Prancha da biblioteca: água. Grava um PNG em ferramentas/saida/pranchas (ou na pasta passada como argumento)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import *  # noqa: E402,F403
from water import *
from relief import rock
from veg import pine, tuft
from plate import *
OUT = sys.argv[1] if len(sys.argv) > 1 else str(PRANCHAS)
rng = np.random.default_rng(9)
W, H = 2400, 2500
# ---- costa em raster: terra no alto, baía embaixo ----
yy, xx = np.mgrid[:H, :W]
nz = smooth_noise((H, W), 260, np.random.default_rng(2), 4)
land = (yy < 1640 + 170 * np.sin(xx / 380) + 70 * nz)
land |= ((xx - 1850) ** 2 / 170 ** 2 + (yy - 2170) ** 2 / 95 ** 2 + .25 * nz) < 1  # ilhota
sea, sd = coast_raster(land, np.random.default_rng(3))
ground = meadow_ground(W, H, rng)
beach = np.clip(1 - sd / 26, 0, 1) * land
ground = mix(ground, P['sand'], beach[..., None] * .9)
img = np.where(land[..., None], ground, sea)
s, cv = surface_from_array(img)
title(cv, 'Água', 60, 80)
n = 1
caption(cv, 'Rios: córrego com nascente, rio médio, rio largo sinuoso, confluência', 700, 150, 26)
river_system(cv, [([(120, 260), (200, 330), (180, 430), (260, 520), (240, 640)], 1.5, 16, 10)], rng)
badge(cv, n, 80, 220); n += 1
river_system(cv, [([(420, 240), (520, 340), (470, 460), (560, 560), (520, 680)], 26, 34, 11)], rng)
badge(cv, n, 380, 220); n += 1
river_system(cv, [([(760, 240), (880, 300), (860, 400), (960, 500), (940, 620), (1020, 690)], 44, 58, 12)], rng)
badge(cv, n, 720, 220); n += 1
river_system(cv, [([(1280, 230), (1350, 360), (1420, 480), (1500, 680)], 30, 46, 13), ([(1720, 240), (1640, 380), (1430, 470)], 3, 26, 14), ([(1560, 230), (1520, 320), (1395, 395)], 2, 14, 15)], rng)
badge(cv, n, 1240, 220); n += 1
# 5 lago com juncos e vitórias-régias
caption(cv, 'Lago, pântano e corredeira', 2050, 150, 26)
lake(cv, 2050, 420, 210, 130, np.random.default_rng(15))
badge(cv, n, 1830, 230); n += 1
# 6 pântano
caption(cv, 'Pântano', 300, 830, 26)
marsh(cv, 380, 1000, 560, 260, np.random.default_rng(16))
badge(cv, n, 80, 830); n += 1
# 7 rio cruzando rochedo (corredeira)
river_system(cv, [([(900, 820), (960, 930), (940, 1060), (1010, 1180)], 40, 46, 17)], rng)
for k in range(6):
    rx_, ry_ = 945 + rng.normal(0, 12), 950 + k * 30 + rng.normal(0, 5)
    cv.drawOval(skia.Rect(rx_ - 18, ry_ - 6, rx_ + 22, ry_ + 10), paint(P['foam'], .8, blur=3))
    rock(cv, rx_, ry_ + 4, rng.uniform(11, 16), np.random.default_rng(170 + k))
for k in range(8):
    waves(cv, 945 + rng.normal(0, 12), 965 + k * 22, 8, rng)
badge(cv, n, 830, 830); n += 1
# 8 rio desembocando no mar (foz com delta e banco de areia)
caption(cv, 'Foz no mar, costa com linhas d\'água, ilhota e ondas', 1500, 830, 26)
rmask = river_system(cv, [([(1350, 900), (1420, 1050), (1380, 1250), (1460, 1450), (1450, 1700)], 22, 64, 18)], rng, land=ndi.binary_dilation(land, iterations=4))
badge(cv, n, 1300, 880); n += 1
coast_lines(cv, sd, np.random.default_rng(19), exclude=rmask > .3)
badge(cv, n, 2200, 1650); n += 1
for k in range(14):
    x, y = rng.uniform(150, W - 150), rng.uniform(1950, H - 120)
    if not land[int(y), int(x)] and sd[int(y), int(x)] < -90:
        waves(cv, x, y, rng.uniform(12, 20), rng, n=int(rng.integers(1, 3)))
badge(cv, n, 1000, 2250); n += 1
# vegetação de beira
for k in range(26):
    x = rng.uniform(1700, 2350); y = rng.uniform(900, 1500)
    if land[int(y) + 40, int(x)]:
        pine(cv, x, y, rng.uniform(80, 120), np.random.default_rng(int(x + y)))
for k in range(16):
    x = rng.uniform(100, 1200); y = rng.uniform(1250, 1560)
    if land[int(y) + 30, int(x)] and sd[int(y), int(x)] > 40:
        tuft(cv, x, y, rng.uniform(30, 44), np.random.default_rng(int(x * 3 + y)))
save(s, f'{OUT}/prancha_agua.jpg', rng)
print('ok', n - 1)
