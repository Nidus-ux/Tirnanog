"""Prancha da biblioteca: ocupação humana (campos, pontes, detalhes). Grava um PNG em ferramentas/saida/pranchas (ou na pasta passada como argumento)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import *  # noqa: E402,F403
from build import *
from veg import tree
from water import river_system, coast_raster, coast_lines
from plate import *
OUT = sys.argv[1] if len(sys.argv) > 1 else str(PRANCHAS)
rng = np.random.default_rng(11)
W, H = 2400, 3150
yy, xx = np.mgrid[:H, :W]
land = ~((yy > 2440 + 30 * np.sin(xx / 160)) & (xx < 1250 + 40 * np.sin(yy / 90)))
sea, sd = coast_raster(land, np.random.default_rng(3))
ground = meadow_ground(W, H, rng)
ground = mix(ground, P['sand'], (np.clip(1 - sd / 20, 0, 1) * land)[..., None] * .8)
s, cv = surface_from_array(np.where(land[..., None], ground, sea))
coast_lines(cv, sd, np.random.default_rng(4))
title(cv, 'Ocupação', 60, 80)
n = 1
R = lambda k: np.random.default_rng(100 + k)

caption(cv, 'Casas: empena e comprida, telha, ardósia, palha, musgo, enxaimel', 760, 150, 26)
specs = [('telha', 'gable', False), ('ardósia', 'gable', True), ('palha', 'long', False), ('telha', 'long', True), ('musgo', 'gable', False), ('palha', 'gable', False)]
for i, (rf, kd, tb) in enumerate(specs):
    x = 190 + i * 230
    house(cv, x, 420, 150, R(i), roof=rf, kind=kd, timber=tb)
    badge(cv, n, x - 70, 210); n += 1
# escala de mapa (pequenas)
caption(cv, 'Na escala do mapa', 1850, 150, 26)
for k in range(7):
    house(cv, 1640 + (k % 4) * 110 + (k // 4) * 50, 330 + (k // 4) * 90, 60, R(20 + k), roof=['telha', 'ardósia', 'palha'][k % 3], kind=['gable', 'long'][k % 2])
badge(cv, n, 1580, 210); n += 1

caption(cv, 'Torres, castelo, moinho, templo, ruína, mina', 700, 560, 26)
tower(cv, 180, 900, 170, R(30)); badge(cv, n, 100, 610); n += 1
tower(cv, 360, 900, 150, R(31), crenel=True, banner=False); badge(cv, n, 290, 610); n += 1
castle(cv, 690, 960, 185, R(32)); badge(cv, n, 480, 610); n += 1
windmill(cv, 1160, 930, 190, R(33)); badge(cv, n, 1040, 610); n += 1
temple(cv, 1450, 930, 220, R(34)); badge(cv, n, 1300, 610); n += 1
ruin(cv, 1800, 930, 220, R(35)); badge(cv, n, 1640, 610); n += 1
mine(cv, 2160, 930, 200, R(36)); badge(cv, n, 1990, 610); n += 1

caption(cv, 'Campos: trigo, verde, arado, pasto, lavanda, pomar', 620, 1080, 26)
kinds = ['trigo', 'verde', 'arado', 'pasto', 'lavanda', 'pomar']
for i, k in enumerate(kinds):
    x0, y0 = 90 + (i % 3) * 390, 1130 + (i // 3) * 300
    rr = R(40 + i)
    pts = [(x0, y0 + 30), (x0 + 320, y0 + rr.uniform(0, 25)), (x0 + 340 + rr.uniform(-10, 10), y0 + 240), (x0 + 20, y0 + 255)]
    field(cv, pts, k, rr, ang=rr.uniform(-.5, .5))
    badge(cv, n, x0 - 10, y0 - 5); n += 1
# colcha de retalhos com sebes e cerca
caption(cv, 'Colcha de campos com sebes, cerca e trilha', 1800, 1080, 26)
gx, gy = 1340, 1150
grid = [[(gx, gy), (gx + 300, gy + 10), (gx + 290, gy + 200), (gx + 10, gy + 210)],
        [(gx + 300, gy + 10), (gx + 560, gy - 10), (gx + 580, gy + 190), (gx + 290, gy + 200)],
        [(gx + 560, gy - 10), (gx + 950, gy + 20), (gx + 940, gy + 210), (gx + 580, gy + 190)],
        [(gx + 10, gy + 210), (gx + 290, gy + 200), (gx + 300, gy + 450), (gx, gy + 460)],
        [(gx + 290, gy + 200), (gx + 580, gy + 190), (gx + 600, gy + 440), (gx + 300, gy + 450)],
        [(gx + 580, gy + 190), (gx + 940, gy + 210), (gx + 950, gy + 450), (gx + 600, gy + 440)]]
gk = ['trigo', 'verde', 'pasto', 'arado', 'trigo', 'lavanda']
for i, (pts, k) in enumerate(zip(grid, gk)):
    field(cv, np.array(pts) + R(50 + i).normal(0, 2, (4, 2)), k, R(50 + i), ang=R(60 + i).uniform(-.6, .6))
hedge(cv, (gx + 295, gy + 5), (gx + 295, gy + 450), R(70))
hedge(cv, (gx + 5, gy + 205), (gx + 580, gy + 195), R(71))
fence(cv, [(gx + 580, gy + 195), (gx + 945, gy + 210)], R(72))
trail(cv, [(gx - 20, gy + 520), (gx + 300, gy + 470), (gx + 620, gy + 470), (gx + 980, gy + 520)], 3.5, R(73))
house(cv, gx + 460, gy + 330, 70, R(74), roof='palha', kind='long')
for k in range(5):
    tree(cv, gx + 700 + k * 40 + R(75 + k).normal(0, 10), gy + 330 + R(80 + k).normal(0, 20), R(85 + k).uniform(18, 26), R(90 + k))
badge(cv, n, gx - 30, gy - 30); n += 1

caption(cv, 'Estradas e travessias: estrada real, trilha, ponte de pedra, ponte de madeira, píer', 1200, 1860, 26)
ry = 2050
royal_road(cv, [(80, ry + 40), (300, ry - 10), (520, ry + 30), (760, ry - 20)], 18, R(100)); badge(cv, n, 80, ry - 70); n += 1
trail(cv, [(820, ry + 40), (980, ry - 20), (1100, ry + 40), (1260, ry - 10)], 3.5, R(101)); badge(cv, n, 820, ry - 70); n += 1
# rio com duas pontes
rr = R(102)
rivers = [(np.array([(1420, 1910), (1480, 2100), (1440, 2300), (1500, 2560)]), 30, 42, 1),
          (np.array([(1900, 1910), (1960, 2120), (1910, 2330), (1980, 2560)]), 18, 26, 2)]
river_system(cv, rivers, rr)
royal_road(cv, [(1300, 2160), (1400, 2140), (1520, 2150), (1600, 2170)], 18, R(103))
stone_bridge(cv, 1468, 2145, 110, 30, np.radians(2), R(104)); badge(cv, n, 1340, 2000); n += 1
trail(cv, [(1820, 2230), (1880, 2215), (1990, 2225), (2060, 2250)], 3.5, R(105))
wood_bridge(cv, 1935, 2224, 70, 16, np.radians(4), R(106)); badge(cv, n, 1820, 2120); n += 1
# píer na costa
pier(cv, 500, 2420, 150, np.radians(88), R(107)); badge(cv, n, 420, 2330); n += 1
house(cv, 600, 2400, 80, R(108), roof='ardósia', kind='long')
house(cv, 370, 2410, 70, R(109), roof='telha')
lighthouse(cv, 1120, 2440, 170, R(110)); badge(cv, n, 1010, 2190); n += 1

caption(cv, 'Detalhes: palheiros, acampamento, poço, círculo de pedras, cemitério, placa', 1780, 2440, 26)
dy = 2700
for k in range(3):
    haystack(cv, 1380 + k * 70 + R(120 + k).normal(0, 8), dy + (k % 2) * 30, 70, R(120 + k))
badge(cv, n, 1340, dy - 110); n += 1
tent(cv, 1640, dy, 110, R(130)); tent(cv, 1780, dy + 40, 90, R(131), col=mix(P['roof'], P['wall'], .5)); campfire(cv, 1720, dy + 90, 60, R(132))
badge(cv, n, 1590, dy - 110); n += 1
well(cv, 2020, dy + 20, 120, R(140)); badge(cv, n, 1950, dy - 110); n += 1
signpost(cv, 2250, dy + 30, 120, R(141)); badge(cv, n, 2210, dy - 110); n += 1
standing_stones(cv, 1560, 2980, 170, R(150)); badge(cv, n, 1360, 2870); n += 1
graveyard(cv, 2050, 2960, 180, R(160)); badge(cv, n, 1870, 2870); n += 1
save(s, f'{OUT}/prancha_ocupacao.jpg', rng)
print('ok', n - 1)
