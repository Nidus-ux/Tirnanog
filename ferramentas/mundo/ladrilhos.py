"""Monta a pirâmide de ladrilhos WebP de 2048 px em t/ (níveis 0 a 3). Por baixo é uma pirâmide de 1024 px em que o
nível mais fino são os blocos pintados e cada nível acima é a redução 2x do de baixo; cada ladrilho gravado junta 2x2
dessas peças, o que deixa o site com um quarto dos arquivos. Os blocos vão de B0 a B1 (índices de pintar.py, que podem ser negativos depois de expandir.py); no
ladrilho, o índice começa em zero no canto noroeste do mundo."""
import os, shutil
import numpy as np
from PIL import Image
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import BLOCOS, SAIDA, SITE  # noqa: E402
OUT = str(SITE / 't')
F = np.load(SAIDA / 'fields.npz')
OFF = int(F['OFF']) if 'OFF' in F.files else 0
WE = F['coast'].shape[0]
B0, B1 = -OFF // 128, (WE - OFF) // 128           # blocos de B0 até B1 - 1
NB = B1 - B0
Q = {3: 80, 2: 82, 1: 85, 0: 88}
if os.path.isdir(OUT): shutil.rmtree(OUT)
for l in range(4): os.makedirs(f'{OUT}/{l}', exist_ok=True)
cur = {}
for j in range(NB):
    for i in range(NB):
        im = Image.open(f'{BLOCOS}/c_{i + B0:02d}_{j + B0:02d}.png').convert('RGB')
        cur[(i, j)] = im
n = NB


def junta(pecas, n, l):
    """Grava o nível l: cada ladrilho de 2048 px são 2x2 peças de 1024 px."""
    for j in range((n + 1) // 2):
        for i in range((n + 1) // 2):
            big = Image.new('RGB', (2048, 2048), (40, 79, 128))
            for a in range(2):
                for b in range(2):
                    if (2 * i + a, 2 * j + b) in pecas: big.paste(pecas[(2 * i + a, 2 * j + b)], (a * 1024, b * 1024))
            big.save(f'{OUT}/{l}/{i}_{j}.webp', 'WEBP', quality=Q[l], method=4)


junta(cur, n, 3)
for l in (2, 1, 0):
    n2 = (n + 1) // 2; nxt = {}
    for j in range(n2):
        for i in range(n2):
            big = Image.new('RGB', (2048, 2048), (40, 79, 128))
            for a in range(2):
                for b in range(2):
                    if (2 * i + a, 2 * j + b) in cur: big.paste(cur[(2 * i + a, 2 * j + b)], (a * 1024, b * 1024))
            nxt[(i, j)] = big.resize((1024, 1024), Image.LANCZOS)
    cur = nxt; n = n2
    junta(cur, n, l)
tot = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(OUT) for f in fs)
print('ok', tot // 1024 // 1024, 'MB', '| blocos', NB, 'x', NB)
