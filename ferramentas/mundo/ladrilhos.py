"""Monta a pirâmide de ladrilhos WebP de 1024 px em t/: o nível 4 são os blocos pintados, cada nível acima é a redução 2x do de baixo."""
import os
from PIL import Image
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import BLOCOS, SITE  # noqa: E402
OUT = str(SITE / 't')
Q = {4: 80, 3: 82, 2: 85, 1: 88, 0: 90}
for l in range(5): os.makedirs(f'{OUT}/{l}', exist_ok=True)
cur = {}
for j in range(16):
    for i in range(16):
        im = Image.open(f'{BLOCOS}/c_{i:02d}_{j:02d}.png').convert('RGB')
        im.save(f'{OUT}/4/{i}_{j}.webp', 'WEBP', quality=Q[4], method=4); cur[(i, j)] = im
for l in (3, 2, 1, 0):
    n = 2 ** l; nxt = {}
    for j in range(n):
        for i in range(n):
            big = Image.new('RGB', (2048, 2048))
            for a in range(2):
                for b in range(2):
                    big.paste(cur[(2 * i + a, 2 * j + b)], (a * 1024, b * 1024))
            t = big.resize((1024, 1024), Image.LANCZOS); nxt[(i, j)] = t
            t.save(f'{OUT}/{l}/{i}_{j}.webp', 'WEBP', quality=Q[l], method=4)
    cur = nxt
tot = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(OUT) for f in fs)
print('ok', tot // 1024 // 1024, 'MB')
