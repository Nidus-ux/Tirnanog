"""Efeitos do visualizador: nuvens pintadas, anéis de onda na costa e os pontos animados
(brilhos no mar, luzes da noite, névoa nas serras e fumaça). Roda depois de cidade.py."""
import sys, json, pickle
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from caminhos import SAIDA, SITE  # noqa: E402

OUT = SITE / 'fx'
OUT.mkdir(exist_ok=True)


def pnoise(n, feat, seed, m=None):
    r = np.random.default_rng(seed); m = m or n
    w = r.standard_normal((m, n))
    fy = np.fft.fftfreq(m)[:, None]; fx = np.fft.fftfreq(n)[None, :]
    z = np.real(np.fft.ifft2(np.fft.fft2(w) * np.exp(-(fx * fx + fy * fy) * (np.pi * feat) ** 2 / 2)))
    return (z - z.mean()) / z.std()


def sm(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


# ---------- nuvens: cúmulos pintados (topo claro, barriga azulada, borda seca de aquarela) ----------
for k in range(6):
    r = np.random.default_rng(40 + k)
    Wc, Hc = 768, 448
    yy, xx = np.mgrid[0:Hc, 0:Wc].astype(np.float32)
    dens = np.zeros((Hc, Wc), np.float32)
    n_blobs = int(r.integers(9, 15))
    for b in range(n_blobs):
        cx = r.uniform(.18, .82) * Wc
        hump = 1 - abs(cx / Wc - .5) * 2
        rx = r.uniform(.07, .14) * Wc * (.7 + .6 * hump)
        cy = Hc * .66 - rx * r.uniform(.2, .9) * (.5 + hump)
        dens = np.maximum(dens, np.clip(1 - np.hypot((xx - cx) / rx, (yy - cy) / (rx * .92)), 0, 1))
    dens = np.where(yy > Hc * .68, dens * sm(Hc * .74, Hc * .68, yy), dens)   # base reta
    dens = ndi.gaussian_filter(dens, 3)
    fb = pnoise(Wc, 16, 100 + k, Hc) * .6 + pnoise(Wc, 6, 200 + k, Hc) * .4
    d = dens + fb * .06
    a = sm(.04, .3, d) * sm(.0, .06, dens)
    # luz vinda de cima-esquerda: gradiente da densidade
    gy, gx = np.gradient(ndi.gaussian_filter(d, 5))
    lit = np.clip(-(gx * .55 + gy * .85) * 60, -1, 1)
    top = np.array([1.0, .99, .96]); belly = np.array([.74, .78, .87]); warm = np.array([1.0, .95, .86])
    t = sm(Hc * .4, Hc * .7, yy)[..., None]
    col = top * (1 - t) + belly * t
    col = col + (warm - col) * np.clip(lit, 0, 1)[..., None] * .6
    col = col * (1 - np.clip(-lit, 0, 1)[..., None] * .18)
    edge = np.clip(np.hypot(*np.gradient(ndi.gaussian_filter(a, 1.5))) * 6, 0, 1)
    col = col * (1 - edge[..., None] * .12)
    grain = pnoise(Wc, 1.2, 500 + k, Hc)
    col = col * (1 + grain[..., None] * .015)
    alpha = a * (.9 + .1 * sm(-.5, 1, fb))
    img = np.dstack([np.clip(col, 0, 1), np.clip(alpha, 0, 1)])
    Image.fromarray((img * 255).astype(np.uint8), 'RGBA').save(f'{OUT}/cloud{k}.webp', 'WEBP', quality=88, method=6)
# ---------- anéis de onda: faixas de água a distâncias crescentes da costa (o visualizador pulsa uma de cada vez) ----------
F = np.load(SAIDA / 'fields.npz')
OFF = int(F['OFF']) if 'OFF' in F.files else 0   # índice = coordenada + OFF
dist = -F['coast']
keep = (F['rotw'] < .1) & (F['lake'] < .3)
for k, c in enumerate((1.1, 3.2, 5.9, 8.7)):
    w = .6 + .08 * c
    a = np.exp(-((dist - c) / w) ** 2) * keep * (dist > 0)
    rgba = np.dstack([np.full(a.shape, 255, np.uint8)] * 3 + [(np.clip(a, 0, 1) * 255).astype(np.uint8)])
    Image.fromarray(rgba, 'RGBA').save(OUT / f'ring{k}.webp', 'WEBP', lossless=True, method=6)
# ---------- pontos ----------
r = np.random.default_rng(3)
cand = np.argwhere((dist > 5) & keep)
pick = cand[r.choice(len(cand), 1300, replace=False)]
spark = [[int(x) - OFF, int(y) - OFF, round(float(np.clip(sm(3, 30, dist[y, x]), .13, 1)), 2)] for y, x in pick]


def h01(i, k):
    x = np.sin(i * 127.1 + k * 311.7) * 43758.5453
    return x - np.floor(x)


O = pickle.load(open(SAIDA / 'objects.pkl', 'rb'))
# nas casas da cidade grande só parte das janelas acende, senão vira um borrão de luz
lights = [[round(o['x'], 1), round(o['y'] - o['s'] * .35, 1), 1] for i, o in enumerate(O)
          if o['k'] == 'house' and not o.get('nolight') and (not o.get('city') or h01(i, 1) < .45)]
lights += [[round(o['x'], 1), round(o['y'] - o['s'] * (1.1 if o['k'] == 'lighthouse' else .5), 1), 3] for o in O if o['k'] in ('castle', 'lighthouse')]
lights += [[round(o['x'], 1), round(o['y'] - o['s'] * .7, 1), 2] for o in O if o['k'] in ('tower', 'temple', 'windmill', 'mine') and not o.get('nolight')]
# Camelot e a Távola: janelas acesas no salão, nas torres e na rotunda
for o in O:
    if o['k'] == 'camelot':
        lights += [[round(o['x'] + dx * o['s'], 1), round(o['y'] + dy * o['s'], 1), 2] for dx, dy in ((-.2, -.33), (-.32, -.33), (.2, -.55), (.2, -.8), (-.5, -.4), (.43, -.45), (-.66, -.2), (.68, -.25))]
    elif o['k'] == 'colegio':
        lights += [[round(o['x'] + dx * o['s'], 1), round(o['y'] - .1 * o['s'], 1), 2] for dx in (-.2, 0, .2)]
    elif o['k'] == 'tavola':
        lights += [[round(o['x'] + dx * o['s'], 1), round(o['y'] - .13 * o['s'], 1), 2] for dx in (-.22, 0, .22)]
big = [o for o in O if o['k'] == 'mtn' and o['big'] and o['H'] > 30]
fog = [[round(o['x'], 1), round(o['y'] - o['H'] * .35, 1), round(o['W'] * .9, 1)] for o in r.choice(big, min(70, len(big)), replace=False)]
d = json.load(open(SITE / 'data.json'))
places = [p for p in d['places'] if p['n'] and p['t'] in ('castelo', 'cidade', 'vila', 'forja', 'templo', 'fazenda', 'porto')]
smoke = [[p['x'], p['y'] - 4, 2 if p['t'] in ('castelo', 'cidade', 'forja', 'porto') else 1] for p in places]
smoke += [[288, 1215, 1], [318, 1290, 1], [262, 1305, 1], [345, 1268, 1]]   # chaminés espalhadas por Velha Pulchritus
d['fx'] = {'lights': lights, 'fog': fog, 'smoke': smoke, 'spark': spark}
d['mundo'] = {'x0': -OFF, 'y0': -OFF, 'w': int(dist.shape[1]), 'h': int(dist.shape[0])}   # limites do mundo, para o visualizador
json.dump(d, open(SITE / 'data.json', 'w'), separators=(',', ':'), ensure_ascii=False)
print('luzes', len(lights), 'névoa', len(fog), 'fumaça', len(smoke), 'brilhos', len(spark))
