"""Regras de posicionamento: tudo que é desenhado consulta um mapa de ocupação antes de ir para o papel.

A ideia central: cada elemento tem uma PEGADA (a área que o desenho cobre na folha, não só o ponto da base).
Uma montanha de 300px de largura plantada a 40px de um rio passa por cima dele se só a base for checada,
que era o defeito do mapa antigo. Aqui a pegada inteira é testada contra as máscaras de bloqueio."""
from core import *
from scipy import ndimage as ndi


class Occ:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.layers = {}          # nome -> máscara booleana
        self.dist = {}            # cache de distância até a camada

    def add(self, name, mask):
        m = mask > .5 if mask.dtype != bool else mask
        self.layers[name] = self.layers.get(name, np.zeros((self.H, self.W), bool)) | m
        self.dist.pop(name, None)

    def stamp(self, name, pts):
        """carimba um polígono (pegada de algo já desenhado) na camada."""
        s = skia.Surface(self.W, self.H); c = s.getCanvas(); c.clear(skia.ColorBLACK)
        c.drawPath(path_from(np.asarray(pts, float), True), paint(np.ones(3)))
        self.add(name, s.toarray()[..., 0] > 127)

    def d(self, name):
        if name not in self.dist:
            self.dist[name] = ndi.distance_transform_edt(~self.layers[name]).astype(np.float32)
        return self.dist[name]

    def clear_of(self, pts, names, margin):
        """True se todos os pontos da pegada ficam a mais de `margin` px de todas as camadas."""
        pts = np.asarray(pts, float)
        xi = np.clip(pts[:, 0].astype(int), 0, self.W - 1); yi = np.clip(pts[:, 1].astype(int), 0, self.H - 1)
        inside = (pts[:, 0] >= 0) & (pts[:, 0] < self.W) & (pts[:, 1] >= 0) & (pts[:, 1] < self.H)
        for n in names:
            if n in self.layers and np.any(self.d(n)[yi, xi][inside] <= margin):
                return False
        return True

    def push_away(self, x, y, name, step=6):
        """direção que afasta de uma camada (gradiente da distância)."""
        D = self.d(name); xi, yi = int(np.clip(x, 1, self.W - 2)), int(np.clip(y, 1, self.H - 2))
        g = np.array([D[yi, xi + 1] - D[yi, xi - 1], D[yi + 1, xi] - D[yi - 1, xi]])
        n = np.hypot(*g)
        return g / n * step if n > 1e-6 else np.zeros(2)


# ---------- pegadas: o contorno aproximado que cada desenho ocupa ----------
def fp_mountain(x, y, W, H, k=24):
    """triângulo arredondado da montanha + saia da base."""
    t = np.linspace(0, 1, k)
    left = np.stack([x - W * .5 + W * .5 * t, y - H * t ** .9], 1)
    right = np.stack([x + W * .5 * (1 - t), y - H * (1 - t) ** .9], 1)
    base = np.stack([x + W * .5 * np.cos(np.linspace(0, np.pi, k)), y + H * .06 * np.sin(np.linspace(0, np.pi, k))], 1)
    return np.vstack([left, right, base])


def fp_ellipse(x, y, rx, ry, k=20):
    a = np.linspace(0, 2 * np.pi, k, endpoint=False)
    return np.stack([x + np.cos(a) * rx, y + np.sin(a) * ry], 1)


def fp_box(x, y, w, h):
    xs = np.linspace(x - w / 2, x + w / 2, 6); ys = np.linspace(y - h, y, 6)
    return np.array([(a, b) for a in xs for b in ys])


def try_place(occ, fp_fn, x, y, size, block, margin, rng, tries=8, shrink=.85, min_scale=.55, push_from=None):
    """Procura um lugar válido perto de (x, y): primeiro empurra para longe do bloqueio, depois encolhe.
    Devolve (x, y, escala) ou None se não couber. fp_fn(x, y, escala) -> pontos da pegada."""
    sc = 1.
    while sc >= min_scale:
        px, py = x, y
        for _ in range(tries):
            if occ.clear_of(fp_fn(px, py, sc), block, margin):
                return px, py, sc
            near = push_from or min((n for n in block if n in occ.layers), key=lambda n: occ.d(n)[int(np.clip(py, 0, occ.H - 1)), int(np.clip(px, 0, occ.W - 1))], default=None)
            v = occ.push_away(px, py, near, step=size * .12) if near else np.zeros(2)
            px, py = px + v[0] + rng.normal(0, size * .03), py + v[1] * .5 + rng.normal(0, size * .02)
        sc *= shrink
    return None


def poisson(path, spacing, rng, k=24, jitter=.0):
    """Pontos bem espaçados dentro de um caminho (dart throwing em grade)."""
    b = path.computeTightBounds()
    cell = spacing / np.sqrt(2)
    gw, gh = int(b.width() / cell) + 2, int(b.height() / cell) + 2
    grid = -np.ones((gh, gw), int); pts = []
    for _ in range(int(b.width() * b.height() / (spacing * spacing) * 4)):
        p = np.array([rng.uniform(b.left(), b.right()), rng.uniform(b.top(), b.bottom())])
        if not path.contains(*p): continue
        gx, gy = int((p[0] - b.left()) / cell), int((p[1] - b.top()) / cell)
        ok = True
        for yy in range(max(0, gy - 2), min(gh, gy + 3)):
            for xx in range(max(0, gx - 2), min(gw, gx + 3)):
                j = grid[yy, xx]
                if j >= 0 and np.hypot(*(pts[j] - p)) < spacing: ok = False; break
            if not ok: break
        if ok:
            grid[gy, gx] = len(pts); pts.append(p)
    return np.array(pts) if pts else np.zeros((0, 2))


def stroke_mask(W, H, pts, width, n=8):
    s = skia.Surface(W, H); c = s.getCanvas(); c.clear(skia.ColorBLACK)
    c.drawPath(path_from(catmull(np.asarray(pts, float), False, n)), paint(np.ones(3), 1, stroke=width))
    return s.toarray()[..., 0] > 127


def mask_path(mask, grow=0):
    from water import path_from_mask
    m = ndi.binary_dilation(mask, iterations=int(grow)) if grow > 0 else mask
    return path_from_mask(m.astype(np.float32))


def path_mask(path, W, H):
    s = skia.Surface(W, H); c = s.getCanvas(); c.clear(skia.ColorBLACK); c.drawPath(path, paint(np.ones(3)))
    return s.toarray()[..., 0].astype(np.float32) / 255


def minus(path, *others, size=None):
    """path menos outros caminhos. Tenta a operação vetorial; se o Skia recusar (contornos muito recortados),
    faz em raster e reconstrói o contorno."""
    out = path
    try:
        for o in others:
            out = skia.Op(out, o, skia.PathOp.kDifference_PathOp)
        return out
    except RuntimeError:
        from water import path_from_mask
        W, H = size or (2400, 2900)
        m = path_mask(path, W, H)
        for o in others:
            m = m * (1 - path_mask(o, W, H))
        return path_from_mask(ndi.gaussian_filter(m, 1.))


def crossings(pts, mask, n=10):
    """onde uma linha (estrada) cruza uma máscara (rio): devolve [(centro, ângulo, comprimento)]."""
    c = catmull(np.asarray(pts, float), False, n)
    dense = []
    for i in range(len(c) - 1):
        for t in np.linspace(0, 1, 6, endpoint=False):
            dense.append(c[i] + (c[i + 1] - c[i]) * t)
    dense = np.array(dense)
    H, W = mask.shape
    on = mask[np.clip(dense[:, 1].astype(int), 0, H - 1), np.clip(dense[:, 0].astype(int), 0, W - 1)] > .5
    out = []; i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]: j += 1
            a, b = dense[max(i - 1, 0)], dense[min(j, len(dense) - 1)]
            d = b - a
            out.append(((a + b) / 2, np.arctan2(d[1], d[0]), np.hypot(*d)))
            i = j
        i += 1
    return out
