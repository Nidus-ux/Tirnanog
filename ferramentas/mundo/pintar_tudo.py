"""Pinta todos os 256 blocos. Para dividir entre processos: W_N = total de processos, W_K = índice deste (0..W_N-1).
ex.: W_N=2 W_K=0 python3 pintar_tudo.py & W_N=2 W_K=1 python3 pintar_tudo.py"""
import sys, os, time
sys.argv = sys.argv[:1]
import pintar
k, n = int(os.environ.get('W_K', 0)), int(os.environ.get('W_N', 1))
todo = [(i, j) for j in range(16) for i in range(16)]
todo = todo[k::n]
t0 = time.time()
for c, (i, j) in enumerate(todo):
    pintar.paint_chunk(i, j, quiet=True)
    print(f'{c+1}/{len(todo)} c_{i:02d}_{j:02d} {time.time()-t0:.0f}s', flush=True)
print('FIM', flush=True)
