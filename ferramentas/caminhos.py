"""Pastas usadas pelas ferramentas. Tudo é relativo ao repositório, então dá para rodar de qualquer lugar."""
import sys
from pathlib import Path

FERRAMENTAS = Path(__file__).resolve().parent
SITE = FERRAMENTAS.parent                 # raiz do repositório = o site publicado
FONTE = FERRAMENTAS / 'fonte'             # texturas e dados extraídos do mapa original
SAIDA = FERRAMENTAS / 'saida'             # intermediários pesados (fora do git)
BLOCOS = SAIDA / 'blocos'                 # blocos pintados em PNG, 1024 px
PRANCHAS = SAIDA / 'pranchas'

for p in (SAIDA, BLOCOS, PRANCHAS):
    p.mkdir(parents=True, exist_ok=True)
lib = str(FERRAMENTAS / 'lib')
if lib not in sys.path:
    sys.path.insert(0, lib)
