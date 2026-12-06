# Tirnanog

Mapa interativo de Tirnanog, o mundo da minha mesa de Fabula Ultima. O mapa é pintado à mão em código, peça por peça, e a página deixa navegar, aproximar e ligar efeitos como nuvens, noite e animação.

## Como está organizado

A raiz do repositório é o site publicado no GitHub Pages:

| Arquivo | O que é |
|---|---|
| `index.html` | o visualizador (canvas 2D, sem dependências além das fontes do Google) |
| `data.json` | nomes dos lugares, rotas dos navios, criaturas, Podridão e pontos dos efeitos |
| `t/` | pirâmide de ladrilhos WebP de 2048 px, níveis 0 a 3 |
| `fx/` | nuvens e anéis de onda da animação, e a copa da Árvore do Mundo, que fica por cima do mapa |
| `banner.png`, `compass.png`, `thumb.jpg` | faixa do título, rosa dos ventos e miniatura |

`ferramentas/` guarda o código que pinta o mapa:

| Pasta | O que é |
|---|---|
| `lib/` | biblioteca de desenho: traço de nanquim, aquarela, vegetação, relevo, água, construções, cidade, Podridão, as peças élficas de Eldarya e as de Avalon |
| `mundo/` | o pipeline que pinta o mundo inteiro |
| `pranchas/` | pranchas de referência da biblioteca e a faixa do título |
| `fonte/` | campos e dados extraídos do mapa original, ponto de partida de tudo, e as ilustrações da Árvore do Mundo (`fonte/arvore/`) |
| `saida/` | intermediários pesados (fora do git) |

## Para ver localmente

Qualquer servidor estático serve. Na raiz do repositório:

```
python3 -m http.server 8000
```

e abra `http://localhost:8000`.

## Para pintar de novo

Precisa de Python 3.11 ou mais novo:

```
pip install -r ferramentas/requirements.txt
cd ferramentas/mundo
python3 preparar.py        # campos, ruído e objetos do mundo (uns 20 s)
python3 arvore.py          # peças, tronco e copa da Árvore do Mundo (ilustrações em fonte/arvore)
python3 cidades.py         # cidades desenhadas à mão; imprime os blocos de cada uma
python3 expandir.py        # completa o continente e o mar além da borda do mapa antigo
python3 efeitos.py         # nuvens, anéis de onda, luzes, névoa, fumaça
W_N=2 W_K=0 python3 pintar_tudo.py & W_N=2 W_K=1 python3 pintar_tudo.py; wait   # 441 blocos, ~45 min
python3 ladrilhos.py       # monta t/ a partir dos blocos
```

Para repintar só alguns blocos, use `python3 pintar.py i j [i j ...]` e depois `ladrilhos.py`.

Tudo é determinístico: cada objeto tem semente própria, calculada pela posição, e o que é pintado por pixel vem de campos globais e de ruído periódico. Por isso, rodando de novo, o resultado sai igual pixel a pixel, e os blocos vizinhos encaixam sem emenda.
