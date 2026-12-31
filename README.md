# Simetria em aprendizado de máquina

Projeto de iniciação científica que estuda se uma rede neural aprende com menos
dados quando a simetria do problema já está embutida nela. As funções aprendidas
recebem uma lista de matrizes e não mudam quando todas são conjugadas pela mesma
matriz ortogonal. São comparados três modelos:

- **A:** rede MLP que recebe as entradas das matrizes, sem nenhuma simetria;
- **B:** rede MLP que recebe traços invariantes calculados a partir das matrizes;
- **C:** rede invariante que aprende combinações das próprias matrizes.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `invariants.py` | Calcula os traços invariantes, na escala [-1, 1] |
| `targets.py` | Sorteia os coeficientes e calcula o polinômio invariante a aprender |
| `data.py` | Gera os dados de treino, validação e teste |
| `models.py` | Define os modelos A, B e C e prepara a entrada de cada um |
| `training.py` | Treina com Adam e guarda os pesos com menor erro de validação |
| `tests.py` | Confere os traços, os formatos e a invariância |
| `exact.py` | Mostra que o modelo C consegue representar o polinômio exatamente |
| `run.py` | Roda o piloto: uma comparação entre os modelos |
| `series.py` | Repete o experimento variando dimensão, ruído, alvo e inicialização |
| `plot.py` | Resume os resultados em tabelas e gera as figuras |

## Pastas

```text
results/             tabelas e históricos (pilot, history, results, paired, means)
targets/             coeficientes de cada polinômio (target_n_m_t.npy)
figures/             gráficos em PDF gerados pelo plot.py
experiments/scale/   piloto com a entrada de A reescalada
```

## Como reproduzir

Feito com Python 3.13.14. As versões das bibliotecas estão em
`requirements.txt`.

```bash
pip install -r requirements.txt
python tests.py
python exact.py
python run.py --names AB
python run.py --names ABC
python series.py
python plot.py
```

Todos os comandos devem ser rodados na pasta principal. O `series.py` faz 2.430
treinos e demora cerca de 2 horas. O segundo `run.py` substitui o `pilot.csv` do
primeiro e acrescenta o modelo C.

## Experimento extra: mesma escala de entrada

O modelo A lê entradas em [0, 1] e o modelo B lê traços em [-1, 1]. Para saber se
a vantagem de B vinha só dessa diferença, o piloto foi repetido com a entrada de A
reescalada para [-1, 1] (`2 * A.reshape(len(A), -1) - 1` em `models.py`). B e C não
mudam.

| Modelo | MSE original | MSE reescalado | Razão original | Razão reescalada |
|---|---|---|---|---|
| A | 0,000104 | 0,000316 | 0,0367 | 0,1115 |
| B | 0,000015 | 0,000015 | 0,0051 | 0,0051 |
| C | 0,001197 | 0,001197 | 0,4229 | 0,4229 |

A razão é o MSE dividido pelo erro de prever sempre a média. Neste piloto, que usa
um único polinômio e uma única inicialização, igualar a escala não reduziu a
vantagem de B.

Os arquivos dessa rodada estão em `experiments/scale/`.
