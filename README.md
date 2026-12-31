# Symmetry in Machine Learning

This project compares three neural networks on functions of matrices that stay the same
under orthogonal changes of basis. One network ignores this symmetry and two have it built
in. I measured how many training examples each one needs.

Undergraduate research at the University of Campinas (Unicamp, Brazil), advised by
Artem Lopatin.

**📄 [Read the report (PDF)](report/report.pdf)**

## The problem

Each input is a tuple of $m$ real matrices of size $n \times n$. The target function
does not change when the same orthogonal matrix $g$ conjugates every matrix:

$$f(g A_1 g^T, \dots, g A_m g^T) = f(A_1, \dots, A_m)$$

Three networks learn the same targets from the same data:

| Model | Input | Invariant? |
|---|---|---|
| **A** | All matrix entries, in a multilayer perceptron | No |
| **B** | Invariant traces, in a multilayer perceptron | Yes, through its input |
| **C** | The matrices, in a network that learns how to combine them | Yes, through its architecture |

The main experiment has 2,430 fits: three sizes $(n, m)$, three noise levels, three
training sizes, ten random target polynomials and three initializations.

## Results

- **B beat A on every target in 26 of the 27 settings.** The exception was the smallest
  problem with the most noise and the fewest examples, where B won on 7 of 10.
- **B needed fewer training examples.** With little or no noise, B brought the relative
  error down to 0.1 with 64 examples for two matrices, where A needed 256 (2 × 2) or 1,024
  (3 × 3). For three 3 × 3 matrices, B needed 256 and A did not get there with 1,024.
- **Invariance is not accuracy.** C was invariant up to rounding, but after 1,000 updates
  its mean error was larger than that of a constant prediction.
- **C was learning slowly.** In one pilot with 10,000 updates, its relative error fell from
  0.42 to 0.005, ahead of A and behind B.

Mean relative error against the number of training examples, without noise. Lower is
better, and 1 matches a constant prediction. Bands span the 25th to 75th percentiles
across targets. Model selection used 256 more validation labels.

| Two 2 × 2 matrices | Two 3 × 3 matrices | Three 3 × 3 matrices |
|---|---|---|
| ![Relative error for n=2, m=2](assets/ratio_2_2.png) | ![Relative error for n=3, m=2](assets/ratio_3_2.png) | ![Relative error for n=3, m=3](assets/ratio_3_3.png) |

The targets are affine in the traces that B receives, which favors B. The results may
not extend to other invariant functions.

<details>
<summary><b>Training curves of the pilot</b></summary>

![Training and validation error of the three models in the pilot](assets/pilot_loss.png)

One target, two 2 × 2 matrices, 256 training examples and no noise. The star marks the
update with the lowest validation error.

</details>

## Run it

The results were produced with Python 3.13.14.

```bash
git clone https://github.com/Jdolff/matrix_learning.git
cd matrix_learning
pip install -r requirements.txt
```

Quick checks and the pilot, which take about a minute:

```bash
python tests.py
python exact.py
python run.py --names ABC
python pilot_plot.py
```

The full experiment, which takes about 2 hours, and its figures:

```bash
python series.py
python plot.py
```

The pilot with 10,000 updates:

```bash
python experiments/budget/run_budget.py
```

Run every command from the main folder.

## Files

| Path | Contents |
|---|---|
| `invariants.py` | Invariant traces, scaled to [-1, 1] |
| `targets.py` | Random invariant polynomials |
| `data.py` | Training, validation and test samples |
| `models.py` | Models A, B and C |
| `training.py` | Training with Adam and selection by validation error |
| `tests.py` | Checks of the traces and shapes, and the invariance measurements |
| `exact.py` | Weights that make model C represent a target exactly |
| `run.py` | One comparison of the three models (the pilot) |
| `series.py` | The full experiment |
| `plot.py`, `pilot_plot.py` | Tables and figures |
| `results/` | Result tables and training histories |
| `targets/` | Coefficients of each target polynomial |
| `figures/` | All figures, in PDF |
| `experiments/scale/` | Pilot with the inputs of A rescaled to [-1, 1] |
| `experiments/budget/` | Pilot with 10,000 updates |
| `report/` | Report, in PDF and LaTeX |

## Author

João Rodolfo Berger Andrade, Computer Science student at Unicamp
([GitHub](https://github.com/Jdolff) · [LinkedIn](https://www.linkedin.com/in/joao-rodolfo-berger)).
Funded by a PICME fellowship.
