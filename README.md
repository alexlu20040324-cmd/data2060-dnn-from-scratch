# DATA 2060 — Deep Neural Network from Scratch

A fully connected, arbitrary-depth multilayer perceptron (MLP) implemented using **Python and NumPy** for Brown University's DATA 2060 final project. The project implements forward propagation, categorical cross-entropy, analytic backpropagation, and mini-batch stochastic gradient descent (SGD), with numerical validation against scikit-learn's `MLPClassifier`.

## Highlights

- **Arbitrary-depth MLP:** configurable layer widths with vectorized forward and backward propagation.
- **Reference architecture:** 16 → 64 → 32 → 7 (3,399 trainable parameters).
- **Data:** UCI Dry Bean, 13,611 observations, 16 numerical input features, seven classes.
- **Verification:** 71/71 tests passed in the team's local environment; gradient-check maximum relative error approximately 6.16 × 10⁻⁸.
- **Final predictive experiment:** validation-selected 96-epoch model; test accuracy **93.38%**, macro F1 **0.9436**, weighted F1 **0.9340** on 2,040 test examples.
- **Separate exact sklearn comparison:** with identical simple Gaussian initial weights/biases and minibatch order (`shuffle=False`), 10 epochs yielded **92.45%** test accuracy in both implementations, 100% prediction agreement, maximum parameter difference **7.77 × 10⁻¹⁶**, and maximum loss-curve difference **2.22 × 10⁻¹⁶**.
- **Separate overfitting diagnostic:** on a reduced training subset of 420 samples, validation loss rose from **0.285452** (epoch 225) to **0.304376** (epoch 400). This is not the final model experiment.

The **96-epoch final model**, **10-epoch exact-comparison experiment**, and **400-epoch reduced-data overfitting diagnostic** have different purposes and should not be conflated. Metrics above were observed in the team's local runs and should be reproducibly rerun when the execution environment changes.

## Repository layout

```text
data/             UCI Dry Bean dataset
src/              NumPy model, data preprocessing, SGD trainer, sklearn harness
tests/            Unit and integration tests
results/          Saved experiment data and metrics (added with final submission)
figures/          Plots from real experiments (added with final submission)
README.md         Project overview and reproduction instructions
environment.yml   Conda environment definition
requirements.txt  Python dependencies
presentation.pdf  Final team presentation (once uploaded)
report.pdf        Executed notebook export (to be added after team review)
```

The final course notebook belongs under `src/`. The project's final PDF report is required to be exported from the **executed Jupyter Notebook**. The presentation and report are separate deliverables.

## Reproducing the environment

We developed and tested on **Python 3.14.7**, with **NumPy 2.5.2**, **scikit-learn 1.9.0**, and pytest. For a fresh Conda installation:

```bash
conda env create -f environment.yml
conda activate data2060-dnn
```

If you already have the team environment named `data2060` on your own machine, activate that instead; `data2060-dnn` is the new environment name declared by `environment.yml`.

Or use Python 3.14 with pip:

```bash
python -m pip install -r requirements.txt
```

Run the test suite:

```bash
python -m pytest tests -q
```

Run the forward smoke test:

```bash
python smoke_forward.py
```

When the final experiment scripts are included in this repository, run:

```bash
python DATA2060_Exact_Sklearn_Simple_Init.py
python DATA2060_Overfitting_Diagnostic.py --epochs 400 --per-class 60
```

These independent scripts write reproducibility artifacts to `results/` and `figures/`; do not overwrite or reinterpret the primary final-model test results. Inspect the validation-loss curve before concluding that a persistent overfitting rebound occurred.

## Implementation files

- `src/neural_network.py`: architecture, Glorot initialization for the main model, ReLU, stable sigmoid and softmax, forward propagation, cross-entropy, backward propagation, and predictions.
- `src/train.py`: mini-batch construction, vanilla SGD parameter updates, training/validation history.
- `src/data.py`: Dry Bean ARFF loader, stratified splits, train-only feature standardization, one-hot encoding.
- `src/gradient_check.py`: centered finite-difference checks of analytical gradients.
- `src/sklearn_baseline.py`: controlled reference comparison with `MLPClassifier`.
- `tests/`: unit and integration tests, including edge cases and numerical agreement checks.

## Authors and contact

- **Alex Lu** — mathematical foundations, initialization, activation functions, forward propagation and tests. [GitHub](https://github.com/alexlu20040324-cmd)
- **Thomas Gordon** — cross-entropy, backpropagation, gradient checking and tests. [GitHub](https://github.com/metaterminal)
- **Josephine Liu** — data pipeline, SGD training, and sklearn reference harness. [GitHub](https://github.com/JosephineLiu0212)

## References and data attribution

- Köklü, M. and Özkan, İ.A. (2020). *Multiclass classification of dry beans using computer vision and machine learning techniques*. Computers and Electronics in Agriculture, 174, 105507. https://doi.org/10.1016/j.compag.2020.105507
- UCI Machine Learning Repository. [Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset).
- Glorot, X. and Bengio, Y. (2010). *Understanding the difficulty of training deep feedforward neural networks*. [PMLR](https://proceedings.mlr.press/v9/glorot10a.html).
- [scikit-learn MLPClassifier documentation (v1.9)](https://scikit-learn.org/1.9/modules/generated/sklearn.neural_network.MLPClassifier.html).

**Licensing:** A repository `LICENSE` should be added after all three contributors agree on a suitable license. Any open-source license for the team's **original code** does not automatically relicense the third-party Dry Bean dataset, figures, or other externally sourced content. Consult the original sources for their applicable terms.
