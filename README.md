# Machine Learning Hands-On Tutorials

This repository contains hands-on machine learning code and notebooks. (Note: I created it for my hands on practice).

## Tutorials

### 1. [NumPy for AI](numpy_for_AI.py)
A from-scratch walkthrough of the NumPy building blocks behind neural networks, based on the NPTEL course ["Mathematical Foundations of Generative AI"](https://www.youtube.com/watch?v=E79ld44pfGM) by Prof. Prathosh A P (IISc).

**Topics Covered:**
- Array creation, reshaping, and flattening
- Linear layers via matrix multiplication (`X @ W + b`) and shape tracking across layers
- Activation functions: `ReLU`, `sigmoid`, `softmax`
- Numerical stability of `softmax` (overflow/underflow demo with a naive vs. stable implementation)
- A simple multi-layer perceptron (MLP) forward pass
- Loss functions: mean squared error and cross-entropy (one-hot and class-index variants)
- Image representations (grayscale vs. multi-channel) and a manual 2D convolution and max-pooling implementation
- A minimal RNN cell processing a token sequence, with one-hot label encoding
- Training a logistic regression classifier from scratch with gradient descent, including a train/test split and an accuracy metric

### 2. [Scikit-Learn & Data Visualization Notebooks](sklearn_handson/)
A folder of hands-on notebooks covering classical ML with `scikit-learn` and exploratory data visualization with `Plotly` and `Seaborn`.

**Topics Covered:**
- [`python-sklearn-linear-regression.ipynb`](sklearn/python-sklearn-linear-regression.ipynb): End-to-end linear regression walkthrough (from [Jovian's Zero to Data Science Bootcamp](https://zerotodatascience.com)) on a medical insurance charges dataset (`medical.csv`) — EDA, correlation analysis, single- and multi-feature regression, categorical encoding (binary and one-hot), feature scaling with `StandardScaler`, and train/test evaluation with RMSE
- [`plotly_express_and_graph.ipynb`](sklearn/plotly_express_and_graph.ipynb): Quick tour of `plotly.express` chart types — scatter, line, bar, histogram, pie, and box plots
- [`searborn_axis_and_figure_level_plots.ipynb`](sklearn/searborn_axis_and_figure_level_plots.ipynb): Difference between `seaborn`'s axis-level (`barplot`, `boxplot`, `violinplot`) and figure-level (`relplot`, `catplot`, `lmplot`, `pairplot`) plotting functions

### 3. [Materials Science with MatCalc & Universal ML Potentials](matcalc_handson.ipynb)
A hands-on tour of computational materials science, inspired by a [tutorial by Prof. Anubhav Jain](https://www.youtube.com/watch?v=57Elhe4IIhI), combining `pymatgen`, `matcalc`, and universal machine-learning interatomic potentials.

**Topics Covered:**
- Loading and visualizing crystal structures (`pymatgen`, `crystal_toolkit`) from CIF files (`structures/`, `structures_batch/`)
- Structure perturbation and lattice scaling
- Structure relaxation with universal force-field calculators (`PBE`, `r2SCAN`, and `MACE-MP`)
- Surface energy calculations by generating slabs from bulk structures
- Phonon calculations, including band structure, density of states, and heat capacity vs. temperature
- Batch elastic property calculations (bulk and shear modulus, elastic tensor) across a set of CIF structures
