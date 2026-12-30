# Hands-On Foundations: NumPy, Scikit-Learn & Data Visualization

[← Back to the main page (MLIP models)](../README.md) · [Hands-on: MLIPs →](MLIPs.md) · [Atomistic datasets →](../docs/datasets.md) · [MLIPs workshops, tutorials and talks →](../docs/tutorials_talks.md) · [MLIP reviews →](../docs/mlip_reviews.md)

From-scratch code and notebooks covering the numerical and classical machine-learning basics that the MLIP work builds on.

Background papers for these tools and methods: [Foundations of AI: reading list](../docs/foundations_reading_list.md).

## 1. [NumPy for AI](../codes/numpy_for_AI.py)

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

## 2. [Scikit-Learn & Data Visualization Notebooks](../codes/sklearn_handson/)

A folder of hands-on notebooks covering classical ML with `scikit-learn` and exploratory data visualization with `Plotly` and `Seaborn`.

**Topics Covered:**

- [`python-sklearn-linear-regression.ipynb`](../codes/sklearn_handson/python-sklearn-linear-regression.ipynb): End-to-end linear regression walkthrough (from [Jovian's Zero to Data Science Bootcamp](https://zerotodatascience.com)) on a medical insurance charges dataset (`medical.csv`) — EDA, correlation analysis, single- and multi-feature regression, categorical encoding (binary and one-hot), feature scaling with `StandardScaler`, and train/test evaluation with RMSE
- [`plotly_express_and_graph.ipynb`](../codes/sklearn_handson/plotly_express_and_graph.ipynb): Quick tour of `plotly.express` chart types — scatter, line, bar, histogram, pie, and box plots
- [`searborn_axis_and_figure_level_plots.ipynb`](../codes/sklearn_handson/searborn_axis_and_figure_level_plots.ipynb): Difference between `seaborn`'s axis-level (`barplot`, `boxplot`, `violinplot`) and figure-level (`relplot`, `catplot`, `lmplot`, `pairplot`) plotting functions
