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


### 4. Atomistic Databases for AI/ML/DL in Materials Science

**Open Catalyst / Open Materials / Open Molecules** family of large-scale DFT datasets (and related open atomistic datasets) used to train and benchmark machine-learning interatomic potentials (MLIPs) and other AI/ML/DL models for materials catalysis, molecules, polymers, and molecular crystals. 

<!-- ![Atomistic database for AI](Atomistic_database_for_AI.png) -->

| # | Paper (dataset) | Journal / Publisher link | arXiv preprint |
|---|---|---|---|
| 1 | **Open Catalyst 2020 (OC20) Dataset and Community Challenges** — Chanussot, Das, Goyal, Lavril, Shuaibi, et al. *ACS Catalysis* 2021, 11, 6059–6072. | [ACS Catalysis (DOI: 10.1021/acscatal.0c04525)](https://pubs.acs.org/doi/10.1021/acscatal.0c04525) | [arXiv:2010.09990](https://arxiv.org/abs/2010.09990) |
| 2 | **The Open Catalyst 2022 (OC22) Dataset and Challenges for Oxide Electrocatalysts** — Tran, Lan, Shuaibi, Wood, Goyal, Das, et al. *ACS Catalysis* 2023. | [ACS Catalysis (DOI: 10.1021/acscatal.2c05426)](https://pubs.acs.org/doi/10.1021/acscatal.2c05426) | [arXiv:2206.08917](https://arxiv.org/abs/2206.08917) |
| 3 | **The Open DAC 2023 (ODAC23) Dataset and Challenges for Sorbent Discovery in Direct Air Capture** — Sriram, Choi, Yu, Brabson, Das, Ulissi, Uyttendaele, Medford, Sholl. *ACS Central Science* 2024, 10, 923–941. | [ACS Central Science (DOI: 10.1021/acscentsci.3c01629)](https://pubs.acs.org/doi/10.1021/acscentsci.3c01629) | [arXiv:2311.00341](https://arxiv.org/abs/2311.00341) |
| 4 | **Open Materials 2024 (OMat24) Inorganic Materials Dataset and Models** — Barroso-Luque, Shuaibi, Fu, Wood, Dzamba, Gao, Rizvi, Zitnick, Ulissi. 2024. | *(preprint only — no peer-reviewed journal version found as of Aug 2026)* | [arXiv:2410.12771](https://arxiv.org/abs/2410.12771) |
| 5 | **The Open Molecules 2025 (OMol25) Dataset, Evaluations, and Models** — Levine, Shuaibi, Spotte-Smith, Taylor, Hasyim, Michel, Batatia, Csányi, et al. 2025. | *(preprint only — no peer-reviewed journal version found as of Aug 2026)* | [arXiv:2505.08762](https://arxiv.org/abs/2505.08762) |
| 6 | **The Open Polymers 2026 (OPoly26) Dataset and Evaluations** — Levine, Liesen, Chua, Diffenderfer, Ingolfsson, Kroonblawd, Kumar, Maiti, et al. 2025. | *(preprint only — no peer-reviewed journal version found as of Aug 2026)* | [arXiv:2512.23117](https://arxiv.org/abs/2512.23117) |
| 7 | **Open Molecular Crystals 2025 (OMC25) Dataset and Models** — Gharakhanyan, et al. *Scientific Data* 2026, 13, 354. | [Scientific Data / Nature (DOI: 10.1038/s41597-026-06628-2)](https://www.nature.com/articles/s41597-026-06628-2) | [arXiv:2508.02651](https://arxiv.org/abs/2508.02651) |

## Notes

- All seven datasets are large-scale **DFT-derived** atomistic datasets built to train/evaluate graph neural network and other ML interatomic potentials (e.g., GemNet-OC, EquiformerV2, UMA/eSEN-style foundation models) across different chemical domains:
  - **OC20 / OC22** — heterogeneous catalysis (surfaces + adsorbates; OC22 focuses on oxide electrocatalysts for OER).
  - **ODAC23** — metal–organic frameworks (MOFs) for direct air capture (CO₂/H₂O adsorption).
  - **OMat24** — bulk inorganic crystalline materials (structural/compositional diversity, stability prediction).
  - **OMol25** — small/medium organic & inorganic molecules across broad chemical space (biochem, electrochem, etc.).
  - **OPoly26** — polymer chain fragments/substructures.
  - **OMC25** — molecular crystal structures (organic molecules, crystal packing).


