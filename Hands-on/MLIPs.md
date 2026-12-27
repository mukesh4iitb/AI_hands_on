# Hands-On: Machine-Learning Interatomic Potentials

[← Back to the main page (MLIP models)](../README.md) · [Hands-on: foundations →](foundations.md) · [Atomistic datasets →](../docs/datasets.md) · [MLIPs workshops, tutorials and talks →](../docs/tutorials_talks.md) · [MLIP reviews →](../docs/mlip_reviews.md)

## Hands-on: [Materials Science with MatCalc & Universal ML Potentials](../codes/matcalc_handson.ipynb)

A hands-on tour of computational materials science, inspired by a [tutorial by Prof. Anubhav Jain](https://www.youtube.com/watch?v=57Elhe4IIhI), combining `pymatgen`, `matcalc`, and universal machine-learning interatomic potentials.

**Topics Covered:**

- Loading and visualizing crystal structures (`pymatgen`, `crystal_toolkit`) from CIF files ([`structures/`](../structures/), [`structures_batch/`](../structures_batch/))
- Structure perturbation and lattice scaling
- Structure relaxation with universal force-field calculators (`PBE`, `r2SCAN`, and `MACE-MP`)
- Surface energy calculations by generating slabs from bulk structures
- Phonon calculations, including band structure, density of states, and heat capacity vs. temperature
- Batch elastic property calculations (bulk and shear modulus, elastic tensor) across a set of CIF structures
