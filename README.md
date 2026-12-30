# Machine-Learning Interatomic Potentials (MLIPs): Models, Developers & Papers

My personal learning notes on universal machine-learning interatomic potentials: who develops them, their key papers and code, and hands-on notebooks that run them on real materials-property calculations.

**Explore this repository**

- MLIP models (this page)
- [Atomistic datasets](docs/datasets.md)
- [MLIPs workshops, tutorials and talks](docs/tutorials_talks.md)
- [MLIP reviews](docs/mlip_reviews.md)
- [Hands-on: MLIPs](Hands-on/MLIPs.md)
- [Foundations of AI: reading list](docs/foundations_reading_list.md)
- [Hands-on: foundations](Hands-on/foundations.md)

---

## Overview

| # | Model / Framework                                                  | Developed by                                        |
| - | ------------------------------------------------------------------ | --------------------------------------------------- |
| 1 | **MACE**                                                     | Cambridge University                                |
| 2 | **MatGL**                                                    | MP group (group name is **MatML**)            |
| 3 | **NequIP** & **Allegro**                               | Boris Kozinsky group (Harvard)                      |
| 4 | **MatterSim**                                                | Microsoft (Microsoft Research AI for Science)       |
| 5 | **FAIRChem** (UMA, eSEN, EquiformerV2…)                     | Facebook (Meta) – FAIR Chemistry                   |
| 6 | **Orb**                                                      | Orbital Materials                                   |
| 7 | **ALIGNN-FF** (JARVIS)                                       | Dr. Kamal Choudhary (NIST)                          |
| 8 | **HDNNP** (Behler–Parrinello NN), RuNNer                    | Prof. Jörg Behler group (Ruhr-Universität Bochum) |
| 9 | **ænet** (Behler–Parrinello ANN potentials), ænet-PyTorch | Prof. Nongnuch Artrith group (Utrecht University)   |

> Note on #2: MatGL is developed by Shyue Ping Ong's **Materials Virtual Lab** (UC San Diego) together with the Materials Project and Intel Labs. Its ecosystem is called **MatML**.

---

## 1. MACE → Cambridge University

- **MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields** (Batatia, Kovács, Simm, Ortner, Csányi), *NeurIPS 2022*. arXiv: [2206.07697](https://arxiv.org/abs/2206.07697)
- **A foundation model for atomistic materials chemistry** (MACE-MP-0; Batatia et al.), arXiv: [2401.00096](https://arxiv.org/abs/2401.00096)
- Code: [github.com/ACEsuit/mace](https://github.com/ACEsuit/mace)

---

## 2. MatGL → MP group (MatML)

**The MatML ecosystem:**

```
MatGL (MP group / MatML)
 ├── MatPES
 ├── MatGL
 └── MatCalc
```

| Tool                                                                                             | Paper                                                                                                                                                                                                                                                                                                                                                                 |
| ------------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **MatGL**                                                                                  | **Materials Graph Library (MatGL), an open-source graph deep learning library for materials science and chemistry** (Ko, Deng, Nassar, … Ceder, Miret, Ong), *npj Computational Materials* 2025 ([10.1038/s41524-025-01742-y](https://doi.org/10.1038/s41524-025-01742-y)). arXiv: [2503.03837](https://arxiv.org/abs/2503.03837)                              |
| **M3GNet** (main MatGL potential)                                                          | **A universal graph deep learning interatomic potential for the periodic table** (Chen & Ong), *Nature Computational Science* 2022 ([10.1038/s43588-022-00349-3](https://doi.org/10.1038/s43588-022-00349-3)). arXiv: [2202.02450](https://arxiv.org/abs/2202.02450)                                                                                            |
| **MatPES**                                                                                 | **A Foundational Potential Energy Surface Dataset for Materials** (Kaplan, Liu, Qi, … Persson, Ong), 2025. arXiv: [2503.04070](https://arxiv.org/abs/2503.04070)                                                                                                                                                                                                |
| **MatCalc**                                                                                | **MatCalc: A Workflow Harness for Materials Property Calculation and Benchmarking** (Runze Liu, Atul C. Thakur, Mgcini Keith Phuthi, Sojung Koo, Ji Qi, Tsz Wai Ko, Andrew S. Rosen, Shyue Ping Ong), 2026. arXiv: [2611.40407](https://arxiv.org/abs/2611.40407). Code: [github.com/materialsvirtuallab/matcalc](https://github.com/materialsvirtuallab/matcalc) |
| **CHGNet** (Prof. Gerbrand Ceder, UC Berkeley / Materials Project; also included in MatGL) | **CHGNet as a pretrained universal neural network potential for charge-informed atomistic modelling** (Deng, Zhong, Jun, Riebesell, Han, Bartel, Ceder), *Nature Machine Intelligence* 5, 1031 (2023) ([10.1038/s42256-023-00716-3](https://doi.org/10.1038/s42256-023-00716-3)). arXiv: [2302.14231](https://arxiv.org/abs/2302.14231)                         |

> Prof. Gerbrand Ceder (Materials Project co-founder) is counted here within MatML. He is a co-author on the MatGL and MatPES papers.

---

## 3. Boris Kozinsky group → NequIP & Allegro

- **NequIP**: **E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials** (Batzner, Musaelian, Sun, Geiger, Mailoa, Kornbluth, Molinari, Smidt, Kozinsky), *Nature Communications* 13, 2453 (2022) ([10.1038/s41467-022-29939-5](https://doi.org/10.1038/s41467-022-29939-5)). arXiv: [2101.03164](https://arxiv.org/abs/2101.03164)
- **Allegro**: **Learning local equivariant representations for large-scale atomistic dynamics** (Musaelian, Batzner, Johansson, Sun, Owen, Kornbluth, Kozinsky), *Nature Communications* 14, 579 (2023) ([10.1038/s41467-023-36329-y](https://doi.org/10.1038/s41467-023-36329-y)). arXiv: [2204.05249](https://arxiv.org/abs/2204.05249)
- Code: [github.com/mir-group/nequip](https://github.com/mir-group/nequip) · [github.com/mir-group/allegro](https://github.com/mir-group/allegro)

---

## 4. MatterSim → Microsoft

- **MatterSim: A Deep Learning Atomistic Model Across Elements, Temperatures and Pressures** (Yang, Hu, Zhou, … Hao, Lu), 2024. arXiv: [2405.04967](https://arxiv.org/abs/2405.04967)
- Code: [github.com/microsoft/mattersim](https://github.com/microsoft/mattersim)

---

## 5. FAIRChem → Facebook (Meta)

**Key model papers**

- **eSCN (2023): Reducing SO(3) Convolutions to SO(2) for Efficient Equivariant GNNs** (Saro Passaro, C. Lawrence Zitnick), *ICML 2023*, PMLR 202, 27420–27438 ([proceedings](https://proceedings.mlr.press/v202/passaro23a.html)). arXiv: [2302.03655](https://arxiv.org/abs/2302.03655)
- **eSEN (2025): Learning Smooth and Expressive Interatomic Potentials for Physical Property Prediction** (Xiang Fu, Brandon M. Wood, Luis Barroso-Luque, Daniel S. Levine, Meng Gao, Misko Dzamba, C. Lawrence Zitnick), *ICML 2025*, PMLR 267, 17875–17893 ([proceedings](https://proceedings.mlr.press/v267/fu25h.html)). arXiv: [2502.12147](https://arxiv.org/abs/2502.12147)
- **UMA (2025): A Family of Universal Models for Atoms** (Wood, Dzamba, Fu, Gao, Shuaibi, … Zitnick), *NeurIPS 2025*. arXiv: [2506.23971](https://arxiv.org/abs/2506.23971)
- Code: [github.com/facebookresearch/fairchem](https://github.com/facebookresearch/fairchem)

```
FAIRChem (Facebook / Meta)
 ├── Models:   eSCN · eSEN · UMA
 └── Datasets: OC20 · OC22 · ODAC23 · ODAC25 · OMat24 · OMol25 · OMC25 · OPoly26
```

---

## 6. Orb → Orbital Materials

- **Orb-v3: atomistic simulation at scale** (Rhodes, Vandenhaute, Šimkus, Gin, Godwin, Duignan, Neumann), 2025. arXiv: [2504.06231](https://arxiv.org/abs/2504.06231)
- **Orb: A Fast, Scalable Neural Network Potential** (Neumann et al.; Orb v1/v2), 2024. arXiv: [2410.22570](https://arxiv.org/abs/2410.22570)
- Code: [github.com/orbital-materials/orb-models](https://github.com/orbital-materials/orb-models)

---

## 7. Dr. Kamal Choudhary (NIST) → ALIGNN-FF

- **Unified graph neural network force-field for the periodic table: solid state applications** (Kamal Choudhary, Brian DeCost, Lily Major, Keith Butler, Jeyan Thiyagalingam, Francesca Tavazza), *Digital Discovery* 2, 346 (2023) ([10.1039/D2DD00096B](https://doi.org/10.1039/D2DD00096B)). arXiv: [2209.05554](https://arxiv.org/abs/2209.05554)
- **ALIGNN-d: Efficient and interpretable graph network representation for angle-dependent properties applied to optical spectroscopy** (Tim Hsu, Tuan Anh Pham, Nathan Keilbart, Stephen Weitzner, James Chapman, Penghao Xiao, S. Roger Qiu, Xiao Chen, Brandon C. Wood), *npj Computational Materials* 8, 151 (2022) ([10.1038/s41524-022-00841-4](https://doi.org/10.1038/s41524-022-00841-4)). arXiv: [2109.11576](https://arxiv.org/abs/2109.11576)
  > ALIGNN-d is from Brandon Wood's group at Lawrence Livermore National Lab, not Choudhary's group. It extends ALIGNN by adding dihedral angles, so it is listed here.
  >
- Code: [github.com/usnistgov/alignn](https://github.com/usnistgov/alignn)

---

## 8. Prof. Jörg Behler group → HDNNP

- **Generalized neural-network representation of high-dimensional potential-energy surfaces** (Behler & Parrinello), *Phys. Rev. Lett.* 98, 146401 (2007) ([10.1103/PhysRevLett.98.146401](https://doi.org/10.1103/PhysRevLett.98.146401))
- **A fourth-generation high-dimensional neural network potential with accurate electrostatics including non-local charge transfer** (Ko, Finkler, Goedecker, Behler), *Nat. Commun.* 12, 398 (2021) ([10.1038/s41467-020-20427-2](https://doi.org/10.1038/s41467-020-20427-2)). arXiv: [2009.06484](https://arxiv.org/abs/2009.06484)
- Code: [RuNNer](https://www.theochem2.ruhr-uni-bochum.de/tc/software/runner.html.en) ([RuNNer 2 on GitLab](https://gitlab.com/runner-suite/runner2)); see the [table of Behler–Parrinello codes](#codes-implementing-the-behlerparrinello-method) below.

---

## 9. Prof. Nongnuch Artrith group → ænet

- **ænet:** **Implementation of artificial neural-network potentials for atomistic materials simulations: Performance for TiO<sub>2</sub>** (Artrith & Urban), *Comput. Mater. Sci.* 114, 135 (2016) ([10.1016/j.commatsci.2015.11.047](https://doi.org/10.1016/j.commatsci.2015.11.047))
- **Chebyshev descriptor:** **Efficient and accurate machine-learning interpolation of atomic energies in compositions with many species** (Artrith, Urban & Ceder), *Phys. Rev. B* 96, 014112 (2017) ([10.1103/PhysRevB.96.014112](https://doi.org/10.1103/PhysRevB.96.014112))
- **ænet–LAMMPS interface:** (Chen, Morawietz, Mori, Markland & Artrith), *J. Chem. Phys.* 155, 074801 (2021) ([10.1063/5.0063880](https://doi.org/10.1063/5.0063880))
- **ænet-PyTorch:** **ænet-PyTorch: a GPU-supported implementation for machine learning atomic potentials training** (López-Zorrilla, Aretxabaleta, Yeu, Etxebarria, Manzano & Artrith), *J. Chem. Phys.* 158, 164105 (2023) ([10.1063/5.0146803](https://doi.org/10.1063/5.0146803)). arXiv: [2302.09406](https://arxiv.org/abs/2302.09406)
- Code: [github.com/atomisticnet/aenet](https://github.com/atomisticnet/aenet) · [github.com/atomisticnet/aenet-PyTorch](https://github.com/atomisticnet/aenet-PyTorch)

### Codes implementing the Behler–Parrinello method

| Code                                                       | Developed by                                                                         | Language & hardware                                    | Highlights                                                                                                                        | Paper                                                                                                                                                                                                                                        | PyTorch version                                                                                                                                                                                             |
| ---------------------------------------------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [**RuNNer**](https://gitlab.com/runner-suite/runner2) | Prof. Jörg Behler group (Ruhr-Universität Bochum)                                  | Fortran; CPU (OpenMP + MPI); ASE and LAMMPS interfaces | The reference HDNNP code: 2nd-, 3rd- and 4th-generation HDNNPs, including long-range electrostatics and non-local charge transfer | **RuNNer 2.0: A Software Suite for High-Dimensional Neural Network Potentials**, arXiv: [2607.17978](https://arxiv.org/abs/2607.17978) (2026)                                                                                           | None found                                                                                                                                                                                                  |
| [**n2p2**](https://github.com/CompPhysVienna/n2p2)    | Andreas Singraber, Christoph Dellago group (University of Vienna), with Jörg Behler | C++; MPI; LAMMPS interface                             | Fast parallel training and LAMMPS molecular dynamics for 2nd-generation HDNNPs                                                    | **Library-based LAMMPS implementation of high-dimensional neural network potentials** (Singraber, Behler & Dellago), *J. Chem. Theory Comput.* 15, 1827 (2019) ([10.1021/acs.jctc.8b00770](https://doi.org/10.1021/acs.jctc.8b00770)) | None found                                                                                                                                                                                                  |
| [**ænet**](https://github.com/atomisticnet/aenet)    | Prof. Nongnuch Artrith & Dr. Alexander Urban                                         | Fortran; MPI; Python (ASE) and LAMMPS interfaces       | Chebyshev descriptor whose size does not grow with the number of elements, so it handles many chemical species                    | Artrith & Urban, *Comput. Mater. Sci.* 114, 135 (2016) ([10.1016/j.commatsci.2015.11.047](https://doi.org/10.1016/j.commatsci.2015.11.047))                                                                                                 | [**ænet-PyTorch**](https://github.com/atomisticnet/aenet-PyTorch): GPU training on energies and forces; *J. Chem. Phys.* 158, 164105 (2023) ([10.1063/5.0146803](https://doi.org/10.1063/5.0146803)) |

Other PyTorch codes built on Behler–Parrinello-type networks:

| Code                                                                            | Developed by                                            | What it is                                                                                                                 | Paper                                                                                                                            |
| ------------------------------------------------------------------------------- | ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| [**TorchANI**](https://github.com/aiqm/torchani)                           | Roitberg (U. Florida) & Isayev (Carnegie Mellon) groups | PyTorch implementation of the ANI potentials, which use modified Behler–Parrinello symmetry functions                     | Gao et al., *J. Chem. Inf. Model.* (2020) ([10.1021/acs.jcim.0c00451](https://doi.org/10.1021/acs.jcim.0c00451))                |
| [**AMPtorch**](https://github.com/ulissigroup/amptorch)                    | Ulissi group (Carnegie Mellon)                          | PyTorch successor to the Atomistic Machine-learning Package (Amp), with GPU support                                        | No dedicated paper                                                                                                               |
| [**SchNetPack**](https://github.com/atomistic-machine-learning/schnetpack) | Müller & Tkatchenko groups (TU Berlin / Luxembourg)    | PyTorch library that includes Behler–Parrinello networks with (weighted) atom-centred symmetry functions alongside SchNet | Schütt et al., *J. Chem. Theory Comput.* 15, 448 (2019) ([10.1021/acs.jctc.8b00908](https://doi.org/10.1021/acs.jctc.8b00908)) |

---

## 10. Other major groups developing & fine-tuning MLIPs

### Academic groups

| Group                                                                                            | Models                       | Representative papers                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| ------------------------------------------------------------------------------------------------ | ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Prof. Michele Ceriotti** (COSMO, EPFL)                                                   | PET, PET-MAD, PET-OAM        | • **PET-MAD as a lightweight universal interatomic potential for advanced materials modeling** (Mazitov, Bigi, … Ceriotti), *Nat. Commun.* 16, 10653 (2025) ([10.1038/s41467-025-65662-7](https://doi.org/10.1038/s41467-025-65662-7)). arXiv: [2503.14118](https://arxiv.org/abs/2503.14118)                                                                                                                                                                        |
| **Prof. Seungwu Han** (Seoul National University)                                          | SevenNet                     | • **Scalable parallel algorithm for graph neural network interatomic potentials in molecular dynamics simulations** (Park et al.), *J. Chem. Theory Comput.* 20, 4857 (2024) ([10.1021/acs.jctc.4c00190](https://doi.org/10.1021/acs.jctc.4c00190))                                                                                                                                                                                                                  |
| **Prof. Ralf Drautz** (ICAMS, Ruhr-Universität Bochum)                                    | ACE, GRACE                   | • **Atomic cluster expansion for accurate and transferable interatomic potentials** (Drautz), *Phys. Rev. B* 99, 014104 (2019) ([10.1103/PhysRevB.99.014104](https://doi.org/10.1103/PhysRevB.99.014104))• **Graph atomic cluster expansion for semilocal interactions beyond equivariant message passing** (Bochkarev, Lysogorskiy, Drautz), *Phys. Rev. X* 14, 021036 (2024)                                                                              |
| **Prof. Olexandr Isayev** (Carnegie Mellon) & **Prof. Adrian Roitberg** (U. Florida) | ANI, AIMNet2                 | • **ANI-1: an extensible neural network potential with DFT accuracy at force field computational cost** (Smith, Isayev, Roitberg), *Chem. Sci.* 8, 3192 (2017) ([10.1039/C6SC05720A](https://doi.org/10.1039/C6SC05720A))• **AIMNet2: a neural network potential to meet your neutral, charged, organic, and elemental-organic needs** (Anstine, Zubatyuk, Isayev), *Chem. Sci.* 16, 10228 (2025) ([10.1039/d4sc08572h](https://doi.org/10.1039/d4sc08572h)) |
| **Prof. Klaus-Robert Müller** (TU Berlin / BIFOLD)                                        | SchNet, SpookyNet, So3krates | • **SchNet – A deep learning architecture for molecules and materials** (Schütt, Sauceda, Kindermans, Tkatchenko, Müller), *J. Chem. Phys.* 148, 241722 (2018) ([10.1063/1.5019779](https://doi.org/10.1063/1.5019779))                                                                                                                                                                                                                                           |

### Companies & institutes

| Group                                                            | Models                                                  | Representative papers                                                                                                                                                                                                                                                                                                                                                            |
| ---------------------------------------------------------------- | ------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **DP Technology / AISI Beijing** (Weinan E, Linfeng Zhang) | DeePMD-kit, DPA-2, DPA-3                                | • **Deep Potential Molecular Dynamics** (Zhang, Han, Wang, Car, E), *Phys. Rev. Lett.* 120, 143001 (2018) ([10.1103/PhysRevLett.120.143001](https://doi.org/10.1103/PhysRevLett.120.143001))• **DPA-2: a large atomic model as a multi-task learner** (Zhang et al.), *npj Comput. Mater.* 10, 293 (2024). arXiv: [2312.15492](https://arxiv.org/abs/2312.15492) |
| **Google DeepMind**                                        | GNoME                                                   | • **Scaling deep learning for materials discovery** (Merchant et al.), *Nature* 624, 80 (2023) ([10.1038/s41586-023-06735-6](https://doi.org/10.1038/s41586-023-06735-6))                                                                                                                                                                                                |
| **Preferred Networks & ENEOS** (Japan)                     | PFP (Matlantis)                                         | • **Towards universal neural network potential for material discovery applicable to arbitrary combination of 45 elements** (Takamoto et al.), *Nat. Commun.* 13, 2991 (2022) ([10.1038/s41467-022-30687-9](https://doi.org/10.1038/s41467-022-30687-9))                                                                                                                  |
| **NVIDIA**                                                 | ALCHEMI (toolkit for running/fine-tuning MLIPs on GPUs) | No dedicated paper                                                                                                                                                                                                                                                                                                                                                               |

### Common starting points for fine-tuning

MACE-MP-0 · FAIRChem/UMA · SevenNet · DPA (DeePMD) · MatGL (M3GNet/CHGNet) · Orb · PET-MAD
