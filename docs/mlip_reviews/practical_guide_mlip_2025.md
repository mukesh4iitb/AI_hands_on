# A practical guide to machine learning interatomic potentials – Status and future (2025)

[← Back to the list of MLIP reviews](../mlip_reviews.md)

**Reference [1]:** R. Jacobs, D. Morgan, *et al.* (30 authors), *Current Opinion in Solid State and Materials Science* **35**, 101214 (2025). DOI: [10.1016/j.cossms.2025.101214](https://doi.org/10.1016/j.cossms.2025.101214). arXiv: [2503.09814](https://arxiv.org/abs/2503.09814)

> The summary below is based on my own understanding of the paper.

## High level Summary

### 1. First classification: physics-based potentials (PBPs) vs MLIPs

<p align="center">
  <img src="../../images/BPBs_vs_MLIPs.png" alt="Fig. 1 of [1]: (a) physics-based potentials vs (b) machine-learning potentials" width="50%">
</p>

*Fig. 1 of [1], which is adapted from Y. Mishin, "Machine-learning interatomic potentials for materials science", [Acta Mater. 214, 116980 (2021)](https://doi.org/10.1016/j.actamat.2021.116980).*

**Table 1. PBPs vs MLIPs**

|                                | Physics-based potentials (PBPs)                                                                           | Machine-learning interatomic potentials (MLIPs)                                                                                   |
| ------------------------------ | --------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| **How $E_i$ is built** | Atomic positions go straight into a potential with a fixed functional form, plus a few fitted parameters  | Atomic positions are first turned into local structural features (the AEF), then a flexible regression model maps them to $E_i$ |
| **Functional form**      | Highly constrained, guided by physical intuition                                                          | Highly flexible, taken from machine learning (e.g. a neural network)                                                              |
| **Examples**             | Lennard-Jones, Born–Mayer, embedded-atom method (EAM); semi-universal force fields such as UFF and AMBER | BP-NN, GAP, SNAP, MTP, ACE, DeepMD, SchNet, NequIP, MACE, M3GNet, …                                                              |

> The split is a convention, not a sharp line: there is a continuum between a pure PBP and a pure MLIP. [1] calls any potential that uses standard ML featurization or models an MLIP.

### 2. Second classification: explicit vs implicit atomic environment features (AEFs)

- **Explicit AEF** ("handcrafted" representation): the features are pre-defined mathematical functions of the neighbour positions.
- **Implicit AEF** ("learned" representation): the features (often called embeddings) are learned during training.

The "handcrafted vs learned" names come from Schütt et al. (SchNet).

**Table 2. Explicit vs implicit AEF MLIPs**

|                                               | Explicit AEF (handcrafted)                                                                                                                                                                                                                                                    | Implicit AEF (learned)                                                                                                                                                                                               |
| --------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **What the features are**               | A pre-defined set of features for each element: the neighbour density around the target atom is expanded in radial and angular basis functions (e.g. Bessel functions and spherical harmonics), and tensor products of these give symmetry-aware, usually invariant, features | Features (embeddings) of atoms and bonds learned by a neural network during training, so the AEF is an implicit function of the coordinates                                                                          |
| **Regression model**                    | Any smooth regression model: linear regression (LR), Gaussian process regression (GPR) or a feed-forward neural network (NN). Random forests are unsuitable because they have no continuous derivatives                                                                       | Deep learning, almost always graph neural networks (GNNs), where atoms are nodes and neighbours within about 4–6 Å are edges                                                                                       |
| **History**                             | The first MLIPs, starting with Behler–Parrinello (2007); they dominated until quite recently                                                                                                                                                                                 | The newer approach, now the most popular                                                                                                                                                                             |
| **Examples**                            | BP-NN, GAP, SNAP, MTP, ACE (see Table 3)                                                                                                                                                                                                                                      | SchNet, M3GNet, NequIP and other GNNs, newer versions of DeepMD; MACE and grACE                                                                                                                                      |
| **Scaling with the number of elements** | Poor: about $O((N_b \times S)^{\nu})$ basis functions, where $N_b$ is the number of basis functions per element, $S$ the number of elements and $\nu+1$ the body order. This usually limits them to about 5 elements or fewer                                         | Good: a learned embedding represents many chemistries without separate basis functions for each element. This is why almost all models with more than about 5 elements, including universal MLIPs, use implicit AEFs |


### 3. Third classification: by chemical scope (targeted vs universal MLIPs)

Most MLIPs are trained for one materials family or chemical system and cannot extrapolate to elements or structures outside their training data. [1] (Sec. 5) groups MLIPs by how much of chemical space they cover:

```
MLIPs
 ├── T-MLIPs (targeted)
 └── U-MLIPs (universal, used loosely)
      ├── SU-MLIPs (semi-universal)
      └── True U-MLIPs
```

**Table 3. Targeted vs universal MLIPs**

| | T-MLIPs (targeted) | SU-MLIPs (semi-universal) | True U-MLIPs (universal) |
| --- | --- | --- | --- |
| **Number of elements** | About 1–10, usually fewer than 5 | Many, typically 10–100 | A very large part of the periodic table, typically more than 50 and up to about 100 |
| **Constraints** | Some constraint on chemistry, structure or phase (can be few or none) | Focus on a selected domain | Almost any atomic arrangement: solids, liquids and molecules |
| **Typical AEF** | Explicit or implicit | Needs a method that scales with the number of elements, usually implicit (learned) AEFs | Same as SU-MLIPs |
| **Examples** | Oxides of certain compositions; several elements in a fixed lattice for high-entropy alloys; molten salts | ANI (C, H, N, O; later S, Cl, F) and AIMNet2 (14 elements, molecules, neutral and charged) for organics; MACE-OFF23 (10 organic elements); Elemental-SDNNFF (Heusler alloys, 55 elements); SuperSalt (MCl molten salts, 11 cations) | M3GNet, CHGNet, ALIGNN-FF, PFP (Matlantis), GNoME, SevenNet-0, MACE-MP-0, GPTFF, MatterSim, Orb, EquiformerV2-OMAT24 (most cover 89 elements) |

> **Notes.** The element counts and constraints are rough, not strict cut-offs. What really separates T-MLIPs from U-MLIPs is that U-MLIPs need scalable, usually implicit, AEFs (see section 2). Universal potentials also exist as physics-based potentials: semi-universal PBPs such as UFF and AMBER, mainly for molecules, go back to 1981. The first true U-MLIPs (e.g. M3GNet) appeared in early 2022.

### 4. Where to start: fine-tuning MACE,
```
Pre-trained MACE (MACE-MP-0), used as is
        │  validate against a few DFT calculations
        ├── good enough  ──► use it
        └── not good enough
                ├──► 4.1 Fine-tune MACE with a small set of my own DFT data
                └──► 4.2 If that is still not enough, We need to train from scratch.
```

### 5. Training from scratch using (MTP, ACE, MACE)

**Tips for training from scratch:**

- **Target accuracy:** a very good fit typically has errors of 1–10 meV/atom for energies and 20–40 meV/Å for forces. A low average error does not guarantee accurate properties or stable long MD runs, so also test the properties I need.
- **Training data:** either build it by intuition (diverse, relevant structures) or with active learning, which needed less than half as many structures in a FLiBe molten-salt study with MTP (600 vs 1400). A pre-trained model such as MACE-MP-0 can generate candidate structures, which are then calculated with DFT.
- **Stability:** if the MD crashes, run DFT on the structures just before the crash, add them to the training data and refit; usually no more than about 5 rounds are needed.

### 6. Repositories of datasets, models and tools

[1] (Sec. 8, "MLIP infrastructure") points to a few community platforms that make MLIPs easier to fit, share and use:

**Table 4. Repositories for MLIP datasets, models and tools**

| Platform | What it provides | Useful for |
| --- | --- | --- |
| [**ColabFit Exchange**](https://materials.colabfit.org) | Curated, high-quality training datasets collected from publications: nearly 400 datasets with more than 230 million unique atomic arrangements (as of January 2025) | Finding existing DFT data to train or fine-tune an MLIP instead of generating it all myself |
| [**Garden**](https://thegardens.ai) (Garden-AI) | Containerized ML models grouped into domain-specific "gardens", linked to structured data (Materials Data Facility, Foundry), benchmarks, tests and computing resources; runs the same model on local machines, cloud or HPC through Globus Compute | Finding, sharing and deploying ready-to-run models, with consistent execution everywhere |
| [**OpenKIM**](https://openkim.org) (Open Knowledgebase of Interatomic Models) | An archive of interatomic potentials (many PBPs and a growing number of MLIPs) with automated verification and testing, i.e. automatic calculation of a wide range of physical properties for every archived potential. Its fitting framework **KLIFF** fits MLIPs, includes uncertainty quantification, and deploys them in LAMMPS through OpenKIM | Finding a pre-trained, already tested potential for a specific system, and comparing potentials on the same property tests |

> The [NIST Interatomic Potentials Repository](https://www.ctcms.nist.gov/potentials/) is the other major archive of pre-trained potentials mentioned in [1] (e.g. a GAP potential for Cu).

### 7. Limits of standard MLIPs (Sec. 9 of [1])

Standard MLIPs learn the ground-state (Born–Oppenheimer) energy from each atom's local environment within a cutoff of about 5–10 Å. Three kinds of physics fall outside this picture:

**Table 5. Limits of standard MLIPs and how they are being addressed**

| Limit | Why standard MLIPs struggle | How it is handled | Status |
| --- | --- | --- | --- |
| **Long-range interactions** (electrostatics, dispersion/van der Waals) | Only neighbours inside the cutoff are seen | (1) Let the short-range model absorb them through the training data, which works well for screened, charge-neutral systems such as molten salts. (2) Add explicit physics terms, e.g. a D3 dispersion correction on top of a PBE-trained model with [torch-dftd](https://github.com/pfnet-research/torch-dftd) (as for MACE-MP-0) or [simple-dftd3](https://github.com/dftd3/simple-dftd3), or electrostatics as in AIMNet2 and DeepPot/SCFNN | Largely solved: straightforward with targeted fitting and/or semi-empirical corrections |
| **Magnetism** | The energy depends on atomic magnetic moments (spins) as well as positions | Heisenberg-type spin terms added to SNAP, MTP or Behler–Parrinello networks (mostly collinear spins only); CHGNet predicts the magnetic moment of every atom; non-collinear magnetic ACE (shown for iron); time-reversal equivariant networks (TENN-e3, Spin-Allegro) | Still developing: tested on only a few systems, with no transferable, quantitatively accurate model yet |
| **Excited states** | Several potential energy surfaces and the couplings between them (non-adiabatic and spin–orbit) must be learned, and the training data is expensive | SchNarc (SchNet combined with SHARC surface hopping); symmetry-adapted neural networks for electronic friction at metal surfaces; FIREANN for field-induced response properties | Still developing: no well-established MLIP for excited states yet; general methods are expected within 3–5 years |

> **Practical takeaway.** If long-range effects matter little, a standard short-range MLIP is fine. For ions, electrolytes or layered (van der Waals) materials, add a dispersion and/or electrostatic correction. Magnetic and excited-state MLIPs are still research tools.
