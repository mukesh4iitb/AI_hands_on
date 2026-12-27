# Workshops, Tutorials & Talks

[← Back to the main page (MLIP models)](../README.md) · [Atomistic datasets →](datasets.md) · [Hands-on: MLIPs →](../Hands-on/MLIPs.md) · [Hands-on: foundations →](../Hands-on/foundations.md) · [MLIP reviews →](mlip_reviews.md)

Recorded workshops, hands-on tutorials and lectures on machine learning for atomistic simulation and materials science, grouped by event and by speaker.

**Contents**

1. [Workshops, schools & lecture series](#1-workshops-schools--lecture-series)
2. [Legends of AI/ML and their groups](#2-legends-of-aiml-and-their-groups)
3. [Budding stars of AI/ML](#3-budding-stars-of-aiml)

---

## 1. Workshops, schools & lecture series

### 1.1 Psi-k Workshop on Machine-Learning Interatomic Potentials (MLIP), 15–19 Nov 2021

- **Website:** [mlip-workshop-2021.xyz](https://www.mlip-workshop-2021.xyz)
- **Videos:** [YouTube channel @mlip-workshop-](https://www.youtube.com/@mlip-workshop-/videos)
- **Tutorial code:** [github.com/atomisticnet/psi-k-mlip-workshop-2021](https://github.com/atomisticnet/psi-k-mlip-workshop-2021): the **ænet** (atomic energy network) hands-on by Nongnuch Artrith, built around a TiO<sub>2</sub> neural-network potential with the Chebyshev descriptor.

**ænet tutorial steps (from the repository):**

| Folder | What it does |
| ------ | ------------ |
| `01-generate` | Compute Chebyshev descriptors for the reference structures and write the training-set file (`generate.x`) |
| `02-train` | Train ANN potentials of different sizes (`train.x`) and write out training/test energies and errors |
| `03-predict` | Predict energies and forces of the full reference set with the trained potentials (`predict.x`) |
| `04-aenetLib-ann-md` | Use the trained potentials from Python through ASE (Google Colab notebook) |
| `05-aenet-lammps-water` | Run molecular dynamics with the ænet–LAMMPS interface |
| `06-LiMoNiTiO` | Descriptor generation and training on AIMD data for rock-salt Li<sub>8</sub>Mo<sub>2</sub>Ni<sub>7</sub>Ti<sub>7</sub>O<sub>32</sub> (data: [Materials Cloud](https://doi.org/10.24435/materialscloud:2020.0037/v1); paper: [Cooper et al., *npj Comput. Mater.* 6, 54 (2020)](https://doi.org/10.1038/s41524-020-0323-8)) |
| `notebooks/` | Jupyter notebooks: ænet installation, ænet–LAMMPS setup, and the full ænet tutorial |

Key references: ænet ([Artrith & Urban, *Comput. Mater. Sci.* 114, 135 (2016)](https://doi.org/10.1016/j.commatsci.2015.11.047)); Chebyshev descriptor ([Artrith, Urban & Ceder, *Phys. Rev. B* 96, 014112 (2017)](https://doi.org/10.1103/PhysRevB.96.014112)); ænet–LAMMPS ([Chen et al., *J. Chem. Phys.* 155, 074801 (2021)](https://doi.org/10.1063/5.0063880)); beginner's guide: [Miksch et al., *Mach. Learn.: Sci. Technol.* 2, 031001 (2021)](https://doi.org/10.1088/2632-2153/abfd96) and [MLP-beginners-guide](https://github.com/atomisticnet/MLP-beginners-guide).

**Recorded talks and tutorials:**

| #  | Speaker(s) | Talk / tutorial | Topic / software | Length |
| -- | ---------- | --------------- | ---------------- | ------ |
| <a id="psik-1"></a>1 | Nongnuch Artrith | [Developing Artificial Neural Network Potentials for Materials](https://www.youtube.com/watch?v=9ElUkADI2lo) | ænet (ANN potentials) | 1:04:45 |
| <a id="psik-2"></a>2 | Félix Musil | [Building machine learned force fields with kernel methods: a hands-on tutorial](https://www.youtube.com/watch?v=Pt8FMFxyWm0) | Kernel methods / GAP-style models | 49:19 |
| <a id="psik-3"></a>3 | Ivan Novikov | [The MLIP package: Moment tensor potentials with active learning](https://www.youtube.com/watch?v=6_71chJCcDY) | MTP, MLIP package | 59:46 |
| <a id="psik-4"></a>4 | Emine Küçükbenli | [Atomistic modelling with Neural Network Potentials with PANNA](https://www.youtube.com/watch?v=KzQ2WSBxJXc) | PANNA | 1:03:32 |
| <a id="psik-5"></a>5 | Berk Onat | [Dimensionality of Atomic Environment Representations and Implanted Neural Networks](https://www.youtube.com/watch?v=JPBYNXpOPsE) | Descriptors | 1:01:04 |
| <a id="psik-6"></a>6 | Rose Cersonsky | [Dimensionality Reduction for Machine Learning Representations](https://www.youtube.com/watch?v=FCQmAak4Z_U) | Dimensionality reduction | 56:29 |
| <a id="psik-7"></a>7 | Nataliya Lopanitsyna | [Machine learning potential recipes on the example of metal alloys](https://www.youtube.com/watch?v=gBciASbbkuo) | Alloy potentials | 59:20 |
| <a id="psik-8"></a>8 | Jigyasa Nigam | [Incorporating physical constraints and symmetry in atomic-scale machine learning](https://www.youtube.com/watch?v=1cXhdJ9gXu4) | Symmetry / equivariance | 58:47 |
| <a id="psik-9"></a>9 | Christoph Schran | [Machine learning potentials for complex aqueous systems made simple](https://www.youtube.com/watch?v=x8ac_phn9P8) | Aqueous systems | 52:43 |
| <a id="psik-10"></a>10 | Ganesh Sivaraman | [From Atomistic to Coarse Grained](https://www.youtube.com/watch?v=yDDMNh2-fbk) | Coarse-graining | 1:04:16 |
| <a id="psik-11"></a>11 | Edgar Engel | [Simulations for bio-molecular systems made easy](https://www.youtube.com/watch?v=q2JfhNj8z8Y) | Bio-molecular systems | 1:01:04 |
| <a id="psik-12"></a>12 | Yifan Li | [From Deep Potential to DeePMD-kit, to DeepModeling](https://www.youtube.com/watch?v=89m5JDgGfiw) | DeePMD-kit | 1:05:42 |
| <a id="psik-13"></a>13 | Bingqing Cheng | [Predicting materials properties: from thermodynamics to transport](https://www.youtube.com/watch?v=ji5c9mt6hko) | Thermodynamics & transport | 53:15 |
| <a id="psik-14"></a>14 | Davide Tisi | [Green-Kubo simulations of transport properties: from ab initio to neural networks](https://www.youtube.com/watch?v=8OpwDa1BD4s) | Thermal transport | 52:30 |
| <a id="psik-15"></a>15 | Anh Tran & Julien Tranchida | [Multi-fidelity and parallel machine-learning approaches](https://www.youtube.com/watch?v=j-93DRP41Xk) | Multi-fidelity ML, SNAP/LAMMPS | 54:30 |

### 1.2 The Hitchhiker's Guide to Condensed Matter and Statistical Physics: Machine Learning for Condensed Matter (ICTP, smr 3589), Jan–Feb 2021

An online ICTP school for advanced undergraduates, graduate students and young researchers. Each week, one lecturer gave a one-hour "Basic Notions" introduction followed by a one-hour colloquium-style lecture. Full playlist: [YouTube](https://www.youtube.com/playlist?list=PLYc-eBoIpXTKSVBB2nUH6ezrMbT727Cka).

| # | Speaker | Affiliation (2021) | Lecture | Length |
| - | ------- | ------------------ | ------- | ------ |
| <a id="hitchhiker-1"></a>1 | Bingqing Cheng | University of Cambridge, UK | [Basic Notions: Computing thermodynamic and transport properties using machine learning potentials](https://www.youtube.com/watch?v=72JAlDjuix8) | 1:02:51 |
| <a id="hitchhiker-2"></a>2 | Bingqing Cheng | University of Cambridge, UK | [Lecture: Computing thermodynamic and transport properties using machine learning potentials](https://www.youtube.com/watch?v=gro10cQ_YSI) | 59:17 |
| <a id="hitchhiker-3"></a>3 | Filippo Vicentini | EPFL, Switzerland | [Basic Notions: Machine learning many-body quantum physics](https://www.youtube.com/watch?v=l_sMleIj8ws) | 1:03:31 |
| <a id="hitchhiker-4"></a>4 | Giuseppe Carleo | EPFL, Switzerland | [Lecture: Machine learning many-body quantum physics](https://www.youtube.com/watch?v=AxE3bwybncs) | 1:09:16 |
| <a id="hitchhiker-5"></a>5 | Juan Carrasquilla | Vector Institute for Artificial Intelligence, Canada | [Basic Notions: Recurrent neural networks for many-body physics](https://www.youtube.com/watch?v=rmC_-VsbA4U) | 57:00 |
| <a id="hitchhiker-6"></a>6 | Juan Carrasquilla | Vector Institute for Artificial Intelligence, Canada | [Lecture: Recurrent neural networks for many-body physics](https://www.youtube.com/watch?v=kszMmVA1qYg) | 57:19 |

Full live-stream recordings of the weekly sessions (no speaker listed in the video description): [21 Jan 2021](https://www.youtube.com/watch?v=X9RE0ursBSo) (2:13:10), [28 Jan 2021](https://www.youtube.com/watch?v=C5AHg1-SB9Y) (2:23:41), [4 Feb 2021](https://www.youtube.com/watch?v=yOzs9scDgM8) (2:11:26).

### 1.3 ICTP Young Researchers' Workshop on Machine Learning for Materials (smr 3701), Trieste, 9–13 May 2022

Full playlist: [YouTube](https://www.youtube.com/playlist?list=PLYc-eBoIpXTLRPmVi6qPgljHu-Fs9_ptc). Affiliations are as listed at the time of the workshop.

| #  | Speaker | Affiliation (2022) | Lecture | Length |
| -- | ------- | ------------------ | ------- | ------ |
| <a id="yrw-1"></a>1 | Felix Faber | University of Cambridge, UK | [Representing Materials; an Overview and Covering New Ground](https://www.youtube.com/watch?v=HIdm03tFwo8) | 50:20 |
| <a id="yrw-2"></a>2 | Matthias Rupp | University of Konstanz, Germany | [Introduction to Learning with Kernels](https://www.youtube.com/watch?v=vffSSlLEy2Q) | 1:39:00 |
| <a id="yrw-3"></a>3 | Milica Todorović | University of Turku, Finland | [Materials-structure Property Mapping with Kernel Based Methods](https://www.youtube.com/watch?v=oeY6Gez9NOQ) | 1:28:45 |
| <a id="yrw-4"></a>4 | Anton Bochkarev | Ruhr-Universität Bochum, Germany | [Structural Descriptors and Atomic Cluster Expansion Basis](https://www.youtube.com/watch?v=P5cfUl1lGp0) | 1:21:02 |
| <a id="yrw-5"></a>5 | Alessandro Laio | SISSA, Italy | [Automatic Topography of Multidimensional Probability Densities](https://www.youtube.com/watch?v=2mJu-pbRNdE) | 1:20:00 |
| <a id="yrw-6"></a>6 | Kristof Schütt | Technische Universität Berlin, Germany | [Neural Networks for Materials Applications](https://www.youtube.com/watch?v=HcEh3YUtCSM) | 1:20:50 |
| <a id="yrw-7"></a>7 | Aldo Glielmo | Banca d'Italia, Italy | [Data-manifold Characterisation: Estimating Intrinsic Dimension, Density, and Density Peaks with DADApy](https://www.youtube.com/watch?v=BqTmHrb-0vs) | 1:12:56 |
| <a id="yrw-8"></a>8 | Franco Pellegrini | SISSA, Italy | [Training Neural Network Potentials with PANNA](https://www.youtube.com/watch?v=YhQxtrn0e7E) | 1:15:45 |
| <a id="yrw-9"></a>9 | Boris Kozinsky | Harvard University, USA | [Symmetry and Uncertainty-aware Models of Interatomic Interactions for Fast Molecular Dynamics](https://www.youtube.com/watch?v=Pa0DWEd6qQc) | 42:50 |
| <a id="yrw-10"></a>10 | Ilyes Batatia | ENS Paris-Saclay, France | [A Unified Understanding of Equivariant Interatomic Potentials](https://www.youtube.com/watch?v=nbzoeR4ejPI) | 22:41 |
| <a id="yrw-11"></a>11 | Dávid Péter Kovács | University of Cambridge, UK | [Atomic Cluster Expansion based Force Fields for Molecular Materials](https://www.youtube.com/watch?v=RDsT4HFkr-Y) | 17:02 |
| <a id="yrw-12"></a>12 | Robin Winter | Bayer | [Unsupervised Learning of Group Invariant and Equivariant Representations](https://www.youtube.com/watch?v=fp5qLP5OrS8) | 16:33 |
| <a id="yrw-13"></a>13 | Tuan Le | Bayer AG, Germany | [Unsupervised Representation Learning on Molecular Conformations](https://www.youtube.com/watch?v=b67ee0eRH_A) | 23:46 |
| <a id="yrw-14"></a>14 | Yasemin Bozkurt Varolgüneş | Max Planck Institute for Polymer Research, Germany | [Interpretable Embeddings from Molecular Simulations using Gaussian Mixture Variational Autoencoders](https://www.youtube.com/watch?v=ROioje_I9Dc) | 16:41 |
| <a id="yrw-15"></a>15 | Sašo Džeroski | Jožef Stefan Institute, Slovenia | [Learning Explainable Models from Complex Data with Applications in QSAR Modelling](https://www.youtube.com/watch?v=7mWsL0qjiIA) | 43:30 |
| <a id="yrw-16"></a>16 | Francesca Grisoni | Eindhoven University of Technology, Netherlands | [Chemical Language Models for de Novo Molecule Design](https://www.youtube.com/watch?v=SuDHlDlB6yU) | 41:18 |
| <a id="yrw-17"></a>17 | Sebastiano Saccani | Aindo, Italy | [Industrial Applications of Generative Machine Learning Methods](https://www.youtube.com/watch?v=g0DVQEoUbZ8) | 20:37 |
| <a id="yrw-18"></a>18 | Sintija Stevanoska | Jožef Stefan Institute, Slovenia | [Towards Predicting Corrosion Inhibitors' Performance with Machine Learning](https://www.youtube.com/watch?v=OfC0vUqw6FA) | 22:15 |
| <a id="yrw-19"></a>19 | Julia Westermayr | University of Warwick, UK | [Deep Learning for Excited States and Molecular Design](https://www.youtube.com/watch?v=ta0lUMsIjPk) | 34:58 |
| <a id="yrw-20"></a>20 | Lars Banko | Ruhr-Universität Bochum, Germany | [Data-driven High-throughput Experimentation Using Combinatorial Material Science Methods and ML](https://www.youtube.com/watch?v=mE2NvFZZfXg) | 38:39 |
| <a id="yrw-21"></a>21 | I-Ju Chen | Aalto University, Finland | [Precise Atom Manipulation Through Deep Reinforcement Learning](https://www.youtube.com/watch?v=ZaHI0vLHjGY) | 20:55 |
| <a id="yrw-22"></a>22 | Felix Arendt | Friedrich Schiller University Jena, Germany | [Evaluation of Descriptors for Property Predictions of Glasses by Machine Learning](https://www.youtube.com/watch?v=PG3h9EToC4I) | 18:52 |
| <a id="yrw-23"></a>23 | Nataliya Lopanitsyna | EPFL, Switzerland | [Alchemical Machine Learning for High Entropy Alloys](https://www.youtube.com/watch?v=m3g9jWc3WfY) | 13:21 |
| <a id="yrw-24"></a>24 | Zhi Li | ICTP, Italy | [The Phase Diagram of Iron up to Earth's Inner Core Conditions](https://www.youtube.com/watch?v=AMC1vWOl5tw) | 21:08 |
| <a id="yrw-25"></a>25 | Núria López | Institute of Chemical Research of Catalonia (ICIQ), Spain | [Machine Learning Techniques in Heterogeneous Catalysis](https://www.youtube.com/watch?v=Khul4neSbYA) | 38:38 |
| <a id="yrw-26"></a>26 | Zachary Ulissi | Carnegie Mellon University, USA | [Continued Progress Towards Generalizable Machine Learning Models in Computational Catalysis](https://www.youtube.com/watch?v=tngrMqLSQtI) | 19:12 |
| <a id="yrw-27"></a>27 | Jonathan Schmidt | Martin Luther University Halle-Wittenberg, Germany | [Machine Learning Thermodynamic Stability of Materials](https://www.youtube.com/watch?v=8_OSghDgHP8) | 22:04 |
| <a id="yrw-28"></a>28 | Jigyasa Nigam | EPFL, Switzerland | [Equivariant Representations for Machine Learning Molecular Hamiltonians](https://www.youtube.com/watch?v=JqeM1XHxgvI) | 12:17 |
| <a id="yrw-29"></a>29 | Johannes Margraf | Fritz-Haber-Institut der MPG, Germany | [Predicting Molecular Properties through Machine Learned Energy Functionals](https://www.youtube.com/watch?v=EiDF8X8YzZI) | 42:05 |

Also in the playlist: [Panel Discussion](https://www.youtube.com/watch?v=zOvLdJDJK6A), [Panel Discussion 2](https://www.youtube.com/watch?v=dPGrRJ_uiwI) and [Remarks & Prizes](https://www.youtube.com/watch?v=Kwu2Fo0l_4o).

---

## 2. Legends of AI/ML and their groups

> **Note:** This list reflects my own selection. If a legend gave a talk at one of the [workshops, schools or lecture series](#1-workshops-schools--lecture-series), the talk stays listed there; this section names the person and their group and links back to that talk rather than repeating it.

| # | Name | Affiliation | Group | Talks |
| - | ---- | ----------- | ----- | ----- |
| 1 | Prof. Jörg Behler | Ruhr-Universität Bochum, Germany | [Theoretical Chemistry II](https://www.theochem2.ruhr-uni-bochum.de/tc/index.html.en) (Behler–Parrinello neural network potentials, HDNNPs, RuNNer) | No full recorded talk found on YouTube yet |
| 2 | Prof. Nongnuch Artrith | Utrecht University, the Netherlands | [Materials Chemistry and Catalysis, Debye Institute](https://www.uu.nl/staff/NArtrith/Research) (ænet, ænet-PyTorch) | [Developing Artificial Neural Network Potentials for Materials](https://www.youtube.com/watch?v=9ElUkADI2lo) ([1.1 Psi-k MLIP Workshop 2021](#11-psi-k-workshop-on-machine-learning-interatomic-potentials-mlip-1519-nov-2021), [#1](#psik-1))<br>[Modelling of Complex Energy Materials with Machine Learning](https://www.youtube.com/watch?v=mJTcHTgrvDY) (Materials Project Seminar, 17 Nov 2021; 1:05:34)<br>[SMLQC-2021 talk](https://www.youtube.com/watch?v=IYk0late1Ps) (International Symposium on Machine Learning in Quantum Chemistry, 13 Nov 2021; 24:36) |
| 3 | Prof. Bingqing Cheng | University of California, Berkeley, USA | Cheng Lab, College of Chemistry ([faculty page](https://chemistry.berkeley.edu/faculty/chem/cheng)) | [Predicting materials properties: from thermodynamics to transport](https://www.youtube.com/watch?v=ji5c9mt6hko) ([1.1 Psi-k MLIP Workshop 2021](#11-psi-k-workshop-on-machine-learning-interatomic-potentials-mlip-1519-nov-2021), [#13](#psik-13))<br>[Basic Notions: Computing thermodynamic and transport properties using machine learning potentials](https://www.youtube.com/watch?v=72JAlDjuix8) ([1.2 Hitchhiker's Guide](#12-the-hitchhikers-guide-to-condensed-matter-and-statistical-physics-machine-learning-for-condensed-matter-ictp-smr-3589-janfeb-2021), [#1](#hitchhiker-1))<br>[Lecture: Computing thermodynamic and transport properties using machine learning potentials](https://www.youtube.com/watch?v=gro10cQ_YSI) ([1.2 Hitchhiker's Guide](#12-the-hitchhikers-guide-to-condensed-matter-and-statistical-physics-machine-learning-for-condensed-matter-ictp-smr-3589-janfeb-2021), [#2](#hitchhiker-2)) |
| 4 | Prof. Boris Kozinsky | Harvard University (SEAS), USA; also Bosch Research | [Materials Intelligence Research (MIR) group](https://mir.g.harvard.edu/) | [Symmetry and Uncertainty-aware Models of Interatomic Interactions for Fast Molecular Dynamics](https://www.youtube.com/watch?v=Pa0DWEd6qQc) ([1.3 Young Researchers' Workshop](#13-ictp-young-researchers-workshop-on-machine-learning-for-materials-smr-3701-trieste-913-may-2022), [#9](#yrw-9))<br>[Machine learning of electronic and atomic interactions in materials](https://www.youtube.com/watch?v=6aj9ulhGRnI) (Northeast Quantum Forum, Oct 2025; 1:03:38)<br>[Physics based learning of foundation models of microscopic interactions](https://www.youtube.com/watch?v=Ctqpt9HL53w) (NIST AIMS Workshop 2026; 26:27)<br>[Physics-informed Digital Twins of Material Systems](https://www.youtube.com/watch?v=pB_GcRO7m7I&t=1964s) (BU ENERGIZE NRT Symposium 2026, joint session with Joerg Werner; Kozinsky's talk starts at 32:44) |
| 5 | Dr. Zachary Ulissi | Meta FAIR (Fundamental AI Research), USA; Adjunct Professor, Carnegie Mellon University | [FAIR Chemistry](https://fair-chem.github.io/) (Open Catalyst Project, OMat24, UMA) | [Continued Progress Towards Generalizable Machine Learning Models in Computational Catalysis](https://www.youtube.com/watch?v=tngrMqLSQtI) ([1.3 Young Researchers' Workshop](#13-ictp-young-researchers-workshop-on-machine-learning-for-materials-smr-3701-trieste-913-may-2022), [#26](#yrw-26)) |
| 6 | Prof. Gábor Csányi | University of Cambridge, UK | Department of Engineering, University of Cambridge (MACE, GAP) | [Foundation Models for Materials and Molecules](https://www.youtube.com/watch?v=ZXT_ZZmvVUw) (GPMLFF 2026, University of Luxembourg, 13 Jul 2026; 58:32)<br>[Frontier AI for Scientific Discovery](https://www.youtube.com/watch?v=6AtKEbMy8iA) (San Francisco Tech Week 2025; 24:18) |
| 7 | Prof. Shyue Ping Ong | University of California, San Diego, USA | Materials Virtual Lab ([GitHub](https://github.com/materialsvirtuallab)) (MatGL, M3GNet, pymatgen) | [An "AlphaFold" for Materials Science (M3GNet)](https://www.youtube.com/watch?v=pmPFhQfTHsU) (MaterialsSquare Webinar, Feb 2023; 50:21)<br>[Universal Graph Deep Learning Models for Unconstrained Materials Design](https://www.youtube.com/watch?v=jnFAiAsaYCM) (Artificial Intelligence for Materials Design workshop, CICECO Aveiro, 2 May 2024; 48:33)<br>[Foundation Potentials for Massive Scale Materials Design](https://www.youtube.com/watch?v=6p53814yMXs) (Modeling Talks, Aug 2025; 1:03:23) |
| 8 | Prof. Gerbrand Ceder | University of California, Berkeley & Lawrence Berkeley National Laboratory, USA | [Ceder Group](https://ceder.berkeley.edu/) (Materials Project, CHGNet, autonomous labs) | [Large Synthesis Data Sets Extracted from the Scientific Literature with Natural Language Tools](https://www.youtube.com/watch?v=Fr-9g1Vunxc) (FAIR-DI Conference on a FAIR Data Infrastructure for Materials Genomics, Jun 2020; 29:52)<br>[Autonomous Laboratories and AI-Driven Materials Discovery](https://www.youtube.com/watch?v=gTZgbAgQkqc) (BIDMaP Seminar, UC Berkeley, 5 Feb 2026; 59:50) |
| 9 | Prof. Ralf Drautz | Ruhr-Universität Bochum, Germany | [ICAMS](https://www.icams.de/) (Atomic Cluster Expansion, ACE/GRACE) | [From electrons to the simulation of materials (DFT → ML potentials → simulation workflows)](https://www.youtube.com/watch?v=qv54YtaLWak) (IPAM workshop on Complex Scientific Workflows at Extreme Computational Scales, 3 May 2023; 56:22) |
| 10 | Prof. Olexandr Isayev | Carnegie Mellon University, USA | [Isayev Lab](https://olexandrisayev.com/) (ANI, AIMNet2) | [Artificial Intelligence (AI) Solutions for Computational & Organic Chemistry (ANI)](https://www.youtube.com/watch?v=QvYL4MaSMCo) (Open Force Field Initiative, Sep 2019; 1:05:44)<br>[SMLQC-2021 talk](https://www.youtube.com/watch?v=NwUWmTIe6Kk) (International Symposium on Machine Learning in Quantum Chemistry, 12 Nov 2021; 28:45)<br>[Accelerating Design of Organic Materials with Machine Learning and AI](https://www.youtube.com/watch?v=e5kMlaq6WxE) (HITS Colloquium, Heidelberg, 13 Jun 2023; 43:27) |
| 11 | Prof. Kamal Choudhary | Johns Hopkins University, USA (formerly NIST) | [JHU faculty page](https://engineering.jhu.edu/faculty/kamal-choudhary/) (JARVIS, ALIGNN, ALIGNN-FF) | [JARVIS-ML: Physics inspired AI for fast and accurate screening of materials](https://www.youtube.com/watch?v=ZNofVQOsXmI) (ML4MS 2019 Workshop, Aalto University, May 2019; 26:05)<br>[Deep Learning and Quantum Computation Methods for Improved Materials Design](https://www.youtube.com/watch?v=U8ro1SWkbek) (Materials Project Seminar, Oct 2021; 1:10:04) |
| 12 | Prof. Alexandre Tkatchenko | University of Luxembourg | Theoretical Chemical Physics group (sGDML, SchNet, SpookyNet, SO3krates) | [Towards a Unified Machine Learning Model of Molecular Chemical Space](https://www.youtube.com/watch?v=Xn7YO1iJsyw) (IPAM, Machine Learning for Physics and the Physics of Learning, 2019; 1:06:28)<br>[Machine Learning Quantum Chemical Space](https://www.youtube.com/watch?v=QAJWNHyAsdE) (ML4Science Seminar, Apr 2020; 1:04:35)<br>[Fully Quantum (Bio)Molecular Simulations: Dream or Reality?](https://www.youtube.com/watch?v=Jay_lyPNzZU) (Lennard-Jones Centre seminar, Cambridge, Feb 2023; 25:05) |
| 13 | Dr. Ekin Dogus Cubuk | Periodic Labs, USA (co-founder; formerly Google DeepMind) | Former head of materials science and chemistry research at Google DeepMind (GNoME) | [Scaling up material discovery via deep learning](https://www.youtube.com/watch?v=8LCuMZtnBlY) (Materials Project Seminar, 7 Dec 2022; 1:03:45; the GNoME work, published in [Nature 2023](https://doi.org/10.1038/s41586-023-06735-9)) |
| 14 | Dr. Brandon M. Wood | Meta FAIR (Fundamental AI Research), USA | [FAIR Chemistry](https://fair-chem.github.io/) (UMA, OMat24, Open Catalyst) | [UMA: A Family of Universal Models for Atoms](https://www.youtube.com/watch?v=5EsZrhLk0zg) (Valence Labs, Jul 2025; 57:48) |
| 15 | Prof. Roberto Car | Princeton University, USA | Co-developer of Deep Potential / [DeePMD-kit](https://github.com/deepmodeling/deepmd-kit) and DP-GEN ([DeepModeling](https://github.com/deepmodeling)) | [Machine Learning for Quantum Simulation](https://www.youtube.com/watch?v=6oMnR9arcx8) (Simons Foundation, Jun 2020; 31:53)<br>[Lecture 1: Deep Potential Method for Molecular Simulation](https://www.youtube.com/watch?v=7JuIC37dx3E) (DeepModeling workshop, Jul 2022; 38:01)<br>[DP-GEN: an optimal active learning protocol for constructing interatomic potentials](https://www.youtube.com/watch?v=kbwnL0u9Hng) (ICBS 2024, BIMSA; 45:04) |
| 16 | Prof. Weinan E | Peking University & AI for Science Institute, Beijing, China (also Princeton University) | Co-developer of Deep Potential / [DeePMD-kit](https://github.com/deepmodeling/deepmd-kit) ([DeepModeling](https://github.com/deepmodeling)) | [Machine learning based multi-scale modeling](https://www.youtube.com/watch?v=fDlG9HHopBU) (IPAM, UCLA, Nov 2019; 49:47)<br>[Machine Learning and Multi-scale Modeling](https://www.youtube.com/watch?v=UkX4NcrmRxs) (LLNL DDPS seminar, Apr 2022; 1:05:23) |

---

## 3. Budding stars of AI/ML

> **Note:** This list reflects my own selection of early-career researchers. A budding star appears here either with an individual lecture listed in this section, or because they gave a talk at one of the [workshops, schools or lecture series](#1-workshops-schools--lecture-series); in that case the talk stays listed there and is linked from here.

| # | Name | Affiliation | Lectures |
| - | ---- | ----------- | -------- |
| 1 | Ilyes Batatia | University of Cambridge, UK | [A Unified Understanding of Equivariant Interatomic Potentials](https://www.youtube.com/watch?v=nbzoeR4ejPI) ([1.3 Young Researchers' Workshop](#13-ictp-young-researchers-workshop-on-machine-learning-for-materials-smr-3701-trieste-913-may-2022), [#10](#yrw-10))<br>[MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields](https://www.youtube.com/watch?v=I9Y2le9e74A) (Learning on Graphs and Geometry reading group, Valence Labs, Oct 2022; 1:22:55)<br>[Foundation models for atomistic chemistry](https://www.youtube.com/watch?v=iggUbwB2Mc8) (Thomas Young Centre MMM Hub Software Spotlight: ML force fields, 23 Jul 2025; joint session with Venkat Kapil, full video 1:40:55)<br>[Tutorial: How to Train and Use MACE Interatomic Potentials (Part 1)](https://www.youtube.com/watch?v=j6vjEGBDCyo) (GPMLFF 2026, University of Luxembourg, 13 Jul 2026; 1:06:08)<br>[Tutorial: How to Train and Use MACE Interatomic Potentials (Part 2)](https://www.youtube.com/watch?v=MaX3nCzQy54) (GPMLFF 2026, University of Luxembourg, 13 Jul 2026; 50:40) |
| 2 | Venkat Kapil | University College London, UK | [Finite temperature first-principles modelling with machine learning interatomic potentials](https://www.youtube.com/watch?v=iggUbwB2Mc8) (Thomas Young Centre MMM Hub Software Spotlight: ML force fields, 23 Jul 2025; joint session with Ilyes Batatia, full video 1:40:55) |
| 3 | Cesare Malosso | SISSA, Italy | [Tutorial on DeePMD-kit for Accurate Machine-Trained Models](https://www.youtube.com/watch?v=Eiewy3gKVm0) (ICTP CMSP Atomistic Simulations Tutorial, Apr 2024; 1:21:45) |
| 4 | Daniel Schwalbe-Koda | Lawrence Livermore National Laboratory, USA | [Machine learning for interatomic potentials](https://www.youtube.com/watch?v=Mg79qEteShM) (4th IKZ–FAIRmat Winter School, Berlin, 23–25 Jan 2023; 1:27:06) |
| 5 | Yifan Li | — | [From Deep Potential to DeePMD-kit, to DeepModeling](https://www.youtube.com/watch?v=89m5JDgGfiw) ([1.1 Psi-k MLIP Workshop 2021](#11-psi-k-workshop-on-machine-learning-interatomic-potentials-mlip-1519-nov-2021), [#12](#psik-12))<br>[Hands-on session 6: Concurrent learning with DP-GEN](https://www.youtube.com/watch?v=fVXTZQx38gk) (Deep Modeling for Molecular Simulation workshop, CSI Princeton, 8 Jul 2022; 50:19) |
| 6 | *Atoms to Materials* (YouTube channel; presenter not named) | — | [ML Meets Molecular Dynamics: A Crash Course in ML Interatomic Potentials](https://www.youtube.com/watch?v=tWeBrPTrSDE) (Atoms to Materials channel, Jul 2025; 56:27) |