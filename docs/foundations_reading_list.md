# Foundations of AI: Machine Learning and Deep Learning (Reading List)

[← Back to the main page (MLIP models)](../README.md) · [Hands-on: foundations →](../Hands-on/foundations.md) · [Hands-on: MLIPs →](../Hands-on/MLIPs.md) · [MLIP reviews →](mlip_reviews.md)

Papers behind the basics that the MLIP work builds on: the Python tools, classic machine learning and deep learning. Sections 1–3 go with the code in [Hands-on: foundations](../Hands-on/foundations.md).

## Part 1: Machine Learning

### 1. Python Tools for Scientific Computing

#### Array programming with NumPy

*   **Authors:** Harris et al.
*   **Year:** 2020
*   **DOI:** [10.1038/s41586-020-2649-2](https://doi.org/10.1038/s41586-020-2649-2)
*   **Why read it:** arrays, indexing, broadcasting and vectorization; the base of everything below

#### SciPy 1.0: fundamental algorithms for scientific computing in Python

*   **Authors:** Virtanen et al.
*   **Year:** 2020
*   **DOI:** [10.1038/s41592-019-0686-2](https://doi.org/10.1038/s41592-019-0686-2)
*   **Why read it:** overview of optimization, linear algebra, statistics and more; skim it

#### Data Structures for Statistical Computing in Python

*   **Author:** McKinney
*   **Year:** 2010
*   **DOI:** [10.25080/Majora-92bf1922-00a](https://doi.org/10.25080/Majora-92bf1922-00a)
*   **Why read it:** the pandas paper, for working with tables of data; mainly for citing

#### Matplotlib: A 2D Graphics Environment

*   **Author:** Hunter
*   **Year:** 2007
*   **DOI:** [10.1109/MCSE.2007.55](https://doi.org/10.1109/MCSE.2007.55)
*   **Why read it:** the plotting library; mainly for citing

#### seaborn: statistical data visualization

*   **Author:** Waskom
*   **Year:** 2021
*   **DOI:** [10.21105/joss.03021](https://doi.org/10.21105/joss.03021)
*   **Why read it:** statistical plots built on Matplotlib and pandas, such as heatmaps and pair plots; short

#### Plotly: Collaborative data science

*   **Author:** Plotly Technologies Inc.
*   **Year:** 2015
*   **Link:** [plotly.com/python](https://plotly.com/python/)
*   **Why read it:** interactive plots (used in the plotly notebook in `codes/sklearn_handson/`); there is no journal paper, so cite the software and use the documentation

### 2. Machine Learning Basics

#### A Few Useful Things to Know About Machine Learning

*   **Author:** Domingos
*   **Year:** 2012
*   **DOI:** [10.1145/2347736.2347755](https://doi.org/10.1145/2347736.2347755)
*   **Why read it:** short and practical; overfitting, features and common mistakes

#### Scikit-learn: Machine Learning in Python

*   **Authors:** Pedregosa et al.
*   **Year:** 2011
*   **arXiv:** [1201.0490](https://arxiv.org/abs/1201.0490)
*   **Why read it:** the standard library for classic machine learning; short

### 3. Classic Machine Learning Algorithms

#### Regression Shrinkage and Selection via the Lasso

*   **Author:** Tibshirani
*   **Year:** 1996
*   **DOI:** [10.1111/j.2517-6161.1996.tb02080.x](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x)
*   **Why read it:** LASSO (L1), used for feature selection

#### Support-Vector Networks

*   **Authors:** Cortes, Vapnik
*   **Year:** 1995
*   **DOI:** [10.1007/BF00994018](https://doi.org/10.1007/BF00994018)
*   **Why read it:** the SVM paper; mathematical, so learn the basic idea first

#### Random Forests

*   **Author:** Breiman
*   **Year:** 2001
*   **DOI:** [10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
*   **Why read it:** a strong first model for small materials datasets; feature importance

#### XGBoost: A Scalable Tree Boosting System

*   **Authors:** Chen, Guestrin
*   **Year:** 2016
*   **arXiv:** [1603.02754](https://arxiv.org/abs/1603.02754)
*   **Why read it:** boosted trees; often very strong on tabular data

## Part 2: Deep Learning

### 4. Neural Network Basics

#### Deep learning

*   **Authors:** LeCun, Bengio, Hinton
*   **Year:** 2015
*   **DOI:** [10.1038/nature14539](https://doi.org/10.1038/nature14539)
*   **Why read it:** a short overview of the field, including CNNs and RNNs

#### Learning representations by back-propagating errors

*   **Authors:** Rumelhart, Hinton, Williams
*   **Year:** 1986
*   **DOI:** [10.1038/323533a0](https://doi.org/10.1038/323533a0)
*   **Why read it:** backpropagation, the way neural networks are trained

#### Adam: A Method for Stochastic Optimization

*   **Authors:** Kingma, Ba
*   **Year:** 2014
*   **arXiv:** [1412.6980](https://arxiv.org/abs/1412.6980)
*   **Why read it:** a very widely used optimizer

#### PyTorch: An Imperative Style, High-Performance Deep Learning Library

*   **Authors:** Paszke et al.
*   **Year:** 2019
*   **arXiv:** [1912.01703](https://arxiv.org/abs/1912.01703)
*   **Why read it:** the library behind most modern MLIP codes (MACE, NequIP, SevenNet and others); do the official tutorials as well

### 5. Convolutional Neural Networks (CNN)

#### A guide to convolution arithmetic for deep learning

*   **Authors:** Dumoulin, Visin
*   **Year:** 2016
*   **arXiv:** [1603.07285](https://arxiv.org/abs/1603.07285)
*   **Why read it:** a tutorial with pictures of filters, strides, padding and pooling; start here

#### Gradient-Based Learning Applied to Document Recognition

*   **Authors:** LeCun, Bottou, Bengio, Haffner
*   **Year:** 1998
*   **DOI:** [10.1109/5.726791](https://doi.org/10.1109/5.726791)
*   **Why read it:** the classic CNN paper (LeNet); long, so focus on the convolutional network sections

#### ImageNet Classification with Deep Convolutional Neural Networks

*   **Authors:** Krizhevsky, Sutskever, Hinton
*   **Year:** 2012 (NeurIPS); republished 2017 in Communications of the ACM
*   **DOI:** [10.1145/3065386](https://doi.org/10.1145/3065386) (2017 version)
*   **Why read it:** AlexNet, which made deep CNNs popular

#### Deep Residual Learning for Image Recognition

*   **Authors:** He, Zhang, Ren, Sun
*   **Year:** 2015
*   **arXiv:** [1512.03385](https://arxiv.org/abs/1512.03385)
*   **Why read it:** ResNet; skip connections, an idea also used in transformers

### 6. Recurrent Neural Networks (RNN)

#### Finding Structure in Time

*   **Authors:** Elman
*   **Year:** 1990
*   **DOI:** [10.1207/s15516709cog1402\_1](https://doi.org/10.1207/s15516709cog1402_1)
*   **Why read it:** the classic simple RNN, with hidden state as memory

### 7. LSTM

#### Long Short-Term Memory

*   **Authors:** Hochreiter, Schmidhuber
*   **Year:** 1997
*   **DOI:** [10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735)
*   **Why read it:** the original LSTM; hard to read, and the forget gate was added later

### 8. GRU

#### Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation

*   **Authors:** Cho et al.
*   **Year:** 2014
*   **arXiv:** [1406.1078](https://arxiv.org/abs/1406.1078)
*   **Why read it:** introduced the GRU

#### Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling

*   **Authors:** Chung, Gulcehre, Cho, Bengio
*   **Year:** 2014
*   **arXiv:** [1412.3555](https://arxiv.org/abs/1412.3555)
*   **Why read it:** compares simple RNN, LSTM and GRU with clear equations for each

### 9. Transformer

#### Attention Is All You Need

*   **Authors:** Vaswani et al.
*   **Year:** 2017
*   **arXiv:** [1706.03762](https://arxiv.org/abs/1706.03762)
*   **Why read it:** the original transformer; read before the MoE papers below

### 10. Mixture of Experts (MoE)

#### Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity

*   **Authors:** Fedus, Zoph, Shazeer
*   **Year:** 2021
*   **arXiv:** [2101.03961](https://arxiv.org/abs/2101.03961)
*   **Why read it:** MoE in transformers, with simpler routing

#### Mixtral of Experts

*   **Authors:** Jiang et al.
*   **Year:** 2024
*   **arXiv:** [2401.04088](https://arxiv.org/abs/2401.04088)
*   **Why read it:** a short, modern example

### 11. Diffusion Models

#### Deep Unsupervised Learning using Nonequilibrium Thermodynamics

*   **Authors:** Sohl-Dickstein, Weiss, Maheswaranathan, Ganguli
*   **Year:** 2015
*   **arXiv:** [1503.03585](https://arxiv.org/abs/1503.03585)
*   **Why read it:** the original diffusion paper

#### Denoising Diffusion Probabilistic Models

*   **Authors:** Ho, Jain, Abbeel
*   **Year:** 2020
*   **arXiv:** [2006.11239](https://arxiv.org/abs/2006.11239)
*   **Why read it:** made diffusion practical

#### Score-Based Generative Modeling through Stochastic Differential Equations

*   **Authors:** Song, Sohl-Dickstein, Kingma, Kumar, Ermon, Poole
*   **Year:** 2020 on arXiv; ICLR 2021
*   **arXiv:** [2011.13456](https://arxiv.org/abs/2011.13456)
*   **Why read it:** the unifying theory, more mathematical

### 12. Flow Matching

#### Flow Matching for Generative Modeling

*   **Authors:** Lipman, Chen, Ben-Hamu, Nickel, Le
*   **Year:** 2022
*   **arXiv:** [2210.02747](https://arxiv.org/abs/2210.02747)
*   **Why read it:** the main paper

#### Flow Matching Guide and Code

*   **Authors:** Lipman et al.
*   **Year:** 2024
*   **arXiv:** [2412.06264](https://arxiv.org/abs/2412.06264)
*   **Why read it:** a tutorial, easier than the original

### 13. Graph Neural Networks (bridge to MLIPs)

#### Neural Message Passing for Quantum Chemistry

*   **Authors:** Gilmer, Schoenholz, Riley, Vinyals, Dahl
*   **Year:** 2017
*   **arXiv:** [1704.01212](https://arxiv.org/abs/1704.01212)
*   **Why read it:** the message-passing framework that MACE, NequIP and other graph-based MLIPs build on; read this before the [MLIP models](../README.md)
