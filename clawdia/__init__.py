"""Analyse gravitational-wave signals with sparse dictionaries.

CLAWDIA (Comprehensive Library for the Analysis of Waves via Dictionary-based
Algorithms) is an open-source Python framework for applying sparse dictionary
learning (SDL) to gravitational-wave (GW) data analysis.

The framework systematises previously isolated SDL workflows into a unified,
modular environment with a consistent, NumPy-style API. The current release
focuses on time-domain denoising and classification under realistic detector
noise. The SPAMS-based dictionary provides LASSO-regularised reconstruction
through sliding windows, margin constraints, iterative residual subtraction,
and reference-guided optimisation. The Low-Rank Shared Dictionary Learning
(LRSDL) model classifies fixed-length GW signal windows. The dictionary classes
support training and can be used independently or combined in custom workflows.
A lightweight example pipeline chains together sparse denoising, normalisation,
and LRSDL classification for data with a low signal-to-noise ratio.

CLAWDIA aims to be a general-purpose, community-driven library for sparse
modelling in GW data analysis. It seeks to capture GW morphology in robust,
physically interpretable representations, even when training data are scarce
or classes are imbalanced.

Planned extensions include additional SDL-based classifiers, patch-based models
for variable-length signals, and physics-informed dictionaries. Further plans
include support for adaptive and multi-detector setups, new training schemes
and optimisation tools, and applications to detection, parameter estimation,
and regression. A longer-term goal is to implement numerical solvers for
sparse coding and dictionary learning directly in CLAWDIA so they can be
configured and optimised for GW data analysis.

CLAWDIA was developed as part of the PhD thesis [1]_. Please cite the framework
paper [2]_ when using the software in academic work. The paper presents
examples using real and simulated GW data.

References
----------
.. [1] M. Llorens-Monteagudo, 2025, "Gravitational-wave signal denoising,
       reconstruction and classification via Sparse Dictionary Learning", PhD
       thesis, Universitat de València, Spain.
       https://hdl.handle.net/10550/110046
.. [2] M. Llorens-Monteagudo, A. Torres-Forné, and J. A. Font, 2026,
       "CLAWDIA: a dictionary learning framework for gravitational-wave data
       analysis", Machine Learning: Science and Technology 7(4), 045014.
       https://doi.org/10.1088/2632-2153/ae7e3a
"""

from . import dictionaries, estimators, lib, pipeline

__all__ = ["dictionaries", "estimators", "lib", "pipeline"]
__version__ = "0.6.0.dev0"
