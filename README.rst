========
Fluxpart
========

----------------------------------------------------------------------
Python 3 module for partitioning water vapor and carbon dioxide fluxes
----------------------------------------------------------------------

The `eddy covariance technique`__ is commonly used to measure gas fluxes
over agricultural fields. Greater insight into the functioning of
agroecosystems is possible if the measured gas fluxes can be separated
into their constitutive components: the water vapor flux into
transpiration and direct evaporation components, and the carbon dioxide
flux into photosynthesis and respiration components.

.. _ecwiki: https://en.wikipedia.org/wiki/Eddy_covariance

__ ecwiki_


Links
=====

* Documentation: https://fluxpart.readthedocs.io
* Sources: https://github.com/usda-ars-ussl/fluxpart


Features
========

* High-frequency (10--20 Hz) eddy covariance flux partitioning methods:

  * **FVS** (Flux-Variance Similarity; Scanlon and Sahu, 2008; Skaggs et al., 2018)
  * **MREA** (Modified Relaxed Eddy Accumulation; Thomas et al., 2008; Zahn et al., 2024)
  * **CEC** (Conditional Eddy Covariance; Zahn et al., 2022)
  * **CECw** (WUE-constrained CEC; Zahn et al., 2024)
  * **CEA** (Conditional Eddy Accumulation; Zahn et al., 2024)

* Processed-flux (half-hourly, daily, and monthly) eddy covariance partitioning
  methods:

  * **uWUE** (Underlying Water Use Efficiency; Zhou et al., 2014, 2016)
  * **Scott--Biederman** (multi-year monthly ET vs. GPP regression; Scott and Biederman, 2017)
  * **TEA** (Transpiration Estimation Algorithm; Nelson et al., 2018)

* Unified ``fluxpart.partition()`` dispatcher and standardized comparison
  output schema (``PartitionResult``, ``combine_results``, and
  ``FluxpartResult.to_standard_df()``) for cross-method evaluation.

* Includes capabilities for applying basic QA/QC to high-frequency eddy
  covariance data, for correcting high frequency data for external
  fluctuations associated with air temperature and vapor density, and
  for estimating leaf-level water use efficiency.


Install
=======

::

    pip install fluxpart

To include ``scikit-learn`` for the TEA random-forest method::

    pip install "fluxpart[ml]"


License
=======

* U.S.: `Public Domain <https://www.usa.gov/publicdomain/label/1.0>`_
* International: `CC0 <https://creativecommons.org/publicdomain/zero/1.0>`_


How to Cite
===========

T. H. Skaggs, R. G. Anderson, J. G. Alfieri, T. M. Scanlon,
W. P. Kustas (2018). Fluxpart: Open source software for partitioning carbon
dioxide and water vapor fluxes. Agricultural and Forest Meteorology
253--254:218--224,
doi:`10.1016/j.agrformet.2018.02.019 <https://doi.org/10.1016/j.agrformet.2018.02.019>`_.

