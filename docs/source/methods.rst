.. _fluxpart-methods:

=========================================
Micrometeorological Partitioning Methods
=========================================

In addition to the original Flux-Variance Similarity (FVS) algorithm
([SS08]_, [SAAS+18]_), ``fluxpart`` implements two families of
micrometeorological eddy covariance (EC) partitioning methods:

1. **High-frequency turbulence methods** (10–20 Hz raw time series of
   :math:`w`, :math:`q`, :math:`c`, :math:`T`, :math:`P`):
   ``FVS``, ``MREA``, ``CEC``, ``CECw``, and ``CEA``.
2. **Processed-flux methods** (half-hourly, daily, or monthly EC flux and
   meteorology tables such as AmeriFlux, FLUXNET, EddyPro, or EasyFlux
   outputs): ``uWUE``, ``Scott-Biederman``, and ``TEA``.

Method Overview
===============

.. list-table:: Summary of eddy covariance partitioning methods in ``fluxpart``
   :header-rows: 1
   :widths: 15 16 12 32 25

   * - Method
     - Data level
     - WUE needed?
     - Core inputs
     - Primary reference
   * - ``fvs``
     - 10–20 Hz raw
     - Yes
     - :math:`w, q, c, T, P` + leaf WUE
     - [SS08]_, [SK10]_, [SAAS+18]_
   * - ``mrea``
     - 10–20 Hz raw
     - No
     - :math:`w, q, c` (optional deadband)
     - [TBM08]_, [ZBB24]_
   * - ``cec``
     - 10–20 Hz raw
     - No
     - :math:`w, q, c` (updraft octants)
     - [ZBG22]_, [ZBB24]_
   * - ``cecw``
     - 10–20 Hz raw
     - Yes
     - :math:`w, q, c` + leaf WUE
     - [ZBB24]_
   * - ``cea``
     - 10–20 Hz raw
     - No
     - :math:`w, q, c` (updrafts & downdrafts)
     - [ZBB24]_
   * - ``uwue``
     - 30-min / daily
     - No
     - ``ET`` (or ``LE``), ``GPP``, ``VPD``
     - [ZYH14]_, [ZYH16]_
   * - ``scott_biederman``
     - Monthly (multi-year)
     - No
     - ``ET`` (or ``LE``), ``GPP``
     - [SB17]_
   * - ``tea``
     - 30-min / daily
     - No
     - ``ET``, ``GPP``, ``P`` (or dry mask), met drivers
     - [NCJ18]_


High-Frequency Methods (10–20 Hz)
=================================

All high-frequency methods share ``fluxpart``'s preprocessing pipeline
(format readers, unit conversion, WPL density/external fluctuation
correction, friction velocity and vapor pressure deficit checks) and sign
conventions:

* Water vapor flux :math:`F_q = \overline{w'q'} > 0` (upward ET), with
  transpiration :math:`F_{q_t} > 0` and evaporation :math:`F_{q_e} > 0`.
* Carbon dioxide flux :math:`F_c = \overline{w'c'}`, with photosynthetic
  uptake :math:`F_{c_p} < 0` and respiration :math:`F_{c_r} > 0`.
* Leaf-level water use efficiency :math:`\mathrm{WUE} = F_{c_p} / F_{q_t} < 0`
  (kg :math:`\mathrm{CO_2}` / kg :math:`\mathrm{H_2O}`).

Conditional Eddy Covariance (CEC)
---------------------------------

CEC ([ZBG22]_, [ZBB24]_) isolates updraft turbulent structures carrying soil
signatures (:math:`I_s`: :math:`w' > 0, q' > 0, c' > 0`) versus canopy
signatures (:math:`I_c`: :math:`w' > 0, q' > 0, c' < 0`):

.. math::

   F_{q_e,\mathrm{raw}} = \frac{1}{N} \sum I_s\, w' q', \qquad
   F_{q_t,\mathrm{raw}} = \frac{1}{N} \sum I_c\, w' q'

.. math::

   r_{ET} = \frac{F_{q_e,\mathrm{raw}}}{F_{q_t,\mathrm{raw}}}, \qquad
   F_{q_t} = \frac{F_q}{1 + r_{ET}}, \qquad
   F_{q_e} = F_q - F_{q_t}

Analogous conditional covariances with :math:`c'` yield :math:`r_{RP}` and
partition :math:`F_c` into :math:`F_{c_p}` and :math:`F_{c_r}`. Each sector
must contain at least ``min_frac`` (default ``0.02``) of the interval samples
and at least ``min_count`` (default ``10``) points.

Conditional Eddy Accumulation (CEA)
-----------------------------------

CEA ([ZBB24]_) extends CEC to include **both updrafts and downdrafts**
without requiring a prescribed WUE:

* Soil-like events: :math:`(w'>0, q'>0, c'>0)` or :math:`(w'<0, q'<0, c'<0)`.
* Canopy-like events: :math:`(w'>0, q'>0, c'<0)` or :math:`(w'<0, q'<0, c'>0)`.

Including downdraft sweeps roughly doubles the conditional sample size,
improving data availability relative to updraft-only methods when one
component (e.g., soil evaporation under a dense canopy) is small.

WUE-Constrained CEC (CECw)
--------------------------

CECw ([ZBB24]_) couples the CEC flux-ratio ratio :math:`k = r_{RP} / r_{ET}`
with leaf-level :math:`\mathrm{WUE}`:

.. math::

   F_{q_t} = \frac{F_c / \mathrm{WUE} - k\, F_q}{1 - k}, \qquad
   F_{q_e} = F_q - F_{q_t}, \qquad
   F_{c_p} = \mathrm{WUE}\cdot F_{q_t}, \qquad
   F_{c_r} = F_c - F_{c_p}

Modified Relaxed Eddy Accumulation (MREA)
-----------------------------------------

MREA ([TBM08]_, [ZBB24]_) computes interval-specific REA proportionality
factors :math:`\beta_q` and :math:`\beta_c` (with optional hyperbolic
velocity deadband ``deadband`` :math:`H`, default ``0.0``) and evaluates
conditional updraft scalar fluctuations in the soil and canopy octants.

High-Frequency Example
----------------------

Run all five high-frequency methods on the same tower files in a single pass:

.. code-block:: python

   import fluxpart as fp

   wue_opts = {
       "meas_ht": 7.11,
       "canopy_ht": 4.42,
       "ppath": "C3",
       "ci_mod": "const_ppm",
       "diff_ratio": 1 / 0.7,
   }

   res = fp.partition(
       "path/to/TOA5_*.dat",
       method=["fvs", "mrea", "cec", "cecw", "cea"],
       hfd_format="ec-TOA5",
       wue_options=wue_opts,
       site_id="MY_SITE",
   )
   print(res.summary())


Processed-Flux Methods (Half-Hourly / Daily / Monthly)
======================================================

Processed-flux functions accept either a :class:`pandas.DataFrame` or a path
to a CSV file and automatically recognize common AmeriFlux, FLUXNET, EddyPro,
and EasyFlux column names (which can always be overridden explicitly via
``et_col``, ``le_col``, ``gpp_col``, ``vpd_col``, ``precip_col``, ``ta_col``,
``rg_col``, and ``time_col``):

* **ET / LE**: ``ET_mm``, ``ET``, or derived from ``LE_F_MDS`` / ``LE_CORR``
  / ``LE`` using temperature-dependent latent heat of vaporization.
* **GPP**: ``GPP``, ``GPP_NT_VUT_REF``, ``GPP_DT_VUT_REF``, ``GPP_NT_VUT_MEAN``.
* **VPD**: ``VPD_kPa``, ``VPD_F``, ``VPD_F_MDS``, ``VPD`` (pass
  ``vpd_unit="kPa"``, ``"hPa"``, or ``"Pa"``).
* **Precipitation**: ``P_mm``, ``P_F``, ``P``, ``PRECIP``.
* **Meteorology**: ``TA_F``/``TA``, ``SW_IN_F``/``SW_IN``/``Rg``, ``RH``,
  ``WS``, ``G``.

Underlying Water Use Efficiency (uWUE)
--------------------------------------

The uWUE method ([ZYH14]_, [ZYH16]_) estimates potential underlying water
use efficiency :math:`\mathrm{uWUE}_p` via 95th-percentile quantile
regression through the origin of :math:`\mathrm{GPP}\sqrt{\mathrm{VPD}}`
against :math:`\mathrm{ET}`, and apparent :math:`\mathrm{uWUE}_a` either
over a moving/grouped window (``mode="window"``, e.g. ``window="8D"``) or
pointwise (``mode="pointwise"``):

.. math::

   \frac{T}{\mathrm{ET}} = \frac{\mathrm{uWUE}_a}{\mathrm{uWUE}_p}, \qquad
   T = \frac{T}{\mathrm{ET}}\cdot \mathrm{ET}, \qquad
   E = \mathrm{ET} - T

Scott–Biederman Monthly Regression
----------------------------------

For multi-year records, :func:`~fluxpart.ec_methods.scott_biederman_partition`
([SB17]_) aggregates sub-monthly data to monthly totals (when
``aggregate_monthly=True``) and fits linear regressions across years for each
calendar month (``group_by="month"``) or pooled (``group_by="all"``):

.. math::

   \mathrm{ET} = m \cdot \mathrm{GPP} + E'

The intercept :math:`E'` estimates baseline monthly evaporation (at
:math:`\mathrm{GPP} = 0`), yielding :math:`T = \mathrm{ET} - E'` (or
:math:`T = m \cdot \mathrm{GPP}` when ``mode="slope"``).

Transpiration Estimation Algorithm (TEA)
----------------------------------------

TEA ([NCJ18]_) identifies dry-surface growing-season periods using the
Conservative Surface Wetness Index (CSWI) shallow bucket model
(:func:`~fluxpart.ec_methods.compute_cswi`, default threshold
``CSWI < -0.5 mm``) or a user-supplied ``dry_mask``. A Quantile Random Forest
regressor (requiring ``scikit-learn``: ``pip install fluxpart[ml]``) is
trained on dry-period :math:`\mathrm{WUE} = \mathrm{GPP} / \mathrm{ET}` and
applied to the full record, taking the 75th percentile of tree predictions
(:math:`\mathrm{WUE}_{T,75}`) to account for residual background evaporation:

.. math::

   T = \frac{\mathrm{GPP}}{\mathrm{WUE}_{T,75}}, \qquad E = \mathrm{ET} - T

Processed-Flux Example
----------------------

.. code-block:: python

   import fluxpart as fp

   ec_res = fp.partition(
       "path/to/ameriflux_hh.csv",
       method=["uwue", "tea"],
       vpd_unit="hPa",
       site_id="MY_SITE",
   )
   sb_res = fp.scott_biederman_partition(
       "path/to/multiyear_daily.csv",
       site_id="MY_SITE",
   )

   # Combine results across families into one comparison table
   all_res = fp.combine_results([ec_res, sb_res])
   print(all_res.seasonal_t_fraction())
   all_res.save_csv("et_comparison.csv")


Standardized Comparison Output Schema
=====================================

All new methods return a :class:`~fluxpart.schema.PartitionResult` whose
``.df`` attribute follows ``STANDARD_COLUMNS`` (and legacy
:class:`~fluxpart.fluxpart.FluxpartResult` objects export to the exact same
format via ``fvs_res.to_standard_df()``):

* **Metadata**: ``site_id``, ``timestamp``, ``interval_seconds``, ``method``,
  ``parameterization``, ``source_version``.
* **Fluxes (mm per interval)**: ``ET_raw_mm``, ``ET_corrected_mm``, ``T_mm``,
  ``E_mm``, and optional sub-components ``Es_mm``, ``Ew_mm``, ``Ei_mm`` (left
  as ``NaN`` when not explicitly estimated).
* **Fractions & QC**: ``T_fraction_raw`` (unbounded estimate prior to any
  clipping), ``T_fraction`` (clipped to ``[0, 1]``), ``valid_input``,
  ``converged``, ``physically_plausible``, ``qc_flag`` (``0`` = plausible,
  ``1`` = converged but out of bounds, ``2`` = failed/filtered), and
  ``failure_reason``.
* **Uncertainty**: ``uncertainty_low``, ``uncertainty_high`` (populated where
  available, e.g., TEA tree-ensemble quantiles).

.. note::

   :meth:`PartitionResult.seasonal_t_fraction() <fluxpart.schema.PartitionResult.seasonal_t_fraction>`
   computes the flux-weighted integrated transpiration fraction
   :math:`\sum T_i / \sum \mathrm{ET}_i` rather than the unweighted mean of
   instantaneous :math:`T_i / \mathrm{ET}_i` ratios.
