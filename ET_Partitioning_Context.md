# Research context: ground-based evapotranspiration partitioning

**Updated:** 2026-12-12  
**Purpose:** Reusable context for literature reviews, field experimental design, flux-processing code, and comparative ET partitioning research.  
**Companion files:** `ET_Partitioning_Ground_Based_Review.docx` and `ET_Partitioning_References.bib` (50 entries; BibTeX citation keys below).  
**Status:** Narrative synthesis and proposed research direction, not a formal systematic review or a validated implementation. Use original papers for exact equations, thresholds, parameterizations and methods. Bibliographic notes identify incomplete records.

## Research objective and system definition

Separate measured ecosystem evapotranspiration into transpiration (T) and non-transpirational evaporation (E); where relevant resolve soil evaporation (Es), open-water evaporation (Ew), interception (Ei), litter evaporation (El), and sublimation (S). ET = T + Es + Ew + Ei + El + S. Eddy covariance (EC) measures total turbulent water vapor exchange, not the individual components. Distinguish canopy/ground fluxes from physiological/physical fluxes. A wet canopy may evaporate intercepted water; understory plants may transpire; moss and algae can exchange carbon without stomatal transpiration. Negative net vapor exchange during dew or condensation is not a nonnegative E/T mixture.

## Core review papers

- `Kool2014`: Direct measurements, scaling, and independent E/T/ET closure. 20 of 52 studies attempted independent measurement of all three.
- `Anderson2017`: Vadose-zone measurement and partitioning review (online January 2018).
- `Stoy2019`: Ecosystem-scale physiological and micrometeorological challenges.
- `Rothfuss2021`: Stable isotope review and monitoring techniques.
- `Cochran2026`: Systematic EC-based review, 11 independent methods across 129 studies.
- `Nelson2020`: Three EC methods at 251 FLUXNET sites; high daily correlations but markedly different T/ET magnitudes. Agreement does not imply accuracy.
- `ZahnBouZeid2024`: Five high-frequency partitioning algorithms, five years (2019–2023), 47 NEON sites.

## Method registry and requirements

| Family / method | Required observations or drivers | Main constraint / failure mode | Citation keys |
|---|---|---|---|
| Weighing/paired lysimeters | Mass, rainfall/irrigation, drainage, runoff | Direct water balance; small spatial sample and boundary effects | Kool2014 |
| Microlysimeter | Repeated mass, known soil-core area | Local Es; disturbed capillary flow, roots excluded | Boast1982 |
| Soil or floating chamber | Vapor concentration, chamber volume/area or flow | Local Es/Ew; chamber microclimate and scaling | Kool2014 |
| Plant/canopy chamber | H2O, CO2, isolated soil | T and WUE; scaling and microclimate | Kool2014 |
| Leaf gas exchange/porometry | Leaf conductance, VPD, LAI, species | Leaf T/WUE; canopy scaling | Stoy2019 |
| Sap flow | Stem/sapwood flow, plant density, conducting area | T after storage and scaling; species calibration | Granier1985; Flo2019; Vandegehuchte2013; Poyatos2021 |
| Heat pulse/sensible heat balance | Thermal probes at shallow depths | Evaporation front and E; shallowest layer and contact | Heitman2008; Wang2021 |
| Soil moisture/root uptake | Soil moisture and potential profiles, hydraulic properties, groundwater, weather | Root uptake and boundary E are model dependent | HydrusIsotope2024 |
| Canopy interception balance | Precipitation, throughfall, stemflow, storage | Ei; wetness sensors alone do not quantify it | Kool2014 |
| Above/below canopy EC | Two EC systems, storage/advection, compatible footprints | Vertical source separation; understory T and canopy Ei | PaulLimoges2020 |
| Flux gradient / micro-Bowen | Multilevel humidity/temp, turbulence or Rn/G | Ground or layer flux; weak gradients, diffusivity | Anderson2017 |
| Inverse Lagrangian dispersion | Multilevel scalar profiles, turbulence and canopy structure | Source location; ill-conditioned inverse problem | Raupach1989 |
| FVS | Raw synchronized w, CO2, H2O; leaf WUE and meteorology | Scalar covariance/variance; WUE, similarity, convergence | ScanlonSahu2008; ScanlonKustas2010; Skaggs2018 |
| MREA | Raw w, CO2, H2O | Octant conditional events; source mixing | Thomas2008; Zahn2024 |
| CEC | Raw w, CO2, H2O | Conditional covariance; event representativeness | Zahn2022 |
| CECw | CEC inputs plus WUE | WUE uncertainty and conditional statistics | Zahn2024 |
| CEA | Raw w, CO2, H2O | Conditional accumulation, no prescribed WUE; source separability | Zahn2024 |
| uWUE | ET, GPP, VPD, calibration period | Upper-quantile reference assumes near-pure T | Zhou2014; Zhou2016 |
| Berkelhammer | ET, GPP, VPD | Lower ET envelope assumes minimal E | Berkelhammer2016 |
| TEA | ET, GPP, meteorology and dry reference periods | Random-forest WUE; training contamination/extrapolation | Nelson2018 |
| Scott–Biederman | Multiyear monthly ET/GPP | Intercept estimates E; seasonal consistency | Scott2017 |
| DEPART | Daily ET/GPP, wetting and evaporation drivers, vegetation | Bayesian daily E and weekly WUE; structural/prior uncertainty | Reich2024 |
| Li conductance | ET, GPP, VPD, energy balance, soil moisture | Conductance partition assumes compatible gradients | Li2019 |
| Optimal stomatal conductance | GPP, CO2, atmospheric demand and conductance model | Physiological inference, GPP uncertainty | PerezPriego2018 |
| Combined leaf/ecosystem WUE | ET/GPP, meteorology, physiological coefficients | C3/C4 and plant-specific parameters | Yu2022 |
| Nighttime ML | Nighttime ET, VPD, H, air temperature, u*, other drivers | Train E at night, predict daytime E; night T/extrapolation | Eichelmann2022; Stapleton2022 |
| Knowledge-guided ML | EC observations, prior partitioned components, wetness | Three components; dependent on training estimates | Ranjbar2026 |
| Stable isotopes | δE, δT, δET (2H, 18O), temperature/humidity | Mixing mass balance; endmember separation and non-steady state | Rothfuss2021 |
| Isotope variants | Craig–Gordon, chambers, Keeling/Miller–Tans, EC/gradient, labeling | Different ways to determine isotope endmembers or trace sources | Rothfuss2021 |
| Carbonyl sulfide | COS flux and soil COS exchange, conductance, VPD | Stomatal conductance constraint; internal conductance | Wehr2017 |
| Ground SIF | Canopy spectrometer, GPP/conductance model | Photosynthesis proxy, not direct T | Wu2022 |
| Shuttleworth–Wallace | Radiation partition, soil/canopy resistances, weather | Two-source resistance network | Shuttleworth1985 |
| TSEB | Soil/canopy temperatures, LAI, cover, Rn/G, wind, humidity | Source energy balances; radiation and sensible heat uncertainty | Norman1995; PyTSEB |
| Dual-source Penman–Monteith | Separate soil/water and plant conditions/resistances | Useful for standing water, account for heat storage | Burba1999 |
| Partitioned Priestley–Taylor/PT-JPL | Radiation, cover/LAI, humidity/temp/moisture | Empirical constraints on potential component fluxes | Fisher2008 |
| FAO-56 dual coefficient | Reference ET, basal crop coefficient, stress, wetting and soil balance | Crop-specific coefficients, residual E in Kcb | Allen1998 |
| Ritchie dry-down | Wetting, soil/radiation parameters | Energy-limited then transport-limited E | Ritchie1972 |
| LAI/cover proxy | LAI/cover, site calibration | Seasonal empirical fraction; ignores wetting/stress | Stoy2019 |
| HYDRUS/SWAP/crop/land-surface models | Soil hydraulics, vegetation, weather, boundary conditions | Model-dependent E and root uptake; non-unique calibration | HydrusIsotope2024 |
| Generalized proportionality | Long-term hydrological observations | Broad-scale model constraint, not field direct measurement | Hassan2026 |

## Useful equations (schematic; verify original implementations)

- Mass balance: E = ET − T. T/ET and E/ET are complementary for positive ET.
- uWUE = GPP * sqrt(VPD) / ET; T/ET = apparent_uWUE / potential_uWUE. Original apparent WUE uses regression over a target window; pointwise estimates are an extension. Consistent carbon, water, time and pressure units are mandatory.
- TEA: T = GPP / predicted transpiration-WUE. E = ET − T.
- Scott–Biederman: ET = a*GPP + b; b estimates E under regression assumptions.
- DEPART: ET_day = GPP_day * inverse_WUE_week + E_day.
- Isotopes: T/ET = (delta_ET − delta_E)/(delta_T − delta_E), provided two endmembers are sufficiently distinct and the two-source approximation is appropriate.
- Energy: soil Rn = H + LE + G; dry canopy Rn = H + LE, neglecting storage. Include water heat storage for wetlands.
- FAO-56: ETc = (Ks*Kcb + Ke)*ETo.
- Footprint-weighted local reference: sum(w_i*T_i)/sum(w_i), with time-matched weights and mapped measurement strata. Soil and canopy effective footprints may differ.
- Residual error: Var(E) = Var(ET) + Var(T) − 2*Cov(ET,T).
- Seasonal/annual T fraction = sum(T_i*dt_i) / sum(ET_i*dt_i), not mean(T_i/ET_i).

## Recommended network workflow (proposal, not yet executed)

1. Inventory data: raw 10–20 Hz u/v/w, sonic temperature, CO2 and H2O; processed NEE/GPP, LE/H, ET, Rn, G, meteorology, precipitation and irrigation, soil moisture, wetness, water depth, canopy height, LAI, phenology and site metadata. Verify sampling frequency and units for each station; do not assume all variables exist.
2. Standardize preprocessing and preserve raw data: time alignment, despiking, coordinate rotation, lag corrections, frequency-response assessment, stationarity, signal strength, u* and instrument flags. Separate calibration and evaluation periods.
3. Implement FVS, MREA, CEC, CECw and CEA first for raw data. In parallel run uWUE, TEA, Li conductance, Pérez-Priego and nighttime ML; DEPART daily and Scott–Biederman monthly where sufficiently long records exist. Test original methods before modifying them.
4. Use shared input and output conventions. Suggested outputs: `site_id`, `timestamp`, `interval_seconds`, `method`, `parameterization`, `ET_raw_mm`, `ET_corrected_mm`, `T_mm`, `E_mm`, `Es_mm`, `Ew_mm`, `Ei_mm`, `T_fraction`, `qc_flag`, `converged`, `physically_plausible`, `valid_input`, `uncertainty_low`, `uncertainty_high`, `source_version`. Optional component fields should be null, not zero, when not estimated. Record failure reason and unbounded estimates before any clipping.
5. Validate against independent observations. Stratify ground measurements by cover, plant species, wetness, row/interrow, open water, salinity, groundwater depth and treatment. Compare with time-varying flux footprints. Report method availability, common valid periods, bias, MAE, RMSE, slope, R², and seasonal integrated budgets. Separate correlation from agreement.
6. Test sensitivity to GPP partition method, WUE, frequency attenuation, closure adjustment, wet periods, canopy height, season, footprint composition and gap filling. Do not treat method spread alone as a full uncertainty interval.
7. Test physical expectations: dormant canopy T near zero; bare soil dominated by E; E increases after wetting in many conditions; harvest reduces T; dew creates negative net vapor flux. Avoid forced zero T for nighttime without independent support.

## Site-specific research direction

- **Irrigated crops:** uWUE, TEA, FVS/CEA, Li conductance, TSEB, FAO-56 and DEPART as appropriate. Validate with stem heat balance, microlysimeters, soil heat-pulse probes and thermal measurements. Explicitly track irrigation and canopy wetness.
- **Drylands:** DEPART and Scott–Biederman are valuable because they do not assume pure-T reference periods. Test CEA, Li conductance, TSEB and soil E observations through precipitation pulses.
- **Riparian/groundwater-dependent vegetation:** Sap flow, thermal measurements, HYDRUS and isotope endmembers can constrain groundwater-supported T, but source water origin is not identical to E/T partitioning.
- **Great Salt Lake wetlands/Phragmites:** Persistent E violates pure-T references; open-water E may have weak coupling to CO2 respiration. Evaluate nighttime-trained ML, CEA (experimental), modified dual-source energy balance and floating/soil chambers. Account for saline water activity, plant osmotic stress, water temperature and storage, litter, changing flood fraction, and potential nighttime transpiration. The Farmington Bay pilot report `Inkenbrandt2026` and moss-wetland comparison `MossWetland2026` provide local/contextual benchmarks. Removal can reduce T but increase underlying E; total water savings must compare total ET, not T alone.

## Software and data

- Fluxpart: https://github.com/usda-ars-ussl/fluxpart ; docs: https://fluxpart.readthedocs.io/en/latest/tutorial.html ; `Skaggs2018`.
- Five high-frequency methods: https://github.com/einaraz/PartitioningMethods ; archived code https://doi.org/10.5281/zenodo.13244979 ; `ZahnSoftware2024`.
- NEON partitioned dataset: https://doi.org/10.5281/zenodo.12191876 ; `ZahnData2024`.
- Nelson cross-site code: https://github.com/jnelson18/ecosystem-transpiration .
- DEPART: https://github.com/egreich/A-semi-mechanistic-model-for-partitioning-evapotranspiration .
- pyTSEB: https://github.com/hectornieto/pyTSEB .
- SAPFLUXNET: https://doi.org/10.5194/essd-13-2607-2021 .

## Outstanding tasks

- Verify all bibliography metadata, especially entries explicitly marked incomplete; use publisher metadata or DOI lookup before manuscript submission.
- Read primary method equations and source code, establish exact algorithm versions and a consistent QC strategy.
- Inventory station data and identify which methods are feasible without new sensors.
- Evaluate independent measurements and common time support before ranking algorithms.
- Develop wetland-specific methods and a documented uncertainty framework rather than accepting upland assumptions uncritically.
