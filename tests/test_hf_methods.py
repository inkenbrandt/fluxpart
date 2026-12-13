import os

import numpy as np
import numpy.testing as npt
import pytest

from fluxpart import (
    STANDARD_COLUMNS,
    cea_partition,
    cea_partition_series,
    cec_partition,
    cec_partition_series,
    cecw_partition,
    cecw_partition_series,
    fvs_partition,
    hf_partition,
    mrea_partition,
    mrea_partition_series,
    partition,
)

TESTDIR = os.path.dirname(os.path.realpath(__file__))
SAMPLE_TOA5 = os.path.join(
    TESTDIR, "data", "TOA5_6843.ts_Above_2012_06_07_1300.dat"
)


def _synthetic_turbulence(n=10000, seed=7):
    """Create synthetic high-frequency w, q, c with clear soil + canopy eddies."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.5, size=n)

    # Independent canopy (transpiration + photosynthesis) and soil (evap + resp)
    is_canopy_eddy = rng.random(n) < 0.65
    q = np.empty(n)
    c = np.empty(n)

    # Canopy eddies: positive w'q' and negative w'c'
    q[is_canopy_eddy] = 2e-4 * w[is_canopy_eddy] + rng.normal(0, 3e-5, is_canopy_eddy.sum())
    c[is_canopy_eddy] = -1.6e-6 * w[is_canopy_eddy] + rng.normal(0, 2e-7, is_canopy_eddy.sum())

    # Soil eddies: positive w'q' and positive w'c'
    n_soil = (~is_canopy_eddy).sum()
    q[~is_canopy_eddy] = 1.5e-4 * w[~is_canopy_eddy] + rng.normal(0, 3e-5, n_soil)
    c[~is_canopy_eddy] = 0.8e-6 * w[~is_canopy_eddy] + rng.normal(0, 2e-7, n_soil)

    # Add realistic background means
    q = q + 0.012
    c = c + 7.2e-4
    return w, q, c


def test_cec_and_cea_closure_and_signs():
    w, q, c = _synthetic_turbulence()
    cec_f, cec_s = cec_partition_series(w, q, c)
    cea_f, cea_s = cea_partition_series(w, q, c)

    assert cec_s.valid_partition
    assert cea_s.valid_partition

    # Exact mass conservation
    npt.assert_allclose(cec_f.Fqt + cec_f.Fqe, cec_f.Fq)
    npt.assert_allclose(cec_f.Fcp + cec_f.Fcr, cec_f.Fc)
    npt.assert_allclose(cea_f.Fqt + cea_f.Fqe, cea_f.Fq)
    npt.assert_allclose(cea_f.Fcp + cea_f.Fcr, cea_f.Fc)

    # CEA uses both updrafts and downdrafts, so sector fractions exceed CEC's
    assert cea_s.frac_canopy > cec_s.frac_canopy
    assert cea_s.frac_soil > cec_s.frac_soil
    assert 0.5 < (cea_f.Fqt / cea_f.Fq) < 0.85


def test_cecw_enforces_wue_and_closure():
    w, q, c = _synthetic_turbulence()
    wue = -0.008  # kg CO2 / kg H2O
    cecw_f, cecw_s = cecw_partition_series(w, q, c, wue=wue)

    assert cecw_s.valid_partition
    npt.assert_allclose(cecw_f.Fqt + cecw_f.Fqe, cecw_f.Fq)
    npt.assert_allclose(cecw_f.Fcp + cecw_f.Fcr, cecw_f.Fc)
    npt.assert_allclose(cecw_f.Fcp / cecw_f.Fqt, wue)

    # Invalid WUE (>= 0) is rejected cleanly
    _, bad_soln = cecw_partition_series(w, q, c, wue=0.005)
    assert not bad_soln.valid_partition


def test_mrea_closure_and_deadband():
    w, q, c = _synthetic_turbulence()
    f0, s0 = mrea_partition_series(w, q, c, deadband=0.0)
    f1, s1 = mrea_partition_series(w, q, c, deadband=0.2)

    assert s0.valid_partition
    assert s1.valid_partition
    npt.assert_allclose(f0.Fqt + f0.Fqe, f0.Fq)
    npt.assert_allclose(f0.Fcp + f0.Fcr, f0.Fc)
    assert np.isfinite(s0.beta_q) and np.isfinite(s0.beta_c)
    assert 0.4 < (f0.Fqt / f0.Fq) < 0.9


def test_hf_edge_cases():
    rng = np.random.default_rng(1)
    w = rng.normal(0, 0.5, 500)
    q = -1e-4 * w + 0.01  # negative Fq (dew/condensation)
    c = 1e-6 * w + 7e-4
    for fn in (cec_partition_series, cea_partition_series, mrea_partition_series):
        _, soln = fn(w, q, c)
        assert not soln.valid_partition


def test_hf_partition_all_five_methods_on_tower_file():
    wue_opts = {
        "meas_ht": 7.11,
        "canopy_ht": 4.42,
        "ppath": "C3",
        "ci_mod": "const_ppm",
        "diff_ratio": 1 / 0.7,
    }
    res = hf_partition(
        SAMPLE_TOA5,
        method=["fvs", "mrea", "cec", "cecw", "cea"],
        hfd_format="ec-TOA5",
        wue_options=wue_opts,
        part_options={"min_frac": 0.01},
        site_id="TEST_SITE",
    )
    df = res.to_standard_df()
    assert list(df.columns) == STANDARD_COLUMNS
    assert set(df["method"]) == {"FVS", "MREA", "CEC", "CECW", "CEA"}
    assert (df["site_id"] == "TEST_SITE").all()
    assert df["converged"].all()
    assert df["physically_plausible"].all()

    # With default min_frac=0.02 on this ~97% T/ET file, FVS & CEA converge
    # while updraft-only methods record a clear failure_reason
    res_default = hf_partition(
        SAMPLE_TOA5,
        method=["fvs", "cec", "cea"],
        hfd_format="ec-TOA5",
        wue_options=wue_opts,
    )
    by_m = res_default.df.set_index("method")
    assert bool(by_m.loc["FVS", "physically_plausible"])
    assert bool(by_m.loc["CEA", "physically_plausible"])
    assert not bool(by_m.loc["CEC", "converged"])
    assert "Insufficient soil-sector" in by_m.loc["CEC", "failure_reason"]

    # Summary and integrated T/ET work cleanly
    summ = res.summary()
    assert len(summ) == 5
    t_fracs = res.seasonal_t_fraction()
    assert ((t_fracs > 0) & (t_fracs <= 1)).all()

    # Legacy fvs_partition.to_standard_df() matches schema
    legacy = fvs_partition(
        SAMPLE_TOA5, wue_options=wue_opts, hfd_format="ec-TOA5", stdout=False
    )
    std_legacy = legacy.to_standard_df(site_id="TEST_SITE")
    assert list(std_legacy.columns) == STANDARD_COLUMNS
    assert std_legacy["method"].iloc[0] == "FVS"
    assert bool(std_legacy["physically_plausible"].iloc[0])

    # Unified partition() dispatcher routes HF methods
    res_cea = partition(SAMPLE_TOA5, method="cea", hfd_format="ec-TOA5")
    assert res_cea.df["method"].iloc[0] == "CEA"


def test_hf_series_adjust_fluxes_false_and_nan_handling():
    w, q, c = _synthetic_turbulence(n=6000, seed=11)
    # Inject NaNs; methods should drop non-finite samples cleanly
    w[10:20] = np.nan
    q[50:55] = np.nan

    for fn in (cec_partition_series, cea_partition_series, mrea_partition_series):
        f_raw, s_raw = fn(w, q, c, adjust_fluxes=False)
        assert s_raw.valid_partition
        assert f_raw.Fqt > 0 and f_raw.Fqe > 0
        assert f_raw.Fcp < 0 and f_raw.Fcr > 0

    # Validation errors on mismatched lengths or 2D inputs
    with pytest.raises(ValueError):
        cec_partition_series(w[:100], q[:90], c[:100])
    with pytest.raises(ValueError):
        cea_partition_series(w.reshape(2, -1), q.reshape(2, -1), c.reshape(2, -1))


def test_hf_individual_wrappers_multi_interval_and_meas_wue():
    # Prescribed WUE works for cecw without wue_options
    res_cecw = cecw_partition(
        SAMPLE_TOA5,
        hfd_format="ec-TOA5",
        meas_wue=-0.007,
        part_options={"min_frac": 0.01},
    )
    assert res_cecw.df["method"].iloc[0] == "CECW"
    assert bool(res_cecw.df["physically_plausible"].iloc[0])

    # Dedicated wrappers for mrea, cec, cea
    assert mrea_partition(
        SAMPLE_TOA5, hfd_format="ec-TOA5", part_options={"min_frac": 0.01}
    ).df["method"].iloc[0] == "MREA"
    assert cec_partition(
        SAMPLE_TOA5, hfd_format="ec-TOA5", part_options={"min_frac": 0.01}
    ).df["method"].iloc[0] == "CEC"

    # Sub-file interval chunking (5min intervals from 15min file)
    res_multi = cea_partition(
        SAMPLE_TOA5, hfd_format="ec-TOA5", interval="5min"
    )
    assert len(res_multi) >= 2
    assert (res_multi.df["interval_seconds"] == 300.0).all()

    # Unknown HF method raises ValueError
    with pytest.raises(ValueError):
        hf_partition(SAMPLE_TOA5, method="nonexistent", hfd_format="ec-TOA5")
