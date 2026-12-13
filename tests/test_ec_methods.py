import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from fluxpart import (
    STANDARD_COLUMNS,
    combine_results,
    compute_cswi,
    ec_partition,
    partition,
    scott_biederman_partition,
    tea_partition,
    uwue_partition,
)


def _synthetic_halfhourly_ec(n_days=60, seed=42):
    """Generate a synthetic half-hourly EC dataset with wet & dry periods."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-05-01", periods=n_days * 48, freq="30min")
    hour = idx.hour + idx.minute / 60.0
    day_sin = np.clip(np.sin(np.pi * (hour - 6.0) / 12.0), 0.0, None)

    rg = 800.0 * day_sin + rng.normal(0, 15, len(idx))
    rg = np.where(day_sin > 0, np.clip(rg, 1.0, None), 0.0)
    ta = 14.0 + 12.0 * day_sin + rng.normal(0, 1.0, len(idx))
    vpd = np.clip(0.3 + 1.8 * day_sin + rng.normal(0, 0.1, len(idx)), 0.05, None)

    # Precipitation events every 15 days
    precip = np.zeros(len(idx))
    for d in (5, 20, 35, 50):
        precip[d * 48 : d * 48 + 4] = 2.5

    # Plant transpiration follows constant uWUE_p = 10.0 (gC sqrt(kPa) / mm)
    uwue_p_true = 10.0
    gpp = np.where(rg > 10, 0.4 * day_sin * (1 + 0.1 * rng.normal(size=len(idx))), 0.0)
    gpp = np.clip(gpp, 0.0, None)
    t_true = np.where(gpp > 0, gpp * np.sqrt(vpd) / uwue_p_true, 0.0)

    # Soil evaporation spikes for 3 days after each rain event, near zero when dry
    wetness = np.zeros(len(idx))
    w = 0.0
    for i in range(len(idx)):
        w = min(max(w + precip[i] - 0.06 * day_sin[i], 0.0), 8.0)
        wetness[i] = w
    e_true = np.where(rg > 10, 0.015 * wetness * day_sin, 0.0)
    et = t_true + e_true

    df = pd.DataFrame(
        {
            "ET_mm": et,
            "GPP": gpp,
            "VPD": vpd,
            "P_mm": precip,
            "TA": ta,
            "SW_IN": rg,
            "T_true": t_true,
            "E_true": e_true,
        },
        index=idx,
    )
    return df, uwue_p_true


def test_uwue_window_and_pointwise():
    df, uwue_p_true = _synthetic_halfhourly_ec(n_days=40)

    res_win = uwue_partition(df, mode="window", window="5D", site_id="S1")
    res_pt = uwue_partition(df, mode="pointwise", site_id="S1")

    assert list(res_win.df.columns) == STANDARD_COLUMNS
    npt.assert_allclose(res_win.meta["uWUE_p"], uwue_p_true, rtol=0.05)
    npt.assert_allclose(res_pt.meta["uWUE_p"], uwue_p_true, rtol=0.05)

    # Integrated T/ET should closely match true T/ET
    true_t_frac = df["T_true"].sum() / df["ET_mm"].sum()
    npt.assert_allclose(
        res_win.seasonal_t_fraction().loc["uWUE"], true_t_frac, atol=0.08
    )
    npt.assert_allclose(
        res_pt.seasonal_t_fraction().loc["uWUE"], true_t_frac, atol=0.08
    )


def test_uwue_le_and_vpd_unit_conversion():
    df, uwue_p_true = _synthetic_halfhourly_ec(n_days=20)
    # Replace ET_mm with LE (W/m2) and VPD in Pa
    df_le = df.drop(columns=["ET_mm"]).copy()
    # At ~20C, Lv ~ 2.453e6 J/kg; ET_mm = LE * 1800 / Lv => LE = ET_mm * Lv / 1800
    df_le["LE"] = df["ET_mm"] * 2.453e6 / 1800.0
    df_le["VPD"] = df["VPD"] * 1000.0  # Pa

    res = uwue_partition(df_le, vpd_unit="Pa", mode="pointwise")
    npt.assert_allclose(res.meta["uWUE_p"], uwue_p_true, rtol=0.06)


def test_scott_biederman_monthly_recovery():
    rng = np.random.default_rng(123)
    idx = pd.date_range("2015-01-01", periods=60, freq="MS")  # 5 years monthly
    # True monthly baseline evaporation varies by month; slope m = 0.5
    e_by_month = {m: 10.0 + 15.0 * np.sin(np.pi * m / 12.0) for m in range(1, 13)}
    gpp = np.array(
        [
            40.0 + 120.0 * np.sin(np.pi * ts.month / 12.0) + rng.normal(0, 15.0)
            for ts in idx
        ]
    )
    gpp = np.clip(gpp, 5.0, None)
    e_true = np.array([e_by_month[ts.month] for ts in idx])
    t_true = 0.5 * gpp
    et = t_true + e_true

    df = pd.DataFrame({"ET_mm": et, "GPP": gpp}, index=idx)
    res = scott_biederman_partition(
        df, aggregate_monthly=False, group_by="month", min_points=3, site_id="DRY1"
    )
    out = res.to_standard_df()
    assert list(out.columns) == STANDARD_COLUMNS
    assert out["physically_plausible"].all()
    npt.assert_allclose(out["E_mm"].values, e_true, atol=1e-6)
    npt.assert_allclose(out["T_mm"].values, t_true, atol=1e-6)


def test_cswi_and_tea_partition():
    pytest.importorskip("sklearn")
    df, _ = _synthetic_halfhourly_ec(n_days=60, seed=99)

    cswi = compute_cswi(df["P_mm"].values, df["ET_mm"].values)
    assert cswi.min() >= -5.0
    assert cswi.max() <= 5.0
    assert np.any(cswi < -0.5)  # dry periods detected

    res = tea_partition(
        df,
        predictors=["SW_IN", "TA", "VPD", "GPP"],
        n_estimators=40,
        min_train_samples=30,
        site_id="S1",
    )
    out = res.to_standard_df()
    assert list(out.columns) == STANDARD_COLUMNS
    assert res.meta["n_train"] >= 30

    true_t_frac = df["T_true"].sum() / df["ET_mm"].sum()
    est_t_frac = res.seasonal_t_fraction().loc["TEA"]
    npt.assert_allclose(est_t_frac, true_t_frac, atol=0.12)


def test_ec_partition_dispatcher_and_combine():
    pytest.importorskip("sklearn")
    df, _ = _synthetic_halfhourly_ec(n_days=40, seed=7)

    combined = partition(
        df,
        method=["uwue", "tea"],
        site_id="TOWER1",
        method_options={
            "uwue": {"mode": "pointwise"},
            "tea": {"n_estimators": 25, "min_train_samples": 20},
        },
    )
    assert set(combined.df["method"].unique()) == {"uWUE", "TEA"}
    summ = combined.summary()
    assert set(summ.index) == {"uWUE", "TEA"}

    # Mixing HF and EC methods in one partition() call raises ValueError
    with pytest.raises(ValueError):
        partition(df, method=["cea", "uwue"])


def test_uwue_options_clipping_and_csv_input(tmp_path):
    df, uwue_p_true = _synthetic_halfhourly_ec(n_days=20, seed=5)
    csv_path = tmp_path / "tower_hh.csv"
    df_csv = df.copy()
    df_csv["VPD"] = df_csv["VPD"] * 10.0  # hPa
    df_csv.index.name = "TIMESTAMP"
    df_csv.to_csv(csv_path)

    # Read directly from CSV path with hPa VPD and explicit calibration_mask
    cal_mask = np.arange(len(df_csv)) < len(df_csv) // 2
    res_csv = uwue_partition(
        str(csv_path),
        vpd_unit="hPa",
        mode="pointwise",
        calibration_mask=cal_mask,
        site_id="CSV_SITE",
    )
    assert (res_csv.df["site_id"] == "CSV_SITE").all()
    npt.assert_allclose(res_csv.meta["uWUE_p"], uwue_p_true, rtol=0.08)

    # Deliberately low uwue_p forces T/ET > 1 -> unbounded T_fraction_raw recorded
    res_unclipped = uwue_partition(df, mode="pointwise", uwue_p=2.0, clip=False)
    res_clipped = uwue_partition(df, mode="pointwise", uwue_p=2.0, clip=True)
    valid_u = res_unclipped.df[res_unclipped.df["converged"]]
    valid_c = res_clipped.df[res_clipped.df["converged"]]
    assert (valid_u["T_fraction_raw"] > 1.0).any()
    assert not valid_u["physically_plausible"].all()
    assert (valid_c["T_mm"] <= valid_c["ET_raw_mm"] + 1e-12).all()

    with pytest.raises(ValueError):
        uwue_partition(df, mode="invalid")
    with pytest.raises(ValueError):
        uwue_partition(df, vpd_unit="bar")


def test_scott_biederman_aggregation_modes_and_edge_cases():
    # Daily data auto-aggregated to monthly, pooled regression (group_by="all")
    rng = np.random.default_rng(7)
    idx = pd.date_range("2020-01-01", periods=365, freq="1D")
    gpp = 2.0 + 3.0 * np.sin(2 * np.pi * idx.day_of_year / 365.0) + rng.normal(0, 0.2, len(idx))
    gpp = np.clip(gpp, 0.2, None)
    et = 0.4 * gpp + 0.5  # daily E = 0.5 mm/day => ~15 mm/month
    df_daily = pd.DataFrame({"ET_mm": et, "GPP": gpp}, index=idx)

    res_all = scott_biederman_partition(
        df_daily, aggregate_monthly=True, group_by="all", mode="slope", min_points=6
    )
    assert len(res_all) == 12
    assert res_all.df["physically_plausible"].all()
    npt.assert_allclose(res_all.diagnostics["slope"].iloc[0], 0.4, atol=0.05)

    # Only 1 year with group_by="month" and min_points=3 -> records failure_reason
    res_few = scott_biederman_partition(
        df_daily, aggregate_monthly=True, group_by="month", min_points=3
    )
    assert not res_few.df["converged"].any()
    assert (res_few.df["failure_reason"] == "Insufficient years").all()


def test_tea_custom_dry_mask_and_insufficient_training():
    pytest.importorskip("sklearn")
    df, _ = _synthetic_halfhourly_ec(n_days=30, seed=17)
    df_no_p = df.drop(columns=["P_mm"])

    # Missing both P_mm and dry_mask raises ValueError
    with pytest.raises(ValueError):
        tea_partition(df_no_p, predictors=["SW_IN", "TA", "VPD", "GPP"])

    # Custom dry_mask works without P_mm
    custom_dry = df["E_true"].values < 0.01
    res = tea_partition(
        df_no_p,
        predictors=["SW_IN", "TA", "VPD", "GPP"],
        dry_mask=custom_dry,
        n_estimators=20,
        min_train_samples=20,
        clip=True,
    )
    conv = res.df[res.df["converged"]]
    assert len(conv) > 0
    assert (conv["T_mm"] <= conv["ET_raw_mm"] + 1e-12).all()
    assert (conv["uncertainty_low"] <= conv["uncertainty_high"] + 1e-12).all()

    # Too few training samples records failure_reason instead of crashing
    res_fail = tea_partition(
        df,
        predictors=["SW_IN", "TA", "VPD", "GPP"],
        min_train_samples=999999,
    )
    assert not res_fail.df["converged"].any()
    assert "Insufficient dry training samples" in res_fail.df["failure_reason"].iloc[0]

    # compute_cswi handles NaNs and validates matching shapes
    cswi_nan = compute_cswi(np.array([np.nan, 2.0, 0.0]), np.array([0.5, np.nan, 1.0]))
    assert np.all(np.isfinite(cswi_nan))
    with pytest.raises(ValueError):
        compute_cswi(np.array([1.0, 2.0]), np.array([1.0]))
