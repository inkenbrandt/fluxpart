import os

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from fluxpart.schema import (
    STANDARD_COLUMNS,
    PartitionResult,
    combine_results,
    empty_standard_row,
    infer_interval_seconds,
    le_to_mm,
    make_standard_df,
    mass_flux_to_mm,
)


def test_unit_conversions():
    # 1 kg m^-2 s^-1 over 1800 s = 1800 mm
    npt.assert_allclose(mass_flux_to_mm(1e-4, 1800.0), 0.18)

    # At 20 C (293.15 K), Lv = 2.5008e6 - 2366.8 * 20 = 2.453464e6 J/kg
    et_mm = le_to_mm(245.3464, 1800.0, temper_kelvin=293.15)
    npt.assert_allclose(et_mm, 0.18, rtol=1e-5)

    # Warmer air lowers Lv slightly, yielding slightly more mm for same LE
    et_warm = le_to_mm(300.0, 1800.0, temper_kelvin=308.15)
    et_cool = le_to_mm(300.0, 1800.0, temper_kelvin=278.15)
    assert et_warm > et_cool


def test_infer_interval_seconds():
    idx_30m = pd.date_range("2022-06-01", periods=5, freq="30min")
    assert infer_interval_seconds(idx_30m) == 1800.0

    idx_daily = pd.date_range("2022-06-01", periods=5, freq="1D")
    assert infer_interval_seconds(idx_daily) == 86400.0

    # Single-point or non-DatetimeIndex falls back to default
    idx_one = pd.date_range("2022-06-01", periods=1, freq="30min")
    assert infer_interval_seconds(idx_one, default=900.0) == 900.0
    assert infer_interval_seconds(pd.Index([0, 1, 2]), default=600.0) == 600.0


def test_seasonal_t_fraction_is_flux_weighted():
    # Interval 1: small ET (1 mm), T/ET = 0.2 (T = 0.2)
    # Interval 2: large ET (9 mm), T/ET = 0.8 (T = 7.2)
    # Unweighted mean of T/ET = 0.5, but flux-weighted sum(T)/sum(ET) = 7.4/10 = 0.74
    r1 = empty_standard_row(timestamp=pd.Timestamp("2022-06-01"), method="CEA")
    r1.update(
        ET_raw_mm=1.0,
        T_mm=0.2,
        E_mm=0.8,
        T_fraction=0.2,
        T_fraction_raw=0.2,
        valid_input=True,
        converged=True,
        physically_plausible=True,
    )
    r2 = empty_standard_row(timestamp=pd.Timestamp("2022-06-02"), method="CEA")
    r2.update(
        ET_raw_mm=9.0,
        T_mm=7.2,
        E_mm=1.8,
        T_fraction=0.8,
        T_fraction_raw=0.8,
        valid_input=True,
        converged=True,
        physically_plausible=True,
    )
    # Implausible row should be excluded when valid_only=True
    r3 = empty_standard_row(timestamp=pd.Timestamp("2022-06-03"), method="CEA")
    r3.update(
        ET_raw_mm=5.0,
        T_mm=7.5,
        E_mm=-2.5,
        T_fraction=1.0,
        T_fraction_raw=1.5,
        valid_input=True,
        converged=True,
        physically_plausible=False,
    )

    res = PartitionResult(make_standard_df([r1, r2, r3]))
    npt.assert_allclose(res.seasonal_t_fraction(valid_only=True).loc["CEA"], 0.74)

    summ = res.summary()
    assert summ.loc["CEA", "n_total"] == 3
    assert summ.loc["CEA", "n_plausible"] == 2
    npt.assert_allclose(summ.loc["CEA", "availability"], 2 / 3)
    npt.assert_allclose(summ.loc["CEA", "T_fraction_integrated"], 0.74)


def test_partition_result_save_and_combine(tmp_path):
    r1 = empty_standard_row(timestamp=pd.Timestamp("2022-06-01"), method="CEA")
    r1.update(ET_raw_mm=2.0, T_mm=1.4, E_mm=0.6, valid_input=True, converged=True, physically_plausible=True)
    r2 = empty_standard_row(timestamp=pd.Timestamp("2022-06-01"), method="uWUE")
    r2.update(ET_raw_mm=2.0, T_mm=1.2, E_mm=0.8, valid_input=True, converged=True, physically_plausible=True)

    res1 = PartitionResult(make_standard_df([r1]))
    df2 = make_standard_df([r2])
    combined = combine_results([res1, df2, None], site_id="SITE_X")

    assert len(combined) == 2
    assert list(combined.df.columns) == STANDARD_COLUMNS
    assert (combined.df["site_id"] == "SITE_X").all()
    assert set(combined.df["method"]) == {"CEA", "uWUE"}

    csv_path = os.path.join(tmp_path, "out.csv")
    pkl_path = os.path.join(tmp_path, "out.pkl")
    combined.save_csv(csv_path)
    combined.save_pickle(pkl_path)
    assert len(pd.read_csv(csv_path)) == 2
    assert len(pd.read_pickle(pkl_path)) == 2

    with pytest.raises(TypeError):
        combine_results([12345])

    empty_comb = combine_results([])
    assert len(empty_comb) == 0
    assert empty_comb.summary().empty
