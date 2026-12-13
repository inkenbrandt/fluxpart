"""Processed eddy covariance flux-series ET partitioning methods.

Implements half-hourly, daily, and monthly micrometeorological
partitioning algorithms operating on processed EC tower data
(e.g., AmeriFlux, FLUXNET, EddyPro, or EasyFlux outputs):

- **uWUE**: Underlying Water Use Efficiency (Zhou et al., 2014, 2016).
- **Scott–Biederman**: Multi-year monthly ET vs. GPP linear regression
  intercept method (Scott & Biederman, 2017).
- **TEA**: Transpiration Estimation Algorithm using the Conservative
  Surface Wetness Index (CSWI) and Quantile Random Forests
  (Nelson et al., 2018).
"""

from typing import Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .schema import (
    PartitionResult,
    combine_results,
    empty_standard_row,
    infer_interval_seconds,
    le_to_mm,
    make_standard_df,
)


EC_METHODS = ("uwue", "scott_biederman", "tea")

_COLUMN_ALIASES = {
    "et": ("ET_mm", "ET", "et", "et_mm"),
    "le": ("LE_F_MDS", "LE_CORR", "LE", "le"),
    "gpp": ("GPP", "GPP_NT_VUT_REF", "GPP_DT_VUT_REF", "GPP_NT_VUT_MEAN", "gpp"),
    "vpd": ("VPD_kPa", "VPD_F", "VPD_F_MDS", "VPD", "vpd"),
    "precip": ("P_mm", "P_F", "P", "PRECIP", "precip"),
    "ta": ("TA_F", "TA", "T_air", "Tair", "ta"),
    "rg": ("SW_IN_F", "SW_IN", "Rg", "RG", "rg"),
    "rh": ("RH", "RH_F", "rh"),
    "ws": ("WS_F", "WS", "u", "ws"),
    "g": ("G_F_MDS", "G", "g"),
    "time": ("timestamp", "TIMESTAMP", "TIMESTAMP_START", "datetime", "date"),
}


def _find_col(
    df: pd.DataFrame, explicit: Optional[str], key: str
) -> Optional[str]:
    if explicit is not None:
        if explicit not in df.columns:
            raise KeyError(f"Column '{explicit}' not found in DataFrame.")
        return explicit
    for cand in _COLUMN_ALIASES.get(key, ()):
        if cand in df.columns:
            return cand
    return None


def _prepare_dataframe(
    data: Union[pd.DataFrame, str],
    time_col: Optional[str] = None,
) -> pd.DataFrame:
    if isinstance(data, str):
        df = pd.read_csv(data)
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise TypeError("data must be a pandas DataFrame or path to CSV file.")

    if not isinstance(df.index, pd.DatetimeIndex):
        tcol = _find_col(df, time_col, "time")
        if tcol is not None:
            df[tcol] = pd.to_datetime(df[tcol])
            df = df.set_index(tcol)
        else:
            try:
                df.index = pd.to_datetime(df.index)
            except Exception as exc:
                raise ValueError(
                    "DataFrame must have a DatetimeIndex or a timestamp column."
                ) from exc
    return df.sort_index()


def _extract_et_mm(
    df: pd.DataFrame,
    interval_seconds: float,
    et_col: Optional[str] = None,
    le_col: Optional[str] = None,
    ta_col: Optional[str] = None,
) -> pd.Series:
    ecol = _find_col(df, et_col, "et")
    if ecol is not None:
        return pd.to_numeric(df[ecol], errors="coerce")
    lcol = _find_col(df, le_col, "le")
    if lcol is not None:
        le = pd.to_numeric(df[lcol], errors="coerce").values
        tcol = _find_col(df, ta_col, "ta")
        if tcol is not None:
            ta_vals = pd.to_numeric(df[tcol], errors="coerce").values
            ta_k = np.where(ta_vals < 150.0, ta_vals + 273.15, ta_vals)
            ta_k = np.where(np.isfinite(ta_k), ta_k, 293.15)
        else:
            ta_k = 293.15
        return pd.Series(
            le_to_mm(le, interval_seconds, temper_kelvin=ta_k),
            index=df.index,
            name="ET_mm",
        )
    raise KeyError(
        "Could not find an ET or LE column. Pass `et_col` or `le_col` explicitly."
    )


def _convert_vpd_to_kpa(vpd: pd.Series, vpd_unit: str = "kPa") -> pd.Series:
    unit = vpd_unit.lower()
    if unit == "kpa":
        return vpd
    if unit == "hpa":
        return vpd * 0.1
    if unit == "pa":
        return vpd * 1e-3
    raise ValueError(f"Unsupported vpd_unit '{vpd_unit}'. Use 'kPa', 'hPa', or 'Pa'.")


def _weighted_quantile_through_origin(
    x: np.ndarray, y: np.ndarray, quantile: float = 0.95
) -> float:
    """Exact quantile regression slope through the origin for ``y = b * x`` (x > 0).

    Minimizes ``sum(rho_tau(y_i - b * x_i))`` where ``rho_tau`` is the
    pinball loss. Because ``x_i > 0``, the optimality condition reduces to
    the weighted ``quantile``-th quantile of ``y_i / x_i`` with weights ``x_i``.
    """
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0)
    xv = x[mask]
    yv = y[mask]
    if xv.size == 0:
        return np.nan
    ratios = yv / xv
    order = np.argsort(ratios)
    ratios_s = ratios[order]
    weights_s = xv[order]
    cum_w = np.cumsum(weights_s)
    total_w = cum_w[-1]
    if total_w <= 0:
        return np.nan
    idx = int(np.searchsorted(cum_w, quantile * total_w, side="left"))
    idx = min(idx, ratios_s.size - 1)
    return float(ratios_s[idx])


def _ols_through_origin(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    denom = float(np.dot(xv, xv))
    if xv.size == 0 or denom <= 0:
        return np.nan
    return float(np.dot(xv, yv) / denom)


def uwue_partition(
    data: Union[pd.DataFrame, str],
    et_col: Optional[str] = None,
    le_col: Optional[str] = None,
    gpp_col: Optional[str] = None,
    vpd_col: Optional[str] = None,
    ta_col: Optional[str] = None,
    rg_col: Optional[str] = None,
    time_col: Optional[str] = None,
    vpd_unit: str = "kPa",
    quantile: float = 0.95,
    mode: str = "window",
    window: str = "8D",
    min_window_points: int = 10,
    uwue_p: Optional[float] = None,
    calibration_mask: Optional[Union[pd.Series, np.ndarray]] = None,
    rg_min: float = 0.0,
    gpp_min: float = 0.0,
    et_min: float = 0.0,
    vpd_min: float = 0.0,
    clip: bool = False,
    site_id: Optional[str] = None,
    interval_seconds: Optional[float] = None,
) -> PartitionResult:
    """Partition ET using Underlying Water Use Efficiency (Zhou et al., 2014, 2016).

    Computes potential underlying water use efficiency ``uWUE_p`` via
    ``quantile``-th (default 95th) quantile regression through the origin of
    ``GPP * sqrt(VPD)`` against ``ET``, and apparent ``uWUE_a`` either by
    windowed OLS through the origin (``mode="window"``; Zhou et al., 2016)
    or pointwise (``mode="pointwise"``). Then:

    .. math::

        \\frac{T}{\\mathrm{ET}} = \\frac{\\mathrm{uWUE}_a}{\\mathrm{uWUE}_p}, \\quad
        T = \\frac{T}{\\mathrm{ET}} \\cdot \\mathrm{ET}, \\quad
        E = \\mathrm{ET} - T
    """
    if mode not in ("window", "pointwise"):
        raise ValueError("mode must be 'window' or 'pointwise'.")

    df = _prepare_dataframe(data, time_col=time_col)
    dt_sec = (
        float(interval_seconds)
        if interval_seconds is not None
        else infer_interval_seconds(df.index)
    )

    et = _extract_et_mm(
        df, dt_sec, et_col=et_col, le_col=le_col, ta_col=ta_col
    )
    gcol = _find_col(df, gpp_col, "gpp")
    vcol = _find_col(df, vpd_col, "vpd")
    if gcol is None or vcol is None:
        raise KeyError(
            "uWUE requires GPP and VPD columns. Pass `gpp_col` and `vpd_col`."
        )
    gpp = pd.to_numeric(df[gcol], errors="coerce")
    vpd = _convert_vpd_to_kpa(
        pd.to_numeric(df[vcol], errors="coerce"), vpd_unit=vpd_unit
    )

    rcol = _find_col(df, rg_col, "rg")
    if rcol is not None:
        rg = pd.to_numeric(df[rcol], errors="coerce")
        rg_ok = rg > rg_min
    else:
        rg_ok = pd.Series(True, index=df.index)

    valid = (
        et.notna()
        & gpp.notna()
        & vpd.notna()
        & (et > et_min)
        & (gpp > gpp_min)
        & (vpd > vpd_min)
        & rg_ok
    )

    y_vals = (gpp * np.sqrt(np.clip(vpd, 0.0, None))).values
    x_vals = et.values

    if uwue_p is None:
        if calibration_mask is not None:
            cal_mask = valid.values & np.asarray(calibration_mask, dtype=bool)
        else:
            cal_mask = valid.values
        uwue_p_val = _weighted_quantile_through_origin(
            x_vals[cal_mask], y_vals[cal_mask], quantile=quantile
        )
    else:
        uwue_p_val = float(uwue_p)

    uwue_a = pd.Series(np.nan, index=df.index, dtype=float)
    if mode == "pointwise":
        uwue_a.loc[valid] = y_vals[valid.values] / x_vals[valid.values]
    else:
        # Windowed OLS through the origin on non-overlapping bins of size `window`
        valid_df = pd.DataFrame(
            {"x": x_vals, "y": y_vals, "valid": valid.values}, index=df.index
        )
        groups = valid_df.groupby(pd.Grouper(freq=window))
        for _, grp in groups:
            g_valid = grp[grp["valid"]]
            if len(g_valid) >= min_window_points:
                slope = _ols_through_origin(
                    g_valid["x"].values, g_valid["y"].values
                )
                uwue_a.loc[grp.index] = slope

    param_str = (
        f"q={quantile:.2f},mode={mode}"
        + (f",win={window}" if mode == "window" else "")
        + f",uWUEp={uwue_p_val:.4g}"
    )

    std_rows = []
    diag_rows = []
    for ts, et_v, gpp_v, vpd_v, is_val, ua_v in zip(
        df.index, et.values, gpp.values, vpd.values, valid.values, uwue_a.values
    ):
        row = empty_standard_row(
            timestamp=ts,
            method="uWUE",
            site_id=site_id,
            interval_seconds=dt_sec,
            parameterization=param_str,
        )
        row["ET_raw_mm"] = float(et_v) if np.isfinite(et_v) else np.nan
        row["valid_input"] = bool(is_val)

        if not np.isfinite(uwue_p_val) or uwue_p_val <= 0:
            row["failure_reason"] = "Invalid uWUE_p estimate"
            row["qc_flag"] = 2
        elif not is_val:
            row["failure_reason"] = "Filtered input (non-positive ET/GPP/VPD or nighttime)"
            row["qc_flag"] = 2
        elif not np.isfinite(ua_v):
            row["failure_reason"] = "Insufficient samples in window for uWUE_a"
            row["qc_flag"] = 2
        else:
            t_frac_raw = float(ua_v / uwue_p_val)
            t_frac_use = float(np.clip(t_frac_raw, 0.0, 1.0)) if clip else t_frac_raw
            t_mm = t_frac_use * float(et_v)
            e_mm = float(et_v) - t_mm
            plausible = bool(0.0 <= t_frac_raw <= 1.0)

            row["T_fraction_raw"] = t_frac_raw
            row["T_fraction"] = float(np.clip(t_frac_raw, 0.0, 1.0))
            row["T_mm"] = t_mm
            row["E_mm"] = e_mm
            row["converged"] = True
            row["physically_plausible"] = plausible
            row["qc_flag"] = 0 if plausible else 1
            row["failure_reason"] = (
                "" if plausible else f"Unbounded T/ET = {t_frac_raw:.3f}"
            )

        std_rows.append(row)
        diag_rows.append(
            {
                "timestamp": ts,
                "method": "uWUE",
                "ET_mm": et_v,
                "GPP": gpp_v,
                "VPD_kPa": vpd_v,
                "uWUE_a": ua_v,
                "uWUE_p": uwue_p_val,
            }
        )

    return PartitionResult(
        make_standard_df(std_rows),
        diagnostics=pd.DataFrame(diag_rows),
        meta={
            "method": "uWUE",
            "uWUE_p": uwue_p_val,
            "quantile": quantile,
            "mode": mode,
            "window": window,
            "site_id": site_id,
        },
    )


def scott_biederman_partition(
    data: Union[pd.DataFrame, str],
    et_col: Optional[str] = None,
    le_col: Optional[str] = None,
    gpp_col: Optional[str] = None,
    ta_col: Optional[str] = None,
    time_col: Optional[str] = None,
    aggregate_monthly: bool = True,
    group_by: str = "month",
    min_points: int = 3,
    mode: str = "intercept",
    clip: bool = False,
    site_id: Optional[str] = None,
    interval_seconds: Optional[float] = None,
) -> PartitionResult:
    """Partition monthly ET via multi-year ET vs. GPP regression (Scott & Biederman, 2017).

    Fits ``ET = m * GPP + E'`` across years for each calendar month
    (``group_by="month"``) or across all periods (``group_by="all"``).
    The y-intercept ``E'`` estimates baseline evaporation (when GPP = 0),
    and ``T = ET - E'`` (or ``T = m * GPP`` when ``mode="slope"``).

    Parameters
    ----------
    data : pandas.DataFrame or str
        Monthly, daily, or half-hourly EC dataset. If ``aggregate_monthly``
        is True (default) and the inferred interval is shorter than 20 days,
        ET and GPP are summed to monthly totals first.
    group_by : {"month", "all"}, optional
        Fit a separate regression per calendar month across years (default,
        original Scott & Biederman 2017 method) or a single pooled regression.
    min_points : int, optional
        Minimum valid observations (years) required per regression group.
        Default is 3.
    mode : {"intercept", "slope"}, optional
        ``"intercept"`` (default): ``E = E'``, ``T = ET - E'``.
        ``"slope"``: ``T = m * GPP``, ``E = ET - T``.
    """
    if group_by not in ("month", "all"):
        raise ValueError("group_by must be 'month' or 'all'.")
    if mode not in ("intercept", "slope"):
        raise ValueError("mode must be 'intercept' or 'slope'.")

    df = _prepare_dataframe(data, time_col=time_col)
    raw_dt_sec = (
        float(interval_seconds)
        if interval_seconds is not None
        else infer_interval_seconds(df.index)
    )
    et = _extract_et_mm(
        df, raw_dt_sec, et_col=et_col, le_col=le_col, ta_col=ta_col
    )
    gcol = _find_col(df, gpp_col, "gpp")
    if gcol is None:
        raise KeyError("Scott-Biederman requires a GPP column. Pass `gpp_col`.")
    gpp = pd.to_numeric(df[gcol], errors="coerce")

    work = pd.DataFrame({"ET_mm": et, "GPP": gpp}, index=df.index)
    if aggregate_monthly and raw_dt_sec < 20 * 86400:
        # Resample to month-start sums; require at least one finite observation
        work = work.resample("MS").agg(
            {"ET_mm": lambda s: s.sum(min_count=1), "GPP": lambda s: s.sum(min_count=1)}
        )

    work["month"] = work.index.month
    if group_by == "month":
        group_keys = work["month"]
    else:
        group_keys = pd.Series(0, index=work.index)

    reg_params = {}
    for gkey, grp in work.groupby(group_keys):
        valid = grp["ET_mm"].notna() & grp["GPP"].notna()
        sub = grp[valid]
        n = len(sub)
        if n < min_points:
            reg_params[gkey] = (np.nan, np.nan, np.nan, n, "Insufficient years")
            continue
        x = sub["GPP"].values.astype(float)
        y = sub["ET_mm"].values.astype(float)
        if np.std(x) <= 0:
            reg_params[gkey] = (np.nan, np.nan, np.nan, n, "Zero GPP variance")
            continue
        slope, intercept = np.polyfit(x, y, 1)
        y_hat = slope * x + intercept
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        reg_params[gkey] = (float(slope), float(intercept), float(r2), n, "")

    param_str = f"group_by={group_by},mode={mode},min_pts={min_points}"
    std_rows = []
    diag_rows = []

    for ts, gkey, et_v, gpp_v in zip(
        work.index, group_keys.values, work["ET_mm"].values, work["GPP"].values
    ):
        days_in_month = ts.days_in_month if hasattr(ts, "days_in_month") else 30
        dt_sec = float(days_in_month * 86400.0)
        slope, intercept, r2, n_pts, err = reg_params[gkey]

        row = empty_standard_row(
            timestamp=ts,
            method="Scott-Biederman",
            site_id=site_id,
            interval_seconds=dt_sec,
            parameterization=param_str,
        )
        row["ET_raw_mm"] = float(et_v) if np.isfinite(et_v) else np.nan
        valid_in = bool(np.isfinite(et_v) and np.isfinite(gpp_v) and et_v > 0)
        row["valid_input"] = valid_in

        if err:
            row["failure_reason"] = err
            row["qc_flag"] = 2
        elif not valid_in:
            row["failure_reason"] = "Invalid or non-positive ET/GPP"
            row["qc_flag"] = 2
        else:
            if mode == "intercept":
                e_raw = intercept
                t_raw = float(et_v) - e_raw
            else:
                t_raw = slope * float(gpp_v)
                e_raw = float(et_v) - t_raw

            t_frac_raw = t_raw / float(et_v)
            plausible = bool(
                slope > 0 and intercept >= 0 and (0.0 <= t_frac_raw <= 1.0)
            )
            if clip:
                t_frac_use = float(np.clip(t_frac_raw, 0.0, 1.0))
                t_mm = t_frac_use * float(et_v)
                e_mm = float(et_v) - t_mm
            else:
                t_mm = t_raw
                e_mm = e_raw

            row["T_mm"] = t_mm
            row["E_mm"] = e_mm
            row["T_fraction_raw"] = t_frac_raw
            row["T_fraction"] = float(np.clip(t_frac_raw, 0.0, 1.0))
            row["converged"] = True
            row["physically_plausible"] = plausible
            row["qc_flag"] = 0 if plausible else 1
            if not plausible:
                reasons = []
                if slope <= 0:
                    reasons.append(f"slope={slope:.3g}<=0")
                if intercept < 0:
                    reasons.append(f"intercept={intercept:.3g}<0")
                if not (0.0 <= t_frac_raw <= 1.0):
                    reasons.append(f"T/ET={t_frac_raw:.3f}")
                row["failure_reason"] = "; ".join(reasons)

        std_rows.append(row)
        diag_rows.append(
            {
                "timestamp": ts,
                "method": "Scott-Biederman",
                "month": ts.month,
                "ET_mm": et_v,
                "GPP": gpp_v,
                "slope": slope,
                "intercept": intercept,
                "r2": r2,
                "n_points": n_pts,
            }
        )

    return PartitionResult(
        make_standard_df(std_rows),
        diagnostics=pd.DataFrame(diag_rows),
        meta={
            "method": "Scott-Biederman",
            "group_by": group_by,
            "mode": mode,
            "site_id": site_id,
        },
    )


def compute_cswi(
    precip_mm: Union[pd.Series, np.ndarray],
    et_mm: Union[pd.Series, np.ndarray],
    s_max: float = 5.0,
    s_min: float = -5.0,
) -> np.ndarray:
    """Compute Conservative Surface Wetness Index (CSWI; Nelson et al., 2018).

    Shallow bucket surface water balance:

    .. math::

        S_t = \\mathrm{clip}(S_{t-1} + P_t - \\mathrm{ET}_t, S_{\\min}, S_{\\max})

    Negative values indicate dry surface conditions (default threshold
    ``CSWI < -0.5 mm`` in Nelson et al., 2018).
    """
    p = np.asarray(precip_mm, dtype=float)
    et = np.asarray(et_mm, dtype=float)
    if p.shape != et.shape:
        raise ValueError("precip_mm and et_mm must have the same shape.")
    s = np.empty_like(p, dtype=float)
    state = 0.0
    for i in range(p.size):
        pi = p[i] if np.isfinite(p[i]) else 0.0
        ei = et[i] if np.isfinite(et[i]) else 0.0
        state = min(max(state + pi - ei, s_min), s_max)
        s[i] = state
    return s


def tea_partition(
    data: Union[pd.DataFrame, str],
    et_col: Optional[str] = None,
    le_col: Optional[str] = None,
    gpp_col: Optional[str] = None,
    precip_col: Optional[str] = None,
    ta_col: Optional[str] = None,
    rg_col: Optional[str] = None,
    time_col: Optional[str] = None,
    predictors: Optional[Sequence[str]] = None,
    dry_mask: Optional[Union[pd.Series, np.ndarray]] = None,
    quantile: float = 0.75,
    cswi_max: float = 5.0,
    cswi_min: float = -5.0,
    cswi_threshold: float = -0.5,
    rg_min: float = 0.0,
    ta_min: float = 5.0,
    gpp_min: float = 0.0,
    et_min: float = 0.0,
    min_train_samples: int = 50,
    n_estimators: int = 100,
    min_samples_leaf: int = 5,
    random_state: Optional[int] = 42,
    clip: bool = False,
    site_id: Optional[str] = None,
    interval_seconds: Optional[float] = None,
) -> PartitionResult:
    """Transpiration Estimation Algorithm (TEA; Nelson et al., 2018).

    Trains a Quantile Random Forest regressor on dry-surface growing-season
    periods (identified via ``CSWI < cswi_threshold`` or a custom ``dry_mask``)
    to predict transpiration water use efficiency ``WUE_T = GPP / T`` from
    meteorological/flux drivers. Extracts the ``quantile``-th (default 75th)
    percentile of tree predictions to account for residual background
    evaporation, then computes ``T = GPP / WUE_T`` and ``E = ET - T``.

    Requires ``scikit-learn``.
    """
    try:
        from sklearn.ensemble import RandomForestRegressor
    except ImportError as exc:
        raise ImportError(
            "tea_partition requires scikit-learn. Install it with "
            "`pip install scikit-learn` or `pip install fluxpart[ml]`."
        ) from exc

    df = _prepare_dataframe(data, time_col=time_col)
    dt_sec = (
        float(interval_seconds)
        if interval_seconds is not None
        else infer_interval_seconds(df.index)
    )
    et = _extract_et_mm(
        df, dt_sec, et_col=et_col, le_col=le_col, ta_col=ta_col
    )
    gcol = _find_col(df, gpp_col, "gpp")
    if gcol is None:
        raise KeyError("TEA requires a GPP column. Pass `gpp_col`.")
    gpp = pd.to_numeric(df[gcol], errors="coerce")

    pcol = _find_col(df, precip_col, "precip")
    if pcol is not None:
        precip = pd.to_numeric(df[pcol], errors="coerce").fillna(0.0)
        cswi = pd.Series(
            compute_cswi(precip.values, et.values, s_max=cswi_max, s_min=cswi_min),
            index=df.index,
            name="CSWI",
        )
    else:
        cswi = pd.Series(np.nan, index=df.index, name="CSWI")

    # Select predictor columns
    if predictors is not None:
        pred_cols = list(predictors)
        missing = [c for c in pred_cols if c not in df.columns]
        if missing:
            raise KeyError(f"Predictor columns not found: {missing}")
    else:
        pred_cols = []
        for key in ("rg", "ta", "vpd", "rh", "ws", "g", "gpp"):
            col = _find_col(df, None, key)
            if col is not None and col not in pred_cols:
                pred_cols.append(col)
        if not pred_cols:
            raise ValueError(
                "No meteorological predictor columns found. Pass `predictors=[...]`."
            )

    X_df = df[pred_cols].apply(pd.to_numeric, errors="coerce")
    x_finite = X_df.notna().all(axis=1)

    rcol = _find_col(df, rg_col, "rg")
    rg_ok = (
        pd.to_numeric(df[rcol], errors="coerce") > rg_min
        if rcol is not None
        else pd.Series(True, index=df.index)
    )
    tcol = _find_col(df, ta_col, "ta")
    if tcol is not None:
        ta_vals = pd.to_numeric(df[tcol], errors="coerce")
        ta_c = ta_vals.where(ta_vals < 150.0, ta_vals - 273.15)
        ta_ok = ta_c > ta_min
    else:
        ta_ok = pd.Series(True, index=df.index)

    valid_pred = (
        et.notna() & gpp.notna() & (et > et_min) & (gpp > gpp_min) & x_finite & rg_ok
    )

    if dry_mask is not None:
        is_dry = pd.Series(np.asarray(dry_mask, dtype=bool), index=df.index)
    elif pcol is not None:
        is_dry = cswi < cswi_threshold
    else:
        raise ValueError(
            "TEA requires either a precipitation column (for CSWI) or an explicit `dry_mask`."
        )

    train_mask = valid_pred & is_dry & ta_ok
    n_train = int(train_mask.sum())

    wue_pred = pd.Series(np.nan, index=df.index, dtype=float)
    wue_q25 = pd.Series(np.nan, index=df.index, dtype=float)
    wue_q90 = pd.Series(np.nan, index=df.index, dtype=float)
    train_err = ""

    if n_train < min_train_samples:
        train_err = (
            f"Insufficient dry training samples ({n_train} < {min_train_samples})"
        )
    else:
        X_train = X_df.loc[train_mask].values
        y_train = (gpp.loc[train_mask] / et.loc[train_mask]).values

        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=1,
        )
        rf.fit(X_train, y_train)

        pred_idx = df.index[valid_pred]
        if len(pred_idx) > 0:
            X_eval = X_df.loc[pred_idx].values
            tree_preds = np.vstack([est.predict(X_eval) for est in rf.estimators_])
            wue_pred.loc[pred_idx] = np.percentile(
                tree_preds, 100.0 * quantile, axis=0
            )
            wue_q25.loc[pred_idx] = np.percentile(tree_preds, 25.0, axis=0)
            wue_q90.loc[pred_idx] = np.percentile(tree_preds, 90.0, axis=0)

    param_str = (
        f"q={quantile:.2f},cswi_thr={cswi_threshold},n_est={n_estimators},"
        f"n_train={n_train}"
    )
    std_rows = []
    diag_rows = []

    for ts, et_v, gpp_v, is_val, is_tr, cswi_v, wp_v, w25_v, w90_v in zip(
        df.index,
        et.values,
        gpp.values,
        valid_pred.values,
        train_mask.values,
        cswi.values,
        wue_pred.values,
        wue_q25.values,
        wue_q90.values,
    ):
        row = empty_standard_row(
            timestamp=ts,
            method="TEA",
            site_id=site_id,
            interval_seconds=dt_sec,
            parameterization=param_str,
        )
        row["ET_raw_mm"] = float(et_v) if np.isfinite(et_v) else np.nan
        row["valid_input"] = bool(is_val)

        if train_err:
            row["failure_reason"] = train_err
            row["qc_flag"] = 2
        elif not is_val:
            row["failure_reason"] = "Filtered input (nighttime, missing predictors, or non-positive ET/GPP)"
            row["qc_flag"] = 2
        elif not np.isfinite(wp_v) or wp_v <= 0:
            row["failure_reason"] = "Non-positive predicted WUE_T"
            row["qc_flag"] = 2
        else:
            t_raw = float(gpp_v / wp_v)
            t_frac_raw = t_raw / float(et_v)
            plausible = bool(0.0 <= t_frac_raw <= 1.0)
            if clip:
                t_mm = float(np.clip(t_frac_raw, 0.0, 1.0)) * float(et_v)
                e_mm = float(et_v) - t_mm
            else:
                t_mm = t_raw
                e_mm = float(et_v) - t_mm

            row["T_mm"] = t_mm
            row["E_mm"] = e_mm
            row["T_fraction_raw"] = t_frac_raw
            row["T_fraction"] = float(np.clip(t_frac_raw, 0.0, 1.0))
            row["converged"] = True
            row["physically_plausible"] = plausible
            row["qc_flag"] = 0 if plausible else 1
            row["failure_reason"] = (
                "" if plausible else f"Unbounded T/ET = {t_frac_raw:.3f}"
            )
            if np.isfinite(w90_v) and w90_v > 0:
                row["uncertainty_low"] = float(gpp_v / w90_v)
            if np.isfinite(w25_v) and w25_v > 0:
                row["uncertainty_high"] = float(gpp_v / w25_v)

        std_rows.append(row)
        diag_rows.append(
            {
                "timestamp": ts,
                "method": "TEA",
                "ET_mm": et_v,
                "GPP": gpp_v,
                "CSWI": cswi_v,
                "is_train": bool(is_tr),
                "WUE_T_pred": wp_v,
            }
        )

    return PartitionResult(
        make_standard_df(std_rows),
        diagnostics=pd.DataFrame(diag_rows),
        meta={
            "method": "TEA",
            "predictors": pred_cols,
            "n_train": n_train,
            "quantile": quantile,
            "site_id": site_id,
        },
    )


def ec_partition(
    data: Union[pd.DataFrame, str],
    method: Union[str, Sequence[str]] = "uwue",
    method_options: Optional[dict] = None,
    **common_kwargs,
) -> PartitionResult:
    """Run one or more processed-flux EC partitioning methods.

    Parameters
    ----------
    data : pandas.DataFrame or str
        Half-hourly, daily, or monthly EC dataset (DataFrame or CSV path).
    method : str or sequence of str, optional
        One or more of ``{"uwue", "scott_biederman", "tea"}``.
    method_options : dict, optional
        Optional per-method keyword overrides, e.g.
        ``{"uwue": {"window": "8D"}, "tea": {"n_estimators": 200}}``.
    **common_kwargs
        Shared keyword arguments forwarded to each method (e.g., ``et_col``,
        ``gpp_col``, ``vpd_col``, ``site_id``, ``clip``).
    """
    methods = (method.lower(),) if isinstance(method, str) else tuple(
        m.lower() for m in method
    )
    for m in methods:
        if m not in EC_METHODS:
            raise ValueError(
                f"Unknown processed-flux method '{m}'. Choose from {EC_METHODS}."
            )

    dispatch = {
        "uwue": uwue_partition,
        "scott_biederman": scott_biederman_partition,
        "tea": tea_partition,
    }
    method_options = method_options or {}
    results = []
    for m in methods:
        fn = dispatch[m]
        opts = {**common_kwargs, **method_options.get(m, {})}
        # Only pass kwargs accepted by the target function
        valid_keys = fn.__code__.co_varnames[: fn.__code__.co_argcount]
        filtered_opts = {k: v for k, v in opts.items() if k in valid_keys}
        results.append(fn(data, **filtered_opts))

    if len(results) == 1:
        return results[0]
    return combine_results(results, site_id=common_kwargs.get("site_id"))
