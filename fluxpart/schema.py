"""Standardized output schema and comparison utilities for ET partitioning.

Implements the shared input/output conventions described in
``ET_Partitioning_Context.md`` so that high-frequency (FVS, MREA, CEC,
CECw, CEA) and processed-flux (uWUE, Scott-Biederman, TEA) methods can be
evaluated and compared on a common footing.
"""

from typing import Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .__version__ import __version__
from .util import latent_heat_vaporization


STANDARD_COLUMNS = [
    "site_id",
    "timestamp",
    "interval_seconds",
    "method",
    "parameterization",
    "ET_raw_mm",
    "ET_corrected_mm",
    "T_mm",
    "E_mm",
    "Es_mm",
    "Ew_mm",
    "Ei_mm",
    "T_fraction",
    "T_fraction_raw",
    "qc_flag",
    "converged",
    "physically_plausible",
    "valid_input",
    "failure_reason",
    "uncertainty_low",
    "uncertainty_high",
    "source_version",
]


def mass_flux_to_mm(flux_kg_m2_s, interval_seconds):
    """Convert water vapor mass flux (kg m^-2 s^-1) to depth (mm) over interval.

    Since 1 kg m^-2 of liquid water equals 1 mm depth (rho_w = 1000 kg m^-3),
    ``mm = flux_kg_m2_s * interval_seconds``.
    """
    return np.asarray(flux_kg_m2_s, dtype=float) * np.asarray(
        interval_seconds, dtype=float
    )


def le_to_mm(le_w_m2, interval_seconds, temper_kelvin=293.15):
    """Convert latent heat flux (W m^-2) to ET depth (mm) over interval."""
    lv = latent_heat_vaporization(temper_kelvin)  # J kg^-1
    mass_flux = np.asarray(le_w_m2, dtype=float) / lv  # kg m^-2 s^-1
    return mass_flux_to_mm(mass_flux, interval_seconds)


def infer_interval_seconds(index, default=1800.0):
    """Infer interval duration in seconds from a DatetimeIndex."""
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return float(default)
    diffs = index.to_series().diff().dt.total_seconds().dropna()
    pos = diffs[diffs > 0]
    if len(pos) == 0:
        return float(default)
    return float(pos.median())


def empty_standard_row(
    timestamp=pd.NaT,
    method="",
    site_id=None,
    interval_seconds=np.nan,
    parameterization="",
    source_version=None,
):
    """Return a dict populated with defaults for all ``STANDARD_COLUMNS``."""
    return {
        "site_id": site_id,
        "timestamp": timestamp,
        "interval_seconds": interval_seconds,
        "method": method,
        "parameterization": parameterization,
        "ET_raw_mm": np.nan,
        "ET_corrected_mm": np.nan,
        "T_mm": np.nan,
        "E_mm": np.nan,
        "Es_mm": np.nan,
        "Ew_mm": np.nan,
        "Ei_mm": np.nan,
        "T_fraction": np.nan,
        "T_fraction_raw": np.nan,
        "qc_flag": 0,
        "converged": False,
        "physically_plausible": False,
        "valid_input": False,
        "failure_reason": "",
        "uncertainty_low": np.nan,
        "uncertainty_high": np.nan,
        "source_version": source_version or f"fluxpart-{__version__}",
    }


def make_standard_df(rows: Sequence[dict]) -> pd.DataFrame:
    """Build a DataFrame with exact ``STANDARD_COLUMNS`` ordering."""
    if not rows:
        return pd.DataFrame(columns=STANDARD_COLUMNS)
    df = pd.DataFrame(rows)
    for col in STANDARD_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[STANDARD_COLUMNS]


class PartitionResult:
    """Unified result container for ET / CO2 flux partitioning methods.

    Attributes
    ----------
    df : pandas.DataFrame
        Standardized comparison table with columns ``STANDARD_COLUMNS``.
    diagnostics : pandas.DataFrame
        Method-specific intermediate outputs and diagnostics indexed
        consistently with ``df``.
    meta : dict
        Metadata such as method name, parameters, site_id, and version.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        diagnostics: Optional[pd.DataFrame] = None,
        meta: Optional[dict] = None,
    ):
        self.df = df.copy()
        for col in STANDARD_COLUMNS:
            if col not in self.df.columns:
                self.df[col] = np.nan
        self.df = self.df[STANDARD_COLUMNS]
        self.diagnostics = (
            diagnostics.copy() if diagnostics is not None else pd.DataFrame()
        )
        self.meta = dict(meta or {})
        self.meta.setdefault("version", __version__)

    def __len__(self):
        return len(self.df)

    def __repr__(self):
        methods = (
            sorted(self.df["method"].dropna().unique().tolist())
            if len(self.df)
            else []
        )
        return (
            f"PartitionResult(rows={len(self.df)}, methods={methods})"
        )

    def to_standard_df(self) -> pd.DataFrame:
        """Return a copy of the standardized comparison DataFrame."""
        return self.df.copy()

    def seasonal_t_fraction(self, valid_only: bool = True) -> pd.Series:
        """Compute flux-weighted T/ET per method: sum(T_i) / sum(ET_i).

        Uses total integrated water depths (not the unweighted mean of
        instantaneous T/ET ratios), following standard hydrological practice.
        """
        data = self.df
        if valid_only:
            mask = (
                data["converged"].fillna(False).astype(bool)
                & data["physically_plausible"].fillna(False).astype(bool)
                & data["T_mm"].notna()
                & data["ET_raw_mm"].notna()
                & (data["ET_raw_mm"] > 0)
            )
            data = data[mask]
        if data.empty:
            return pd.Series(dtype=float, name="T_fraction_integrated")
        grouped = data.groupby("method")[["T_mm", "ET_raw_mm"]].sum()
        ratio = grouped["T_mm"] / grouped["ET_raw_mm"]
        ratio.name = "T_fraction_integrated"
        return ratio

    def summary(self) -> pd.DataFrame:
        """Return per-method availability, plausibility, and flux totals."""
        if self.df.empty:
            return pd.DataFrame()
        rows = []
        for method, grp in self.df.groupby("method", dropna=False):
            n_total = len(grp)
            n_valid_in = int(grp["valid_input"].fillna(False).astype(bool).sum())
            n_conv = int(grp["converged"].fillna(False).astype(bool).sum())
            n_plaus = int(
                grp["physically_plausible"].fillna(False).astype(bool).sum()
            )
            good = grp[
                grp["converged"].fillna(False).astype(bool)
                & grp["physically_plausible"].fillna(False).astype(bool)
                & grp["ET_raw_mm"].notna()
                & grp["T_mm"].notna()
            ]
            et_sum = float(good["ET_raw_mm"].sum()) if len(good) else np.nan
            t_sum = float(good["T_mm"].sum()) if len(good) else np.nan
            e_sum = float(good["E_mm"].sum()) if len(good) else np.nan
            t_frac = (
                t_sum / et_sum
                if (np.isfinite(et_sum) and et_sum > 0)
                else np.nan
            )
            rows.append(
                {
                    "method": method,
                    "n_total": n_total,
                    "n_valid_input": n_valid_in,
                    "n_converged": n_conv,
                    "n_plausible": n_plaus,
                    "availability": n_plaus / n_total if n_total else np.nan,
                    "ET_sum_mm": et_sum,
                    "T_sum_mm": t_sum,
                    "E_sum_mm": e_sum,
                    "T_fraction_integrated": t_frac,
                }
            )
        return pd.DataFrame(rows).set_index("method")

    def save_csv(self, filename: str, index: bool = False):
        """Save standardized results table to CSV."""
        self.df.to_csv(filename, index=index)

    def save_pickle(self, filename: str):
        """Save standardized results table to pickle."""
        self.df.to_pickle(filename)


def combine_results(
    results: Iterable[Union["PartitionResult", pd.DataFrame, object]],
    site_id: Optional[str] = None,
) -> PartitionResult:
    """Combine multiple PartitionResult, FluxpartResult, or DataFrame objects."""
    frames = []
    diag_frames = []
    for item in results:
        if item is None:
            continue
        if isinstance(item, PartitionResult):
            frames.append(item.to_standard_df())
            if not item.diagnostics.empty:
                diag_frames.append(item.diagnostics)
        elif hasattr(item, "to_standard_df"):
            frames.append(item.to_standard_df(site_id=site_id))
        elif isinstance(item, pd.DataFrame):
            frames.append(item.copy())
        else:
            raise TypeError(
                f"Cannot combine object of type {type(item).__name__}"
            )
    if not frames:
        return PartitionResult(make_standard_df([]))
    combined = pd.concat(frames, ignore_index=True)
    if site_id is not None:
        combined["site_id"] = combined["site_id"].fillna(site_id)
    diagnostics = (
        pd.concat(diag_frames, ignore_index=True)
        if diag_frames
        else pd.DataFrame()
    )
    return PartitionResult(combined, diagnostics=diagnostics)
