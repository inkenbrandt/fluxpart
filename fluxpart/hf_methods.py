"""High-frequency eddy covariance flux partitioning methods.

Implements turbulence-based high-frequency (10-20 Hz) partitioning
algorithms that operate directly on synchronized vertical wind velocity
``w`` (m/s), water vapor mass concentration ``q`` (kg/m^3), and CO2 mass
concentration ``c`` (kg/m^3):

- **MREA**: Modified Relaxed Eddy Accumulation (Thomas et al., 2008;
  Zahn et al., 2022, 2024).
- **CEC**: Conditional Eddy Covariance (Zahn et al., 2022, 2024).
- **CECw**: Conditional Eddy Covariance constrained by leaf-level water
  use efficiency (Zahn et al., 2024).
- **CEA**: Conditional Eddy Accumulation using both updrafts and
  downdrafts without prescribed WUE (Zahn et al., 2024).

All methods share Fluxpart's sign conventions:
- ``Fq`` > 0 for upward water vapor flux (ET), ``Fqt`` > 0 (transpiration),
  ``Fqe`` > 0 (evaporation).
- ``Fc`` < 0 for net CO2 uptake, ``Fcp`` < 0 (photosynthesis), ``Fcr`` > 0
  (respiration).
- ``wue`` < 0 (kg CO2 / kg H2O).
"""

from copy import deepcopy
import math
from typing import Iterable, Optional, Sequence, Tuple, Union

import attr
import numpy as np
import pandas as pd

from .__version__ import __version__
from .containers import AllFluxes, MassFluxes, WUE
from .fluxpart import (
    EC_GHG1,
    EC_TOA5,
    EC_TOB1,
    HFD_FORMAT,
    HFD_OPTIONS,
    PART_OPTIONS,
    FluxpartError,
    _converter_func,
    _files,
    _lookup,
    _peektime,
    _set_all_fluxes_nonstomatal,
    _set_hfdata,
    _set_leaf_wue,
    _validate_hfd_format,
)
from .hfdata import HFData, HFDataReadError, HFDataSource, TooFewDataError
from .partition import _isvalid_partition, fvspart_progressive
from .schema import (
    PartitionResult,
    empty_standard_row,
    make_standard_df,
    mass_flux_to_mm,
)
from .wue import WUEError


HF_METHODS = ("fvs", "mrea", "cec", "cecw", "cea")


@attr.s
class HFMethodSolution:
    """Diagnostics for a single high-frequency partitioning interval."""

    method = attr.ib(default="")
    r_ET = attr.ib(default=np.nan)
    r_RP = attr.ib(default=np.nan)
    frac_soil = attr.ib(default=np.nan)
    frac_canopy = attr.ib(default=np.nan)
    beta_q = attr.ib(default=np.nan)
    beta_c = attr.ib(default=np.nan)
    Fqt_raw = attr.ib(default=np.nan)
    Fqe_raw = attr.ib(default=np.nan)
    Fcp_raw = attr.ib(default=np.nan)
    Fcr_raw = attr.ib(default=np.nan)
    valid_partition = attr.ib(default=False)
    mssg = attr.ib(default="")


def _fluctuations(w, q, c) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert to 1D float arrays and subtract means."""
    w_arr = np.asarray(w, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    c_arr = np.asarray(c, dtype=float)
    if not (w_arr.ndim == q_arr.ndim == c_arr.ndim == 1):
        raise ValueError("w, q, and c must be 1D arrays.")
    if not (w_arr.size == q_arr.size == c_arr.size):
        raise ValueError("w, q, and c must have identical lengths.")
    mask = np.isfinite(w_arr) & np.isfinite(q_arr) & np.isfinite(c_arr)
    w_arr, q_arr, c_arr = w_arr[mask], q_arr[mask], c_arr[mask]
    return (
        w_arr - np.mean(w_arr),
        q_arr - np.mean(q_arr),
        c_arr - np.mean(c_arr),
    )


def _check_sector_counts(
    n_total: int, n_soil: int, n_canopy: int, min_frac: float, min_count: int
) -> Tuple[bool, str]:
    if n_total == 0:
        return False, "No finite samples"
    frac_s = n_soil / n_total
    frac_c = n_canopy / n_total
    if n_soil < min_count or frac_s < min_frac:
        return (
            False,
            f"Insufficient soil-sector samples ({n_soil}/{n_total} = {frac_s:.3f} < {min_frac})",
        )
    if n_canopy < min_count or frac_c < min_frac:
        return (
            False,
            f"Insufficient canopy-sector samples ({n_canopy}/{n_total} = {frac_c:.3f} < {min_frac})",
        )
    return True, ""


def _fluxes_from_ratios(
    Fq: float, Fc: float, r_ET: float, r_RP: float
) -> MassFluxes:
    """Close H2O and CO2 budgets from nonstomatal/stomatal flux ratios."""
    if np.isfinite(r_ET) and (1.0 + r_ET) != 0:
        Fqt = Fq / (1.0 + r_ET)
        Fqe = Fq - Fqt
    else:
        Fqt, Fqe = np.nan, np.nan

    if np.isfinite(r_RP) and (1.0 + r_RP) != 0:
        Fcp = Fc / (1.0 + r_RP)
        Fcr = Fc - Fcp
    else:
        Fcp, Fcr = np.nan, np.nan

    return MassFluxes(Fq=Fq, Fqt=Fqt, Fqe=Fqe, Fc=Fc, Fcp=Fcp, Fcr=Fcr)


def cec_partition_series(
    w,
    q,
    c,
    adjust_fluxes: bool = True,
    min_frac: float = 0.02,
    min_count: int = 10,
) -> Tuple[MassFluxes, HFMethodSolution]:
    """Conditional Eddy Covariance (CEC) partitioning (Zahn et al., 2022, 2024).

    Isolates updraft turbulent parcels carrying soil signatures
    (``w' > 0, q' > 0, c' > 0``) and canopy signatures
    (``w' > 0, q' > 0, c' < 0``) to estimate ``E/T`` and ``R/P`` directly
    without requiring a prescribed WUE.
    """
    wp, qp, cp = _fluctuations(w, q, c)
    n = wp.size
    if n < 2:
        return MassFluxes(), HFMethodSolution(
            method="cec", valid_partition=False, mssg="Too few samples"
        )

    Fq = float(np.mean(wp * qp))
    Fc = float(np.mean(wp * cp))
    if Fq <= 0:
        return MassFluxes(Fq=Fq, Fc=Fc), HFMethodSolution(
            method="cec", valid_partition=False, mssg="Fq <= 0"
        )

    i_soil = (wp > 0) & (qp > 0) & (cp > 0)
    i_canopy = (wp > 0) & (qp > 0) & (cp < 0)
    n_soil = int(np.sum(i_soil))
    n_canopy = int(np.sum(i_canopy))
    frac_soil = n_soil / n
    frac_canopy = n_canopy / n

    ok, mssg = _check_sector_counts(n, n_soil, n_canopy, min_frac, min_count)
    if not ok:
        return MassFluxes(Fq=Fq, Fc=Fc), HFMethodSolution(
            method="cec",
            frac_soil=frac_soil,
            frac_canopy=frac_canopy,
            valid_partition=False,
            mssg=mssg,
        )

    Fqe_raw = float(np.sum(wp[i_soil] * qp[i_soil]) / n)
    Fqt_raw = float(np.sum(wp[i_canopy] * qp[i_canopy]) / n)
    Fcr_raw = float(np.sum(wp[i_soil] * cp[i_soil]) / n)
    Fcp_raw = float(np.sum(wp[i_canopy] * cp[i_canopy]) / n)

    if Fqt_raw <= 0 or Fcp_raw >= 0:
        return MassFluxes(Fq=Fq, Fc=Fc), HFMethodSolution(
            method="cec",
            frac_soil=frac_soil,
            frac_canopy=frac_canopy,
            Fqt_raw=Fqt_raw,
            Fqe_raw=Fqe_raw,
            Fcp_raw=Fcp_raw,
            Fcr_raw=Fcr_raw,
            valid_partition=False,
            mssg="Non-physical conditional covariance sign",
        )

    r_ET = Fqe_raw / Fqt_raw
    r_RP = Fcr_raw / Fcp_raw

    if adjust_fluxes:
        fluxes = _fluxes_from_ratios(Fq, Fc, r_ET, r_RP)
    else:
        fluxes = MassFluxes(
            Fq=Fq, Fqt=Fqt_raw, Fqe=Fqe_raw, Fc=Fc, Fcp=Fcp_raw, Fcr=Fcr_raw
        )

    isvalid, vmssg = _isvalid_partition(fluxes)
    soln = HFMethodSolution(
        method="cec",
        r_ET=r_ET,
        r_RP=r_RP,
        frac_soil=frac_soil,
        frac_canopy=frac_canopy,
        Fqt_raw=Fqt_raw,
        Fqe_raw=Fqe_raw,
        Fcp_raw=Fcp_raw,
        Fcr_raw=Fcr_raw,
        valid_partition=isvalid,
        mssg=vmssg,
    )
    return fluxes, soln


def cecw_partition_series(
    w,
    q,
    c,
    wue: float,
    min_frac: float = 0.02,
    min_count: int = 10,
) -> Tuple[MassFluxes, HFMethodSolution]:
    """Conditional Eddy Covariance with WUE constraint (CECw; Zahn et al., 2024).

    Combines the ratio ``k = r_RP / r_ET`` from CEC with leaf-level water
    use efficiency ``wue`` (< 0, kg CO2 / kg H2O):

    .. math::

        F_{q_t} = \\frac{F_c / \\mathrm{WUE} - k F_q}{1 - k}, \\quad
        k = \\frac{r_{RP}}{r_{ET}}
    """
    if wue is None or not np.isfinite(wue) or wue >= 0:
        return MassFluxes(), HFMethodSolution(
            method="cecw", valid_partition=False, mssg="Invalid WUE (must be < 0)"
        )

    cec_fluxes, cec_soln = cec_partition_series(
        w, q, c, adjust_fluxes=True, min_frac=min_frac, min_count=min_count
    )
    if not (np.isfinite(cec_soln.r_ET) and np.isfinite(cec_soln.r_RP)):
        cec_soln.method = "cecw"
        return MassFluxes(Fq=cec_fluxes.Fq, Fc=cec_fluxes.Fc), cec_soln

    if cec_soln.r_ET <= 0:
        cec_soln.method = "cecw"
        cec_soln.valid_partition = False
        cec_soln.mssg = "CEC r_ET <= 0"
        return MassFluxes(Fq=cec_fluxes.Fq, Fc=cec_fluxes.Fc), cec_soln

    Fq = cec_fluxes.Fq
    Fc = cec_fluxes.Fc
    k = cec_soln.r_RP / cec_soln.r_ET
    if math.isclose(1.0 - k, 0.0, abs_tol=1e-12):
        cec_soln.method = "cecw"
        cec_soln.valid_partition = False
        cec_soln.mssg = "Singular r_RP / r_ET == 1"
        return MassFluxes(Fq=Fq, Fc=Fc), cec_soln

    Fqt = (Fc / wue - k * Fq) / (1.0 - k)
    Fqe = Fq - Fqt
    Fcp = wue * Fqt
    Fcr = Fc - Fcp
    fluxes = MassFluxes(Fq=Fq, Fqt=Fqt, Fqe=Fqe, Fc=Fc, Fcp=Fcp, Fcr=Fcr)
    isvalid, vmssg = _isvalid_partition(fluxes)
    soln = HFMethodSolution(
        method="cecw",
        r_ET=Fqe / Fqt if Fqt != 0 else np.nan,
        r_RP=Fcr / Fcp if Fcp != 0 else np.nan,
        frac_soil=cec_soln.frac_soil,
        frac_canopy=cec_soln.frac_canopy,
        Fqt_raw=cec_soln.Fqt_raw,
        Fqe_raw=cec_soln.Fqe_raw,
        Fcp_raw=cec_soln.Fcp_raw,
        Fcr_raw=cec_soln.Fcr_raw,
        valid_partition=isvalid,
        mssg=vmssg,
    )
    return fluxes, soln


def cea_partition_series(
    w,
    q,
    c,
    adjust_fluxes: bool = True,
    min_frac: float = 0.02,
    min_count: int = 10,
) -> Tuple[MassFluxes, HFMethodSolution]:
    """Conditional Eddy Accumulation (CEA) partitioning (Zahn et al., 2024).

    Extends CEC by including both updrafts and downdrafts:
    - Soil-like events: ``(w' > 0 & q' > 0 & c' > 0) | (w' < 0 & q' < 0 & c' < 0)``
    - Canopy-like events: ``(w' > 0 & q' > 0 & c' < 0) | (w' < 0 & q' < 0 & c' > 0)``
    """
    wp, qp, cp = _fluctuations(w, q, c)
    n = wp.size
    if n < 2:
        return MassFluxes(), HFMethodSolution(
            method="cea", valid_partition=False, mssg="Too few samples"
        )

    Fq = float(np.mean(wp * qp))
    Fc = float(np.mean(wp * cp))
    if Fq <= 0:
        return MassFluxes(Fq=Fq, Fc=Fc), HFMethodSolution(
            method="cea", valid_partition=False, mssg="Fq <= 0"
        )

    i_soil = ((wp > 0) & (qp > 0) & (cp > 0)) | (
        (wp < 0) & (qp < 0) & (cp < 0)
    )
    i_canopy = ((wp > 0) & (qp > 0) & (cp < 0)) | (
        (wp < 0) & (qp < 0) & (cp > 0)
    )
    n_soil = int(np.sum(i_soil))
    n_canopy = int(np.sum(i_canopy))
    frac_soil = n_soil / n
    frac_canopy = n_canopy / n

    ok, mssg = _check_sector_counts(n, n_soil, n_canopy, min_frac, min_count)
    if not ok:
        return MassFluxes(Fq=Fq, Fc=Fc), HFMethodSolution(
            method="cea",
            frac_soil=frac_soil,
            frac_canopy=frac_canopy,
            valid_partition=False,
            mssg=mssg,
        )

    Fqe_raw = float(np.sum(wp[i_soil] * qp[i_soil]) / n)
    Fqt_raw = float(np.sum(wp[i_canopy] * qp[i_canopy]) / n)
    Fcr_raw = float(np.sum(wp[i_soil] * cp[i_soil]) / n)
    Fcp_raw = float(np.sum(wp[i_canopy] * cp[i_canopy]) / n)

    if Fqt_raw <= 0 or Fcp_raw >= 0:
        return MassFluxes(Fq=Fq, Fc=Fc), HFMethodSolution(
            method="cea",
            frac_soil=frac_soil,
            frac_canopy=frac_canopy,
            Fqt_raw=Fqt_raw,
            Fqe_raw=Fqe_raw,
            Fcp_raw=Fcp_raw,
            Fcr_raw=Fcr_raw,
            valid_partition=False,
            mssg="Non-physical conditional accumulation sign",
        )

    r_ET = Fqe_raw / Fqt_raw
    r_RP = Fcr_raw / Fcp_raw

    if adjust_fluxes:
        fluxes = _fluxes_from_ratios(Fq, Fc, r_ET, r_RP)
    else:
        fluxes = MassFluxes(
            Fq=Fq, Fqt=Fqt_raw, Fqe=Fqe_raw, Fc=Fc, Fcp=Fcp_raw, Fcr=Fcr_raw
        )

    isvalid, vmssg = _isvalid_partition(fluxes)
    soln = HFMethodSolution(
        method="cea",
        r_ET=r_ET,
        r_RP=r_RP,
        frac_soil=frac_soil,
        frac_canopy=frac_canopy,
        Fqt_raw=Fqt_raw,
        Fqe_raw=Fqe_raw,
        Fcp_raw=Fcp_raw,
        Fcr_raw=Fcr_raw,
        valid_partition=isvalid,
        mssg=vmssg,
    )
    return fluxes, soln


def mrea_partition_series(
    w,
    q,
    c,
    adjust_fluxes: bool = True,
    min_frac: float = 0.02,
    min_count: int = 10,
    deadband: float = 0.0,
) -> Tuple[MassFluxes, HFMethodSolution]:
    """Modified Relaxed Eddy Accumulation (MREA) partitioning.

    Follows Thomas et al. (2008) and Zahn et al. (2022, 2024): computes
    relaxed eddy accumulation scaling factors ``beta_q`` and ``beta_c`` from
    the interval itself, then evaluates conditional updraft concentrations in
    soil (``w' > H*sigma_w, q' > 0, c' > 0``) and canopy
    (``w' > H*sigma_w, q' > 0, c' < 0``) octants relative to downdrafts
    (``w' < -H*sigma_w``).
    """
    wp, qp, cp = _fluctuations(w, q, c)
    n = wp.size
    if n < 2:
        return MassFluxes(), HFMethodSolution(
            method="mrea", valid_partition=False, mssg="Too few samples"
        )

    sigma_w = float(np.std(wp, ddof=1))
    Fq = float(np.mean(wp * qp))
    Fc = float(np.mean(wp * cp))
    if Fq <= 0 or sigma_w <= 0:
        return MassFluxes(Fq=Fq, Fc=Fc), HFMethodSolution(
            method="mrea", valid_partition=False, mssg="Fq <= 0 or sigma_w <= 0"
        )

    thresh = deadband * sigma_w
    up = wp > thresh
    dn = wp < -thresh
    n_up = int(np.sum(up))
    n_dn = int(np.sum(dn))
    if n_up < min_count or n_dn < min_count:
        return MassFluxes(Fq=Fq, Fc=Fc), HFMethodSolution(
            method="mrea",
            valid_partition=False,
            mssg="Insufficient updraft or downdraft samples",
        )

    q_up_all = float(np.mean(qp[up]))
    q_dn_all = float(np.mean(qp[dn]))
    c_up_all = float(np.mean(cp[up]))
    c_dn_all = float(np.mean(cp[dn]))

    dq_all = q_up_all - q_dn_all
    dc_all = c_up_all - c_dn_all
    if math.isclose(dq_all, 0.0, abs_tol=1e-15) or math.isclose(
        dc_all, 0.0, abs_tol=1e-15
    ):
        return MassFluxes(Fq=Fq, Fc=Fc), HFMethodSolution(
            method="mrea",
            valid_partition=False,
            mssg="Degenerate updraft-downdraft scalar difference",
        )

    beta_q = Fq / (sigma_w * dq_all)
    beta_c = Fc / (sigma_w * dc_all)

    i_soil = up & (qp > 0) & (cp > 0)
    i_canopy = up & (qp > 0) & (cp < 0)
    n_soil = int(np.sum(i_soil))
    n_canopy = int(np.sum(i_canopy))
    frac_soil = n_soil / n
    frac_canopy = n_canopy / n

    ok, mssg = _check_sector_counts(n, n_soil, n_canopy, min_frac, min_count)
    if not ok:
        return MassFluxes(Fq=Fq, Fc=Fc), HFMethodSolution(
            method="mrea",
            frac_soil=frac_soil,
            frac_canopy=frac_canopy,
            beta_q=beta_q,
            beta_c=beta_c,
            valid_partition=False,
            mssg=mssg,
        )

    # In MREA (Thomas et al., 2008; Zahn et al., 2022, 2024), relaxed eddy
    # accumulation replaces w' with beta * sigma_w over updraft scalar
    # fluctuations (referenced to the interval mean, i.e., s' = s - <s>):
    #   F_k = 2 * beta * sigma_w * (N_k / N_up) * mean(s' | k)
    # The factor of 2 reflects symmetric updraft/downdraft partitioning and
    # cancels identically in the ratios r_ET = Fqe_raw / Fqt_raw and
    # r_RP = Fcr_raw / Fcp_raw.
    Fqe_raw = float(2.0 * beta_q * sigma_w * np.sum(qp[i_soil]) / n_up)
    Fqt_raw = float(2.0 * beta_q * sigma_w * np.sum(qp[i_canopy]) / n_up)
    Fcr_raw = float(2.0 * beta_c * sigma_w * np.sum(cp[i_soil]) / n_up)
    Fcp_raw = float(2.0 * beta_c * sigma_w * np.sum(cp[i_canopy]) / n_up)

    if Fqt_raw <= 0 or Fqe_raw <= 0 or Fcp_raw >= 0:
        return MassFluxes(Fq=Fq, Fc=Fc), HFMethodSolution(
            method="mrea",
            frac_soil=frac_soil,
            frac_canopy=frac_canopy,
            beta_q=beta_q,
            beta_c=beta_c,
            Fqt_raw=Fqt_raw,
            Fqe_raw=Fqe_raw,
            Fcp_raw=Fcp_raw,
            Fcr_raw=Fcr_raw,
            valid_partition=False,
            mssg="Non-physical MREA conditional flux sign",
        )

    r_ET = Fqe_raw / Fqt_raw
    r_RP = Fcr_raw / Fcp_raw

    if adjust_fluxes:
        fluxes = _fluxes_from_ratios(Fq, Fc, r_ET, r_RP)
    else:
        fluxes = MassFluxes(
            Fq=Fq, Fqt=Fqt_raw, Fqe=Fqe_raw, Fc=Fc, Fcp=Fcp_raw, Fcr=Fcr_raw
        )

    isvalid, vmssg = _isvalid_partition(fluxes)
    soln = HFMethodSolution(
        method="mrea",
        r_ET=r_ET,
        r_RP=r_RP,
        frac_soil=frac_soil,
        frac_canopy=frac_canopy,
        beta_q=beta_q,
        beta_c=beta_c,
        Fqt_raw=Fqt_raw,
        Fqe_raw=Fqe_raw,
        Fcp_raw=Fcp_raw,
        Fcr_raw=Fcr_raw,
        valid_partition=isvalid,
        mssg=vmssg,
    )
    return fluxes, soln


def _resolve_hf_methods(
    method: Union[str, Sequence[str]]
) -> Tuple[str, ...]:
    if isinstance(method, str):
        methods = (method.lower(),)
    else:
        methods = tuple(m.lower() for m in method)
    for m in methods:
        if m not in HF_METHODS:
            raise ValueError(
                f"Unknown high-frequency method '{m}'. Choose from {HF_METHODS}."
            )
    return methods


def _interval_seconds_from_hfdata(hfdat: HFData, interval=None) -> float:
    if interval is not None:
        return float(pd.Timedelta(interval).total_seconds())
    idx = hfdat.dataframe.index
    if len(idx) >= 2:
        dt = (idx[-1] - idx[0]).total_seconds()
        step = (idx[1] - idx[0]).total_seconds()
        if dt > 0:
            return float(dt + max(step, 0.0))
    return 1800.0


def hf_partition(
    file_or_dir,
    method: Union[str, Sequence[str]] = "cea",
    time_sorted: bool = False,
    interval: Optional[str] = None,
    hfd_format=None,
    hfd_options: Optional[dict] = None,
    meas_wue=None,
    wue_options: Optional[dict] = None,
    part_options: Optional[dict] = None,
    site_id: Optional[str] = None,
    stdout: bool = False,
    verbose: bool = False,
) -> PartitionResult:
    """Run one or more high-frequency EC partitioning methods on raw tower data.

    Reuses Fluxpart's high-frequency reader, unit conversion, WPL external
    fluctuation correction, QC filtering, and (when needed by ``fvs`` or
    ``cecw``) leaf-level WUE estimation.

    Parameters
    ----------
    file_or_dir : str or list of str
        Path(s) to high-frequency EC data files or directories.
    method : str or sequence of str, optional
        One or more of ``{"fvs", "mrea", "cec", "cecw", "cea"}``.
        Default is ``"cea"``.
    interval : str, optional
        Pandas offset alias (e.g., ``"30min"``) or None to treat each file as
        one interval.
    hfd_format, hfd_options, meas_wue, wue_options, part_options : optional
        Same configuration dicts accepted by :func:`fluxpart.fvs_partition`.
        Additional keys accepted in ``part_options``: ``min_frac`` (default
        0.02), ``min_count`` (default 10), ``deadband`` (default 0.0 for MREA).
    site_id : str, optional
        Site identifier populated into the standardized output table.

    Returns
    -------
    :class:`~fluxpart.schema.PartitionResult`
    """
    methods = _resolve_hf_methods(method)
    needs_wue = any(m in ("fvs", "cecw") for m in methods)

    if hfd_format is None:
        hfd_format = deepcopy(HFD_FORMAT)
    elif isinstance(hfd_format, str) and hfd_format.upper() == "EC-TOA5":
        hfd_format = deepcopy(EC_TOA5)
    elif isinstance(hfd_format, str) and hfd_format.upper() == "EC-TOB1":
        hfd_format = deepcopy(EC_TOB1)
    elif isinstance(hfd_format, str) and hfd_format.upper() == "EC-GHG1":
        hfd_format = deepcopy(EC_GHG1)
    else:
        hfd_format = deepcopy(hfd_format)
        _validate_hfd_format(hfd_format)

    hfd_options = {**HFD_OPTIONS, **(hfd_options or {})}
    part_options = {**PART_OPTIONS, **(part_options or {})}
    min_frac = float(part_options.get("min_frac", 0.02))
    min_count = int(part_options.get("min_count", 10))
    deadband = float(part_options.get("deadband", 0.0))
    adjust_fluxes = bool(part_options.get("adjust_fluxes", True))

    unit_convert = hfd_format.pop("unit_convert", {})
    converters = {k: _converter_func(v, 0.0) for k, v in unit_convert.items()}
    temper_unit = hfd_format.pop("temper_unit").upper()
    if temper_unit in ("C", "CELSIUS"):
        converters["T"] = _converter_func(1.0, 273.15)
    hfd_format["converters"] = converters
    if "daytime" in part_options and isinstance(part_options["daytime"], str):
        part_options["daytime"] = _lookup(part_options["daytime"], 0, 1, 2)

    files = _files(file_or_dir)
    if not files:
        return PartitionResult(make_standard_df([]), meta={"methods": list(methods)})

    if time_sorted:
        sorted_files = files
    else:
        times = _peektime(files, **hfd_format)
        sorted_files = [f for _, f in sorted(zip(times, files))]

    reader = HFDataSource(sorted_files, **hfd_format).reader(interval=interval)
    std_rows = []
    diag_rows = []

    while True:
        try:
            hfdat = HFData(next(reader))
        except HFDataReadError as e:
            for m in methods:
                row = empty_standard_row(
                    method=m.upper(), site_id=site_id
                )
                row["failure_reason"] = str(e.args[0])
                row["qc_flag"] = 2
                std_rows.append(row)
            continue
        except StopIteration:
            break

        timestamp = hfdat.dataframe.index[0]
        date = timestamp.date()
        time_of_day = timestamp.time()
        dt_sec = _interval_seconds_from_hfdata(hfdat, interval=interval)

        nighttime = False
        if "daytime" in part_options:
            if callable(part_options["daytime"]):
                sunrise, sunset = part_options["daytime"](date)
            else:
                sunrise, sunset = part_options["daytime"]
            sunrise = pd.to_datetime(sunrise).time()
            sunset = pd.to_datetime(sunset).time()
            if interval:
                sunrise = (
                    pd.Timestamp.combine(date, sunrise)
                    - pd.Timedelta(interval)
                ).time()
            nighttime = time_of_day < sunrise or time_of_day > sunset

        try:
            hfdat, hfsum = _set_hfdata(hfdat, **hfd_options)
        except (TooFewDataError, FluxpartError) as e:
            for m in methods:
                row = empty_standard_row(
                    timestamp=timestamp,
                    method=m.upper(),
                    site_id=site_id,
                    interval_seconds=dt_sec,
                )
                row["failure_reason"] = str(e.args[0])
                row["qc_flag"] = 2
                std_rows.append(row)
            continue

        et_mm = float(mass_flux_to_mm(hfsum.cov_w_q, dt_sec))

        if nighttime and hfsum.cov_w_c >= 0:
            ns_fluxes = _set_all_fluxes_nonstomatal(hfsum)
            for m in methods:
                row = empty_standard_row(
                    timestamp=timestamp,
                    method=m.upper(),
                    site_id=site_id,
                    interval_seconds=dt_sec,
                    parameterization="nighttime_nonstomatal",
                )
                row["ET_raw_mm"] = et_mm
                row["T_mm"] = 0.0
                row["E_mm"] = et_mm
                row["T_fraction"] = 0.0
                row["T_fraction_raw"] = 0.0
                row["valid_input"] = True
                row["converged"] = True
                row["physically_plausible"] = et_mm >= 0
                row["qc_flag"] = 0
                std_rows.append(row)
                diag_rows.append(
                    {
                        "timestamp": timestamp,
                        "method": m.upper(),
                        **ns_fluxes,
                        "wue": np.nan,
                        "mssg": "Nighttime, fluxes all non-stomatal",
                    }
                )
            continue

        leaf_wue = WUE()
        wue_err = None
        if needs_wue:
            try:
                leaf_wue = _set_leaf_wue(
                    meas_wue,
                    wue_options,
                    part_options,
                    hfsum,
                    date,
                    timestamp,
                    temper_unit,
                )
            except (WUEError, TypeError, KeyError) as e:
                wue_err = str(e)

        w_vals = hfdat["w"].values
        q_vals = hfdat["q"].values
        c_vals = hfdat["c"].values

        for m in methods:
            row = empty_standard_row(
                timestamp=timestamp,
                method=m.upper(),
                site_id=site_id,
                interval_seconds=dt_sec,
                parameterization=f"adjust={adjust_fluxes}",
            )
            row["ET_raw_mm"] = et_mm
            row["valid_input"] = True

            if m in ("fvs", "cecw") and wue_err is not None:
                row["failure_reason"] = f"WUE error: {wue_err}"
                row["qc_flag"] = 2
                std_rows.append(row)
                continue

            if m == "fvs":
                fluxes, soln = fvspart_progressive(
                    w_vals, q_vals, c_vals, leaf_wue.wue, adjust_fluxes
                )
                valid = bool(soln.valid_partition)
                mssg = getattr(soln, "mssg", soln.fvsp_mssg) or ""
                extra = {"wave_lvl": soln.wave_lvl, "wue": leaf_wue.wue}
            elif m == "mrea":
                fluxes, soln = mrea_partition_series(
                    w_vals,
                    q_vals,
                    c_vals,
                    adjust_fluxes=adjust_fluxes,
                    min_frac=min_frac,
                    min_count=min_count,
                    deadband=deadband,
                )
                valid = bool(soln.valid_partition)
                mssg = soln.mssg
                extra = {
                    "r_ET": soln.r_ET,
                    "r_RP": soln.r_RP,
                    "frac_soil": soln.frac_soil,
                    "frac_canopy": soln.frac_canopy,
                    "beta_q": soln.beta_q,
                    "beta_c": soln.beta_c,
                }
            elif m == "cec":
                fluxes, soln = cec_partition_series(
                    w_vals,
                    q_vals,
                    c_vals,
                    adjust_fluxes=adjust_fluxes,
                    min_frac=min_frac,
                    min_count=min_count,
                )
                valid = bool(soln.valid_partition)
                mssg = soln.mssg
                extra = {
                    "r_ET": soln.r_ET,
                    "r_RP": soln.r_RP,
                    "frac_soil": soln.frac_soil,
                    "frac_canopy": soln.frac_canopy,
                }
            elif m == "cecw":
                fluxes, soln = cecw_partition_series(
                    w_vals,
                    q_vals,
                    c_vals,
                    leaf_wue.wue,
                    min_frac=min_frac,
                    min_count=min_count,
                )
                valid = bool(soln.valid_partition)
                mssg = soln.mssg
                extra = {
                    "r_ET": soln.r_ET,
                    "r_RP": soln.r_RP,
                    "frac_soil": soln.frac_soil,
                    "frac_canopy": soln.frac_canopy,
                    "wue": leaf_wue.wue,
                }
            else:  # cea
                fluxes, soln = cea_partition_series(
                    w_vals,
                    q_vals,
                    c_vals,
                    adjust_fluxes=adjust_fluxes,
                    min_frac=min_frac,
                    min_count=min_count,
                )
                valid = bool(soln.valid_partition)
                mssg = soln.mssg
                extra = {
                    "r_ET": soln.r_ET,
                    "r_RP": soln.r_RP,
                    "frac_soil": soln.frac_soil,
                    "frac_canopy": soln.frac_canopy,
                }

            t_mm = (
                float(mass_flux_to_mm(fluxes.Fqt, dt_sec))
                if np.isfinite(fluxes.Fqt)
                else np.nan
            )
            e_mm = (
                float(mass_flux_to_mm(fluxes.Fqe, dt_sec))
                if np.isfinite(fluxes.Fqe)
                else np.nan
            )
            t_frac_raw = (
                t_mm / et_mm
                if (np.isfinite(t_mm) and np.isfinite(et_mm) and et_mm > 0)
                else np.nan
            )
            plausible = bool(
                valid
                and np.isfinite(t_frac_raw)
                and (0.0 <= t_frac_raw <= 1.0)
            )
            row["T_mm"] = t_mm
            row["E_mm"] = e_mm
            row["T_fraction_raw"] = t_frac_raw
            row["T_fraction"] = (
                float(np.clip(t_frac_raw, 0.0, 1.0))
                if np.isfinite(t_frac_raw)
                else np.nan
            )
            row["converged"] = bool(np.isfinite(t_mm) and np.isfinite(e_mm))
            row["physically_plausible"] = plausible
            row["qc_flag"] = 0 if plausible else (1 if row["converged"] else 2)
            row["failure_reason"] = "" if plausible else mssg
            std_rows.append(row)

            all_flx = AllFluxes(
                **attr.asdict(fluxes), temper_kelvin=hfsum.T
            ).common_units()
            diag_rows.append(
                {
                    "timestamp": timestamp,
                    "method": m.upper(),
                    **all_flx,
                    **extra,
                    "mssg": mssg,
                }
            )
            if stdout and verbose:
                print(f"{timestamp} [{m.upper()}]: {mssg or 'OK'}")

    return PartitionResult(
        make_standard_df(std_rows),
        diagnostics=pd.DataFrame(diag_rows),
        meta={"methods": [m.upper() for m in methods], "site_id": site_id},
    )
