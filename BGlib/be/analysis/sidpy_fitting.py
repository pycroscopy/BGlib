"""
SHO and hysteresis-loop fitting of band excitation data with the sidpy fitter.

sidpy provides the generic, parallel least-squares fitter
(``sidpy.proc.fitter_refactor.SidpyFitterRefactor``).  This module holds the
band excitation specific parts that are handed to it: the SHO model, the
9-parameter loop model, their initial-guess functions, the projection of SHO
amplitude and phase into a piezoresponse loop, and the ordering of the loop
that the loop model needs.

Typical use::

    from BGlib.be.analysis.sidpy_fitting import (
        fit_sho_response, project_piezoresponse_loop, align_loop_trace, fit_beps_loops,
    )

    sho = fit_sho_response(spectra, frequency)              # complex spectra, last axis = frequency
    loop = project_piezoresponse_loop(dc, amplitude, phase)  # one pixel, one cycle
    dc_fit, loops_fit, roll = align_loop_trace(dc, loops)    # model order: start at the maximum voltage
    fit = fit_beps_loops(loops_fit, dc_fit)

Loop order
----------
``loop_fit_function`` fits ``coercive_left`` on the first half of the cycle and
``coercive_right`` on the second half, and ``generate_guess`` puts
``coercive_left`` below ``coercive_right``.  The cycle therefore has to start at
the maximum DC voltage, so that the first half is the branch swept from +V to
-V.  ``align_loop_trace`` puts a loop into this order.  A loop that starts at
the minimum voltage is fitted with the two coercive voltages exchanged and the
amplitude sign flipped, and with a poorer fit.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import sidpy as sid
from sidpy.proc.fitter_refactor import SidpyFitterRefactor

from .utils import be_loop
from .utils.sidpy_sho_fitter import SHO_fit_flattened

LOOP_PARAMETER_LABELS = [
    "offset",
    "amplitude",
    "coercive_left",
    "coercive_right",
    "slope",
    "nucleation_bias_1",
    "nucleation_bias_2",
    "nucleation_bias_3",
    "nucleation_bias_4",
]

SHO_PARAMETER_LABELS = ["amplitude", "resonance_frequency", "quality_factor", "phase"]


def loop_fit_function(vdc: Sequence[float], *coef_vec: float) -> np.ndarray:
    """
    Nine-parameter loop model, in the call form the sidpy fitter uses.

    This is ``BGlib.be.analysis.utils.be_loop.loop_fit_function`` with the
    coefficients passed as separate arguments.  ``vdc`` must hold one cycle in
    model order (see ``align_loop_trace``).
    """
    return be_loop.loop_fit_function(np.asarray(vdc).squeeze(), np.asarray(coef_vec, dtype=float))


def generate_guess(
    vdc: Sequence[float], pr_vec: Sequence[float], show_plots: bool = False
) -> np.ndarray:
    """Initial guess for the nine loop coefficients (``be_loop.generate_guess``)."""
    return be_loop.generate_guess(
        np.asarray(vdc).squeeze(), np.asarray(pr_vec), show_plots=show_plots
    )


def sho_guess_fn(freq_vec: Sequence[float], ydata: Sequence[complex]) -> list[float]:
    """Initial guess heuristic for SHO fitting."""
    ydata = np.asarray(ydata)
    amp_guess = np.abs(ydata)[np.argmax(np.abs(ydata))]
    phase_guess = np.angle(ydata)[np.argmax(np.abs(ydata))]
    w_guess = np.asarray(freq_vec)[np.argmax(np.abs(ydata))]

    q_values = [5, 10, 20, 50, 100, 200, 500]
    err_vals = []
    for q_val in q_values:
        p_test = [amp_guess / q_val, w_guess, q_val, phase_guess]
        func_out = SHO_fit_flattened(freq_vec, *p_test)
        complex_output = func_out[: len(func_out) // 2] + 1j * func_out[len(func_out) // 2 :]
        amp_output = np.abs(complex_output)
        err_vals.append(np.mean((amp_output - np.abs(ydata)) ** 2))

    q_guess = q_values[int(np.argmin(err_vals))]
    return [amp_guess / q_guess, w_guess, q_guess, phase_guess]


def _as_builtin(value: Any) -> Any:
    """Convert numpy-heavy structures to JSON-serializable builtins."""
    if isinstance(value, dict):
        return {str(key): _as_builtin(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_builtin(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _build_dataset(
    data: Sequence[Any],
    spectral_axis: Sequence[float],
    spectral_name: str,
    dataset_name: str,
    *,
    spectral_quantity: Optional[str] = None,
    spectral_units: Optional[str] = None,
) -> sid.Dataset:
    """Create a sidpy.Dataset assuming the last axis is the fitted spectral axis."""
    array = np.asarray(data)
    spectral_axis = np.asarray(spectral_axis)

    if array.ndim < 1:
        raise ValueError("Input data must have at least one dimension.")
    if array.shape[-1] != spectral_axis.size:
        raise ValueError(
            "The spectral axis length must match the size of the last data axis. "
            f"Received axis length {spectral_axis.size} and last axis {array.shape[-1]}."
        )

    dataset = sid.Dataset.from_array(array, title=dataset_name)
    for dim in range(array.ndim - 1):
        dataset.set_dimension(
            dim,
            sid.Dimension(
                np.arange(array.shape[dim]),
                name=f"position_{dim}",
                quantity=f"Position {dim}",
                units="a.u.",
                dimension_type="spatial",
            ),
        )
    dataset.set_dimension(
        array.ndim - 1,
        sid.Dimension(
            spectral_axis,
            name=spectral_name,
            quantity=spectral_quantity or spectral_name,
            units=spectral_units or "a.u.",
            dimension_type="spectral",
        ),
    )
    return dataset


def project_piezoresponse_loop(
    dc_voltage: Sequence[float],
    amplitude_vec: Sequence[float],
    phase_vec: Sequence[float],
) -> Dict[str, Any]:
    """
    Project SHO amplitude and phase of one cycle into a piezoresponse loop.

    Returns the dictionary of ``be_loop.projectLoop`` ("Projected Loop",
    "Rotation Matrix", "Centroid", "Geometric Area").
    """
    results = be_loop.projectLoop(
        np.asarray(dc_voltage, dtype=float).ravel().tolist(),
        np.asarray(amplitude_vec, dtype=float).ravel().tolist(),
        np.asarray(phase_vec, dtype=float).ravel().tolist(),
    )
    return dict(results)


def loop_fit_roll(dc_voltage: Sequence[float]) -> int:
    """
    Number of steps (for ``numpy.roll``) that puts one DC cycle into model
    order: the cycle starts at the maximum DC voltage.
    """
    dc = np.asarray(dc_voltage, dtype=float).reshape(-1)
    if dc.size == 0:
        return 0
    return -int(np.nanargmax(dc))


def align_loop_trace(
    dc_voltage: Sequence[float],
    loop_trace: Sequence[Any],
    roll_steps: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Rotate a loop (last axis = DC step) into the order the loop model expects.

    With ``roll_steps=None`` the cycle is rotated to start at the maximum DC
    voltage (see the module docstring).  Pass ``roll_steps`` to apply a known
    rotation, for example the one found for another branch of the same data.

    Returns the rotated DC axis, the rotated loops and the rotation used.
    """
    dc = np.asarray(dc_voltage, dtype=float).reshape(-1)
    trace = np.asarray(loop_trace, dtype=float)
    if dc.size != trace.shape[-1]:
        raise ValueError("dc_voltage and loop_trace must have matching last-axis lengths.")

    if roll_steps is None:
        roll_steps = loop_fit_roll(dc)
    else:
        roll_steps = int(roll_steps)
    return np.roll(dc, roll_steps), np.roll(trace, roll_steps, axis=-1), roll_steps


# The SHO quality factor is kept at or above this value by default.  Below
# Q = 1 the amplitude response has no resonance peak, and an unbounded fit can
# run off along a line where the amplitude grows as Q shrinks.
SHO_MIN_QUALITY_FACTOR = 1.0


def default_sho_bounds(frequency: Sequence[float]) -> tuple[list[float], list[float]]:
    """
    Default bounds of the SHO fit, in the order of ``SHO_PARAMETER_LABELS``.

    amplitude            >= 0  (a negative amplitude is the same response with
                         the phase shifted by pi)
    resonance_frequency  inside the measured band
    quality_factor       >= ``SHO_MIN_QUALITY_FACTOR``
    phase                not bounded.  Phase is periodic, so a fit bounded to
                         [-pi, pi] gets stuck on the bound whenever the true
                         phase lies near +/-pi.  It is left free during the fit
                         and wrapped into (-pi, pi] afterwards.

    Without these bounds a few percent of real spectra end in solutions with a
    negative quality factor and an amplitude orders of magnitude too large.
    Each of them is a spike in the loop built from the SHO amplitude.
    """
    freq = np.asarray(frequency, dtype=float)
    lower = [0.0, float(np.nanmin(freq)), SHO_MIN_QUALITY_FACTOR, -np.inf]
    upper = [np.inf, float(np.nanmax(freq)), np.inf, np.inf]
    return lower, upper


def default_loop_bounds(dc_voltage: Sequence[float]) -> tuple[list[float], list[float]]:
    """
    Default bounds of the loop fit, in the order of ``LOOP_PARAMETER_LABELS``:
    both coercive voltages stay inside the DC sweep, everything else is free.

    A coercive voltage outside the sweep was never measured.  Without this
    bound, loops that switch close to the ends of the sweep are fitted with
    coercive voltages far beyond it.
    """
    dc = np.asarray(dc_voltage, dtype=float)
    v_min, v_max = float(np.nanmin(dc)), float(np.nanmax(dc))
    lower = [-np.inf, -np.inf, v_min, v_min] + [-np.inf] * 5
    upper = [np.inf, np.inf, v_max, v_max] + [np.inf] * 5
    return lower, upper


def resolve_bounds(
    lower_bounds: Optional[Sequence[Optional[float]]],
    upper_bounds: Optional[Sequence[Optional[float]]],
    labels: Sequence[str],
    default_lower: Optional[Sequence[float]] = None,
    default_upper: Optional[Sequence[float]] = None,
) -> tuple[list[float], list[float]]:
    """
    Merge user bounds with the defaults and check them.

    Each side is ``None`` (keep all defaults) or a list with one entry per
    parameter in the order of ``labels``.  A ``None`` entry keeps the default
    for that parameter; pass ``-inf`` / ``inf`` to remove a default bound.
    Parameters without a bound come back as ``-inf`` / ``inf``.

    Raises ``ValueError`` when a list has the wrong length, holds something
    that is not a number, or when a lower bound is not below its upper bound.
    """
    n = len(labels)

    def one_side(values, defaults, fill, name):
        out = [float(v) for v in defaults] if defaults is not None else [fill] * n
        if values is None:
            return out
        if isinstance(values, (str, bytes)) or not hasattr(values, "__len__"):
            raise ValueError(
                f"{name} must be a list with {n} values, one per fit parameter "
                f"({', '.join(labels)})."
            )
        if len(values) != n:
            raise ValueError(
                f"{name} must have {n} values, one per fit parameter "
                f"({', '.join(labels)}); got {len(values)}."
            )
        for index, value in enumerate(values):
            if value is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"{name}[{index}] ({labels[index]}) is not a number: {value!r}."
                ) from None
            if np.isnan(number):
                raise ValueError(f"{name}[{index}] ({labels[index]}) is NaN.")
            out[index] = number
        return out

    lower = one_side(lower_bounds, default_lower, -np.inf, "lower_bounds")
    upper = one_side(upper_bounds, default_upper, np.inf, "upper_bounds")
    bad = [
        f"{labels[i]} (lower {lower[i]:g}, upper {upper[i]:g})"
        for i in range(n)
        if not lower[i] < upper[i]
    ]
    if bad:
        raise ValueError(
            "Each lower bound must be smaller than its upper bound. Check: " + "; ".join(bad) + "."
        )
    return lower, upper


def _json_bounds(bounds: Sequence[float]) -> list[Optional[float]]:
    """Bounds for a JSON payload: ``None`` where there is no bound."""
    return [float(v) if np.isfinite(v) else None for v in bounds]


def wrap_phase(phase: Any) -> np.ndarray:
    """Wrap phase values (radians) into (-pi, pi]."""
    return np.pi - np.mod(np.pi - np.asarray(phase, dtype=float), 2.0 * np.pi)


# Loop parameters that carry the units of the response: offset, amplitude, slope.
_RESPONSE_SCALED = (0, 1, 4)


def loop_response_scale(loops: Sequence[Any]) -> float:
    """
    Factor that brings a set of loops (last axis = DC step) to order one.

    The loop fit is sensitive to the size of the numbers.  The bounded solver
    of ``scipy.optimize.least_squares`` stops on an absolute gradient tolerance
    (1e-8), so loops stored in small units (metres, for example) meet it before
    the first step and the "fit" returns the initial guess.  ``fit_beps_loops``
    multiplies the loops by this factor before fitting and converts the result
    back, so callers do not have to rescale their data.
    """
    arr = np.asarray(loops, dtype=float)
    if arr.size == 0:
        return 1.0
    with np.errstate(all="ignore"):
        span = np.nanmax(arr, axis=-1) - np.nanmin(arr, axis=-1)
    span = np.asarray(span)[np.isfinite(span) & (span > 0)]
    if span.size == 0:
        return 1.0
    return float(1.0 / np.median(span))


def _scale_loop_bound(bound: Any, scale: float) -> Any:
    """Express a loop bound given in data units in the units of ``data * scale``."""
    if bound is None:
        return None
    values = np.array(bound, dtype=float).ravel()
    if values.size == 1:
        values = np.full(len(LOOP_PARAMETER_LABELS), values[0])
    if values.size == len(LOOP_PARAMETER_LABELS):
        values[list(_RESPONSE_SCALED)] *= scale
    return values.tolist()


def _unscale_loop_parameters(parameters: Any, scale: float) -> np.ndarray:
    """Convert loop parameters fitted on ``data * scale`` back to data units."""
    arr = np.array(parameters, dtype=float)
    arr[..., list(_RESPONSE_SCALED)] /= scale
    return arr


def _unscale_loop_covariance(covariance: Any, scale: float) -> np.ndarray:
    """Convert the covariance of loop parameters fitted on ``data * scale`` to data units."""
    n = len(LOOP_PARAMETER_LABELS)
    arr = np.array(covariance, dtype=float)
    factor = np.ones(n)
    factor[list(_RESPONSE_SCALED)] = 1.0 / scale
    if arr.ndim >= 2 and arr.shape[-2:] == (n, n):
        return arr * np.outer(factor, factor)
    if arr.ndim >= 1 and arr.shape[-1] == n * n:
        return arr * np.outer(factor, factor).ravel()
    return arr


def _package_result(result: Any) -> Dict[str, Any]:
    """Normalize fitter outputs into a JSON-friendly payload."""
    if isinstance(result, tuple):
        params_dataset, cov_dataset = result
    else:
        params_dataset, cov_dataset = result, None

    payload = {
        "parameters": np.asarray(params_dataset).tolist(),
        "parameter_shape": list(params_dataset.shape),
        "parameter_metadata": _as_builtin(params_dataset.metadata),
    }
    if cov_dataset is not None:
        payload["covariance"] = np.asarray(cov_dataset).tolist()
        payload["covariance_shape"] = list(cov_dataset.shape)
        payload["covariance_metadata"] = _as_builtin(cov_dataset.metadata)
    return payload


def _parameter_stats_summary(
    parameters: Sequence[Any], parameter_labels: Sequence[str]
) -> Dict[str, Any]:
    """Summarize a parameter map with per-parameter descriptive statistics."""
    params = np.asarray(parameters, dtype=float)
    if params.ndim < 1:
        return {
            "shape": list(params.shape),
            "parameter_labels": list(parameter_labels),
        }

    labels = list(parameter_labels)
    summary = {
        "shape": list(params.shape),
        "parameter_labels": labels,
        "statistics": [],
    }
    for index, label in enumerate(labels[: params.shape[-1]]):
        values = params[..., index].reshape(-1)
        summary["statistics"].append(
            {
                "label": label,
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "std": float(np.std(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
        )
    return summary


def _validate_single_cycle_dc_voltage(dc_voltage: Sequence[Any]) -> None:
    """Ensure the loop input contains one forward branch and one reverse branch."""
    dc = np.asarray(dc_voltage, dtype=float).reshape(-1)
    if dc.size < 3:
        return

    diffs = np.diff(dc)
    diffs = diffs[np.abs(diffs) > np.finfo(float).eps]
    if diffs.size == 0:
        return

    signs = np.sign(diffs)
    sign_changes = np.count_nonzero(signs[1:] * signs[:-1] < 0)
    if sign_changes > 2:
        raise ValueError(
            "BEPS loop fitting expects one cycle with a single forward branch and a single "
            "reverse branch. Provide one cycle at a time."
        )


def fit_beps_loops(
    data: Sequence[Any],
    dc_voltage: Sequence[float],
    *,
    use_kmeans: bool = False,
    n_clusters: int = 6,
    return_cov: bool = False,
    loss: str = "linear",
    f_scale: float = 1.0,
    lower_bounds: Optional[Sequence[Optional[float]]] = None,
    upper_bounds: Optional[Sequence[Optional[float]]] = None,
    chunks: Any = "auto",
    dataset_name: str = "beps_loop_data",
) -> Dict[str, Any]:
    """
    Fit BEPS loop data where the last axis contains the loop trace.

    ``data`` and ``dc_voltage`` must hold one cycle in model order (see
    ``align_loop_trace``).  ``lower_bounds`` / ``upper_bounds`` are lists of
    nine values in the order of ``LOOP_PARAMETER_LABELS``.  A ``None`` entry
    keeps the default for that parameter (see ``default_loop_bounds``: the
    coercive voltages stay inside the DC sweep); pass ``-inf`` / ``inf`` to
    remove a bound.  Offset, amplitude and slope bounds are in the units of
    ``data``.  The bounds used are returned as ``lower_bounds`` /
    ``upper_bounds`` (``None`` = no bound).

    The loops are brought to order one for the fit and the fitted parameters
    are converted back to the units of ``data`` (see ``loop_response_scale``).
    The factor used is returned as ``response_scale``.
    """
    _validate_single_cycle_dc_voltage(dc_voltage)
    loops = np.asarray(data, dtype=float)
    scale = loop_response_scale(loops)
    lower, upper = resolve_bounds(
        lower_bounds, upper_bounds, LOOP_PARAMETER_LABELS, *default_loop_bounds(dc_voltage)
    )
    lower_bounds = _scale_loop_bound(lower, scale)
    upper_bounds = _scale_loop_bound(upper, scale)
    dataset = _build_dataset(
        loops * scale,
        dc_voltage,
        "DC Offset",
        dataset_name,
        spectral_quantity="Voltage",
        spectral_units="Volts",
    )
    fitter = SidpyFitterRefactor(
        dataset,
        loop_fit_function,
        generate_guess,
        ind_dims=(dataset.ndim - 1,),
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
    )
    fitter.setup_calc(chunks=chunks)
    result = fitter.do_fit(
        use_kmeans=use_kmeans,
        n_clusters=n_clusters,
        return_cov=return_cov,
        loss=loss,
        f_scale=f_scale,
        fit_parameter_labels=LOOP_PARAMETER_LABELS,
    )
    payload = _package_result(result)
    payload["parameters"] = _unscale_loop_parameters(payload["parameters"], scale).tolist()
    if "covariance" in payload:
        payload["covariance"] = _unscale_loop_covariance(payload["covariance"], scale).tolist()
    payload["response_scale"] = scale
    payload["lower_bounds"] = _json_bounds(lower)
    payload["upper_bounds"] = _json_bounds(upper)
    payload["parameter_labels"] = LOOP_PARAMETER_LABELS
    payload["fit_kind"] = "beps_loop"
    return payload


def fit_sho_response(
    real_data: Sequence[Any],
    frequency: Sequence[float],
    *,
    imag_data: Optional[Sequence[Any]] = None,
    use_kmeans: bool = False,
    n_clusters: int = 10,
    return_cov: bool = False,
    loss: str = "linear",
    f_scale: float = 1.0,
    lower_bounds: Optional[Sequence[Optional[float]]] = None,
    upper_bounds: Optional[Sequence[Optional[float]]] = None,
    chunks: Any = "auto",
    dataset_name: str = "sho_response_data",
) -> Dict[str, Any]:
    """
    Fit SHO response data where the last axis contains the frequency sweep.

    ``lower_bounds`` / ``upper_bounds`` are lists of four values in the order
    of ``SHO_PARAMETER_LABELS``.  A ``None`` entry keeps the default for that
    parameter (see ``default_sho_bounds``); pass ``-inf`` / ``inf`` to remove a
    bound.  When the phase has no bound it is wrapped into (-pi, pi] after the
    fit.  The bounds used are returned as ``lower_bounds`` / ``upper_bounds``
    (``None`` = no bound).
    """
    real_array = np.asarray(real_data)
    if imag_data is None:
        if not np.iscomplexobj(real_array):
            raise ValueError(
                "Pass complex-valued data or provide imag_data separately for SHO fitting."
            )
        complex_array = real_array
    else:
        imag_array = np.asarray(imag_data)
        if imag_array.shape != real_array.shape:
            raise ValueError("real_data and imag_data must have the same shape.")
        complex_array = real_array + 1j * imag_array

    dataset = _build_dataset(
        complex_array,
        frequency,
        "Frequency",
        dataset_name,
        spectral_quantity="Frequency",
        spectral_units="Hz",
    )
    lower, upper = resolve_bounds(
        lower_bounds, upper_bounds, SHO_PARAMETER_LABELS, *default_sho_bounds(frequency)
    )
    fitter = SidpyFitterRefactor(
        dataset,
        SHO_fit_flattened,
        sho_guess_fn,
        ind_dims=(dataset.ndim - 1,),
        lower_bounds=lower,
        upper_bounds=upper,
    )
    fitter.setup_calc(chunks=chunks)
    result = fitter.do_fit(
        use_kmeans=use_kmeans,
        n_clusters=n_clusters,
        return_cov=return_cov,
        loss=loss,
        f_scale=f_scale,
        fit_parameter_labels=SHO_PARAMETER_LABELS,
    )
    payload = _package_result(result)
    if not (np.isfinite(lower[3]) or np.isfinite(upper[3])):
        # A free phase comes back with arbitrary multiples of 2*pi added.
        parameters = np.array(payload["parameters"], dtype=float)
        parameters[..., 3] = wrap_phase(parameters[..., 3])
        payload["parameters"] = parameters.tolist()
    payload["lower_bounds"] = _json_bounds(lower)
    payload["upper_bounds"] = _json_bounds(upper)
    payload["parameter_labels"] = SHO_PARAMETER_LABELS
    payload["fit_kind"] = "sho"
    return payload


def _r2_score(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """Compute a simple R^2 score without depending on scikit-learn."""
    true = np.asarray(y_true, dtype=float).reshape(-1)
    pred = np.asarray(y_pred, dtype=float).reshape(-1)
    if true.size == 0:
        return float("nan")
    ss_res = float(np.sum((true - pred) ** 2))
    ss_tot = float(np.sum((true - np.mean(true)) ** 2))
    if ss_tot == 0.0:
        return 1.0
    return 1.0 - (ss_res / ss_tot)


def _branch_r2_scores(
    dc_voltage: Sequence[Any], y_true: Sequence[Any], y_pred: Sequence[Any]
) -> Dict[str, float]:
    """Compute R^2 scores for the increasing and decreasing halves of a loop."""
    dc = np.asarray(dc_voltage, dtype=float).reshape(-1)
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if dc.size != true.shape[-1] or dc.size != pred.shape[-1]:
        raise ValueError("dc_voltage, y_true, and y_pred must have matching last-axis lengths.")
    if dc.size < 2:
        return {
            "increasing_branch_r2": float("nan"),
            "decreasing_branch_r2": float("nan"),
        }

    half = dc.size // 2
    first_dc = dc[:half]
    second_dc = dc[half:]
    first_true = true[..., :half]
    first_pred = pred[..., :half]
    second_true = true[..., half:]
    second_pred = pred[..., half:]

    first_score = _r2_score(first_true, first_pred)
    second_score = _r2_score(second_true, second_pred)

    first_slope = float(np.mean(np.diff(first_dc))) if first_dc.size > 1 else 0.0
    second_slope = float(np.mean(np.diff(second_dc))) if second_dc.size > 1 else 0.0
    if first_slope >= second_slope:
        increasing_score, decreasing_score = first_score, second_score
    else:
        increasing_score, decreasing_score = second_score, first_score

    return {
        "increasing_branch_r2": float(increasing_score),
        "decreasing_branch_r2": float(decreasing_score),
    }


__all__ = [
    "LOOP_PARAMETER_LABELS",
    "SHO_PARAMETER_LABELS",
    "SHO_fit_flattened",
    "align_loop_trace",
    "default_loop_bounds",
    "default_sho_bounds",
    "fit_beps_loops",
    "fit_sho_response",
    "generate_guess",
    "loop_fit_function",
    "loop_fit_roll",
    "loop_response_scale",
    "project_piezoresponse_loop",
    "resolve_bounds",
    "sho_guess_fn",
    "wrap_phase",
]
