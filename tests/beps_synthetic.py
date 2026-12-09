"""Synthetic band excitation data with known SHO and loop parameters, for tests."""

import numpy as np

from BGlib.be.analysis.sidpy_fitting import SHO_fit_flattened, loop_fit_function, loop_fit_roll

# offset, amplitude, coercive_left, coercive_right, slope, four branch coefficients
TRUE_LOOP = np.array([-1.0, 2.0, -2.0, 3.0, 0.02, 1.0, 1.5, 1.0, 1.5])
RESONANCE_HZ = 350e3
QUALITY_FACTOR = 120.0


def dc_cycle(n_steps=64, v_max=8.0):
    """One triangular DC cycle as an instrument writes it: 0 -> +V -> -V -> 0."""
    quarter = n_steps // 4
    up = np.linspace(0.0, v_max, quarter, endpoint=False)
    down = np.linspace(v_max, -v_max, 2 * quarter, endpoint=False)
    back = np.linspace(-v_max, 0.0, quarter, endpoint=False)
    return np.concatenate([up, down, back])


def loop_on_axis(dc, coefficients=TRUE_LOOP):
    """Evaluate the loop model on a DC axis given in acquisition order."""
    roll = loop_fit_roll(dc)
    model_order = loop_fit_function(np.roll(dc, roll), *coefficients)
    return np.roll(model_order, -roll)


def frequency_axis(n_bins=41):
    return np.linspace(RESONANCE_HZ - 15e3, RESONANCE_HZ + 15e3, n_bins)


def beps_spectra(n_rows=2, n_cols=2, n_cycles=1, noise=0.01, response_scale=1e-3, seed=0):
    """
    Complex BE spectra of shape (rows, cols, frequency, dc, cycle).

    The piezoresponse at every pixel follows ``TRUE_LOOP`` (times
    ``response_scale``). Returns ``(spectra, frequency, dc)``.
    """
    rng = np.random.default_rng(seed)
    dc = dc_cycle()
    freq = frequency_axis()
    response = response_scale * loop_on_axis(dc)
    spectra = np.zeros((n_rows, n_cols, freq.size, dc.size, n_cycles), dtype=complex)
    for step, value in enumerate(response):
        amplitude = abs(value) / QUALITY_FACTOR
        phase = 0.3 if value >= 0 else 0.3 + np.pi
        flat = SHO_fit_flattened(freq, amplitude, RESONANCE_HZ, QUALITY_FACTOR, phase)
        spectra[:, :, :, step, :] = (flat[: freq.size] + 1j * flat[freq.size :])[
            None, None, :, None
        ]
    scale = response_scale * noise
    spectra += scale * (rng.normal(size=spectra.shape) + 1j * rng.normal(size=spectra.shape))
    return spectra, freq, dc
