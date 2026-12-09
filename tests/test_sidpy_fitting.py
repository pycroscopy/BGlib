"""
Tests for BGlib.be.analysis.sidpy_fitting: SHO and loop fitting of band
excitation data with the generic sidpy fitter.
"""

import unittest

import numpy as np

from BGlib.be.analysis import sidpy_fitting as sf
from BGlib.be.analysis.utils import be_loop
from tests import beps_synthetic as synth


def _r2(y, model):
    y, model = np.asarray(y, float), np.asarray(model, float)
    return 1.0 - np.sum((y - model) ** 2) / np.sum((y - y.mean()) ** 2)


class TestModelFunctions(unittest.TestCase):
    def test_loop_model_matches_be_loop(self):
        dc = np.roll(synth.dc_cycle(), sf.loop_fit_roll(synth.dc_cycle()))
        expected = be_loop.loop_fit_function(dc, synth.TRUE_LOOP)
        np.testing.assert_allclose(sf.loop_fit_function(dc, *synth.TRUE_LOOP), expected)

    def test_loop_guess_matches_be_loop(self):
        dc = np.roll(synth.dc_cycle(), sf.loop_fit_roll(synth.dc_cycle()))
        loop = sf.loop_fit_function(dc, *synth.TRUE_LOOP)
        np.testing.assert_allclose(sf.generate_guess(dc, loop), be_loop.generate_guess(dc, loop))

    def test_parameter_labels(self):
        self.assertEqual(len(sf.LOOP_PARAMETER_LABELS), 9)
        self.assertEqual(sf.LOOP_PARAMETER_LABELS[2:4], ["coercive_left", "coercive_right"])
        self.assertEqual(len(sf.SHO_PARAMETER_LABELS), 4)


class TestLoopOrder(unittest.TestCase):
    def test_roll_starts_every_cycle_at_the_maximum_voltage(self):
        cycles = [
            [0, 4, 8, 4, 0, -4, -8, -4],  # starts at zero, going up
            [0, -4, -8, -4, 0, 4, 8, 4],  # starts at zero, going down
            [-8, -4, 0, 4, 8, 4, 0, -4],  # starts at the minimum
            [8, 4, 0, -4, -8, -4, 0, 4],  # already in model order
        ]
        for dc in cycles:
            rolled = np.roll(np.asarray(dc, float), sf.loop_fit_roll(dc))
            half = rolled.size // 2
            self.assertEqual(rolled[0], 8.0)
            self.assertTrue(np.all(np.diff(rolled[:half]) < 0), "first half must go from +V to -V")
            self.assertTrue(np.all(np.diff(rolled[half:]) > 0), "second half must go from -V to +V")

    def test_align_rolls_axis_and_loops_together(self):
        dc = synth.dc_cycle()
        loops = np.stack([synth.loop_on_axis(dc), 2.0 * synth.loop_on_axis(dc)])
        dc_fit, loops_fit, roll = sf.align_loop_trace(dc, loops)
        self.assertEqual(roll, sf.loop_fit_roll(dc))
        np.testing.assert_array_equal(dc_fit, np.roll(dc, roll))
        np.testing.assert_array_equal(loops_fit, np.roll(loops, roll, axis=-1))

    def test_align_honours_an_explicit_roll(self):
        dc = np.array([1.0, 2.0, -2.0, -1.0, 0.0])
        dc_fit, _, roll = sf.align_loop_trace(dc, np.arange(5.0), roll_steps=-2)
        self.assertEqual(roll, -2)
        np.testing.assert_array_equal(dc_fit, [-2.0, -1.0, 0.0, 1.0, 2.0])

    def test_align_rejects_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            sf.align_loop_trace([0.0, 1.0, 2.0], np.zeros((2, 4)))


class TestLoopFit(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.dc = synth.dc_cycle()
        clean = synth.loop_on_axis(self.dc)
        self.loops = clean[None, :] + 0.03 * rng.normal(size=(6, self.dc.size))

    def _fit(self, dc, loops, **kwargs):
        return np.asarray(sf.fit_beps_loops(loops, dc.tolist(), **kwargs)["parameters"])

    def test_fit_in_model_order_recovers_the_coercive_voltages(self):
        dc_fit, loops_fit, _ = sf.align_loop_trace(self.dc, self.loops)
        params = self._fit(dc_fit, loops_fit)
        self.assertEqual(params.shape, (6, 9))
        r2 = [_r2(y, sf.loop_fit_function(dc_fit, *p)) for y, p in zip(loops_fit, params)]
        self.assertGreater(np.median(r2), 0.99)
        np.testing.assert_allclose(np.median(params[:, 2]), synth.TRUE_LOOP[2], atol=0.3)
        np.testing.assert_allclose(np.median(params[:, 3]), synth.TRUE_LOOP[3], atol=0.3)
        self.assertGreater(np.median(params[:, 1]), 0, "the loop amplitude must come out positive")

    def test_starting_at_the_minimum_voltage_gives_a_poorer_fit(self):
        # Documents why align_loop_trace starts at the maximum: with the loop started
        # at the minimum the initial guess sits on the wrong branch.
        dc_fit, loops_fit, _ = sf.align_loop_trace(self.dc, self.loops)
        good = self._fit(dc_fit, loops_fit)
        r2_good = np.median(
            [_r2(y, sf.loop_fit_function(dc_fit, *p)) for y, p in zip(loops_fit, good)]
        )

        roll = -int(np.argmin(self.dc))
        dc_min, loops_min = np.roll(self.dc, roll), np.roll(self.loops, roll, axis=-1)
        poor = self._fit(dc_min, loops_min)
        r2_poor = np.median(
            [_r2(y, sf.loop_fit_function(dc_min, *p)) for y, p in zip(loops_min, poor)]
        )
        in_right_place = (
            (np.median(poor[:, 1]) > 0)
            and abs(np.median(poor[:, 2]) - synth.TRUE_LOOP[3]) < 0.3
            and abs(np.median(poor[:, 3]) - synth.TRUE_LOOP[2]) < 0.3
        )
        self.assertTrue(r2_poor < r2_good or in_right_place)

    def test_bounds_reach_the_fitter(self):
        dc_fit, loops_fit, _ = sf.align_loop_trace(self.dc, self.loops)
        inf = np.inf
        lower = [-inf, 0.0, -1.0, 1.0, -inf, -inf, -inf, -inf, -inf]
        upper = [inf, inf, 0.0, 2.0, inf, inf, inf, inf, inf]
        params = self._fit(dc_fit, loops_fit, lower_bounds=lower, upper_bounds=upper)
        self.assertTrue(np.all((params[:, 2] >= -1.0) & (params[:, 2] <= 0.0)))
        self.assertTrue(np.all((params[:, 3] >= 1.0) & (params[:, 3] <= 2.0)))

    def test_fit_does_not_depend_on_the_units_of_the_response(self):
        dc_fit, loops_fit, _ = sf.align_loop_trace(self.dc, self.loops)
        reference = self._fit(dc_fit, loops_fit)
        for factor in (1e-11, 1e6):
            scaled = self._fit(dc_fit, loops_fit * factor)
            # offset, amplitude and slope follow the units; the rest does not change
            np.testing.assert_allclose(
                scaled[:, [0, 1, 4]] / factor, reference[:, [0, 1, 4]], rtol=1e-3, atol=1e-3
            )
            np.testing.assert_allclose(scaled[:, 2:4], reference[:, 2:4], rtol=1e-3, atol=1e-3)

    def test_bounded_fit_works_on_loops_in_small_units(self):
        dc_fit, loops_fit, _ = sf.align_loop_trace(self.dc, self.loops)
        inf = np.inf
        factor = 1e-11
        lower = [-inf, 0.0, dc_fit.min(), dc_fit.min()] + [-inf] * 5
        upper = [inf, 5.0 * factor, dc_fit.max(), dc_fit.max()] + [inf] * 5
        params = self._fit(dc_fit, loops_fit * factor, lower_bounds=lower, upper_bounds=upper)
        r2 = [_r2(y, sf.loop_fit_function(dc_fit, *p)) for y, p in zip(loops_fit * factor, params)]
        self.assertGreater(np.median(r2), 0.99)
        self.assertTrue(np.all((params[:, 1] >= 0) & (params[:, 1] <= 5.0 * factor)))
        np.testing.assert_allclose(np.median(params[:, 2]), synth.TRUE_LOOP[2], atol=0.3)

    def test_covariance_is_returned_in_data_units(self):
        dc_fit, loops_fit, _ = sf.align_loop_trace(self.dc, self.loops)
        one = sf.fit_beps_loops(loops_fit[:2], dc_fit.tolist(), return_cov=True)
        big = sf.fit_beps_loops(loops_fit[:2] * 1e3, dc_fit.tolist(), return_cov=True)
        cov_one = np.asarray(one["covariance"]).reshape(2, 9, 9)
        cov_big = np.asarray(big["covariance"]).reshape(2, 9, 9)
        np.testing.assert_allclose(cov_big[:, 1, 1], cov_one[:, 1, 1] * 1e6, rtol=1e-2)
        np.testing.assert_allclose(cov_big[:, 2, 2], cov_one[:, 2, 2], rtol=1e-2)

    def test_bounds_of_the_wrong_length_are_refused(self):
        dc_fit, loops_fit, _ = sf.align_loop_trace(self.dc, self.loops)
        with self.assertRaises(Exception):
            self._fit(dc_fit, loops_fit, lower_bounds=[0.0, 0.0, 0.0, 0.0])

    def test_more_than_one_cycle_is_refused(self):
        dc = np.concatenate([self.dc, self.dc])
        with self.assertRaises(ValueError):
            sf.fit_beps_loops(np.zeros((2, dc.size)), dc.tolist())

    def test_spatial_dimensions_are_kept(self):
        dc_fit, loops_fit, _ = sf.align_loop_trace(self.dc, self.loops)
        result = sf.fit_beps_loops(loops_fit.reshape(2, 3, -1), dc_fit.tolist())
        self.assertEqual(result["parameter_shape"], [2, 3, 9])
        self.assertEqual(result["parameter_labels"], sf.LOOP_PARAMETER_LABELS)


class TestSHOFit(unittest.TestCase):
    def setUp(self):
        spectra, self.freq, self.dc = synth.beps_spectra(n_rows=1, n_cols=2)
        # (pixels, dc, frequency)
        self.data = np.transpose(spectra[..., 0], (0, 1, 3, 2)).reshape(-1, self.freq.size)

    def test_fit_recovers_resonance_and_quality_factor(self):
        result = sf.fit_sho_response(self.data, self.freq.tolist())
        params = np.asarray(result["parameters"])
        self.assertEqual(params.shape, (self.data.shape[0], 4))
        np.testing.assert_allclose(np.median(params[:, 1]), synth.RESONANCE_HZ, rtol=1e-3)
        np.testing.assert_allclose(np.median(np.abs(params[:, 2])), synth.QUALITY_FACTOR, rtol=0.1)
        self.assertEqual(result["parameter_labels"], sf.SHO_PARAMETER_LABELS)

    def test_real_and_imaginary_parts_can_be_passed_separately(self):
        together = np.asarray(sf.fit_sho_response(self.data[:4], self.freq.tolist())["parameters"])
        separate = np.asarray(
            sf.fit_sho_response(
                self.data[:4].real, self.freq.tolist(), imag_data=self.data[:4].imag
            )["parameters"]
        )
        np.testing.assert_allclose(together, separate)

    def test_real_data_without_imaginary_part_is_refused(self):
        with self.assertRaises(ValueError):
            sf.fit_sho_response(self.data.real, self.freq.tolist())

    def test_bounds_reach_the_fitter(self):
        inf = np.inf
        lower = [0.0, self.freq.min(), 50.0, -inf]
        upper = [inf, self.freq.max(), 100.0, inf]
        params = np.asarray(
            sf.fit_sho_response(
                self.data, self.freq.tolist(), lower_bounds=lower, upper_bounds=upper
            )["parameters"]
        )
        self.assertTrue(np.all(params[:, 0] >= 0))
        self.assertTrue(np.all((params[:, 2] >= 50.0) & (params[:, 2] <= 100.0)))


class TestProjection(unittest.TestCase):
    def test_projected_loop_has_one_value_per_dc_step(self):
        dc = synth.dc_cycle()
        response = synth.loop_on_axis(dc)
        projection = sf.project_piezoresponse_loop(
            dc, np.abs(response), np.where(response >= 0, 0.3, 0.3 + np.pi)
        )
        loop = np.asarray(projection["Projected Loop"], dtype=float)
        self.assertEqual(loop.shape, dc.shape)
        self.assertGreater(abs(np.corrcoef(loop, response)[0, 1]), 0.99)


if __name__ == "__main__":
    unittest.main()
