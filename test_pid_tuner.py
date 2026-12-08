"""Run with: python -m unittest test_pid_tuner -v"""
import csv
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from pid import ArmModel, ArmPlant, PID_Controller
from pid_tuner import (Settings, simulate, export_csv, angle_limits,
                       plot_limits, clip_vertical_segments)


class SimulationTests(unittest.TestCase):
    def test_reference_is_independent_of_pid_and_feedback(self):
        for mode in ("五次平滑轨迹", "位置阶跃"):
            config = Settings(trajectory=mode)
            original = simulate(config)
            expected = [(s.time, s.q_ref, s.dq_ref) for s in original.samples]
            for changes in ({"kd": 0}, {"kd": 0.01}, {"kd": 0.1},
                            {"kp": 70, "ki": 20, "kd": 0.01},
                            {"noise": True, "filtering": False, "torque_limit": 2}):
                with self.subTest(mode=mode, changes=changes):
                    result = simulate(replace(config, **changes))
                    self.assertEqual(expected, [(s.time, s.q_ref, s.dq_ref)
                                                for s in result.samples])
        low_d = simulate(Settings(kd=0))
        original = simulate(Settings())
        self.assertGreater(max(s.q for s in low_d.samples),
                           max(s.q for s in original.samples))

    def test_pid_removes_most_gravity_offset(self):
        pid = simulate(Settings())
        pd = simulate(Settings(ki=0))
        self.assertLess(abs(pid.final_error_deg), 1)
        self.assertGreater(abs(pd.final_error_deg), 20)

    def test_torque_clamp_and_decomposition(self):
        result = simulate(Settings(torque_limit=2))
        self.assertGreater(result.saturation_percent, 0)
        for s in result.samples:
            self.assertLessEqual(abs(s.torque), 2)
            self.assertAlmostEqual(s.raw_torque, s.p_term+s.i_term+s.d_term)
            self.assertAlmostEqual(s.error, s.q_ref-s.q)

    def test_noise_is_reproducible(self):
        config = Settings(noise=True, total_time=1)
        self.assertEqual(simulate(config), simulate(config))
        self.assertTrue(any(s.q_meas != s.q for s in simulate(config).samples))

    def test_no_filter_uses_measured_velocity(self):
        result = simulate(Settings(noise=True, filtering=False, total_time=1))
        for s in result.samples:
            self.assertEqual(s.dq_filtered, s.dq_meas)

    def test_step_and_negative_target(self):
        result = simulate(Settings(trajectory="位置阶跃", target_deg=-60, total_time=1))
        self.assertEqual(result.samples[49].q_ref, 0)
        self.assertAlmostEqual(result.samples[50].q_ref, -math.pi/3)
        self.assertTrue(all(s.dq_ref == 0 for s in result.samples))

    def test_csv_matches_visible_simulation(self):
        result = simulate(Settings(total_time=1))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"export.csv"
            export_csv(result, path)
            with path.open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), len(result.samples))
            self.assertEqual(float(rows[-1]["q"]), result.samples[-1].q)
            self.assertEqual(float(rows[-1]["time"]), 1)

    def test_input_validation(self):
        for changes in ({"kp": -1}, {"ki": float("nan")}, {"duration": 0},
                        {"total_time": 61}, {"filter_tau": -1}, {"torque_limit": 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                simulate(replace(Settings(), **changes))

    def test_matches_original_controller_and_plant(self):
        config = Settings(total_time=1, filtering=False)
        result = simulate(config)
        controller = PID_Controller(config.kp, config.ki, config.kd, .01,
                                    config.torque_limit, config.integral_limit)
        plant = ArmPlant(ArmModel(1, 1, .5), .1, .01)
        q = v = 0
        for sample in result.samples:
            self.assertAlmostEqual(sample.q, q)
            self.assertAlmostEqual(sample.dq, v)
            u = controller.compute(sample.q_ref, sample.dq_ref, q, v)
            self.assertAlmostEqual(sample.torque, u)
            q, v = plant.calculate(u, q, v)


class PlotTests(unittest.TestCase):
    def test_angle_scale_is_independent_of_response(self):
        limits = angle_limits(Settings())
        for kd in (0, .01, .1, 5, 30):
            self.assertEqual(limits, angle_limits(Settings(kd=kd)))
        series = [("actual", [0, 1], [0, 90], "blue", False)]
        wild = [("actual", [0, 1], [-500, 500], "blue", False)]
        self.assertEqual(plot_limits(series, limits), plot_limits(wild, limits))
        self.assertNotEqual(plot_limits(series), plot_limits(wild))

    def test_negative_and_zero_targets_have_nonzero_axis_range(self):
        for target in (-90, 0, 90):
            lo, hi = angle_limits(Settings(target_deg=target))
            self.assertLess(lo, min(0, target))
            self.assertGreater(hi, max(0, target))

    def test_clipping_crosses_bounds_without_flattening_data(self):
        self.assertEqual(clip_vertical_segments([0, -10, 3, 20], 0, 10),
                         [[1, 0, 2, 10]])
        self.assertEqual(clip_vertical_segments([0, -10, 1, -5], 0, 10), [])
        self.assertEqual(clip_vertical_segments([0, 2, 1, 8], 0, 10), [[0, 2, 1, 8]])
        segments = clip_vertical_segments([0, 5, 1, -5, 2, -5, 3, 5], 0, 10)
        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0], [0, 5, .5, 0])
        self.assertEqual(segments[1], [2.5, 0, 3, 5])


if __name__ == "__main__":
    unittest.main()
