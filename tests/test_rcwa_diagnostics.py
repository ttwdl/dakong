# -*- coding: utf-8 -*-

import unittest
from pathlib import Path

import numpy as np

from diagnostics_common import (
    ROOT,
    d_optimal_residual_codes,
    hole_count_regression,
)
from rcwa_common import rcwa_wavelength_nm


class DiagnosticMetricsTests(unittest.TestCase):
    def test_hole_count_regression_recovers_known_model(self):
        counts = np.array([0, 1, 4, 5], dtype=float)
        wavelengths = np.array([700.0, 800.0, 900.0])
        matrix = 0.2 + counts[:, None] * np.array([0.01, -0.02, 0.03])[None, :]
        metrics, residual, *_ = hole_count_regression(matrix, counts)
        self.assertAlmostEqual(metrics["r_squared"], 1.0, places=12)
        self.assertLess(np.max(np.abs(residual)), 1e-12)

    def test_current_5x5_library_regression_is_stable(self):
        phi_files = list((ROOT / "results" / "03_rcwa").glob("library_phi*5x5.npz"))
        geometry_file = ROOT / "results" / "01_geometry" / "library_geometry_5x5.npz"
        if not phi_files or not geometry_file.exists():
            self.skipTest("current generated 5x5 library is unavailable")
        full_files = [path for path in phi_files if "quick" not in path.name and "preview" not in path.name]
        with np.load(full_files[0]) as data, np.load(geometry_file) as geometry:
            codes = data["codes"].astype(int)
            self.assertEqual(geometry["grids"].shape[1:], (5, 5))
            metrics, residual, *_ = hole_count_regression(
                data["T00_into_substrate"], geometry["hole_counts"][codes]
            )
        self.assertGreater(metrics["r_squared"], 0.79)
        self.assertLess(metrics["r_squared"], 0.81)
        self.assertGreater(metrics["residual_effective_rank"], 20.0)

    def test_d_optimal_selection_is_deterministic(self):
        codes = np.arange(10)
        rng = np.random.default_rng(42)
        residual = rng.normal(size=(10, 6))
        first = d_optimal_residual_codes(codes, residual, count=5)
        second = d_optimal_residual_codes(codes, residual, count=5)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(set(first.tolist())), 5)


class RcwaCompatibilityTests(unittest.TestCase):
    def test_rayleigh_nudge_accepts_period_override(self):
        self.assertAlmostEqual(rcwa_wavelength_nm(750.0, period_nm=1500.0), 750.1)
        self.assertAlmostEqual(rcwa_wavelength_nm(700.0, period_nm=2100.0), 700.1)
        self.assertAlmostEqual(rcwa_wavelength_nm(850.0, period_nm=1500.0), 850.0)


if __name__ == "__main__":
    unittest.main()
