"""Offline CLI argument validation tests (no hardware probing)."""
import subprocess
import sys
import unittest
from pathlib import Path

PLANNER = Path(__file__).resolve().parents[1] / "experiments" / "plan_reachable_grid.py"


class PlannerCLITest(unittest.TestCase):
    def run_planner(self, *args):
        return subprocess.run(
            [sys.executable, str(PLANNER), *args], capture_output=True, text=True
        )

    def test_invalid_mfu(self):
        for value in ("0", "-0.1", "1.01", "nan", "inf"):
            with self.subTest(value=value):
                result = self.run_planner("--mfu", value)
                self.assertEqual(result.returncode, 2)
                self.assertIn("--mfu must be", result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertNotIn("Traceback", result.stderr)

    def test_invalid_peak(self):
        for value in ("0", "-1", "nan", "inf"):
            with self.subTest(value=value):
                result = self.run_planner("--peak-flops", value)
                self.assertEqual(result.returncode, 2)
                self.assertIn("--peak-flops must be", result.stderr)
                self.assertEqual(result.stdout, "")

    def test_underflow(self):
        result = self.run_planner("--peak-flops", "1e-300", "--mfu", "1e-300")
        self.assertEqual(result.returncode, 2)
        self.assertIn("underflow", result.stderr)

    def test_valid(self):
        result = self.run_planner("--mfu", "1", "--peak-flops", "1e12")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Reachable regime grid", result.stdout)


if __name__ == "__main__":
    unittest.main()
