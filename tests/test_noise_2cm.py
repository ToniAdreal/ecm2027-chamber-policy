"""M26 noise-2cm sweep tool: grid constants and anchor table shape.

Full rollouts are exercised by running the tool itself; these tests pin
the grid so a silent config drift cannot change what M26 measures.
"""

import unittest

from tools.sweep_noise_2cm import ANCHOR_1CM, CONFIGS, SWEEP_SIGMAS_M, anchor_check


class TestNoise2cmGrid(unittest.TestCase):
    def test_grid_is_submission_config_vs_baseline(self):
        self.assertEqual(SWEEP_SIGMAS_M, (0.01, 0.02))
        self.assertEqual(
            CONFIGS,
            (("baseline w250", 250, None), ("cap4 w250 (submission)", 250, 4)),
        )

    def test_anchor_covers_every_config_alpha(self):
        self.assertEqual(len(ANCHOR_1CM), 4)
        for label, _window, _cap in CONFIGS:
            for alpha in (0.3, 0.5):
                self.assertIn((label, alpha), ANCHOR_1CM)

    def test_anchor_check_reports_missing_rows(self):
        lines = anchor_check([])
        self.assertEqual(len(lines), 4)
        self.assertTrue(all("MISSING" in line for line in lines))


if __name__ == "__main__":
    unittest.main()
