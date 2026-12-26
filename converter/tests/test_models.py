import os
import unittest

import numpy as np

from models import MODELS, interleave, nearness

ZIPDEPTH, SMALL, BASE = MODELS.values()


class ModelsTest(unittest.TestCase):
    def test_the_three_models_and_their_sizes(self):
        self.assertEqual(
            {m.id: (m.width, m.height) for m in MODELS.values()},
            {
                "zipdepth": (512, 896),
                "depth-anything-3-small": (504, 896),
                "depth-anything-3-base": (504, 896),
            },
        )

    def test_build_sh_knows_the_same_models(self):
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
        with open(os.path.join(root, "build.sh"), encoding="utf-8") as file:
            known = next(line for line in file if line.startswith("known="))
        self.assertEqual(known.strip(), f"known=({' '.join(MODELS)})")

    def test_quarters_are_interleaved(self):
        whole = np.arange(8 * 6, dtype=np.float32).reshape(8, 6)
        quarters = np.stack([whole[0::2, 0::2], whole[0::2, 1::2], whole[1::2, 0::2], whole[1::2, 1::2]])
        np.testing.assert_array_equal(interleave(quarters), whole)

    def test_large_values_of_zipdepth_are_near(self):
        whole = np.tile(np.linspace(1, 5, 100, dtype=np.float32), (100, 1))
        quarters = np.stack([whole[0::2, 0::2], whole[0::2, 1::2], whole[1::2, 0::2], whole[1::2, 1::2]])
        near = nearness(ZIPDEPTH, quarters)
        self.assertEqual((near[50, 0], near[50, 99]), (0, 1))

    def test_small_distances_are_near(self):
        for model in (SMALL, BASE):
            near = nearness(model, np.tile(np.linspace(1, 5, 100, dtype=np.float32), (1, 100, 1)))
            self.assertEqual((near[50, 0], near[50, 99]), (1, 0))

    def test_no_depth_gives_zeros(self):
        for model, shape in ((ZIPDEPTH, (4, 50, 50)), (SMALL, (1, 100, 100))):
            np.testing.assert_array_equal(nearness(model, np.ones(shape, np.float32)), np.zeros((100, 100)))


if __name__ == "__main__":
    unittest.main()
