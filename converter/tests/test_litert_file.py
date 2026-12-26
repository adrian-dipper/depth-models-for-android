import os
import tempfile
import unittest

import litert_torch
import torch
import torch.nn as nn
import torch.nn.functional as F

import litert_file
from ai_edge_litert import schema_py_generated as schema


class Net(nn.Module):
    """A convolution, so that something is left to convert, and then the thing to look at."""

    def __init__(self, then):
        super().__init__()
        self.conv, self.then = nn.Conv2d(3, 4, 3, padding=1), then

    def forward(self, x):
        return self.then(self.conv(x))


def converted(then):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "net.tflite")
        litert_torch.convert(Net(then).eval(), (torch.rand(1, 3, 64, 64),)).export(path)
        return litert_file.read(path)


def in_steps(x):
    while x.shape[-1] > 1:
        x = F.avg_pool2d(x, 2, 2)
    return x


class ProblemsTest(unittest.TestCase):
    def test_an_average_over_everything_at_once_is_reported(self):
        for then in (lambda x: x.mean((2, 3), keepdim=True), lambda x: F.avg_pool2d(x, 64, 64)):
            found = litert_file.problems(converted(then))
            self.assertEqual(len(found), 1, found)
            self.assertIn("adds up 4096 points of the picture at once", found[0])

    def test_in_a_table_of_points_only_averages_over_the_points_are_reported(self):
        def table(x):
            return x.reshape(1, 8 * 8, 256)

        self.assertEqual(litert_file.problems(converted(lambda x: F.layer_norm(table(x), (256,)))), [])
        found = litert_file.problems(converted(lambda x: x.reshape(1, 256, 64).mean(1, keepdim=True)))
        self.assertIn("adds up 256 points of the picture at once", " ".join(found))

    def test_an_average_in_small_steps_is_fine(self):
        self.assertEqual(litert_file.problems(converted(in_steps)), [])

    def test_enlarging_with_aligned_corners_is_fine_but_not_with_half_pixels_too(self):
        model = converted(lambda x: F.interpolate(x, size=(90, 90), mode="bilinear", align_corners=True))
        resize = [o.builtinOptions for name, o, _ in litert_file.operations(model) if name == "RESIZE_BILINEAR"]
        self.assertEqual([(o.alignCorners, o.halfPixelCenters) for o in resize], [(True, False)])
        self.assertEqual(litert_file.problems(model), [])
        resize[0].halfPixelCenters = True
        self.assertIn("aligned corners and half pixels", litert_file.problems(model)[0])

    def test_a_refused_operation_and_five_dimensions_are_reported(self):
        found = " ".join(litert_file.problems(converted(lambda x: x.reshape(1, 2, 2, 64, 64).permute(0, 2, 1, 3, 4))))
        self.assertIn("more than four dimensions", found)
        model = converted(in_steps)
        model.operatorCodes[0].builtinCode = model.operatorCodes[0].deprecatedBuiltinCode = schema.BuiltinOperator.GATHER
        self.assertIn("refuses: GATHER.", " ".join(litert_file.problems(model)))


if __name__ == "__main__":
    unittest.main()
