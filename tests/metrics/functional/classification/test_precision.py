# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest

import numpy as np
import torch
from sklearn.metrics import precision_score
from torcheval.metrics.functional import (
    binary_precision,
    multiclass_precision as my_precision,
)
from torcheval.utils.test_utils.metric_class_tester import BATCH_SIZE


class TestBinaryPrecision(unittest.TestCase):
    def _test_binary_precision_with_input(
        self,
        input: torch.Tensor,
        target: torch.Tensor,
        threshold: float = 0.5,
    ) -> None:
        input_np = np.where(input.numpy() < threshold, 0, 1)
        target_np = target.squeeze().numpy()
        sklearn_result = torch.tensor(precision_score(target_np, input_np)).to(
            torch.float32
        )

        torch.testing.assert_close(
            binary_precision(input, target, threshold=threshold),
            sklearn_result,
            equal_nan=True,
            atol=1e-8,
            rtol=1e-5,
        )

    def test_binary_precision(self) -> None:
        num_classes = 2
        input = torch.randint(high=num_classes, size=(BATCH_SIZE,))
        target = torch.randint(high=num_classes, size=(BATCH_SIZE,))

        self._test_binary_precision_with_input(input, target)

    def test_binary_precision_threshold(self) -> None:
        num_classes = 2
        input = torch.rand(size=(BATCH_SIZE,))
        target = torch.randint(high=num_classes, size=(BATCH_SIZE,))
        self._test_binary_precision_with_input(input, target, threshold=0)

        self._test_binary_precision_with_input(input, target, threshold=0.2)

        self._test_binary_precision_with_input(input, target, threshold=0.8)

        self._test_binary_precision_with_input(input, target, threshold=1)

        self._test_binary_precision_with_input(input, target, threshold=2)

    def test_binary_precision_with_rounding(self) -> None:
        num_classes = 2
        input = torch.rand(size=(BATCH_SIZE,))
        target = torch.randint(high=num_classes, size=(BATCH_SIZE,))

        self._test_binary_precision_with_input(input, target)

    def test_binary_precision_invalid_input(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "The `input` and `target` should have the same dimensions, "
            r"got shapes torch.Size\(\[4, 2\]\) and torch.Size\(\[3\]\).",
        ):
            binary_precision(torch.rand(4, 2), torch.rand(3))

    def test_binary_target_values(self) -> None:
        cases = [
            (torch.tensor([1, 2, 2, 1]), torch.tensor([1, 2, 1, 1])),
            (torch.tensor([0.0, 1.0]), torch.tensor([2, 1])),
            (torch.ones(2), torch.tensor([0j, 1 + 0j])),
            (torch.empty(0), torch.empty(0, dtype=torch.complex64)),
        ]
        for bad in (-1, 0.5, float("nan"), float("inf"), -float("inf")):
            cases.append((torch.ones(3), torch.tensor([0, bad, 1])))
        for input, target in cases:
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, r"`target`.*0 or 1"):
                    binary_precision(input, target, threshold=0.5)

    def test_binary_target_compatibility(self) -> None:
        input = torch.tensor([-2.0, 0.5, 2.0, 0.49])
        for dtype in (
            torch.bool,
            torch.int32,
            torch.int64,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            with self.subTest(dtype=dtype):
                target = torch.tensor([0, 1, 0, 1], dtype=dtype)
                expected_dtype = (
                    dtype if dtype.is_floating_point else torch.get_default_dtype()
                )
                torch.testing.assert_close(
                    binary_precision(input, target, threshold=0.5),
                    torch.tensor(0.5, dtype=expected_dtype),
                )

        torch.testing.assert_close(
            binary_precision(torch.empty(0), torch.empty(0)), torch.tensor(0.0)
        )
        torch.testing.assert_close(
            binary_precision(
                torch.tensor([float("nan")]), torch.tensor([1]), threshold=0.5
            ),
            torch.tensor(1.0),
        )

    def test_binary_target_meta(self) -> None:
        result = binary_precision(
            torch.empty(2, device="meta"), torch.empty(2, device="meta")
        )
        self.assertEqual(result.device.type, "meta")
        self.assertEqual(result.shape, ())


class TestMulticlassPrecision(unittest.TestCase):
    def _test_precision_with_input(
        self,
        input: torch.Tensor,
        target: torch.Tensor,
        num_classes: int | None = None,
        average: str | None = "micro",
    ) -> None:
        if num_classes is None:
            if average == "micro":
                my_compute_result = my_precision(input, target)
            else:
                my_compute_result = my_precision(input, target, average=average)
        else:
            if average == "micro":
                my_compute_result = my_precision(input, target, num_classes=num_classes)
            else:
                my_compute_result = my_precision(
                    input, target, num_classes=num_classes, average=average
                )
        target = target.squeeze().flatten()
        input_squeezed = input.squeeze()
        input_label_ids = (
            torch.argmax(input_squeezed, dim=1)
            if input_squeezed.ndim == 2
            else input_squeezed
        )
        input = input_label_ids.flatten()
        compute_result = torch.tensor(
            precision_score(target, input, average=average)
        ).to(torch.float32)
        if my_compute_result.shape != compute_result.shape:
            compute_result = torch.from_numpy(
                np.append(compute_result.numpy(), 0.0)
            ).to(torch.float32)
        torch.testing.assert_close(
            my_compute_result,
            compute_result,
            equal_nan=True,
            atol=1e-8,
            rtol=1e-5,
        )

    def test_precision_base(self) -> None:
        num_classes = 4
        input = torch.randint(high=num_classes, size=(BATCH_SIZE,))
        target = torch.randint(high=num_classes, size=(BATCH_SIZE,))
        self._test_precision_with_input(input, target)

        input = torch.rand(BATCH_SIZE, num_classes)
        self._test_precision_with_input(input, target)

    def test_precision_average(self) -> None:
        num_classes = 4
        input = torch.randint(high=num_classes, size=(BATCH_SIZE,))
        target = torch.randint(high=num_classes, size=(BATCH_SIZE,))
        self._test_precision_with_input(
            input, target, num_classes=num_classes, average=None
        )
        input = torch.rand(BATCH_SIZE, num_classes)
        self._test_precision_with_input(
            input, target, num_classes=num_classes, average="macro"
        )
        input = torch.rand(BATCH_SIZE, num_classes)
        self._test_precision_with_input(
            input, target, num_classes=num_classes, average="weighted"
        )

    def test_precision_label_not_exist(self) -> None:
        num_classes = 4
        input = torch.randint(high=num_classes, size=(BATCH_SIZE,))
        target = torch.randint(high=num_classes - 1, size=(BATCH_SIZE,))
        self._test_precision_with_input(input, target)

        input = torch.randint(high=num_classes - 1, size=(BATCH_SIZE,))
        target = torch.randint(high=num_classes, size=(BATCH_SIZE,))
        self._test_precision_with_input(input, target)

        input = torch.randint(high=num_classes - 1, size=(BATCH_SIZE,))
        target = torch.randint(high=num_classes, size=(BATCH_SIZE,))
        self._test_precision_with_input(
            input, target, num_classes=num_classes, average=None
        )

        input = torch.randint(high=num_classes - 1, size=(BATCH_SIZE,))
        target = torch.randint(high=num_classes - 1, size=(BATCH_SIZE,))
        self._test_precision_with_input(
            input, target, num_classes=num_classes, average=None
        )

    def test_precision_invalid_input(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "`average` was not in the allowed value of .*, got gaussian."
        ):
            my_precision(
                torch.randint(high=4, size=(BATCH_SIZE,)),
                torch.randint(high=4, size=(BATCH_SIZE,)),
                num_classes=4,
                average="gaussian",
            )

        with self.assertRaisesRegex(
            ValueError,
            r"num_classes should be a positive number when average=None. "
            r"Got num_classes=None",
        ):
            my_precision(
                torch.randint(high=4, size=(BATCH_SIZE,)),
                torch.randint(high=4, size=(BATCH_SIZE,)),
                average=None,
            )

        with self.assertRaisesRegex(
            ValueError,
            "The `input` and `target` should have the same first dimension, "
            r"got shapes torch.Size\(\[4, 2\]\) and torch.Size\(\[3\]\).",
        ):
            my_precision(torch.rand(4, 2), torch.rand(3), num_classes=2)

        with self.assertRaisesRegex(
            ValueError,
            "target should be a one-dimensional tensor, "
            r"got shape torch.Size\(\[3, 2\]\).",
        ):
            my_precision(torch.rand(3, 2), torch.rand(3, 2), num_classes=2)

        with self.assertRaisesRegex(
            ValueError,
            r"input should have shape of \(num_sample,\) or \(num_sample, num_classes\), "
            r"got torch.Size\(\[3, 2, 2\]\).",
        ):
            my_precision(torch.rand(3, 2, 2), torch.rand(3), num_classes=2)
