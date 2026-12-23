# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest

import torch
from torcheval.metrics.functional import perplexity


class Perplexity(unittest.TestCase):
    def test_perplexity(self) -> None:
        input = torch.tensor([[[0.3659, 0.7025, 0.3104]], [[0.0097, 0.6577, 0.1947]]])
        target = torch.tensor([[2], [1]])
        torch.testing.assert_close(
            perplexity(input, target),
            torch.tensor(2.759287357330, dtype=torch.float64),
        )

        input = torch.tensor(
            [
                [
                    [0.3633, 0.7777, 0.3111, 0.1134],
                    [0.5543, 0.4387, 0.8176, 0.4565],
                    [0.1324, 0.1465, 0.2822, 0.6654],
                ],
                [
                    [0.0956, 0.6523, 0.8914, 0.3653],
                    [0.3289, 0.7254, 0.8121, 0.4196],
                    [0.3233, 0.7775, 0.8731, 0.4001],
                ],
            ]
        )
        target = torch.tensor([[2, 1, 3], [1, 0, 1]])
        torch.testing.assert_close(
            perplexity(input, target),
            torch.tensor(3.944433212280, dtype=torch.float64),
        )

    def test_perplexity_with_ignore_index(self) -> None:
        input = torch.tensor([[[0.3659, 0.7025, 0.3104]], [[0.0097, 0.6577, 0.1947]]])
        target = torch.tensor([[2], [100]])
        torch.testing.assert_close(
            perplexity(input, target, ignore_index=100),
            torch.tensor(3.537154912949, dtype=torch.float64),
            # The input uses float32 arithmetic despite the float64 return dtype.
            rtol=1e-6,
            atol=1e-7,
        )

        input = torch.tensor(
            [
                [
                    [0.3633, 0.7777, 0.3111, 0.1134],
                    [0.5543, 0.4387, 0.8176, 0.4565],
                    [0.1324, 0.1465, 0.2822, 0.6654],
                ],
                [
                    [0.0956, 0.6523, 0.8914, 0.3653],
                    [0.3289, 0.7254, 0.8121, 0.4196],
                    [0.3233, 0.7775, 0.8731, 0.4001],
                ],
            ]
        )
        target = torch.tensor([[2, 1, 3], [1, 0, 1]])
        torch.testing.assert_close(
            perplexity(input, target, ignore_index=1),
            torch.tensor(4.053068637848, dtype=torch.float64),
        )

    def test_perplexity_with_invalid_input(self) -> None:
        with self.assertRaisesRegex(
            ValueError, "target should be a two-dimensional tensor"
        ):
            perplexity(torch.rand(4, 2, 3), torch.randint(3, (4, 2, 2)))

        with self.assertRaisesRegex(
            ValueError, "input should be a three-dimensional tensor"
        ):
            perplexity(torch.rand(3, 2), torch.randint(3, (4, 2)))

        with self.assertRaisesRegex(
            ValueError, "The `input` and `target` should have the same second dimension"
        ):
            perplexity(torch.rand(3, 2, 2), torch.randint(2, (3, 9)))

        with self.assertRaisesRegex(
            ValueError, "The `input` and `target` should have the same first dimension"
        ):
            perplexity(torch.rand(3, 2, 3), torch.randint(3, (2, 2)))

        with self.assertRaisesRegex(
            ValueError,
            "Class labels in `target` tensor cannot be larger than vocab_size minus one",
        ):
            perplexity(
                torch.rand(3, 2, 3), target=torch.tensor([[4, 2], [1, 0], [0, 0]])
            )

        with self.assertRaisesRegex(
            ValueError,
            "Class labels in `target` tensor cannot be larger than vocab_size minus one",
        ):
            perplexity(
                torch.rand(3, 2, 3),
                torch.tensor([[4, 2], [1, 0], [0, 0]]),
                ignore_index=1,
            )

        with self.assertRaisesRegex(
            ValueError,
            "Class labels in `target` tensor cannot be larger than vocab_size minus one",
        ):
            perplexity(
                torch.rand(3, 2, 3),
                torch.tensor([[4, 2], [1, 0], [100, 0]]),
                ignore_index=100,
            )

    def test_perplexity_does_not_underflow_individual_probabilities(self) -> None:
        # One token has a tiny probability, but the mean NLL is representable.
        input = torch.tensor([[[0.0, -120.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]])
        target = torch.tensor([[1, 0, 0, 0]])
        expected = torch.exp(
            torch.nn.functional.cross_entropy(
                input.double().flatten(0, 1), target.flatten()
            )
        )
        torch.testing.assert_close(
            perplexity(input, target), expected, rtol=1e-5, atol=1e-7
        )

    def test_perplexity_does_not_underflow_even_with_float64_logits(self) -> None:
        input = torch.zeros(1, 32, 2, dtype=torch.float64)
        target = torch.zeros(1, 32, dtype=torch.long)
        input[0, 0, 0] = -900.0
        expected = torch.exp(
            torch.nn.functional.cross_entropy(input.flatten(0, 1), target.flatten())
        )
        torch.testing.assert_close(perplexity(input, target), expected)

    def test_perplexity_low_precision_logits(self) -> None:
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                input = torch.tensor([[[0.0, -20.0], [0.0, 0.0]]], dtype=dtype)
                target = torch.tensor([[1, 0]])
                expected = torch.exp(
                    torch.nn.functional.cross_entropy(
                        input.double().flatten(0, 1), target.flatten()
                    )
                )
                torch.testing.assert_close(
                    perplexity(input, target), expected, rtol=1e-5, atol=1e-7
                )

    def test_perplexity_noncontiguous_inputs_and_repeated_targets(self) -> None:
        generator = torch.Generator().manual_seed(42)
        input = torch.randn(3, 2, 5, generator=generator).transpose(0, 1)
        target = torch.tensor([[1, -100, 1], [2, 1, 2]])
        expected = torch.exp(
            torch.nn.functional.cross_entropy(
                input.double().reshape(-1, 5),
                target.reshape(-1),
                ignore_index=-100,
            )
        )
        torch.testing.assert_close(
            perplexity(input, target, ignore_index=-100), expected
        )

    def test_perplexity_integer_index_compatibility(self) -> None:
        input = torch.tensor([[[0.2, 0.9, 0.3], [0.1, 0.5, 0.2]]])
        expected = perplexity(input, torch.tensor([[2, 0]]))
        for dtype in (torch.int32, torch.int64):
            with self.subTest(dtype=dtype):
                torch.testing.assert_close(
                    perplexity(input, torch.tensor([[2, 0]], dtype=dtype)), expected
                )
                # Preserve the existing behavior for valid negative indices.
                torch.testing.assert_close(
                    perplexity(input, torch.tensor([[-1, -3]], dtype=dtype)), expected
                )
        with self.assertRaises(IndexError):
            perplexity(input, torch.tensor([[-4, 1]]))
        with self.assertRaises(ValueError):
            perplexity(input, torch.tensor([[3, 1]]))
