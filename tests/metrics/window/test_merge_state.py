# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import unittest

import torch
from torcheval.metrics.window import (
    WindowedBinaryAUROC,
    WindowedBinaryNormalizedEntropy,
    WindowedClickThroughRate,
    WindowedMeanSquaredError,
    WindowedWeightedCalibration,
)


class TestWindowedMergeState(unittest.TestCase):
    def test_merge_state_with_iterator(self) -> None:
        target = torch.tensor([0.0, 1.0])
        first = (torch.tensor([0.25, 0.75]), target)
        second = (torch.tensor([0.75, 0.5]), target)
        for metric_cls, local_args, other_args in (
            (WindowedBinaryAUROC, first, second),
            (WindowedBinaryNormalizedEntropy, first, second),
            (WindowedClickThroughRate, (torch.zeros(1),), (torch.ones(3),)),
            (WindowedMeanSquaredError, first, second),
            (WindowedWeightedCalibration, first, second),
        ):
            with self.subTest(metric=metric_cls.__name__):
                other = metric_cls().update(*other_args)
                expected = metric_cls().update(*local_args).merge_state([other])
                actual = metric_cls().update(*local_args).merge_state(iter([other]))
                torch.testing.assert_close(actual.compute(), expected.compute())
