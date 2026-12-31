# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import torch


@torch.inference_mode()
def peak_signal_noise_ratio(
    input: torch.Tensor,
    target: torch.Tensor,
    data_range: float | None = None,
) -> torch.Tensor:
    """
    Compute the peak signal-to-noise ratio between two images.
    It's class version is `torcheval.metrics.PeakSignalNoiseRatio`

    Args:
        input (Tensor): Input image ``(N, C, H, W)``.
        target (Tensor): Target image ``(N, C, H, W)``.
        data_range (float): the range of the input images. Default: None.
            If None, the input range computed from the target data ``(target.max() - targert.min())``.
    Examples::

        >>> import torch
        >>> from torcheval.metrics.functional import peak_signal_noise_ratio
        >>> input = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
        >>> target = input * 0.9
        >>> peak_signal_noise_ratio(input, target)
        tensor(19.8767)
    """
    _psnr_param_check(data_range)
    input, target = _psnr_prepare_inputs(input, target)

    if data_range is None:
        data_range_tensor = torch.max(target) - torch.min(target)
    else:
        data_range_tensor = torch.tensor(data=data_range, device=target.device)

    sum_square_error, num_observations = _psnr_update(input, target)
    psnr = _psnr_compute(sum_square_error, num_observations, data_range_tensor)
    return psnr


def _psnr_param_check(data_range: float | None) -> None:
    # Check matching shapes
    if data_range is not None:
        if type(data_range) is not float:
            raise ValueError("`data_range needs to be either `None` or `float`.")
        if data_range <= 0:
            raise ValueError("`data_range` needs to be positive.")


def _psnr_prepare_inputs(
    input: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # Check matching shapes
    if input.shape != target.shape:
        raise ValueError(
            "The `input` and `target` must have the same shape, "
            f"got shapes {input.shape} and {target.shape}."
        )
    if input.is_floating_point() and target.is_floating_point():
        return input, target
    if not input.is_floating_point() and not target.is_floating_point():
        # Subtract as int64: float32 cannot represent every int32 or int64 value.
        return input.long(), target.long()
    dtype = torch.promote_types(torch.result_type(input, target), torch.float32)
    return input.to(dtype), target.to(dtype)


def _psnr_update(
    input: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # The float exponent keeps squared integer differences from overflowing.
    sum_squared_error = torch.sum(torch.pow(input - target, 2.0))
    num_observations = torch.full((), target.numel(), device=target.device)
    return sum_squared_error, num_observations


def _psnr_compute(
    sum_square_error: torch.Tensor,
    num_observations: torch.Tensor,
    data_range: torch.Tensor,
) -> torch.Tensor:
    mse = sum_square_error / num_observations
    psnr = 10 * torch.log10(torch.pow(data_range, 2.0) / mse)

    return psnr
