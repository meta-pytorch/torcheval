# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import torch


@torch.inference_mode()
def word_error_rate(
    input: str | list[str] | list[list[str]],
    target: str | list[str] | list[list[str]],
) -> torch.Tensor:
    """
    Compute the word error rate of the predicted word sequence(s) with the reference word sequence(s).
    Its class version is ``torcheval.metrics.WordErrorRate``.

    Args:
        input: A prediction, a batch of predictions, or a batch of token lists.
        target: References in the same format as ``input``.

    Strings are split on whitespace. A flat list of strings is a batch of
    utterances. To preserve token boundaries, pass one list of tokens per
    utterance, even for a single utterance.

    Examples:

        >>> import torch
        >>> from torcheval.metrics.functional import word_error_rate
        >>> input = ["hello world", "welcome to the facebook"]
        >>> target = ["hello metaverse", "welcome to meta"]
        >>> word_error_rate(input, target)
        tensor(0.6000, dtype=torch.float64)
        >>> input = ["this is the prediction", "there is an other sample"]
        >>> target = ["this is the reference", "there is another one"]
        >>> word_error_rate(input, target)
        tensor(0.5000, dtype=torch.float64)
        >>> word_error_rate([["New York", "City"]], [["New York", "State"]])
        tensor(0.5000, dtype=torch.float64)
    """
    errors, total = _word_error_rate_update(input, target)
    return _word_error_rate_compute(errors, total)


def _word_error_rate_update(
    input: str | list[str] | list[list[str]],
    target: str | list[str] | list[list[str]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Update the metric state with edit distance and the length of the reference sequence.

    Args:
        input: A prediction, a batch of predictions, or a batch of token lists.
        target: References in the same format as ``input``.
    """
    _word_error_rate_input_check(input, target)
    if isinstance(input, str):
        input = [input]
    if isinstance(target, str):
        target = [target]
    tokenized = bool(input) and isinstance(input[0], list)
    errors = torch.tensor(0, dtype=torch.float64)
    total = torch.tensor(0, dtype=torch.float64)
    for ipt, tgt in zip(input, target):
        ipt_tokens = _word_tokens(ipt, tokenized)
        tgt_tokens = _word_tokens(tgt, tokenized)
        errors += _edit_distance(ipt_tokens, tgt_tokens)
        total += len(tgt_tokens)
    return errors, total


def _word_tokens(sentence: str | list[str], tokenized: bool) -> list[str]:
    if not tokenized and isinstance(sentence, str):
        return sentence.split()
    if tokenized and isinstance(sentence, list):
        if not all(isinstance(token, str) for token in sentence):
            raise ValueError("All tokens must be strings.")
        return sentence
    raise ValueError(
        "input and target must use the same format throughout the batch: "
        "either strings or lists of tokens."
    )


def _word_error_rate_compute(
    errors: torch.Tensor,
    total: torch.Tensor,
) -> torch.Tensor:
    """
    Return the word error rate score

    Args:
        errors (Tensor): edit distance from the reference sequence to the predicted sequence, summed over all samples
        total (Tensor): length of reference sequence, summed over all samples.
    """
    return errors / total


def _edit_distance(
    prediction_tokens: list[str],
    reference_tokens: list[str],
) -> int:
    """
    Dynamic programming algorithm to compute the edit distance between two word sequences.

    Args:
        prediction_tokens (List[str]): A tokenized predicted sentence
        reference_tokens (List[str]): A tokenized reference sentence
    """
    dp = [[0] * (len(reference_tokens) + 1) for _ in range(len(prediction_tokens) + 1)]
    for i in range(len(prediction_tokens) + 1):
        dp[i][0] = i
    for j in range(len(reference_tokens) + 1):
        dp[0][j] = j
    for i in range(1, len(prediction_tokens) + 1):
        for j in range(1, len(reference_tokens) + 1):
            if prediction_tokens[i - 1] == reference_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1]) + 1
    return dp[-1][-1]


def _word_error_rate_input_check(
    input: str | list[str] | list[list[str]],
    target: str | list[str] | list[list[str]],
) -> None:
    if (isinstance(input, str) and not isinstance(target, str)) or (
        isinstance(input, list) and not isinstance(target, list)
    ):
        raise ValueError(
            f"input and target should have the same type, got {type(input)} and {type(target)}."
        )
    if isinstance(input, list):
        if len(input) != len(target):
            raise ValueError(
                f"input and target lists should have the same length, got {len(input)} and {len(target)}",
            )
