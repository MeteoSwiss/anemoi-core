# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

import itertools

import pytest
import torch

from anemoi.training.losses.temporal_variogram_score import TemporalVariogramScoreLoss


def test_temporal_variogram_score_has_finite_gradients_at_zero() -> None:
    pred = torch.zeros(1, 3, 3, 3, 2, dtype=torch.float64, requires_grad=True)
    target = torch.zeros(1, 3, 1, 3, 2, dtype=torch.float64)
    loss = TemporalVariogramScoreLoss()

    score = loss(pred, target)
    score.backward()

    assert torch.isfinite(score)
    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def _reference(pred: torch.Tensor, target: torch.Tensor, p: float, fair: bool) -> torch.Tensor:
    """Loop over grid points and variables; mean over variables, sum over grid, mean over batch."""
    bs, steps, members, grid, nvar = pred.shape
    pairs = list(itertools.combinations(range(steps), 2))
    total = torch.zeros((), dtype=pred.dtype)
    for b, g, k in itertools.product(range(bs), range(grid), range(nvar)):
        score = torch.zeros((), dtype=pred.dtype)
        for i, j in pairs:
            o = (target[b, i, 0, g, k] - target[b, j, 0, g, k]).abs() ** p
            v = [(pred[b, i, m, g, k] - pred[b, j, m, g, k]).abs() ** p for m in range(members)]
            if fair:
                cross = sum(v[m] * v[n] for m in range(members) for n in range(members) if m != n)
                score += o**2 - 2 * o * sum(v) / members + cross / (members * (members - 1))
            else:
                score += (o - sum(v) / members) ** 2
        total += score / len(pairs) / nvar
    return total / bs


@pytest.mark.parametrize("fair", [True, False])
@pytest.mark.parametrize("p", [0.5, 1.0])
def test_temporal_variogram_score_matches_reference(fair: bool, p: float) -> None:
    torch.manual_seed(0)
    pred = torch.randn(2, 4, 3, 5, 2, dtype=torch.float64)
    target = torch.randn(2, 4, 1, 5, 2, dtype=torch.float64)
    loss = TemporalVariogramScoreLoss(p=p, fair=fair)

    torch.testing.assert_close(loss(pred, target), _reference(pred, target, p, fair))
