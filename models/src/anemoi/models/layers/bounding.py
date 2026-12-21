# (C) Copyright 2024-2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
from hydra.utils import instantiate
from torch import nn

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.layers.activations import leaky_hardtanh
from anemoi.models.preprocessing.normalization import (
    check_normalization_method,
    missing_statistics,
    normalize_value,
    remapped_statistics,
)

if TYPE_CHECKING:
    from anemoi.models.data import Source


def _update_variables(
    data: torch.Tensor, indices: torch.Tensor, func: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """Return a copy of ``data`` with ``func`` applied to the variables ``indices``.

    The values are those of ``data[..., indices] = func(data[..., indices])``, but the backward pass is cheaper: the
    gradient of an indexed read is added to zeros of the size of ``data`` with sorted indices.
    """
    order = [int(i) for i in torch.as_tensor(indices).tolist()]
    runs = column_runs(order) if order == sorted(order) else None  # func may hold one value per variable, in this order
    if runs is None:
        indices = indices.to(data.device)
        return data.index_copy(-1, indices, func(data.index_select(-1, indices)))
    old = [data.narrow(-1, column, n) for column, _, n in runs]
    # contiguous, as an index_select: elementwise kernels may round a strided view differently in their last bit
    new = func(torch.cat(old, -1) if len(old) > 1 else old[0].contiguous())
    out, k = data.clone(), 0
    for column, _, n in runs:
        out.narrow(-1, column, n).copy_(new.narrow(-1, k, n))
        k += n
    return out


MAX_COLUMN_RUNS = 32


def column_runs(indices) -> list[tuple[int, int, int]] | None:
    """Runs of neighbouring columns among ``indices``: (first column, its position in ``indices``, length), by column.

    A run is a block of the last dimension that can be read and written as a view: a copy of the tensor with a few
    columns changed is then a clone and an in-place operation on each run, not an index kernel along the last
    dimension (slow in both passes) nor an indexed assignment (slow backward). None when ``indices`` repeat or
    fall into more than MAX_COLUMN_RUNS runs: then indexing is the cheaper way.
    """
    idx = [int(i) for i in (indices.tolist() if isinstance(indices, torch.Tensor) else indices)]
    if not idx or len(set(idx)) != len(idx):
        return None
    runs = []
    for k in sorted(range(len(idx)), key=idx.__getitem__):
        column = idx[k]
        if runs and column == runs[-1][0] + runs[-1][2] and k == runs[-1][1] + runs[-1][2]:
            runs[-1][2] += 1
        else:
            runs.append([column, k, 1])
    return None if len(runs) > MAX_COLUMN_RUNS else [tuple(r) for r in runs]


class BaseBounding(nn.Module, ABC):
    """Abstract base class for bounding strategies.

    Stateless: resolves variable indices from the Source's
    ``name_to_index`` at forward time rather than storing them at init.
    """

    def __init__(self, *, variables: list[str], **kwargs) -> None:
        """Initializes the bounding strategy.

        Parameters
        ----------
        variables : list[str]
            A list of strings representing the variables that will be bounded.
        """
        super().__init__()
        self.variables = variables

    def _get_indices(self, name_to_index: dict[str, int]) -> torch.Tensor:
        """Resolve variable indices from name_to_index mapping."""
        return torch.tensor([name_to_index[name] for name in self.variables if name in name_to_index], dtype=torch.long)

    @abstractmethod
    def bound(self, data: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """Return a new tensor with the bounding applied to the specified indices; ``data`` is not modified."""
        ...

    def forward(self, x: "Source") -> "Source":
        """Applies the bounding to the predictions.

        Parameters
        ----------
        x : Source
            The source view containing the predictions that will be bounded.

        Returns
        -------
        Source
            A source view with the bounding applied.
        """
        indices = self._get_indices(x.name_to_index).to(x.device)
        x = x.apply_func(self.bound, in_place=True, indices=indices)
        return x


class ReluBounding(BaseBounding):
    """Bounding with a ReLU activation / zero clamping."""

    def bound(self, data: torch.Tensor, indices: torch.Tensor, **_kwargs) -> torch.Tensor:
        return _update_variables(data, indices, torch.nn.functional.relu)


class SigmoidBounding(BaseBounding):
    """Bounding with a sigmoid activation, mapping the variables to (min_val, max_val).

    Parameters
    ----------
    variables : list[str]
        Variables that will be bounded.
    min_val : float
        The lower limit of the output range. Defaults to 0.
    max_val : float
        The upper limit of the output range. Defaults to 1.
    """

    def __init__(self, *, variables: list[str], min_val: float = 0.0, max_val: float = 1.0, **kwargs) -> None:
        super().__init__(variables=variables)
        self.min_val = min_val
        self.max_val = max_val

    def bound(self, data: torch.Tensor, indices: torch.Tensor, **_kwargs) -> torch.Tensor:
        return _update_variables(
            data, indices, lambda x: self.min_val + (self.max_val - self.min_val) * torch.sigmoid(x)
        )


class SoftmaxBounding(BaseBounding):
    """Bounding with a softmax over a group of variables, turning them into class probabilities.

    The listed variables are the classes of one categorical variable, stored as one variable per class.
    After the bounding they are positive and sum to one at every point.

    The softmax is computed in float32. If none of the variables is in the source, the bounding does
    nothing, as the other boundings do for missing variables. If only some of them are, it raises a
    ``KeyError``, since a softmax over part of the classes would give wrong probabilities.

    Parameters
    ----------
    variables : list[str]
        The class variables, at least two.
    """

    def __init__(self, *, variables: list[str], **kwargs) -> None:
        if len(variables) < 2:
            msg = f"SoftmaxBounding needs at least two class variables, got {variables}."
            raise ValueError(msg)
        super().__init__(variables=variables)

    def _get_indices(self, name_to_index: dict[str, int]) -> torch.Tensor:
        missing = [name for name in self.variables if name not in name_to_index]
        if missing and len(missing) < len(self.variables):
            msg = f"SoftmaxBounding over {self.variables}: the classes {missing} are not in the output."
            raise KeyError(msg)
        return super()._get_indices(name_to_index)

    def bound(self, data: torch.Tensor, indices: torch.Tensor, **_kwargs) -> torch.Tensor:
        return _update_variables(data, indices, lambda x: torch.softmax(x.float(), dim=-1).to(x.dtype))


class LeakyReluBounding(BaseBounding):
    """Bounding with a Leaky ReLU activation / zero clamping."""

    def bound(self, data: torch.Tensor, indices: torch.Tensor, **_kwargs) -> torch.Tensor:
        return _update_variables(data, indices, torch.nn.functional.leaky_relu)


class BaseNormalizedBounding(BaseBounding):
    """Bounding with a physical floor per variable, normalised with a per-variable method.

    Subclasses implement :meth:`bound`. This class checks the floor and the normalizer and
    turns a list of physical values into the normalised limits used by ``bound``.
    """

    #: The model interface sets ``statistics_remap`` to the dataset's normaliser remap.
    uses_statistics_remap = True

    def __init__(self, *, variables: list[str], min_val: list[float], normalizer: list[str], **kwargs) -> None:
        """Initializes the normalized bounding.

        Parameters
        ----------
        variables : list[str]
            A list of strings representing the variables that will be bounded.
        min_val : list[float]
            The minimum values, in physical units, in the same order as variables.
        normalizer : list[str]
            Normalization method per variable, as configured for the variable in the
            :class:`~anemoi.models.preprocessing.normalizer.InputNormalizer` (see
            :data:`~anemoi.models.preprocessing.normalization.NORMALIZATION_STATISTICS`).
        """
        super().__init__(variables=variables)
        self.min_val = min_val
        self.normalizer = normalizer
        for method in self.normalizer:
            check_normalization_method(method, self.__class__.__name__)
        self._check_aligned("normalizer", normalizer)
        self._check_aligned("min_val", min_val)

    def _check_aligned(self, name: str, values: list) -> None:
        """Raise unless ``values`` has one entry per variable."""
        if len(values) != len(self.variables):
            raise ValueError(
                f"The length of the {name} list must match the number of variables in {self.__class__.__name__}."
            )

    def _statistics_for_thresholds(self, name_to_index: dict[str, int], statistics: dict | None) -> dict:
        """Return the statistics that normalise this bounding's physical limits.

        Variables the normaliser remaps (e.g. ``cp: tp``) use the remapped statistics, as the
        normaliser does (``statistics_remap``, set by the model interface; see
        :attr:`~anemoi.models.preprocessing.BasePreprocessor.shares_statistics_remap`).
        """
        statistics = statistics or {}
        missing = missing_statistics(self.normalizer, statistics)
        if missing:
            msg = f"{self.__class__.__name__} with normalizers {self.normalizer} needs the statistics {missing}."
            raise ValueError(msg)
        remap = getattr(self, "statistics_remap", None) or {}
        if remap:
            statistics = remapped_statistics(statistics, name_to_index, remap, self.__class__.__name__)
        return statistics

    def _normalize_limits(self, values: list[float], name_to_index: dict[str, int], statistics: dict) -> torch.Tensor:
        """Normalise physical ``values`` with ``statistics`` already prepared for the thresholds."""
        normalized = torch.zeros(len(self.variables))
        for index, (variable, method) in enumerate(zip(self.variables, self.normalizer)):
            normalized[index] = normalize_value(method, values[index], statistics, name_to_index[variable])
        return normalized

    def _normalized_thresholds(
        self, values: list[float], name_to_index: dict[str, int], statistics: dict | None
    ) -> torch.Tensor:
        """Normalise physical ``values`` with the per-variable normalizers."""
        return self._normalize_limits(values, name_to_index, self._statistics_for_thresholds(name_to_index, statistics))

    def _compute_norm_min_val(self, name_to_index: dict[str, int], statistics: dict) -> torch.Tensor:
        """Normalise the physical minimum values with the view's statistics."""
        return self._normalized_thresholds(self.min_val, name_to_index, statistics)


class NormalizedReluBounding(BaseNormalizedBounding):
    """Bounding with a ReLU activation and customizable normalized thresholds."""

    def bound(self, data: torch.Tensor, indices: torch.Tensor, norm_min_val: torch.Tensor, **_kwargs) -> torch.Tensor:
        return _update_variables(data, indices, lambda x: torch.nn.functional.relu(x - norm_min_val) + norm_min_val)

    def forward(self, x: "Source") -> "Source":
        data_index = self._get_indices(x.name_to_index)
        norm_min_val = self._compute_norm_min_val(x.name_to_index, x.statistics).to(x.device)
        x = x.apply_func(self.bound, in_place=True, indices=data_index, norm_min_val=norm_min_val)
        return x


class NormalizedLeakyReluBounding(NormalizedReluBounding):
    """Bounding with a Leaky ReLU activation and customizable normalized thresholds."""

    def bound(self, data: torch.Tensor, indices: torch.Tensor, norm_min_val: torch.Tensor, **_kwargs) -> torch.Tensor:
        return _update_variables(
            data, indices, lambda x: torch.nn.functional.leaky_relu(x - norm_min_val) + norm_min_val
        )


class ForcingMaskBounding(BaseNormalizedBounding):
    """Set variables to ``fill_value`` where ``mask(target_forcings)`` is true.

    ``mask`` is a callable returning a boolean ``(batch, time, ensemble, grid)`` tensor from the output-time
    forcings, see :mod:`anemoi.models.layers.forcing_functions`. For example, to zero accumulated radiation where
    the sun was down for the whole accumulation period::

        _target_: anemoi.models.layers.bounding.ForcingMaskBounding
        variables: [ssr, ssrd, fdir]
        normalizer: [mean-std, mean-std, mean-std]  # normalises the fill value, as in BaseNormalizedBounding
        mask:
          _target_: anemoi.models.layers.forcing_functions.NoSunlightInWindow
          window: 6h
    """

    #: The model passes the output-time forcings of the dataset to ``forward``.
    uses_target_forcings = True

    def __init__(
        self, *, variables: list[str], normalizer: list[str], mask: Any, fill_value: float = 0.0, **kwargs
    ) -> None:
        super().__init__(variables=variables, min_val=[float(fill_value)] * len(variables), normalizer=normalizer)
        self.mask = mask

    def forward(self, x: "Source", target_forcings: "Source | None" = None) -> "Source":
        if target_forcings is None:
            raise ValueError(
                f"{self.__class__.__name__} needs the output-time forcings (target_forcings), but the runner did "
                "not supply them. anemoi-inference does not yet pass target forcings."
            )
        indices = self._get_indices(x.name_to_index).to(x.device)
        fill = self._compute_norm_min_val(x.name_to_index, x.statistics).to(x.device)
        return x.apply_func(
            self.bound, in_place=True, indices=indices, norm_min_val=fill, condition=self.mask(target_forcings)
        )

    def bound(
        self, data: torch.Tensor, indices: torch.Tensor, norm_min_val: torch.Tensor, condition: torch.Tensor, **_kwargs
    ) -> torch.Tensor:
        return _update_variables(
            data, indices, lambda x: torch.where(condition.unsqueeze(-1), norm_min_val.to(x.dtype), x)
        )


class HardtanhBounding(BaseBounding):
    """Bounding with specified minimum and maximum values.

    Parameters
    ----------
    variables : list[str]
        Variables that will be bounded.
    min_val : float
        The minimum value for the HardTanh activation.
    max_val : float
        The maximum value for the HardTanh activation.
    """

    def __init__(self, *, variables: list[str], min_val: float, max_val: float, **kwargs) -> None:
        super().__init__(variables=variables)
        self.min_val = min_val
        self.max_val = max_val

    def bound(self, data: torch.Tensor, indices: torch.Tensor, **_kwargs) -> torch.Tensor:
        return _update_variables(
            data, indices, lambda x: torch.nn.functional.hardtanh(x, min_val=self.min_val, max_val=self.max_val)
        )


class LeakyHardtanhBounding(HardtanhBounding):
    """Bounding with a Leaky HardTanh activation."""

    def bound(self, data: torch.Tensor, indices: torch.Tensor, **_kwargs) -> torch.Tensor:
        return _update_variables(data, indices, lambda x: leaky_hardtanh(x, min_val=self.min_val, max_val=self.max_val))


class NormalizedHardtanhBounding(BaseNormalizedBounding):
    """Bounding with a hardtanh activation and customizable normalized thresholds.

    ``min_val`` and ``max_val`` are physical limits, one per variable.
    """

    def __init__(
        self,
        *,
        variables: list[str],
        min_val: list[float],
        max_val: list[float],
        normalizer: list[str],
        **kwargs,
    ) -> None:
        """Initializes the NormalizedHardtanhBounding.

        Parameters
        ----------
        variables : list[str]
            A list of strings representing the variables that will be bounded.
        min_val : list[float]
            The minimum values for the hardtanh activation, in physical units, in the same order as variables.
        max_val : list[float]
            The maximum values for the hardtanh activation, in physical units, in the same order as variables.
        normalizer : list[str]
            Normalization method per variable, as configured for the variable in the
            :class:`~anemoi.models.preprocessing.normalizer.InputNormalizer` (see
            :data:`~anemoi.models.preprocessing.normalization.NORMALIZATION_STATISTICS`).
        """
        super().__init__(variables=variables, min_val=min_val, normalizer=normalizer)
        self._check_aligned("max_val", max_val)
        if any(lower > upper for lower, upper in zip(min_val, max_val)):
            raise ValueError(
                f"Each min_val must be less than or equal to the corresponding max_val in {self.__class__.__name__}."
            )
        self.max_val = max_val

    def _compute_norm_max_val(self, name_to_index: dict[str, int], statistics: dict) -> torch.Tensor:
        """Normalise the physical maximum values with the view's statistics."""
        return self._normalized_thresholds(self.max_val, name_to_index, statistics)

    def bound(
        self,
        data: torch.Tensor,
        indices: torch.Tensor,
        norm_min_val: torch.Tensor,
        norm_max_val: torch.Tensor,
        **_kwargs,
    ) -> torch.Tensor:
        # functional.hardtanh accepts only scalar limits, so per-variable limits use clamp.
        return _update_variables(data, indices, lambda x: torch.clamp(x, min=norm_min_val, max=norm_max_val))

    def forward(self, x: "Source") -> "Source":
        data_index = self._get_indices(x.name_to_index)
        statistics = self._statistics_for_thresholds(x.name_to_index, x.statistics)
        norm_min_val = self._normalize_limits(self.min_val, x.name_to_index, statistics).to(x.device)
        norm_max_val = self._normalize_limits(self.max_val, x.name_to_index, statistics).to(x.device)
        return x.apply_func(
            self.bound, in_place=True, indices=data_index, norm_min_val=norm_min_val, norm_max_val=norm_max_val
        )


class NormalizedLeakyHardtanhBounding(NormalizedHardtanhBounding):
    """Bounding with a leaky hardtanh activation and customizable normalized thresholds."""

    def bound(
        self,
        data: torch.Tensor,
        indices: torch.Tensor,
        norm_min_val: torch.Tensor,
        norm_max_val: torch.Tensor,
        **_kwargs,
    ) -> torch.Tensor:
        return _update_variables(data, indices, lambda x: leaky_hardtanh(x, min_val=norm_min_val, max_val=norm_max_val))


class FractionBounding(BaseBounding):
    """Bounding as a fraction of a total variable.

    Parameters
    ----------
    variables : list[str]
        Variables that will be bounded.
    min_val : float
        The minimum value for the HardTanh activation.
    max_val : float
        The maximum value for the HardTanh activation.
    total_var : str
        Variable from which fractions are derived (e.g. total precipitation).
    """

    def __init__(self, *, variables: list[str], min_val: float, max_val: float, total_var: str, **kwargs) -> None:
        super().__init__(variables=variables)
        self.min_val = min_val
        self.max_val = max_val
        self.total_var = total_var

    def bound(
        self, data: torch.Tensor, indices: torch.Tensor, name_to_index: dict[str, int], **_kwargs
    ) -> torch.Tensor:
        total_index = torch.tensor([name_to_index[self.total_var]], dtype=torch.long, device=data.device)
        data = _update_variables(
            data, indices, lambda x: torch.nn.functional.hardtanh(x, min_val=self.min_val, max_val=self.max_val)
        )
        total = data.index_select(-1, total_index)
        return _update_variables(data, indices, lambda x: x * total)


class LeakyFractionBounding(FractionBounding):
    """Bounding with a Leaky HardTanh activation and a fraction of the total variable."""

    def bound(
        self, data: torch.Tensor, indices: torch.Tensor, name_to_index: dict[str, int], **_kwargs
    ) -> torch.Tensor:
        total_index = torch.tensor([name_to_index[self.total_var]], dtype=torch.long, device=data.device)
        data = _update_variables(data, indices, lambda x: leaky_hardtanh(x, min_val=self.min_val, max_val=self.max_val))
        total = data.index_select(-1, total_index)
        return _update_variables(data, indices, lambda x: x * total)


def apply_boundings(boundings: nn.Module, x: "Source", target_forcings: "Source | None" = None) -> "Source":
    """Apply the boundings of a dataset to its predictions, in order.

    ``boundings`` is the module built by :func:`build_boundings` (a ``nn.Sequential``), but a single module or a
    ``nn.ModuleList`` is accepted too. Boundings with ``uses_target_forcings`` also receive the output-time forcings.
    """
    modules = boundings if isinstance(boundings, (nn.Sequential, nn.ModuleList)) else [boundings]
    for bounding in modules:
        if getattr(bounding, "uses_target_forcings", False):
            x = bounding(x, target_forcings=target_forcings)
        else:
            x = bounding(x)
    return x


def _build_dataset_boundings(
    bounding_cfgs: Any,
    data_indices: IndexCollection,
    statistics: dict | None,
) -> nn.Module:
    """Build the list of model-output bounding modules from configuration.

    This is a thin factory over Hydra's ``instantiate`` that reads the iterable
    ``model_config.model.bounding`` and instantiates each entry while injecting
    the common keyword arguments required by bounding modules:
    ``name_to_index``, ``statistics``, and ``name_to_index_stats``. The result
    is returned as an ``nn.ModuleList`` preserving the order of the config.

    Parameters
    ----------
    model_config : Any
        Object with a ``model`` attribute containing an iterable ``bounding``
        (e.g. a list of Hydra configs). If absent or empty, an empty
        ``nn.ModuleList`` is returned.
    data_indices : IndexCollection
        Object providing the mappings:
        ``data_indices.model.output.name_to_index`` and
        ``data_indices.data.input.name_to_index``. These are forwarded to each
        instantiated bounding module as ``name_to_index`` and
        ``name_to_index_stats`` respectively.
    statistics : dict[str, dict] | None
        Optional dataset/model statistics passed to each bounding module. Use
        ``None`` if not required by the configured classes.

    Returns
    -------
    nn.Module
        Sequence of bounding modules.
    """
    return nn.Sequential(
        *(
            instantiate(
                cfg,
                name_to_index=data_indices.model.output.name_to_index,
                statistics=statistics,
                name_to_index_stats=data_indices.data.input.name_to_index,
            )
            for cfg in bounding_cfgs
        )
    )


def build_boundings(
    boundings_config: dict[str, list],
    data_indices: dict[str, IndexCollection],
    statistics: dict[str, dict] | None,
) -> nn.ModuleDict:
    """Build the model-output bounding modules from configuration.

    This is a thin factory that creates a ``nn.ModuleDict`` of bounding
    modules by invoking ``_build_dataset_boundings`` for each dataset
    specified in ``data_indices``.

    Parameters
    ----------
    boundings_config : dict[str, list]
        Dictionary containing iterables ``bounding`` (e.g. a list of Hydra configs).
        If absent or empty, an empty ``nn.ModuleDict`` is returned.
    data_indices : dict[str, IndexCollection]
        Dictionary mapping dataset names to data indices objects. Each
        data indices object must provide the mappings:
        ``data_indices.model.output.name_to_index`` and
        ``data_indices.data.input.name_to_index``. These are forwarded to each
        instantiated bounding module as ``name_to_index`` and
        ``name_to_index_stats`` respectively.
    statistics : dict[str, dict] | None
        Dictionary mapping dataset names to optional dataset/model statistics
        passed to each bounding module. Use ``None`` if not required by the
        configured classes.
    """
    bounding_modules = nn.ModuleDict()
    for dataset_name, data_indices_obj in data_indices.items():
        bounding_modules[dataset_name] = _build_dataset_boundings(
            boundings_config.get(dataset_name, []),
            data_indices=data_indices_obj,
            statistics=statistics[dataset_name],
        )

    return bounding_modules
