# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.


import logging
import math
from typing import TYPE_CHECKING, Optional

import einops
import numpy as np
import torch
from hydra.utils import instantiate
from scipy.spatial import cKDTree
from torch import Tensor
from torch.distributed.distributed_c10d import ProcessGroup
from torch_geometric.data import HeteroData

from anemoi.models.data.batch import Batch
from anemoi.models.data.sources import BaseTemplate
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.distributed.graph import shard_tensor
from anemoi.models.distributed.shapes import BipartiteGraphShardInfo, GraphShardInfo, ShardSizes, get_shard_sizes
from anemoi.models.distributed.utils import model_is_distributed
from anemoi.models.layers.ensemble import NoiseConditioning
from anemoi.models.layers.graph import NodeTrainableParameters
from anemoi.models.layers.graph_provider import ProjectionGraphProvider, create_graph_provider
from anemoi.models.layers.sparse_projector import SparseProjector
from anemoi.models.layers.utils import _uses_dropout
from anemoi.models.models.encoder_processor_decoder import EncoderSource, latlons_to_sincos
from anemoi.models.models.ens_encoder_processor_decoder import (
    AnemoiEnsModelEncProcDec,
    ProcessedLatent,
    first_member,
    repeat_members,
)
from anemoi.models.models.target_features import EncodedDataFeature, create_decoding_target_features
from anemoi.models.utils.config import COORDS_DIM
from anemoi.utils.config import DotDict

if TYPE_CHECKING:
    from anemoi.models.data.sources.base import Source

LOGGER = logging.getLogger(__name__)

# Also listed in CoarseToFineSchema.source (anemoi.models.schemas.models): add a new source to both.
COARSE_TO_FINE_SOURCES = ("latent", "decoded", "latent_shuffled")


class AnemoiEnsModelEncProcDecNested(AnemoiEnsModelEncProcDec):
    """Ensemble model with a one-way fine stream over a regional dataset.

    The global path is the parent's, unchanged. The regional dataset (``fine_level.dataset``) is
    encoded onto a regional hidden mesh (``fine_level.hidden_nodes_name``). That fine latent receives
    the detached global state through a coarse-to-fine mapper, runs through its own processor,
    conditioned on the global noise projected onto the fine mesh, and is decoded onto the regional
    dataset. Nothing flows back to the global path, and the RNG stream is left as the parent leaves it,
    so the global output and the RNG stream are those of the parent.

    With ``fine_level.noise_injector`` (a ``NoiseConditioning`` config, off by default), each member also
    gets its own noise on every fine node, drawn at every step (see :meth:`_fine_independent_noise`). Its
    embedding is concatenated to the projected global noise, so the model sets the ``condition_shape`` of
    the fine processor's layer norm to the sum of both widths. Without it, members share all scales finer
    than the global hidden mesh. With ``fine_level.noise_smoothing_neighbours: k`` as well, each fine
    node's noise is the mean of the drawn noise over its ``k`` nearest fine nodes, itself included, times
    ``sqrt(k)``: still unit variance, but correlated over about the radius of ``k`` nodes rather than
    white (see :meth:`_smooth_fine_noise`).

    With ``fine_level.decoder.noise_injector`` (a ``NoiseConditioning`` config, off by default), each member
    also gets noise on every point of the regional dataset, drawn at every step from a third stream (see
    :meth:`_fine_decoder_noise`). Its embedding conditions the decoder's layer norms at those points, which
    become :class:`AffineConditionalLayerNorm`: the trained weights of a model without the option load, the
    new ones start at zero, and the output is then unchanged. Without it, two members differ between two
    fine nodes only as far as the decoder's blend of the nodes lets them.
    ``fine_level.decoder.noise_length_scales_km`` gives every drawn channel a length scale: the channel is
    smoothed over the points with a compact kernel of that standard deviation and keeps variance 1 (see
    :func:`smoothing_matrix`); 0 leaves it white.

    ``fine_level.coarse_to_fine.source`` sets what the coarse-to-fine mapper reads:

    * ``latent`` (default): the global latent after the processor and the latent skip, on the hidden
      mesh, through ``hidden -> <fine mesh>`` edges.
    * ``decoded``: the same member's global forecast, normalised, on the nodes of a global dataset
      (``source_dataset``, by default the only one the model decodes), through
      ``<source_dataset> -> <fine mesh>`` edges. With several output steps, all of them are read, as
      channels.
    * ``latent_shuffled``: the global latent of another sample, a control for ``latent``. At the first
      forecast step (``fcstep`` 0), each sample reads the latent of the previous sample in the batch,
      and the first sample the latent of the last sample of the previous fcstep-0 call (zeros on the
      first call of the process); the later steps of the forecast read the same latents. Those latents
      are kept between calls, are not in the state dict, and are not pickled.

    The ``latent_shuffled`` donor therefore depends on the order of the calls:

    * Training: the previous sample of the rank, a random date (the sampler shuffles), at every rollout
      step.
    * Validation: the sampler does not shuffle, so after the first validation batch of a rank the donor
      is the previous validation sample of that rank, a nearby date (the number of ranks times the
      sample frequency earlier). With one validation batch per rank it is the last training sample.
    * Any other forward in between (a callback, a plot, a weight-averaged copy) becomes the next donor;
      one that reruns the current batch before its training step hands the step its own latent.
    * Inference: the previous fcstep-0 call of the process. Members run in lockstep on one model read
      each other's latent of the same date, and a process per forecast reads zeros. Evaluation must
      therefore choose the donor itself, with :meth:`set_shuffled_latent` before every call.

    The fine modules are top-level attributes (``fine_*`` and ``coarse_to_fine*``), so the parent's
    parameter names are unchanged and a pretrained global checkpoint loads into it as is. Trainable
    node parameters of the fine dataset and mesh are therefore set in ``fine_level.node_trainable_parameters``
    and live in ``fine_node_attributes``, not in the parent's ``node_attributes``.

    With ``fine_level.enabled: false``, or without the regional dataset in a batch, the forward is the
    parent's, but the fine graph and modules are still built and their parameters get no gradient
    (DDP then needs ``find_unused_parameters``, or the fine level frozen).

    The forecast step reaches the fine stream as the input column the parent appends for it, read by
    the fine encoder's source embedding and, through ``encoded_data``, by the fine decoder's target
    embedding. Those two weight columns start at zero. At rollout 1 the column is always 0, so its
    weights get no gradient and stay at zero: a fine stream trained single-step ignores the forecast
    step instead of adding an untrained offset from the second step on. Rollout training (step 1)
    gives them a gradient and learns them. The parent's columns are left as built or loaded.

    When the members are still copies (``members_identical`` at forecast step 0, see
    :meth:`AnemoiEnsModelEncProcDec._encodes_once`), the fine encoder too runs on one member.
    """

    # Class-level defaults: a model pickled before the source switch reads the latent.
    fine_source = "latent"
    fine_source_dataset = None
    # latent_shuffled: the latents read by the current forecast, the one the next call reads first, and
    # the one set for the next call only (set_shuffled_latent).
    _fine_shuffled_latent: Optional[Tensor] = None
    _fine_previous_latent: Optional[Tensor] = None
    _fine_set_latent: Optional[Tensor] = None
    # Decoder noise. The smoothing matrices follow from the points' coordinates; they are built at the first
    # call and are neither saved nor pickled.
    fine_decoder_noise_scales: Optional[tuple[float, ...]] = None
    _fine_decoder_noise_matrices: Optional[dict] = None

    def __init__(
        self,
        *,
        model_config: DotDict,
        static_graph_data: HeteroData,
        dynamic_graph_config: DotDict,
        data_indices: dict[str, IndexCollection],
        statistics: dict[str, dict],
        n_step_input: dict[str, int],
        n_step_output: dict[str, int],
    ) -> None:
        # Read before super().__init__, which keeps the coordinates of the fine mesh (see
        # _static_coordinate_node_names) and builds the fine modules.
        fine_level = DotDict(model_config).get("fine_level")
        assert fine_level is not None, f"{type(self).__name__} needs a model.fine_level block."
        self.fine_enabled = fine_level.get("enabled", True)
        self.fine_dataset = fine_level.dataset
        self.fine_hidden_name = fine_level.hidden_nodes_name
        self.fine_source = fine_level.coarse_to_fine.get("source", "latent")
        self.fine_source_dataset = fine_level.coarse_to_fine.get("source_dataset")
        self.fine_node_trainable_parameters = dict(fine_level.get("node_trainable_parameters") or {})
        assert self.fine_source in COARSE_TO_FINE_SOURCES, (
            f"fine_level.coarse_to_fine.source must be one of {COARSE_TO_FINE_SOURCES}, got '{self.fine_source}'."
        )
        assert self.fine_source_dataset is None or self.fine_source == "decoded", (
            "fine_level.coarse_to_fine.source_dataset is only read with source: decoded."
        )
        super().__init__(
            model_config=model_config,
            static_graph_data=static_graph_data,
            dynamic_graph_config=dynamic_graph_config,
            data_indices=data_indices,
            statistics=statistics,
            n_step_input=n_step_input,
            n_step_output=n_step_output,
        )

    def _calculate_target_dim(self, dataset_name: str) -> int:
        # The fine level decodes its dataset with its own target features; the parent sees no decoder for it.
        if dataset_name == self.fine_dataset:
            return 0
        return super()._calculate_target_dim(dataset_name)

    def _calculate_input_dim(self, dataset_name: str) -> int:
        input_dim = super()._calculate_input_dim(dataset_name)
        if dataset_name == self.fine_dataset:
            input_dim += self.fine_node_trainable_parameters.get(dataset_name, 0)
        return input_dim

    def _uses_residual(self, dataset_name: str) -> bool:
        # The fine level encodes and decodes its dataset; the parent's routing does not name it.
        return dataset_name == self.fine_dataset or super()._uses_residual(dataset_name)

    def _conditions_on_residual(self, dataset_name: str) -> bool:
        if dataset_name == self.fine_dataset:
            return self.condition_on_residual and dataset_name in self._datasets_with_residual
        return super()._conditions_on_residual(dataset_name)

    def encoded_input_dim(self, dataset_name: str) -> int:
        # The fine encoder is not in the parent's encoder routing; it reads the dataset's own input.
        if dataset_name == self.fine_dataset:
            return self.input_dim[dataset_name]
        return super().encoded_input_dim(dataset_name)

    def _static_coordinate_node_names(self) -> list[str]:
        return [*super()._static_coordinate_node_names(), self.fine_hidden_name]

    def _check_fine_routing(self, static_graph: HeteroData) -> None:
        """The fine dataset and mesh must stay out of the parent's routing, and exist in the graph."""
        name, fine_hidden = self.fine_dataset, self.fine_hidden_name
        assert name in self.dataset_names, (
            f"fine_level.dataset '{name}' is not one of the datasets {self.dataset_names}."
        )
        assert name not in self.input_datasets and name not in self.target_datasets, (
            f"Dataset '{name}' is encoded or decoded by model.encoders/decoders; the fine level encodes and decodes "
            "it, so remove it from those."
        )
        assert len(self.hidden_names) == 1 and fine_hidden not in self.hidden_names, (
            f"The fine level needs one global hidden mesh and its own fine mesh, got global meshes {self.hidden_names} "
            f"and fine mesh '{fine_hidden}'. Route every dataset (including '{name}') to the global mesh in "
            "model.model.hidden_nodes_name."
        )
        assert self.is_dataset_static[name], f"The fine-level dataset '{name}' must be gridded."
        trainables = {n: self.node_attributes.num_trainable_parameters[n] for n in (name, fine_hidden)}
        assert not any(trainables.values()), (
            f"node_trainable_parameters must be 0 for the fine level's node sets, got {trainables}: they would add keys "
            "to the parent's node_attributes, which must stay as pretrained. Set them in "
            "fine_level.node_trainable_parameters instead."
        )
        unknown = set(self.fine_node_trainable_parameters) - {name, fine_hidden}
        assert not unknown, (
            f"fine_level.node_trainable_parameters only takes '{name}' and '{fine_hidden}', got {unknown}."
        )
        if self.fine_source == "decoded":
            source = self.fine_source_dataset
            assert source in self.target_datasets and source != name, (
                f"fine_level.coarse_to_fine.source_dataset '{source}' must be a dataset the global model decodes, "
                f"one of {sorted(self.target_datasets)}."
            )
            assert self.is_dataset_static[source], f"The decoded source dataset '{source}' must be gridded."
        for edge_type in self._fine_edge_types().values():
            assert edge_type in static_graph.edge_types, f"The graph has no '{edge_type}' edges for the fine level."

    def _fine_edge_types(self) -> dict[str, tuple[str, str, str]]:
        name, fine_hidden, hidden = self.fine_dataset, self.fine_hidden_name, self.hidden_names[0]
        coarse = self.fine_source_dataset if self.fine_source == "decoded" else hidden
        return {
            "encoder": (name, "to", fine_hidden),
            "coarse_to_fine": (coarse, "to", fine_hidden),
            "noise": (hidden, "to", fine_hidden),
            "processor": (fine_hidden, "to", fine_hidden),
            "decoder": (fine_hidden, "to", name),
        }

    def _build_networks(
        self,
        model_config: DotDict,
        static_graph: HeteroData,
        dynamic_graph_config: DotDict,
    ) -> None:
        super()._build_networks(model_config, static_graph, dynamic_graph_config)
        if self.fine_source == "decoded" and self.fine_source_dataset is None:
            decoded = sorted(set(self.target_datasets) - {self.fine_dataset})
            assert len(decoded) == 1, (
                f"The global model decodes {decoded}: name one in fine_level.coarse_to_fine.source_dataset."
            )
            self.fine_source_dataset = decoded[0]
        self._check_fine_routing(static_graph)
        LOGGER.info(
            "Dataset %s is encoded and decoded by the fine level, on %s, which reads the global %s%s.",
            self.fine_dataset,
            self.fine_hidden_name,
            self.fine_source,
            f" forecast of {self.fine_source_dataset}" if self.fine_source == "decoded" else "",
        )

        fine_level = model_config.fine_level
        num_channels = fine_level.num_channels
        edge_types = self._fine_edge_types()

        self.fine_node_attributes = NodeTrainableParameters(
            self.fine_node_trainable_parameters,
            HeteroData(
                {n: {"num_nodes": static_graph[n].num_nodes} for n in (self.fine_dataset, self.fine_hidden_name)}
            ),
        )

        def graph_provider(component: str, mapper_config: DotDict):
            src, _, dst = edge_types[component]
            return create_graph_provider(
                graph=static_graph[edge_types[component]],
                edge_attribute_names=mapper_config.get("sub_graph_edge_attributes"),
                src_size=static_graph[src].num_nodes,
                dst_size=static_graph[dst].num_nodes,
                trainable_size=mapper_config.get("trainable_size", 0),
                attention_weight_attribute=mapper_config.get("attention_weight_attribute"),
            )

        self.fine_encoder_graph_provider = graph_provider("encoder", fine_level.encoder)
        self.fine_encoder = instantiate(
            fine_level.encoder,
            _recursive_=False,  # Avoids instantiation of layer_kernels here
            in_channels_src=self.input_dim[self.fine_dataset],
            in_channels_dst=COORDS_DIM + self.fine_node_attributes.num_trainable_parameters[self.fine_hidden_name],
            edge_dim=self.fine_encoder_graph_provider.edge_dim,
        )

        # source and source_dataset are read in __init__; the rest configures the mapper.
        coarse_to_fine = DotDict(
            {key: value for key, value in fine_level.coarse_to_fine.items() if key not in ("source", "source_dataset")}
        )
        if self.fine_source == "decoded":
            coarse_channels = self.output_dim[self.fine_source_dataset]
        else:
            coarse_channels = self.latent_aggregator.hidden_dim
        self.coarse_to_fine_graph_provider = graph_provider("coarse_to_fine", coarse_to_fine)
        self.coarse_to_fine = instantiate(
            coarse_to_fine,
            _recursive_=False,
            in_channels_src=coarse_channels,
            in_channels_dst=num_channels,
            out_channels_dst=num_channels,
            edge_dim=self.coarse_to_fine_graph_provider.edge_dim,
        )

        self.fine_noise_injector = None
        processor_kwargs = {}
        if fine_level.get("noise_injector") is not None:
            # Its draw is seeded from the RNG state the parent's draw leaves behind, new at every step.
            assert isinstance(self.noise_injector, NoiseConditioning), (
                "fine_level.noise_injector needs a global model with NoiseConditioning as noise_injector."
            )
            self.fine_noise_injector = instantiate(fine_level.noise_injector, _recursive_=False)
            condition_shape = self.noise_injector.noise_channels + self.fine_noise_injector.noise_channels
            processor_kwargs["layer_kernels"] = {"LayerNorm": {"condition_shape": condition_shape}}  # merged

        # The neighbours follow from the graph, so they are not saved: checkpoints have the same keys with or
        # without the smoothing.
        smoothing = fine_level.get("noise_smoothing_neighbours")
        neighbours = None
        if smoothing is not None:
            if self.fine_noise_injector is None:
                raise ValueError("fine_level.noise_smoothing_neighbours needs fine_level.noise_injector.")
            if self.fine_noise_injector.noise_graph_provider is not None:
                raise ValueError(
                    "fine_level.noise_smoothing_neighbours needs a fine noise drawn on the fine nodes, "
                    "without noise_matrix or noise_edges_name."
                )
            neighbours = nearest_nodes(static_graph[self.fine_hidden_name].x, int(smoothing))
            LOGGER.info("Fine noise averaged over the %d nearest fine nodes.", neighbours.shape[1])
        self.register_buffer("fine_noise_neighbours", neighbours, persistent=False)

        self.fine_processor_graph_provider = graph_provider("processor", fine_level.processor)
        self.fine_processor = instantiate(
            fine_level.processor,
            _recursive_=False,
            edge_dim=self.fine_processor_graph_provider.edge_dim,
            **processor_kwargs,
        )

        # The global noise conditioning, projected onto the fine mesh.
        self.fine_noise_projection = ProjectionGraphProvider(
            graph=static_graph,
            edges_name=edge_types["noise"],
            edge_weight_attribute=fine_level.get("noise_edge_weight_attribute"),
            row_normalize=True,
        )
        self.fine_noise_projector = SparseProjector(
            num_chunks=model_config.get("sparse_projector", {}).get("num_chunks", 1)
        )

        self.fine_target_features = create_decoding_target_features(
            fine_level.decoder.get("target_node_features", ["encoded_data"]), [self.fine_dataset], self
        )
        for feature in self.fine_target_features.features:
            if not isinstance(feature, EncodedDataFeature):  # it checks the parent's encoders; the fine one exists
                feature.validate()
        self.fine_decoder_graph_provider = graph_provider("decoder", fine_level.decoder.mapper)
        decoder_kwargs = {}
        self.fine_decoder_noise_injector = None
        scales = fine_level.decoder.get("noise_length_scales_km")
        if fine_level.decoder.get("noise_injector") is not None:
            self.fine_decoder_noise_injector = instantiate(fine_level.decoder.noise_injector, _recursive_=False)
            if self.fine_decoder_noise_injector.noise_graph_provider is not None:
                raise ValueError(
                    "fine_level.decoder.noise_injector draws on the dataset's points: no noise_matrix or noise_edges_name."
                )
            channels = self.fine_decoder_noise_injector.noise_channels
            if scales is not None and any(scale > 0 for scale in scales):
                if len(scales) != channels:
                    raise ValueError(
                        f"fine_level.decoder.noise_length_scales_km has {len(scales)} values, the noise {channels} channels."
                    )
                self.fine_decoder_noise_scales = tuple(float(scale) for scale in scales)
            # The norms keep the weights of nn.LayerNorm and gain a scale and bias from the noise, zero at first.
            decoder_kwargs["layer_kernels"] = {  # merged
                "LayerNorm": {
                    "_target_": "anemoi.models.layers.normalization.AffineConditionalLayerNorm",
                    "condition_shape": channels,
                }
            }
        elif scales is not None:
            raise ValueError("fine_level.decoder.noise_length_scales_km needs fine_level.decoder.noise_injector.")
        self.fine_decoder = instantiate(
            fine_level.decoder.mapper,
            _recursive_=False,
            in_channels_src=num_channels,
            in_channels_dst=self.fine_target_features.dim,
            out_channels_dst=self.output_dim[self.fine_dataset],
            edge_dim=self.fine_decoder_graph_provider.edge_dim,
            **decoder_kwargs,
        )
        if fine_level.decoder.get("attention_start_from_weights", False):
            # Learned attention that starts as the fixed blend: with the query norm's scale at zero every score is 0,
            # and the attention is softmax(log w) = w / sum(w). The scale then grows from the gradient of the loss.
            block = self.fine_decoder.proc
            if not (block.weighted_attention and not block.weight_only_attention and block.qk_norm):
                raise ValueError(
                    "fine_level.decoder.attention_start_from_weights needs attention_weight_attribute, qk_norm and "
                    "attention_weight_only false in fine_level.decoder.mapper."
                )
            torch.nn.init.zeros_(block.q_norm.weight)
        self.fine_decoder_noise_free_variables = tuple(fine_level.decoder.get("noise_free_variables") or ())
        if self.fine_decoder_noise_free_variables:
            if self.fine_decoder_noise_injector is None:
                raise ValueError("fine_level.decoder.noise_free_variables needs fine_level.decoder.noise_injector.")
            name_to_index = self.data_indices[self.fine_dataset].model.output.name_to_index
            missing = [v for v in self.fine_decoder_noise_free_variables if v not in name_to_index]
            if missing:
                raise ValueError(f"fine_level.decoder.noise_free_variables: {missing} are not outputs of the model.")
            self.register_buffer(
                "fine_decoder_noise_free_mask",
                torch.zeros(len(name_to_index), dtype=torch.bool).index_fill_(
                    0, torch.as_tensor([name_to_index[v] for v in self.fine_decoder_noise_free_variables]), True
                ),
                persistent=False,
            )

        assert self.fine_encoder.hidden_dim == num_channels and self.fine_processor.num_channels == num_channels, (
            f"fine_level.encoder and fine_level.processor must have fine_level.num_channels ({num_channels}) channels, "
            f"got {self.fine_encoder.hidden_dim} and {self.fine_processor.num_channels}."
        )
        # A random draw in the fine stream would shift the global noise of the next step.
        fine_modules = (self.fine_encoder, self.coarse_to_fine, self.fine_processor, self.fine_decoder)
        assert not any(_uses_dropout(module) for module in fine_modules), "The fine level must not use dropout."
        self._zero_fine_fcstep_weights()

    def _zero_fine_fcstep_weights(self) -> None:
        """Zero the fine weights that read the forecast-step column (see the class docstring)."""
        name = self.fine_dataset
        # _condition_source appends the forecast step after the input, then the residual conditioning.
        column = self.input_dim[name] - 1
        if self._conditions_on_residual(name):
            column -= self.num_input_channels_prognostic[name]
        with torch.no_grad():
            self.fine_encoder.emb_nodes_src.weight[:, column] = 0.0
            offset = 0  # the target features are concatenated in order
            for feature in self.fine_target_features.features:
                if isinstance(feature, EncodedDataFeature):
                    assert feature.dim == self.input_dim[name], "encoded_data must be the fine encoder's input."
                    self.fine_decoder.emb_nodes_dst.weight[:, offset + column] = 0.0
                offset += feature.dim

    def forward(
        self,
        batch: Batch,
        target_forcings: Batch,
        target_template: dict[str, BaseTemplate],
        *,
        fcstep: int = 0,
        model_comm_group: Optional[ProcessGroup] = None,
        members_identical: bool = False,
        **kwargs,
    ) -> Batch:
        """Forward pass: the parent's, plus the fine-level output when the regional dataset is predicted.

        With the fine level off, or without the regional dataset in the batch or the template, this is
        the parent's forward.
        """
        name = self.fine_dataset
        if not self.fine_enabled or name not in batch or name not in target_template:
            return super().forward(
                batch,
                target_forcings,
                target_template,
                fcstep=fcstep,
                model_comm_group=model_comm_group,
                members_identical=members_identical,
                **kwargs,
            )
        if model_is_distributed(model_comm_group):
            raise NotImplementedError("The fine level does not support model sharding; use one GPU per model.")

        latent = self._process_latent(
            batch, fcstep=fcstep, model_comm_group=model_comm_group, members_identical=members_identical
        )
        x_out_dict = self._decode_latent(latent, batch, target_forcings, target_template, model_comm_group)
        x_out_dict[name] = self._forward_fine(
            latent,
            batch,
            target_forcings,
            target_template[name],
            model_comm_group=model_comm_group,
            global_forecast=x_out_dict,
        )
        return Batch(x_out_dict)

    def _forward_fine(
        self,
        latent: ProcessedLatent,
        batch: Batch,
        target_forcings: Batch,
        target_template: BaseTemplate,
        model_comm_group: Optional[ProcessGroup] = None,
        global_forecast: Optional[dict[str, "Source"]] = None,
    ) -> "Source":
        """Encode the regional dataset on the fine mesh, add the global state, process and decode it.

        ``global_forecast`` holds the parent's output per dataset; only ``source: decoded`` reads it.
        """
        name = self.fine_dataset
        batch_size = latent.batch_ens_size
        encoder_input = first_member(batch[name]) if latent.encoded_once else batch[name]
        encoder_batch_size = batch.batch_size if latent.encoded_once else batch_size

        fine_coordinates = self._hidden_coordinates(self.fine_hidden_name).to(batch.device)
        x_fine = einops.repeat(latlons_to_sincos(fine_coordinates), "n f -> (repeat n) f", repeat=encoder_batch_size)
        fine_trainable = self._fine_node_trainable(self.fine_hidden_name, encoder_batch_size)
        if fine_trainable is not None:
            x_fine = torch.cat([x_fine, fine_trainable.to(x_fine)], dim=-1)
        shard_sizes_fine = get_shard_sizes(x_fine, 0, model_comm_group)
        x_fine = shard_tensor(x_fine, 0, shard_sizes_fine, model_comm_group)

        # Encoder
        data_coords, x_data, _, shard_sizes_data, _, _ = self._assemble_input(
            encoder_input, batch_size=encoder_batch_size, model_comm_group=model_comm_group, dataset_name=name
        )
        data_trainable = self._fine_node_trainable(name, encoder_batch_size)
        if data_trainable is not None:
            if shard_sizes_data is not None:
                data_trainable = shard_tensor(data_trainable, 0, shard_sizes_data, model_comm_group)
            x_data = torch.cat([x_data, data_trainable.to(x_data.dtype)], dim=-1)
        # _assemble_input builds a residual only for datasets the parent decodes; the fine level decodes this one.
        x_skip = None
        if name in self.residual:
            x_skip = self.residual[name](
                encoder_input.values,
                grid_shard_sizes=shard_sizes_data,
                model_comm_group=model_comm_group,
                n_step_output=self.n_step_output[name],
            )
        edge_attr, edge_index, edge_shard_sizes = self.fine_encoder_graph_provider.get_edges(
            batch_size=encoder_batch_size,
            src_coords=data_coords,
            dst_coords=fine_coordinates,
            model_comm_group=model_comm_group,
        )
        source = EncoderSource(
            dataset_name=name,
            x_data_latent=x_data,
            x_skip=x_skip,
            edge_attr=edge_attr.to(dtype=x_data.dtype),
            edge_index=edge_index,
            shard_info=BipartiteGraphShardInfo(
                src_nodes=shard_sizes_data, dst_nodes=shard_sizes_fine, edges=edge_shard_sizes
            ),
        )
        source = self._condition_source(source, latent.fcstep)
        x_data_latent, x_fine = self.fine_encoder(
            (source.x_data_latent, x_fine),
            batch_size=encoder_batch_size,
            shard_info=source.shard_info,
            edge_attr=source.edge_attr,
            edge_index=source.edge_index,
            model_comm_group=model_comm_group,
            keep_x_dst_sharded=True,
        )
        if latent.encoded_once:
            if torch.is_autocast_enabled(x_data_latent.device.type):
                # The decoder embeds it in this precision; repeating it in float32 would take twice the memory.
                x_data_latent = x_data_latent.to(torch.get_autocast_dtype(x_data_latent.device.type))
            x_data_latent = repeat_members(x_data_latent, batch.batch_size, batch.ensemble_size)
            x_fine = repeat_members(x_fine, batch.batch_size, batch.ensemble_size)
            shard_sizes_fine = get_shard_sizes(x_fine, 0, model_comm_group)

        # Coarse to fine: the fine nodes attend to the global state, detached so that the regional
        # loss does not train the global model.
        x_coarse, coarse_coordinates, shard_sizes_coarse, edge_dtype = self._coarse_source(
            latent, global_forecast, num_samples=batch.batch_size, model_comm_group=model_comm_group
        )
        edge_attr, edge_index, edge_shard_sizes = self.coarse_to_fine_graph_provider.get_edges(
            batch_size=batch_size,
            src_coords=coarse_coordinates,
            dst_coords=fine_coordinates,
            model_comm_group=model_comm_group,
        )
        x_fine = x_fine + self.coarse_to_fine(
            (x_coarse, x_fine),
            batch_size=batch_size,
            shard_info=BipartiteGraphShardInfo(
                src_nodes=shard_sizes_coarse, dst_nodes=shard_sizes_fine, edges=edge_shard_sizes
            ),
            edge_attr=edge_attr.to(dtype=edge_dtype),
            edge_index=edge_index,
            model_comm_group=model_comm_group,
            keep_x_dst_sharded=True,
        )

        # Processor
        noise_kwargs = {}
        if latent.latent_noise is not None:
            noise_kwargs["cond"] = self._fine_noise(latent.latent_noise.detach(), batch_size)
        # Absent in models pickled before fine_level.noise_injector existed.
        if getattr(self, "fine_noise_injector", None) is not None:
            independent_noise = self._fine_independent_noise(
                x_fine,
                batch_size=batch.batch_size,
                ensemble_size=batch.ensemble_size,
                grid_size=fine_coordinates.shape[0],
                grid_shard_sizes=shard_sizes_fine,
                model_comm_group=model_comm_group,
            )
            noise_kwargs["cond"] = torch.cat([noise_kwargs["cond"], independent_noise], dim=-1)
        edge_attr, edge_index, edge_shard_sizes = self.fine_processor_graph_provider.get_edges(
            src_coords=fine_coordinates,
            dst_coords=fine_coordinates,
            batch_size=batch_size,
            model_comm_group=model_comm_group,
        )
        x_fine_proc = self.fine_processor(
            x=x_fine,
            batch_size=batch_size,
            shard_info=GraphShardInfo(nodes=shard_sizes_fine, edges=edge_shard_sizes),
            edge_attr=edge_attr.to(device=x_fine.device, dtype=x_fine.dtype),
            edge_index=edge_index.to(x_fine.device),
            model_comm_group=model_comm_group,
            **noise_kwargs,
        )
        if self.latent_skip:
            x_fine_proc = x_fine_proc + x_fine

        # Decoder
        flat_template = target_template.flatten()
        x_target = self.fine_target_features.tensor(
            batch[name],
            x_data_latent,
            target_forcings.get(name, None),
            flat_template,
            batch_size=batch_size,
            model_comm_group=model_comm_group,
            dataset_name=name,
        )
        edge_attr, edge_index, edge_shard_sizes = self.fine_decoder_graph_provider.get_edges(
            batch_size=batch_size,
            src_coords=fine_coordinates,
            dst_coords=flat_template.coordinates,
            model_comm_group=model_comm_group,
        )
        decoder_kwargs = {}
        # Absent in models pickled before fine_level.decoder.noise_injector existed.
        if getattr(self, "fine_decoder_noise_injector", None) is not None:
            # (None, noise): the fine nodes are not conditioned again, the dataset's points are.
            decoder_kwargs["cond"] = (
                None,
                self._fine_decoder_noise(
                    x_target,
                    target_template.coordinates,
                    batch_size=batch.batch_size,
                    ensemble_size=batch.ensemble_size,
                    model_comm_group=model_comm_group,
                ),
            )
        x_out = self.fine_decoder(
            (x_fine_proc, x_target),
            batch_size=batch_size,
            shard_info=BipartiteGraphShardInfo(
                src_nodes=shard_sizes_fine, dst_nodes=flat_template.shard_sizes, edges=edge_shard_sizes
            ),
            edge_attr=edge_attr.to(dtype=x_fine_proc.dtype),
            edge_index=edge_index,
            model_comm_group=model_comm_group,
            keep_x_dst_sharded=latent.in_out_sharded[name],
            **decoder_kwargs,
        )
        # Absent in models pickled before fine_level.decoder.noise_free_variables existed.
        if getattr(self, "fine_decoder_noise_free_variables", ()):
            # These outputs come from a second pass of the decoder with the noise at zero (its embedding of zero noise):
            # members then differ in them only as far as the fine nodes differ. The other outputs keep the noise.
            decoder_kwargs["cond"] = (
                None,
                self._fine_decoder_noise(
                    x_target,
                    target_template.coordinates,
                    batch_size=batch.batch_size,
                    ensemble_size=batch.ensemble_size,
                    model_comm_group=model_comm_group,
                    zero=True,
                ),
            )
            x_out_still = self.fine_decoder(
                (x_fine_proc, x_target),
                batch_size=batch_size,
                shard_info=BipartiteGraphShardInfo(
                    src_nodes=shard_sizes_fine, dst_nodes=flat_template.shard_sizes, edges=edge_shard_sizes
                ),
                edge_attr=edge_attr.to(dtype=x_fine_proc.dtype),
                edge_index=edge_index,
                model_comm_group=model_comm_group,
                keep_x_dst_sharded=latent.in_out_sharded[name],
                **decoder_kwargs,
            )
            x_out = torch.where(self.fine_decoder_noise_free_mask, x_out_still, x_out)
        return self._assemble_output(
            x_out,
            source.x_skip,
            target_template,
            dtype=x_out.dtype,
            dataset_name=name,
            target_forcings=target_forcings.get(name, None),
        )

    def _fine_node_trainable(self, name: str, batch_size: int) -> Optional[Tensor]:
        """The fine trainable node parameters of ``name``, repeated per sample, or None."""
        # Absent in models pickled before fine_level.node_trainable_parameters existed.
        fine_node_attributes = getattr(self, "fine_node_attributes", None)
        return None if fine_node_attributes is None else fine_node_attributes(name, batch_size=batch_size)

    def _coarse_source(
        self,
        latent: ProcessedLatent,
        global_forecast: Optional[dict[str, "Source"]],
        num_samples: int,
        model_comm_group: Optional[ProcessGroup] = None,
    ) -> tuple[Tensor, Tensor, ShardSizes, torch.dtype]:
        """What the coarse-to-fine mapper reads (see the class docstring), detached.

        Returns the source rows, ``(batch ensemble grid, channels)``, their coordinates and shard sizes,
        and the dtype of the edge attributes.
        """
        if self.fine_source == "decoded":
            name = self.fine_source_dataset
            if global_forecast is None or name not in global_forecast:
                raise ValueError(f"The fine level reads the global forecast of '{name}': predict it in the same call.")
            forecast = global_forecast[name]
            x_coarse = forecast.flatten().values.detach()
            return x_coarse, forecast.coordinates, get_shard_sizes(x_coarse, 0, model_comm_group), x_coarse.dtype

        x_coarse = latent.x_latent.detach()
        if self.fine_source == "latent_shuffled":
            x_coarse = self._shuffled_latent(x_coarse, num_samples, first_step=latent.fcstep == 0)
        return x_coarse, latent.hidden_coordinates, latent.shard_sizes_hidden, latent.edge_dtype

    def set_shuffled_latent(self, latent: Tensor) -> None:
        """Make the next call of a ``latent_shuffled`` model read ``latent``, whatever its forecast step.

        ``latent`` has the rows of that call's global latent, ``(batch ensemble grid, channels)``. The
        call still keeps its own first-step latent for the next one. Evaluation sets the donor this way
        before every call (see the class docstring).
        """
        assert self.fine_source == "latent_shuffled", (
            f"The fine level reads the {self.fine_source}, not a shuffled one."
        )
        self._fine_set_latent = latent.detach()

    def _shuffled_latent(self, x_latent: Tensor, num_samples: int, first_step: bool) -> Tensor:
        """The global latent of the previous sample at its first step, member by member."""
        if self._fine_set_latent is not None:
            latent, self._fine_set_latent = self._fine_set_latent, None
            if latent.shape != x_latent.shape:
                raise ValueError(
                    f"The latent set to read has shape {tuple(latent.shape)}, the call's {tuple(x_latent.shape)}."
                )
            if first_step:
                self._fine_previous_latent = x_latent.reshape(num_samples, -1, x_latent.shape[-1])[-1:].clone()
            return latent.to(x_latent)
        x_latent = x_latent.reshape(num_samples, -1, x_latent.shape[-1])
        if first_step:
            previous = self._fine_previous_latent
            if previous is None or previous.shape[1:] != x_latent.shape[1:]:
                LOGGER.warning("No global latent of a previous sample of this shape: the fine stream reads zeros.")
                previous = torch.zeros_like(x_latent[:1])
            # torch.cat makes new tensors, also from latents kept under torch.inference_mode.
            self._fine_shuffled_latent = torch.cat([previous.to(x_latent), x_latent[:-1]])
            self._fine_previous_latent = x_latent[-1:].clone()
        shuffled = self._fine_shuffled_latent
        if shuffled is None or shuffled.shape != x_latent.shape:
            raise RuntimeError("source latent_shuffled: a forecast must start at fcstep 0.")
        return shuffled.reshape(-1, x_latent.shape[-1])

    def __getstate__(self) -> dict:
        # The latents kept for latent_shuffled belong to this process's run, not to the model.
        state = super().__getstate__()
        state.pop("_fine_shuffled_latent", None)
        state.pop("_fine_previous_latent", None)
        state.pop("_fine_set_latent", None)
        state.pop("_fine_decoder_noise_matrices", None)
        return state

    def _fine_noise(self, latent_noise: Tensor, batch_size: int) -> Tensor:
        """The global noise conditioning, one row per global node, averaged onto the fine nodes."""
        noise = einops.rearrange(latent_noise, "(batch grid) vars -> batch grid vars", batch=batch_size)
        # In float32: get_edges(dtype=...) would replace the stored matrix with the cast copy, and sparse
        # products have no bfloat16 kernel on CPU.
        matrix = self.fine_noise_projection.get_edges(device=noise.device)
        noise = self.fine_noise_projector(noise.float(), matrix).to(latent_noise.dtype)
        return einops.rearrange(noise, "batch grid vars -> (batch grid) vars")

    def _fine_independent_noise(self, x_fine: Tensor, **kwargs) -> Tensor:
        """The embedded noise of the fine mesh: one independent draw per sample, member and fine node.

        The RNG is reseeded for the draw, from its own state, and put back afterwards: the parent's next
        draw is the one it makes without the fine noise. As a function of the RNG state, the noise is new
        at every step (the parent has just drawn), differs between ranks that hold different members, is
        the same on the ranks of a model group, and comes back when activation checkpointing restores the
        RNG state. Without the reseeding it would be the parent's noise of the next step.
        """
        # Absent in models pickled before fine_level.noise_smoothing_neighbours existed.
        neighbours = getattr(self, "fine_noise_neighbours", None)
        if neighbours is not None:
            if model_is_distributed(kwargs.get("model_comm_group")):
                raise NotImplementedError(
                    "fine_level.noise_smoothing_neighbours needs all fine nodes on one rank; use one GPU per model."
                )
            kwargs["noise_transform"] = self._smooth_fine_noise
        return self._draw_from_own_stream(self.fine_noise_injector, x_fine, stream=0, **kwargs)

    @staticmethod
    def _draw_from_own_stream(injector: NoiseConditioning, x: Tensor, stream: int, **kwargs) -> Tensor:
        """The embedded noise of ``injector``, drawn from stream ``stream`` of the current RNG state.

        The generator is reseeded with the ``stream + 1``-th number it would draw next, and put back
        afterwards. Streams of one state are independent of each other, and none moves the generator.
        """
        device = x.device
        generator = torch.cuda.default_generators[device.index] if device.type == "cuda" else torch.default_generator
        state = generator.get_state()
        try:
            for _ in range(stream + 1):
                seed = torch.randint(2**63 - 1, (1,), generator=generator, device=device)
            generator.manual_seed(int(seed))
            return injector(x, **kwargs)[1]
        finally:
            generator.set_state(state)

    def _fine_decoder_noise(
        self,
        x_target: Tensor,
        coordinates: Tensor,
        batch_size: int,
        ensemble_size: int,
        model_comm_group: Optional[ProcessGroup] = None,
        zero: bool = False,
    ) -> Tensor:
        """The embedded noise of the decoder: one draw per sample, member and point of the regional dataset.

        With ``zero``, the embedding of noise that is zero everywhere (for ``noise_free_variables``).

        Drawn as the fine-mesh noise is (see :meth:`_fine_independent_noise`), from the next stream of the
        same RNG state: the parent's and the fine mesh's draws are the ones they make without it. Channels
        with a length scale are smoothed over the points of each member.
        """
        if model_is_distributed(model_comm_group):
            raise NotImplementedError("fine_level.decoder.noise_injector needs all points on one rank.")
        grid_size = coordinates.shape[0]
        transform = None
        if self.fine_decoder_noise_scales is not None:
            matrices = self._decoder_noise_matrices(coordinates, x_target.device)

            def transform(noise: Tensor) -> Tensor:
                # (batch ensemble grid, channels) -> one column per sample, member and channel
                # In float32, whatever the autocast: sparse products have no bfloat16 kernel on CPU.
                columns = noise.reshape(-1, grid_size, noise.shape[-1]).permute(1, 0, 2).float()
                out = columns.clone()
                with torch.autocast(device_type=noise.device.type, enabled=False):
                    for scale, matrix in matrices.items():
                        channels = [i for i, value in enumerate(self.fine_decoder_noise_scales) if value == scale]
                        smooth = torch.sparse.mm(matrix, columns[:, :, channels].reshape(grid_size, -1))
                        out[:, :, channels] = smooth.reshape(grid_size, -1, len(channels)).to(out.dtype)
                return out.permute(1, 0, 2).reshape(noise.shape).to(noise.dtype)

        if zero:
            transform = torch.zeros_like
        return self._draw_from_own_stream(
            self.fine_decoder_noise_injector,
            x_target,
            stream=1,
            batch_size=batch_size,
            ensemble_size=ensemble_size,
            grid_size=grid_size,
            grid_shard_sizes=None,
            model_comm_group=model_comm_group,
            noise_transform=transform,
        )

    def _decoder_noise_matrices(self, coordinates: Tensor, device: torch.device) -> dict[float, Tensor]:
        """The smoothing matrix of every length scale above 0, built at the first call for these points."""
        matrices = self._fine_decoder_noise_matrices
        if matrices is None or any(m.device != device or m.shape[0] != len(coordinates) for m in matrices.values()):
            scales = sorted({scale for scale in self.fine_decoder_noise_scales if scale > 0})
            matrices = {scale: smoothing_matrix(coordinates, scale).to(device) for scale in scales}
            LOGGER.info(
                "Decoder noise smoothed over %s km: %s neighbours per point on average.",
                scales,
                [round(m._nnz() / m.shape[0], 1) for m in matrices.values()],
            )
            self._fine_decoder_noise_matrices = matrices
        return matrices

    def _smooth_fine_noise(self, noise: Tensor) -> Tensor:
        """The drawn fine noise, ``(batch ensemble grid, channels)``, averaged over each node's nearest nodes.

        The mean of ``k`` independent standard normal values times ``sqrt(k)`` is standard normal again, so
        the variance is unchanged, exactly, not rescaled by a batch statistic. Two nodes are correlated by
        the fraction of their ``k`` neighbours they share.
        """
        neighbours = self.fine_noise_neighbours.to(noise.device)
        grid, k = neighbours.shape
        rows = noise.reshape(-1, grid, noise.shape[-1])
        return (rows[:, neighbours].sum(dim=2) / math.sqrt(k)).reshape(noise.shape)


def nearest_nodes(coordinates: Tensor, k: int) -> Tensor:
    """The ``k`` nearest nodes of each node, itself included, as ``(num_nodes, k)`` indices.

    ``coordinates`` are ``(num_nodes, 2)`` latitudes and longitudes in radians; the distance is the chord,
    which orders the nodes as the great-circle distance does.
    """
    lat, lon = coordinates.detach().cpu().double().numpy().T
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    if not 1 <= k <= len(xyz):
        raise ValueError(f"fine_level.noise_smoothing_neighbours must be between 1 and {len(xyz)}, got {k}.")
    _, index = cKDTree(xyz).query(xyz, k=k)
    index = index.reshape(len(xyz), k)
    if not (index == np.arange(len(xyz))[:, None]).any(axis=1).all():
        raise ValueError("Some fine nodes share their coordinates: their k nearest nodes are ambiguous.")
    return torch.from_numpy(index).long()


def smoothing_matrix(coordinates: Tensor, length_scale_km: float, radius_km: float = 6371.0) -> Tensor:
    """A sparse matrix, CSR, that turns white noise on the points into smooth noise of variance 1.

    ``coordinates`` are ``(num_points, 2)`` latitudes and longitudes in radians. Each row holds the biweight
    kernel ``(1 - d^2 / R^2)^2`` of the distances ``d < R`` to the points around, the point included, with
    ``R = sqrt(8) x length_scale_km``: a compact kernel whose standard deviation along any direction is the
    length scale. A row is divided by its Euclidean norm, so the variance is 1 at every point, also at the
    edge of the domain and where the points are denser.
    """
    lat, lon = coordinates.detach().cpu().double().numpy().T
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    reach = math.sqrt(8.0) * length_scale_km / radius_km  # as a chord, equal to the arc at these distances
    tree = cKDTree(xyz)
    pairs = tree.sparse_distance_matrix(tree, reach, output_type="coo_matrix")
    pairs.data = (1.0 - (pairs.data / reach) ** 2) ** 2
    matrix = pairs.tocsr()
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    matrix = matrix.multiply(1.0 / norms[:, None]).tocsr()
    matrix.sort_indices()
    return torch.sparse_csr_tensor(
        torch.from_numpy(matrix.indptr.astype(np.int32)),
        torch.from_numpy(matrix.indices.astype(np.int32)),
        torch.from_numpy(matrix.data.astype(np.float32)),
        size=matrix.shape,
    )
