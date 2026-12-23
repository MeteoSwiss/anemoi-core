# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""The nested ensemble model leaves the global path of its parent untouched and feeds a fine regional stream.

A small global model (``data`` on ``hidden``) with a regional dataset (``lam``) on a regional fine mesh
(``hidden_fine``), on CPU, for each source of the coarse-to-fine mapper.
"""

import pickle
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf
from pydantic import TypeAdapter, ValidationError
from torch.utils.checkpoint import checkpoint

from anemoi.models.data import Batch, TensorLayout
from anemoi.models.data.sources import GriddedSource
from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.distributed.shapes import balanced_shard_sizes
from anemoi.models.models import AnemoiEnsModelEncProcDec, AnemoiEnsModelEncProcDecNested
from anemoi.models.schemas.models import ModelSchema, NestedEnsModelSchema
from anemoi.models.utils.graphs import build_graph
from anemoi.utils.config import DotDict

from ..distributed._distributed_runner import _run_distributed_test

VARIABLES = {"data": ["a", "b"], "lam": ["c", "d", "e"]}
LAYOUT = TensorLayout(batch=0, time=1, ensemble=2, grid=3, variables=4)
ENSEMBLE_SIZE = 2
SOURCES = ("latent", "decoded", "latent_shuffled")
FINE_MODULES = {
    "fine_encoder",
    "fine_encoder_graph_provider",
    "coarse_to_fine",
    "coarse_to_fine_graph_provider",
    "fine_processor",
    "fine_processor_graph_provider",
    "fine_noise_projection",
    "fine_noise_projector",
    "fine_decoder",
    "fine_decoder_graph_provider",
    "fine_node_attributes",
}


def _graph():
    generator = torch.Generator().manual_seed(0)
    num_global = 80
    global_lat = torch.rad2deg(torch.asin(2 * torch.rand(num_global, generator=generator) - 1)).tolist()
    global_lon = (360 * torch.rand(num_global, generator=generator) - 180).tolist()
    lam_lat, lam_lon = np.meshgrid(np.arange(40.0, 51.0), np.arange(0.0, 16.0), indexing="ij")
    attributes = {
        "edge_length": {"_target_": "anemoi.graphs.edges.attributes.EdgeLength", "norm": "unit-max"},
        "edge_dirs": {"_target_": "anemoi.graphs.edges.attributes.EdgeDirection", "norm": "unit-std"},
    }

    def edges(source, target, *builders):
        return {"source_name": source, "target_name": target, "edge_builders": list(builders), "attributes": attributes}

    def knn(k):
        return {"_target_": "anemoi.graphs.edges.KNNEdges", "num_nearest_neighbours": k}

    cutoff = {"_target_": "anemoi.graphs.edges.CutOffEdges", "cutoff_factor": 0.6, "max_num_neighbours": 64}
    config = {
        "nodes": {
            "data": {
                "node_builder": {
                    "_target_": "anemoi.graphs.nodes.LatLonNodes",
                    "latitudes": global_lat,
                    "longitudes": global_lon,
                }
            },
            "hidden": {"node_builder": {"_target_": "anemoi.graphs.nodes.TriNodes", "resolution": 1}},
            "lam": {
                "node_builder": {
                    "_target_": "anemoi.graphs.nodes.LatLonNodes",
                    "latitudes": lam_lat.ravel().tolist(),
                    "longitudes": lam_lon.ravel().tolist(),
                }
            },
            "hidden_fine": {
                "node_builder": {
                    "_target_": "anemoi.graphs.nodes.LimitedAreaTriNodes",
                    "resolution": [4, 5],
                    "reference_node_name": "lam",
                    "mask_attr_name": None,
                    "margin_radius_km": 400,
                }
            },
        },
        "edges": [
            edges("data", "hidden", cutoff),
            edges("hidden", "hidden", {"_target_": "anemoi.graphs.edges.MultiScaleEdges", "x_hops": 1}),
            edges("hidden", "data", knn(3)),
            edges(
                "lam",
                "hidden_fine",
                cutoff,
                {"_target_": "anemoi.graphs.edges.ReversedKNNEdges", "num_nearest_neighbours": 1},
            ),
            edges("hidden_fine", "hidden_fine", {"_target_": "anemoi.graphs.edges.MultiScaleEdges", "x_hops": 1}),
            edges("hidden_fine", "lam", knn(3)),
            edges("hidden", "hidden_fine", knn(3)),
            edges("data", "hidden_fine", knn(3)),
        ],
    }
    graph, dynamic_graph_config = build_graph(
        DotDict(OmegaConf.create(config)), is_dataset_static={"data": True, "lam": True}, hidden_nodes_name="hidden"
    )
    return graph, dynamic_graph_config


def _model_config(
    num_channels: int = 16, fine_channels: int = 8, source: str = "latent", trainable: int = 0
) -> DictConfig:
    """``trainable`` sets the fine level's trainable edge and node parameter sizes; the parent has none."""
    layer_kernels = {
        "LayerNorm": {"_target_": "torch.nn.LayerNorm"},
        "Linear": {"_target_": "torch.nn.Linear"},
        "Activation": {"_target_": "torch.nn.GELU"},
    }
    conditional_kernels = {
        **layer_kernels,
        "LayerNorm": {
            "_target_": "anemoi.models.layers.normalization.ConditionalLayerNorm",
            "condition_shape": 4,
            "zero_init": False,  # so that the noise reaches the output from the first step
            "autocast": False,
        },
    }
    block = {
        "sub_graph_edge_attributes": ["edge_length", "edge_dirs"],
        "trainable_size": 0,
        "num_chunks": 1,
        "mlp_hidden_ratio": 2,
        "num_heads": 2,
        "qk_norm": False,
        "cpu_offload": False,
        "layer_kernels": layer_kernels,
        "graph_attention_backend": "pyg",
    }
    encoder = {"_target_": "anemoi.models.layers.mapper.GraphTransformerForwardMapper", **block}
    decoder = {
        "_target_": "anemoi.models.layers.mapper.GraphTransformerBackwardMapper",
        "initialise_data_extractor_zero": False,
        **block,
    }
    processor = {
        "_target_": "anemoi.models.layers.processor.GraphTransformerProcessor",
        **block,
        "num_layers": 2,
        "layer_kernels": conditional_kernels,
    }
    fine = {"num_channels": fine_channels, "trainable_size": trainable}
    return OmegaConf.create(
        {
            "model": {
                "_target_": "anemoi.models.models.AnemoiEnsModelEncProcDecNested",
                "hidden_nodes_name": "hidden",
                "latent_skip": True,
            },
            "condition_on_residual": False,
            "node_trainable_parameters": {},
            "latent_aggregator": {"_target_": "anemoi.models.layers.aggregator.SumAggregator"},
            "processor": {**processor, "num_channels": num_channels},
            "encoders": {"data": {"source_datasets": ["data"], "mapper": {**encoder, "num_channels": num_channels}}},
            "decoders": {
                "data": {
                    "target_datasets": ["data"],
                    "target_node_features": ["encoded_data"],
                    "mapper": {**decoder, "num_channels": num_channels},
                }
            },
            "residual": {
                "datasets": {
                    name: {"_target_": "anemoi.models.layers.residual.SkipConnection", "step": -1} for name in VARIABLES
                }
            },
            "bounding": {"datasets": {}},
            "noise_injector": {
                "_target_": "anemoi.models.layers.ensemble.NoiseConditioning",
                "noise_std": 1,
                "noise_channels_dim": 4,
                "noise_mlp_hidden_dim": 8,
                "layer_kernels": {"Activation": {"_target_": "torch.nn.GELU"}},
            },
            "fine_level": {
                "enabled": True,
                "dataset": "lam",
                "hidden_nodes_name": "hidden_fine",
                "num_channels": fine_channels,
                "node_trainable_parameters": {"lam": trainable, "hidden_fine": 2 * trainable},
                "encoder": {**encoder, **fine},
                "coarse_to_fine": {**decoder, **fine, "source": source},
                "processor": {**processor, **fine},
                "decoder": {"target_node_features": ["encoded_data"], "mapper": {**decoder, **fine}},
            },
        }
    )


def _build(model_class: type, graph, dynamic_graph_config, model_config=None) -> AnemoiEnsModelEncProcDec:
    data_indices = {
        name: IndexCollection(
            DictConfig({"forcing": [], "diagnostic": [], "target": []}), {v: i for i, v in enumerate(variables)}
        )
        for name, variables in VARIABLES.items()
    }
    statistics = {
        name: {
            key: np.full(len(variables), value)
            for key, value in (("mean", 0.0), ("stdev", 1.0), ("minimum", -1.0), ("maximum", 1.0))
        }
        for name, variables in VARIABLES.items()
    }
    return model_class(
        model_config=_model_config() if model_config is None else model_config,
        static_graph_data=graph,
        dynamic_graph_config=dynamic_graph_config,
        data_indices=data_indices,
        statistics=statistics,
        n_step_input=dict.fromkeys(VARIABLES, 2),
        n_step_output=dict.fromkeys(VARIABLES, 1),
    )


def _source(name: str, values: torch.Tensor, graph) -> GriddedSource:
    num_variables = len(VARIABLES[name])
    return GriddedSource(
        name=name,
        variables=VARIABLES[name],
        layout=LAYOUT,
        statistics={key: np.zeros(num_variables) for key in ("mean", "stdev", "minimum", "maximum")},
        values=values,
        coordinates=graph[name].x.float(),
    )


def _inputs(graph, seed: int = 1, batch_size: int = 1) -> Batch:
    generator = torch.Generator().manual_seed(seed)
    return Batch(
        {
            name: _source(
                name,
                torch.randn(batch_size, 2, ENSEMBLE_SIZE, graph[name].num_nodes, len(variables), generator=generator),
                graph,
            )
            for name, variables in VARIABLES.items()
        }
    )


def _step(model, x: Batch, fcstep: int) -> Batch:
    """One forecast step, as the ensemble training method calls it."""
    template = {name: source.clone(values=source.values[:, -1:]).template() for name, source in x.items()}
    return model(x, target_forcings=x.select(variables=[]), target_template=template, fcstep=fcstep)


def _advance(x: Batch, y: Batch) -> Batch:
    """The next input: the last input step followed by the prediction, for every predicted dataset."""
    return Batch(
        {
            name: source.clone(values=torch.cat([source.values[:, 1:], y[name].values.detach()], dim=1))
            if name in y
            else source
            for name, source in x.items()
        }
    )


def _forecast(model, x: Batch, prime: Batch | None = None) -> tuple[list[Batch], torch.Tensor]:
    """A 2-step rollout from seed 7, after one first step on ``prime`` from the same seed; and the RNG state after."""
    outputs = []
    with torch.no_grad():
        if prime is not None:
            torch.manual_seed(7)
            _step(model, prime, fcstep=0)
        torch.manual_seed(7)
        for fcstep in (0, 1):
            outputs.append(_step(model, x, fcstep))
            x = _advance(x, outputs[-1])
    return outputs, torch.get_rng_state()


@pytest.fixture(scope="module")
def graph():
    return _graph()


@pytest.fixture(scope="module", params=[0, 4], ids=["no_trainable", "trainable"])
def models(graph, request):
    """A nested model per source, all with the same weights except the mapper's source side, and the parent.

    With and without trainable node and edge parameters on the fine level.
    """
    nested = {}
    for source in SOURCES:
        torch.manual_seed(0)
        config = _model_config(source=source, trainable=request.param)
        nested[source] = _build(AnemoiEnsModelEncProcDecNested, *graph, config)
        generator = torch.Generator().manual_seed(3)  # non-zero graph parameters; the parent has none
        with torch.no_grad():
            for name, parameter in nested[source].named_parameters():
                if name.endswith(".trainable"):
                    parameter.copy_(torch.randn(parameter.shape, generator=generator))
    torch.manual_seed(0)
    parent = _build(AnemoiEnsModelEncProcDec, *graph)
    return nested, parent


@pytest.mark.parametrize("source", SOURCES)
def test_parameters_and_global_rollout_match_the_parent(graph, models, source):
    nested, parent = models
    nested = nested[source]
    nested_state, parent_state = nested.state_dict(), parent.state_dict()

    # Every parent key is in the nested model, with the same shape; the others belong to the fine level.
    assert all(nested_state[key].shape == value.shape for key, value in parent_state.items())
    extra = set(nested_state) - set(parent_state)
    assert extra and {key.split(".")[0] for key in extra} <= FINE_MODULES
    trainable = {key for key in extra if key.endswith(".trainable")}
    expected = {f"fine_node_attributes.trainable_tensors.{name}.trainable" for name in ("lam", "hidden_fine")} | {
        f"{module}_graph_provider.trainable.trainable"
        for module in ("fine_encoder", "coarse_to_fine", "fine_processor", "fine_decoder")
    }
    assert trainable == (expected if any(nested.fine_node_trainable_parameters.values()) else set())
    parent.load_state_dict(nested_state, strict=False)

    x0 = _inputs(graph[0])
    try:
        for mode in ("on", "off", "no_lam"):
            nested.fine_enabled = mode != "off"
            x_nested = x0 if mode != "no_lam" else Batch({"data": x0["data"]})
            x_parent = x0
            torch.manual_seed(7)
            nested_outputs = []
            for fcstep in (0, 1):
                y = _step(nested, x_nested, fcstep)
                assert ("lam" in y) == (mode == "on")
                nested_outputs.append(y["data"].values)
                x_nested = _advance(x_nested, y)
            nested_rng = torch.get_rng_state()

            torch.manual_seed(7)
            for fcstep, nested_output in zip((0, 1), nested_outputs, strict=True):
                y = _step(parent, x_parent, fcstep)
                assert torch.equal(y["data"].values, nested_output), (
                    f"global output differs at step {fcstep}, fine {mode}"
                )
                x_parent = _advance(x_parent, y)
            assert torch.equal(torch.get_rng_state(), nested_rng), f"RNG state differs, fine {mode}"
    finally:
        nested.fine_enabled = True

    # Under CPU autocast (as anemoi-inference runs) the fine noise projection keeps its float32 matrix.
    outputs = []
    for model in (nested, parent):
        torch.manual_seed(7)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            outputs.append(_step(model, x0, fcstep=0))
    assert torch.equal(outputs[0]["data"].values, outputs[1]["data"].values)
    assert torch.isfinite(outputs[0]["lam"].values).all()
    assert nested.fine_noise_projection.projection_matrix.dtype == torch.float32


def test_sources_differ_only_in_what_the_mapper_reads(models):
    """C and C-shuffled have the same parameters; B differs in the mapper's source width and its edge count only."""
    nested, _ = models
    shapes = {
        source: {key: value.shape for key, value in model.state_dict().items()} for source, model in nested.items()
    }
    assert shapes["latent_shuffled"] == shapes["latent"]
    assert shapes["decoded"].keys() == shapes["latent"].keys()
    differ = {key for key, shape in shapes["latent"].items() if shapes["decoded"][key] != shape}
    assert differ and all(
        key.startswith(("coarse_to_fine.emb_nodes_src.", "coarse_to_fine_graph_provider.trainable.")) for key in differ
    ), differ


@pytest.mark.parametrize("source", SOURCES)
def test_regional_loss_trains_only_the_fine_level(graph, models, source):
    nested, parent = models
    nested = nested[source]
    parent_parameters = {name for name, _ in parent.named_parameters()}
    if source == "latent_shuffled":  # a latent kept under inference mode, as after a validation step
        with torch.inference_mode():
            _step(nested, _inputs(graph[0], seed=2), fcstep=0)
    nested.zero_grad(set_to_none=True)

    y = _step(nested, _inputs(graph[0]), fcstep=0)
    (y["lam"].values ** 2).mean().backward()

    for name, parameter in nested.named_parameters():
        if name in parent_parameters:
            assert parameter.grad is None, f"parent parameter {name} has a gradient"
        else:
            assert parameter.grad is not None and parameter.grad.any(), f"fine parameter {name} has no gradient"
    assert any(name.startswith("coarse_to_fine.") for name, _ in nested.named_parameters())
    nested.zero_grad(set_to_none=True)


@pytest.mark.parametrize("source", ["latent", "decoded"])
def test_fine_level_reads_the_global_state(graph, models, source):
    """Changing only the global input changes the fine latent, on the margin nodes too, and the fine output."""
    nested, _ = models
    nested = nested[source]
    static_graph = graph[0]
    covered = static_graph["lam", "to", "hidden_fine"].edge_index[1].unique()
    margin = torch.ones(static_graph["hidden_fine"].num_nodes, dtype=torch.bool)
    margin[covered] = False
    assert margin.any(), "the test graph should have fine nodes without encoder edges"

    captured = {}
    hooks = [
        nested.fine_encoder.register_forward_hook(
            lambda m, a, k, out: captured.update(encoded=out[1]), with_kwargs=True
        ),
        nested.coarse_to_fine.register_forward_hook(
            lambda m, a, k, out: captured.update(update=out, source=a[0][0]), with_kwargs=True
        ),
        nested.fine_processor.register_forward_pre_hook(
            lambda m, a, kwargs: captured.update(fine=kwargs["x"]), with_kwargs=True
        ),
    ]
    x = _inputs(graph[0])
    x_changed = x.replace("data", x["data"].clone(values=x["data"].values + 1.0))
    runs = []
    with torch.no_grad():
        for inputs in (x, x_changed):
            torch.manual_seed(7)
            y = _step(nested, inputs, fcstep=0)
            # B reads the same member's global forecast, as the model returns it (normalised).
            assert source != "decoded" or torch.equal(captured.pop("source"), y["data"].flatten().values)
            captured.pop("source", None)
            runs.append({key: value.reshape(ENSEMBLE_SIZE, margin.numel(), -1) for key, value in captured.items()})
            runs[-1]["lam"] = y["lam"].values
    for hook in hooks:
        hook.remove()

    # The coarse-to-fine update is non-zero on every margin node and is all that changes there.
    assert (runs[0]["update"][:, margin].abs().amax(dim=-1) > 0).all()
    assert torch.equal(runs[0]["encoded"], runs[1]["encoded"])
    assert (runs[0]["fine"][:, margin] != runs[1]["fine"][:, margin]).any(dim=-1).all()
    assert not torch.equal(runs[0]["lam"], runs[1]["lam"])

    # Two samples: changing the global input of the second leaves the regional output of the first alone.
    x = _inputs(graph[0], batch_size=2)
    values = x["data"].values.clone()
    values[1] += 1.0
    outputs = []
    with torch.no_grad():
        for inputs in (x, x.replace("data", x["data"].clone(values=values))):
            torch.manual_seed(7)
            outputs.append(_step(nested, inputs, fcstep=0)["lam"].values)
    assert torch.equal(outputs[0][0], outputs[1][0])
    assert not torch.equal(outputs[0][1], outputs[1][1])


def test_shuffled_source_reads_the_previous_sample(graph, models):
    """C-shuffled reads the global latent of the previous sample's first step, and never changes the global output."""
    nested, _ = models
    latent, shuffled = nested["latent"], nested["latent_shuffled"]
    x, x_other = _inputs(graph[0], seed=1), _inputs(graph[0], seed=2)
    x_changed = x.replace("data", x["data"].clone(values=x["data"].values + 1.0))

    reference, rng = _forecast(latent, x)
    runs = {
        "own": _forecast(shuffled, x, prime=x),
        "other": _forecast(shuffled, x, prime=x_other),
        "other, changed global": _forecast(shuffled, x_changed, prime=x_other),
    }
    for name in ("own", "other"):
        outputs, rng_shuffled = runs[name]
        assert torch.equal(rng_shuffled, rng), name
        assert all(torch.equal(y["data"].values, y_ref["data"].values) for y, y_ref in zip(outputs, reference)), name
    # Primed with the same sample, it reads C's latent at the first step, and the first step's latent at the second.
    assert torch.equal(runs["own"][0][0]["lam"].values, reference[0]["lam"].values)
    assert not torch.equal(runs["own"][0][1]["lam"].values, reference[1]["lam"].values)
    # Primed with another date: another regional forecast, which does not depend on its own global input.
    assert not torch.equal(runs["other"][0][0]["lam"].values, reference[0]["lam"].values)
    for y, y_changed in zip(runs["other"][0], runs["other, changed global"][0]):
        assert torch.equal(y["lam"].values, y_changed["lam"].values)
        assert not torch.equal(y["data"].values, y_changed["data"].values)

    # Two samples: the second reads the first's latent, the first the one kept from the previous call.
    x = _inputs(graph[0], batch_size=2)
    reference = _forecast(shuffled, x, prime=x_other)[0][0]["lam"].values
    for sample in (0, 1):
        values = x["data"].values.clone()
        values[sample] += 1.0
        lam = _forecast(shuffled, x.replace("data", x["data"].clone(values=values)), prime=x_other)[0][0]["lam"].values
        assert torch.equal(lam[0], reference[0]), f"global input of sample {sample} changed the first sample"
        assert torch.equal(lam[1], reference[1]) == (sample == 1), f"global input of sample {sample}"

    # What the mapper reads: the next call reads the last sample's latent; a latent set for a call is read at any step.
    sources = []
    hooks = [
        m.coarse_to_fine.register_forward_pre_hook(lambda m, a, k: sources.append(a[0][0]), with_kwargs=True)
        for m in (latent, shuffled)
    ]
    try:
        _forecast(latent, x)
        latent_rows = sources[0].reshape(2, -1, sources[0].shape[-1])
        sources.clear()
        _forecast(shuffled, _inputs(graph[0], seed=3), prime=x)
        assert torch.equal(sources[1], latent_rows[1]), "the next call does not read the last sample's latent"

        sources.clear()
        reference = _forecast(latent, x_other)[0]
        donors = list(sources)
        setter = shuffled.register_forward_pre_hook(lambda m, a: m.set_shuffled_latent(donors.pop(0)))
        try:
            outputs = _forecast(shuffled, x_other)[0]
        finally:
            setter.remove()
        assert all(torch.equal(y["lam"].values, y_ref["lam"].values) for y, y_ref in zip(outputs, reference))
    finally:
        for hook in hooks:
            hook.remove()

    # The kept latents are not pickled (torch.save of the model); a model pickled before the switch reads the latent.
    restored = pickle.loads(pickle.dumps(shuffled))
    assert restored._fine_previous_latent is None and restored.fine_source == "latent_shuffled"
    state = latent.__getstate__()
    del state["fine_source"], state["fine_source_dataset"], state["fine_noise_injector"]
    old = AnemoiEnsModelEncProcDecNested.__new__(AnemoiEnsModelEncProcDecNested)
    old.__setstate__(state)
    assert old.fine_source == "latent"
    assert torch.equal(_forecast(old, x)[0][0]["lam"].values, _forecast(latent, x)[0][0]["lam"].values)


@pytest.mark.parametrize("fcstep", [0, 1])
def test_fine_output_does_not_need_the_global_decode(graph, models, fcstep):
    """Without the global dataset in the template, the latent source's fine output and the RNG are the same."""
    nested, _ = models
    x = _inputs(graph[0])
    template = {name: source.clone(values=source.values[:, -1:]).template() for name, source in x.items()}
    runs = []
    with torch.no_grad():
        for names in (("data", "lam"), ("lam",)):
            torch.manual_seed(7)
            y = nested["latent"](x, x.select(variables=[]), {n: template[n] for n in names}, fcstep=fcstep)
            runs.append((set(y.dataset_names), y["lam"].values, torch.get_rng_state()))
        with pytest.raises(ValueError, match="global forecast"):
            nested["decoded"](x, x.select(variables=[]), {"lam": template["lam"]}, fcstep=fcstep)
    assert runs[0][0] == {"data", "lam"} and runs[1][0] == {"lam"}
    assert torch.equal(runs[0][1], runs[1][1]) and torch.equal(runs[0][2], runs[1][2])


def test_fine_output_adds_the_residual(graph):
    """The fine decoder's output is added to the regional dataset's residual connection."""
    config = _model_config()
    config.fine_level.decoder.mapper.initialise_data_extractor_zero = True
    nested = _build(AnemoiEnsModelEncProcDecNested, *graph, config)
    x = _inputs(graph[0])
    with torch.no_grad():
        y = _step(nested, x, fcstep=0)
    assert torch.equal(y["lam"].values, x["lam"].values[:, -1:])  # SkipConnection on the last input step


@pytest.mark.parametrize("has_residual", [True, False])
def test_fine_encoder_is_conditioned_on_its_residual(graph, has_residual):
    """condition_on_residual also holds for the regional dataset, when it has a residual connection."""
    config = _model_config()
    config.condition_on_residual = True
    plain = _build(AnemoiEnsModelEncProcDecNested, *graph).input_dim["lam"]
    if not has_residual:
        config.residual.datasets.lam = None
    nested = _build(AnemoiEnsModelEncProcDecNested, *graph, config)
    extra = nested.num_input_channels_prognostic["lam"] if has_residual else 0
    assert nested.input_dim["lam"] == plain + extra
    # The zeroed column is the forecast step, which comes before the residual's channels.
    zeroed = (nested.fine_encoder.emb_nodes_src.weight == 0).all(dim=0).nonzero().flatten().tolist()
    assert zeroed == [plain - 1]
    with torch.no_grad():
        y = _step(nested, _inputs(graph[0]), fcstep=0)
    assert torch.isfinite(y["lam"].values).all()


def test_fine_stream_ignores_the_forecast_step_at_init(graph, models):
    """The fine weights that read the forecast step start at zero, and still learn from step 1 on."""
    nested = models[0]["latent"]
    column = nested.input_dim["lam"] - 1  # the forecast step; no residual conditioning here
    weights = (nested.fine_encoder.emb_nodes_src.weight, nested.fine_decoder.emb_nodes_dst.weight)
    assert all(not weight[:, column].any() for weight in weights)
    assert nested.encoder["data"].emb_nodes_src.weight[:, nested.input_dim["data"] - 1].any(), "parent column zeroed"

    x = _inputs(graph[0])
    template = {name: source.clone(values=source.values[:, -1:]).template() for name, source in x.items()}
    forcings = x.select(variables=[])
    torch.manual_seed(7)
    with torch.no_grad():
        latent = nested._process_latent(x, fcstep=0)

    def fine(fcstep: int) -> torch.Tensor:
        return nested._forward_fine(replace(latent, fcstep=fcstep), x, forcings, template["lam"]).values

    # Same global latent, forecast step 0 or 1: the regional output is identical.
    with torch.no_grad():
        assert torch.equal(fine(0), fine(1))
        original = [weight[:, column].clone() for weight in weights]
        try:
            for weight in weights:
                weight[:, column] = 1.0
            assert not torch.equal(fine(0), fine(1)), "the forecast-step column does not reach the output"
        finally:
            for weight, value in zip(weights, original, strict=True):
                weight[:, column] = value

    # No gradient at step 0, so a single-step run keeps them at zero; a gradient at step 1.
    for fcstep in (0, 1):
        nested.zero_grad(set_to_none=True)
        (fine(fcstep) ** 2).mean().backward()
        assert all(weight.grad[:, column].any() == bool(fcstep) for weight in weights), f"fcstep {fcstep}"
    nested.zero_grad(set_to_none=True)


def test_misconfigured_fine_level_is_refused(graph):
    """The schema and the model both refuse a fine level without the nested model, and the reverse."""
    schema = TypeAdapter(ModelSchema)
    config = OmegaConf.to_container(_model_config(trainable=2))
    config["output_mask"] = {"datasets": {}}
    assert isinstance(schema.validate_python(config), NestedEnsModelSchema)
    parent_target = {
        **config,
        "model": {**config["model"], "_target_": "anemoi.models.models.AnemoiEnsModelEncProcDec"},
    }
    no_fine_level = {key: value for key, value in config.items() if key != "fine_level"}
    for invalid in (parent_target, no_fine_level):
        with pytest.raises(ValidationError, match="fine_level must be set exactly"):
            schema.validate_python(invalid)

    with pytest.raises(AssertionError, match="needs a model.fine_level"):
        _build(AnemoiEnsModelEncProcDecNested, *graph, OmegaConf.create(no_fine_level))
    trainables = _model_config()
    trainables.node_trainable_parameters = {"hidden_fine": 2}
    with pytest.raises(AssertionError, match="must be 0 .* Set them in fine_level.node_trainable_parameters"):
        _build(AnemoiEnsModelEncProcDecNested, *graph, trainables)
    trainables = _model_config()
    trainables.fine_level.node_trainable_parameters = {"hidden": 2}
    with pytest.raises(AssertionError, match="only takes 'lam' and 'hidden_fine'"):
        _build(AnemoiEnsModelEncProcDecNested, *graph, trainables)

    # source_dataset goes with source decoded, and names a dataset the global model decodes, with its edges.
    for source, source_dataset, match in (
        ("latent", "data", "only read with source: decoded"),
        ("decoded", "lam", "must name one of the datasets the global model decodes"),
    ):
        invalid = OmegaConf.to_container(_model_config(source=source))
        invalid["output_mask"] = {"datasets": {}}
        invalid["fine_level"]["coarse_to_fine"]["source_dataset"] = source_dataset
        with pytest.raises(ValidationError, match=match):
            schema.validate_python(invalid)
    static_graph = graph[0].clone()
    del static_graph["data", "to", "hidden_fine"]
    with pytest.raises(AssertionError, match="no '\\('data', 'to', 'hidden_fine'\\)' edges"):
        _build(AnemoiEnsModelEncProcDecNested, static_graph, graph[1], _model_config(source="decoded"))


@contextmanager
def _record_encoder_batches(model):
    """The ``batch_size`` of every call of the global and of the fine encoder."""
    batch_sizes = []
    encoders = [
        module for module in (model.encoder["data"], getattr(model, "fine_encoder", None)) if module is not None
    ]
    hooks = [
        module.register_forward_pre_hook(
            lambda _, args, kwargs: batch_sizes.append(kwargs["batch_size"]), with_kwargs=True
        )
        for module in encoders
    ]
    try:
        yield batch_sizes
    finally:
        for hook in hooks:
            hook.remove()


def _identical_members(x: Batch) -> Batch:
    return x.map_data(lambda values: values[:, :, :1].repeat(1, 1, ENSEMBLE_SIZE, 1, 1))


def _run_with_gradients(model, x: Batch, **kwargs) -> tuple[Batch, dict[str, torch.Tensor], torch.Tensor, list[int]]:
    """A forward from seed 7 and the gradients of a weighted sum of all outputs; RNG state and encoder batch sizes."""
    template = {name: source.clone(values=source.values[:, -1:]).template() for name, source in x.items()}
    model.zero_grad(set_to_none=True)
    torch.manual_seed(7)
    with _record_encoder_batches(model) as batch_sizes:
        y = model(x, x.select(variables=[]), template, **kwargs)
    rng = torch.get_rng_state()
    generator = torch.Generator().manual_seed(8)
    sum(
        (source.values * torch.randn(source.values.shape, generator=generator)).sum() for source in y.values()
    ).backward()
    gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return y, gradients, rng, batch_sizes


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("model_name", [*SOURCES, "parent"])
def test_encoding_identical_members_once_changes_no_result(graph, models, model_name, batch_size):
    """Same forecasts of both datasets, gradients and RNG stream, with the encoders run on one member."""
    nested, parent = models
    model = parent if model_name == "parent" else nested[model_name]
    x = _identical_members(_inputs(graph[0], batch_size=batch_size))
    runs = []
    for members_identical in (False, True):
        torch.manual_seed(7)
        _step(model, x, fcstep=0)  # the previous sample that latent_shuffled reads
        runs.append(_run_with_gradients(model, x, members_identical=members_identical))
    (y, gradients, rng, batch_sizes), (y_once, gradients_once, rng_once, batch_sizes_once) = runs

    assert set(batch_sizes) == {batch_size * ENSEMBLE_SIZE} and set(batch_sizes_once) == {batch_size}
    assert len(batch_sizes) == len(batch_sizes_once)
    assert torch.equal(rng, rng_once)
    for name in y.keys():
        assert not torch.equal(y[name].values[:, :, 0], y[name].values[:, :, 1])  # the noise differs
        torch.testing.assert_close(y_once[name].values, y[name].values, rtol=1e-5, atol=1e-5)
    assert gradients.keys() == gradients_once.keys()
    largest = max(float(gradient.abs().max()) for gradient in gradients.values())
    for name, gradient in gradients.items():
        torch.testing.assert_close(gradients_once[name], gradient, rtol=1e-4, atol=1e-6 * largest)


def test_members_are_encoded_once_only_at_the_first_step_and_if_declared_identical(graph, models):
    """At a later step, or with perturbed initial states, every member is encoded."""
    model = models[0]["latent"]
    x = _inputs(graph[0])  # different members
    for kwargs in ({}, {"fcstep": 1, "members_identical": True}):
        y, _, _, batch_sizes = _run_with_gradients(model, x, **kwargs)
        assert set(batch_sizes) == {ENSEMBLE_SIZE}
    expected = _run_with_gradients(model, x, fcstep=1)[0]
    for name in y.keys():
        assert torch.equal(y[name].values, expected[name].values)


def test_members_are_encoded_once_with_residual_conditioning(graph):
    """The residual that conditions the encoder is the one of the encoded member."""
    config = _model_config()
    config.condition_on_residual = True
    torch.manual_seed(0)
    model = _build(AnemoiEnsModelEncProcDecNested, *graph, config)
    x = _identical_members(_inputs(graph[0]))
    y, y_once = _run_with_gradients(model, x)[0], _run_with_gradients(model, x, members_identical=True)[0]
    for name in y.keys():
        torch.testing.assert_close(y_once[name].values, y[name].values, rtol=1e-5, atol=1e-5)


def _noise_config(zero_init: bool = False, channels: int = 3) -> DictConfig:
    """The fine level with independent noise; 3 channels, so that they cannot be mistaken for the parent's 4."""
    config = _model_config()
    config.fine_level.noise_injector = {**config.noise_injector, "noise_channels_dim": channels}
    for processor in (config.processor, config.fine_level.processor):
        processor.layer_kernels.LayerNorm.zero_init = zero_init
    return config


@pytest.fixture(scope="module")
def noisy(graph) -> AnemoiEnsModelEncProcDecNested:
    torch.manual_seed(0)
    return _build(AnemoiEnsModelEncProcDecNested, *graph, _noise_config())


@contextmanager
def _record_noise(model):
    """The noise before its embedding, per call: (batch ensemble grid, channels), of the parent and the fine mesh."""
    noise = {"parent": [], "fine": []}
    modules = {"parent": model.noise_injector.noise_mlp, "fine": model.fine_noise_injector.noise_mlp}
    hooks = [
        module.register_forward_pre_hook(lambda _, args, name=name: noise[name].append(args[0].detach().clone()))
        for name, module in modules.items()
    ]
    try:
        yield noise
    finally:
        for hook in hooks:
            hook.remove()


def test_without_fine_noise_the_model_is_unchanged(graph):
    """``noise_injector: None`` and a config without the key build the same model; the noise only adds its embedding."""
    config = _model_config()
    config.fine_level.noise_injector = None
    states = []
    for model_config in (_model_config(), config, _noise_config()):
        torch.manual_seed(0)
        states.append(_build(AnemoiEnsModelEncProcDecNested, *graph, model_config).state_dict())
    absent, off, on = states
    assert absent.keys() == off.keys() and all(torch.equal(absent[key], off[key]) for key in absent)

    added = on.keys() - off.keys()
    assert off.keys() <= on.keys() and {key.split(".")[0] for key in added} == {"fine_noise_injector"}
    wider = {key for key in off if off[key].shape != on[key].shape}
    assert wider and all(
        key.startswith("fine_processor.") and key.endswith((".scale.weight", ".bias.weight")) for key in wider
    ), wider
    assert all(off[key].shape[1] == 4 and on[key].shape[1] == 4 + 3 for key in wider)


@pytest.mark.parametrize("inference", [False, True])
def test_fine_noise_leaves_the_global_rollout_and_rng_unchanged(graph, models, noisy, inference):
    parent = models[1]
    parent.load_state_dict(noisy.state_dict(), strict=False)
    runs = []
    for model in (noisy, parent):
        with torch.inference_mode(inference), torch.autocast("cpu", dtype=torch.bfloat16, enabled=inference):
            runs.append(_forecast(model, _inputs(graph[0])))
    (outputs, rng), (parent_outputs, parent_rng) = runs
    for y, y_parent in zip(outputs, parent_outputs, strict=True):
        assert torch.equal(y["data"].values, y_parent["data"].values)
        assert torch.isfinite(y["lam"].values).all()
    assert torch.equal(rng, parent_rng)


def test_fine_noise_is_new_for_every_sample_member_node_step_and_rank(graph, noisy):
    x = _inputs(graph[0], batch_size=2)
    num_nodes = graph[0]["hidden_fine"].num_nodes
    with _record_noise(noisy) as noise:
        _forecast(noisy, x)
        _forecast(noisy, x)  # the same seed again
        torch.manual_seed(8)  # a rank with other members has another seed
        with torch.no_grad():
            _step(noisy, x, fcstep=0)
    draws = noise["fine"]
    assert all(draw.shape == (2 * ENSEMBLE_SIZE * num_nodes, 3) for draw in draws)
    assert torch.equal(draws[0], draws[2]) and torch.equal(draws[1], draws[3])

    # No two values are the same, over samples, members, nodes, channels, steps and ranks.
    values = torch.cat([draws[0], draws[1], draws[4]])
    assert values.unique().numel() == values.numel()
    # One field per sample, member, channel, step and rank: standard normal, with the identity as correlation.
    fields = values.reshape(3 * 2 * ENSEMBLE_SIZE, num_nodes, 3).transpose(1, 2).reshape(-1, num_nodes)
    assert abs(values.mean()) < 5 / values.numel() ** 0.5
    assert abs(values.std() - 1) < 5 / (2 * values.numel()) ** 0.5
    correlation = torch.corrcoef(fields) - torch.eye(len(fields))
    assert correlation.abs().max() < 5 / num_nodes**0.5

    # Not the parent's numbers either: an unseeded draw would give those of its next step.
    assert not torch.isin(noise["parent"][1], draws[0]).any()


def test_fine_noise_makes_members_differ_at_every_fine_node(graph, noisy):
    """Two members with the same input and the same global state differ, on every point, only through this noise."""
    x = _inputs(graph[0])
    x = Batch(
        {name: source.clone(values=source.values[:, :, :1].expand_as(source.values)) for name, source in x.items()}
    )
    template = {name: source.clone(values=source.values[:, -1:]).template() for name, source in x.items()}
    with torch.no_grad():
        latent = noisy._process_latent(x, fcstep=0)

        def same_for_members(rows: torch.Tensor) -> torch.Tensor:
            return rows.reshape(ENSEMBLE_SIZE, -1, rows.shape[-1])[:1].repeat(ENSEMBLE_SIZE, 1, 1).flatten(0, 1)

        latent = replace(
            latent, x_latent=same_for_members(latent.x_latent), latent_noise=same_for_members(latent.latent_noise)
        )
        injector, differ = noisy.fine_noise_injector, {}
        for std in (0, 1):
            injector.noise_std = std
            try:
                lam = noisy._forward_fine(latent, x, x.select(variables=[]), template["lam"]).values
            finally:
                injector.noise_std = 1
            differ[std] = (lam[:, :, 0] - lam[:, :, 1]).abs().amax(dim=-1)
    assert differ[0].max() < 1e-5, differ[0].max()  # rounding
    assert differ[1].min() > 1e-3, differ[1].min()


def test_zero_initialised_conditioning_learns_the_fine_noise(graph):
    """With zero_init the noise has no effect at first: the layer norm learns at step 1, the embedding from step 2 on."""
    torch.manual_seed(0)
    nested = _build(AnemoiEnsModelEncProcDecNested, *graph, _noise_config(zero_init=True))
    optimizer = torch.optim.SGD(nested.fine_processor.parameters(), lr=0.1)
    weights = [
        parameter
        for name, parameter in nested.fine_processor.named_parameters()
        if name.endswith((".scale.weight", ".bias.weight"))
    ]
    assert len(weights) == 2 * 2 * 2 and not any(weight.any() for weight in weights)  # layers, norms, scale and bias
    for step in (1, 2):
        nested.zero_grad(set_to_none=True)
        (_step(nested, _inputs(graph[0]), fcstep=0)["lam"].values ** 2).mean().backward()
        assert all(weight.grad[:, 4:].any() for weight in weights), f"step {step}: the fine noise does not condition"
        for name, parameter in nested.fine_noise_injector.named_parameters():
            assert parameter.grad.any() == (step == 2), f"step {step}: {name}"
        optimizer.step()


def test_fine_noise_is_the_same_when_checkpointing_recomputes_the_step(graph, noisy):
    """Checkpointing the whole 2-step rollout, with other draws before the backward, gives the same gradients."""
    x = _inputs(graph[0])

    def loss():
        y = _step(noisy, x, fcstep=0)
        return (_step(noisy, _advance(x, y), fcstep=1)["lam"].values ** 2).mean() + (y["lam"].values ** 2).mean()

    gradients = []
    with _record_noise(noisy) as noise:
        for recompute in (False, True):
            noisy.zero_grad(set_to_none=True)
            torch.manual_seed(7)
            value = checkpoint(loss, use_reentrant=False) if recompute else loss()
            torch.randn(5)
            value.backward()
            gradients.append({name: p.grad.clone() for name, p in noisy.named_parameters() if p.grad is not None})
    noisy.zero_grad(set_to_none=True)
    steps = [noise["fine"][0], next(draw for draw in noise["fine"] if not torch.equal(draw, noise["fine"][0]))]
    assert len(noise["fine"]) > 4 and all(any(torch.equal(draw, step) for step in steps) for draw in noise["fine"])
    assert any(name.startswith("fine_noise_injector.") for name in gradients[0])
    assert gradients[0].keys() == gradients[1].keys()
    assert all(torch.equal(gradients[0][name], gradients[1][name]) for name in gradients[0])


def _check_sharded_fine_noise(*, rank, world_size, device, group):
    del device  # the model is on the CPU
    torch.manual_seed(0)
    noisy = _build(AnemoiEnsModelEncProcDecNested, *_graph(), _noise_config())
    num_nodes = 101  # not divisible by the number of ranks
    kwargs = {"batch_size": 1, "ensemble_size": 1, "grid_size": num_nodes}
    with torch.no_grad():
        torch.manual_seed(7)
        whole = noisy._fine_independent_noise(torch.zeros(num_nodes, 8), grid_shard_sizes=None, **kwargs)
        torch.manual_seed(7)
        sizes = balanced_shard_sizes(num_nodes, group)
        part = noisy._fine_independent_noise(
            torch.zeros(sizes[rank], 8), grid_shard_sizes=sizes, model_comm_group=group, **kwargs
        )
    assert len(sizes) == world_size
    torch.testing.assert_close(part, whole.split(sizes)[rank])


@pytest.mark.distributed
def test_fine_noise_does_not_depend_on_the_sharding(distributed_backend, distributed_world_size):
    """Each rank of a model group gets its nodes' part of the noise of the whole mesh."""
    if distributed_backend != "gloo":
        pytest.skip("The model of this test is on the CPU.")
    _run_distributed_test(_check_sharded_fine_noise, backend=distributed_backend, world_size=distributed_world_size)


def test_fine_noise_config_is_checked(graph):
    """The schema takes a NoiseConditioning config only; the model needs a parent that draws noise for it."""
    schema = TypeAdapter(ModelSchema)
    config = OmegaConf.to_container(_noise_config())
    config["output_mask"] = {"datasets": {}}
    assert schema.validate_python(config).fine_level.noise_injector.noise_channels_dim == 3
    config["fine_level"]["noise_injector"] = {"_target_": "anemoi.models.layers.ensemble.NoOpNoiseInjector"}
    with pytest.raises(ValidationError, match="noise_injector"):
        schema.validate_python(config)

    config = _noise_config()
    config.noise_injector = {"_target_": "anemoi.models.layers.ensemble.NoOpNoiseInjector"}
    with pytest.raises(AssertionError, match="needs a global model with NoiseConditioning"):
        _build(AnemoiEnsModelEncProcDecNested, *graph, config)


SMOOTHING = 7


def _smoothing_config(neighbours: int | None = SMOOTHING) -> DictConfig:
    config = _noise_config()
    config.fine_level.noise_smoothing_neighbours = neighbours
    return config


def _overlap(neighbours: torch.Tensor) -> torch.Tensor:
    """The fraction of their neighbours that two nodes share: the correlation of their smoothed noise."""
    grid, k = neighbours.shape
    members = torch.zeros(grid, grid)
    members[torch.arange(grid).repeat_interleave(k), neighbours.flatten()] = 1
    return members @ members.T / k


def test_without_noise_smoothing_the_model_is_unchanged(graph):
    """``noise_smoothing_neighbours: None`` is the model without the key: same weights, outputs and RNG stream;
    with it, the checkpoint has the same keys, and loads strictly both ways."""
    runs, states = [], []
    for config in (_noise_config(), _smoothing_config(None), _smoothing_config()):
        torch.manual_seed(0)
        model = _build(AnemoiEnsModelEncProcDecNested, *graph, config)
        states.append(model.state_dict())
        runs.append(_forecast(model, _inputs(graph[0])))
    absent, off, on = states
    assert absent.keys() == off.keys() == on.keys()
    assert all(torch.equal(absent[key], off[key]) and torch.equal(off[key], on[key]) for key in absent)
    (y_absent, rng_absent), (y_off, rng_off) = runs[:2]
    assert torch.equal(rng_absent, rng_off)
    for a, b in zip(y_absent, y_off, strict=True):
        assert all(torch.equal(a[name].values, b[name].values) for name in ("data", "lam"))
    model.load_state_dict(absent, strict=True)  # the smoothed model, from a checkpoint without the option
    assert model.fine_noise_neighbours.shape == (graph[0]["hidden_fine"].num_nodes, SMOOTHING)


def test_smoothed_fine_noise_is_the_mean_over_the_neighbours(graph):
    """The noise fed to the embedding is the same draw, averaged; the parent and the RNG stream are untouched."""
    torch.manual_seed(0)
    plain = _build(AnemoiEnsModelEncProcDecNested, *graph, _noise_config())
    smooth = _build(AnemoiEnsModelEncProcDecNested, *graph, _smoothing_config())
    smooth.load_state_dict(plain.state_dict(), strict=True)
    runs, draws = [], []
    for model in (plain, smooth):
        with _record_noise(model) as noise:
            runs.append(_forecast(model, _inputs(graph[0], batch_size=2)))
        draws.append(noise)
    (y_plain, rng_plain), (y_smooth, rng_smooth) = runs
    assert torch.equal(rng_plain, rng_smooth)
    for a, b in zip(y_plain, y_smooth, strict=True):
        assert torch.equal(a["data"].values, b["data"].values)
        assert not torch.equal(a["lam"].values, b["lam"].values)
    assert all(torch.equal(a, b) for a, b in zip(draws[0]["parent"], draws[1]["parent"], strict=True))

    neighbours = smooth.fine_noise_neighbours
    num_nodes = graph[0]["hidden_fine"].num_nodes
    assert (neighbours == torch.arange(num_nodes)[:, None]).any(dim=1).all()
    for raw, smoothed in zip(draws[0]["fine"], draws[1]["fine"], strict=True):
        rows = raw.reshape(-1, num_nodes, raw.shape[-1])
        expected = rows[:, neighbours].mean(dim=2) * SMOOTHING**0.5
        torch.testing.assert_close(smoothed, expected.reshape(raw.shape))


def test_smoothed_fine_noise_has_unit_variance_and_the_overlap_as_correlation(graph):
    torch.manual_seed(0)
    model = _build(AnemoiEnsModelEncProcDecNested, *graph, _smoothing_config())
    num_nodes, fields = graph[0]["hidden_fine"].num_nodes, 4000
    noise = model._smooth_fine_noise(torch.randn(fields * num_nodes, 1))
    values = noise.reshape(fields, num_nodes)
    assert abs(values.var() - 1) < 5 * (2 / values.numel()) ** 0.5
    correlation = torch.corrcoef(values.T)
    expected = _overlap(model.fine_noise_neighbours)
    assert (correlation - expected).abs().max() < 5 / fields**0.5
    assert (expected.diagonal() == 1).all() and ((expected > 0) & (expected < 1)).any()


def test_smoothed_fine_noise_trains_the_fine_level(graph):
    torch.manual_seed(0)
    model = _build(AnemoiEnsModelEncProcDecNested, *graph, _smoothing_config())
    torch.manual_seed(7)
    (_step(model, _inputs(graph[0]), fcstep=0)["lam"].values ** 2).mean().backward()
    gradients = {name: p.grad for name, p in model.named_parameters() if name.startswith("fine_noise_injector.")}
    assert gradients and all(g is not None and torch.isfinite(g).all() for g in gradients.values())
    assert any(g.abs().sum() > 0 for g in gradients.values())


def test_noise_smoothing_is_refused_where_it_cannot_work(graph, monkeypatch):
    schema = TypeAdapter(ModelSchema)
    config = OmegaConf.to_container(_smoothing_config())
    config["output_mask"] = {"datasets": {}}
    assert schema.validate_python(config).fine_level.noise_smoothing_neighbours == SMOOTHING
    config["fine_level"]["noise_injector"] = None
    with pytest.raises(ValidationError, match="noise_smoothing_neighbours needs"):
        schema.validate_python(config)
    config = _smoothing_config()
    config.fine_level.noise_injector = None
    with pytest.raises(ValueError, match="noise_smoothing_neighbours needs"):
        _build(AnemoiEnsModelEncProcDecNested, *graph, config)

    torch.manual_seed(0)
    model = _build(AnemoiEnsModelEncProcDecNested, *graph, _smoothing_config())
    monkeypatch.setattr("anemoi.models.models.ens_nested.model_is_distributed", lambda group: True)
    num_nodes = graph[0]["hidden_fine"].num_nodes
    kwargs = {"batch_size": 1, "ensemble_size": 1, "grid_size": num_nodes, "grid_shard_sizes": None}
    with pytest.raises(NotImplementedError, match="one GPU per model"):
        model._fine_independent_noise(torch.zeros(num_nodes, 8), model_comm_group=object(), **kwargs)


def test_weighted_coarse_to_fine_attention(graph, models):
    """``coarse_to_fine.attention_weight_attribute`` weights the link to the global state; nothing else changes."""
    nested = models[0]["latent"]
    trainable = nested.coarse_to_fine_graph_provider.trainable.trainable
    size = 0 if trainable is None else trainable.shape[1]
    weighted_graph = graph[0].clone()
    edges = weighted_graph["hidden", "to", "hidden_fine"]
    x = _inputs(graph[0])

    def forecast(weight: torch.Tensor) -> Batch:
        edges.weight = weight
        config = _model_config(trainable=size)
        config.fine_level.coarse_to_fine.attention_weight_attribute = "weight"
        model = _build(AnemoiEnsModelEncProcDecNested, weighted_graph, graph[1], config)
        model.load_state_dict(nested.state_dict())  # the weights are no parameters
        return _forecast(model, x)[0][1]

    generator = torch.Generator().manual_seed(5)
    plain = _forecast(nested, x)[0][1]
    equal = forecast(torch.ones(edges.edge_index.shape[1], 1))
    weighted = forecast(torch.rand(edges.edge_index.shape[1], 1, generator=generator))
    assert torch.equal(equal["data"].values, plain["data"].values)
    assert torch.equal(weighted["data"].values, plain["data"].values)
    torch.testing.assert_close(equal["lam"].values, plain["lam"].values)
    assert not torch.allclose(weighted["lam"].values, plain["lam"].values, atol=1e-4)


# --- fine_level.decoder.noise_injector: noise on the points of the regional dataset ---

SCALES_KM = [0.0, 150.0, 0.0, 150.0, 300.0]  # the test points are about 111 km x 75 km apart


def _decoder_noise_config(scales: list[float] | None = None, fine_noise: bool = True) -> DictConfig:
    """Decoder noise with 5 channels: not the parent's 4 nor the fine mesh's 3."""
    config = _noise_config(zero_init=True) if fine_noise else _model_config()
    config.fine_level.decoder.noise_injector = {**config.noise_injector, "noise_channels_dim": 5}
    if scales is not None:
        config.fine_level.decoder.noise_length_scales_km = scales
    return config


def _decoder_noise_weights(model) -> dict[str, torch.nn.Parameter]:
    return {name: p for name, p in model.named_parameters() if ".cond_scale." in name or ".cond_bias." in name}


@contextmanager
def _record_decoder_noise(model):
    """The decoder's noise before its embedding, per call: (batch ensemble grid, channels)."""
    noise = []
    hook = model.fine_decoder_noise_injector.noise_mlp.register_forward_pre_hook(
        lambda _, args: noise.append(args[0].detach().clone())
    )
    try:
        yield noise
    finally:
        hook.remove()


def test_without_decoder_noise_the_model_is_unchanged(graph):
    """Off or absent: the same weights, outputs and RNG stream. On: new keys only, and a checkpoint without the option
    loads and gives the same outputs, because the new norm weights start at zero."""
    off_config = _noise_config(zero_init=True)
    off_config.fine_level.decoder.noise_injector = None
    off_config.fine_level.decoder.noise_length_scales_km = None
    runs, states, built = [], [], []
    for config in (_noise_config(zero_init=True), off_config, _decoder_noise_config(SCALES_KM)):
        torch.manual_seed(0)
        model = _build(AnemoiEnsModelEncProcDecNested, *graph, config)
        states.append({key: value.clone() for key, value in model.state_dict().items()})
        built.append(model)
    absent, off, on = states
    assert absent.keys() == off.keys() and all(torch.equal(absent[key], off[key]) for key in absent)
    assert type(built[1].fine_decoder.proc.layer_norm_attention) is torch.nn.LayerNorm
    assert built[1].fine_decoder_noise_injector is None

    added = on.keys() - off.keys()
    assert off.keys() <= on.keys() and all(off[key].shape == on[key].shape for key in off)
    assert {key.split(".")[0] for key in added} == {"fine_decoder_noise_injector", "fine_decoder"}
    assert all(".cond_scale." in key or ".cond_bias." in key for key in added if key.startswith("fine_decoder."))
    assert all(not on[key].any() for key in added if key.startswith("fine_decoder."))

    result = built[2].load_state_dict(absent, strict=False)
    assert set(result.missing_keys) == added and not result.unexpected_keys
    for model in built:
        runs.append(_forecast(model, _inputs(graph[0])))
    (y_absent, rng_absent), (y_off, rng_off), (y_on, rng_on) = runs
    assert torch.equal(rng_absent, rng_off) and torch.equal(rng_absent, rng_on)
    for a, b, c in zip(y_absent, y_off, y_on, strict=True):
        for name in ("data", "lam"):
            assert torch.equal(a[name].values, b[name].values) and torch.equal(a[name].values, c[name].values)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):  # as trained: the same there
        (y_off, _), (y_on, _) = (_forecast(model, _inputs(graph[0])) for model in built[1:])
    for b, c in zip(y_off, y_on, strict=True):
        assert torch.equal(b["lam"].values, c["lam"].values) and torch.equal(b["data"].values, c["data"].values)
    assert "_fine_decoder_noise_matrices" in built[2].__dict__  # built by the forward
    assert "_fine_decoder_noise_matrices" not in built[2].__getstate__()
    pickle.loads(pickle.dumps(built[2]))


@pytest.mark.parametrize("fine_noise", [True, False])
def test_decoder_noise_is_a_third_stream(graph, fine_noise):
    """The parent and the fine mesh draw what they draw without it; its own draw is new for every sample, member,
    point and step, is not the fine mesh's, and comes back with the RNG state."""
    torch.manual_seed(0)
    base = _noise_config(zero_init=True) if fine_noise else _model_config()
    plain = _build(AnemoiEnsModelEncProcDecNested, *graph, base)
    model = _build(AnemoiEnsModelEncProcDecNested, *graph, _decoder_noise_config(fine_noise=fine_noise))
    model.load_state_dict(plain.state_dict(), strict=False)
    with torch.no_grad():
        for parameter in _decoder_noise_weights(model).values():
            parameter.normal_()

    def record(m):
        names = {"parent": m.noise_injector, "fine": getattr(m, "fine_noise_injector", None)}
        draws = {name: [] for name, injector in names.items() if injector is not None}
        hooks = [
            names[name].noise_mlp.register_forward_pre_hook(lambda _, args, name=name: draws[name].append(args[0].clone()))
            for name in draws
        ]
        run = _forecast(m, _inputs(graph[0], batch_size=2))
        for hook in hooks:
            hook.remove()
        return run, draws

    (y_plain, rng_plain), draws_plain = record(plain)
    with _record_decoder_noise(model) as noise:
        (y, rng), draws = record(model)
        (y_again, _), _ = record(model)
    assert torch.equal(rng, rng_plain)
    for name in draws_plain:
        assert all(torch.equal(a, b) for a, b in zip(draws_plain[name], draws[name], strict=True))
    for a, b, c in zip(y_plain, y, y_again, strict=True):
        assert torch.equal(a["data"].values, b["data"].values)
        assert not torch.equal(a["lam"].values, b["lam"].values)
        assert torch.equal(b["lam"].values, c["lam"].values)

    num_points = graph[0]["lam"].num_nodes
    first, second = noise[0], noise[1]
    assert first.shape == (2 * ENSEMBLE_SIZE * num_points, 5) and torch.equal(first, noise[2])
    rows = torch.cat([first, second]).reshape(2 * 2 * ENSEMBLE_SIZE, num_points * 5)
    assert torch.corrcoef(rows).fill_diagonal_(0).abs().max() < 5 / (num_points * 5) ** 0.5
    assert abs(rows.mean()) < 5 / rows.numel() ** 0.5 and abs(rows.var() - 1) < 5 * (2 / rows.numel()) ** 0.5
    if fine_noise:
        size = min(draws["fine"][0].numel(), first.numel())
        assert not torch.isclose(draws["fine"][0].flatten()[:size], first.flatten()[:size]).any()


def test_decoder_noise_makes_members_differ_at_every_point_and_trains(graph):
    """With equal members and no other noise in the fine stream, the output differs between members at every point
    once the norm weights are not zero; at zero they get a gradient, and the embedding gets one after them."""
    torch.manual_seed(0)
    model = _build(AnemoiEnsModelEncProcDecNested, *graph, _decoder_noise_config(SCALES_KM, fine_noise=False))
    x = _identical_members(_inputs(graph[0]))

    def lam(zero_parent_noise: bool = True):
        torch.manual_seed(7)
        if zero_parent_noise:  # the parent's noise is the only other difference between members
            hook = model.noise_injector.noise_mlp.register_forward_hook(lambda _, __, out: out * 0)
        try:
            return _step(model, x, fcstep=0)["lam"].values
        finally:
            if zero_parent_noise:
                hook.remove()

    with torch.no_grad():
        y = lam()
    assert torch.equal(y[:, :, 0], y[:, :, 1])

    (lam(False) ** 2).mean().backward()
    weights = _decoder_noise_weights(model)
    used = {name: p for name, p in weights.items() if p.grad is not None}
    assert {name.split(".")[2] for name in used} == {"layer_norm_attention", "layer_norm_mlp_dst"}, sorted(weights)
    assert all(torch.isfinite(p.grad).all() for p in used.values())
    assert all(p.grad.abs().sum() > 0 for name, p in used.items() if name.endswith(".weight"))

    with torch.no_grad():
        for parameter in used.values():
            parameter.normal_()
        y = lam()
    assert ((y[:, :, 0] - y[:, :, 1]).abs().amax(dim=-1) > 0).all()
    model.zero_grad()
    (lam(False) ** 2).mean().backward()
    gradients = [p.grad for name, p in model.named_parameters() if name.startswith("fine_decoder_noise_injector.")]
    assert gradients and all(g is not None and g.abs().sum() > 0 for g in gradients)


def test_decoder_noise_channels_are_smoothed_to_their_length_scale(graph):
    """White channels are the draw itself; the others are the draw times the kernel matrix of their scale, which
    keeps variance 1 and correlates neighbours."""
    from anemoi.models.models.ens_nested import smoothing_matrix

    torch.manual_seed(0)
    white = _build(AnemoiEnsModelEncProcDecNested, *graph, _decoder_noise_config())
    smooth = _build(AnemoiEnsModelEncProcDecNested, *graph, _decoder_noise_config(SCALES_KM))
    smooth.load_state_dict(white.state_dict(), strict=True)  # same keys: the matrices are not saved
    draws = []
    for model in (white, smooth):
        with _record_decoder_noise(model) as noise:
            _, rng = _forecast(model, _inputs(graph[0], batch_size=2))
        draws.append((noise, rng))
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16), _record_decoder_noise(smooth) as noise:
        _forecast(smooth, _inputs(graph[0], batch_size=2))  # the smoothing is the same under autocast
    assert all(torch.equal(a, b) for a, b in zip(noise, draws[1][0], strict=True))
    assert torch.equal(draws[0][1], draws[1][1])
    num_points = graph[0]["lam"].num_nodes
    coordinates = graph[0]["lam"].x
    matrices = {scale: smoothing_matrix(coordinates, scale).to_dense() for scale in (150.0, 300.0)}
    assert set(smooth._fine_decoder_noise_matrices) == set(matrices)
    for raw, smoothed in zip(draws[0][0], draws[1][0], strict=True):
        raw, smoothed = (t.reshape(-1, num_points, 5) for t in (raw, smoothed))
        for channel, scale in enumerate(SCALES_KM):
            expected = raw[..., channel] if scale == 0 else raw[..., channel] @ matrices[scale].T
            torch.testing.assert_close(smoothed[..., channel], expected, atol=1e-6, rtol=1e-5)

    near, far = matrices[150.0], matrices[300.0]
    for matrix in (near, far):
        torch.testing.assert_close((matrix**2).sum(dim=1), torch.ones(num_points), atol=1e-6, rtol=0)
        assert (matrix >= 0).all() and (matrix.diagonal() == matrix.amax(dim=1)).all()
        assert ((matrix > 0) == (matrix > 0).T).all()
    assert ((near > 0).sum(dim=1) > 1).all() and ((far > 0).sum() > (near > 0).sum())
    fields = 4000
    values = torch.randn(fields, num_points) @ near.T
    assert (values.var(dim=0) - 1).abs().max() < 5 * (2 / fields) ** 0.5  # at every point, the domain's edge included
    assert (torch.corrcoef(values.T) - near @ near.T).abs().max() < 5 / fields**0.5


def test_decoder_noise_config_is_checked(graph, monkeypatch):
    schema = TypeAdapter(ModelSchema)
    config = OmegaConf.to_container(_decoder_noise_config(SCALES_KM))
    config["output_mask"] = {"datasets": {}}
    decoder = schema.validate_python(config).fine_level.decoder
    assert decoder.noise_injector.noise_channels_dim == 5 and decoder.noise_length_scales_km == SCALES_KM
    config["fine_level"]["decoder"]["noise_length_scales_km"] = SCALES_KM[:4]
    with pytest.raises(ValidationError, match="has 4 values"):
        schema.validate_python(config)
    config["fine_level"]["decoder"]["noise_injector"] = None
    with pytest.raises(ValidationError, match="noise_length_scales_km needs"):
        schema.validate_python(config)

    config = _decoder_noise_config(SCALES_KM[:4])
    with pytest.raises(ValueError, match="has 4 values"):
        _build(AnemoiEnsModelEncProcDecNested, *graph, config)
    config = _model_config()
    config.fine_level.decoder.noise_length_scales_km = SCALES_KM
    with pytest.raises(ValueError, match="noise_length_scales_km needs"):
        _build(AnemoiEnsModelEncProcDecNested, *graph, config)

    torch.manual_seed(0)
    model = _build(AnemoiEnsModelEncProcDecNested, *graph, _decoder_noise_config(SCALES_KM))
    monkeypatch.setattr("anemoi.models.models.ens_nested.model_is_distributed", lambda group: True)
    with pytest.raises(NotImplementedError, match="all points on one rank"):
        model._fine_decoder_noise(
            torch.zeros(4, 8), graph[0]["lam"].x, batch_size=1, ensemble_size=1, model_comm_group=object()
        )


# --- fine_level.decoder.noise_free_variables and attention_start_from_weights ---


def test_noise_free_variables_come_from_a_pass_without_decoder_noise(graph):
    """The listed outputs are those of the decoder at zero noise: equal between members that differ only by the
    decoder noise, and equal to a model whose noise is zeroed. The other outputs keep the noise; the RNG is the same."""
    torch.manual_seed(0)
    config = _decoder_noise_config(SCALES_KM, fine_noise=False)
    noisy = _build(AnemoiEnsModelEncProcDecNested, *graph, config)
    config.fine_level.decoder.noise_free_variables = ["d"]
    model = _build(AnemoiEnsModelEncProcDecNested, *graph, config)
    model.load_state_dict(noisy.state_dict())
    with torch.no_grad():
        for parameter in [*_decoder_noise_weights(model).values(), *_decoder_noise_weights(noisy).values()]:
            parameter.normal_(generator=torch.Generator().manual_seed(3))
    x = _identical_members(_inputs(graph[0]))

    def lam(m, zero_decoder_noise: bool = False):
        torch.manual_seed(7)
        hooks = [m.noise_injector.noise_mlp.register_forward_hook(lambda _, __, out: out * 0)]
        if zero_decoder_noise:
            hooks.append(m.fine_decoder_noise_injector.noise_mlp.register_forward_pre_hook(lambda _, a: (a[0] * 0,)))
        try:
            with torch.no_grad():
                return _step(m, x, fcstep=0)["lam"].values
        finally:
            for hook in hooks:
                hook.remove()

    y, y_noisy, y_still = lam(model), lam(noisy), lam(noisy, zero_decoder_noise=True)
    d = VARIABLES["lam"].index("d")
    others = [i for i in range(len(VARIABLES["lam"])) if i != d]
    assert torch.equal(y[..., d], y_still[..., d])
    assert torch.equal(y[:, :, 0, :, d], y[:, :, 1, :, d])
    assert torch.equal(y[..., others], y_noisy[..., others])
    assert ((y[:, :, 0, :, others] - y[:, :, 1, :, others]).abs().amax(dim=-1) > 0).all()

    config.fine_level.decoder.noise_free_variables = ["nope"]
    with pytest.raises(ValueError, match="not outputs"):
        _build(AnemoiEnsModelEncProcDecNested, *graph, config)
    config = _model_config()
    config.fine_level.decoder.noise_free_variables = ["d"]
    with pytest.raises(ValueError, match="needs fine_level.decoder.noise_injector"):
        _build(AnemoiEnsModelEncProcDecNested, *graph, config)


def test_learned_decoder_attention_starts_as_the_fixed_blend(graph):
    """With attention_start_from_weights, a model with queries and keys gives what the weight-only decoder gives with
    the same weights, and its query norm gets a gradient, so the attention can leave the blend."""
    weighted_graph = graph[0].clone()
    edges = weighted_graph["hidden_fine", "to", "lam"]
    edges.weight = torch.rand(edges.edge_index.shape[1], 1, generator=torch.Generator().manual_seed(5)) + 0.1

    def build(weight_only: bool):
        config = _model_config()
        config.fine_level.decoder.mapper.attention_weight_attribute = "weight"
        config.fine_level.decoder.mapper.attention_weight_only = weight_only
        config.fine_level.decoder.mapper.qk_norm = True
        if not weight_only:
            config.fine_level.decoder.attention_start_from_weights = True
        torch.manual_seed(0)
        return _build(AnemoiEnsModelEncProcDecNested, weighted_graph, graph[1], config)

    fixed, learned = build(True), build(False)
    result = learned.load_state_dict(fixed.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert {k.split(".")[-2] for k in result.missing_keys} == {"lin_key", "lin_query", "q_norm", "k_norm"}
    torch.nn.init.zeros_(learned.fine_decoder.proc.q_norm.weight)  # the load leaves missing keys as they were built
    x = _inputs(graph[0])
    with torch.no_grad():
        (y_fixed, _), (y_learned, _) = _forecast(fixed, x), _forecast(learned, x)
    for a, b in zip(y_fixed, y_learned, strict=True):
        torch.testing.assert_close(a["lam"].values, b["lam"].values)
    (_step(learned, x, fcstep=0)["lam"].values ** 2).mean().backward()
    assert learned.fine_decoder.proc.q_norm.weight.grad.abs().sum() > 0

    config = _model_config()
    config.fine_level.decoder.attention_start_from_weights = True
    with pytest.raises(ValueError, match="attention_start_from_weights needs"):
        _build(AnemoiEnsModelEncProcDecNested, *graph, config)
