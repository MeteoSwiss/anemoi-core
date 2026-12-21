# (C) Copyright 2026 Anemoi contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Graph transformer attention with a fixed weight per edge (``attention_weight_attribute``)."""

import pytest
import torch
from torch_geometric.data import HeteroData

from anemoi.models.distributed.shapes import BipartiteGraphShardInfo, GraphShardInfo
from anemoi.models.layers import block as block_module
from anemoi.models.layers.conv import GraphTransformerConv
from anemoi.models.layers.graph_provider import create_graph_provider
from anemoi.models.layers.mapper import GraphTransformerBackwardMapper, GraphTransformerForwardMapper
from anemoi.models.layers.processor import GraphTransformerProcessor
from anemoi.models.layers.utils import load_layer_kernels

N_SRC, N_DST, CHANNELS = 30, 20, 16


def _mapper(weighted: bool, edge_dim: int = 3, cls=GraphTransformerForwardMapper, **kwargs):
    torch.manual_seed(0)
    config = dict(
        in_channels_src=4,
        in_channels_dst=3,
        num_channels=CHANNELS,
        num_heads=2,
        num_chunks=1,
        mlp_hidden_ratio=2,
        layer_kernels=load_layer_kernels(instance=False),
        graph_attention_backend="pyg",
        edge_dim=edge_dim + weighted,
    )
    if weighted:
        config["attention_weight_attribute"] = "weight"
    return cls(**(config | kwargs))


def _run(mapper, x, edge_index, edge_attr, **kwargs):
    info = BipartiteGraphShardInfo(src_nodes=[len(x[0])], dst_nodes=[len(x[1])], edges=[edge_index.shape[1]])
    out = mapper(x, batch_size=1, shard_info=info, edge_attr=edge_attr, edge_index=edge_index, **kwargs)
    return out[1] if isinstance(out, tuple) else out


def _inputs():
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(N_SRC, 4, generator=generator), torch.randn(N_DST, 3, generator=generator)
    edge_index = torch.stack([torch.randperm(N_SRC, generator=generator)[:6] for _ in range(N_DST)]).reshape(1, -1)
    edge_index = torch.cat([edge_index, torch.arange(N_DST).repeat_interleave(6)[None]])
    features = torch.randn(edge_index.shape[1], 3, generator=generator)
    weight = torch.rand(edge_index.shape[1], 1, generator=generator)
    return x, edge_index, features, weight


def test_equal_weights_change_nothing():
    x, edge_index, features, _ = _inputs()
    off, on = _mapper(False), _mapper(True)
    assert off.state_dict().keys() == on.state_dict().keys()
    on.load_state_dict(off.state_dict())
    expected = _run(off, x, edge_index, features)
    for value in (1.0, 0.3, 0.0):  # with weight 0 everywhere, the attention is the one without weights, not NaN
        weight = torch.full((len(features), 1), value)
        torch.testing.assert_close(_run(on, x, edge_index, torch.cat([weight, features], 1)), expected)


def test_model_pickled_before_the_option_runs():
    x, edge_index, features, _ = _inputs()
    mapper = _mapper(False)
    expected = _run(mapper, x, edge_index, features)
    del mapper.proc.__dict__["weighted_attention"]
    assert torch.equal(_run(mapper, x, edge_index, features), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_weight_is_no_edge(dtype):
    x, edge_index, features, weight = _inputs()
    weight[::6] = 0.0
    mapper = _mapper(True)
    edge_attr = torch.cat([weight, features], 1).to(dtype)
    keep = weight[:, 0] > 0
    with torch.autocast("cpu", torch.bfloat16, enabled=dtype == torch.bfloat16):
        out = _run(mapper, x, edge_index, edge_attr)
        expected = _run(mapper, x, edge_index[:, keep], edge_attr[keep])
    assert out.isfinite().all()
    torch.testing.assert_close(out, expected)
    out.float().square().sum().backward()
    assert all(p.grad.isfinite().all() for p in mapper.parameters() if p.grad is not None)


def test_output_is_continuous_where_the_neighbourhood_changes():
    """A target moves along a line of sources 1 apart, and attends to those within 2.5."""
    sources = torch.arange(12, dtype=torch.float64)
    x_src = torch.randn(12, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(1))

    def output(mapper, position: float, weighted: bool) -> torch.Tensor:
        distance = (sources - position).abs()
        near = (distance < 2.5).nonzero()[:, 0]
        offset = (sources - position)[near, None]
        attributes = [offset, offset.abs(), torch.ones_like(offset)]
        if weighted:
            attributes.insert(0, (1 - (offset / 2.5) ** 2) ** 2)
        edge_index = torch.stack([near, torch.zeros_like(near)])
        return _run(mapper, (x_src, torch.ones(1, 3, dtype=torch.float64)), edge_index, torch.cat(attributes, 1))

    for weighted in (False, True):
        mapper = _mapper(weighted).double()
        # source 8 enters, and source 3 leaves, at 5.5
        jumps = [
            (output(mapper, 5.5 + h, weighted) - output(mapper, 5.5 - h, weighted)).norm().item()
            for h in (1e-2, 1e-3, 1e-4)
        ]
        if weighted:  # shrinks with the step; float32 weights
            assert jumps[0] > 5 * jumps[1] > 25 * jumps[2], jumps
        else:  # does not
            assert jumps[2] > 0.5 * jumps[0] > 1e-3, jumps


@pytest.mark.parametrize("cls", [GraphTransformerForwardMapper, GraphTransformerBackwardMapper])
@pytest.mark.parametrize("option", [{"num_chunks": 4}, {"shard_strategy": "heads"}, {"edge_pre_mlp": True}])
def test_chunks_strategies_and_edge_order(cls, option):
    x, edge_index, features, weight = _inputs()
    edge_attr = torch.cat([weight, features], 1)
    out = {"out_channels_dst": 5} if cls is GraphTransformerBackwardMapper else {}
    mapper = _mapper(True, cls=cls, **out, **option)
    reference = mapper
    if "edge_pre_mlp" not in option:
        reference = _mapper(True, cls=cls, **out)
        reference.load_state_dict(mapper.state_dict())
    expected = _run(reference, x, edge_index, edge_attr)
    torch.testing.assert_close(_run(mapper, x, edge_index, edge_attr), expected)
    order = torch.randperm(len(weight), generator=torch.Generator().manual_seed(2))
    shuffled = _run(mapper, x, edge_index[:, order], edge_attr[order], edges_are_dst_sorted=False)
    torch.testing.assert_close(shuffled, expected)
    # the weights matter
    assert not torch.allclose(_run(mapper, x, edge_index, torch.cat([weight.flip(0), features], 1)), expected)


def test_processor_with_inner_chunks(monkeypatch):
    _, edge_index, features, weight = _inputs()
    keep = edge_index[0] < N_DST
    edge_index, edge_attr = edge_index[:, keep], torch.cat([weight, features], 1)[keep]
    torch.manual_seed(0)
    processor = GraphTransformerProcessor(
        num_layers=2,
        num_channels=CHANNELS,
        num_chunks=1,
        num_heads=2,
        mlp_hidden_ratio=2,
        edge_dim=4,
        layer_kernels=load_layer_kernels(instance=False),
        graph_attention_backend="pyg",
        attention_weight_attribute="weight",
    ).eval()
    x = torch.randn(N_DST, CHANNELS)

    def run(attr):
        info = GraphShardInfo(nodes=[N_DST], edges=[len(attr)])
        return processor(x=x, batch_size=1, shard_info=info, edge_attr=attr, edge_index=edge_index)

    expected = run(edge_attr)
    monkeypatch.setattr(block_module, "NUM_CHUNKS_INFERENCE_PROCESSOR", 3)
    torch.testing.assert_close(run(edge_attr), expected)
    assert not torch.allclose(run(edge_attr.flip(0)), expected)


def test_gradients_of_the_weighted_attention():
    generator = torch.Generator().manual_seed(0)
    edge_index = torch.tensor([[0, 1, 2, 3, 0, 2], [0, 0, 0, 1, 1, 1]])
    log_weight = torch.tensor([1.0, 0.2, 1e-3, 0.5, 0.9, 0.0]).clamp(min=torch.finfo(torch.float32).tiny).log()
    shapes = ((2, 2, 3), (4, 2, 3), (4, 2, 3), (6, 2, 3))
    inputs = [torch.randn(s, dtype=torch.float64, generator=generator, requires_grad=True) for s in shapes]
    conv = GraphTransformerConv(out_channels=3)
    # The softmax runs in float32, so the step of the finite differences is large.
    torch.autograd.gradcheck(
        lambda q, k, v, e: conv(q, k, v, e, edge_index, (4, 2), log_weight), inputs, eps=1e-2, atol=2e-3, rtol=2e-3
    )


def _graph() -> HeteroData:
    graph = HeteroData()
    _, edge_index, features, weight = _inputs()
    order = torch.randperm(len(weight))
    edges = graph["a", "to", "b"]
    edges.edge_index, edges.features, edges.weight = edge_index[:, order], features[order], weight[order]
    return graph["a", "to", "b"]


def test_provider_puts_the_weight_first():
    graph, (_, edge_index, features, weight) = _graph(), _inputs()
    kwargs = dict(graph=graph, edge_attribute_names=["features"], src_size=N_SRC, dst_size=N_DST, trainable_size=2)
    provider = create_graph_provider(**kwargs, attention_weight_attribute="weight")
    assert provider.edge_dim == 1 + 3 + 2 == create_graph_provider(**kwargs).edge_dim + 1
    edge_attr, index, _ = provider.get_edges(batch_size=2)
    rows = {(int(s), int(d)): (w.item(), f) for s, d, w, f in zip(*edge_index, weight, features, strict=True)}
    for (src, dst), row in zip(index.T.tolist(), edge_attr, strict=True):
        w, f = rows[src % N_SRC if dst < N_DST else src - N_SRC, dst % N_DST]
        assert row[0] == w
        assert torch.equal(row[1:4], f)


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_provider_refuses_bad_weights(bad):
    graph = _graph()
    graph.weight[3] = bad
    with pytest.raises(ValueError, match="non-negative"):
        create_graph_provider(
            graph=graph, edge_attribute_names=[], src_size=N_SRC, dst_size=N_DST, attention_weight_attribute="weight"
        )


# ----------------------------------------------------------------------------- attention_weight_only
def _weight_only_pair(cls=GraphTransformerBackwardMapper, **kwargs):
    """A mapper with attention_weight_only, and the ordinary weighted one with the same values and zero queries."""
    out = {"out_channels_dst": 5} if cls is GraphTransformerBackwardMapper else {}
    only = _mapper(True, cls=cls, attention_weight_only=True, **out, **kwargs)
    reference = _mapper(True, cls=cls, **out, **kwargs)
    missing = reference.load_state_dict(only.state_dict(), strict=False)
    assert not missing.unexpected_keys
    assert all(k.split(".")[1] in ("lin_query", "lin_key", "q_norm", "k_norm") for k in missing.missing_keys)
    torch.nn.init.zeros_(reference.proc.lin_query.weight)  # q = 0: every score is 0
    torch.nn.init.zeros_(reference.proc.lin_query.bias)
    return only, reference


@pytest.mark.parametrize("cls", [GraphTransformerForwardMapper, GraphTransformerBackwardMapper])
@pytest.mark.parametrize("option", [{}, {"num_chunks": 4}, {"shard_strategy": "heads"}])
def test_weight_only_is_attention_with_zero_scores(cls, option):
    x, edge_index, features, weight = _inputs()
    edge_attr = torch.cat([weight, features], 1)
    only, reference = _weight_only_pair(cls, **option)
    expected = _run(reference, x, edge_index, edge_attr)
    torch.testing.assert_close(_run(only, x, edge_index, edge_attr), expected)
    order = torch.randperm(len(weight), generator=torch.Generator().manual_seed(2))
    torch.testing.assert_close(_run(only, x, edge_index[:, order], edge_attr[order], edges_are_dst_sorted=False), expected)
    assert not torch.allclose(_run(only, x, edge_index, torch.cat([weight.flip(0), features], 1)), expected)


def test_weight_only_attention_is_the_normalised_weight():
    x, edge_index, features, weight = _inputs()
    mapper = _mapper(True, attention_weight_only=True)
    seen = {}

    def spy(module, args, kwargs, output):
        query, key, value, edges, index = args[:5]
        share = weight / torch.zeros(N_DST, 1).index_add_(0, index[1], weight)[index[1]]
        seen["scores"] = (query.abs().max().item(), key.abs().max().item())
        seen["out"] = output
        seen["expected"] = torch.zeros_like(output).index_add_(0, index[1], (value[index[0]] + edges) * share[:, None])

    mapper.proc.conv.register_forward_hook(spy, with_kwargs=True)
    mapper.proc.WEIGHT_ONLY_FAST_PATH = False  # through the attention kernel; the sparse product is checked below
    _run(mapper, x, edge_index, torch.cat([weight, features], 1))
    assert seen["scores"] == (0.0, 0.0)
    torch.testing.assert_close(seen["out"], seen["expected"])


@pytest.mark.parametrize("zero_weights", [False, True])
def test_weight_only_sparse_product_equals_the_attention_kernel(zero_weights):
    """Values and gradients of the sparse product (the default) are those of the attention with zero queries and keys."""
    x, edge_index, features, weight = _inputs()
    if zero_weights:  # a node whose edges all have weight zero attends evenly
        weight[edge_index[1] == 0] = 0.0
    mapper = _mapper(True, attention_weight_only=True)
    results = []
    for fast in (False, True):
        mapper.proc.WEIGHT_ONLY_FAST_PATH = fast
        mapper.zero_grad()
        inputs = tuple(t.clone().requires_grad_() for t in x)
        edge_features = features.clone().requires_grad_()
        out = _run(mapper, inputs, edge_index, torch.cat([weight, edge_features], 1))
        out.square().sum().backward()
        grads = [inputs[0].grad, inputs[1].grad, edge_features.grad] + [p.grad for p in mapper.parameters()]
        results.append((out.detach(), grads))
    torch.testing.assert_close(results[1][0], results[0][0])
    for fast, slow in zip(results[1][1], results[0][1], strict=True):
        assert (fast is None) == (slow is None)
        if fast is not None:
            torch.testing.assert_close(fast, slow)


def test_weight_only_has_no_queries_and_keys_and_trains_all_it_has():
    x, edge_index, features, weight = _inputs()
    mapper = _mapper(True, attention_weight_only=True, qk_norm=True)
    names = [name for name, _ in mapper.named_parameters()]
    assert not any(part in name for name in names for part in ("lin_query", "lin_key", "q_norm", "k_norm"))
    default, explicit = _mapper(True), _mapper(True, attention_weight_only=False)
    assert default.state_dict().keys() == explicit.state_dict().keys()
    edge_attr = torch.cat([weight, features], 1)
    assert torch.equal(_run(default, x, edge_index, edge_attr), _run(explicit, x, edge_index, edge_attr))
    _run(mapper, x, edge_index, edge_attr).square().sum().backward()
    unused = [name for name, p in mapper.named_parameters() if p.grad is None]
    assert not unused, unused  # DDP refuses parameters without a gradient


def test_weight_only_needs_weights():
    with pytest.raises(ValueError, match="weight_only_attention needs weighted_attention"):
        _mapper(False, attention_weight_only=True)


def test_weight_only_model_pickled_before_the_option_runs():
    x, edge_index, features, weight = _inputs()
    mapper = _mapper(True)
    edge_attr = torch.cat([weight, features], 1)
    expected = _run(mapper, x, edge_index, edge_attr)
    del mapper.proc.__dict__["weight_only_attention"]
    assert torch.equal(_run(mapper, x, edge_index, edge_attr), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the triton backend needs a GPU")
def test_weight_only_triton_is_pyg():
    from anemoi.models.triton.utils import is_triton_available

    if not is_triton_available():
        pytest.skip("triton is not available")
    x, edge_index, features, weight = _inputs()
    edge_attr = torch.cat([weight, features], 1)
    pyg = _mapper(True, cls=GraphTransformerBackwardMapper, out_channels_dst=5, attention_weight_only=True)
    triton = _mapper(
        True, cls=GraphTransformerBackwardMapper, out_channels_dst=5, attention_weight_only=True, graph_attention_backend="triton"
    )
    triton.load_state_dict(pyg.state_dict())
    expected = _run(pyg, x, edge_index, edge_attr)
    out = _run(triton.cuda(), tuple(t.cuda() for t in x), edge_index.cuda(), edge_attr.cuda())
    torch.testing.assert_close(out.cpu(), expected, rtol=1e-4, atol=1e-5)
