from dataclasses import replace

import torch

from rna_repair.core.problem import Instance
from rna_repair.models.graph_ranker import (
    GraphNetwork,
    MessageLayer,
    candidate_nodes,
    contexts,
    edit_tensors,
)


def instance() -> Instance:
    return Instance(
        "graph", "graph", "fit-component", "GGGAAACCC", "(((...)))", frozenset({3, 4, 5})
    )


def test_graph_context_contains_only_public_bases_edges_and_masks() -> None:
    original = instance()
    graph = contexts([original])
    assert graph.nodes.shape == (1, 9, 12)
    assert graph.mask.tolist() == [[1.0] * 9]
    assert graph.partners.tolist() == [[8, 7, 6, 0, 0, 0, 2, 1, 0]]
    assert graph.nodes[0, :, 8].tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0]
    renamed = contexts([replace(original, id="different", sequence_id="other", component="dev")])
    assert torch.equal(graph.nodes, renamed.nodes)
    assert torch.equal(graph.partners, renamed.partners)


def test_complete_candidate_changes_proposed_nodes_and_preserves_context() -> None:
    graph = contexts([instance()])
    untouched = graph.nodes.clone()
    positions, bases = edit_tensors([((0, "C"), (8, "G")), ((1, "A"),)], torch.device("cpu"))
    nodes = candidate_nodes(graph, torch.zeros(2, dtype=torch.long), positions, bases)
    assert nodes[0, :, 9].tolist() == [1, 0, 0, 0, 0, 0, 0, 0, 1]
    assert nodes[0, 0, 4:8].tolist() == [0, 1, 0, 0]
    assert nodes[0, 8, 4:8].tolist() == [0, 0, 1, 0]
    assert torch.equal(nodes[:, :, :4], untouched.expand(2, -1, -1)[:, :, :4])
    assert torch.equal(graph.nodes, untouched)


def test_target_pair_messages_use_partner_and_ignore_unpaired_nodes() -> None:
    layer = MessageLayer(2)
    with torch.no_grad():
        for p in layer.parameters():
            p.zero_()
        layer.pair_linear.weight.copy_(torch.eye(2))
    h = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
    output = layer.forward(
        h, torch.ones(1, 3), torch.tensor([[2, 0, 0]]), torch.tensor([[1.0, 0.0, 1.0]])
    )
    assert output.tolist() == [[[5, 6], [0, 0], [1, 2]]]


def test_padding_and_batching_do_not_mix_rna_graphs() -> None:
    torch.manual_seed(17)
    short = instance()
    long = Instance("long", "long", "fit", "GGGGAAACCCC", "((((...))))", frozenset({4, 5, 6}))
    model = GraphNetwork(True, width=8, depth=2).eval()
    graph = contexts([short, long])
    positions, bases = edit_tensors([((0, "A"),), ((0, "A"),)], torch.device("cpu"))
    nodes = candidate_nodes(graph, torch.tensor([0, 1]), positions, bases)
    combined = model.forward(nodes, graph.mask, graph.partners, torch.zeros(2, 6))
    for index, original in enumerate((short, long)):
        single = contexts([original])
        one = candidate_nodes(
            single,
            torch.zeros(1, dtype=torch.long),
            positions[index : index + 1],
            bases[index : index + 1],
        )
        alone = model.forward(one, single.mask, single.partners, torch.zeros(1, 6))
        torch.testing.assert_close(combined[index : index + 1], alone)


def test_thermodynamic_ablation_preserves_structural_inputs() -> None:
    torch.manual_seed(17)
    graph = contexts([instance()])
    model = GraphNetwork(False, width=8, depth=1).eval()
    numeric = torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]])
    changed = numeric.clone()
    changed[:, 3:] = 10000
    a = model.forward(graph.nodes, graph.mask, graph.partners, numeric)
    b = model.forward(graph.nodes, graph.mask, graph.partners, changed)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    structural_removed = numeric.clone()
    structural_removed[:, :3] = 0
    c = model.forward(graph.nodes, graph.mask, graph.partners, structural_removed)
    assert (a - c).abs().max().item() > 1e-6
