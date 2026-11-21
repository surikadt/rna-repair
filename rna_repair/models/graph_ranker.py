import json
import os
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F

from rna_repair.core.problem import BASES, Edits, Instance, pairs
from rna_repair.core.supervision import load_examples

NODE_FEATURES = (
    "damaged_A",
    "damaged_C",
    "damaged_G",
    "damaged_U",
    "candidate_A",
    "candidate_C",
    "candidate_G",
    "candidate_U",
    "frozen",
    "edited",
    "target_paired",
    "relative_chain_position",
)


@dataclass(frozen=True)
class GraphContexts:
    nodes: Tensor
    mask: Tensor
    partners: Tensor

    def to(self, device: torch.device) -> "GraphContexts":
        return GraphContexts(self.nodes.to(device), self.mask.to(device), self.partners.to(device))


def contexts(instances: list[Instance]) -> GraphContexts:
    size = max(len(i.damaged) for i in instances)
    nodes = torch.zeros((len(instances), size, 12), dtype=torch.float32)
    mask = torch.zeros((len(instances), size), dtype=torch.float32)
    partners = torch.zeros((len(instances), size), dtype=torch.long)
    for index, instance in enumerate(instances):
        n = len(instance.damaged)
        bases = F.one_hot(torch.tensor([BASES.index(b) for b in instance.damaged]), 4).float()
        nodes[index, :n, :4] = bases
        nodes[index, :n, 4:8] = bases
        nodes[index, sorted(instance.frozen), 8] = 1
        nodes[index, :n, 11] = torch.arange(n).float() / max(1, n - 1)
        mask[index, :n] = 1
        for a, b in pairs(instance.target):
            nodes[index, a, 10] = nodes[index, b, 10] = 1
            partners[index, a], partners[index, b] = b, a
    return GraphContexts(nodes, mask, partners)


def edit_tensors(candidates: list[Edits], device: torch.device) -> tuple[Tensor, Tensor]:
    positions = torch.full((len(candidates), 3), -1, dtype=torch.long)
    bases = torch.zeros((len(candidates), 3), dtype=torch.long)
    for index, edits in enumerate(candidates):
        for j, (position, base) in enumerate(edits):
            positions[index, j] = position
            bases[index, j] = BASES.index(base)
    return positions.to(device), bases.to(device)


def candidate_nodes(
    graphs: GraphContexts, indices: Tensor, positions: Tensor, bases: Tensor
) -> Tensor:
    nodes = graphs.nodes[indices]
    batch = torch.arange(len(indices), device=indices.device)
    for j in range(3):
        active = positions[:, j] >= 0
        rows, sites = batch[active], positions[active, j]
        nodes[rows, sites, 4:8] = F.one_hot(bases[active, j], 4).float()
        nodes[rows, sites, 9] = 1
    return nodes


class MessageLayer(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.self_linear = nn.Linear(width, width)
        self.chain_linear = nn.Linear(width, width)
        self.pair_linear = nn.Linear(width, width)

    def forward(self, h: Tensor, mask: Tensor, partners: Tensor, paired: Tensor) -> Tensor:
        adjacent = torch.zeros_like(h)
        degree = torch.zeros_like(mask)
        adjacent[:, 1:] += h[:, :-1]
        adjacent[:, :-1] += h[:, 1:]
        degree[:, 1:] += mask[:, :-1]
        degree[:, :-1] += mask[:, 1:]
        partner_h = torch.gather(h, 1, partners.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        update = (
            self.self_linear(h)
            + self.chain_linear(adjacent / degree.clamp_min(1).unsqueeze(-1))
            + self.pair_linear(partner_h) * paired.unsqueeze(-1)
        )
        return torch.relu(update) * mask.unsqueeze(-1)


class GraphNetwork(nn.Module):
    def __init__(self, use_energy: bool, width: int = 32, depth: int = 2) -> None:
        super().__init__()
        self.use_energy = use_energy
        self.input_linear = nn.Linear(12, width)
        self.layers = nn.ModuleList([MessageLayer(width) for _ in range(depth)])
        self.hidden = nn.Linear(3 * width + 6, 32)
        self.output = nn.Linear(32, 1)

    def forward(self, nodes: Tensor, mask: Tensor, partners: Tensor, energy: Tensor) -> Tensor:
        h = torch.relu(self.input_linear(nodes)) * mask.unsqueeze(-1)
        for layer in self.layers:
            h = cast(MessageLayer, layer).forward(h, mask, partners, nodes[:, :, 10])
        readouts = []
        for weights in (mask, nodes[:, :, 9], nodes[:, :, 8]):
            readouts.append(
                (h * weights.unsqueeze(-1)).sum(1) / weights.sum(1).clamp_min(1).unsqueeze(-1)
            )
        if not self.use_energy:
            energy = torch.cat([energy[:, :3], torch.zeros_like(energy[:, 3:])], dim=1)
        joined = torch.cat([*readouts, energy], dim=1)
        return cast(Tensor, self.output(torch.relu(self.hidden(joined)))).squeeze(1)


def configure_cuda(seed: int) -> torch.device:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this pilot; run with host GPU access")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.5, 0)
    return torch.device("cuda:0")


class GraphScorer:
    def __init__(
        self, network: GraphNetwork, mean: NDArray[np.float64], scale: NDArray[np.float64]
    ) -> None:
        self.network = network.cpu().eval()
        self.mean = mean
        self.scale = scale
        self.last_encoding_seconds = 0.0
        self.cached_instance: Instance | None = None
        self.cached_context: GraphContexts | None = None
        self.device_initialized = False

    def score(
        self, instance: Instance, candidates: list[Edits], energy: NDArray[np.float64]
    ) -> list[float]:
        device = torch.device("cuda:0")
        if not torch.cuda.is_available():
            raise RuntimeError("Graph inference requires host CUDA access")
        if not self.device_initialized:
            configure_cuda(20261109)
            self.device_initialized = True
        self.network.to(device)
        started = time.perf_counter()
        if self.cached_instance != instance:
            self.cached_context = contexts([instance]).to(device)
            self.cached_instance = instance
        assert self.cached_context is not None
        positions, bases = edit_tensors(candidates, device)
        normalized = (energy - self.mean) / self.scale
        if not self.network.use_energy:
            normalized[:, 3:] = 0
        numeric = torch.as_tensor(normalized, dtype=torch.float32, device=device)
        torch.cuda.synchronize()
        self.last_encoding_seconds = time.perf_counter() - started
        result = []
        with torch.inference_mode():
            for start in range(0, len(candidates), 128):
                stop = min(start + 128, len(candidates))
                encoded = time.perf_counter()
                indices = torch.zeros(stop - start, dtype=torch.long, device=device)
                nodes = candidate_nodes(
                    self.cached_context, indices, positions[start:stop], bases[start:stop]
                )
                mask = self.cached_context.mask[indices]
                partners = self.cached_context.partners[indices]
                torch.cuda.synchronize()
                self.last_encoding_seconds += time.perf_counter() - encoded
                logits = self.network.forward(nodes, mask, partners, numeric[start:stop])
                result.extend(cast(list[float], logits.sigmoid().cpu().tolist()))
        return result


def fit(run: Path) -> None:
    from rna_repair.core.candidate_pools import checksum
    from rna_repair.models.ranking_pilot import write_json

    config = json.loads((run / "config.json").read_text())
    worker_started = time.perf_counter()
    device = configure_cuda(config["model_seed"])
    torch.cuda.reset_peak_memory_stats()
    examples = list(load_examples(Path(config["pilot"]), "fit"))
    with np.load(run / "fit-features.npz") as data:
        x = data["features"].astype(np.float64)
        y = data["labels"]
        if not np.array_equal(
            data["instance_ids"], [e.instance.id for e in examples]
        ) or not np.array_equal(y, [e.restores for e in examples]):
            raise ValueError("Graph examples and fitting feature rows differ")
    instances = list({e.instance.id: e.instance for e in examples}.values())
    index_by_id = {i.id: n for n, i in enumerate(instances)}
    graphs = contexts(instances).to(device)
    instance_indices = torch.tensor([index_by_id[e.instance.id] for e in examples], device=device)
    positions, bases = edit_tensors([e.edits for e in examples], device)
    use_energy = config["learner"] == "gnn_energy"
    mean = x.mean(0) if use_energy else np.zeros(6, dtype=np.float64)
    scale = x.std(0) if use_energy else np.ones(6, dtype=np.float64)
    if not use_energy:
        mean[:3] = x[:, :3].mean(0)
        scale[:3] = x[:, :3].std(0)
    scale[scale == 0] = 1
    standardized = (x - mean) / scale
    if not use_energy:
        standardized[:, 3:] = 0
    numeric = torch.as_tensor(standardized, dtype=torch.float32, device=device)
    labels = torch.as_tensor(y, dtype=torch.float32, device=device)
    positive = int(y.sum())
    if not 0 < positive < len(y):
        raise ValueError("Both candidate classes are required")
    weights = torch.where(
        labels.bool(), len(y) / (2 * positive), len(y) / (2 * (len(y) - positive))
    )
    network = GraphNetwork(use_energy, config["model"]["width"], config["model"]["depth"]).to(
        device
    )
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.001, weight_decay=0.001)
    generator = torch.Generator().manual_seed(config["model_seed"])
    started = time.perf_counter()
    with (run / "training-epochs.jsonl").open("w", buffering=1) as log:
        for epoch in range(config["model"]["epochs"]):
            permutation = torch.randperm(len(y), generator=generator)
            total_loss = 0.0
            for offset in range(0, len(y), 128):
                if time.perf_counter() - started > 600:
                    raise TimeoutError("Frozen 600-second graph training limit reached")
                batch = permutation[offset : offset + 128].to(device)
                indices = instance_indices[batch]
                nodes = candidate_nodes(graphs, indices, positions[batch], bases[batch])
                logits = network.forward(
                    nodes, graphs.mask[indices], graphs.partners[indices], numeric[batch]
                )
                loss = (
                    F.binary_cross_entropy_with_logits(logits, labels[batch], reduction="none")
                    * weights[batch]
                ).sum() / weights[batch].sum()
                if not torch.isfinite(loss).item():
                    raise ValueError("Nonfinite graph training loss")
                optimizer.zero_grad(set_to_none=True)
                torch.autograd.backward(loss)
                torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0)
                optimizer.step()
                total_loss += loss.item() * len(batch)
            torch.cuda.synchronize()
            checkpoint = {
                name: value.detach().cpu() for name, value in network.state_dict().items()
            }
            torch.save(checkpoint, run / f"epoch-{epoch + 1:02d}.pt")
            log.write(
                json.dumps(
                    {
                        "epoch": epoch + 1,
                        "fit_loss": total_loss / len(y),
                        "elapsed_seconds": time.perf_counter() - started,
                    }
                )
                + "\n"
            )
            print(f"Graph epoch {epoch + 1}/{config['model']['epochs']}", flush=True)
    maximum = torch.cuda.max_memory_allocated()
    scorer = GraphScorer(network, mean, scale)
    with (run / "model.pkl").open("wb") as output:
        pickle.dump(scorer, output)
    write_json(
        run / "training.json",
        {
            "examples": len(y),
            "parents_with_labels": len(instances),
            "positive": positive,
            "negative": len(y) - positive,
            "fit_seconds": time.perf_counter() - started,
            "input_encoding_seconds": started - worker_started,
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "peak_cuda_allocated_bytes": maximum,
            "gpu_memory_fraction_cap": 0.5,
            "epochs": config["model"]["epochs"],
            "parameters": sum(p.numel() for p in network.parameters()),
            "scaling": {
                "thermodynamic_features": use_energy,
                "mean": mean.tolist(),
                "scale": scale.tolist(),
                "fit_rows": len(y),
            },
            "positive_weight": len(y) / (2 * positive),
            "negative_weight": len(y) / (2 * (len(y) - positive)),
            "model_sha256": checksum(run / "model.pkl"),
        },
    )
