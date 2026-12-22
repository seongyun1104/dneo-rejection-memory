"""Per-branch hidden-state export: one request `committed[:fork] + rejected_suffix` per rejecting round.

The export is a callback so a real `extract_hidden_states` run can replace the CPU stand-in. It returns
[len(token_ids), len(layer_ids), hidden] rows for the request tokens. Whether those rows are the raw residual
or the `input_layernorm` output must be checked against the serving engine before comparing.
"""

from dataclasses import dataclass

import torch

from replay import RejectionMemory, branches_from_trace


@dataclass(frozen=True)
class BranchRequest:
    round: int
    fork: int
    token_ids: tuple[int, ...]


def branch_requests(sequence, trace):
    """One request per rejecting round, in trace order."""
    requests = []
    for b in branches_from_trace(sequence, trace):
        if b is None:
            continue
        if b.fork > len(sequence):
            raise ValueError(f"round {b.round}: fork {b.fork} is past the committed sequence ({len(sequence)} tokens)")
        requests.append(BranchRequest(b.round, b.fork, tuple(sequence[: b.fork]) + b.token_ids))
    return requests


def hf_raw_export(target, layer_ids):
    """CPU stand-in: residual stream entering each listed layer, before its `input_layernorm`."""

    @torch.no_grad()
    def export(token_ids):
        device = target.model.embed_tokens.weight.device
        ids = torch.tensor(token_ids, device=device)[None]
        output = target.model(input_ids=ids, use_cache=False, output_hidden_states=True, return_dict=True)
        return torch.stack([output.hidden_states[i][0] for i in layer_ids], dim=1)

    return export


def apply_input_layernorm(target, raw, layer_ids):
    return torch.stack([target.model.layers[i].input_layernorm(raw[:, k]) for k, i in enumerate(layer_ids)], dim=1)


def per_branch_replay(export, layer_ids, *, normalized):
    """`replay_fn` for `prepare_training_samples`; `normalized` states what `export` returns."""

    @torch.no_grad()
    def replay_fn(target, sequence, trace):
        memories = []
        for request in branch_requests(sequence, trace):
            rows = export(list(request.token_ids))
            if tuple(rows.shape[:2]) != (len(request.token_ids), len(layer_ids)):
                raise ValueError(f"round {request.round}: export rows do not cover the request tokens and layers")
            if not normalized:
                rows = apply_input_layernorm(target, rows, layer_ids)
            suffix = request.token_ids[request.fork :]
            positions = tuple(range(request.fork, request.fork + len(suffix)))
            memories.append(RejectionMemory(request.round, positions, suffix, rows[request.fork :][None]))
        return memories

    return replay_fn
