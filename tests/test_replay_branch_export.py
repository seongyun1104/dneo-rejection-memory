import pytest
import torch
from test_replay import _covering_rollout

import replay
import replay_branch_export as rbe
from check import rel_l2
from replay_training import prepare_training_samples

SEQUENCE = [10, 11, 12, 13, 14, 15, 16, 17]
TRACE = [
    dict(anchor_index=1, proposed=[12, 90, 91], accepted=1, memory_positions=[3, 4]),
    dict(anchor_index=3, proposed=[92, 93], accepted=0, memory_positions=[4, 5]),
    dict(anchor_index=4, proposed=[15, 16], accepted=2, memory_positions=[]),
    dict(anchor_index=7, proposed=[80, 81], accepted=1, memory_positions=[9]),
]
ALL_LAYERS = (0, 1, 2, 3)


def test_requests_carry_the_first_rejection_and_its_suffix():
    requests = rbe.branch_requests(SEQUENCE, TRACE[:-1])
    assert [(r.round, r.fork, r.token_ids) for r in requests] == [
        (0, 3, (10, 11, 12, 90, 91)),
        (1, 4, (10, 11, 12, 13, 92, 93)),
    ]


def test_a_fork_past_the_committed_sequence_is_refused():
    """The last verify of a length-capped rollout forks at 9 of 8 tokens; the request would put 81 at 8."""
    with pytest.raises(ValueError, match="round 3: fork 9 is past the committed sequence"):
        rbe.branch_requests(SEQUENCE, TRACE)
    with pytest.raises(ValueError, match="round 3: fork 9"):
        rbe.per_branch_replay(lambda ids: torch.zeros(len(ids), 1, 1), (0,), normalized=True)(None, SEQUENCE, TRACE)


def test_export_skips_the_last_verify_and_clears_after_full_accept():
    seen = []

    def export(token_ids):
        seen.append(tuple(token_ids))
        return torch.zeros(len(token_ids), 2, 3)

    replay_fn = rbe.per_branch_replay(export, (0, 1), normalized=True)
    samples = prepare_training_samples(None, SEQUENCE, TRACE, rollout_id="fixture", replay_fn=replay_fn)
    assert seen == [(10, 11, 12, 90, 91), (10, 11, 12, 13, 92, 93)]
    assert [s.memory and (s.memory.round, s.memory.positions, s.memory.token_ids) for s in samples] == [
        None,
        (0, (3, 4), (90, 91)),
        (1, (4, 5), (92, 93)),
        None,
    ]


def test_export_must_cover_every_request_token():
    replay_fn = rbe.per_branch_replay(lambda ids: torch.zeros(len(ids) - 1, 2, 3), (0, 1), normalized=True)
    with pytest.raises(ValueError, match="export rows"):
        replay_fn(None, SEQUENCE, TRACE[:1])


def _tiny_samples(pair, export, layer_ids, normalized):
    target, model = pair
    sequence, trace, calls, _ = _covering_rollout(target, model)
    replay_fn = rbe.per_branch_replay(export, layer_ids, normalized=normalized)
    exported = prepare_training_samples(target, sequence, trace, rollout_id="tiny", replay_fn=replay_fn)
    masked = prepare_training_samples(target, sequence, trace, rollout_id="tiny")
    return sequence, calls, exported, masked


def test_per_branch_export_matches_masked_prefill_and_runtime(pair):
    target, _ = pair
    for layer_ids in (ALL_LAYERS, (0, 3)):
        export = rbe.hf_raw_export(target, layer_ids)
        sequence, calls, exported, masked = _tiny_samples(pair, export, layer_ids, normalized=False)
        assert any(s.memory is not None for s in exported) and any(s.memory is None for s in exported[1:])
        for sample, reference, call in zip(exported, masked, calls):
            assert (sample.memory is None) == (reference.memory is None) == (call["memory"] is None)
            if sample.memory is None:
                continue
            assert (sample.memory.positions, sample.memory.token_ids) == (
                reference.memory.positions,
                reference.memory.token_ids,
            )
            assert rel_l2(sample.memory.features, reference.memory.features[:, :, list(layer_ids)]) <= 1e-5
            if layer_ids == ALL_LAYERS:
                assert call["memory_positions"].tolist() == [list(sample.memory.positions)]
                assert rel_l2(sample.memory.features, call["memory"]) <= 1e-5


def test_branch_rows_do_not_mix_with_committed_rows_at_the_same_positions(pair):
    target, _ = pair
    export = rbe.hf_raw_export(target, ALL_LAYERS)
    sequence, _, exported, _ = _tiny_samples(pair, export, ALL_LAYERS, normalized=False)
    committed = replay.target_features(target, torch.tensor(sequence)[None])
    overlapping = [s.memory for s in exported if s.memory is not None and s.memory.positions[0] < len(sequence)]
    assert overlapping
    for memory in overlapping:
        positions = [p for p in memory.positions if p < len(sequence)]
        assert memory.token_ids[0] != sequence[positions[0]]
        assert rel_l2(memory.features[:, : len(positions)], committed[:, positions]) > 1e-2


@pytest.mark.parametrize("mutation", ["skip_layernorm", "next_layer", "row_shift", "full_committed_prefix"])
def test_mutated_exports_disagree_with_masked_prefill(pair, mutation):
    target, _ = pair
    layer_ids = (0, 2)
    raw = rbe.hf_raw_export(target, layer_ids)
    normalized = False
    if mutation == "skip_layernorm":
        export, normalized = raw, True
    elif mutation == "next_layer":
        export = rbe.hf_raw_export(target, tuple(i + 1 for i in layer_ids))
    elif mutation == "row_shift":
        export = lambda ids: torch.roll(raw(ids), 1, dims=0)  # noqa: E731
    else:
        sequence, trace, _, _ = _covering_rollout(*pair)
        requests = {r.token_ids: r for r in rbe.branch_requests(sequence, trace)}

        def export(ids):
            request = requests[tuple(ids)]
            suffix = list(request.token_ids[request.fork :])
            rows = raw(sequence + suffix)
            return torch.cat([rows[: request.fork], rows[len(sequence) :]])

    _, _, exported, masked = _tiny_samples(pair, export, layer_ids, normalized)
    errors = [
        rel_l2(s.memory.features, r.memory.features[:, :, list(layer_ids)])
        for s, r in zip(exported, masked)
        if s.memory is not None
    ]
    assert errors and max(errors) > 1e-3
