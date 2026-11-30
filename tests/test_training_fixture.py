import json
import sys
from pathlib import Path

import pytest
import torch

import replay_branch_export as rbe
from replay_training import prepare_training_samples

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "training_fixture"
sys.path.insert(0, str(FIXTURE_DIR))

import make_fixture  # noqa: E402

FIXTURE = json.loads((FIXTURE_DIR / "fixture.json").read_text())
ROLLOUTS = json.loads(make_fixture.ROLLOUTS.read_text())
LAYERS = (0, 1)


def probe_export(seen, shift=0):
    """Rows carry (token ID, request index) so the sliced memory rows can be traced back to the request."""

    def export(token_ids):
        seen.append(tuple(token_ids))
        ids = token_ids[shift:] + token_ids[:shift]
        rows = torch.tensor([[t, i + shift] for i, t in enumerate(ids)], dtype=torch.float64)
        return rows[:, None].expand(-1, len(LAYERS), -1)

    return export


def run_case(case, shift=0):
    rollout = ROLLOUTS[case["rollout"]]
    seen = []
    replay_fn = rbe.per_branch_replay(probe_export(seen, shift), LAYERS, normalized=True)
    samples = prepare_training_samples(
        None, rollout["sequence"], rollout["trace"], rollout_id=case["name"], replay_fn=replay_fn
    )
    return rollout["sequence"], seen, samples


def link_mismatches(case, sequence, seen, samples):
    out = []
    if len(samples) != case["num_rounds"]:
        out.append(("sample count", len(samples)))
    for row in case["rounds"]:
        t = row["round"]
        sample = samples[t]
        if (sample.anchor_position, sample.anchor_token_id) != (
            row["draft_anchor_position"],
            row["draft_anchor_token_id"],
        ):
            out.append((t, "draft anchor"))
        request = tuple(sequence[: row["fork"]] + row["rejected_token_ids"])
        if row["consumer_round"] is None:
            if row["rejected_token_ids"] and request in seen:
                out.append((t, "terminal suffix was exported"))
            if t + 1 < len(samples) and samples[t + 1].memory is not None:
                out.append((t, "memory after a fully accepted round"))
            continue
        if seen.count(request) != 1 or len(request) != row["export_request_length"]:
            out.append((t, "export request"))
        consumer = samples[row["consumer_round"]]
        memory = consumer.memory
        if consumer.previous_round != t or memory is None or memory.round != t:
            out.append((t, "consumer round"))
            continue
        if (consumer.anchor_position, consumer.anchor_token_id) != (
            row["next_draft_anchor_position"],
            row["next_draft_anchor_token_id"],
        ):
            out.append((t, "next draft anchor"))
        if list(memory.token_ids) != row["rejected_token_ids"] or list(memory.positions) != row["rejected_positions"]:
            out.append((t, "memory tokens or positions"))
        probe = memory.features[0, :, 0].tolist()
        if probe != [[float(a), float(b)] for a, b in zip(row["rejected_token_ids"], row["rejected_positions"])]:
            out.append((t, "memory rows"))
    return out


def test_fixture_is_regenerated_from_the_recorded_trace():
    assert make_fixture.build(make_fixture.ROLLOUTS) == FIXTURE


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: c["name"])
def test_adapter_links_each_rejected_suffix_to_the_next_draft(case):
    assert link_mismatches(case, *run_case(case)) == []


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: c["name"])
def test_one_row_shift_in_the_export_is_detected(case):
    assert ("memory rows" in {m[-1] for m in link_mismatches(case, *run_case(case, shift=1))}) is any(
        r["consumer_round"] is not None for r in case["rounds"]
    )
