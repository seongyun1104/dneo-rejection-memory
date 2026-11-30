"""Write the fixed training-input fixture from the recorded H100 rollouts.

Expected values come from the raw trace fields only (`emitted`, `memory_positions`, `target_top2_ids`, the next
round's `anchor_index`). This script does not import the replay or training adapters.
"""

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLLOUTS = HERE.parent / "results" / "h100_20261125" / "report.rollouts.json"

CASES = [
    ("reject_then_full_accept", 0, [0, 1, 2]),
    ("terminal_reject", 3, [81, 82]),
]


def expected_round(sequence, trace, index):
    record = trace[index]
    anchor, accepted, proposed, emitted = (
        record["anchor_index"],
        record["accepted"],
        record["proposed"],
        record["emitted"],
    )
    if sequence[anchor + 1 : anchor + 1 + len(emitted)] != emitted:
        raise ValueError(f"round {index}: emitted tokens are not in the committed sequence")
    if len(emitted) != accepted + 1 or emitted[:accepted] != proposed[:accepted]:
        raise ValueError(f"round {index}: emitted is not accepted drafts plus one target token")
    fork = anchor + 1 + accepted
    correction = emitted[accepted]
    if record["target_top2_ids"][accepted][0] != correction:
        raise ValueError(f"round {index}: committed token at the fork is not the target argmax")
    rejected = proposed[accepted:]
    if rejected and rejected[0] == correction:
        raise ValueError(f"round {index}: first rejected draft equals the committed token")
    if len(record["memory_positions"]) != len(rejected) or (
        rejected and record["memory_positions"] != list(range(fork, fork + len(rejected)))
    ):
        raise ValueError(f"round {index}: runtime memory positions disagree with the fork")
    consumer = index + 1 if index + 1 < len(trace) else None
    if consumer is not None and trace[consumer]["anchor_index"] != fork:
        raise ValueError(f"round {index}: next draft anchor is not the fork")
    return dict(
        round=index,
        draft_anchor_position=anchor,
        draft_anchor_token_id=sequence[anchor],
        gamma=len(proposed),
        accepted=accepted,
        fork=fork,
        committed_token_at_fork=correction,
        rejected_token_ids=rejected,
        rejected_positions=record["memory_positions"],
        export_request_length=fork + len(rejected) if rejected else None,
        consumer_round=consumer if rejected else None,
        next_draft_anchor_position=fork if consumer is not None else None,
        next_draft_anchor_token_id=correction if consumer is not None else None,
    )


def build(rollouts_path):
    raw = rollouts_path.read_bytes()
    rollouts = json.loads(raw)
    cases = []
    for name, rollout, rounds in CASES:
        sequence, trace = rollouts[rollout]["sequence"], rollouts[rollout]["trace"]
        cases.append(
            dict(
                name=name,
                rollout=rollout,
                sequence_length=len(sequence),
                num_rounds=len(trace),
                rounds=[expected_round(sequence, trace, i) for i in rounds],
            )
        )
    return dict(
        source=str(rollouts_path.relative_to(HERE.parent)),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        cases=cases,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", type=Path, default=ROLLOUTS)
    parser.add_argument("--out", type=Path, default=HERE / "fixture.json")
    args = parser.parse_args()
    args.out.write_text(json.dumps(build(args.rollouts), indent=1) + "\n")


if __name__ == "__main__":
    main()
