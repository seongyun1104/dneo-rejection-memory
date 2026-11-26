"""Align reference DNeo replay memory with the draft round that consumes it."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from replay import RejectionMemory


@dataclass(frozen=True, eq=False)
class DraftSample:
    rollout_id: str
    round: int
    anchor_position: int
    anchor_token_id: int
    previous_round: int | None
    memory: "RejectionMemory | None"


def prepare_training_samples(target, sequence, trace, *, rollout_id, replay_fn=None):
    """Return one input record per observed draft round in a reference-runtime trace.

    The previous verify round's rejected suffix supplies memory. The last
    verify has no observed consumer, so it is excluded from the replay call.
    The replay callback defaults to the reference-checkpoint prototype.
    """
    expected = {}
    for index, round_trace in enumerate(trace):
        anchor = round_trace["anchor_index"]
        proposals = tuple(round_trace["proposed"])
        accepted = round_trace["accepted"]
        if type(anchor) is not int or not 0 <= anchor < len(sequence):
            raise ValueError(f"round {index}: anchor is outside the committed sequence")
        if type(accepted) is not int or not 0 <= accepted <= len(proposals):
            raise ValueError(f"round {index}: acceptance count is outside the proposal span")
        fork = anchor + 1 + accepted
        rejected = proposals[accepted:]
        positions = tuple(range(fork, fork + len(rejected)))
        if tuple(round_trace["memory_positions"]) != positions:
            raise ValueError(f"round {index}: recorded positions disagree with the rejected suffix")
        committed = tuple(sequence[anchor + 1 : fork])
        if committed != proposals[: len(committed)]:
            raise ValueError(f"round {index}: accepted drafts disagree with the committed sequence")
        if index + 1 < len(trace):
            if trace[index + 1]["anchor_index"] != fork:
                raise ValueError(f"round {index}: next draft does not start at the expected anchor")
            if rejected:
                expected[index] = (positions, rejected)

    memories = {}
    if expected:
        if replay_fn is None:
            from replay import replay_rollout

            replay_fn = replay_rollout
        for memory in replay_fn(target, sequence, trace[:-1]):
            if memory.round in memories or memory.round not in expected:
                raise ValueError(f"round {memory.round}: duplicate or unexpected replay memory")
            if (memory.positions, memory.token_ids) != expected[memory.round]:
                raise ValueError(f"round {memory.round}: replay rows disagree with the recorded suffix")
            shape = memory.features.shape
            if len(shape) != 4 or shape[:2] != (1, len(memory.positions)) or min(shape[2:]) < 1:
                raise ValueError(f"round {memory.round}: expected feature axes [1, rejected, layers, hidden]")
            memories[memory.round] = memory
        if memories.keys() != expected.keys():
            raise ValueError("missing replay memory for an observed draft round")

    return [
        DraftSample(
            rollout_id=rollout_id,
            round=index,
            anchor_position=round_trace["anchor_index"],
            anchor_token_id=sequence[round_trace["anchor_index"]],
            previous_round=index - 1 if index else None,
            memory=memories.get(index - 1),
        )
        for index, round_trace in enumerate(trace)
    ]
