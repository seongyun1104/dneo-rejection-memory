# Training-input fixture for rejection memory

A fixed case to compare a trainer's rejection-memory inputs against. Expected values are read from the
recorded H100 trace (`results/h100_20261125/report.rollouts.json`, sha256 `157026a5…33fb0`) by
`make_fixture.py`, which does not import `replay.py`, `replay_training.py` or `replay_branch_export.py`.
It checks each round against fields the adapters never read: `emitted` (accepted drafts plus one target
token), `target_top2_ids` (the committed token at the fork is the target argmax and differs from the
first rejected draft), the runtime-recorded `memory_positions`, and the next round's `anchor_index`.

## Expected values (`fixture.json`)

Case `reject_then_full_accept`, rollout 0 (277 tokens, 46 verify rounds):

| round | draft anchor (pos, id) | accepted / γ | fork | committed at fork | rejected ids | positions | consumer | next draft anchor (pos, id) |
|---|---|---|---|---|---|---|---|---|
| 0 | 21, 151667 | 7 / 15 | 29 | 7071 | 10339 3170 279 2629 315 1378 315 1378 | 29–36 | 1 | 29, 7071 |
| 1 | 29, 7071 | 15 / 15 | 45 | 752 | — | — | — (round 2 has no memory) | 45, 752 |
| 2 | 45, 752 | 4 / 15 | 50 | 10322 | 458 10322 5109 525 13 358 6099 429 10322 5109 525 | 50–60 | 3 | 50, 10322 |

Case `terminal_reject`, rollout 3 (272 tokens, 83 verify rounds):

| round | draft anchor (pos, id) | accepted / γ | fork | committed at fork | rejected ids | positions | consumer | next draft anchor (pos, id) |
|---|---|---|---|---|---|---|---|---|
| 81 | 263, 4320 | 5 / 8 | 269 | 4419 | 13 43821 369 | 269–271 | 82 | 269, 4419 |
| 82 (last) | 269, 4419 | 1 / 2 | 271 | 2326 | 2635 | 271 | none (no round 83) | none |

The first rejected draft keeps the fork position, the same position as the committed token that anchors the
next draft (for round 0: draft 10339 and committed 7071 both at 29). The export request for a consumed round
is `sequence[:fork] + rejected` (37 tokens for round 0, 61 for round 2, 272 for round 81). Round 82 is a
normal sample that consumes round 81's memory. What is skipped is the export of round 82's own rejected
suffix and a sample for round 83, which never ran.

## CPU check (`tests/test_training_fixture.py`)

The export stand-in returns, for each request row, `(token ID, request index)` in every layer slot. The rows
that `per_branch_replay` keeps after `[fork:]` must equal the rejected IDs and positions in the table, and
`prepare_training_samples` must attach them to the consumer round only. This checks round, token and position
linkage. It does not check feature values; those are in `RESULTS_20261127_export_check.md` and are unchanged.

```
python3 -I training_fixture/make_fixture.py     # rewrites fixture.json; the test asserts it is unchanged
python3 -m pytest -q tests/test_training_fixture.py
python3 -m pytest -q tests
```

Result (2026-11-30, macOS, Python 3.12, torch 2.6.0 CPU, transformers 5.9.0): fixture tests 5 passed, full
suite 42 passed, ruff 0.15.1 check and format clean. Changes made to `replay_training.py` for this check and
then reverted:

| change | fixture tests |
|---|---|
| memory attached to the producing round instead of the next one | 4 failed |
| last verify passed to replay | 2 failed (`terminal_reject`: unexpected memory for round 82) |
| rejected positions start at fork + 1 | 4 failed |

## Speculators #1426 (head `45a3dfb8`, checked 2026-11-30)

The PR has no rejection-memory path. `models/dneo/core.py` L42–44 says it is not implemented because the
offline pipeline does not produce features at rejected positions, and `DNeoDraftModel.forward` (L181–194)
takes no memory arguments. There is no `memory_hidden_states`, `memory_positions` or `memory_anchors` field
anywhere in the PR, so the field meanings are left open here.

Points to check with this fixture once the code exists:

1. `train/data.py` `SpeculatorsDataset._build_sample` (L129–185): a per-sample record of round, fork,
   rejected IDs and positions next to `input_ids`. The existing token-ID check (L145) should cover the export
   request `sequence[:fork] + rejected`, not the committed sequence.
2. The same function takes the payload as captured (L168–173). DNeo memory is the `input_layernorm` output
   of each selected layer, while vLLM exports the value before it (`RESULTS_20261127_export_check.md`).
   Find where the norm is applied.
3. `_pad_samples` / `_add_document_ids` (L240, L266): after packing, memory positions must stay positions
   within their document.
4. `trainer.py` L623 passes the batch to `self.model(**gpu_batch)`. Memory keys need to get there unchanged.
5. Anchors: `dflash/core.py` `_build_attention_mask` (L352) draws anchors from `loss_mask` with
   `select_anchors`. A rollout sample needs the consumer round's anchor (table column "next draft anchor") and
   only that round's memory. Check that rounds without memory (round 2 above, the first round) get none.
6. Same position, different token: at position 29 the rejected draft `10339` is memory for round 1 and the
   committed `7071` is its anchor. In the model call they must stay memory and anchor respectively; a lookup
   by position alone would attach the committed path's feature to the memory row.
