import unittest
from copy import deepcopy
from types import SimpleNamespace

from test_replay import _covering_rollout

from check import rel_l2
from replay_training import prepare_training_samples


class ReplayTrainingTest(unittest.TestCase):
    def setUp(self):
        self.sequence = [10, 11, 12, 13, 14, 15, 16]
        self.trace = [
            dict(anchor_index=1, proposed=[12, 90, 91], accepted=1, memory_positions=[3, 4]),
            dict(anchor_index=3, proposed=[14, 15], accepted=2, memory_positions=[]),
            dict(anchor_index=6, proposed=[80, 81, 82], accepted=2, memory_positions=[9]),
        ]
        self.memory = SimpleNamespace(
            round=0, positions=(3, 4), token_ids=(90, 91), features=SimpleNamespace(shape=(1, 2, 36, 2560))
        )

    def samples(self, replay_fn):
        return prepare_training_samples(None, self.sequence, self.trace, rollout_id="fixture", replay_fn=replay_fn)

    def test_rejected_suffix_belongs_to_next_round_and_then_clears(self):
        def replay_fn(_target, sequence, trace):
            self.assertEqual(sequence, [10, 11, 12, 13, 14, 15, 16])
            self.assertEqual(trace, self.trace[:2])
            return [self.memory]

        first, second, third = self.samples(replay_fn)
        self.assertEqual([s.anchor_token_id for s in (first, second, third)], [11, 13, 16])
        self.assertEqual([s.previous_round for s in (first, second, third)], [None, 0, 1])
        self.assertTrue(all(s.rollout_id == "fixture" for s in (first, second, third)))
        self.assertIsNone(first.memory)
        self.assertIs(second.memory, self.memory)
        self.assertEqual(second.memory.token_ids, (90, 91))
        self.assertEqual(second.memory.positions, (3, 4))
        self.assertIsNone(third.memory)

    def test_terminal_round_does_not_trigger_replay(self):
        self.trace[0] = dict(anchor_index=1, proposed=[12], accepted=1, memory_positions=[])
        self.assertEqual([s.memory for s in self.samples(self.unexpected_replay)], [None, None, None])

    def test_invalid_acceptance_and_next_anchor_stop_before_replay(self):
        original = deepcopy(self.trace)
        for round_index, changes, error in [
            (0, {"accepted": -1}, "acceptance count"),
            (0, {"accepted": 4}, "acceptance count"),
            (0, {"proposed": [99, 90, 91]}, "accepted drafts"),
            (0, {"memory_positions": [4, 5]}, "recorded positions"),
            (1, {"anchor_index": 4}, "next draft"),
        ]:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, error):
                self.trace = deepcopy(original)
                self.trace[round_index].update(changes)
                self.samples(self.unexpected_replay)

    def test_missing_and_duplicate_replay_results(self):
        with self.assertRaisesRegex(ValueError, "missing replay"):
            self.samples(lambda *_: [])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.samples(lambda *_: [self.memory, self.memory])

    def test_replay_rows_must_match_token_identity_and_feature_shape(self):
        self.memory.token_ids = (91, 90)
        with self.assertRaisesRegex(ValueError, "recorded suffix"):
            self.samples(lambda *_: [self.memory])
        self.memory.token_ids = (90, 91)
        self.memory.features.shape = (1, 1, 36, 2560)
        with self.assertRaisesRegex(ValueError, "feature axes"):
            self.samples(lambda *_: [self.memory])

    def unexpected_replay(self, *_):
        self.fail("replay should not run")


def test_samples_match_the_runtime_draft_calls(pair):
    target, model = pair
    sequence, trace, calls, _ = _covering_rollout(target, model)
    samples = prepare_training_samples(target, sequence, trace, rollout_id="tiny")
    assert len(samples) == len(calls)
    assert any(s.memory is not None for s in samples) and any(s.memory is None for s in samples[1:])
    for sample, call in zip(samples, calls):
        assert (sample.anchor_position, sample.anchor_token_id) == (call["prefix_length"], call["anchor"])
        assert (sample.memory is None) == (call["memory"] is None)
        if sample.memory is not None:
            assert call["memory_positions"].tolist() == [list(sample.memory.positions)]
            assert rel_l2(sample.memory.features, call["memory"]) <= 1e-5
