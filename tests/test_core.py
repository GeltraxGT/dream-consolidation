"""Tests for the dreaming core package (Slice A)."""

import dataclasses
import math
import unittest

from dreaming import (
    Agent,
    Consolidator,
    DreamReport,
    Episode,
    Memory,
    Prototype,
)


def ep(context="ctx", action="a", reward=1.0, tick=0, salience=0.5):
    return Episode(context, action, reward, tick, salience)


class TestEpisodeValidation(unittest.TestCase):
    def test_defaults_and_float_conversion(self):
        e = Episode("c", "a", 1, 3)
        self.assertEqual(e.reward, 1.0)
        self.assertIsInstance(e.reward, float)
        self.assertEqual(e.salience, 0.5)
        self.assertEqual(e.key, ("c", "a"))

    def test_frozen(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            ep().reward = 2.0

    def test_empty_or_blank_labels_rejected(self):
        for bad in ("", "   ", None, 3):
            with self.assertRaises(ValueError):
                Episode(bad, "a", 1.0, 0)
            with self.assertRaises(ValueError):
                Episode("c", bad, 1.0, 0)

    def test_tick_validation(self):
        for bad in (-1, 1.5, True, "0"):
            with self.assertRaises(ValueError):
                Episode("c", "a", 1.0, bad)

    def test_reward_must_be_finite(self):
        for bad in (math.inf, -math.inf, math.nan, "1", True):
            with self.assertRaises(ValueError):
                Episode("c", "a", bad, 0)

    def test_salience_bounds(self):
        Episode("c", "a", 1.0, 0, 0.0)
        Episode("c", "a", 1.0, 0, 1.0)
        for bad in (-0.01, 1.01, math.nan, math.inf):
            with self.assertRaises(ValueError):
                Episode("c", "a", 1.0, 0, bad)


class TestPrototype(unittest.TestCase):
    def test_defaults_and_mutable(self):
        p = Prototype("c", "a", 0.5, 2, 7)
        self.assertEqual(p.strength, 1.0)
        self.assertEqual(p.count, 2.0)
        p.value = 0.25
        self.assertEqual(p.key, ("c", "a"))

    def test_validation(self):
        with self.assertRaises(ValueError):
            Prototype("", "a", 0.0, 1, 0)
        with self.assertRaises(ValueError):
            Prototype("c", "a", math.inf, 1, 0)
        with self.assertRaises(ValueError):
            Prototype("c", "a", 0.0, -1, 0)
        with self.assertRaises(ValueError):
            Prototype("c", "a", 0.0, 1, -1)
        with self.assertRaises(ValueError):
            Prototype("c", "a", 0.0, 1, 0, strength=-0.1)


class TestMemory(unittest.TestCase):
    def test_capacity_validation(self):
        for bad in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                Memory(capacity=bad)

    def test_add_rejects_non_episode(self):
        with self.assertRaises(ValueError):
            Memory().add("not an episode")

    def test_eviction_oldest_non_protected(self):
        m = Memory(capacity=3)
        keep = ep(tick=0, salience=0.95)
        m.add(keep)
        m.add(ep(tick=1, salience=0.1))
        m.add(ep(tick=2, salience=0.1))
        m.add(ep(tick=3, salience=0.1))  # evicts tick=1, not protected tick=0
        self.assertEqual([e.tick for e in m.episodes], [0, 2, 3])

    def test_eviction_all_protected_evicts_oldest(self):
        m = Memory(capacity=2)
        m.add(ep(tick=0, salience=0.9))
        m.add(ep(tick=1, salience=1.0))
        m.add(ep(tick=2, salience=0.95))
        self.assertEqual([e.tick for e in m.episodes], [1, 2])

    def test_new_episode_evicted_when_rest_protected(self):
        # Literal rule: the new low-salience episode is the oldest
        # non-protected one.
        m = Memory(capacity=2)
        m.add(ep(tick=0, salience=0.9))
        m.add(ep(tick=1, salience=0.9))
        m.add(ep(tick=2, salience=0.1))
        self.assertEqual([e.tick for e in m.episodes], [0, 1])

    def test_stored_items_counts_episodes_and_prototypes(self):
        m = Memory()
        m.add(ep())
        m.prototypes[("c", "b")] = Prototype("c", "b", 0.0, 1, 0)
        self.assertEqual(m.stored_items(), 2)

    def test_value_mean_then_prototype_precedence(self):
        m = Memory()
        self.assertIsNone(m.value("ctx", "a"))
        m.add(ep(reward=1.0, tick=0))
        m.add(ep(reward=0.0, tick=1))
        m.add(ep(action="b", reward=5.0, tick=2))
        self.assertEqual(m.value("ctx", "a"), 0.5)
        m.prototypes[("ctx", "a")] = Prototype("ctx", "a", 0.25, 2, 2)
        self.assertEqual(m.value("ctx", "a"), 0.25)

    def test_best_action_argmax_ties_and_none(self):
        m = Memory()
        self.assertIsNone(m.best_action("ctx", ["a", "b"]))
        self.assertIsNone(m.best_action("ctx", []))
        m.add(ep(action="a", reward=1.0, tick=0))
        m.add(ep(action="b", reward=1.0, tick=1))
        m.add(ep(action="c", reward=0.0, tick=2))
        self.assertEqual(m.best_action("ctx", ["b", "a", "c"]), "b")
        self.assertEqual(m.best_action("ctx", ["a", "b", "c"]), "a")
        self.assertEqual(m.best_action("ctx", ["unknown", "c"]), "c")


class TestConsolidatorValidation(unittest.TestCase):
    def test_parameter_validation(self):
        with self.assertRaises(ValueError):
            Consolidator(max_prune_fraction=-0.1)
        with self.assertRaises(ValueError):
            Consolidator(max_prune_fraction=1.1)
        with self.assertRaises(ValueError):
            Consolidator(rehearsal_count=-1)
        with self.assertRaises(ValueError):
            Consolidator(decay_half_life=0)
        with self.assertRaises(ValueError):
            Consolidator(decay_half_life=math.inf)
        with self.assertRaises(ValueError):
            Consolidator(seed=1.5)

    def test_dream_validation(self):
        c = Consolidator()
        with self.assertRaises(ValueError):
            c.dream(Memory(), -1)
        with self.assertRaises(ValueError):
            c.dream("nope", 0)

    def test_empty_memory_dream(self):
        report = Consolidator().dream(Memory(), 10)
        self.assertEqual(report, DreamReport(0, 0, 0, 0, 0, 0, 0))


class TestConsolidation(unittest.TestCase):
    def test_running_mean_and_report(self):
        m = Memory()
        for tick, reward in enumerate((1.0, 0.0, 0.5)):
            m.add(ep(reward=reward, tick=tick, salience=0.1))
        report = Consolidator(rehearsal_count=0).dream(m, 10)
        proto = m.prototypes[("ctx", "a")]
        self.assertEqual(proto.value, 0.5)
        self.assertEqual(proto.count, 3.0)
        self.assertEqual(proto.last_tick, 10)
        self.assertEqual(proto.strength, 1.0)
        self.assertEqual(report.replayed, 3)
        self.assertEqual(report.consolidated, 1)
        self.assertEqual(report.before_items, 3)
        self.assertEqual(report.after_items, len(m.episodes) + 1)

    def test_consolidated_counts_distinct_prototypes(self):
        m = Memory()
        m.add(ep(action="a", tick=0))
        m.add(ep(action="b", tick=1))
        m.add(ep(context="other", action="a", tick=2))
        report = Consolidator(rehearsal_count=0).dream(m, 5)
        self.assertEqual(report.consolidated, 3)
        self.assertEqual(len(m.prototypes), 3)

    def test_no_double_count_across_cycles(self):
        m = Memory()
        for tick, reward in enumerate((1.0, 0.0)):
            m.add(ep(reward=reward, tick=tick, salience=0.1))
        c = Consolidator(rehearsal_count=0, max_prune_fraction=0.0)
        c.dream(m, 10)
        report = c.dream(m, 10)  # same tick: no decay either
        proto = m.prototypes[("ctx", "a")]
        self.assertEqual(report.consolidated, 0)
        self.assertEqual(proto.count, 2.0)
        self.assertEqual(proto.value, 0.5)
        # A genuinely new episode folds exactly once more.
        m.add(ep(reward=1.0, tick=11, salience=0.1))
        report = c.dream(m, 11)
        self.assertEqual(report.consolidated, 1)
        self.assertEqual(proto.count, 3.0)
        self.assertAlmostEqual(proto.value, 2.0 / 3.0)

    def test_same_object_added_twice_folds_twice_then_never_again(self):
        m = Memory()
        e = ep(reward=0.8, tick=0, salience=0.1)
        m.add(e)
        m.add(e)
        c = Consolidator(rehearsal_count=0, max_prune_fraction=0.0)
        c.dream(m, 5)
        c.dream(m, 5)
        proto = m.prototypes[("ctx", "a")]
        self.assertEqual(proto.count, 2.0)
        self.assertEqual(proto.value, 0.8)

    def test_equal_distinct_episodes_both_fold(self):
        m = Memory()
        m.add(ep(reward=1.0, tick=0, salience=0.1))
        m.add(ep(reward=1.0, tick=0, salience=0.1))
        Consolidator(rehearsal_count=0).dream(m, 5)
        self.assertEqual(m.prototypes[("ctx", "a")].count, 2.0)

    def test_fold_into_preexisting_prototype(self):
        m = Memory()
        m.prototypes[("ctx", "a")] = Prototype("ctx", "a", 1.0, 3, 0)
        m.add(ep(reward=0.0, tick=1, salience=0.1))
        Consolidator(rehearsal_count=0).dream(m, 2)
        proto = m.prototypes[("ctx", "a")]
        self.assertEqual(proto.count, 4.0)
        self.assertEqual(proto.value, 0.75)


class TestPruningSafety(unittest.TestCase):
    def test_prune_cap_is_floor_of_fraction(self):
        m = Memory()
        for tick in range(10):
            m.add(ep(reward=0.0, tick=tick, salience=0.1))
        report = Consolidator(rehearsal_count=0,
                              max_prune_fraction=0.5).dream(m, 20)
        self.assertEqual(report.pruned, 5)
        self.assertEqual(len(m.episodes), 5)
        self.assertEqual(report.protected, 0)

        m2 = Memory()
        for tick in range(3):
            m2.add(ep(reward=0.0, tick=tick, salience=0.1))
        report2 = Consolidator(rehearsal_count=0,
                               max_prune_fraction=0.5).dream(m2, 20)
        self.assertEqual(report2.pruned, 1)  # floor(1.5)

    def test_lowest_priority_pruned_first(self):
        m = Memory()
        m.add(ep(reward=0.0, tick=0, salience=0.0))    # priority 0.0
        m.add(ep(reward=0.1, tick=1, salience=0.0))    # priority 0.1
        m.add(ep(reward=100.0, tick=2, salience=0.0))  # surprise capped: 2.0
        report = Consolidator(rehearsal_count=0,
                              max_prune_fraction=0.34).dream(m, 5)
        self.assertEqual(report.pruned, 1)
        self.assertEqual([e.tick for e in m.episodes], [1, 2])

    def test_high_salience_never_pruned(self):
        m = Memory()
        m.add(ep(reward=0.0, tick=0, salience=0.9))
        for tick in (1, 2, 3):
            m.add(ep(reward=0.0, tick=tick, salience=0.1))
        report = Consolidator(rehearsal_count=0,
                              max_prune_fraction=1.0).dream(m, 5)
        self.assertEqual([e.tick for e in m.episodes], [0])
        self.assertEqual(report.pruned, 3)
        self.assertEqual(report.protected, 1)

    def test_sole_evidence_never_pruned(self):
        m = Memory()
        m.add(ep(action="rare", reward=1.0, tick=0, salience=0.1))
        for tick in (1, 2, 3):
            m.add(ep(action="common", reward=0.0, tick=tick, salience=0.1))
        report = Consolidator(rehearsal_count=0,
                              max_prune_fraction=1.0).dream(m, 5)
        kept_actions = sorted(e.action for e in m.episodes)
        self.assertEqual(kept_actions, ["common", "rare"])
        self.assertEqual(report.protected, 2)

    def test_never_prune_last_of_a_key_in_one_cycle(self):
        m = Memory()
        m.add(ep(reward=0.0, tick=0, salience=0.1))
        m.add(ep(reward=0.0, tick=1, salience=0.1))
        report = Consolidator(rehearsal_count=0,
                              max_prune_fraction=1.0).dream(m, 5)
        self.assertEqual(report.pruned, 1)
        self.assertEqual(len(m.episodes), 1)
        self.assertEqual(report.protected, 1)

    def test_unfolded_episodes_never_pruned(self):
        # Within dream() consolidation folds everything first, so the
        # unfolded guard is exercised through the prune step directly.
        m = Memory()
        for tick in range(3):
            m.add(ep(reward=0.0, tick=tick, salience=0.1))
        c = Consolidator(rehearsal_count=0, max_prune_fraction=1.0)
        pruned, protected = c._prune(m, c._priorities(m), start_count=3)
        self.assertEqual(pruned, 0)
        self.assertEqual(len(m.episodes), 3)
        self.assertEqual(protected, 0)

    def test_only_folded_occurrence_pruned_when_mixed(self):
        m = Memory()
        for tick in range(3):
            m.add(ep(reward=0.0, tick=tick, salience=0.1))
        m._mark_folded(m.episodes[0])
        c = Consolidator(rehearsal_count=0, max_prune_fraction=1.0)
        pruned, _ = c._prune(m, c._priorities(m), start_count=3)
        self.assertEqual(pruned, 1)
        self.assertEqual([e.tick for e in m.episodes], [1, 2])

    def test_protected_counts_overlap_once(self):
        m = Memory()
        m.add(ep(action="rare", reward=1.0, tick=0, salience=0.95))
        report = Consolidator(rehearsal_count=0,
                              max_prune_fraction=1.0).dream(m, 5)
        self.assertEqual(report.pruned, 0)
        self.assertEqual(report.protected, 1)

    def test_zero_fraction_prunes_nothing(self):
        m = Memory()
        for tick in range(4):
            m.add(ep(reward=0.0, tick=tick, salience=0.1))
        report = Consolidator(rehearsal_count=0,
                              max_prune_fraction=0.0).dream(m, 5)
        self.assertEqual(report.pruned, 0)
        self.assertEqual(len(m.episodes), 4)


class TestRehearsal(unittest.TestCase):
    def test_rehearsal_refreshes_without_changing_value_or_count(self):
        m = Memory()
        m.prototypes[("ctx", "a")] = Prototype("ctx", "a", 0.7, 4, 0,
                                               strength=1.0)
        report = Consolidator(rehearsal_count=3).dream(m, 50)
        proto = m.prototypes[("ctx", "a")]
        self.assertEqual(report.rehearsed, 3)
        self.assertEqual(proto.value, 0.7)   # no fabricated evidence
        self.assertEqual(proto.count, 4.0)
        self.assertEqual(proto.last_tick, 50)
        self.assertAlmostEqual(proto.strength, 1.3)

    def test_strength_capped_at_1_5(self):
        m = Memory()
        m.prototypes[("ctx", "a")] = Prototype("ctx", "a", 1.0, 1, 0)
        Consolidator(rehearsal_count=24).dream(m, 10)
        self.assertEqual(m.prototypes[("ctx", "a")].strength, 1.5)

    def test_no_prototypes_no_rehearsal(self):
        report = Consolidator(rehearsal_count=24).dream(Memory(), 0)
        self.assertEqual(report.rehearsed, 0)

    def test_zero_weight_prototypes_still_rehearsed_uniformly(self):
        m = Memory()
        m.prototypes[("ctx", "a")] = Prototype("ctx", "a", 0.0, 0, 0,
                                               strength=0.0)
        report = Consolidator(rehearsal_count=2).dream(m, 10)
        self.assertEqual(report.rehearsed, 2)
        self.assertAlmostEqual(m.prototypes[("ctx", "a")].strength, 0.2)


class TestDecay(unittest.TestCase):
    def test_half_life_decay_toward_zero(self):
        m = Memory()
        m.prototypes[("ctx", "a")] = Prototype("ctx", "a", 8.0, 4, 0)
        m.prototypes[("ctx", "b")] = Prototype("ctx", "b", -8.0, 4, 0)
        Consolidator(rehearsal_count=0, decay_half_life=400.0).dream(m, 400)
        self.assertEqual(m.prototypes[("ctx", "a")].value, 4.0)
        self.assertEqual(m.prototypes[("ctx", "b")].value, -4.0)

    def test_decay_applies_increment_only_across_cycles(self):
        m = Memory()
        m.prototypes[("ctx", "a")] = Prototype("ctx", "a", 8.0, 4, 0)
        c = Consolidator(rehearsal_count=0, decay_half_life=400.0)
        c.dream(m, 400)
        c.dream(m, 800)
        # 8 -> 4 -> 2 (incremental); re-applying full age would give 1.
        self.assertEqual(m.prototypes[("ctx", "a")].value, 2.0)
        self.assertEqual(m.prototypes[("ctx", "a")].count, 4.0)

    def test_rehearsed_prototype_exempt_from_decay(self):
        m = Memory()
        m.prototypes[("ctx", "a")] = Prototype("ctx", "a", 8.0, 4, 0)
        Consolidator(rehearsal_count=5, decay_half_life=400.0).dream(m, 400)
        self.assertEqual(m.prototypes[("ctx", "a")].value, 8.0)

    def test_consolidated_prototype_not_decayed_same_cycle(self):
        m = Memory()
        m.add(ep(reward=2.0, tick=0, salience=0.1))
        c = Consolidator(rehearsal_count=0, decay_half_life=400.0)
        c.dream(m, 400)
        self.assertEqual(m.prototypes[("ctx", "a")].value, 2.0)
        # Next cycle, untouched and unrehearsed: decays by the increment.
        c.dream(m, 800)
        self.assertEqual(m.prototypes[("ctx", "a")].value, 1.0)

    def test_backwards_tick_never_grows_value(self):
        m = Memory()
        m.prototypes[("ctx", "a")] = Prototype("ctx", "a", 8.0, 4, 0)
        c = Consolidator(rehearsal_count=0, decay_half_life=400.0)
        c.dream(m, 400)
        c.dream(m, 0)
        self.assertEqual(m.prototypes[("ctx", "a")].value, 4.0)
        c.dream(m, 800)  # increment measured from tick 400, not 0
        self.assertEqual(m.prototypes[("ctx", "a")].value, 2.0)


class TestDeterminism(unittest.TestCase):
    def build(self):
        m = Memory(capacity=100)
        for tick in range(40):
            m.add(ep(context=f"c{tick % 4}", action="ab"[tick % 2],
                     reward=float(tick % 3 == 0), tick=tick,
                     salience=0.1 + (tick % 5) * 0.1))
        return m

    def snapshot(self, m):
        return (
            [(e.context, e.action, e.reward, e.tick) for e in m.episodes],
            {k: (p.value, p.count, p.last_tick, p.strength)
             for k, p in sorted(m.prototypes.items())},
        )

    def test_same_seed_same_state_same_outcome(self):
        outcomes = []
        for _ in range(2):
            m = self.build()
            c = Consolidator(seed=7, rehearsal_count=24)
            reports = [c.dream(m, 100), c.dream(m, 200)]
            outcomes.append((reports, self.snapshot(m)))
        self.assertEqual(outcomes[0], outcomes[1])


class TestAgent(unittest.TestCase):
    def test_epsilon_zero_is_greedy(self):
        m = Memory()
        m.add(ep(action="a", reward=0.0, tick=0))
        m.add(ep(action="b", reward=1.0, tick=1))
        agent = Agent(m, epsilon=0.0, seed=3)
        for _ in range(5):
            self.assertEqual(agent.act("ctx", ["a", "b"]), "b")

    def test_unknown_context_explores_deterministically(self):
        sequences = []
        for _ in range(2):
            agent = Agent(Memory(), epsilon=0.0, seed=42)
            sequences.append([agent.act("new", ["a", "b", "c"])
                              for _ in range(10)])
        self.assertEqual(sequences[0], sequences[1])
        self.assertTrue(set(sequences[0]) <= {"a", "b", "c"})

    def test_epsilon_one_always_explores_deterministically(self):
        sequences = []
        for _ in range(2):
            m = Memory()
            m.add(ep(action="a", reward=1.0, tick=0))
            agent = Agent(m, epsilon=1.0, seed=9)
            sequences.append([agent.act("ctx", ["a", "b"])
                              for _ in range(10)])
        self.assertEqual(sequences[0], sequences[1])
        self.assertIn("b", sequences[0])  # exploration really happens

    def test_act_validation(self):
        agent = Agent(Memory())
        with self.assertRaises(ValueError):
            agent.act("ctx", [])
        with self.assertRaises(ValueError):
            agent.act("", ["a"])
        with self.assertRaises(ValueError):
            Agent(Memory(), epsilon=1.5)
        with self.assertRaises(ValueError):
            Agent("nope")

    def test_learn_adds_episode(self):
        agent = Agent(Memory())
        agent.learn(ep())
        self.assertEqual(len(agent.memory.episodes), 1)

    def test_sleep_none_when_not_dreaming_and_memory_untouched(self):
        m = Memory()
        m.add(ep(reward=1.0, tick=0))
        agent = Agent(m, dreaming=False)
        self.assertIsNone(agent.sleep(100))
        self.assertEqual(len(m.episodes), 1)
        self.assertEqual(m.prototypes, {})

    def test_sleep_dreams_and_consolidates(self):
        m = Memory()
        m.add(ep(reward=1.0, tick=0, salience=0.1))
        m.add(ep(reward=0.0, tick=1, salience=0.1))
        agent = Agent(m, dreaming=True, seed=5)
        self.assertEqual(agent.consolidator.seed, 5)
        report = agent.sleep(10)
        self.assertIsInstance(report, DreamReport)
        self.assertEqual(report.replayed, 2)
        self.assertEqual(m.prototypes[("ctx", "a")].value, 0.5)
        self.assertEqual(agent.act("ctx", ["a"]), "a")

    def test_explicit_consolidator_used(self):
        c = Consolidator(rehearsal_count=0)
        agent = Agent(Memory(), consolidator=c)
        self.assertIs(agent.consolidator, c)


class TestDreamReport(unittest.TestCase):
    def test_frozen_and_validated(self):
        report = DreamReport(1, 2, 3, 4, 5, 6, 7)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.pruned = 0
        with self.assertRaises(ValueError):
            DreamReport(-1, 0, 0, 0, 0, 0, 0)


if __name__ == "__main__":
    unittest.main()
