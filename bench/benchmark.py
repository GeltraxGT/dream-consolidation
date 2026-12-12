#!/usr/bin/env python3
"""Deterministic contextual-bandit benchmark for Dream Consolidation.

Compares three modes on identical seeded task streams (common random
numbers):

- ``no_dream``           episodic memory only (Agent dreaming=False)
- ``dream``              full dream cycle (rehearsal_count=24)
- ``dream_no_rehearse``  ablation (rehearsal_count=0)

Phase 1 trains contexts A, phase 2 trains disjoint contexts B
(distribution shift), then A is re-tested (retention / catastrophic
forgetting) and B is tested. Evaluation is greedy and RNG-free:
``memory.best_action`` per context, ``None`` counts as incorrect.

Honesty rule (CONTRACT.md / SPEC.md section 6): results are only ever
produced by running this against the real ``dreaming/`` core. If the
core is absent or incomplete, this exits 2 with a clear message and
writes nothing. It never invents numbers.

The pure helpers in this module (task/stream generation, reward,
accuracy, aggregation) do not import the core and are importable and
testable without it. The core is imported lazily in ``load_core``.

Exit codes: 0 success, 2 core absent/incomplete, 1 usage/other error.
Python stdlib only.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Parameters (recorded verbatim in results.json)
# ---------------------------------------------------------------------------

ACTIONS = ("north", "east", "south", "west")
CONTEXTS_A = tuple(f"a{i}" for i in range(8))
CONTEXTS_B = tuple(f"b{i}" for i in range(8))
BLOCKS_PER_PHASE = 5
BLOCK_SIZE = 64  # 8 contexts x 8 appearances per block
CAPACITY = 160  # deliberately < 320 episodes/phase: retention must be earned
EPSILON = 0.25  # no optimism in epsilon-greedy: needs real exploration
REHEARSAL_COUNT = 24
DECAY_HALF_LIFE = 400.0
MAX_PRUNE_FRACTION = 0.5
NOISE = 0.05  # reward noise uniform in [-NOISE, +NOISE]
SALIENCE = 0.5  # uniform: salience is not the variable under test
DEFAULT_SEEDS = (0, 1, 2, 3, 4)

# mode name -> rehearsal_count (None means dreaming disabled entirely)
MODES = {
    "no_dream": None,
    "dream": REHEARSAL_COUNT,
    "dream_no_rehearse": 0,
}

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results.json"


class CoreMissing(Exception):
    """The dreaming/ core is absent or does not provide the contract API."""


# ---------------------------------------------------------------------------
# Pure helpers (no core import; deterministic; unit-tested in tests/)
# ---------------------------------------------------------------------------


def make_tasks(seed):
    """Return {context: best_action} for contexts A and B, seeded.

    Pure function of ``seed``; identical for every mode.
    """
    rng = random.Random(seed * 1_000_003 + 17)
    return {ctx: rng.choice(ACTIONS) for ctx in CONTEXTS_A + CONTEXTS_B}


def make_phase_stream(seed, contexts, phase):
    """Return blocks of (context, noise) steps for one phase.

    Each block contains every context exactly
    ``BLOCK_SIZE // len(contexts)`` times, shuffled with a seeded RNG;
    noise is uniform in [-NOISE, +NOISE], drawn per step. Pure function
    of (seed, contexts, phase), so every mode sees the identical stream
    (common random numbers).
    """
    if BLOCK_SIZE % len(contexts) != 0:
        raise ValueError("BLOCK_SIZE must be a multiple of len(contexts)")
    rng = random.Random(seed * 1_000_003 + 101 * (phase + 1))
    repeats = BLOCK_SIZE // len(contexts)
    blocks = []
    for _ in range(BLOCKS_PER_PHASE):
        block_contexts = list(contexts) * repeats
        rng.shuffle(block_contexts)
        blocks.append([(ctx, rng.uniform(-NOISE, NOISE)) for ctx in block_contexts])
    return blocks


def reward_for(best_action, action, noise):
    """Reward for taking ``action`` where ``best_action`` is correct."""
    return (1.0 if action == best_action else 0.0) + noise


def accuracy(best_by_context, tasks, contexts):
    """Fraction of ``contexts`` whose chosen action is the true best.

    ``best_by_context`` maps context -> chosen action or None; None
    (unknown) counts as incorrect. Pure helper.
    """
    if not contexts:
        raise ValueError("contexts must be non-empty")
    correct = sum(1 for ctx in contexts if best_by_context.get(ctx) == tasks[ctx])
    return correct / len(contexts)


def forgetting(phase1_accuracy, retention_accuracy):
    """Catastrophic forgetting: phase1 accuracy minus retention."""
    return phase1_accuracy - retention_accuracy


def aggregate_runs(runs):
    """Mean of every numeric metric across per-seed run dicts. Pure."""
    if not runs:
        raise ValueError("runs must be non-empty")
    keys = runs[0].keys()
    return {k: sum(run[k] for run in runs) / len(runs) for k in keys}


def parameters():
    """Benchmark parameters, recorded in results.json."""
    return {
        "actions": list(ACTIONS),
        "contexts_a": list(CONTEXTS_A),
        "contexts_b": list(CONTEXTS_B),
        "blocks_per_phase": BLOCKS_PER_PHASE,
        "block_size": BLOCK_SIZE,
        "capacity": CAPACITY,
        "epsilon": EPSILON,
        "rehearsal_count": REHEARSAL_COUNT,
        "decay_half_life": DECAY_HALF_LIFE,
        "max_prune_fraction": MAX_PRUNE_FRACTION,
        "noise": NOISE,
        "salience": SALIENCE,
        "evaluation": "greedy best_action per context; None counts incorrect",
        "streams": "identical context/noise streams and seeds across modes",
    }


# ---------------------------------------------------------------------------
# Core loading (lazy; the only place dreaming/ is imported)
# ---------------------------------------------------------------------------

_REQUIRED_NAMES = ("Episode", "Prototype", "Memory", "DreamReport",
                   "Consolidator", "Agent")


def load_core():
    """Import and validate the dreaming/ core, or raise CoreMissing."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        import dreaming
    except ImportError as exc:
        raise CoreMissing(
            "dreaming/ core is absent (cannot import 'dreaming': "
            f"{exc}). Refusing to fabricate benchmark results; "
            "merge Slice A first, then re-run."
        ) from exc
    missing = [name for name in _REQUIRED_NAMES if not hasattr(dreaming, name)]
    if missing:
        raise CoreMissing(
            "dreaming/ core is incomplete; missing public names: "
            + ", ".join(missing)
            + ". Refusing to fabricate benchmark results."
        )
    return dreaming


# ---------------------------------------------------------------------------
# Simulation against the real core
# ---------------------------------------------------------------------------


def _evaluate(memory, tasks, contexts):
    """Greedy whole-set accuracy via memory.best_action (RNG-free)."""
    best = {ctx: memory.best_action(ctx, list(ACTIONS)) for ctx in contexts}
    return accuracy(best, tasks, contexts)


def run_mode(core, mode, seed):
    """Run one mode for one seed against the core; return metric dict."""
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode!r}")
    rehearsal_count = MODES[mode]
    tasks = make_tasks(seed)
    stream_a = make_phase_stream(seed, CONTEXTS_A, phase=0)
    stream_b = make_phase_stream(seed, CONTEXTS_B, phase=1)

    memory = core.Memory(capacity=CAPACITY)
    if rehearsal_count is None:
        agent = core.Agent(memory, epsilon=EPSILON, seed=seed, dreaming=False)
    else:
        consolidator = core.Consolidator(
            seed=seed,
            max_prune_fraction=MAX_PRUNE_FRACTION,
            rehearsal_count=rehearsal_count,
            decay_half_life=DECAY_HALF_LIFE,
        )
        agent = core.Agent(memory, epsilon=EPSILON, seed=seed,
                           dreaming=True, consolidator=consolidator)

    totals = {"cycles": 0, "replayed": 0, "consolidated": 0,
              "pruned": 0, "rehearsed": 0, "protected": 0}
    tick = 0

    def run_phase(blocks):
        nonlocal tick
        for block in blocks:
            for context, noise in block:
                action = agent.act(context, list(ACTIONS))
                reward = reward_for(tasks[context], action, noise)
                agent.learn(core.Episode(context=context, action=action,
                                         reward=reward, tick=tick,
                                         salience=SALIENCE))
                tick += 1
            report = agent.sleep(tick)
            if report is not None:
                totals["cycles"] += 1
                for field in ("replayed", "consolidated", "pruned",
                              "rehearsed", "protected"):
                    totals[field] += getattr(report, field)

    run_phase(stream_a)
    phase1 = _evaluate(memory, tasks, CONTEXTS_A)
    stored_phase1 = memory.stored_items()

    run_phase(stream_b)
    phase2 = _evaluate(memory, tasks, CONTEXTS_B)
    retention = _evaluate(memory, tasks, CONTEXTS_A)

    return {
        "phase1_accuracy": phase1,
        "phase2_accuracy": phase2,
        "retention_accuracy": retention,
        "forgetting": forgetting(phase1, retention),
        "stored_items": memory.stored_items(),
        "stored_items_phase1": stored_phase1,
        "episodes": len(memory.episodes),
        "prototypes": len(memory.prototypes),
        "dream_cycles": totals["cycles"],
        "dream_replayed": totals["replayed"],
        "dream_consolidated": totals["consolidated"],
        "dream_pruned": totals["pruned"],
        "dream_rehearsed": totals["rehearsed"],
        "dream_protected": totals["protected"],
    }


def run_benchmark(seeds=DEFAULT_SEEDS, core=None):
    """Run all modes for all seeds; return the results dict.

    Raises CoreMissing if the core is absent/incomplete. Writes nothing.
    """
    if core is None:
        core = load_core()
    per_seed = {}
    aggregates = {}
    for mode in MODES:
        runs = [run_mode(core, mode, seed) for seed in seeds]
        per_seed[mode] = runs
        aggregates[mode] = aggregate_runs(runs)
    return {
        "benchmark": "dream-consolidation contextual bandit (SPEC.md s.6)",
        "generated_by": "bench/benchmark.py run against dreaming/ core",
        "seeds": list(seeds),
        "parameters": parameters(),
        "modes": aggregates,
        "per_seed": per_seed,
        "notes": (
            "Toy tasks, exact-string contexts, stationary best actions. "
            "A win shows the mechanism can work under friendly "
            "conditions, not evidence about real systems. Losses are "
            "reported as measured."
        ),
    }


def format_table(results):
    """Human-readable summary table of aggregate metrics."""
    header = (f"{'mode':<20} {'phase1':>7} {'phase2':>7} {'retain':>7} "
              f"{'forget':>7} {'stored':>7} {'eps':>6} {'protos':>7} "
              f"{'pruned':>7} {'rehearsed':>10}")
    lines = [header, "-" * len(header)]
    for mode, m in results["modes"].items():
        lines.append(
            f"{mode:<20} {m['phase1_accuracy']:>7.3f} "
            f"{m['phase2_accuracy']:>7.3f} {m['retention_accuracy']:>7.3f} "
            f"{m['forgetting']:>7.3f} {m['stored_items']:>7.1f} "
            f"{m['episodes']:>6.1f} {m['prototypes']:>7.1f} "
            f"{m['dream_pruned']:>7.1f} {m['dream_rehearsed']:>10.1f}"
        )
    lines.append(
        f"(means over seeds {results['seeds']}; stored = episodes + "
        "prototypes at end of phase 2)"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        # Exit 1 for usage errors: exit 2 is reserved for "core absent".
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def main(argv=None):
    parser = _Parser(description="Dream Consolidation benchmark")
    parser.add_argument("--seed", type=int, action="append", dest="seeds",
                        help="seed to run (repeatable; default 0..4)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="where to write results JSON "
                             "(default bench/results.json)")
    args = parser.parse_args(argv)
    seeds = tuple(args.seeds) if args.seeds else DEFAULT_SEEDS

    try:
        results = run_benchmark(seeds=seeds)
    except CoreMissing as exc:
        print(f"benchmark: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # core present but misbehaving: fail loudly
        print(f"benchmark: failed against dreaming/ core: {exc!r}",
              file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n",
                           encoding="utf-8")
    print(format_table(results))
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
