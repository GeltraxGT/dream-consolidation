# CONTRACT — Dream Consolidation (binding for all slices)

Owner confirmation (2026-12-12): "I confirm you may go ahead in all ten crazy-slate-4 clones despite the execution-risk check: write and run code, PRs, merge, benchmarks, deploy Pages"

GeltraxGT only. Python stdlib only. No backdating. No credentials in code/commits.
PRs merged only after green CI (Python 3.10 + 3.12, unittest discover).

## Idea
Systems dream offline: during idle, replay experience, consolidate episodic
memory into prototypes, prune redundant episodes safely, rehearse futures.
Wake smarter — or measure honestly that it does not.

## Package `dreaming/` (Slice A owns)
- `dreaming/__init__.py` re-exports the public names below.
- `Episode(context: str, action: str, reward: float, tick: int, salience: float = 0.5)`
  frozen dataclass; validates non-empty context/action, tick >= 0,
  0.0 <= salience <= 1.0, finite reward.
- `Prototype(context, action, value: float, count: float, last_tick: int, strength: float = 1.0)`
  mutable dataclass; consolidated aggregate for one (context, action).
- `Memory(capacity: int = 400)`:
  - `episodes: list[Episode]`, `prototypes: dict[tuple[str,str], Prototype]`
  - `add(episode)` appends; if len(episodes) > capacity, evict oldest
    non-protected episode (salience < 0.9); if all protected, evict oldest.
  - `stored_items() -> int` = len(episodes) + len(prototypes)
  - `value(context, action) -> float | None`: prototype value if present,
    else mean reward of matching episodes, else None.
  - `best_action(context, actions) -> str | None`: argmax of value(),
    ties broken by actions order; None if no known values.
- `DreamReport` frozen dataclass: replayed, consolidated, pruned, rehearsed,
  protected (ints), before_items, after_items (ints).
- `Consolidator(seed: int = 0, max_prune_fraction: float = 0.5,
  rehearsal_count: int = 24, decay_half_life: float = 400.0)`:
  - `dream(memory, tick) -> DreamReport` performs, in order:
    1. Replay: order episodes by priority = salience + surprise, where
       surprise = |reward - (prototype value or 0)| capped at 2.0.
       Replay all episodes (replayed = len(episodes) at start).
    2. Consolidate: fold each episode into its prototype as a running
       mean weighted by count; a prototype created this cycle starts from
       the first folded episode. consolidated = number of prototypes
       touched. After folding, prototype count reflects total folded
       episodes (count must not double-count across dream cycles: track
       folded episodes by identity/id set on Memory, e.g. `folded_ids`).
    3. Prune: remove folded episodes that are redundant, subject to
       SAFETY: never prune (a) salience >= 0.9, (b) the only episode for
       its (context, action), (c) episodes not yet folded. Prune at most
       max_prune_fraction of episodes present at cycle start, lowest
       priority first. protected = episodes kept due to (a)/(b) that were
       otherwise prune candidates... simpler: protected = kept episodes
       with salience >= 0.9 or sole-evidence. Document exact rule in SPEC.
    4. Rehearse: sample rehearsal_count prototypes (seeded RNG, weighted
       by strength*count, with replacement; fewer if none exist);
       rehearsal refreshes last_tick = tick and strength = min(1.5,
       strength + 0.1). rehearsed = number rehearsed. Rehearsal must NOT
       change prototype value or count (no fabricated evidence).
    5. Decay: prototypes not rehearsed this cycle decay value toward 0
       by factor 0.5 ** (elapsed / decay_half_life) where elapsed is
       ticks since last_tick... apply only the increment since previous
       dream: Consolidator remembers last dream tick. Document in SPEC.
  - Deterministic given seed and identical memory state.
- `Agent(memory: Memory, epsilon: float = 0.1, seed: int = 0,
  dreaming: bool = True, consolidator: Consolidator | None = None)`:
  - `act(context, actions) -> str`: epsilon-greedy over memory.best_action;
    explore uniformly (seeded) when exploring or nothing known.
  - `learn(episode)`: memory.add(episode).
  - `sleep(tick) -> DreamReport | None`: None if not dreaming, else
    consolidator.dream(memory, tick).

## Slice B owns: SPEC.md, bench/, bin/consolidate, tests/test_bench.py
- SPEC.md RFC-style (explicitly not IETF): dream cycle, consolidation,
  pruning safety invariants, rehearsal semantics (no fabricated evidence),
  decay/forgetting model, honest limits.
- `bench/benchmark.py`: deterministic seeded simulation, toy contextual
  bandit. Contexts with a best action each; reward 1.0 for best, else
  small/0 with noise. Phase 1 train contexts set A, dream cycles between
  blocks; Phase 2 train new contexts set B (distribution shift), then
  re-test A (retention / catastrophic forgetting) and B.
  Compare: `no_dream` (episodic, same capacity), `dream` (full),
  `dream_no_rehearse` (rehearsal_count=0 ablation).
  Metrics per mode: phase1_accuracy, phase2_accuracy, retention_accuracy,
  forgetting (phase1 - retention), stored_items, episodes, prototypes,
  dream_reports totals (pruned/rehearsed). Identical task streams per mode
  (common random numbers / same seed), greedy evaluation (epsilon=0 acts
  via best_action or act with epsilon forced 0 — document).
  Writes bench/results.json; prints table. NO fabricated numbers: results
  generated by running it against merged Slice A core. If core absent,
  exit 2 with clear message (never invent results).
- `bin/consolidate` executable: `demo|bench`, exit 0/2/1.
  demo: small scripted run printing wake/dream/wake summary.

## Slice C owns: web/, index.html, tests/test_demo.py
- Self-contained demo (no external resources): agent awake learning,
  then dreaming (replay flashes, prototypes forming, pruning, rehearsal),
  wake and re-test; counters for memory size / accuracy; dream vs
  no-dream toggle; loading state; reduced-motion + keyboard; status in
  words not colour alone; honest "in-browser simulation, toy tasks" label.
- index.html at root redirects/links to web/.

## Integration (coordinator)
Real benchmark vs merged core, screenshots/GIF, full README with honest
numbers incl. losses, exec-bit fix if API push drops it, fresh-clone
tests, CI green, Pages 200.
