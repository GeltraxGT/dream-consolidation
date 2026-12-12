# Dream Consolidation

Systems that dream offline: during idle, replay experience, consolidate
episodic memory into prototypes, prune redundant episodes safely, and
rehearse what matters. Wake smarter — or measure honestly that it does not.

**Live demo:** https://geltraxgt.github.io/dream-consolidation/
**Spec:** [SPEC.md](SPEC.md) · **Contract:** [CONTRACT.md](CONTRACT.md)

![Demo after wake re-test](docs/screenshots/dreamed.png)
![Dream cycle](docs/screenshots/dream.gif)

## How it works

- **Wake:** the agent acts epsilon-greedily and records episodes
  `(context, action, reward, tick, salience)` in a capacity-bounded memory.
- **Dream** (`Consolidator.dream`), five phases:
  1. **Replay** episodes ordered by priority = salience + surprise.
  2. **Consolidate** each episode into a per-(context, action) prototype
     running mean — tracked per occurrence, so cycles never double-count.
  3. **Prune** folded, redundant episodes, lowest priority first, at most
     half per cycle. Safety invariants: never prune high-salience
     (≥ 0.9) episodes, never prune the sole evidence for a key, never
     prune unfolded episodes. Prototypes are never pruned.
  4. **Rehearse** a weighted sample of prototypes: refreshes recency and
     strength only. Rehearsal never changes value or count — it creates
     no fabricated evidence.
  5. **Decay** non-rehearsed, non-consolidated prototype values toward
     zero with a configurable half-life.
- **Wake again:** beliefs come from prototypes first, episode means second.

## Benchmark (real run, `bench/results.json`)

Toy contextual bandit, Python stdlib: 8 contexts (set A) then 8 new
contexts (set B), 4 actions, 5 blocks × 64 episodes per phase, memory
capacity 160 (half of one phase's episodes, so retention must be earned),
identical streams/seeds across modes, greedy evaluation, means over
5 seeds. Reproduce: `python3 bench/benchmark.py`.

| mode | phase 1 | phase 2 | retention (A) | forgetting | stored items |
|---|---:|---:|---:|---:|---:|
| no_dream | 0.900 | 0.925 | 0.000 | 0.900 | 160.0 |
| **dream** | 0.900 | 0.925 | **0.900** | **0.000** | **122.6** |
| dream_no_rehearse | 0.900 | 0.925 | 0.900 | 0.000 | 122.6 |

Honest reading:

- Dreaming does **not** improve learning: phase 1 and phase 2 accuracy are
  identical across modes. The win is retention under capacity pressure —
  prototypes survive the eviction that erases raw episodes — at a smaller
  stored footprint (122.6 vs 160 items; 576 episodes pruned over 10 cycles).
- **Rehearsal shows no measurable benefit** in this benchmark: the
  no-rehearse ablation is identical on every metric. At a 400-tick decay
  half-life over this horizon, decay barely bites, so rehearsal has
  nothing to protect against. It is kept, specified, and unproven here.
- Retention 0.000 for no-dream is partly by construction: capacity 160
  against 320 phase-2 episodes guarantees set-A episodes are evicted.
  The comparison shows consolidation is *a* way to survive that bound,
  not that episodic memory always forgets everything.
- The demo page's smaller run shows the opposite size trade (dream stores
  70 vs 60 items) because its capacity binds differently — both numbers
  are computed live, neither is scripted.

## Quickstart

```bash
./bin/consolidate demo    # wake -> dream -> wake, scripted episodes
./bin/consolidate bench   # full benchmark, writes bench/results.json
python3 -m unittest discover -s tests
```

Exit codes: 0 ok, 2 core absent (benchmark/demo refuse rather than
fabricate), 1 usage/IO error.

## Honest limits

Toy tabular tasks: no generalisation across contexts, prototype means hide
variance, decay toward zero assumes zero is the neutral reward, rehearsal
is rich-get-richer, pruning is irreversible, and salience is caller-supplied.
This is a research example of the consolidation mechanism, not evidence
about neural systems or production agents. See SPEC.md §8.

## Future work

Longer horizons where decay bites (does rehearsal earn its keep?),
variance-aware prototypes, learned salience, cross-context generalisation,
second implementation against SPEC.md.

MIT licensed.
