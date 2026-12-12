# Dream Consolidation Protocol

```
Independent research specification                          December 2026
Category: Experimental
```

> **This document is RFC-style in layout only. It is not an IETF RFC, is
> not published by the IETF, and has no standing in any standards
> process.** It specifies a small research toy: an agent that, while
> "asleep", replays episodic memory, consolidates it into prototypes,
> prunes redundant episodes under explicit safety invariants, rehearses
> a sample of prototypes, and decays the rest. The point of the
> exercise is to measure — honestly, including losses — whether that
> offline cycle helps retention under distribution shift, compared with
> a purely episodic memory of the same capacity.

The key words **MUST**, **MUST NOT**, **SHOULD**, and **MAY** in this
document are to be interpreted as in RFC 2119, borrowed for precision.
`CONTRACT.md` in this repository is the binding interface contract
between implementation slices; where this specification and the
contract disagree, the contract wins and this document is wrong.

## Abstract

An agent stores episodes `(context, action, reward, tick, salience)`.
A dream cycle replays episodes in priority order, folds each episode
exactly once into a per-`(context, action)` prototype (a running mean
with a count), prunes a bounded fraction of folded, redundant episodes
subject to safety invariants that protect salient and sole-evidence
episodes, rehearses a seeded sample of prototypes (refreshing their
recency and strength without changing their value or count — no
fabricated evidence), and decays the values of non-rehearsed
prototypes toward zero. A benchmark compares no-dream, dream, and
dream-without-rehearsal modes on identical seeded task streams across
a distribution shift, reporting accuracy, forgetting, and stored
items. Numbers are only ever produced by running the benchmark
against the real core; if the core is absent, the benchmark refuses
(exit code 2) rather than inventing results.

## 1. Terminology

- **Episode** — one observed transition: `context` and `action`
  (non-empty strings), `reward` (finite float), `tick` (non-negative
  int, caller-supplied logical time), `salience` in `[0.0, 1.0]`
  (default `0.5`). Episodes are immutable once created.
- **Prototype** — the consolidated aggregate for one
  `(context, action)` pair: `value` (running mean of folded rewards),
  `count` (number of episodes folded into it), `last_tick` (most
  recent tick at which it was folded into or rehearsed), and
  `strength` (default `1.0`, raised by rehearsal, capped at `1.5`).
- **Memory** — a bounded list of episodes plus a dict of prototypes.
  `stored_items() = len(episodes) + len(prototypes)` is the memory
  footprint metric used throughout.
- **Dream cycle** — one call to `Consolidator.dream(memory, tick)`,
  performing replay, consolidation, pruning, rehearsal, and decay in
  that order, and returning a `DreamReport`.
- **Protected episode** — an episode that pruning must never remove:
  salience `>= 0.9`, or the sole remaining episode for its
  `(context, action)` pair, or not yet folded into a prototype.
- **Rehearsal** — seeded sampling of prototypes during a dream cycle
  that refreshes recency/strength only. Rehearsal is not evidence.
- **Forgetting** — in the benchmark, `phase1_accuracy -
  retention_accuracy`: how much accuracy on the first context set is
  lost after training on a second, disjoint set.

## 2. Memory model

`Memory(capacity=400)` holds episodes in arrival order and prototypes
keyed by `(context, action)`.

- `add(episode)` appends. If the episode list then exceeds
  `capacity`, the oldest non-protected episode (salience `< 0.9`) is
  evicted; if every episode is protected, the oldest episode is
  evicted. Capacity eviction is a storage-pressure mechanism and is
  deliberately weaker than dream pruning (Section 4.3): under enough
  pressure, even salient episodes can be evicted, because the
  alternative is unbounded growth. Implementations MUST evict at most
  one episode per `add` beyond capacity and MUST NOT evict a prototype
  to satisfy episode capacity; prototypes are the compressed record
  and are bounded by the number of distinct `(context, action)` pairs.
- `value(context, action)` returns the prototype value if a prototype
  exists, else the mean reward of matching episodes, else `None`.
  Prototype-first lookup is what lets consolidated knowledge survive
  episode eviction and pruning.
- `best_action(context, actions)` returns the action with the highest
  `value()`, ties broken by the order of `actions`, or `None` if no
  action has a known value. `None` means "unknown", and callers MUST
  NOT silently treat it as a guess; the benchmark counts it as
  incorrect, and the agent explores.

Contexts and actions are exact strings. There is no generalisation:
knowledge about `"kitchen"` says nothing about `"Kitchen"` or
`"pantry"`. See Section 8.

## 3. Agent

`Agent(memory, epsilon=0.1, seed=0, dreaming=True, consolidator=None)`
acts epsilon-greedy over `memory.best_action`: with probability
`epsilon`, or when nothing is known, it explores uniformly at random
(seeded RNG); otherwise it takes the best known action. `learn`
stores an episode. `sleep(tick)` runs one dream cycle and returns its
`DreamReport`, or returns `None` without touching memory when
`dreaming` is false — that `None` path is the benchmark's no-dream
control, so it MUST be a genuine no-op, not a cheaper dream.

## 4. The dream cycle

`Consolidator(seed=0, max_prune_fraction=0.5, rehearsal_count=24,
decay_half_life=400.0).dream(memory, tick)` performs five phases in
order and returns a frozen `DreamReport(replayed, consolidated,
pruned, rehearsed, protected, before_items, after_items)`, where
`before_items`/`after_items` are `memory.stored_items()` at cycle
start/end. Given the same seed and identical memory state, a dream
cycle MUST be deterministic.

### 4.1 Replay

Every episode present at cycle start is replayed
(`replayed = len(episodes)` at start), ordered by descending
priority:

```
surprise = min(2.0, |reward - (prototype_value or 0.0)|)
priority = salience + surprise
```

`prototype_value` is the value of the episode's `(context, action)`
prototype **as it stood at cycle start**, before this cycle's
consolidation, so priority does not depend on fold order within the
cycle. Ties MUST be broken deterministically (stable order by
original position in the episode list). Replay itself changes
nothing; it defines the order in which consolidation folds episodes
and the order in which pruning considers candidates (lowest priority
first). Salient and surprising episodes are therefore consolidated
first and pruned last.

### 4.2 Consolidation

Each episode is folded into its `(context, action)` prototype as a
running mean weighted by count:

```
value' = (value * count + reward) / (count + 1)
count' = count + 1
```

A prototype created during the cycle starts from the first folded
episode (`value = reward`, `count = 1`, `strength = 1.0`,
`last_tick = episode.tick`). Folding an existing prototype sets
`last_tick = max(last_tick, episode.tick)`. `consolidated` is the
number of distinct prototypes touched this cycle.

**No double-counting.** Each episode MUST be folded at most once,
ever, across all dream cycles. The implementation tracks folded
episodes by identity (e.g. a `folded_ids` set on `Memory`); a second
dream over the same episodes MUST leave every prototype's `value` and
`count` unchanged by consolidation. Without this invariant, repeated
dreaming would manufacture confidence from the same evidence — the
exact failure rehearsal is also forbidden from causing (Section 4.4).

### 4.3 Pruning and its safety invariants

After consolidation, folded episodes that are now redundant MAY be
removed, subject to all of the following. These are invariants, not
heuristics; an implementation that violates one is incorrect even if
its benchmark numbers look better.

1. **Salient episodes are never pruned.** An episode with
   `salience >= 0.9` MUST NOT be pruned, however redundant.
2. **Sole evidence is never pruned.** The only episode for its
   `(context, action)` pair MUST NOT be pruned. (Its prototype holds
   the mean, but the raw observation is the last witness; pruning it
   would make the prototype unfalsifiable.) This check applies at
   prune time as candidates are removed: pruning MUST NOT reduce any
   pair from one episode to zero.
3. **Unfolded episodes are never pruned.** An episode that has not
   yet been folded into a prototype MUST NOT be pruned; pruning only
   removes evidence that consolidation has already absorbed.
4. **Bounded rate.** At most `max_prune_fraction` of the episodes
   present at cycle start may be pruned in one cycle
   (`floor(max_prune_fraction * episodes_at_start)`), lowest priority
   first, so a single dream can never gut memory.
5. **Prototypes are never pruned** by a dream cycle. They only decay
   (Section 4.5).

`pruned` is the number removed. `protected` is the number of episodes
**kept after pruning** that are protected by rule 1 or rule 2 —
salience `>= 0.9`, or sole remaining episode for their pair. (Rule 3
episodes are not counted in `protected`: after a full consolidation
phase every episode present at cycle start has been folded, so rule 3
normally protects nothing; it exists for partial or interrupted
cycles and future variants.)

Pruning is irreversible. There is no undo log, no tombstone, and no
way to recover a pruned episode's exact reward beyond the prototype
mean it contributed to. That is the honest cost of the memory saving,
and the benchmark's `stored_items` metric exists to price it.

### 4.4 Rehearsal: no fabricated evidence

The consolidator samples `rehearsal_count` prototypes (fewer if fewer
exist; zero if none) using its seeded RNG, weighted by
`strength * count`, with replacement. Each rehearsal of a prototype:

- MUST set `last_tick = tick` (the dream tick);
- MUST set `strength = min(1.5, strength + 0.1)` (repeated rehearsal
  in one cycle stacks, subject to the cap);
- MUST NOT change `value`;
- MUST NOT change `count`;
- MUST NOT create episodes or prototypes.

`rehearsed` is the number of rehearsals performed (with replacement,
so it may exceed the number of distinct prototypes rehearsed).

This is the central honesty rule of the design: **rehearsal refreshes
access to evidence; it is not new evidence.** A system that let
rehearsal raise `count` or move `value` toward its own predictions
would be training on its own output and reporting the resulting
confidence as learning. The only effects rehearsal is allowed are
recency (which exempts the prototype from this cycle's decay and
delays future decay) and strength (which biases future rehearsal
sampling). Note the feedback loop this creates — strong, frequent
prototypes are rehearsed more and decay less — and see Section 8.

Setting `rehearsal_count=0` disables rehearsal entirely; the
benchmark uses this as an ablation (`dream_no_rehearse`) so any
benefit of rehearsal is measured, not assumed.

### 4.5 Decay and forgetting

Prototypes not rehearsed this cycle decay in value toward zero:

```
value *= 0.5 ** (elapsed / decay_half_life)
```

where `elapsed` is the decay interval for that prototype. To avoid
double-decaying the same span of time across cycles, the
consolidator remembers the previous dream tick, and `elapsed` is only
the increment since then, further capped so a prototype is never
decayed for time before it last existed as evidence:

```
elapsed = max(0, tick - max(previous_dream_tick, prototype.last_tick))
```

On the first dream cycle there is no previous tick, so `elapsed`
is `max(0, tick - prototype.last_tick)`. Prototypes consolidated or
rehearsed this cycle are exempt from decay in that cycle (their
`last_tick` is the dream tick), so a freshly consolidated prototype's
value is exactly its running mean. Decay MUST NOT change
`count`, `strength`, or `last_tick` (changing `last_tick` would
rewrite the prototype's history to look recently used). Rehearsed
prototypes are exempt from decay in the cycle that rehearsed them.

Decay toward zero encodes an assumption: **zero is the neutral
reward**. Where rewards are all positive, decay systematically
undervalues old knowledge; where the best action's reward is negative
(the least-bad option), decay makes old prototypes look *better* than
they are and can flip an argmax toward a stale, decayed action.
`decay_half_life` is in ticks, and ticks are caller-supplied, so the
same consolidator forgets at wildly different wall-clock rates
depending on how the caller counts time. All three are real limits,
recorded in Section 8 rather than designed away.

Forgetting in this system is therefore three distinct mechanisms,
which reports SHOULD NOT conflate: capacity eviction of episodes
(Section 2), deliberate pruning of redundant folded episodes
(Section 4.3), and value decay of unrehearsed prototypes
(Section 4.5). Only the third changes what the agent believes without
removing any record.

## 5. Determinism

All randomness flows from explicit seeds: the agent's exploration RNG
and the consolidator's rehearsal RNG. Identical seeds and identical
input streams MUST produce identical memory states, reports, and
benchmark results. Nothing in the core reads the wall clock, the
network, or the filesystem. Ticks are supplied by the caller.

## 6. Benchmark protocol

`bench/benchmark.py` is a deterministic, seeded, toy contextual
bandit. It exists to test one claim — *dreaming improves retention
after distribution shift, at a bounded memory cost* — and to be able
to return the answer "no".

- **Task.** Eight contexts in set A (`a0`–`a7`) and eight disjoint
  contexts in set B (`b0`–`b7`); four actions. Each context has one
  best action, drawn from the seed. Reward is `1.0 + noise` for the
  best action and `0.0 + noise` otherwise, with `noise` uniform in
  `[-0.05, 0.05]`, pre-generated per step.
- **Streams.** Each phase is 5 blocks of 64 steps. Within a block,
  every context of the phase appears exactly 8 times, in seeded
  shuffled order. The context sequence and the per-step noise are
  generated once per seed and are **identical across modes** (common
  random numbers); the agent and consolidator seeds are also identical
  across modes. Modes therefore differ only in what happens during
  sleep, not in what they are shown. (Rewards still differ across
  modes when actions differ — that is the treatment effect, not a
  confound.)
- **Modes.** `no_dream` (episodic memory only, `dreaming=False`),
  `dream` (full cycle, `rehearsal_count=24`), and
  `dream_no_rehearse` (ablation, `rehearsal_count=0`). All modes use
  the same episode capacity (160), deliberately smaller than the
  320 episodes per phase, so retention actually depends on
  consolidation rather than on keeping everything.
- **Schedule.** The agent acts epsilon-greedy (`epsilon=0.25`; the agent has no
  optimism bonus for untried actions, so exploration must be
  generous enough to discover each context's best action),
  learns from each step's reward at tick = global step index, and
  sleeps after every block, including the last block of each phase.
  Phase 1 trains on A; phase 2 trains on the new contexts B
  (distribution shift); then A is re-tested (retention) and B is
  tested.
- **Evaluation** is greedy and RNG-free: for each context,
  `memory.best_action(context, actions)` is compared with the true
  best action; `None` (unknown) counts as incorrect. Accuracy is the
  fraction of the set's contexts answered correctly — a whole-set
  measurement, not a sample.
- **Metrics per mode**, averaged over 5 seeds (per-seed values are
  also recorded): `phase1_accuracy`, `phase2_accuracy` (on B, after
  phase 2), `retention_accuracy` (on A, after phase 2),
  `forgetting = phase1_accuracy - retention_accuracy`,
  `stored_items`, `episodes`, `prototypes` (at end of phase 2),
  `stored_items_phase1`, and dream-report totals (`cycles`,
  `replayed`, `consolidated`, `pruned`, `rehearsed`, `protected`).
- **Output.** The benchmark prints a table and writes
  `bench/results.json` containing the parameters, seeds, per-seed
  runs, and aggregates. Results MUST only be generated by running the
  benchmark against the real `dreaming/` core. If the core is absent
  or incomplete, the benchmark MUST exit with code 2 and a clear
  message, and MUST NOT write or fabricate `results.json`. Hand-edited
  or copied numbers are a protocol violation, however plausible.

### 6.1 What the benchmark cannot show

It is a toy: 16 contexts, 4 actions, stationary best actions within a
phase, near-noiseless rewards, exact-string contexts, and a capacity
chosen so the mechanism under test matters. A win here shows the
mechanism can work under friendly conditions; it is not evidence
about neural networks, real robots, or human sleep. A loss here is
more informative than a win, and MUST be reported with the same
prominence.

## 7. Command-line interface

`bin/consolidate` is the executable entry point:

```
bin/consolidate demo    # small scripted wake/dream/wake run
bin/consolidate bench   # run bench/benchmark.py, write bench/results.json
```

Exit codes: `0` success; `2` the `dreaming/` core is absent or
incomplete, so the requested run cannot honestly happen; `1` usage
error or any other failure. The demo prints a wake summary (what the
agent believes after learning), the dream report, and a second wake
summary (beliefs and stored items after dreaming), using a fixed
scripted task and seed.

## 8. Honest limits

- **No generalisation.** Contexts and actions are exact strings.
  Nothing transfers between similar contexts, so "consolidation" here
  is bookkeeping, not abstraction. A prototype is a mean, not a
  concept.
- **Means hide variance and change.** A prototype conflates "always
  0.5" with "half 1.0, half 0.0", and a long count makes the running
  mean slow to track a context whose best action changes. Decay
  shrinks value but not count, so stale confidence persists in the
  count even as the value fades.
- **Zero is assumed neutral** (Section 4.5). With all-positive or
  all-negative rewards, decay biases argmax decisions, potentially
  toward stale actions.
- **Rehearsal has a rich-get-richer bias.** Sampling weighted by
  `strength * count` rehearses frequent, already-strong prototypes
  most; rare contexts — often the ones most at risk of forgetting —
  are rehearsed least and decay fastest. The ablation mode exists
  because rehearsal might plausibly hurt.
- **Salience is caller-supplied and unvalidated.** The safety
  invariants protect whatever the caller marked salient, including
  mistakes and manipulation. A caller that marks everything `>= 0.9`
  disables pruning and, under capacity pressure, forces eviction of
  salient episodes anyway (Section 2).
- **Pruning is irreversible and prototype-only memory is
  unfalsifiable** beyond the sole-evidence rule. Once episodes are
  pruned, no audit can reconstruct what was observed.
- **Privacy.** Episodes are retained verbatim until pruned or evicted,
  and prototypes retain aggregate rewards indefinitely. This design
  has no deletion, redaction, or differential-privacy story; do not
  store sensitive episodes in it.
- **Ticks are logical.** Decay and recency mean whatever the caller's
  tick counter means. Two callers with different tick rates get
  different forgetting from the same parameters.
- **The sleep metaphor is a metaphor.** Nothing here models REM,
  synaptic homeostasis, or hippocampal replay in any biological
  sense, and no claim about human or animal sleep follows from any
  result in this repository.

## 9. Security considerations

The core is pure computation over caller-supplied strings and floats:
no I/O, no network, no credentials, no code execution. The benchmark
and CLI write only `bench/results.json` (benchmark) and stdout.
Unbounded distinct contexts or actions grow the prototype dict without
bound — callers accepting untrusted context strings SHOULD bound the
vocabulary. Reward and salience validation (finite reward, salience in
range, non-empty names, non-negative tick) is part of the `Episode`
contract and MUST NOT be bypassed by constructing episodes through
side channels.

## 10. Open questions

- Should strength decay alongside value, so rehearsal bias fades?
- Should pruning keep a bounded audit sample of pruned episodes?
- Does rehearsal help at all once decay is tuned, or is the ablation
  the better design? The benchmark is built to answer this; the
  answer belongs in the README with the real numbers, whichever way
  it falls.
