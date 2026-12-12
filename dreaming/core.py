"""Dream Consolidation core.

Offline ("sleep") memory consolidation for a toy contextual-bandit agent:

* wake: episodes accumulate in a capacity-bounded :class:`Memory`;
* sleep: :class:`Consolidator` replays episodes by priority, folds them
  into per-(context, action) :class:`Prototype` running means, prunes
  redundant folded episodes under explicit safety rules, rehearses a
  weighted sample of prototypes (refreshing them without fabricating
  evidence), and decays the value of prototypes that were neither
  consolidated nor rehearsed this cycle.

Python standard library only. Deterministic given the same seed and the
same memory state: every ordering below is fully specified (priority,
then original episode order; prototypes sampled in sorted key order).

Exact rules where CONTRACT.md left a choice (Slice B's SPEC.md should
mirror these):

* ``protected`` in :class:`DreamReport` counts episodes still stored
  after pruning that have ``salience >= 0.9`` or are the sole remaining
  episode for their (context, action). Such episodes are never pruned.
* Pruning never removes the last remaining episode of a
  (context, action) key, even when several episodes of that key are
  candidates in the same cycle: candidates are considered lowest
  priority first and a key's remaining count is decremented as
  episodes are selected, so selection stops at one survivor per key.
* The prune cap is ``floor(max_prune_fraction * episodes_at_cycle_start)``.
* Folding is tracked per episode occurrence (``Memory.folded_ids`` plus
  an occurrence count), so an episode folded in an earlier cycle is
  never folded again: prototype ``count``/``value`` never double-count
  across dream cycles, even if the same object was added twice.
* A prototype touched by consolidation or rehearsal gets
  ``last_tick = dream tick`` (last consolidation/rehearsal tick).
* Decay applies only to prototypes neither consolidated nor rehearsed
  this cycle. On a consolidator's first dream the elapsed time is
  ``tick - prototype.last_tick``; on later dreams it is only the
  increment ``tick - max(previous_dream_tick, prototype.last_tick)``
  (clamped at zero), so repeated dreams telescope instead of
  re-applying the whole age each cycle. One consolidator is assumed
  to serve one memory.
* Rehearsal sampling is weighted by ``strength * count`` with
  replacement; if every weight is zero it falls back to uniform.
  Rehearsal changes only ``last_tick`` and ``strength``
  (``min(1.5, strength + 0.1)`` per rehearsal) -- never ``value`` or
  ``count``, so it fabricates no evidence.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

__all__ = [
    "Episode",
    "Prototype",
    "Memory",
    "DreamReport",
    "Consolidator",
    "Agent",
]

#: Episodes at or above this salience are protected from eviction/pruning.
PROTECTED_SALIENCE = 0.9


def _check_label(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _check_tick(value: object, name: str = "tick") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an int >= 0")
    return value


def _check_finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


@dataclass(frozen=True)
class Episode:
    """One experienced (context, action, reward) at a tick."""

    context: str
    action: str
    reward: float
    tick: int
    salience: float = 0.5

    def __post_init__(self) -> None:
        _check_label(self.context, "context")
        _check_label(self.action, "action")
        object.__setattr__(self, "reward", _check_finite(self.reward, "reward"))
        _check_tick(self.tick)
        salience = _check_finite(self.salience, "salience")
        if not 0.0 <= salience <= 1.0:
            raise ValueError("salience must satisfy 0.0 <= salience <= 1.0")
        object.__setattr__(self, "salience", salience)

    @property
    def key(self) -> tuple[str, str]:
        return (self.context, self.action)


@dataclass
class Prototype:
    """Consolidated aggregate for one (context, action).

    ``value`` is the running mean reward over ``count`` folded episodes.
    ``last_tick`` is the tick of the last consolidation or rehearsal.
    """

    context: str
    action: str
    value: float
    count: float
    last_tick: int
    strength: float = 1.0

    def __post_init__(self) -> None:
        _check_label(self.context, "context")
        _check_label(self.action, "action")
        self.value = _check_finite(self.value, "value")
        self.count = _check_finite(self.count, "count")
        if self.count < 0.0:
            raise ValueError("count must be >= 0")
        _check_tick(self.last_tick, "last_tick")
        self.strength = _check_finite(self.strength, "strength")
        if self.strength < 0.0:
            raise ValueError("strength must be >= 0")

    @property
    def key(self) -> tuple[str, str]:
        return (self.context, self.action)


class Memory:
    """Capacity-bounded episodic store plus consolidated prototypes."""

    def __init__(self, capacity: int = 400) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("capacity must be an int > 0")
        self.capacity = capacity
        self.episodes: list[Episode] = []
        self.prototypes: dict[tuple[str, str], Prototype] = {}
        # Identity-based folded tracking. folded_ids is the public set of
        # id(episode) for episodes already folded into a prototype;
        # _folded_counts records how many occurrences of that object were
        # folded (the same object may be added more than once), and
        # _folded_refs keeps folded objects alive so their id cannot be
        # recycled by a different episode while tracking exists.
        self.folded_ids: set[int] = set()
        self._folded_counts: dict[int, int] = {}
        self._folded_refs: dict[int, Episode] = {}

    # -- episodic store -------------------------------------------------

    def add(self, episode: Episode) -> None:
        """Append ``episode``, evicting if over capacity.

        Eviction removes the oldest non-protected episode
        (``salience < 0.9``); if every stored episode is protected it
        removes the oldest episode overall. Note the literal
        consequence: if all earlier episodes are protected and the new
        episode is not, the new episode is the oldest non-protected
        one and is evicted immediately.
        """
        if not isinstance(episode, Episode):
            raise ValueError("episode must be an Episode")
        self.episodes.append(episode)
        while len(self.episodes) > self.capacity:
            index = next(
                (i for i, ep in enumerate(self.episodes)
                 if ep.salience < PROTECTED_SALIENCE),
                0,
            )
            evicted = self.episodes.pop(index)
            self._forget_folded(evicted)

    def stored_items(self) -> int:
        return len(self.episodes) + len(self.prototypes)

    # -- value queries ----------------------------------------------------

    def value(self, context: str, action: str) -> float | None:
        """Prototype value if present, else mean matching episode reward."""
        _check_label(context, "context")
        _check_label(action, "action")
        prototype = self.prototypes.get((context, action))
        if prototype is not None:
            return prototype.value
        rewards = [ep.reward for ep in self.episodes
                   if ep.context == context and ep.action == action]
        if not rewards:
            return None
        return sum(rewards) / len(rewards)

    def best_action(self, context: str, actions) -> str | None:
        """Argmax of :meth:`value`; ties broken by ``actions`` order."""
        _check_label(context, "context")
        best: str | None = None
        best_value: float | None = None
        for action in actions:
            current = self.value(context, action)
            if current is None:
                continue
            if best_value is None or current > best_value:
                best, best_value = action, current
        return best

    # -- folded tracking (used by Consolidator) ---------------------------

    def _mark_folded(self, episode: Episode) -> None:
        ident = id(episode)
        self.folded_ids.add(ident)
        self._folded_counts[ident] = self._folded_counts.get(ident, 0) + 1
        self._folded_refs[ident] = episode

    def _forget_folded(self, episode: Episode) -> None:
        """Drop one folded occurrence (episode pruned/evicted)."""
        ident = id(episode)
        remaining = self._folded_counts.get(ident, 0) - 1
        if remaining > 0:
            self._folded_counts[ident] = remaining
        else:
            self._folded_counts.pop(ident, None)
            self.folded_ids.discard(ident)
            self._folded_refs.pop(ident, None)

    def _folded_flags(self) -> list[bool]:
        """Per-episode folded flag, aligned with ``self.episodes``.

        Occurrences of the same object beyond the folded count are
        reported unfolded.
        """
        seen: dict[int, int] = {}
        flags: list[bool] = []
        for episode in self.episodes:
            ident = id(episode)
            occurrence = seen.get(ident, 0) + 1
            seen[ident] = occurrence
            flags.append(occurrence <= self._folded_counts.get(ident, 0))
        return flags

    def _sync_folded(self) -> None:
        """Forget folded tracking for episodes no longer stored.

        Guards against episodes removed by direct list manipulation;
        the held references make id-recycling confusion impossible.
        """
        present = {id(ep) for ep in self.episodes}
        for ident in list(self.folded_ids):
            if ident not in present:
                self.folded_ids.discard(ident)
                self._folded_counts.pop(ident, None)
                self._folded_refs.pop(ident, None)


@dataclass(frozen=True)
class DreamReport:
    """Counts describing one dream cycle."""

    replayed: int
    consolidated: int
    pruned: int
    rehearsed: int
    protected: int
    before_items: int
    after_items: int

    def __post_init__(self) -> None:
        for name in ("replayed", "consolidated", "pruned", "rehearsed",
                     "protected", "before_items", "after_items"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be an int >= 0")


class Consolidator:
    """Runs dream cycles over one memory (see module docstring)."""

    def __init__(
        self,
        seed: int = 0,
        max_prune_fraction: float = 0.5,
        rehearsal_count: int = 24,
        decay_half_life: float = 400.0,
    ) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an int")
        fraction = _check_finite(max_prune_fraction, "max_prune_fraction")
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("max_prune_fraction must satisfy 0.0 <= f <= 1.0")
        if (isinstance(rehearsal_count, bool)
                or not isinstance(rehearsal_count, int) or rehearsal_count < 0):
            raise ValueError("rehearsal_count must be an int >= 0")
        half_life = _check_finite(decay_half_life, "decay_half_life")
        if half_life <= 0.0:
            raise ValueError("decay_half_life must be > 0")
        self.seed = seed
        self.max_prune_fraction = fraction
        self.rehearsal_count = rehearsal_count
        self.decay_half_life = half_life
        self._rng = random.Random(seed)
        self._last_dream_tick: int | None = None

    # -- priority ---------------------------------------------------------

    @staticmethod
    def _priorities(memory: Memory) -> list[float]:
        """salience + surprise, surprise capped at 2.0.

        Surprise is measured against the prototype value as it stood
        before this cycle's consolidation (0 when no prototype).
        """
        priorities: list[float] = []
        for episode in memory.episodes:
            prototype = memory.prototypes.get(episode.key)
            baseline = prototype.value if prototype is not None else 0.0
            surprise = min(2.0, abs(episode.reward - baseline))
            priorities.append(episode.salience + surprise)
        return priorities

    # -- pruning ------------------------------------------------------------

    def _prune(self, memory: Memory, priorities: list[float],
               start_count: int) -> tuple[int, int]:
        """Prune redundant folded episodes; return (pruned, protected).

        Safety: never prune salience >= 0.9, never prune the sole
        remaining episode for its (context, action), never prune an
        unfolded episode. At most
        ``floor(max_prune_fraction * start_count)`` episodes, lowest
        priority first (ties: oldest first).
        """
        cap = int(self.max_prune_fraction * start_count)
        folded = memory._folded_flags()
        remaining: dict[tuple[str, str], int] = {}
        for episode in memory.episodes:
            remaining[episode.key] = remaining.get(episode.key, 0) + 1

        order = sorted(range(len(memory.episodes)),
                       key=lambda i: (priorities[i], i))
        doomed: set[int] = set()
        for i in order:
            if len(doomed) >= cap:
                break
            episode = memory.episodes[i]
            if episode.salience >= PROTECTED_SALIENCE:
                continue
            if not folded[i]:
                continue
            if remaining[episode.key] <= 1:
                continue
            doomed.add(i)
            remaining[episode.key] -= 1

        if doomed:
            kept: list[Episode] = []
            for i, episode in enumerate(memory.episodes):
                if i in doomed:
                    memory._forget_folded(episode)
                else:
                    kept.append(episode)
            memory.episodes = kept

        protected = sum(
            1 for episode in memory.episodes
            if episode.salience >= PROTECTED_SALIENCE
            or remaining[episode.key] == 1
        )
        return len(doomed), protected

    # -- the dream cycle ----------------------------------------------------

    def dream(self, memory: Memory, tick: int) -> DreamReport:
        if not isinstance(memory, Memory):
            raise ValueError("memory must be a Memory")
        _check_tick(tick)
        before_items = memory.stored_items()
        start_count = len(memory.episodes)
        memory._sync_folded()

        # 1. Replay: every episode, highest priority first.
        priorities = self._priorities(memory)
        replay_order = sorted(range(start_count),
                                key=lambda i: (-priorities[i], i))
        replayed = start_count

        # 2. Consolidate: fold each not-yet-folded episode occurrence
        #    into its prototype running mean, in replay order.
        # Per-occurrence flags: duplicate additions of one object each
        # fold exactly once.
        folded_flags = memory._folded_flags()

        touched: set[tuple[str, str]] = set()
        for i in replay_order:
            if folded_flags[i]:
                continue
            episode = memory.episodes[i]
            prototype = memory.prototypes.get(episode.key)
            if prototype is None:
                prototype = Prototype(
                    context=episode.context,
                    action=episode.action,
                    value=episode.reward,
                    count=1.0,
                    last_tick=tick,
                )
                memory.prototypes[episode.key] = prototype
            else:
                new_count = prototype.count + 1.0
                prototype.value = (
                    prototype.value * prototype.count + episode.reward
                ) / new_count
                prototype.count = new_count
                prototype.last_tick = max(prototype.last_tick, tick)
            memory._mark_folded(episode)
            touched.add(episode.key)
        consolidated = len(touched)

        # 3. Prune redundant folded episodes under the safety rules.
        pruned, protected = self._prune(memory, priorities, start_count)

        # 4. Rehearse a weighted sample of prototypes. Refresh only;
        #    value and count are untouched (no fabricated evidence).
        rehearsed_keys: set[tuple[str, str]] = set()
        rehearsed = 0
        if self.rehearsal_count > 0 and memory.prototypes:
            keys = sorted(memory.prototypes)
            weights = [memory.prototypes[k].strength
                       * memory.prototypes[k].count for k in keys]
            if sum(weights) <= 0.0:
                weights = [1.0] * len(keys)
            for key in self._rng.choices(keys, weights=weights,
                                         k=self.rehearsal_count):
                prototype = memory.prototypes[key]
                prototype.last_tick = tick
                prototype.strength = min(1.5, prototype.strength + 0.1)
                rehearsed_keys.add(key)
                rehearsed += 1

        # 5. Decay prototypes neither consolidated nor rehearsed.
        for key, prototype in memory.prototypes.items():
            if key in touched or key in rehearsed_keys:
                continue
            if self._last_dream_tick is None:
                elapsed = tick - prototype.last_tick
            else:
                elapsed = tick - max(self._last_dream_tick,
                                     prototype.last_tick)
            if elapsed > 0:
                prototype.value *= 0.5 ** (elapsed / self.decay_half_life)

        if self._last_dream_tick is None:
            self._last_dream_tick = tick
        else:
            self._last_dream_tick = max(self._last_dream_tick, tick)

        return DreamReport(
            replayed=replayed,
            consolidated=consolidated,
            pruned=pruned,
            rehearsed=rehearsed,
            protected=protected,
            before_items=before_items,
            after_items=memory.stored_items(),
        )


class Agent:
    """Epsilon-greedy agent over a :class:`Memory`, optionally dreaming."""

    def __init__(
        self,
        memory: Memory,
        epsilon: float = 0.1,
        seed: int = 0,
        dreaming: bool = True,
        consolidator: Consolidator | None = None,
    ) -> None:
        if not isinstance(memory, Memory):
            raise ValueError("memory must be a Memory")
        eps = _check_finite(epsilon, "epsilon")
        if not 0.0 <= eps <= 1.0:
            raise ValueError("epsilon must satisfy 0.0 <= epsilon <= 1.0")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an int")
        if consolidator is not None and not isinstance(consolidator, Consolidator):
            raise ValueError("consolidator must be a Consolidator or None")
        self.memory = memory
        self.epsilon = eps
        self.seed = seed
        self.dreaming = bool(dreaming)
        # Default consolidator shares the agent seed (its own RNG stream,
        # independent of the agent's exploration RNG).
        self.consolidator = consolidator if consolidator is not None \
            else Consolidator(seed=seed)
        self._rng = random.Random(seed)

    def act(self, context: str, actions) -> str:
        """Epsilon-greedy action; explores uniformly when exploring or
        when nothing is known about ``context``."""
        _check_label(context, "context")
        actions = list(actions)
        if not actions:
            raise ValueError("actions must be non-empty")
        for action in actions:
            _check_label(action, "action")
        # Pure greedy (epsilon == 0) draws no randomness.
        if self.epsilon > 0.0 and self._rng.random() < self.epsilon:
            return self._rng.choice(actions)
        best = self.memory.best_action(context, actions)
        if best is None:
            return self._rng.choice(actions)
        return best

    def learn(self, episode: Episode) -> None:
        self.memory.add(episode)

    def sleep(self, tick: int) -> DreamReport | None:
        """Dream one cycle, or ``None`` (touching nothing) if this
        agent does not dream."""
        if not self.dreaming:
            return None
        return self.consolidator.dream(self.memory, tick)
