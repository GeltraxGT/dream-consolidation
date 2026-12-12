"""Tests for Slice B: bench/benchmark.py helpers, CLI exit codes.

These tests must pass WITHOUT the dreaming/ core present (Slice A may
not be merged yet), and must keep passing after it lands. So:

- pure helpers are tested directly (they never import the core);
- the core-absent path (exit 2, no results file) is tested by
  monkeypatching load_core, plus a real subprocess check that only
  runs when the core really is absent;
- no test asserts bench/results.json exists or contains any number:
  results are only ever produced by a real run against the core.
"""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_benchmark():
    path = REPO_ROOT / "bench" / "benchmark.py"
    spec = importlib.util.spec_from_file_location("dream_benchmark", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load_benchmark()


def core_present():
    """True if a dreaming package exists in this repo checkout."""
    return (REPO_ROOT / "dreaming" / "__init__.py").is_file()


class TestPureHelpers(unittest.TestCase):
    def test_tasks_deterministic_and_valid(self):
        self.assertEqual(bench.make_tasks(3), bench.make_tasks(3))
        tasks = bench.make_tasks(3)
        self.assertEqual(set(tasks), set(bench.CONTEXTS_A + bench.CONTEXTS_B))
        for best in tasks.values():
            self.assertIn(best, bench.ACTIONS)

    def test_context_sets_disjoint(self):
        self.assertFalse(set(bench.CONTEXTS_A) & set(bench.CONTEXTS_B))

    def test_stream_deterministic_identical_across_calls(self):
        # Identical streams per mode is the common-random-numbers rule:
        # regenerating a stream for another mode must give the same one.
        first = bench.make_phase_stream(2, bench.CONTEXTS_A, phase=0)
        second = bench.make_phase_stream(2, bench.CONTEXTS_A, phase=0)
        self.assertEqual(first, second)

    def test_stream_differs_by_seed_and_phase(self):
        base = bench.make_phase_stream(2, bench.CONTEXTS_A, phase=0)
        self.assertNotEqual(
            base, bench.make_phase_stream(3, bench.CONTEXTS_A, phase=0))
        self.assertNotEqual(
            base, bench.make_phase_stream(2, bench.CONTEXTS_B, phase=1))

    def test_stream_shape_balance_and_noise_bounds(self):
        blocks = bench.make_phase_stream(0, bench.CONTEXTS_A, phase=0)
        self.assertEqual(len(blocks), bench.BLOCKS_PER_PHASE)
        for block in blocks:
            self.assertEqual(len(block), bench.BLOCK_SIZE)
            counts = Counter(ctx for ctx, _ in block)
            self.assertEqual(set(counts), set(bench.CONTEXTS_A))
            self.assertTrue(
                all(n == bench.BLOCK_SIZE // len(bench.CONTEXTS_A)
                    for n in counts.values()))
            for _, noise in block:
                self.assertGreaterEqual(noise, -bench.NOISE)
                self.assertLessEqual(noise, bench.NOISE)

    def test_reward_for(self):
        self.assertAlmostEqual(bench.reward_for("north", "north", 0.03), 1.03)
        self.assertAlmostEqual(bench.reward_for("north", "east", -0.02), -0.02)

    def test_accuracy_counts_unknown_as_incorrect(self):
        tasks = {"a0": "north", "a1": "east", "a2": "south", "a3": "west"}
        best = {"a0": "north", "a1": "west", "a2": None}  # a3 missing
        self.assertEqual(
            bench.accuracy(best, tasks, ("a0", "a1", "a2", "a3")), 0.25)
        with self.assertRaises(ValueError):
            bench.accuracy(best, tasks, ())

    def test_forgetting_and_aggregate(self):
        self.assertAlmostEqual(bench.forgetting(0.9, 0.6), 0.3)
        self.assertAlmostEqual(bench.forgetting(0.5, 0.75), -0.25)
        agg = bench.aggregate_runs(
            [{"x": 1.0, "y": 2}, {"x": 3.0, "y": 4}])  # unit fixture only
        self.assertEqual(agg, {"x": 2.0, "y": 3.0})
        with self.assertRaises(ValueError):
            bench.aggregate_runs([])

    def test_modes_cover_contract(self):
        self.assertEqual(set(bench.MODES),
                         {"no_dream", "dream", "dream_no_rehearse"})
        self.assertIsNone(bench.MODES["no_dream"])
        self.assertGreater(bench.MODES["dream"], 0)
        self.assertEqual(bench.MODES["dream_no_rehearse"], 0)

    def test_parameters_recorded(self):
        params = bench.parameters()
        self.assertEqual(params["capacity"], bench.CAPACITY)
        self.assertLess(bench.CAPACITY,
                        bench.BLOCKS_PER_PHASE * bench.BLOCK_SIZE)


class TestCoreAbsentPath(unittest.TestCase):
    def test_main_exit2_and_writes_nothing_when_core_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "results.json"
            with mock.patch.object(
                    bench, "load_core",
                    side_effect=bench.CoreMissing("core absent (test)")):
                code = bench.main(["--output", str(output)])
            self.assertEqual(code, 2)
            self.assertFalse(output.exists(),
                             "benchmark must not fabricate results.json")

    def test_run_benchmark_raises_core_missing(self):
        with mock.patch.object(
                bench, "load_core",
                side_effect=bench.CoreMissing("core absent (test)")):
            with self.assertRaises(bench.CoreMissing):
                bench.run_benchmark(seeds=(0,))

    def test_usage_error_exits_1_not_2(self):
        # Exit 2 is reserved for "core absent"; argparse must not use it.
        with self.assertRaises(SystemExit) as ctx:
            bench.main(["--no-such-flag"])
        self.assertEqual(ctx.exception.code, 1)

    @unittest.skipIf(core_present(), "core present: exit-2 path n/a")
    def test_real_subprocess_exit2_without_core(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "results.json"
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "bench" / "benchmark.py"),
                 "--output", str(output)],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertIn("dreaming", proc.stderr)
            self.assertFalse(output.exists())


class TestCli(unittest.TestCase):
    def run_cli(self, *args):
        # Invoke via the interpreter, not the exec bit: API pushes can
        # drop the bit (coordinator fixes it at integration), and CI
        # must stay green either way.
        return subprocess.run(
            [sys.executable, str(REPO_ROOT / "bin" / "consolidate"), *args],
            capture_output=True, text=True, timeout=60)

    def test_no_args_and_unknown_command_exit_1(self):
        self.assertEqual(self.run_cli().returncode, 1)
        self.assertEqual(self.run_cli("frobnicate").returncode, 1)
        self.assertEqual(self.run_cli("demo", "extra").returncode, 1)

    def test_help_exit_0(self):
        proc = self.run_cli("--help")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("demo", proc.stdout)
        self.assertIn("bench", proc.stdout)

    @unittest.skipIf(core_present(), "core present: demo/bench should run")
    def test_demo_and_bench_exit_2_without_core(self):
        for command in ("demo", "bench"):
            proc = self.run_cli(command)
            self.assertEqual(proc.returncode, 2,
                             f"{command}: {proc.stdout} {proc.stderr}")
            self.assertIn("dreaming", proc.stderr)
        self.assertFalse(
            (REPO_ROOT / "bench" / "results.json").exists()
            and not core_present(),
            "results.json must not exist without a real core run")


if __name__ == "__main__":
    unittest.main()
