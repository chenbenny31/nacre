"""Plan Linux/NVIDIA cap comparisons or review paired maintainer measurements.

python -m scripts.profile_sweep --simulate 16/64
python -m scripts.profile_sweep --simulate 16/64 --toml > candidates.toml
python -m scripts.profile_sweep --review trials.json

The review input is a list of trials. Each has the same hardware/build/workload
key, a round number, vram_gib, ram_gib and two Measurement summaries (warm and
sustained) from the same placement. No inference or catalog writes here.
"""

import argparse
import json
from dataclasses import dataclass
from itertools import pairwise, product
from pathlib import Path
from statistics import median
from typing import NamedTuple

from nacre import machine, planning, tuning
from nacre.planning import GIB


class Budget(NamedTuple):
    vram_gib: int
    ram_gib: int

    def __str__(self):
        return f"{self.vram_gib}/{self.ram_gib}"


def _steps(anchors, step):
    # Keep the policy defaults even when they fall between regular steps.
    values = {value // GIB for value in anchors}
    values.discard(0)
    if not values:
        raise ValueError("No whole GiB available for this sweep.")
    return sorted(values.union(range(min(values), max(values), step)))


@dataclass(frozen=True)
class Sweep:
    policy: planning.Policy
    vram_step_gib: int
    ram_step_gib: int
    ram_refine_gib: int
    min_rounds: int
    min_latency_drop: float
    max_latency_rise: float

    def __post_init__(self):
        for number in (self.vram_step_gib, self.ram_step_gib, self.ram_refine_gib, self.min_rounds):
            if type(number) is not int or number < 1:
                raise ValueError("Sweep steps and rounds must be positive integers.")
        if self.ram_refine_gib >= self.ram_step_gib or self.min_rounds < 2:
            raise ValueError("Use a smaller refinement step and at least two rounds.")
        if (type(self.min_latency_drop) is not float or not 0 < self.min_latency_drop < 1
                or type(self.max_latency_rise) not in (float, int) or not 0 <= self.max_latency_rise < 1):
            raise ValueError("Expected fractional latency thresholds.")

    def _axes(self, capacity):
        inventory = machine.simulate(capacity)
        if inventory.system != "Linux" or len(inventory.gpus) != 1:
            raise ValueError("Specify one Linux NVIDIA GPU and system RAM in GiB.")
        tiers = planning.budgets(inventory, {}, self.policy.profiles,
                                 self.policy.max_reserve_fraction).values()
        vram = _steps((t["gpus"][0]["budget_bytes"] for t in tiers), self.vram_step_gib)
        ram = _steps((t["host"]["budget_bytes"] for t in tiers), self.ram_step_gib)
        return vram, ram

    def grid(self, capacity):
        return [Budget(v, r) for v, r in product(*self._axes(capacity))]

    def export_toml(self, capacity):
        """Write concrete inputs for the maintainer, without claiming measured results."""
        budgets = self.grid(capacity)
        print('platform = "linux_nvidia"')
        print(f'capacity_gib = "{capacity}"')
        print("validated = false")
        print("budgets = [")
        for vram, ram in budgets:
            print(f"  {{ vram_gib = {vram}, ram_gib = {ram} }},")
        print("]")

    def compare(self, before, after):
        """Compare the same rounds, including all repeats. Lower latency is better."""
        if len(before) < self.min_rounds or before.keys() != after.keys():
            return "pending", None
        changes = []
        improved = False
        for phase in ("warm", "sustained"):
            ratios = [after[i][phase].reply_seconds / before[i][phase].reply_seconds for i in before]
            ratio = median(ratios)
            changes.append(ratio)
            if ratio <= 1 - self.min_latency_drop and max(ratios) < 1:
                improved = True
        passed = improved and max(changes) <= 1 + self.max_latency_rise
        label = "gain" if passed else "insufficient"
        return f"{label} ({changes[0] - 1:+.1%}, {changes[1] - 1:+.1%})", passed

    def neighbors(self, capacity, trials):
        """Require cheaper controls on each axis, even for a refined RAM cap."""
        vram, ram = self._axes(capacity)
        finer = {r for lo, hi in pairwise(ram)
                 for r in range(lo + self.ram_refine_gib, hi, self.ram_refine_gib)}
        if any(v not in vram or (r not in ram and r not in finer) for v, r in trials):
            raise ValueError("Trial outside the configured budget grid.")
        for i, v in enumerate(vram):
            levels = sorted(set(ram) | {r for gpu, r in trials if gpu == v})
            for j, r in enumerate(levels):
                gpu_control = Budget(vram[i - 1], r) if i else None
                ram_control = Budget(v, levels[j - 1]) if j else None
                yield Budget(v, r), gpu_control, ram_control

    def report(self, capacity, trials):
        comparisons = list(self.neighbors(capacity, trials))
        print(f"Linux/NVIDIA {capacity} GiB | {len(comparisons)} budgets | VRAM/RAM in GiB")
        if not trials:
            print("Unmeasured candidates and their cheaper controls.")
            print(f"{'VRAM/RAM':<12}{'Lower VRAM':<14}Lower RAM")
            for high, gpu, ram in comparisons:
                print(f"{str(high):<12}{str(gpu or '-'):14}{ram or '-'}")
            return
        print("Estimated reply latency change (warm, sustained). Negative is faster. Screening only.")
        for high, gpu, ram in comparisons:
            scores = trials.get(high, {})
            results = []
            refine = None
            for low in (gpu, ram):
                if low is None:
                    continue
                status, passed = self.compare(trials.get(low, {}), scores)
                print(f"{low} -> {high}  {status}")
                results.append(passed)
                if passed and high.ram_gib - low.ram_gib > self.ram_refine_gib:
                    refine = Budget(low.vram_gib, low.ram_gib + self.ram_refine_gib)
            if False in results:
                decision = "insufficient benefit over a cheaper budget"
            elif refine:
                decision = f"test {refine}"
            elif None in results or len(scores) < self.min_rounds:
                decision = "awaiting measurements"
            else:
                decision = "shortlist" if results else "baseline"
            print(f"  {high}  {decision}")


def load_sweep(path=None):
    policy = planning.load_policy(path) if path else planning.POLICY
    return Sweep(policy=policy, **policy.sweep["linux_nvidia"])


def read_trials(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty list of trials.")
    key = rows[0]["key"]
    if (not all(isinstance(key.get(k), str) and key[k].strip()
                for k in ("benchmark", "build_fingerprint", "gpu", "cpu"))
            or not all(type(key.get(k)) is int and key[k] > 0
                       for k in ("cpu_count", "gpu_gib", "ram_gib"))):
        raise ValueError("Incomplete benchmark key.")
    capacity = Budget(key["gpu_gib"], key["ram_gib"])
    trials = {}
    for row in rows:
        if row["key"] != key:
            raise ValueError("Mixed hardware, builds or workloads.")
        budget = Budget(row["vram_gib"], row["ram_gib"])
        number = row["round"]
        if (any(type(n) is not int or n <= 0 or n > cap for n, cap in zip(budget, capacity))
                or type(number) is not int or number < 1 or number in trials.get(budget, {})):
            raise ValueError("Invalid budget or duplicate/invalid round.")
        scores = {phase: tuning.Measurement(**row[phase]) for phase in ("warm", "sustained")}
        if any(not score.fits(budget.vram_gib * GIB, budget.ram_gib * GIB)
               for score in scores.values()):
            raise ValueError(f"Exceeded the {budget} GiB budget.")
        rounds = trials.setdefault(budget, {})
        first = next(iter(rounds.values()), scores)
        if any(score.host_layers != first["warm"].host_layers for score in scores.values()):
            raise ValueError(f"Placement changed within {budget} GiB.")
        rounds[number] = scores
    return str(capacity), trials


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="review an alternate profiles.toml")
    parser.add_argument("--toml", action="store_true", help="emit the simulated candidate list as TOML")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--simulate", metavar="VRAM/RAM")
    action.add_argument("--review", type=Path)
    args = parser.parse_args(argv)
    if args.toml and not args.simulate:
        parser.error("--toml requires --simulate")
    try:
        sweep = load_sweep(args.config)
        if args.toml:
            return sweep.export_toml(args.simulate)
        capacity, trials = read_trials(args.review) if args.review else (args.simulate, {})
        sweep.report(capacity, trials)
    except (OSError, AttributeError, TypeError, KeyError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
