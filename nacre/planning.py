"""Preview desktop memory ceilings. A model still needs a measured fit check."""

import math
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from nacre.machine import Machine
from nacre.resources import data_file

GIB = 1 << 30
AUTO = "auto"


@dataclass(frozen=True)
class Profile:
    description: str
    vram_fraction: float
    ram_fraction: float
    vram_spare_gib: float
    ram_spare_gib: float
    ram_break_gib: int | None = None
    extra_ram_fraction: float | None = None

    def __post_init__(self):
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError("Missing profile description.")
        if (self.ram_break_gib is None) != (self.extra_ram_fraction is None):
            raise ValueError("Specify both ram_break_gib and extra_ram_fraction.")
        if self.ram_break_gib is not None and (
                type(self.ram_break_gib) is not int or self.ram_break_gib <= 0):
            raise ValueError("Invalid RAM breakpoint.")
        for fraction in (self.vram_fraction, self.ram_fraction, self.extra_fraction):
            if type(fraction) not in (float, int) or not 0 < fraction <= 1:
                raise ValueError("Memory fractions must be greater than zero and at most one.")
        for spare in (self.vram_spare_gib, self.ram_spare_gib):
            if type(spare) not in (float, int) or not math.isfinite(spare) or spare < 0:
                raise ValueError("Invalid memory reserve.")

    @property
    def extra_fraction(self):
        return self.ram_fraction if self.extra_ram_fraction is None else self.extra_ram_fraction

    def ram_ceiling(self, total: int) -> int:
        first = min(total, self.ram_break_gib * GIB) if self.ram_break_gib else total
        return int(first * self.ram_fraction + (total - first) * self.extra_fraction)


def _read_profiles(path: Path):
    try:
        with path.open("rb") as file:
            data = tomllib.load(file)
        rules = {}
        previous = None
        for name, fields in data["profiles"].items():
            if name == AUTO or not re.fullmatch(r"[a-z][a-z0-9-]*", name):
                raise ValueError(f"Invalid profile name {name!r}.")
            rule = Profile(**fields)
            if previous:
                # Check both knees of the piecewise RAM curves and their final slopes.
                # Stepping down for desktop lag must never raise either budget.
                breaks = (previous.ram_break_gib, rule.ram_break_gib)
                if (previous.vram_fraction > rule.vram_fraction
                        or previous.extra_fraction > rule.extra_fraction
                        or previous.vram_spare_gib < rule.vram_spare_gib
                        or previous.ram_spare_gib < rule.ram_spare_gib
                        or any(previous.ram_ceiling(k * GIB) > rule.ram_ceiling(k * GIB)
                               for k in breaks if k)):
                    raise ValueError(f"Profiles must be ordered by increasing budget at {name}.")
            rules[name] = previous = rule
        if data["default"] not in rules:
            raise ValueError("Unknown default profile.")
        return rules, data
    except (AttributeError, KeyError, TypeError, ValueError, OSError, OverflowError) as exc:
        raise ValueError(f"Invalid profile catalog at {path} ({exc})") from exc


def load_profiles(path: Path) -> tuple[dict[str, Profile], str]:
    """Read just the named rules and their default for the setup wizard."""
    profiles, data = _read_profiles(path)
    return profiles, data["default"]


@dataclass(frozen=True)
class Policy:
    profiles: dict[str, Profile]
    default: str
    target_tps: int
    max_reserve_fraction: float
    sweep: dict


def load_policy(path: Path) -> Policy:
    """Read limits and maintainer sweep settings from the same TOML snapshot."""
    profiles, data = _read_profiles(path)
    goal = data.get("target_tps")
    reserve = data.get("max_reserve_fraction")
    if type(goal) is not int or goal <= 0:
        raise ValueError(f"Invalid target_tps in {path}.")
    if type(reserve) not in (float, int) or not 0 <= reserve <= 1:
        raise ValueError(f"Invalid max_reserve_fraction in {path}.")
    return Policy(profiles, data["default"], goal, reserve, data.get("sweep", {}))


PROFILE_PATH = data_file("profiles.toml")
POLICY = load_policy(PROFILE_PATH)
PROFILES, DEFAULT_PROFILE, DEFAULT_TPS = POLICY.profiles, POLICY.default, POLICY.target_tps


def _budget(total, available, ceiling, spare_gib, limit_gib, max_reserve_fraction):
    if available is None:
        return None
    # Scale the extra headroom down on small machines and bound it on large ones.
    reserve = min(int(total * max_reserve_fraction), int(spare_gib * GIB))
    budget = max(0, min(ceiling, available - reserve))
    limit = int(limit_gib) * GIB if limit_gib is not None else None
    if limit is not None:
        budget = min(budget, limit)
    return dict(total_bytes=total, available_bytes=available, reserve_bytes=reserve,
                ceiling_bytes=ceiling, budget_bytes=budget, saved_limit_bytes=limit)


def budgets(machine: Machine, preferences: dict[str, str], profiles, max_reserve_fraction):
    tiers = {}
    for name, rule in profiles.items():
        host = None
        if machine.host_total_bytes is not None:
            total = machine.host_total_bytes
            ceiling = (int(total * rule.vram_fraction) if machine.unified_memory
                       else rule.ram_ceiling(total))
            host = _budget(machine.host_total_bytes, machine.host_available_bytes,
                           ceiling, rule.ram_spare_gib,
                           preferences.get("ram-gib"), max_reserve_fraction)
        devices = []
        for gpu in machine.gpus:
            budget = _budget(gpu.total_bytes, gpu.free_bytes, int(gpu.total_bytes * rule.vram_fraction),
                             rule.vram_spare_gib, preferences.get("vram-gib"), max_reserve_fraction)
            devices.append(dict(name=gpu.name, uuid=gpu.uuid, **budget))
        tiers[name] = dict(host=host, gpus=devices)
    return tiers


def preview(machine: Machine, preferences: dict[str, str], *, profile=None, target_tps=None):
    requested = profile or preferences.get("profile", AUTO)
    selected = DEFAULT_PROFILE if requested == AUTO else requested
    tiers = budgets(machine, preferences, PROFILES, POLICY.max_reserve_fraction)
    goal = target_tps or int(preferences.get("target-tps", DEFAULT_TPS))
    warnings = list(machine.warnings)
    if machine.unified_memory and "vram-gib" in preferences:
        warnings.append("Apple Silicon uses the RAM limit for the combined pool. "
                        "The separate VRAM limit applies only to discrete GPUs.")
    return dict(profile=selected, automatic=requested == AUTO, target_tps=goal,
                profiles=tiers, warnings=warnings,
                system=machine.system, architecture=machine.architecture, simulated=machine.simulated,
                unified_memory=machine.unified_memory, cpu_count=machine.cpu_count)


def _size(value):
    return f"{value / GIB:.2f}"


def _headroom(label, budget):
    extra = f"keep {_size(budget['reserve_bytes'])} GiB free"
    if budget["saved_limit_bytes"] is not None:
        extra += f", saved limit {budget['saved_limit_bytes'] // GIB} GiB"
    return f"{label}  {_size(budget['available_bytes'])} GiB available, {extra}"


def render(result):
    selected = result["profile"]
    chosen = result["profiles"][selected]
    lines = [f"Selected {selected} | single-stream decode target {result['target_tps']} tok/s"]
    if result.get("selection_reason"):
        lines.append(result["selection_reason"])
    basis = "live"
    if result["simulated"]:
        basis = "estimated"
        lines.insert(0, "Simulation · Idle memory estimates only. Saved settings and measurements ignored.")
    if result.get("unified_memory"):
        if chosen["host"]:
            lines.append(_headroom("Apple Silicon unified memory", chosen["host"]))
        lines.append(f"  Profile      Unified memory in GiB ({basis} / profile ceiling)")
        for name, tier in result["profiles"].items():
            item = tier["host"]
            budget = (f"{_size(item['budget_bytes'])} / {_size(item['ceiling_bytes'])}"
                      if item else "unknown")
            lines.append(f"{'*' if name == selected else ' '} {name:<10} {budget}")
        lines.extend(f"Warning: {message}" for message in result["warnings"])
        lines.append("Preview only. Unified memory is counted once.")
        return "\n".join(lines)
    if chosen["host"]:
        lines.append(_headroom("System RAM", chosen["host"]))
    if not chosen["gpus"]:
        lines.append("No NVIDIA GPU detected. If you expected one, check the driver and CUDA_VISIBLE_DEVICES.")
        if chosen["host"]:
            lines.append(f"System RAM budget for {selected}  {_size(chosen['host']['budget_bytes'])} GiB")
        else:
            lines.append("System RAM budget unknown.")
        lines.extend(f"Warning: {message}" for message in result["warnings"])
        lines.extend([
            "Preview a 16 GiB GPU and 64 GiB RAM without loading a model",
            "  nacre plan --simulate 16/64",
            "Replay saved results from the Nacre checkout without a GPU",
            "  nacre bench --from-run runs/2026-12-16-repo-final --dedicated-gpu",
        ])
        return "\n".join(lines)
    for index, gpu in enumerate(chosen["gpus"]):
        lines.append(_headroom(gpu["name"], gpu))
        lines.append(f"Additional memory budgets in GiB ({basis} / profile ceiling)")
        lines.append("  Profile                VRAM             RAM")
        for name, tier in result["profiles"].items():
            mark = "*" if name == selected else " "
            values = []
            for item in (tier["gpus"][index], tier["host"]):
                values.append(f"{_size(item['budget_bytes'])} / {_size(item['ceiling_bytes'])}"
                              if item else "unknown")
            lines.append(f"{mark} {name:<10} {values[0]:>16} {values[1]:>15}")
    lines.extend(f"Warning: {message}" for message in result["warnings"])
    if not result["simulated"]:
        lines.append("Preview only. No server started. Speeds come from maintainer benchmarks.")
    return "\n".join(lines)
