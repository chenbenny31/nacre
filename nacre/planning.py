"""Preview desktop memory ceilings. A model still needs a measured fit check."""

from dataclasses import dataclass

from nacre.machine import Machine

GIB = 1 << 30
DEFAULT_TPS = 30
DEFAULT_PROFILE = "balanced"


@dataclass(frozen=True)
class Profile:
    vram_fraction: float
    ram_fraction: float
    vram_spare_gib: float
    ram_spare_gib: float
    extra_ram_fraction: float | None = None

    def ram_ceiling(self, total: int) -> int:
        # On a shared desktop leave half of the first 32 GiB for other applications.
        first = min(total, 32 * GIB)
        extra = self.extra_ram_fraction or self.ram_fraction
        return int(first * self.ram_fraction + (total - first) * extra)


PROFILES = {
    "minimal": Profile(0.50, 0.25, 4, 8),
    "balanced": Profile(0.75, 0.50, 0.5, 2, extra_ram_fraction=0.75),
    "maximum": Profile(0.875, 0.75, 0.25, 1),
}


def _budget(total, available, ceiling, spare_gib, limit_gib):
    if available is None:
        return None
    # Scale the extra headroom down on small machines and bound it on large ones.
    reserve = min(total // 4, int(spare_gib * GIB))
    budget = max(0, min(ceiling, available - reserve))
    limit = int(limit_gib) * GIB if limit_gib is not None else None
    if limit is not None:
        budget = min(budget, limit)
    return dict(total_bytes=total, available_bytes=available, reserve_bytes=reserve,
                ceiling_bytes=ceiling, budget_bytes=budget, saved_limit_bytes=limit)


def preview(machine: Machine, preferences: dict[str, str], *, profile=None, target_tps=None):
    selected = profile or preferences.get("profile", DEFAULT_PROFILE)
    tiers = {}
    for name, rule in PROFILES.items():
        host = None
        if machine.host_total_bytes is not None:
            host = _budget(machine.host_total_bytes, machine.host_available_bytes,
                           rule.ram_ceiling(machine.host_total_bytes), rule.ram_spare_gib,
                           preferences.get("ram-gib"))
        devices = []
        for gpu in machine.gpus:
            budget = _budget(gpu.total_bytes, gpu.free_bytes, int(gpu.total_bytes * rule.vram_fraction),
                             rule.vram_spare_gib, preferences.get("vram-gib"))
            devices.append(dict(name=gpu.name, uuid=gpu.uuid, **budget))
        tiers[name] = dict(host=host, gpus=devices)
    goal = target_tps or int(preferences.get("target-tps", DEFAULT_TPS))
    return dict(profile=selected, target_tps=goal, profiles=tiers, warnings=list(machine.warnings))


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
    if chosen["host"]:
        lines.append(_headroom("System RAM", chosen["host"]))
    for index, gpu in enumerate(chosen["gpus"] or [None]):
        if gpu:
            lines.append(_headroom(gpu["name"], gpu))
        else:
            lines.append("No NVIDIA GPU detected")
        lines.append("Additional memory budgets in GiB (live / profile ceiling)")
        lines.append("  Profile                VRAM             RAM")
        for name, tier in result["profiles"].items():
            mark = "*" if name == selected else " "
            values = []
            for item in (tier["gpus"][index] if gpu else None, tier["host"]):
                values.append(f"{_size(item['budget_bytes'])} / {_size(item['ceiling_bytes'])}"
                              if item else "unknown")
            lines.append(f"{mark} {name:<10} {values[0]:>16} {values[1]:>15}")
    lines.extend(f"Warning: {message}" for message in result["warnings"])
    lines.append("Preview only. No server started. Any speed measurements are from earlier runs.")
    return "\n".join(lines)
