"""Single-process JAX placement requirements for remote launchers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from harness.hardware import PROFILES, HardwareProfile


@dataclass(frozen=True, slots=True)
class ResourceContract:
    """Minimum capacity for the learner and its device-resident environments."""

    profile_name: str
    smoke: bool
    learner_device: str
    learner_gpus: float
    total_gpus: float
    estimated_cpus: float
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def fits(
        self,
        *,
        available_gpus: float,
        available_cpus: float | None = None,
    ) -> bool:
        if self.total_gpus > available_gpus + 1e-9:
            return False
        if available_cpus is not None and self.estimated_cpus > available_cpus + 1e-9:
            return False
        return True

    def rejection_reason(
        self,
        *,
        available_gpus: float,
        available_cpus: float | None = None,
    ) -> str | None:
        if self.total_gpus > available_gpus + 1e-9:
            return (
                f"resource contract requests {self.total_gpus:g} GPU(s) but "
                f"endpoint capacity is {available_gpus:g} GPU(s); "
                f"profile={self.profile_name!r} smoke={self.smoke}"
            )
        if available_cpus is not None and self.estimated_cpus > available_cpus + 1e-9:
            return (
                f"resource contract requests {self.estimated_cpus:g} CPU(s) but "
                f"endpoint capacity is {available_cpus:g} CPU(s); "
                f"profile={self.profile_name!r} smoke={self.smoke}"
            )
        return None


def resource_contract_from_profile(
    profile: HardwareProfile | str,
    *,
    smoke: bool = False,
) -> ResourceContract:
    """Smoke mode changes the budget but uses the requested device."""
    resolved = PROFILES[profile] if isinstance(profile, str) else profile
    learner_gpus = 1.0 if resolved.learner_device == "cuda" else 0.0
    return ResourceContract(
        profile_name=resolved.name,
        smoke=smoke,
        learner_device=resolved.learner_device,
        learner_gpus=learner_gpus,
        total_gpus=learner_gpus,
        estimated_cpus=1.0,
    )


def parse_hardware_from_argv(
    argv: list[str],
    *,
    default_profile: str,
) -> tuple[str, bool]:
    """Extract hardware profile / ``--smoke`` from an ``rl-harness`` argv list."""
    smoke = "--smoke" in argv
    profile = default_profile
    for index, part in enumerate(argv):
        if part in {"--hardware", "--hardware-profile"}:
            if index + 1 >= len(argv):
                raise ValueError(f"{part} requires a value")
            profile = argv[index + 1]
        elif part.startswith("--hardware="):
            profile = part.partition("=")[2]
        elif part.startswith("--hardware-profile="):
            profile = part.partition("=")[2]
    if not profile or profile == "auto":
        profile = default_profile
    if profile not in PROFILES:
        raise ValueError(
            f"unknown hardware profile {profile!r}; "
            f"known={sorted(PROFILES)}"
        )
    return profile, smoke


__all__ = [
    "ResourceContract",
    "parse_hardware_from_argv",
    "resource_contract_from_profile",
]
