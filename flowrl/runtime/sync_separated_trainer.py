"""Compatibility boundary for the future synchronous veRL trainer binding.

This module intentionally does not import or call veRL. The binding must be
implemented only after inspection in the pinned remote container.
"""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Mapping, NoReturn

EXPECTED_PYTHON = (3, 10)
EXPECTED_VERL = "0.8.0"
EXPECTED_VLLM = "0.18.1"
EXPECTED_TORCH = "2.10.0+cu129"
EXPECTED_VERL_COMMIT = "7aed6b230776f963fa09509c10d9c3a767d1102c"
SEPARATE_TRAINER = (
    "verl.experimental.separation.ray_trainer.SeparateRayPPOTrainer"
)


class RuntimeCompatibilityError(RuntimeError):
    """Raised when the process does not match the locked remote runtime."""


class RemoteVerificationRequired(RuntimeError):
    """Raised when execution reaches an unverified veRL integration point."""


@dataclass(frozen=True)
class RuntimeCheckReport:
    """Observed versions and actionable compatibility findings."""

    python: str
    verl: str | None
    vllm: str | None
    torch: str | None
    nvidia_disable_require: str | None
    errors: tuple[str, ...]
    pending_remote_checks: tuple[str, ...]

    @property
    def compatible(self) -> bool:
        return not self.errors

    def render(self) -> str:
        observed = (
            f"python={self.python}, verl={self.verl or 'missing'}, "
            f"vllm={self.vllm or 'missing'}, torch={self.torch or 'missing'}, "
            "NVIDIA_DISABLE_REQUIRE="
            f"{self.nvidia_disable_require or 'missing'}"
        )
        lines = [f"Observed runtime: {observed}"]
        lines.extend(f"ERROR: {item}" for item in self.errors)
        lines.extend(f"PENDING: {item}" for item in self.pending_remote_checks)
        return "\n".join(lines)


def _distribution_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def check_runtime_versions(
    environ: Mapping[str, str] | None = None,
) -> RuntimeCheckReport:
    """Check metadata without importing CUDA, veRL, torch, or vLLM."""

    environment = os.environ if environ is None else environ
    python_version = platform.python_version()
    verl_version = _distribution_version("verl")
    vllm_version = _distribution_version("vllm")
    torch_version = _distribution_version("torch")
    disable_require = environment.get("NVIDIA_DISABLE_REQUIRE")
    errors: list[str] = []

    if tuple(map(int, python_version.split(".")[:2])) != EXPECTED_PYTHON:
        errors.append(
            f"Python {python_version} is not the locked Python "
            f"{EXPECTED_PYTHON[0]}.{EXPECTED_PYTHON[1]} runtime."
        )

    expected_distributions = (
        ("veRL", verl_version, EXPECTED_VERL),
        ("vLLM", vllm_version, EXPECTED_VLLM),
        ("PyTorch", torch_version, EXPECTED_TORCH),
    )
    for label, observed, expected in expected_distributions:
        if observed != expected:
            errors.append(
                f"{label} version is {observed or 'not installed'}; expected "
                f"{expected}."
            )

    if disable_require is None or disable_require.strip().lower() != "true":
        errors.append(
            "NVIDIA_DISABLE_REQUIRE must be set to true for the validated "
            "container runtime."
        )

    pending = (
        "Verify that /workspace/verl-latest/verl corresponds to veRL tag "
        f"v0.8.0 and commit {EXPECTED_VERL_COMMIT}.",
        f"Verify the constructor and synchronous fit/fit_step APIs of "
        f"{SEPARATE_TRAINER} at that commit.",
    )
    return RuntimeCheckReport(
        python=python_version,
        verl=verl_version,
        vllm=vllm_version,
        torch=torch_version,
        nvidia_disable_require=disable_require,
        errors=tuple(errors),
        pending_remote_checks=pending,
    )


@dataclass(frozen=True)
class SyncSeparatedTrainerAdapter:
    """Validated inputs for a future, commit-specific synchronous binding."""

    config_path: Path
    model_path: Path
    data_path: Path

    def validate_runtime(self) -> RuntimeCheckReport:
        report = check_runtime_versions()
        if not report.compatible:
            raise RuntimeCompatibilityError(report.render())
        return report

    def run(self) -> NoReturn:
        """Stop until the pinned veRL API has been verified remotely."""

        raise RemoteVerificationRequired(
            "No veRL training call is implemented yet. Verify the pinned "
            f"{SEPARATE_TRAINER} constructor, config, resource pools, rollout "
            "servers, reward loop, and weight synchronization in the remote "
            "container. The eventual binding must reuse its synchronous "
            "fit()/fit_step() loop and must not use OneStepOffRayTrainer's "
            "asynchronous training or generation loops."
        )
