"""Abridged Elastic Cloud Batch Job Spec Builder & Fail-Fast Lockbox Upload Guard.

# [MOAT REDACTED / 核心算力调度护城河已抽离]
# The full multi-generation GPU/Hyperdisk hardware topology catalog, host-driver-to-CUDA
# wheel auto-pinning shim, dynamic `/dev/shm` sizing curve, and live Workload Identity
# Federation (WIF) OIDC JWT signer/exchange implementation are withheld as proprietary IP.
#
# This public showcase retains:
#   1. A pluggable `HardwareTopologyProvider` interface with 2 minimal reference profiles
#      (`cpu_demo` and `gpu_generic_demo`).
#   2. Cloud Batch v1 JSON job spec assembly with Spot-preemption-only retry exit codes
#      (`[50001, 50002]`) and an offline `DryRunBatchTransport`.
#   3. The full fail-fast pre-upload secret/lockbox path exclusion guard and symlink-safe
#      workspace tarball builder (`build_safe_workspace_tarball`).
"""

from __future__ import annotations

import io
import os
import posixpath
import re
import shlex
import tarfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

DEFAULT_CONTAINER_IMAGE = "ghcr.io/astral-sh/uv:python3.12-bookworm"
BATCH_JOB_ID_RE = re.compile(r"^[a-z]([a-z0-9-]{0,61}[a-z0-9])?$")
REGION_NAME_RE = re.compile(r"^[a-z]+-[a-z]+[0-9]+$")
WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")

# Retry ONLY infrastructure Spot preemption (50001) or host crash/maintenance (50002),
# never deterministic exit code 1/2 user errors.
SPOT_PREEMPTION_EXIT_CODES: tuple[int, ...] = (50001, 50002)

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
    }
)
FORBIDDEN_PATH_SUBSTRINGS: tuple[str, ...] = ("lockbox",)
SECRET_FILENAME_RE = re.compile(
    r"(^\.env(\..+)?$|.*federated_signer.*\.json$|.*credentials.*\.json$|.*service[_-]?account.*\.json$|.*\.(pem|key|p12|pfx)$)",
    re.IGNORECASE,
)


class PathGuardViolation(ValueError):
    """Raised immediately when an upload manifest or path violates secret/lockbox rules."""


@dataclass(frozen=True)
class UploadGuardReport:
    """Result of validating a batch of candidate upload paths."""

    allowed: tuple[str, ...]
    blocked: Mapping[str, str]  # path -> reason
    elapsed_ms: float

    @property
    def ok(self) -> bool:
        return len(self.blocked) == 0


@dataclass(frozen=True)
class WifConfig:
    """Keyless Workload Identity Federation placeholder configuration (env-backed).

    # [MOAT REDACTED / 核心算力调度护城河已抽离]
    # Live OIDC JWT signing, STS subject-token exchange, and short-lived impersonation
    # retry orchestration are withheld; only placeholder configuration loading is shown.
    """

    project_id: str
    region: str
    bucket: str
    worker_service_account: str
    wif_provider: str
    submitter_service_account: str = ""

    @property
    def wif_audience_placeholder(self) -> str:
        return f"//iam.googleapis.com/{self.wif_provider.lstrip('/')}"


@dataclass(frozen=True)
class ComputeShape:
    """Resolved compute machine, resource, optional accelerator, and boot-disk shape."""

    profile_name: str
    machine_type: str
    vcpus: int
    cpu_milli: int
    memory_mib: int
    gpu_type: str | None
    gpu_count: int
    boot_disk_gb: int
    boot_disk_type: str
    container_options: str | None = None


class HardwareTopologyProvider(Protocol):
    """Pluggable provider interface for resolving named compute profiles.

    # [MOAT REDACTED / 核心算力调度护城河已抽离]
    # Private deployments inject a full multi-generation GPU/Hyperdisk topology & CUDA
    # compatibility provider implementing this protocol.
    """

    def list_profiles(self) -> tuple[str, ...]:
        ...

    def resolve(self, profile_name: str) -> ComputeShape:
        ...


# Two minimal illustrative reference profiles only (full multi-tier GPU matrix redacted).
DEMO_PROFILES: Mapping[str, ComputeShape] = {
    "cpu_demo": ComputeShape(
        profile_name="cpu_demo",
        machine_type="e2-standard-4",
        vcpus=4,
        cpu_milli=4000,
        memory_mib=15360,
        gpu_type=None,
        gpu_count=0,
        boot_disk_gb=50,
        boot_disk_type="pd-balanced",
        container_options=None,
    ),
    "gpu_generic_demo": ComputeShape(
        profile_name="gpu_generic_demo",
        machine_type="n1-standard-8",
        vcpus=8,
        cpu_milli=8000,
        memory_mib=28672,
        gpu_type="generic-gpu-accelerator",
        gpu_count=1,
        boot_disk_gb=80,
        boot_disk_type="pd-balanced",
        container_options="--gpus all",
    ),
}


class DemoHardwareTopologyProvider:
    """Minimal 2-profile showcase implementation of `HardwareTopologyProvider`."""

    def __init__(self, profiles: Mapping[str, ComputeShape] | None = None) -> None:
        self._profiles = dict(DEMO_PROFILES if profiles is None else profiles)

    def list_profiles(self) -> tuple[str, ...]:
        return tuple(sorted(self._profiles.keys()))

    def resolve(self, profile_name: str) -> ComputeShape:
        key = profile_name.strip().lower()
        if key not in self._profiles:
            raise ValueError(
                f"Unknown compute profile {profile_name!r}; available showcase profiles: "
                f"{sorted(self._profiles)}."
            )
        return self._profiles[key]


class BatchTransport(Protocol):
    """Abstract cloud submission interface so live SDKs remain optional."""

    def submit_job(
        self,
        *,
        config: WifConfig,
        job_id: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        ...


class DryRunBatchTransport:
    """Offline dry-run transport returning the Cloud Batch REST request without network I/O."""

    def submit_job(
        self,
        *,
        config: WifConfig,
        job_id: str,
        payload: Mapping[str, Any],
    ) -> dict[str, Any]:
        endpoint = (
            f"https://batch.googleapis.com/v1/projects/{config.project_id}/"
            f"locations/{config.region}/jobs?jobId={job_id}"
        )
        return {
            "mode": "dry_run",
            "method": "POST",
            "endpoint": endpoint,
            "job_id": job_id,
            "wif_audience_placeholder": config.wif_audience_placeholder,
            "payload": dict(payload),
        }


def load_wif_config_from_env(env: Mapping[str, str] | None = None) -> WifConfig:
    """Load keyless WIF + Cloud Batch configuration from standard environment variables."""
    src = os.environ if env is None else env
    project_id = src.get("GCP_PROJECT_ID", "example-ml-project-000000").strip()
    region = src.get("GCP_REGION", "us-central1").strip().lower()
    if not REGION_NAME_RE.match(region):
        raise ValueError(f"Invalid GCP_REGION {region!r}; expected e.g. 'us-central1'.")
    bucket = src.get("GCP_BUCKET", "example-ml-batch-artifacts-bucket").strip()
    worker_sa = src.get(
        "GCP_WORKER_SA",
        f"batch-worker@{project_id}.serviceaccount.invalid",
    ).strip()
    wif_provider = src.get(
        "GCP_WIF_PROVIDER",
        "projects/000000000000/locations/global/workloadIdentityPools/example-pool/providers/example-oidc",
    ).strip()
    submitter_sa = src.get("GCP_WIF_SUBMITTER_SA", "").strip()
    return WifConfig(
        project_id=project_id,
        region=region,
        bucket=bucket,
        worker_service_account=worker_sa,
        wif_provider=wif_provider,
        submitter_service_account=submitter_sa,
    )


def resolve_compute_shape(
    profile_name: str = "cpu_demo",
    *,
    provider: HardwareTopologyProvider | None = None,
) -> ComputeShape:
    """Resolve a compute shape through the pluggable `HardwareTopologyProvider` interface."""
    active_provider: HardwareTopologyProvider = (
        DemoHardwareTopologyProvider() if provider is None else provider
    )
    return active_provider.resolve(profile_name)


def make_batch_job_id(slug: str, *, now_utc: datetime | None = None, suffix: str = "a1b2c3") -> str:
    """Generate a RFC-1035 compliant Cloud Batch job ID (<= 63 chars)."""
    stamp = (now_utc or datetime.now(timezone.utc)).strftime("%Y%m%d-%H%M%S")
    clean_slug = re.sub(r"[^a-z0-9]+", "-", slug.lower()).strip("-")[:14].strip("-") or "job"
    clean_suffix = re.sub(r"[^a-z0-9]", "", suffix.lower())[:6] or "000001"
    job_id = re.sub(r"-+", "-", f"b-{clean_slug}-{stamp}-{clean_suffix}")[:63].strip("-")
    if not BATCH_JOB_ID_RE.match(job_id):
        raise ValueError(f"Generated invalid Batch job ID: {job_id!r}")
    return job_id


def check_upload_path(rel_path: str) -> tuple[bool, str]:
    """Fail-fast check whether a candidate relative path must be blocked before cloud upload.

    Returns `(True, reason)` when blocked, or `(False, "")` when permitted.
    """
    raw = rel_path.strip()
    if not raw:
        return True, "empty path is not allowed"
    norm_slash = raw.replace("\\", "/")
    if norm_slash.startswith("/") or WINDOWS_DRIVE_RE.match(norm_slash):
        return True, f"absolute path is forbidden: {rel_path}"

    parts = [p for p in norm_slash.strip("/").split("/") if p]
    if not parts:
        return True, f"invalid empty relative path: {rel_path}"

    for seg in parts:
        low = seg.lower()
        if low in (".", ".."):
            return True, f"path traversal segment is forbidden: {rel_path}"
        if low == ".git":
            return True, f"git metadata path is excluded: {rel_path}"
        if any(sub in low for sub in FORBIDDEN_PATH_SUBSTRINGS):
            return True, f"holdout lockbox path is strictly sealed and blocked: {rel_path}"
        if low in EXCLUDED_DIR_NAMES:
            return True, f"transient/cache directory is excluded: {rel_path}"

    leaf = parts[-1]
    if leaf.lower() != ".env.example" and SECRET_FILENAME_RE.match(leaf):
        return True, f"secret/credential file pattern is blocked: {rel_path}"
    return False, ""


def validate_upload_manifest(paths: Sequence[str]) -> UploadGuardReport:
    """Validate an upload manifest fail-fast, separating safe and blocked paths."""
    t0 = time.perf_counter()
    allowed: list[str] = []
    blocked: dict[str, str] = {}
    for p in paths:
        is_bad, reason = check_upload_path(p)
        if is_bad:
            blocked[p] = reason
        else:
            allowed.append(posixpath.normpath(p.replace("\\", "/").strip("/")))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    return UploadGuardReport(allowed=tuple(allowed), blocked=blocked, elapsed_ms=elapsed_ms)


def assert_safe_upload_paths(paths: Sequence[str]) -> list[str]:
    """Fail-fast guard raising `PathGuardViolation` if any path is forbidden or secret."""
    report = validate_upload_manifest(paths)
    if not report.ok:
        first_path, first_reason = next(iter(report.blocked.items()))
        raise PathGuardViolation(
            f"Upload blocked by secret/lockbox guard ({len(report.blocked)} violation(s); "
            f"first: {first_path!r} -> {first_reason})"
        )
    return list(report.allowed)


def build_worker_entrypoint_script(
    *,
    slug: str,
    job_id: str,
    user_cmd: str,
    vcpus: int,
    gpu_enabled: bool = False,
    mount_path: str = "/mnt/disks/batch",
) -> str:
    """Build a minimal deterministic bash entrypoint (CUDA auto-pinning shim redacted)."""
    q_slug = shlex.quote(slug)
    q_job = shlex.quote(job_id)
    q_cmd = shlex.quote(user_cmd)
    q_mount = shlex.quote(mount_path)
    gpu_block = ""
    if gpu_enabled:
        # [MOAT REDACTED / 核心算力调度护城河已抽离]
        # Host-driver CUDA version detection & uv/PyTorch wheel auto-pinning shim omitted.
        gpu_block = '\nnvidia-smi -L || exit 1\n'
    return (
        "set -uo pipefail\n"
        f'RUN_DIR={q_mount}"/runs/"{q_slug}"/"{q_job}\n'
        'mkdir -p "$RUN_DIR" /tmp/work /tmp/uv-cache\n'
        f"{gpu_block}"
        'tar -xzf "$RUN_DIR/workspace.tar.gz" -C /tmp/work || exit 1\n'
        "cd /tmp/work || exit 1\n"
        f"export OMP_NUM_THREADS={int(vcpus)}\n"
        f"export MKL_NUM_THREADS={int(vcpus)}\n"
        f"export OPENBLAS_NUM_THREADS={int(vcpus)}\n"
        f"bash -c {q_cmd}\n"
        "rc=$?\n"
        'printf "%s\\n" "$rc" > "$RUN_DIR/exit_code.txt"\n'
        'exit "$rc"\n'
    )


def build_batch_job_spec(
    *,
    config: WifConfig,
    shape: ComputeShape,
    worker_script: str,
    provisioning_model: str = "SPOT",
    timeout_sec: int = 3600,
    max_retries: int = 2,
    image_uri: str = DEFAULT_CONTAINER_IMAGE,
    mount_path: str = "/mnt/disks/batch",
) -> dict[str, Any]:
    """Assemble a Google Cloud Batch v1 Job JSON specification."""
    if timeout_sec < 60 or timeout_sec > 86400:
        raise ValueError("timeout_sec must be between 60 and 86400 seconds (24h cap).")
    if provisioning_model not in ("SPOT", "STANDARD"):
        raise ValueError(f"Unsupported provisioning_model {provisioning_model!r}.")
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative.")

    container_spec: dict[str, Any] = {
        "imageUri": image_uri,
        "entrypoint": "/bin/bash",
        "commands": ["-c", worker_script],
    }
    if shape.container_options:
        container_spec["options"] = shape.container_options

    task_spec: dict[str, Any] = {
        "runnables": [{"container": container_spec}],
        "computeResource": {
            "cpuMilli": shape.cpu_milli,
            "memoryMib": shape.memory_mib,
        },
        "maxRetryCount": int(max_retries),
        "maxRunDuration": f"{int(timeout_sec)}s",
        "volumes": [
            {
                "gcs": {"remotePath": config.bucket},
                "mountPath": mount_path,
            }
        ],
    }
    if max_retries > 0:
        task_spec["lifecyclePolicies"] = [
            {
                "action": "RETRY_TASK",
                "actionCondition": {"exitCodes": list(SPOT_PREEMPTION_EXIT_CODES)},
            }
        ]

    instance_policy: dict[str, Any] = {
        "machineType": shape.machine_type,
        "provisioningModel": provisioning_model,
        "bootDisk": {
            "type": shape.boot_disk_type,
            "sizeGb": int(shape.boot_disk_gb),
        },
    }
    instance_spec: dict[str, Any] = {"policy": instance_policy}
    if shape.gpu_type and shape.gpu_count > 0:
        instance_policy["accelerators"] = [
            {"type": shape.gpu_type, "count": int(shape.gpu_count)}
        ]
        instance_policy["bootDisk"]["image"] = "batch-debian"
        instance_spec["installGpuDrivers"] = True

    return {
        "taskGroups": [{"taskCount": 1, "taskSpec": task_spec}],
        "allocationPolicy": {
            "instances": [instance_spec],
            "serviceAccount": {"email": config.worker_service_account},
        },
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
    }


def _normalize_tarinfo(ti: tarfile.TarInfo) -> tarfile.TarInfo:
    ti.uid = 0
    ti.gid = 0
    ti.uname = "root"
    ti.gname = "root"
    return ti


def _resolve_safe_workspace_target(path: Path, rel_label: str, root: Path) -> Path:
    """Resolve `path`, blocking broken symlinks, workspace escapes, and forbidden/secret targets."""
    if path.is_symlink() and not path.exists():
        raise PathGuardViolation(f"Broken symlink in workspace: {rel_label}")
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise PathGuardViolation(f"Symlink escapes workspace root: {rel_label}")
    if resolved != root:
        resolved_rel = resolved.relative_to(root).as_posix()
        bad_res, reason_res = check_upload_path(resolved_rel)
        if bad_res:
            raise PathGuardViolation(
                f"Symlink target resolves to forbidden/secret path ({reason_res}): "
                f"{rel_label} -> {resolved_rel}"
            )
    return resolved


def build_safe_workspace_tarball(
    workspace_root: Path | str,
    *,
    include_paths: Sequence[str] | None = None,
    max_snapshot_mb: float = 200.0,
) -> tuple[bytes, list[str], dict[str, str]]:
    """Build a deterministic gzip tarball while strictly excluding secret/lockbox files.

    When `include_paths` is explicitly provided, any forbidden/secret path fails fast with
    `PathGuardViolation`. When scanning an entire workspace directory, regular forbidden
    paths are automatically excluded and returned in `skipped`, while any symlink that
    escapes the workspace or aliases a forbidden/secret/lockbox target fails fast with
    `PathGuardViolation`.
    """
    if max_snapshot_mb <= 0:
        raise ValueError("max_snapshot_mb must be positive.")
    root = Path(workspace_root).resolve()
    if not root.is_dir():
        raise ValueError(f"workspace_root is not an existing directory: {workspace_root}")

    max_bytes = int(max_snapshot_mb * 1024 * 1024)
    included: list[str] = []
    skipped: dict[str, str] = {}
    total_bytes = 0

    candidates: list[tuple[str, Path]] = []
    if include_paths is not None:
        safe_rels = assert_safe_upload_paths(include_paths)
        for rel in safe_rels:
            target = root / rel
            if target.is_symlink() and not target.exists():
                raise PathGuardViolation(f"Broken symlink in workspace: {rel}")
            if not target.exists():
                raise FileNotFoundError(f"Included path does not exist under {root}: {rel}")
            resolved = _resolve_safe_workspace_target(target, rel, root)
            if resolved.is_file():
                candidates.append((rel, resolved))
            elif resolved.is_dir():
                for child in sorted(resolved.rglob("*")):
                    if child.is_dir() and not child.is_symlink():
                        continue
                    sub_rel = child.relative_to(resolved).as_posix()
                    child_rel = f"{rel}/{sub_rel}" if rel else sub_rel
                    bad, reason = check_upload_path(child_rel)
                    if bad:
                        skipped[child_rel] = reason
                        continue
                    res_child = _resolve_safe_workspace_target(child, child_rel, root)
                    if res_child.is_file():
                        candidates.append((child_rel, res_child))
    else:
        for child in sorted(root.rglob("*")):
            if child.is_dir() and not child.is_symlink():
                continue
            rel = child.relative_to(root).as_posix()
            bad, reason = check_upload_path(rel)
            if bad:
                skipped[rel] = reason
                continue
            target_entry = _resolve_safe_workspace_target(child, rel, root)
            if target_entry.is_file():
                candidates.append((rel, target_entry))

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        for rel, file_path in sorted(dict(candidates).items()):
            size = file_path.stat().st_size
            total_bytes += size
            if total_bytes > max_bytes:
                raise ValueError(
                    f"Workspace snapshot exceeds max_snapshot_mb ({max_snapshot_mb:.1f} MiB)."
                )
            tf.add(file_path, arcname=rel, recursive=False, filter=_normalize_tarinfo)
            included.append(rel)

    return buf.getvalue(), included, skipped
