"""AST-Enforced Architectural Boundary Linter & Automatic Secret Log Scrubber.

Scans a Python package via `ast.parse` to enforce structural invariants statically:
1. Only explicitly allowlisted gateway modules may import networking libraries
   (`urllib`, `urllib.request`, `http.client`, `socket`, `requests`, `httpx`, `aiohttp`, etc.),
   including dynamic `__import__` and `importlib.import_module` calls.
2. Only explicitly allowlisted configuration modules may read `os.environ` / `os.getenv`
   (with optional environment-variable key allowlisting).
3. String literals containing HTTP(S)/WS(S) URLs must target allowlisted or benign hosts.
4. Provides `scrub_secrets` and a stdlib `logging.Filter` (`SecretScrubbingFilter`) to strip
   API keys (`sk-*`, `agk_*`, `ghp_*`, `AIza*`), `Bearer`/`Basic` headers, and PEM keys.
"""

from __future__ import annotations

import ast
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

DEFAULT_NETWORK_MODULES: frozenset[str] = frozenset(
    {
        "urllib.request",
        "urllib.error",
        "http.client",
        "socket",
        "ssl",
        "ftplib",
        "smtplib",
        "imaplib",
        "poplib",
        "telnetlib",
        "xmlrpc",
        "requests",
        "httpx",
        "aiohttp",
        "grpc",
    }
)
BARE_CONTAINER_MODULES: frozenset[str] = frozenset({"urllib", "http"})
URL_HOST_RE = re.compile(r"\b(?:https?|wss?)://([^/\s:'\"?#]+)", re.IGNORECASE)

_PEM_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_AUTH_HEADER_RE = re.compile(
    r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{6,}"
)
_PREFIX_TOKEN_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9_\-]{8,}|agk_[A-Za-z0-9_\-]{8,}|gh[po]_[A-Za-z0-9]{12,}|AIza[A-Za-z0-9_\-]{16,})"
)
_KV_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|password)\s*([:=])\s*(['\"]?)([^\s,'\";&}]{4,})\3"
)


def scrub_secrets(text: str) -> str:
    """Redact API keys, Bearer/Basic tokens, PEM blocks, and secret key-value pairs."""
    if not text:
        return text
    out = _PEM_BLOCK_RE.sub("[REDACTED_PRIVATE_KEY]", text)
    out = _AUTH_HEADER_RE.sub(lambda m: f"{m.group(1)} [REDACTED]", out)
    out = _PREFIX_TOKEN_RE.sub("[REDACTED_SECRET]", out)
    out = _KV_SECRET_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{m.group(3)}[REDACTED]{m.group(3)}", out)
    return out


class SecretScrubbingFilter(logging.Filter):
    """Logging filter that scrubs credentials from formatted log messages and args."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = scrub_secrets(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    scrub_secrets(a) if isinstance(a, str) else a for a in record.args
                )
            elif isinstance(record.args, Mapping):
                record.args = {
                    k: scrub_secrets(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


@dataclass(frozen=True)
class BoundaryPolicy:
    """Declarative architectural boundary specification for a Python package."""

    network_gateway_modules: frozenset[str] = frozenset()
    env_allowlisted_modules: frozenset[str] = frozenset()
    allowed_env_keys: frozenset[str] | None = None
    allowed_hosts: frozenset[str] = frozenset()
    benign_hosts: frozenset[str] = frozenset({"localhost", "127.0.0.1", "www.w3.org"})
    enforce_url_hosts: bool = True
    network_modules: frozenset[str] = DEFAULT_NETWORK_MODULES
    excluded_dirs: frozenset[str] = frozenset({"__pycache__", ".venv", ".git", "tests"})


@dataclass(frozen=True)
class BoundaryViolation:
    """Single static architectural violation detected by AST inspection."""

    rel_path: str
    line: int
    rule: str  # "network_import" | "env_access" | "env_key" | "url_host"
    detail: str


@dataclass(frozen=True)
class BoundaryReport:
    """Summary of an AST boundary scan across a package or source mapping."""

    files_scanned: tuple[str, ...]
    violations: tuple[BoundaryViolation, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return len(self.violations) == 0


def _is_network_module(mod_name: str, network_modules: frozenset[str]) -> bool:
    return any(mod_name == net or mod_name.startswith(f"{net}.") for net in network_modules)


def _normalize_host(raw_host: str) -> str:
    host = raw_host.strip().lower()
    if host.startswith("[") and "]" in host:
        return host[1 : host.index("]")]
    if ":" in host:
        return host.split(":", 1)[0]
    return host


def scan_source_boundaries(
    source: str,
    rel_path: str,
    policy: BoundaryPolicy,
) -> list[BoundaryViolation]:
    """Run all AST boundary checks against a single Python source string."""
    tree = ast.parse(source, filename=rel_path)
    violations: list[BoundaryViolation] = []

    norm_rel = rel_path.replace("\\", "/")
    basename = norm_rel.rsplit("/", 1)[-1]
    is_net_gateway = norm_rel in policy.network_gateway_modules or basename in policy.network_gateway_modules
    is_env_allowed = norm_rel in policy.env_allowlisted_modules or basename in policy.env_allowlisted_modules

    # Track aliases for `os`, `os.environ`, `os.getenv`, and `importlib`
    os_aliases: set[str] = set()
    env_obj_aliases: set[str] = set()
    getenv_aliases: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == "os":
                    os_aliases.add(alias.asname or "os")
                if not is_net_gateway and (
                    name in BARE_CONTAINER_MODULES or _is_network_module(name, policy.network_modules)
                ):
                    violations.append(
                        BoundaryViolation(
                            rel_path=norm_rel,
                            line=node.lineno,
                            rule="network_import",
                            detail=f"Forbidden network import '{name}' outside allowlisted gateway modules.",
                        )
                    )
        elif isinstance(node, ast.ImportFrom) and node.module:
            mod = node.module
            if mod == "os":
                for alias in node.names:
                    bound = alias.asname or alias.name
                    if alias.name in ("environ", "environb"):
                        env_obj_aliases.add(bound)
                        if not is_env_allowed:
                            violations.append(
                                BoundaryViolation(
                                    rel_path=norm_rel,
                                    line=node.lineno,
                                    rule="env_access",
                                    detail=f"Forbidden import 'from os import {alias.name}' outside allowlisted config modules.",
                                )
                            )
                    elif alias.name == "getenv":
                        getenv_aliases.add(bound)
                        if not is_env_allowed:
                            violations.append(
                                BoundaryViolation(
                                    rel_path=norm_rel,
                                    line=node.lineno,
                                    rule="env_access",
                                    detail="Forbidden import 'from os import getenv' outside allowlisted config modules.",
                                )
                            )
            if not is_net_gateway:
                candidates = [mod] + [f"{mod}.{a.name}" for a in node.names]
                flagged = sorted({c for c in candidates if _is_network_module(c, policy.network_modules)})
                for bad_mod in flagged:
                    violations.append(
                        BoundaryViolation(
                            rel_path=norm_rel,
                            line=node.lineno,
                            rule="network_import",
                            detail=f"Forbidden network import '{bad_mod}' outside allowlisted gateway modules.",
                        )
                    )

    # Second pass: inspect dynamic imports, os.environ/getenv usage, and URL host literals
    for node in ast.walk(tree):
        # Dynamic __import__("...") or importlib.import_module("...")
        if (
            not is_net_gateway
            and isinstance(node, ast.Call)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            fn = node.func
            fn_name = (
                fn.id
                if isinstance(fn, ast.Name)
                else fn.attr
                if isinstance(fn, ast.Attribute)
                else ""
            )
            target_mod = node.args[0].value
            if fn_name in ("__import__", "import_module") and (
                target_mod in BARE_CONTAINER_MODULES
                or _is_network_module(target_mod, policy.network_modules)
            ):
                violations.append(
                    BoundaryViolation(
                        rel_path=norm_rel,
                        line=node.lineno,
                        rule="network_import",
                        detail=f"Forbidden dynamic network import {fn_name}({target_mod!r}).",
                    )
                )

        # Direct attribute access: os.environ / os.environb / os.getenv
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in os_aliases
            and node.attr in ("environ", "environb", "getenv")
        ):
            if not is_env_allowed:
                violations.append(
                    BoundaryViolation(
                        rel_path=norm_rel,
                        line=node.lineno,
                        rule="env_access",
                        detail=f"Forbidden '{node.value.id}.{node.attr}' access outside allowlisted config modules.",
                    )
                )

        # Env key allowlist check on os.getenv("KEY") or os.environ.get("KEY") or environ["KEY"]
        if is_env_allowed and policy.allowed_env_keys is not None:
            env_key: str | None = None
            if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                fn = node.func
                if (
                    isinstance(fn, ast.Name)
                    and fn.id in getenv_aliases
                ) or (
                    isinstance(fn, ast.Attribute)
                    and fn.attr == "getenv"
                    and isinstance(fn.value, ast.Name)
                    and fn.value.id in os_aliases
                ) or (
                    isinstance(fn, ast.Attribute)
                    and fn.attr in ("get", "pop")
                    and (
                        (
                            isinstance(fn.value, ast.Attribute)
                            and fn.value.attr in ("environ", "environb")
                            and isinstance(fn.value.value, ast.Name)
                            and fn.value.value.id in os_aliases
                        )
                        or (isinstance(fn.value, ast.Name) and fn.value.id in env_obj_aliases)
                    )
                ):
                    env_key = node.args[0].value
            elif (
                isinstance(node, ast.Subscript)
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
            ):
                val = node.value
                if (
                    isinstance(val, ast.Attribute)
                    and val.attr in ("environ", "environb")
                    and isinstance(val.value, ast.Name)
                    and val.value.id in os_aliases
                ) or (isinstance(val, ast.Name) and val.id in env_obj_aliases):
                    env_key = node.slice.value
            if env_key is not None and env_key not in policy.allowed_env_keys:
                violations.append(
                    BoundaryViolation(
                        rel_path=norm_rel,
                        line=node.lineno,
                        rule="env_key",
                        detail=f"Environment variable {env_key!r} is not in allowed_env_keys.",
                    )
                )

        # URL host literal audit
        if (
            policy.enforce_url_hosts
            and isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "://" in node.value
        ):
            permitted_hosts = {h.lower() for h in (policy.allowed_hosts | policy.benign_hosts)}
            for raw_host in URL_HOST_RE.findall(node.value):
                host = _normalize_host(raw_host)
                if not host or "{" in host or "}" in host:
                    continue
                if host not in permitted_hosts:
                    violations.append(
                        BoundaryViolation(
                            rel_path=norm_rel,
                            line=node.lineno,
                            rule="url_host",
                            detail=f"Unapproved URL host literal {host!r}.",
                        )
                    )

    violations.sort(key=lambda v: (v.rel_path, v.line, v.rule, v.detail))
    return violations


def _iter_python_files(root: Path, excluded_dirs: frozenset[str]) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        rel_parts = path.relative_to(root).parts
        if any(part in excluded_dirs for part in rel_parts):
            continue
        files.append(path)
    return files


def audit_package_boundaries(
    package_root: Path | str,
    policy: BoundaryPolicy,
    *,
    extra_sources: Mapping[str, str] | None = None,
) -> BoundaryReport:
    """Audit all `.py` files under `package_root` (and optional in-memory sources)."""
    root = Path(package_root).resolve()
    scanned: list[str] = []
    violations: list[BoundaryViolation] = []

    if root.is_dir():
        for py_path in _iter_python_files(root, policy.excluded_dirs):
            rel = py_path.relative_to(root).as_posix()
            scanned.append(rel)
            src = py_path.read_text(encoding="utf-8")
            violations.extend(scan_source_boundaries(src, rel, policy))

    if extra_sources:
        for rel, src in sorted(extra_sources.items()):
            scanned.append(rel)
            violations.extend(scan_source_boundaries(src, rel, policy))

    return BoundaryReport(
        files_scanned=tuple(sorted(scanned)),
        violations=tuple(violations),
    )
