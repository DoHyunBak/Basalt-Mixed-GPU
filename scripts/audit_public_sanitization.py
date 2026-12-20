#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 DoHyunBak (Basalt-Mixed-GPU)
"""Reusable pre-push sanitization gate for public repositories.

Scans text files for generic privacy/secret leaks (private/Tailscale IPv4, ts.net domains,
NVIDIA GPU UUIDs, real OS user home directories, MAC addresses, non-example emails,
common token/key prefixes, and Hanja characters in `*.ko.md` / `*/ko/*.md` Korean docs).

Extra repository-specific deny terms can be passed via repeatable `--extra-deny`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys

_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", ".pytest_cache"}
_BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".ico", ".bmp",
    ".basalt", ".gguf", ".safetensors", ".bin", ".so", ".dll",
    ".exe", ".pyc", ".zip", ".gz", ".tar", ".sqlite3", ".db",
}


@dataclass(frozen=True)
class Finding:
    rel_path: str
    line_no: int
    rule: str


_GENERIC_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "private_or_tailscale_ipv4",
        re.compile(
            r"(?<![\d.])(?:"
            r"100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
            r"|192\.168\.\d{1,3}\.\d{1,3}"
            r"|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
            r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
            r")(?![\d.])"
        ),
    ),
    (
        "tailscale_domain",
        re.compile(r"\b[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.ts" + r"\.net\b", re.IGNORECASE),
    ),
    (
        "gpu_uuid",
        re.compile(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"),
    ),
    (
        "unix_home_path",
        re.compile(r"/home/(?!user\b|\[user\]|<user>)[A-Za-z0-9._-]+"),
    ),
    (
        "windows_user_path",
        re.compile(r"[A-Za-z]:[/\\]Users[/\\](?!user\b|\[user\]|<user>)[A-Za-z0-9._-]+"),
    ),
    (
        "mac_address",
        re.compile(r"(?<![0-9A-Fa-f:])(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}(?![0-9A-Fa-f:])"),
    ),
    (
        "email_address",
        re.compile(
            r"\b[A-Za-z0-9._%+-]+@(?!(?:example\.com|users\.noreply\.github\.com)\b)"
            r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
        ),
    ),
    (
        "api_or_private_key",
        re.compile(
            r"(?:\bsk" + r"-[A-Za-z0-9_-]{20,}"
            r"|\bghp" + r"_[A-Za-z0-9]{20,}"
            r"|\bgithub_pat" + r"_[A-Za-z0-9_]{20,}"
            r"|\bAKIA" + r"[0-9A-Z]{16}\b"
            r"|\bhf" + r"_[A-Za-z0-9]{20,}"
            r"|-----BEGIN [A-Z ]*PRIVATE " + r"KEY-----)"
        ),
    ),
    (
        "windows_local_path",
        re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\(?:" + r"dev|tools|security)\b", re.IGNORECASE),
    ),
    (
        "google_private_url",
        re.compile(r"https?://(?:docs|drive)\.google" + r"\.com/", re.IGNORECASE),
    ),
    (
        "korean_phone_or_rrn",
        re.compile(r"(?:\b01[016789]-\d{3,4}-\d{4}\b|\b\d{6}-[1-4]\d{6}\b)"),
    ),
)

_HANJA_RULE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def scan_root(root: Path, *, extra_deny: tuple[str, ...] = ()) -> tuple[int, list[Finding]]:
    """Scan all text files under `root` and return `(files_scanned, findings)`."""
    findings: list[Finding] = []
    files_scanned = 0
    deny_lower = tuple((term, term.lower()) for term in extra_deny if term)

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in _SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        if path.suffix.lower() in _BINARY_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue

        files_scanned += 1
        rel = path.relative_to(root).as_posix()
        is_ko_md = rel.lower().endswith(".ko.md") or "/ko/" in f"/{rel.lower()}"

        for line_no, line in enumerate(text.splitlines(), start=1):
            for rule_name, rx in _GENERIC_RULES:
                if rx.search(line):
                    findings.append(Finding(rel, line_no, rule_name))
            if is_ko_md and _HANJA_RULE.search(line):
                findings.append(Finding(rel, line_no, "hanja_in_ko_md"))
            lowered = line.lower()
            for raw_term, norm_term in deny_lower:
                if norm_term in lowered:
                    findings.append(Finding(rel, line_no, f"extra_deny:{raw_term}"))

    return files_scanned, findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a repository tree for public-push privacy/secret leaks")
    parser.add_argument("--root", default=".", help="Repository root to scan")
    parser.add_argument("--extra-deny", action="append", default=[], help="Extra case-insensitive forbidden substring")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"[audit error] directory not found: {root}", file=sys.stderr)
        return 2

    files_scanned, findings = scan_root(root, extra_deny=tuple(args.extra_deny))
    if findings:
        print(f"[audit fail] scanned {files_scanned} file(s), {len(findings)} finding(s):", file=sys.stderr)
        for item in findings:
            print(f" - {item.rel_path}:{item.line_no} [{item.rule}]", file=sys.stderr)
        return 1

    print(f"[audit ok] scanned {files_scanned} file(s), 0 findings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
