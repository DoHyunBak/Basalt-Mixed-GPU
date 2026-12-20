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
import subprocess
import sys

_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", ".pytest_cache"}
_IMAGE_METADATA_SUFFIXES = {".jpg", ".jpeg", ".png"}
_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_PNG_META_CHUNKS = {b"eXIf", b"tEXt", b"iTXt", b"zTXt"}
_BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".ico", ".bmp",
    ".basalt", ".gguf", ".safetensors", ".bin", ".so", ".dll",
    ".exe", ".pyc", ".zip", ".gz", ".tar", ".sqlite3", ".db",
}


def _scan_image_metadata(rel: str, path: Path) -> list[Finding]:
    """Detect embedded EXIF/GPS/XMP/IPTC/comment metadata inside JPEG and PNG files."""
    try:
        data = path.read_bytes()
    except OSError:
        return []

    found: list[str] = []

    def _add(rule: str) -> None:
        if rule not in found:
            found.append(rule)

    ext = path.suffix.lower()
    if ext in (".jpg", ".jpeg") and data.startswith(b"\xff\xd8"):
        idx = 2
        n = len(data)
        while idx < n:
            if data[idx] != 0xFF:
                break
            while idx < n and data[idx] == 0xFF:
                idx += 1
            if idx >= n:
                break
            marker = data[idx]
            idx += 1
            if marker in (0xDA, 0xD9):
                break
            if marker in (0x00, 0x01) or 0xD0 <= marker <= 0xD7:
                continue
            if idx + 2 > n:
                break
            seg_len = int.from_bytes(data[idx : idx + 2], "big")
            if seg_len < 2 or idx + seg_len > n:
                break
            if marker == 0xE1:
                _add("image_metadata_app1_exif_xmp")
            elif marker == 0xED:
                _add("image_metadata_app13_iptc")
            elif marker == 0xFE:
                _add("image_metadata_jpeg_comment")
            idx += seg_len
    elif ext == ".png" and data.startswith(_PNG_SIG):
        idx = 8
        n = len(data)
        while idx + 8 <= n:
            length = int.from_bytes(data[idx : idx + 4], "big")
            chunk_type = data[idx + 4 : idx + 8]
            if chunk_type in _PNG_META_CHUNKS:
                _add("image_metadata_png_text_or_exif")
            next_idx = idx + 12 + length
            if next_idx > n or chunk_type == b"IEND":
                break
            idx = next_idx

    return [Finding(rel, 0, rule) for rule in found]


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
    (
        "extended_provider_token",
        re.compile(
            r"(?:\bgho" + r"_[A-Za-z0-9]{20,}"
            r"|\bghu" + r"_[A-Za-z0-9]{20,}"
            r"|\bghs" + r"_[A-Za-z0-9]{20,}"
            r"|\bghr" + r"_[A-Za-z0-9]{20,}"
            r"|\bglpat" + r"-[A-Za-z0-9_-]{20,}"
            r"|\bAIza" + r"[0-9A-Za-z_-]{35}\b"
            r"|\bxox[baprs]" + r"-[A-Za-z0-9-]{10,}"
            r"|\bsk_live" + r"_[A-Za-z0-9]{16,}"
            r"|\brk_live" + r"_[A-Za-z0-9]{16,})"
        ),
    ),
    (
        "auth_header_or_basic_url",
        re.compile(
            r"(?:Authorization:\s*(?:Bearer" + r"|Basic)\s+[A-Za-z0-9._~+/=-]{16,}"
            r"|https?://[^/\s:@]+:[^/\s@]+@)",
            re.IGNORECASE,
        ),
    ),
    (
        "ssh_key_material",
        re.compile(r"\bssh-(?:rsa|ed25519)\s+" + r"AAAA[0-9A-Za-z+/=]{20,}"),
    ),
    (
        "private_or_tailscale_ipv6",
        re.compile(
            r"(?:\bfd7a" + r":115c:a1e0:[0-9a-f:]+\b"
            r"|\bfe80" + r":[0-9a-f:]+\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "bidi_trojan_source",
        re.compile(r"[\u202a-\u202e\u2066-\u2069]"),
    ),
)

_HANJA_RULE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_ALLOWED_ENV_TEMPLATES = {".env.example", ".env.sample", ".env.template"}
_FORBIDDEN_EXACT_NAMES = {
    ".npmrc",
    ".netrc",
    "credentials.json",
}
_FORBIDDEN_SUFFIXES = (
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".crt",
    ".der",
    ".keystore",
    ".jks",
    ".sqlite3",
    ".db",
)


def _is_forbidden_filename(name: str) -> bool:
    """Detect credential/key/DB filenames that must never enter a public repository."""
    low = name.lower()
    if low in _ALLOWED_ENV_TEMPLATES:
        return False
    if low == ".env" or low.startswith(".env."):
        return True
    if low in _FORBIDDEN_EXACT_NAMES:
        return True
    if low.endswith(_FORBIDDEN_SUFFIXES):
        return True
    if low.startswith("id_rsa") or low.startswith("id_ed25519"):
        return True
    if (low.startswith("service-account") or low.startswith("client_secret")) and low.endswith(".json"):
        return True
    return False


def _is_ko_markdown(rel: str) -> bool:
    low = rel.lower()
    return low.endswith(".ko.md") or "/ko/" in f"/{low}"


def _scan_lines(
    rel: str,
    lines: list[str],
    deny_lower: tuple[tuple[str, str], ...],
    *,
    check_ko_hanja: bool,
) -> list[Finding]:
    findings: list[Finding] = []
    for line_no, line in enumerate(lines, start=1):
        for rule_name, rx in _GENERIC_RULES:
            if rx.search(line):
                findings.append(Finding(rel, line_no, rule_name))
        if check_ko_hanja and _HANJA_RULE.search(line):
            findings.append(Finding(rel, line_no, "hanja_in_ko_md"))
        lowered = line.lower()
        for raw_term, norm_term in deny_lower:
            if norm_term in lowered:
                findings.append(Finding(rel, line_no, f"extra_deny:{raw_term}"))
    return findings


def scan_root(root: Path, *, extra_deny: tuple[str, ...] = ()) -> tuple[int, list[Finding]]:
    """Scan all text files (and forbidden filenames including binaries) under `root`."""
    findings: list[Finding] = []
    files_scanned = 0
    deny_lower = tuple((term, term.lower()) for term in extra_deny if term)

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in _SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        rel = path.relative_to(root).as_posix()
        if _is_forbidden_filename(path.name):
            findings.append(Finding(rel, 0, "forbidden_secret_filename"))
        if path.suffix.lower() in _IMAGE_METADATA_SUFFIXES:
            files_scanned += 1
            findings.extend(_scan_image_metadata(rel, path))
            continue
        if path.suffix.lower() in _BINARY_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue

        files_scanned += 1
        findings.extend(
            _scan_lines(rel, text.splitlines(), deny_lower, check_ko_hanja=_is_ko_markdown(rel))
        )

    return files_scanned, findings


def scan_git_history(root: Path, *, extra_deny: tuple[str, ...] = ()) -> tuple[int, list[Finding]]:
    """Scan Git commit metadata and full patch history under `root` for leaked secrets or PII."""
    if not (root / ".git").exists():
        return 0, []

    deny_lower = tuple((term, term.lower()) for term in extra_deny if term)
    findings: list[Finding] = []

    meta_proc = subprocess.run(
        ["git", "-C", str(root), "log", "--all", "--format=%H%x09%an%x09%ae%x09%cn%x09%ce%x09%s"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if meta_proc.returncode != 0:
        if "does not have any commits yet" in (meta_proc.stderr or "").lower():
            return 0, []
        raise RuntimeError(f"git log metadata scan failed: {meta_proc.stderr.strip()}")

    meta_lines = [line for line in meta_proc.stdout.splitlines() if line.strip()]
    for line in meta_lines:
        parts = line.split("\t", 1)
        commit_hash = parts[0][:10]
        payload = parts[1] if len(parts) > 1 else line
        findings.extend(
            _scan_lines(f"git:meta:{commit_hash}", [payload], deny_lower, check_ko_hanja=False)
        )

    patch_proc = subprocess.run(
        ["git", "-C", str(root), "log", "--all", "-p", "--no-color"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if patch_proc.returncode != 0:
        raise RuntimeError(f"git log patch scan failed: {patch_proc.stderr.strip()}")

    current_path = "unknown"
    seen_forbidden: set[str] = set()
    content_line = 0
    for raw_line in patch_proc.stdout.splitlines():
        if raw_line.startswith("diff --git "):
            current_path = "unknown"
            content_line = 0
            continue
        if raw_line.startswith("--- a/"):
            old_p = raw_line[6:].strip()
            if old_p != "/dev/null":
                current_path = old_p
            continue
        if raw_line.startswith("+++ b/"):
            new_p = raw_line[6:].strip()
            if new_p != "/dev/null":
                current_path = new_p
            if current_path != "unknown" and current_path not in seen_forbidden:
                if _is_forbidden_filename(Path(current_path).name):
                    seen_forbidden.add(current_path)
                    findings.append(Finding(f"git:history:{current_path}", 0, "forbidden_secret_filename"))
            continue
        if raw_line.startswith(("index ", "@@ ", "commit ", "Author:", "Date:", "new file mode ", "deleted file mode ")):
            continue
        if raw_line[:1] in ("+", "-", " "):
            content_line += 1
            body = raw_line[1:]
            label = f"git:history:{current_path}"
            for item in _scan_lines(label, [body], deny_lower, check_ko_hanja=_is_ko_markdown(current_path)):
                findings.append(Finding(label, content_line, item.rule))

    return len(meta_lines), findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a repository tree for public-push privacy/secret leaks")
    parser.add_argument("--root", default=".", help="Repository root to scan")
    parser.add_argument("--extra-deny", action="append", default=[], help="Extra case-insensitive forbidden substring")
    parser.add_argument("--git-history", action="store_true", help="Also scan all Git commit metadata and patch history")
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"[audit error] directory not found: {root}", file=sys.stderr)
        return 2

    deny = tuple(args.extra_deny)
    files_scanned, findings = scan_root(root, extra_deny=deny)
    commits_scanned = 0
    if args.git_history:
        try:
            commits_scanned, hist_findings = scan_git_history(root, extra_deny=deny)
        except RuntimeError as exc:
            print(f"[audit error] {exc}", file=sys.stderr)
            return 2
        findings.extend(hist_findings)

    history_note = f", {commits_scanned} commit(s)" if args.git_history else ""
    if findings:
        print(
            f"[audit fail] scanned {files_scanned} file(s){history_note}, {len(findings)} finding(s):",
            file=sys.stderr,
        )
        for item in findings:
            print(f" - {item.rel_path}:{item.line_no} [{item.rule}]", file=sys.stderr)
        return 1

    print(f"[audit ok] scanned {files_scanned} file(s){history_note}, 0 findings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
