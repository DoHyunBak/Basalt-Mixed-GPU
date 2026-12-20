#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 DoHyunBak (Basalt-Mixed-GPU)
"""OpenAI-compatible SSE streaming benchmark for mixed-GPU LLM servers.

Measures TTFT, wall time, prefill throughput, decode throughput, warm KV-cache
TTFT, and optional peak GPU VRAM (via `nvidia-smi` without printing GPU UUIDs).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.parse
import urllib.request

DEFAULT_BUCKETS = ("short", "code", "4k", "16k", "64k", "128k", "256k", "128k_warm")
_BUCKET_TARGETS: dict[str, int] = {
    "4k": 4096,
    "16k": 16384,
    "64k": 65536,
    "128k": 131072,
    "256k": 262144,
    "128k_warm": 131072,
}


def build_context_prompt(target_tokens: int, seed_tag: str) -> str:
    """Build a deterministic filler prompt approximating `target_tokens` (~4 chars/token)."""
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    line = (
        f"[{seed_tag}] System architecture log entry: mixed-precision matrix block validated "
        "across split pipeline stages with deterministic checksum verification.\n"
    )
    target_chars = max(len(line), target_tokens * 4)
    repeats = max(1, (target_chars + len(line) - 1) // len(line))
    body = (line * repeats)[:target_chars]
    return (
        f"Reference log ({seed_tag}):\n{body}\n"
        "Respond in one concise sentence confirming the reference tag above."
    )


def _prompt_for_bucket(bucket: str) -> str:
    if bucket == "short":
        return "Greet the reader in two concise sentences and state one benefit of layer splitting."
    if bucket == "code":
        return (
            "Write a clean Python dataclass `GpuSplitPlan` with fields `main_layers`, "
            "`secondary_layers`, and `kv_format`, plus a one-line JSON example."
        )
    if bucket in _BUCKET_TARGETS:
        seed = "ctx-128k-shared" if bucket in ("128k", "128k_warm") else f"ctx-{bucket}"
        return build_context_prompt(_BUCKET_TARGETS[bucket], seed)
    raise ValueError(f"Unsupported bucket: {bucket}")


def parse_sse_line(line: str) -> dict[str, Any] | None:
    """Parse one `data: ...` SSE line into a dict, returning None for comments, blanks, or [DONE]."""
    stripped = line.strip()
    if not stripped or not stripped.startswith("data:"):
        return None
    payload = stripped[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    obj = json.loads(payload)
    return obj if isinstance(obj, dict) else None


def _has_output_token(chunk: dict[str, Any]) -> bool:
    choices = chunk.get("choices") or []
    if not choices:
        return False
    delta = (choices[0] or {}).get("delta") or {}
    return bool(delta.get("content") or delta.get("reasoning_content"))


def aggregate_sse_chunks(
    chunks: list[dict[str, Any]],
    t_start: float,
    chunk_times: list[float],
) -> dict[str, Any]:
    """Compute TTFT, wall duration, prefill t/s, and decode t/s from parsed SSE chunks."""
    if len(chunks) != len(chunk_times):
        raise ValueError("chunks and chunk_times must have identical lengths")
    first_tok_time: float | None = None
    last_time = chunk_times[-1] if chunk_times else t_start
    usage: dict[str, Any] = {}
    est_tokens = 0
    for chunk, ts in zip(chunks, chunk_times):
        if _has_output_token(chunk):
            if first_tok_time is None:
                first_tok_time = ts
            est_tokens += 1
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]

    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or est_tokens)
    wall_s = max(0.0, last_time - t_start)
    ttft_s = max(0.0, (first_tok_time - t_start) if first_tok_time is not None else wall_s)
    decode_s = max(1e-6, (last_time - first_tok_time)) if first_tok_time is not None else 0.0
    prefill_tps = (prompt_tokens / ttft_s) if (prompt_tokens > 0 and ttft_s > 0) else 0.0
    decode_tps = (
        ((completion_tokens - 1) / decode_s)
        if (completion_tokens > 1 and decode_s > 1e-6)
        else (completion_tokens / wall_s if (completion_tokens > 0 and wall_s > 0) else 0.0)
    )
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "ttft_s": round(ttft_s, 3),
        "wall_s": round(wall_s, 3),
        "prefill_tps": round(prefill_tps, 1),
        "decode_tps": round(decode_tps, 1),
    }


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Format benchmark result rows as a GitHub-flavored Markdown table."""
    lines = [
        "| Bucket | Prompt Tok | Comp Tok | TTFT (s) | Wall (s) | Prefill (t/s) | Decode (t/s) | Peak GPU MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        peak = row.get("peak_vram_mib")
        peak_text = "/".join(str(v) for v in peak) if peak else "-"
        lines.append(
            f"| `{row['bucket']}` | {row['prompt_tokens']} | {row['completion_tokens']} "
            f"| {row['ttft_s']:.3f} | {row['wall_s']:.3f} | {row['prefill_tps']:.1f} "
            f"| {row['decode_tps']:.1f} | {peak_text} |"
        )
    return "\n".join(lines)


class _VramSampler:
    """Poll `nvidia-smi` memory.used by numeric index (never queries GPU UUIDs)."""

    def __init__(self, enabled: bool, interval_s: float = 0.25) -> None:
        self._enabled = enabled
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._peaks: dict[int, int] = {}
        self._thread: threading.Thread | None = None

    def _sample_once(self) -> None:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode != 0:
                return
            for line in proc.stdout.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    idx, used = int(parts[0]), int(parts[1])
                    if used > self._peaks.get(idx, 0):
                        self._peaks[idx] = used
        except (OSError, subprocess.SubprocessError):
            return

    def __enter__(self) -> "_VramSampler":
        if not self._enabled:
            return self
        self._sample_once()

        def _loop() -> None:
            while not self._stop.wait(self._interval_s):
                self._sample_once()

        self._thread = threading.Thread(target=_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2)
            self._sample_once()

    def peak_list(self) -> list[int]:
        return [self._peaks[k] for k in sorted(self._peaks)]


def validate_base_url(base_url: str) -> str:
    """Restrict `--base-url` to explicit http/https URLs with a non-empty host."""
    cleaned = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported base URL (expected http:// or https://): {base_url!r}")
    return cleaned


def _detect_model(base_url: str, timeout: int) -> str:
    url = f"{validate_base_url(base_url)}/v1/models"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models returned by {url}")
    return str(models[0]["id"])


def run_bucket(
    base_url: str,
    model: str,
    bucket: str,
    *,
    max_tokens: int,
    timeout: int,
    sample_vram: bool,
) -> dict[str, Any]:
    prompt = _prompt_for_bucket(bucket)
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{validate_base_url(base_url)}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks: list[dict[str, Any]] = []
    chunk_times: list[float] = []
    t_start = time.perf_counter()
    with _VramSampler(sample_vram) as sampler:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                parsed = parse_sse_line(raw.decode("utf-8", errors="replace"))
                if parsed is not None:
                    chunks.append(parsed)
                    chunk_times.append(time.perf_counter())
    metrics = aggregate_sse_chunks(chunks, t_start, chunk_times)
    metrics["bucket"] = bucket
    if sample_vram:
        metrics["peak_vram_mib"] = sampler.peak_list()
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenAI-compatible SSE streaming benchmark")
    parser.add_argument("--base-url", default="http://127.0.0.1:18990", help="Server base URL")
    parser.add_argument("--model", default="", help="Model ID (auto-detected from /v1/models if omitted)")
    parser.add_argument("--buckets", default=",".join(DEFAULT_BUCKETS), help="Comma-separated bucket list")
    parser.add_argument("--max-tokens", type=int, default=128, help="Max completion tokens per bucket")
    parser.add_argument("--timeout", type=int, default=300, help="HTTP timeout in seconds")
    parser.add_argument("--nvidia-smi", action="store_true", help="Sample peak VRAM via nvidia-smi (no UUIDs)")
    parser.add_argument("--markdown", action="store_true", help="Print GitHub-flavored Markdown table")
    parser.add_argument("--json-out", default="", help="Optional path to save JSON results")
    args = parser.parse_args(argv)

    buckets = [b.strip() for b in args.buckets.split(",") if b.strip()]
    if not buckets:
        print("[error] empty --buckets list", file=sys.stderr)
        return 2
    model = args.model.strip() or _detect_model(args.base_url, timeout=min(args.timeout, 15))
    rows = [
        run_bucket(
            args.base_url,
            model,
            bucket,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            sample_vram=args.nvidia_smi,
        )
        for bucket in buckets
    ]
    if args.markdown:
        print(format_markdown_table(rows))
    else:
        print(json.dumps({"model": model, "results": rows}, indent=2))
    if args.json_out:
        out_path = args.json_out
        with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({"model": model, "results": rows}, fh, indent=2)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
