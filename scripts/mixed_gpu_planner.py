#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 DoHyunBak (Basalt-Mixed-GPU)
"""Zero-dependency VRAM/RAM fit planner and Basalt v2 JSON config generator for mixed GPUs.

Models Blackwell (sm_120/sm_121) primary GPUs paired with Ampere (sm_80/sm_86),
Ada Lovelace (sm_89), Hopper (sm_90), or Blackwell secondary GPUs (2-card or 3+-card),
calibrated against measured RTX 5070 12GB + RTX 3060 12GB runs (basalt v0.10.0, build a4cfc94f79).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Any

MUSE_WEIGHTS_GIB = 16.33  # 14.59 GiB dense base + 1.74 GiB DFlash-2 drafter
QWEN4_PACK_GIB = 32.02
QWEN4_RESIDENT_EXPERTS_GIB = 16.0
VISION_ROOM_GIB = 0.78
FP8_12B_PACK_GIB = 13.40
_GPU_SHARE_RX = re.compile(r"^\d+(?:\.\d+)?(?:,\d+(?:\.\d+)?)+$")

ARCH_CATALOG: dict[str, dict[str, str]] = {
    "sm_120": {"family": "Blackwell", "split_code": "", "peer_flag": "NATIVE", "status": "native"},
    "sm_121": {"family": "Blackwell", "split_code": "", "peer_flag": "NATIVE", "status": "native"},
    "sm_80": {"family": "Ampere Datacenter", "split_code": "80", "peer_flag": "PEER_AMPERE", "status": "compatible"},
    "sm_86": {"family": "Ampere", "split_code": "86", "peer_flag": "PEER_AMPERE", "status": "compatible"},
    "sm_89": {"family": "Ada Lovelace", "split_code": "89", "peer_flag": "PEER_ADA", "status": "compatible"},
    "sm_90": {"family": "Hopper", "split_code": "90", "peer_flag": "NONE", "status": "compatible"},
    "sm_75": {"family": "Turing", "split_code": "", "peer_flag": "NONE", "status": "unsupported"},
}

PRESETS: dict[str, dict[str, Any]] = {
    "5070+3060": {
        "label": "RTX 5070 12GB + RTX 3060 12GB (Reference)",
        "main_arch": "sm_120",
        "main_vram_gb": 12.0,
        "sec_arch": "sm_86",
        "sec_vram_gb": 12.0,
        "host_ram_gb": 32.0,
        "provenance": "measured",
    },
    "5060ti-16g+3060": {
        "label": "RTX 5060 Ti 16GB + RTX 3060 12GB",
        "main_arch": "sm_120",
        "main_vram_gb": 16.0,
        "sec_arch": "sm_86",
        "sec_vram_gb": 12.0,
        "host_ram_gb": 32.0,
        "provenance": "architecture-compatible",
    },
    "5070ti+3060": {
        "label": "RTX 5070 Ti 16GB + RTX 3060 12GB",
        "main_arch": "sm_120",
        "main_vram_gb": 16.0,
        "sec_arch": "sm_86",
        "sec_vram_gb": 12.0,
        "host_ram_gb": 64.0,
        "provenance": "architecture-compatible",
    },
    "5070+3080-10g": {
        "label": "RTX 5070 12GB + RTX 3080 10GB",
        "main_arch": "sm_120",
        "main_vram_gb": 12.0,
        "sec_arch": "sm_86",
        "sec_vram_gb": 10.0,
        "host_ram_gb": 32.0,
        "provenance": "architecture-compatible",
    },
    "5070+3090": {
        "label": "RTX 5070 12GB + RTX 3090 24GB",
        "main_arch": "sm_120",
        "main_vram_gb": 12.0,
        "sec_arch": "sm_86",
        "sec_vram_gb": 24.0,
        "host_ram_gb": 64.0,
        "provenance": "architecture-compatible",
    },
    "5080+3090": {
        "label": "RTX 5080 16GB + RTX 3090 24GB",
        "main_arch": "sm_120",
        "main_vram_gb": 16.0,
        "sec_arch": "sm_86",
        "sec_vram_gb": 24.0,
        "host_ram_gb": 64.0,
        "provenance": "architecture-compatible",
    },
    "5090+3090": {
        "label": "RTX 5090 32GB + RTX 3090 24GB",
        "main_arch": "sm_120",
        "main_vram_gb": 32.0,
        "sec_arch": "sm_86",
        "sec_vram_gb": 24.0,
        "host_ram_gb": 64.0,
        "provenance": "architecture-compatible",
    },
    "5070+4060ti-16g": {
        "label": "RTX 5070 12GB + RTX 4060 Ti 16GB (Ada)",
        "main_arch": "sm_120",
        "main_vram_gb": 12.0,
        "sec_arch": "sm_89",
        "sec_vram_gb": 16.0,
        "host_ram_gb": 32.0,
        "provenance": "architecture-compatible",
    },
    "5080+4070ti-12g": {
        "label": "RTX 5080 16GB + RTX 4070 Ti 12GB (Ada)",
        "main_arch": "sm_120",
        "main_vram_gb": 16.0,
        "sec_arch": "sm_89",
        "sec_vram_gb": 12.0,
        "host_ram_gb": 64.0,
        "provenance": "architecture-compatible",
    },
    "5090+4090": {
        "label": "RTX 5090 32GB + RTX 4090 24GB (Ada)",
        "main_arch": "sm_120",
        "main_vram_gb": 32.0,
        "sec_arch": "sm_89",
        "sec_vram_gb": 24.0,
        "host_ram_gb": 96.0,
        "provenance": "architecture-compatible",
    },
    "5080+a100-40g": {
        "label": "RTX 5080 16GB + A100 40GB (Ampere sm_80)",
        "main_arch": "sm_120",
        "main_vram_gb": 16.0,
        "sec_arch": "sm_80",
        "sec_vram_gb": 40.0,
        "host_ram_gb": 64.0,
        "provenance": "architecture-compatible",
    },
    "5090+5070": {
        "label": "RTX 5090 32GB + RTX 5070 12GB (Native Blackwell)",
        "main_arch": "sm_120",
        "main_vram_gb": 32.0,
        "sec_arch": "sm_120",
        "sec_vram_gb": 12.0,
        "host_ram_gb": 64.0,
        "provenance": "native",
    },
    "5080+3060+3060": {
        "label": "RTX 5080 16GB + 2x RTX 3060 12GB (3-GPU)",
        "main_arch": "sm_120",
        "main_vram_gb": 16.0,
        "sec_arch": "sm_86",
        "sec_vram_gb": 12.0,
        "extra_sec_vram_gb": (12.0,),
        "extra_sec_archs": ("sm_86",),
        "host_ram_gb": 64.0,
        "provenance": "architecture-compatible",
    },
}


def _normalize_arch(raw: str) -> str:
    val = raw.strip().lower().replace(".", "")
    if val.isdigit():
        val = f"sm_{val}"
    if val not in ARCH_CATALOG:
        raise ValueError(
            f"Unsupported architecture '{raw}'. Allowed: {', '.join(sorted(ARCH_CATALOG))}."
        )
    return val


def _format_share_value(vram_gb: float, reserve_gb: float) -> str:
    usable = max(1.0, vram_gb - reserve_gb)
    if abs(usable - round(usable)) < 0.05:
        return str(int(round(usable)))
    return f"{usable:.1f}"


def _build_metadata(
    main_arch: str,
    main_vram_gb: float,
    sec_vram_list: list[float],
    sec_arch_list: list[str],
    aux_vram_gb: float,
) -> dict[str, Any]:
    total_gpus = 1 + len(sec_vram_list)
    gpu_ids = ",".join(str(i) for i in range(total_gpus))
    compose_file = (
        "docker/compose.multi-gpu-3card.yml"
        if total_gpus >= 3
        else "docker/compose.unified-router.yml"
    )
    split_codes = sorted(
        {ARCH_CATALOG[a]["split_code"] for a in sec_arch_list if ARCH_CATALOG[a]["split_code"]}
    )
    has_unsupported = any(ARCH_CATALOG[a]["status"] == "unsupported" for a in sec_arch_list)
    has_ampere_peer = any(ARCH_CATALOG[a]["peer_flag"] == "PEER_AMPERE" for a in sec_arch_list)
    has_ada_peer = any(ARCH_CATALOG[a]["peer_flag"] == "PEER_ADA" for a in sec_arch_list)

    if has_unsupported or not split_codes:
        secondary_archs = "none"
        cmake_flags = ["-DSPLIT_AMPERE=OFF", "-DPEER_AMPERE=OFF", "-DPEER_ADA=OFF"]
    else:
        secondary_archs = ";".join(split_codes)
        cmake_flags = [
            "-DSPLIT_AMPERE=ON",
            f'-DBASALT_SPLIT_ARCHS="{secondary_archs}"',
            f"-DPEER_AMPERE={'ON' if has_ampere_peer else 'OFF'}",
            f"-DPEER_ADA={'ON' if has_ada_peer else 'OFF'}",
        ]

    if has_unsupported:
        provenance = "unsupported"
    elif (
        total_gpus == 2
        and main_arch == "sm_120"
        and sec_arch_list == ["sm_86"]
        and abs(main_vram_gb - 12.0) <= 0.5
        and abs(sec_vram_list[0] - 12.0) <= 0.5
    ):
        provenance = "measured"
    elif all(ARCH_CATALOG[a]["status"] == "native" for a in sec_arch_list):
        provenance = "native"
    else:
        provenance = "architecture-compatible"

    parts = [_format_share_value(main_vram_gb, 1.0)]
    for idx, vram in enumerate(sec_vram_list):
        reserve = 1.0 + (aux_vram_gb if idx == 0 else 0.0)
        parts.append(_format_share_value(vram, reserve))
    suggested_gpu_share = ",".join(parts)

    setup_cmd = f"bash scripts/setup_mixed_gpu.sh all --secondary-archs {secondary_archs}"
    return {
        "secondary_archs": secondary_archs,
        "cmake_flags": cmake_flags,
        "setup_command": setup_cmd,
        "compose_file": compose_file,
        "gpu_ids": gpu_ids,
        "suggested_gpu_share": suggested_gpu_share,
        "provenance": provenance,
    }


def _pick_muse_profile(
    main_vram_gb: float,
    sec_vram_list: list[float],
    sec_arch_list: list[str],
    aux_vram_gb: float,
    vision: str,
) -> dict[str, Any]:
    usable_main = max(0.0, main_vram_gb - 0.5)
    usable_sec = sum(
        max(0.0, v - 0.5 - (aux_vram_gb if i == 0 else 0.0))
        for i, v in enumerate(sec_vram_list)
    )
    vision_cost = VISION_ROOM_GIB if vision == "dynamic" else 0.0
    total_free = usable_main + usable_sec - vision_cost
    warnings: list[str] = []

    unsupported = [a for a in sec_arch_list if ARCH_CATALOG[a]["status"] == "unsupported"]
    if unsupported:
        warnings.append(
            f"Secondary architecture {', '.join(unsupported)} lacks hardware BF16 MMA "
            "(mma.sync.aligned.m16n8k16 requires Compute Capability >= 8.0); split mode is unsupported."
        )
        return {
            "fits": False,
            "gpu_mode": "split",
            "kv": "nvfp4",
            "kv_pool": "full",
            "max_context": 0,
            "vram_reserve_mib": 256,
            "vision": vision,
            "estimated_kv_headroom_gib": 0.0,
            "warnings": warnings,
        }

    if len(sec_vram_list) == 1 and sec_vram_list[0] <= 12.5 and aux_vram_gb > 0.5:
        warnings.append(
            "Secondary 12 GB card has active auxiliary VRAM; evacuate aux services to CPU "
            "(0 MiB VRAM) before running Muse Glimmer 1.5 at 768K."
        )

    kv_headroom = total_free - MUSE_WEIGHTS_GIB
    if kv_headroom < 1.2:
        fits = False
        max_ctx = 0
        kv_fmt = "nvfp4"
        reserve_mib = 256
        warnings.append("Combined free VRAM is below the 16.33 GiB dense Muse + DFlash-2 footprint.")
    elif main_vram_gb >= 15.5 and max(sec_vram_list) >= 15.5 and kv_headroom >= 9.0:
        fits = True
        max_ctx = 786432
        kv_fmt = "fp8"
        reserve_mib = 512
    elif kv_headroom >= 4.2:
        fits = True
        max_ctx = 786432
        kv_fmt = "nvfp4"
        reserve_mib = 256
    elif kv_headroom >= 3.0:
        fits = True
        max_ctx = 524288
        kv_fmt = "nvfp4"
        reserve_mib = 256
    else:
        fits = True
        max_ctx = 262144
        kv_fmt = "nvfp4"
        reserve_mib = 256
        warnings.append("Tight KV headroom; keeping max-context at 262144 is recommended.")

    return {
        "fits": fits,
        "gpu_mode": "split",
        "kv": kv_fmt,
        "kv_pool": "full",
        "max_context": max_ctx,
        "vram_reserve_mib": reserve_mib,
        "vision": vision,
        "estimated_kv_headroom_gib": round(max(0.0, kv_headroom), 2),
        "warnings": warnings,
    }


def _pick_qwen4_profile(
    main_vram_gb: float,
    sec_vram_list: list[float],
    sec_arch_list: list[str],
    host_ram_gb: float,
    aux_vram_gb: float,
    mode: str,
    slots: int,
) -> dict[str, Any]:
    warnings: list[str] = []
    sec_free = sum(
        max(0.0, v - (aux_vram_gb if i == 0 else 0.0))
        for i, v in enumerate(sec_vram_list)
    )
    effective_mode = mode

    has_unsupported = any(ARCH_CATALOG[a]["status"] == "unsupported" for a in sec_arch_list)
    has_peer_capable = any(
        ARCH_CATALOG[a]["peer_flag"] in ("NATIVE", "PEER_AMPERE", "PEER_ADA")
        for a in sec_arch_list
    )
    if mode == "peer" and has_unsupported:
        effective_mode = "solo"
        warnings.append(
            "Secondary Turing (sm_75) GPU is unsupported for PEER; falling back to solo on card 0."
        )
    elif mode == "peer" and not has_peer_capable:
        effective_mode = "solo"
        warnings.append(
            "Upstream basalt v0.10.0 has no PEER_HOPPER build option; falling back to solo on card 0 "
            "for Qwen4-35B-A3B (Muse Glimmer 1.5 split remains available via BASALT_SPLIT_ARCHS=90)."
        )
    elif mode == "peer" and sec_free < 5.5:
        effective_mode = "solo"
        warnings.append(
            f"Secondary free VRAM ({sec_free:.1f} GiB) is tight for Expert-Tier PEER; falling back to solo."
        )

    if host_ram_gb < 24.0:
        ram_reserve_mib = 4096
        max_ctx = 262144
        warnings.append(
            "Host RAM is under 24 GiB; lowering max-context to 262144 avoids heavy page eviction."
        )
    elif host_ram_gb <= 34.0:
        ram_reserve_mib = 6144
        max_ctx = 524288
        warnings.append(
            "On 32 GiB class host RAM, keep total active KV across concurrent slots <= ~400K "
            "to avoid KV eviction latency cliffs."
        )
    else:
        ram_reserve_mib = 8192
        max_ctx = 524288

    peer_reserve_mib = max(1024, int(round(aux_vram_gb * 1024))) if aux_vram_gb > 0 else 2048
    if effective_mode == "peer" and sec_vram_list[0] <= 12.5 and peer_reserve_mib < 2048:
        peer_reserve_mib = 2048

    return {
        "fits": main_vram_gb >= 10.0 and host_ram_gb >= 16.0,
        "gpu_mode": effective_mode,
        "kv": "int8",
        "max_context": max_ctx,
        "slots": slots,
        "vram_reserve_mib": 384,
        "peer_reserve_mib": peer_reserve_mib if effective_mode == "peer" else 0,
        "ram_reserve_mib": ram_reserve_mib,
        "estimated_host_experts_gib": QWEN4_RESIDENT_EXPERTS_GIB,
        "warnings": warnings,
    }


def plan_mixed_gpu(
    *,
    main_vram_gb: float = 12.0,
    sec_vram_gb: float = 12.0,
    host_ram_gb: float = 32.0,
    aux_vram_gb: float = 0.0,
    vision: str = "dynamic",
    mode: str = "unified",
    slots: int = 5,
    main_arch: str = "sm_120",
    sec_arch: str = "sm_86",
    extra_sec_vram_gb: tuple[float, ...] = (),
    extra_sec_archs: tuple[str, ...] = (),
    gpu_share: str = "",
) -> dict[str, Any]:
    """Compute a recommended mixed-GPU deployment plan, build flags, and warnings."""
    if main_vram_gb <= 0 or sec_vram_gb <= 0 or host_ram_gb <= 0:
        raise ValueError("VRAM and host RAM values must be strictly positive.")
    if any(v <= 0 for v in extra_sec_vram_gb):
        raise ValueError("All extra secondary VRAM values must be strictly positive.")
    if aux_vram_gb < 0:
        raise ValueError("aux_vram_gb cannot be negative.")
    if vision not in ("dynamic", "off"):
        raise ValueError("vision must be 'dynamic' or 'off'.")
    if mode not in ("unified", "muse-split", "qwen4-peer", "qwen4-solo"):
        raise ValueError(f"Unsupported mode: {mode}")
    if not 1 <= int(slots) <= 8:
        raise ValueError("slots must be between 1 and 8.")

    norm_main = _normalize_arch(main_arch)
    if norm_main not in ("sm_120", "sm_121"):
        raise ValueError(f"Primary card must be Blackwell (sm_120 or sm_121), got '{main_arch}'.")
    norm_sec = _normalize_arch(sec_arch)
    sec_vram_list = [float(sec_vram_gb), *(float(v) for v in extra_sec_vram_gb)]
    if extra_sec_archs and len(extra_sec_archs) != len(extra_sec_vram_gb):
        raise ValueError("extra_sec_archs length must match extra_sec_vram_gb length.")
    norm_extra_archs = [_normalize_arch(a) for a in extra_sec_archs] if extra_sec_archs else [norm_sec] * len(extra_sec_vram_gb)
    sec_arch_list = [norm_sec, *norm_extra_archs]

    total_gpus = 1 + len(sec_vram_list)
    clean_share = gpu_share.strip()
    if clean_share:
        if not _GPU_SHARE_RX.fullmatch(clean_share):
            raise ValueError("gpu_share must be comma-separated positive numbers like '11,10' or '15,11,11'.")
        share_vals = [float(tok) for tok in clean_share.split(",")]
        if len(share_vals) != total_gpus or any(v <= 0 for v in share_vals):
            raise ValueError(f"gpu_share must provide exactly {total_gpus} positive numbers.")

    build = _build_metadata(norm_main, float(main_vram_gb), sec_vram_list, sec_arch_list, float(aux_vram_gb))
    muse = _pick_muse_profile(float(main_vram_gb), sec_vram_list, sec_arch_list, float(aux_vram_gb), vision)
    qwen_target = "solo" if mode == "qwen4-solo" else "peer"
    qwen = _pick_qwen4_profile(
        float(main_vram_gb),
        sec_vram_list,
        sec_arch_list,
        float(host_ram_gb),
        float(aux_vram_gb),
        qwen_target,
        int(slots),
    )

    warnings: list[str] = []
    if mode in ("unified", "muse-split"):
        warnings.extend(muse["warnings"])
    if mode in ("unified", "qwen4-peer", "qwen4-solo"):
        warnings.extend(qwen["warnings"])
    if build["provenance"] == "architecture-compatible":
        warnings.append(
            "This GPU combination is architecture-compatible (unbenchmarked); verify live throughput with benchmarks/stream_bench.py."
        )

    fp8_12b_note = (
        f"Dense FP8 12B packs (~{FP8_12B_PACK_GIB:.2f} GiB) exceed a single 12 GB card "
        "(measured OOM at blk.47.ffn_gate); use 16 GB+ main VRAM or FP4 quantization."
        if main_vram_gb < 15.0
        else f"Main VRAM ({main_vram_gb:.1f} GiB) can accommodate dense FP8 12B packs (~{FP8_12B_PACK_GIB:.2f} GiB)."
    )

    return {
        "inputs": {
            "main_arch": norm_main,
            "main_vram_gb": float(main_vram_gb),
            "sec_arch": norm_sec,
            "sec_vram_gb": float(sec_vram_gb),
            "extra_sec_vram_gb": [float(v) for v in extra_sec_vram_gb],
            "extra_sec_archs": norm_extra_archs,
            "host_ram_gb": float(host_ram_gb),
            "aux_vram_gb": float(aux_vram_gb),
            "vision": vision,
            "mode": mode,
            "slots": int(slots),
            "gpu_share": clean_share,
        },
        "build": build,
        "muse_glimmer_1_5": muse,
        "qwen4_35b_a3b": qwen,
        "single_card_fp8_12b_note": fp8_12b_note,
        "warnings": list(dict.fromkeys(warnings)),
    }


def emit_basalt_config(plan: dict[str, Any]) -> dict[str, Any]:
    """Emit a Basalt v2 JSON configuration dictionary matching the computed plan."""
    mode = plan["inputs"]["mode"]
    gpu_ids = plan["build"]["gpu_ids"]
    clean_share = plan["inputs"].get("gpu_share", "")
    muse = plan["muse_glimmer_1_5"]
    qwen = plan["qwen4_35b_a3b"]
    models: list[dict[str, Any]] = []

    if mode in ("unified", "qwen4-peer", "qwen4-solo"):
        q_entry: dict[str, Any] = {
            "alias": "Qwen4-35B-A3B",
            "model": "/models/Qwen4-35B-A3B-NVFP4.basalt",
            "gpu": gpu_ids if qwen["gpu_mode"] == "peer" else "0",
            "kv": qwen["kv"],
            "max-context": qwen["max_context"],
            "vision": plan["inputs"]["vision"],
            "vram-reserve-mib": qwen["vram_reserve_mib"],
            "script-filter": "auto",
            "conversation-cache-dir": "/cache/Qwen4-35B-A3B",
        }
        if qwen["gpu_mode"] == "peer":
            q_entry["gpu-mode"] = "peer"
        models.append(q_entry)

    if mode in ("unified", "muse-split"):
        main_muse: dict[str, Any] = {
            "alias": "Muse-Glimmer-1.5",
            "model": "/models/Muse-Glimmer-1.5-30B-NVFP4.basalt",
            "gpu": gpu_ids,
            "gpu-mode": "split",
            "kv": muse["kv"],
            "kv-pool": muse["kv_pool"],
            "max-context": muse["max_context"],
            "max-running": 1,
            "vision": muse["vision"],
            "vram-reserve-mib": muse["vram_reserve_mib"],
            "reasoning-effort": "high",
            "conversation-cache-dir": "/cache/Muse-Glimmer-1.5",
        }
        worker_muse: dict[str, Any] = {
            "alias": "Muse-Glimmer-1.5-workers",
            "model": "/models/Muse-Glimmer-1.5-30B-NVFP4.basalt",
            "gpu": gpu_ids,
            "gpu-mode": "split",
            "kv": muse["kv"],
            "kv-pool": muse["kv_pool"],
            "max-context": min(262144, muse["max_context"]),
            "max-running": 4,
            "vision": "off",
            "vram-reserve-mib": muse["vram_reserve_mib"],
            "reasoning-effort": "high",
            "temperature": 0.6,
            "conversation-cache-dir": "/cache/Muse-Glimmer-1.5-workers",
        }
        if clean_share:
            main_muse["gpu-share"] = clean_share
            worker_muse["gpu-share"] = clean_share
        models.extend([main_muse, worker_muse])

    engine: dict[str, Any] = {
        "stall-seconds": 180,
        "vram-reserve-mib": muse["vram_reserve_mib"] if mode in ("unified", "muse-split") else qwen["vram_reserve_mib"],
    }
    server: dict[str, Any] = {
        "host": "0.0.0.0",
        "port": 18990,
        "totals-file": "none",
        "health-loading": "503",
        "max-loaded-models": 1,
    }
    if mode in ("unified", "qwen4-peer", "qwen4-solo"):
        engine["ple-io"] = "direct"
        engine["resident-experts"] = True
        engine["ram-reserve-mib"] = qwen["ram_reserve_mib"]
        if qwen["gpu_mode"] == "peer":
            engine["peer-reserve-mib"] = qwen["peer_reserve_mib"]
        server["parallel"] = qwen["slots"]

    return {
        "version": 2,
        "models": models,
        "engine": engine,
        "server": server,
    }


def _format_text(plan: dict[str, Any]) -> str:
    inp = plan["inputs"]
    bld = plan["build"]
    muse = plan["muse_glimmer_1_5"]
    qwen = plan["qwen4_35b_a3b"]
    sec_desc = [f"{inp['sec_vram_gb']} GB {inp['sec_arch']}"]
    for v, a in zip(inp["extra_sec_vram_gb"], inp["extra_sec_archs"]):
        sec_desc.append(f"{v} GB {a}")
    lines = [
        f"Mixed-GPU Plan ({inp['main_vram_gb']} GB {inp['main_arch']} + {' + '.join(sec_desc)}, "
        f"RAM {inp['host_ram_gb']} GB, aux {inp['aux_vram_gb']} GB, mode={inp['mode']}, status={bld['provenance']})",
        f"- Build command:    {bld['setup_command']}",
        f"- CMake flags:      {' '.join(bld['cmake_flags'])}",
        f"- Compose file:     {bld['compose_file']} (gpu={bld['gpu_ids']}, suggested gpu-share={bld['suggested_gpu_share']})",
        f"- Muse Glimmer 1.5: fits={muse['fits']}, mode={muse['gpu_mode']}, kv={muse['kv']}, "
        f"max-context={muse['max_context']}, reserve={muse['vram_reserve_mib']} MiB, vision={muse['vision']}",
        f"- Qwen4-35B-A3B:    fits={qwen['fits']}, mode={qwen['gpu_mode']}, kv={qwen['kv']}, "
        f"max-context={qwen['max_context']}, slots={qwen['slots']}, ram-reserve={qwen['ram_reserve_mib']} MiB",
        f"- 12B FP8 note:     {plan['single_card_fp8_12b_note']}",
    ]
    if plan["warnings"]:
        lines.append("Warnings:")
        for w in plan["warnings"]:
            lines.append(f"  * {w}")
    return "\n".join(lines)


def _run_self_test() -> int:
    p1 = plan_mixed_gpu(main_vram_gb=12, sec_vram_gb=12, host_ram_gb=32, aux_vram_gb=0, mode="unified")
    assert p1["muse_glimmer_1_5"]["max_context"] == 786432
    assert p1["muse_glimmer_1_5"]["kv"] == "nvfp4"
    assert p1["build"]["provenance"] == "measured"
    cfg1 = emit_basalt_config(p1)
    assert cfg1["version"] == 2
    assert [m["alias"] for m in cfg1["models"]] == [
        "Qwen4-35B-A3B",
        "Muse-Glimmer-1.5",
        "Muse-Glimmer-1.5-workers",
    ]
    assert "gpu-share" not in cfg1["models"][1]

    p2 = plan_mixed_gpu(main_vram_gb=12, sec_vram_gb=12, host_ram_gb=32, aux_vram_gb=2.0, mode="unified")
    assert p2["qwen4_35b_a3b"]["gpu_mode"] == "peer"
    assert any("evacuate aux" in w.lower() for w in p2["muse_glimmer_1_5"]["warnings"])

    p3 = plan_mixed_gpu(main_vram_gb=16, sec_vram_gb=24, host_ram_gb=64, aux_vram_gb=0, mode="muse-split")
    assert p3["muse_glimmer_1_5"]["kv"] == "fp8"
    assert "can accommodate" in p3["single_card_fp8_12b_note"]

    ada_preset = PRESETS["5090+4090"]
    p_ada = plan_mixed_gpu(
        main_arch=ada_preset["main_arch"],
        main_vram_gb=ada_preset["main_vram_gb"],
        sec_arch=ada_preset["sec_arch"],
        sec_vram_gb=ada_preset["sec_vram_gb"],
        host_ram_gb=ada_preset["host_ram_gb"],
    )
    assert p_ada["build"]["secondary_archs"] == "89"
    assert "-DPEER_ADA=ON" in p_ada["build"]["cmake_flags"]
    assert p_ada["muse_glimmer_1_5"]["kv"] == "fp8"
    assert p_ada["build"]["provenance"] == "architecture-compatible"

    p_3g = plan_mixed_gpu(
        main_arch="sm_120",
        main_vram_gb=16,
        sec_arch="sm_86",
        sec_vram_gb=12,
        extra_sec_vram_gb=(12.0,),
        extra_sec_archs=("sm_86",),
        host_ram_gb=64,
        gpu_share="15,11,11",
    )
    assert p_3g["build"]["gpu_ids"] == "0,1,2"
    assert p_3g["build"]["compose_file"] == "docker/compose.multi-gpu-3card.yml"
    cfg_3g = emit_basalt_config(p_3g)
    assert cfg_3g["models"][1]["gpu"] == "0,1,2"
    assert cfg_3g["models"][1]["gpu-share"] == "15,11,11"

    p_bw = plan_mixed_gpu(main_vram_gb=32, sec_vram_gb=12, sec_arch="sm_120", host_ram_gb=64)
    assert p_bw["build"]["secondary_archs"] == "none"
    assert "-DSPLIT_AMPERE=OFF" in p_bw["build"]["cmake_flags"]

    p_hop = plan_mixed_gpu(main_vram_gb=32, sec_vram_gb=80, sec_arch="sm_90", host_ram_gb=128)
    assert p_hop["muse_glimmer_1_5"]["fits"] is True
    assert p_hop["build"]["secondary_archs"] == "90"
    assert p_hop["qwen4_35b_a3b"]["gpu_mode"] == "solo"

    p_tur = plan_mixed_gpu(main_vram_gb=12, sec_vram_gb=11, sec_arch="sm_75", host_ram_gb=32)
    assert p_tur["muse_glimmer_1_5"]["fits"] is False
    assert p_tur["qwen4_35b_a3b"]["gpu_mode"] == "solo"
    assert any("BF16 MMA" in w for w in p_tur["warnings"])

    for bad_kwargs in (
        {"main_vram_gb": 0, "sec_vram_gb": 12, "host_ram_gb": 32},
        {"main_vram_gb": 16, "sec_vram_gb": 12, "extra_sec_vram_gb": (12.0,), "gpu_share": "15,11"},
    ):
        try:
            plan_mixed_gpu(**bad_kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {bad_kwargs}")

    print("mixed_gpu_planner self-test: OK")
    return 0


def _list_presets() -> int:
    print("Available mixed-GPU presets:")
    for name, spec in PRESETS.items():
        extra = spec.get("extra_sec_vram_gb", ())
        extra_txt = (" + " + " + ".join(f"{v:g}GB" for v in extra)) if extra else ""
        print(
            f" - {name:<18} | {spec['main_arch']} {spec['main_vram_gb']:g}GB + "
            f"{spec['sec_arch']} {spec['sec_vram_gb']:g}GB{extra_txt} | "
            f"RAM {spec['host_ram_gb']:g}GB | [{spec['provenance']}] {spec['label']}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Mixed Blackwell + Ampere/Ada/Hopper/Blackwell VRAM/RAM planner for basalt v0.10.0"
    )
    parser.add_argument("--preset", choices=sorted(PRESETS), default="", help="Load a built-in GPU combination preset")
    parser.add_argument("--list-presets", action="store_true", help="List built-in GPU combination presets")
    parser.add_argument("--main-arch", default="sm_120", help="Primary Blackwell arch (sm_120 or sm_121)")
    parser.add_argument("--main-vram-gb", type=float, default=None)
    parser.add_argument("--sec-arch", default=None, help="Secondary arch (sm_80, sm_86, sm_89, sm_90, sm_120, sm_121, sm_75)")
    parser.add_argument("--sec-vram-gb", type=float, default=None)
    parser.add_argument("--extra-sec-vram-gb", default="", help="Comma-separated VRAM (GB) for 3rd+ secondary cards")
    parser.add_argument("--extra-sec-archs", default="", help="Comma-separated archs matching --extra-sec-vram-gb")
    parser.add_argument("--host-ram-gb", type=float, default=None)
    parser.add_argument("--aux-vram-gb", type=float, default=0.0)
    parser.add_argument("--gpu-share", default="", help="Explicit split ratio override, e.g. '11,22' or '15,11,11'")
    parser.add_argument("--vision", choices=("dynamic", "off"), default="dynamic")
    parser.add_argument("--mode", choices=("unified", "muse-split", "qwen4-peer", "qwen4-solo"), default="unified")
    parser.add_argument("--slots", type=int, default=5)
    parser.add_argument("--emit-config", action="store_true", help="Output Basalt v2 JSON config")
    parser.add_argument("--json", action="store_true", help="Output full planner report as JSON")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit assertions")
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()
    if args.list_presets:
        return _list_presets()

    preset_spec = PRESETS[args.preset] if args.preset else {}
    main_arch = args.main_arch if args.main_arch != "sm_120" or not preset_spec else preset_spec.get("main_arch", "sm_120")
    main_vram = args.main_vram_gb if args.main_vram_gb is not None else preset_spec.get("main_vram_gb", 12.0)
    sec_arch = args.sec_arch if args.sec_arch is not None else preset_spec.get("sec_arch", "sm_86")
    sec_vram = args.sec_vram_gb if args.sec_vram_gb is not None else preset_spec.get("sec_vram_gb", 12.0)
    host_ram = args.host_ram_gb if args.host_ram_gb is not None else preset_spec.get("host_ram_gb", 32.0)

    try:
        extra_vram = (
            tuple(float(tok.strip()) for tok in args.extra_sec_vram_gb.split(",") if tok.strip())
            if args.extra_sec_vram_gb.strip()
            else tuple(preset_spec.get("extra_sec_vram_gb", ()))
        )
        extra_archs = (
            tuple(tok.strip() for tok in args.extra_sec_archs.split(",") if tok.strip())
            if args.extra_sec_archs.strip()
            else tuple(preset_spec.get("extra_sec_archs", ()))
        )
        plan = plan_mixed_gpu(
            main_vram_gb=main_vram,
            sec_vram_gb=sec_vram,
            host_ram_gb=host_ram,
            aux_vram_gb=args.aux_vram_gb,
            vision=args.vision,
            mode=args.mode,
            slots=args.slots,
            main_arch=main_arch,
            sec_arch=sec_arch,
            extra_sec_vram_gb=extra_vram,
            extra_sec_archs=extra_archs,
            gpu_share=args.gpu_share,
        )
    except ValueError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    if args.emit_config:
        print(json.dumps(emit_basalt_config(plan), indent=2))
    elif args.json:
        print(json.dumps(plan, indent=2))
    else:
        print(_format_text(plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
