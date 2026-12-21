#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 DoHyunBak (Basalt-Mixed-GPU)
"""Zero-dependency VRAM/RAM fit planner and Basalt v2 JSON config generator for mixed GPUs.

Models Blackwell (sm_120) + Ampere (sm_86) configurations calibrated against measured
RTX 5070 12GB + RTX 3060 12GB runs (basalt v0.10.0, build a4cfc94f79).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

MUSE_WEIGHTS_GIB = 16.33  # 14.59 GiB dense base + 1.74 GiB DFlash-2 drafter
QWEN4_PACK_GIB = 32.02
QWEN4_RESIDENT_EXPERTS_GIB = 16.0
VISION_ROOM_GIB = 0.78
FP8_12B_PACK_GIB = 13.40


def _pick_muse_profile(
    main_vram_gb: float,
    sec_vram_gb: float,
    aux_vram_gb: float,
    vision: str,
) -> dict[str, Any]:
    usable_main = max(0.0, main_vram_gb - 0.5)
    usable_sec = max(0.0, sec_vram_gb - 0.5 - aux_vram_gb)
    vision_cost = VISION_ROOM_GIB if vision == "dynamic" else 0.0
    total_free = usable_main + usable_sec - vision_cost
    warnings: list[str] = []

    if sec_vram_gb <= 12.5 and aux_vram_gb > 0.5:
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
    elif main_vram_gb >= 15.5 and sec_vram_gb >= 15.5 and kv_headroom >= 9.0:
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
    sec_vram_gb: float,
    host_ram_gb: float,
    aux_vram_gb: float,
    mode: str,
    slots: int,
) -> dict[str, Any]:
    warnings: list[str] = []
    sec_free = max(0.0, sec_vram_gb - aux_vram_gb)
    effective_mode = mode

    if mode == "peer" and sec_free < 5.5:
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
    if effective_mode == "peer" and sec_vram_gb <= 12.5 and peer_reserve_mib < 2048:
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
) -> dict[str, Any]:
    """Compute a recommended mixed-GPU deployment plan and warnings."""
    if main_vram_gb <= 0 or sec_vram_gb <= 0 or host_ram_gb <= 0:
        raise ValueError("VRAM and host RAM values must be strictly positive.")
    if aux_vram_gb < 0:
        raise ValueError("aux_vram_gb cannot be negative.")
    if vision not in ("dynamic", "off"):
        raise ValueError("vision must be 'dynamic' or 'off'.")
    if mode not in ("unified", "muse-split", "qwen4-peer", "qwen4-solo"):
        raise ValueError(f"Unsupported mode: {mode}")
    if not 1 <= int(slots) <= 8:
        raise ValueError("slots must be between 1 and 8.")

    muse = _pick_muse_profile(main_vram_gb, sec_vram_gb, aux_vram_gb, vision)
    qwen_target = "solo" if mode == "qwen4-solo" else "peer"
    qwen = _pick_qwen4_profile(main_vram_gb, sec_vram_gb, host_ram_gb, aux_vram_gb, qwen_target, int(slots))

    warnings: list[str] = []
    if mode in ("unified", "muse-split"):
        warnings.extend(muse["warnings"])
    if mode in ("unified", "qwen4-peer", "qwen4-solo"):
        warnings.extend(qwen["warnings"])

    fp8_12b_note = (
        f"Dense FP8 12B packs (~{FP8_12B_PACK_GIB:.2f} GiB) exceed a single 12 GB card "
        "(measured OOM at blk.47.ffn_gate); use 16 GB+ main VRAM or FP4 quantization."
        if main_vram_gb < 15.0
        else f"Main VRAM ({main_vram_gb:.1f} GiB) can accommodate dense FP8 12B packs (~{FP8_12B_PACK_GIB:.2f} GiB)."
    )

    return {
        "inputs": {
            "main_vram_gb": main_vram_gb,
            "sec_vram_gb": sec_vram_gb,
            "host_ram_gb": host_ram_gb,
            "aux_vram_gb": aux_vram_gb,
            "vision": vision,
            "mode": mode,
            "slots": int(slots),
        },
        "muse_glimmer_1_5": muse,
        "qwen4_35b_a3b": qwen,
        "single_card_fp8_12b_note": fp8_12b_note,
        "warnings": list(dict.fromkeys(warnings)),
    }


def emit_basalt_config(plan: dict[str, Any]) -> dict[str, Any]:
    """Emit a Basalt v2 JSON configuration dictionary matching the computed plan."""
    mode = plan["inputs"]["mode"]
    muse = plan["muse_glimmer_1_5"]
    qwen = plan["qwen4_35b_a3b"]
    models: list[dict[str, Any]] = []

    if mode in ("unified", "qwen4-peer", "qwen4-solo"):
        q_entry: dict[str, Any] = {
            "alias": "Qwen4-35B-A3B",
            "model": "/models/Qwen4-35B-A3B-NVFP4.basalt",
            "gpu": "0,1" if qwen["gpu_mode"] == "peer" else "0",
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
        models.append(
            {
                "alias": "Muse-Glimmer-1.5",
                "model": "/models/Muse-Glimmer-1.5-30B-NVFP4.basalt",
                "gpu": "0,1",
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
        )
        models.append(
            {
                "alias": "Muse-Glimmer-1.5-workers",
                "model": "/models/Muse-Glimmer-1.5-30B-NVFP4.basalt",
                "gpu": "0,1",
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
        )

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
    muse = plan["muse_glimmer_1_5"]
    qwen = plan["qwen4_35b_a3b"]
    lines = [
        f"Mixed-GPU Plan ({inp['main_vram_gb']} GB sm_120 + {inp['sec_vram_gb']} GB sm_86, "
        f"RAM {inp['host_ram_gb']} GB, aux {inp['aux_vram_gb']} GB, mode={inp['mode']})",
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
    cfg1 = emit_basalt_config(p1)
    assert cfg1["version"] == 2
    assert [m["alias"] for m in cfg1["models"]] == [
        "Qwen4-35B-A3B",
        "Muse-Glimmer-1.5",
        "Muse-Glimmer-1.5-workers",
    ]

    p2 = plan_mixed_gpu(main_vram_gb=12, sec_vram_gb=12, host_ram_gb=32, aux_vram_gb=2.0, mode="unified")
    assert p2["qwen4_35b_a3b"]["gpu_mode"] == "peer"
    assert any("evacuate aux" in w.lower() for w in p2["muse_glimmer_1_5"]["warnings"])

    p3 = plan_mixed_gpu(main_vram_gb=16, sec_vram_gb=24, host_ram_gb=64, aux_vram_gb=0, mode="muse-split")
    assert p3["muse_glimmer_1_5"]["kv"] == "fp8"
    assert "can accommodate" in p3["single_card_fp8_12b_note"]

    try:
        plan_mixed_gpu(main_vram_gb=0, sec_vram_gb=12, host_ram_gb=32)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for main_vram_gb=0")

    print("mixed_gpu_planner self-test: OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Mixed Blackwell + Ampere VRAM/RAM planner for basalt v0.10.0")
    parser.add_argument("--main-vram-gb", type=float, default=12.0)
    parser.add_argument("--sec-vram-gb", type=float, default=12.0)
    parser.add_argument("--host-ram-gb", type=float, default=32.0)
    parser.add_argument("--aux-vram-gb", type=float, default=0.0)
    parser.add_argument("--vision", choices=("dynamic", "off"), default="dynamic")
    parser.add_argument("--mode", choices=("unified", "muse-split", "qwen4-peer", "qwen4-solo"), default="unified")
    parser.add_argument("--slots", type=int, default=5)
    parser.add_argument("--emit-config", action="store_true", help="Output Basalt v2 JSON config")
    parser.add_argument("--json", action="store_true", help="Output full planner report as JSON")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit assertions")
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()

    try:
        plan = plan_mixed_gpu(
            main_vram_gb=args.main_vram_gb,
            sec_vram_gb=args.sec_vram_gb,
            host_ram_gb=args.host_ram_gb,
            aux_vram_gb=args.aux_vram_gb,
            vision=args.vision,
            mode=args.mode,
            slots=args.slots,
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
