# SPDX-License-Identifier: MIT
# Copyright (c) 2026 DoHyunBak (Basalt-Mixed-GPU)
# Contains short mock patch anchors derived from jesdga95/basalt (MIT, Copyright (c) 2026 Jesús Gulfo). See NOTICE.md.
"""Unit tests for patch_basalt_v10_muse_ampere.py."""

from __future__ import annotations

from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import patch_basalt_v10_muse_ampere as patcher


def _make_mock_basalt_tree(root: Path) -> Path:
    files = {
        "CMakeLists.txt": (
            'option(PEER_ADA "Compile peer kernels for sm_89 (Ada) in addition to sm_120" OFF)\n'
            'option(PEER_AMPERE "Compile peer kernels for sm_86 and sm_80 (Ampere) in addition to sm_120" OFF)\n'
        ),
        "cmake/core_libs.cmake": (
            'set(BASALT_PEER_ARCH_FLAGS "")\n'
            "if(PEER_AMPERE)\n"
            "  add_compile_definitions(BASALT_PEER_AMPERE=1)\n"
            '  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_86,code=sm_86")\n'
            '  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_80,code=sm_80")\n'
            "endif()\n"
            "if(BASALT_PEER_ARCH_FLAGS)\n"
            "  set_source_files_properties(\n"
            "    src/core/device.cu\n"
            '    PROPERTIES COMPILE_OPTIONS "${BASALT_PEER_ARCH_FLAGS}")\n'
            "endif()\n"
        ),
        "include/basalt/core/cuda_cc.hpp": (
            "inline constexpr bool cuda_cc_peer_compiled(int major, int minor) {\n"
            "    if (cuda_cc_is_ours(major, minor)) return true;\n"
            "#if defined(BASALT_PEER_AMPERE)\n"
            "    if (major == 8 && (minor == 6 || minor == 0)) return true;\n"
            "#endif\n"
            "    return false;\n"
            "}\n"
            "\n"
            '/// "sm_120" / "sm_121", for messages.\n'
            'inline std::string cuda_cc_name() { return "sm_120"; }\n'
        ),
        "include/basalt/program/gpu_select.hpp": (
            "struct GpuModes {\n"
            "    int peer = 0;\n"
            "    int split = 0;\n"
            "    int tensor = 0;\n"
            "    bool peer_ada = false;\n"
            "    bool split_main_first = false;  ///< fill card 0 first\n"
            "};\n"
        ),
        "src/program/gpu_select.cpp": (
            "bool gpu_peer_supported(const GpuCard& c) {\n"
            "    return c.cc_major == 0 || core::cuda_cc_peer_compiled(c.cc_major, c.cc_minor);\n"
            "}\n"
            "        } else if (!gpu_main_supported(g)) {\n"
            '            return refuse("gpu-mode " + mode_text + ": " + who + " is " + arch_name(g) + "; split and tensor run on " + core::cuda_cc_name() + " cards" +\n'
            '                          (!flag.empty() ? " (peer takes " + arch_name(g) + " in a " + flag + " build)" : std::string()));\n'
            "        }\n"
            '            return "gpu-mode peer: " + gpu_label(visible, k) + " is " + arch_name(visible[(size_t) k]) + "; " + model + " runs peer on " + core::cuda_cc_name() + " cards";\n'
            "    }\n"
            "    return {};\n"
        ),
        "src/models/museglimmer/adapter.cpp": (
            "class Adapter {\n"
            "    program::GpuModes gpu_modes() const override { return {0, kSplitCards, 0, false, true}; }\n"
            "};\n"
        ),
        "src/models/museglimmer/museglimmer.cmake": (
            "add_library(museglimmer_kernels STATIC src/models/museglimmer/kernels/attn.cu src/models/museglimmer/kernels/attn_mma.cu\n"
            "  src/models/museglimmer/kernels/attn_prompt.cu src/models/museglimmer/kernels/glue.cu)\n"
        ),
        "src/models/museglimmer/kernels/attn_prompt.cu": (
            '#include "kv_fp4.cuh"\n'
            "void attn_prompt(const AttnPrompt& p, int rows, void* stream) {\n"
            "    if (rows <= 0) return;\n"
            "}\n"
        ),
        "src/models/museglimmer/session_internal.hpp": (
            "struct Shared {\n"
            "    wg::Workspace ws;                                                    // the products' split-K sums\n"
            "};\n"
        ),
        "src/models/museglimmer/split_forward.cpp": (
            '#include "basalt/prefill/fp4_dense.hpp"\n'
            "        cd.sh = std::make_unique<Shared>();\n"
            "        if (!cd.sh->init(m, rows, false, err, false) || !cd.sh->prompt.init(m, err)) {\n"
            '            err = "CUDA" + std::to_string(cd.dev) + ": " + err;\n'
            "            return false;\n"
            "        }\n"
        ),
        "src/models/museglimmer/session_forward.cpp": (
            '#include "basalt/kernels/elementwise.hpp"\n'
            "void Session::product() {\n"
            "    wg::gemm(c, act, rows, x.ws, st);\n"
            "}\n"
            "void Session::layers() {\n"
            "            wg::gemm(c, x.act, rows, x.ws, st);\n"
            "}\n"
        ),
        "src/models/museglimmer/prompt.hpp": (
            "class PromptPath {\n"
            "public:\n"
            "    bool init(const MuseGlimmerModel& m, std::string& err);\n"
            "    void forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos,\n"
            "                 const std::vector<SegKv>& caches, cudaStream_t st, bool paced); // chunk\n"
            "private:\n"
            "    std::unique_ptr<MainCardBlas> main_bits_;\n"
            "};\n"
        ),
        "src/models/museglimmer/prompt.cpp": (
            '#include "models/museglimmer/split_blas.hpp"\n'
            "PromptPath::~PromptPath() {\n"
            "    if (base_) cudaFree(base_);\n"
            "}\n"
            "bool PromptPath::init(const MuseGlimmerModel& m, std::string& err) {\n"
            "    int dev = 0;\n"
            "    cudaGetDevice(&dev);\n"
            "    if (m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms\n"
            "        main_bits_ = std::make_unique<MainCardBlas>();\n"
            "        if (!main_bits_->init(m.device(), err)) return false;\n"
            "        if (m.has_drafter()) {\n"
            "            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;\n"
            "        }\n"
            "    }\n"
            "    return unpark(err);\n"
            "}\n"
            "void PromptPath::park() {\n"
            "    if (!base_) return;\n"
            "    cudaDeviceSynchronize();\n"
            "}\n"
            "bool PromptPath::unpark(std::string& err) {\n"
            "    cudaMemset(zero_, 0, sizeof(float));\n"
            "    return true;\n"
            "}\n"
            "void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,\n"
            "                         cudaStream_t st, bool paced) {\n"
            "    const MuseGlimmerModel& m = *m_;\n"
            "}\n"
            "}  // namespace basalt::models::museglimmer\n"
        ),
        "src/kernels/cuda/window_gemm.cu": (
            "std::atomic<int> plan_dev{-1};\n"
            "int active_blocks(const Kernel& k) {\n"
            "    static std::mutex mu;\n"
            "    static std::map<std::pair<int, const void*>, int> known;\n"
            "    int dev = 0;\n"
            "    cudaGetDevice(&dev);\n"
            "    int per_sm = 0;\n"
            "    {\n"
            "        std::lock_guard<std::mutex> lock(mu);\n"
            "        const auto it = known.find({dev, k.entry()});\n"
            "        if (it != known.end()) {\n"
            "            per_sm = it->second;\n"
            "        } else {\n"
            "            cudaFuncSetAttribute(k.entry(), cudaFuncAttributeMaxDynamicSharedMemorySize, k.smem);\n"
            "            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k.entry(), k.threads, k.smem);\n"
            '            check("window gemm: occupancy");\n'
            "            per_sm = known[{dev, k.entry()}] = std::max(1, per_sm);\n"
            "        }\n"
            "    }\n"
            "    return per_sm * sm_count();\n"
            "}\n"
        ),
    }
    for rel, content in files.items():
        fp = root / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8", newline="\n")
    return root


def test_check_apply_and_idempotency(tmp_path: Path) -> None:
    src = _make_mock_basalt_tree(tmp_path / "src")
    assert patcher.run_patch(src, apply=False) == 0
    # --check must not modify files or create kernels
    assert not (src / "src/models/museglimmer/kernels/ampere_split.cu").exists()
    assert "SPLIT_AMPERE" not in (src / "CMakeLists.txt").read_text(encoding="utf-8")

    assert patcher.run_patch(src, apply=True) == 0
    assert (src.parent / "patch_backup_split_ampere").is_dir()

    cmakelists = (src / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "option(SPLIT_AMPERE " in cmakelists
    assert 'set(BASALT_SPLIT_ARCHS "80;86;89" CACHE STRING' in cmakelists

    core_libs = (src / "cmake/core_libs.cmake").read_text(encoding="utf-8")
    assert "BASALT_SPLIT_SM_${_basalt_arch}=1" in core_libs
    assert "^(80|86|89|90)$" in core_libs
    assert "list(REMOVE_DUPLICATES BASALT_PEER_ARCH_FLAGS)" in core_libs

    cuda_cc = (src / "include/basalt/core/cuda_cc.hpp").read_text(encoding="utf-8")
    for macro in ("BASALT_SPLIT_SM_80", "BASALT_SPLIT_SM_86", "BASALT_SPLIT_SM_89", "BASALT_SPLIT_SM_90"):
        assert macro in cuda_cc

    cmake_text = (src / "src/models/museglimmer/museglimmer.cmake").read_text(encoding="utf-8")
    props_block = cmake_text.split("add_library(")[0]
    assert "if(SPLIT_AMPERE)" in props_block
    assert "_mg_split_flags" in props_block
    assert "--generate-code=arch=compute_${_mg_arch},code=sm_${_mg_arch}" in props_block
    assert "src/models/museglimmer/kernels/attn_prompt.cu" not in props_block
    assert "src/models/museglimmer/kernels/ampere_split.cu" in props_block
    assert "src/models/museglimmer/kernels/attn_mma.cu" in props_block
    assert "src/models/museglimmer/kernels/glue.cu" in props_block

    gpu_select = (src / "src/program/gpu_select.cpp").read_text(encoding="utf-8")
    assert "mode == GpuMode::Split" in gpu_select
    assert "!m.split_ampere" in gpu_select
    assert "gpu_split_supported" in gpu_select
    assert "BASALT_SPLIT_ARCHS" in gpu_select

    split_fwd = (src / "src/models/museglimmer/split_forward.cpp").read_text(encoding="utf-8")
    assert "init_ampere_l0_norm(m, c, err)" in split_fwd

    prompt_cpp = (src / "src/models/museglimmer/prompt.cpp").read_text(encoding="utf-8")
    assert "if (m.cut().split() && dev != m.device()) {" in prompt_cpp
    assert "if (!ampere_) {" in prompt_cpp
    assert "dev != m.device() && !ampere_" not in prompt_cpp
    assert "forward_ampere(" in prompt_cpp
    assert "static_cast<uint16_t*>(dact_)" in prompt_cpp
    assert "cudaMemcpyPeer(l0_attn_norm_" in prompt_cpp

    wgemm_cu = (src / "src/kernels/cuda/window_gemm.cu").read_text(encoding="utf-8")
    assert "struct RestoreDev" in wgemm_cu
    assert "plan_dev.load(std::memory_order_relaxed)" in wgemm_cu

    kernel_cu = (src / "src/models/museglimmer/kernels/ampere_split.cu").read_text(encoding="utf-8")
    assert kernel_cu.count("{") == kernel_cu.count("}")
    assert "cp.async.bulk.tensor" not in kernel_cu
    assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in kernel_cu
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in kernel_cu
    assert "amp_w4a16_mma_kernel" in kernel_cu
    assert "amp_w4a16_gemv_t1_kernel" in kernel_cu
    assert "amp_byte_to_bf16x2" in kernel_cu
    assert "amp_dequant16" not in kernel_cu
    for kv_tag in ("KvType::F16", "KvType::F8", "KvType::I8", "KvType::N4"):
        assert kv_tag in kernel_cu

    snapshot = {
        str(p.relative_to(src)): p.read_bytes()
        for p in sorted(src.rglob("*"))
        if p.is_file()
    }
    assert patcher.run_patch(src, apply=True) == 0
    snapshot2 = {
        str(p.relative_to(src)): p.read_bytes()
        for p in sorted(src.rglob("*"))
        if p.is_file()
    }
    assert snapshot == snapshot2


def test_missing_anchor_aborts_without_modifying_files(tmp_path: Path) -> None:
    src = _make_mock_basalt_tree(tmp_path / "src")
    adapter = src / "src/models/museglimmer/adapter.cpp"
    adapter.write_text("class Adapter {};\n", encoding="utf-8")
    cmake_before = (src / "CMakeLists.txt").read_text(encoding="utf-8")

    assert patcher.run_patch(src, apply=True) == 1
    assert (src / "CMakeLists.txt").read_text(encoding="utf-8") == cmake_before
    assert not (src / "src/models/museglimmer/kernels/ampere_split.cu").exists()


def test_upgrades_legacy_sm86_only_patch_cleanly(tmp_path: Path) -> None:
    src = _make_mock_basalt_tree(tmp_path / "src")
    (src / "CMakeLists.txt").write_text(
        'option(PEER_ADA "Compile peer kernels for sm_89 (Ada) in addition to sm_120" OFF)\n'
        'option(PEER_AMPERE "Compile peer kernels for sm_86 and sm_80 (Ampere) in addition to sm_120" OFF)\n'
        'option(SPLIT_AMPERE "Compile Muse Glimmer split kernels for sm_86 (Ampere) secondary cards in addition to sm_120" OFF)  # legacy split_ampere\n',
        encoding="utf-8",
        newline="\n",
    )
    (src / "cmake/core_libs.cmake").write_text(
        'set(BASALT_PEER_ARCH_FLAGS "")\n'
        "if(PEER_AMPERE)\n"
        "  add_compile_definitions(BASALT_PEER_AMPERE=1)\n"
        '  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_86,code=sm_86")\n'
        '  list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_80,code=sm_80")\n'
        "endif()\n"
        "# legacy split_ampere: secondary-card Ampere sm_86 support for Muse Glimmer split.\n"
        'set(BASALT_SPLIT_ARCH_FLAGS "")\n'
        "if(SPLIT_AMPERE)\n"
        "  add_compile_definitions(BASALT_SPLIT_AMPERE=1)\n"
        '  list(APPEND BASALT_SPLIT_ARCH_FLAGS "--generate-code=arch=compute_86,code=sm_86")\n'
        "  if(NOT PEER_AMPERE)\n"
        '    list(APPEND BASALT_PEER_ARCH_FLAGS "--generate-code=arch=compute_86,code=sm_86")\n'
        "  endif()\n"
        "endif()\n",
        encoding="utf-8",
        newline="\n",
    )
    (src / "include/basalt/core/cuda_cc.hpp").write_text(
        "inline constexpr bool cuda_cc_peer_compiled(int major, int minor) {\n"
        "    if (cuda_cc_is_ours(major, minor)) return true;\n"
        "    return false;\n"
        "}\n"
        "\n"
        "/// Whether this build carries Muse Glimmer split cubins for major.minor (legacy split_ampere).\n"
        "inline constexpr bool cuda_cc_split_compiled(int major, int minor) {\n"
        "    if (cuda_cc_is_ours(major, minor)) return true;\n"
        "#if defined(BASALT_SPLIT_AMPERE)\n"
        "    if (major == 8 && minor == 6) return true;\n"
        "#endif\n"
        "    return false;\n"
        "}\n"
        "\n"
        '/// "sm_120" / "sm_121", for messages.\n'
        'inline std::string cuda_cc_name() { return "sm_120"; }\n',
        encoding="utf-8",
        newline="\n",
    )
    (src / "src/program/gpu_select.cpp").write_text(
        "bool gpu_peer_supported(const GpuCard& c) {\n"
        "    return c.cc_major == 0 || core::cuda_cc_peer_compiled(c.cc_major, c.cc_minor);\n"
        "}\n"
        "bool gpu_split_supported(const GpuCard& c) {\n"
        "    return c.cc_major == 0 || core::cuda_cc_split_compiled(c.cc_major, c.cc_minor);\n"
        "}\n"
        "        } else if (mode == GpuMode::Split) {\n"
        "            if (!gpu_split_supported(g))\n"
        '                return refuse("gpu-mode split: " + who + " is " + arch_name(g) + "; split runs on " + core::cuda_cc_name() + " cards" +\n'
        '                              (g.cc_major == 8 && g.cc_minor == 6 ? " (sm_86 secondary split needs -DSPLIT_AMPERE=ON)" : std::string()));\n'
        "        } else if (!gpu_main_supported(g)) {\n"
        '            return refuse("gpu-mode " + mode_text);\n'
        "        }\n",
        encoding="utf-8",
        newline="\n",
    )
    (src / "src/models/museglimmer/museglimmer.cmake").write_text(
        "# legacy split_ampere: attn_prompt.cu stays sm_120-only (uses TMA); sm_86 dispatches to ampere_split.cu.\n"
        "if(SPLIT_AMPERE)\n"
        "  set_source_files_properties(\n"
        "    src/models/museglimmer/kernels/attn.cu\n"
        "    src/models/museglimmer/kernels/attn_mma.cu\n"
        "    src/models/museglimmer/kernels/glue.cu\n"
        "    src/models/museglimmer/kernels/ampere_split.cu\n"
        '    PROPERTIES COMPILE_OPTIONS "--generate-code=arch=compute_86,code=sm_86")\n'
        "endif()\n"
        "add_library(museglimmer_kernels STATIC src/models/museglimmer/kernels/attn.cu src/models/museglimmer/kernels/attn_mma.cu\n"
        "  src/models/museglimmer/kernels/attn_prompt.cu src/models/museglimmer/kernels/glue.cu\n"
        "  src/models/museglimmer/kernels/ampere_split.cu)\n",
        encoding="utf-8",
        newline="\n",
    )

    assert patcher.run_patch(src, apply=True) == 0
    assert 'set(BASALT_SPLIT_ARCHS "80;86;89" CACHE STRING' in (src / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "BASALT_SPLIT_SM_${_basalt_arch}=1" in (src / "cmake/core_libs.cmake").read_text(encoding="utf-8")
    assert "BASALT_SPLIT_SM_89" in (src / "include/basalt/core/cuda_cc.hpp").read_text(encoding="utf-8")
    assert "BASALT_SPLIT_ARCHS" in (src / "src/program/gpu_select.cpp").read_text(encoding="utf-8")
    assert "_mg_split_flags" in (src / "src/models/museglimmer/museglimmer.cmake").read_text(encoding="utf-8")

    snap1 = {str(p.relative_to(src)): p.read_bytes() for p in sorted(src.rglob("*")) if p.is_file()}
    assert patcher.run_patch(src, apply=True) == 0
    snap2 = {str(p.relative_to(src)): p.read_bytes() for p in sorted(src.rglob("*")) if p.is_file()}
    assert snap1 == snap2
