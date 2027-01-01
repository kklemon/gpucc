#!/usr/bin/env python3
"""
Real-World Software Evaluation & In-Process Benchmark Suite for gpucc.

Compiles and benchmarks 16 diverse real-world C workloads across 5 domains
(compression, crypto, media, vm_db, parsing_hash) using in-process CLOCK_MONOTONIC
steady-state kernel timing (0.00 ms execve/malloc setup noise), throughput (MB/s or
Mops/s), ELF64 .text code size, compile time, and exact 64-bit deterministic digest
verification against a gcc -O2 golden reference.

Pure Python 3.12 stdlib, zero third-party dependencies.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import re
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
HARNESS_DIR = REPO_ROOT / "tests" / "realworld_eval"


def find_main_repo_root(worktree_root: Path) -> Path:
    dot_git = worktree_root / ".git"
    if dot_git.is_file():
        try:
            first = dot_git.read_text(encoding="utf-8").splitlines()[0].strip()
            if first.startswith("gitdir:"):
                raw = first.split(":", 1)[1].strip()
                gdir = Path(raw) if os.path.isabs(raw) else (worktree_root / raw).resolve()
                parts = gdir.parts
                for idx in range(len(parts) - 1):
                    if parts[idx] == ".git" and parts[idx + 1] == "worktrees":
                        return Path(*parts[:idx])
        except OSError:
            pass
    return worktree_root


MAIN_ROOT = find_main_repo_root(REPO_ROOT)

DEFAULT_MODES = (
    "gpucc-client:-O0,gpucc-client:-O1,gpucc-client:-O2,"
    "gpucc-client:-O3,gpucc-client:-Os,gcc:-O2,gcc:-O3,clang:-O3"
)

ALL_DOMAINS = ("compression", "crypto", "media", "vm_db", "parsing_hash")

EVAL_RESULT_RE = re.compile(
    r"EVAL_RESULT\s+name=(\S+)\s+kernel_ms=([0-9]+(?:\.[0-9]+)?)\s+"
    r"throughput=([0-9]+(?:\.[0-9]+)?)\s+unit=(\S+)\s+digest=(0x[0-9a-fA-F]+)\s+OK"
)

# Curated pure-C FFmpeg 7.1 libavutil & libswscale source file lists
# (avsscanf.c excluded; harness provides POSIX vsscanf bridge for av_sscanf)
FFMPEG_AVUTIL_SOURCES = [
    "adler32.c", "aes.c", "aes_ctr.c", "ambient_viewing_environment.c",
    "audio_fifo.c", "avstring.c", "base64.c", "blowfish.c", "bprint.c",
    "buffer.c", "camellia.c", "cast5.c", "channel_layout.c", "cpu.c",
    "crc.c", "csp.c", "des.c", "detection_bbox.c", "dict.c", "display.c",
    "dovi_meta.c", "downmix_info.c", "encryption_info.c", "error.c",
    "eval.c", "executor.c", "fifo.c", "file.c", "file_open.c",
    "film_grain_params.c", "fixed_dsp.c", "float_dsp.c", "frame.c",
    "hash.c", "hdr_dynamic_metadata.c", "hdr_dynamic_vivid_metadata.c",
    "hmac.c", "hwcontext.c", "hwcontext_stub.c", "iamf.c", "imgutils.c",
    "integer.c", "intmath.c", "lfg.c", "lls.c", "log.c", "log2_tab.c",
    "lzo.c", "mastering_display_metadata.c", "mathematics.c", "md5.c",
    "mem.c", "murmur3.c", "opt.c", "parseutils.c", "pixdesc.c",
    "pixelutils.c", "random_seed.c", "rational.c", "rc4.c", "reverse.c",
    "ripemd.c", "samplefmt.c", "sha.c", "sha512.c", "slicethread.c",
    "spherical.c", "stereo3d.c", "tea.c", "threadmessage.c", "time.c",
    "timecode.c", "timestamp.c", "tree.c", "twofish.c", "tx.c",
    "tx_double.c", "tx_float.c", "tx_int32.c", "utils.c", "uuid.c",
    "version.c", "video_enc_params.c", "video_hint.c", "xga_font_data.c",
    "xtea.c",
]

FFMPEG_SWSCALE_SOURCES = [
    "alphablend.c", "gamma.c", "half2float.c", "hscale.c",
    "hscale_fast_bilinear.c", "input.c", "options.c", "output.c",
    "rgb2rgb.c", "slice.c", "swscale.c", "swscale_unscaled.c",
    "utils.c", "version.c", "vscale.c", "yuv2rgb.c",
]


# ---------------------------------------------------------------------------
# Safe Process-Group Subprocess Runner (NEVER uses pkill)
# ---------------------------------------------------------------------------

@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_ms: float


def run_cmd(
    cmd: Sequence[str],
    timeout_s: float = 180.0,
    cwd: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> CmdResult:
    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            list(cmd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=env,
            text=True,
            errors="replace",
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return CmdResult(127, "", str(exc), False, dt_ms)

    try:
        out, err = proc.communicate(timeout=timeout_s)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return CmdResult(proc.returncode, out or "", err or "", False, dt_ms)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        try:
            out, err = proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            out, err = "", "timeout (killpg drain expired)"
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return CmdResult(-9, out or "", err or "", True, dt_ms)


# ---------------------------------------------------------------------------
# Pure-Python ELF64 .text Section Byte Parser (with `size` fallback)
# ---------------------------------------------------------------------------

def elf64_exec_text_bytes(obj_path: str) -> int:
    """Return total SHF_EXECINSTR (.text / .text.*) bytes in an ELF64 .o file."""
    try:
        with open(obj_path, "rb") as f:
            data = f.read()
        if len(data) >= 64 and data[:4] == b"\x7fELF" and data[4] == 2 and data[5] == 1:
            e_shoff, = struct.unpack_from("<Q", data, 40)
            e_shentsize, e_shnum = struct.unpack_from("<HH", data, 58)
            if e_shoff > 0 and e_shentsize >= 64 and e_shoff + e_shentsize * e_shnum <= len(data):
                total = 0
                SHF_EXECINSTR = 0x4
                SHT_NOBITS = 8
                for i in range(e_shnum):
                    off = e_shoff + i * e_shentsize
                    _, sh_type, sh_flags, _, _, sh_size = struct.unpack_from("<IIQQQQ", data, off)
                    if (sh_flags & SHF_EXECINSTR) != 0 and sh_type != SHT_NOBITS:
                        total += int(sh_size)
                return total
    except OSError:
        pass

    res = run_cmd(["size", obj_path], timeout_s=10.0)
    if res.returncode == 0:
        lines = res.stdout.splitlines()
        if len(lines) >= 2:
            parts = lines[1].split()
            if parts:
                return int(parts[0])
    raise RuntimeError(f"Unable to parse .text bytes from {obj_path}")


def sum_objs_text_bytes(objs: Sequence[str]) -> int:
    return sum(elf64_exec_text_bytes(o) for o in objs)


# ---------------------------------------------------------------------------
# Compiler Mode Representation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ModeSpec:
    label: str       # e.g. "gpucc-client:-O2"
    compiler: str    # "gpucc" | "gpucc-client" | "gcc" | "clang"
    opt_flag: str    # "-O0" | "-O1" | "-O2" | "-O3" | "-Os"

    @property
    def is_gpu(self) -> bool:
        return self.compiler in ("gpucc", "gpucc-client")

    @property
    def safe_tag(self) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", self.label)


def parse_modes(csv_modes: str) -> List[ModeSpec]:
    specs: List[ModeSpec] = []
    seen = set()
    for raw in csv_modes.split(","):
        tok = raw.strip()
        if not tok:
            continue
        if ":" in tok:
            comp, opt = tok.split(":", 1)
        elif "_" in tok:
            comp, opt = tok.split("_", 1)
        else:
            comp, opt = tok, "-O2"
        comp = comp.strip()
        opt = opt.strip()
        if comp not in ("gpucc", "gpucc-client", "gcc", "clang"):
            raise ValueError(
                f"Unsupported compiler '{comp}' in mode '{tok}' "
                "(expected gpucc, gpucc-client, gcc, or clang)"
            )
        if not opt.startswith("-O"):
            raise ValueError(f"Invalid optimization flag '{opt}' in mode '{tok}' (expected -O0/-O1/-O2/-O3/-Os)")
        label = f"{comp}:{opt}"
        if label not in seen:
            seen.add(label)
            specs.append(ModeSpec(label=label, compiler=comp, opt_flag=opt))
    if not specs:
        raise ValueError("No valid modes specified in --modes")
    return specs


# ---------------------------------------------------------------------------
# Real-World Workload Definitions (16 Workloads across 5 Domains)
# ---------------------------------------------------------------------------

@dataclass
class SourceGroup:
    tag: str
    sources: List[str]
    flags: List[str]
    cpu_std_flag: str = "-std=c99"
    cache_key: Optional[str] = None
    as_archive: bool = False


@dataclass
class EvalWorkload:
    name: str
    domain: str
    description: str
    harness_src: str
    harness_flags: List[str]
    lib_groups: List[SourceGroup] = field(default_factory=list)
    link_flags: List[str] = field(default_factory=list)
    cpu_std_flag: str = "-std=c99"


def build_workload_catalog(bench_root: Path) -> List[EvalWorkload]:
    if not bench_root.is_dir():
        raise FileNotFoundError(
            f"Benchmarks directory not found at {bench_root}. "
            "Run `bash scripts/fetch_realworld_eval.sh` first."
        )

    hdir = str(HARNESS_DIR)
    common_hflags = [f"-I{hdir}", "-D_POSIX_C_SOURCE=200809L"]
    workloads: List[EvalWorkload] = []

    def require_dir(rel: str) -> Path:
        p = bench_root / rel
        if not p.exists():
            raise FileNotFoundError(
                f"Missing benchmark package '{p}'. Run `bash scripts/fetch_realworld_eval.sh` first."
            )
        return p

    # =========================================================================
    # Domain 1: Data Compression (compression)
    # =========================================================================

    # 1. zlib 1.3.1 (L1 + L6 deflate/inflate on realistic structured corpus)
    zdir = require_dir("zlib-1.3.1")
    zfiles = sorted(
        str(p) for p in zdir.glob("*.c") if p.name not in ("example.c", "minigzip.c")
    )
    zflags = [f"-I{zdir}", "-DHAVE_UNISTD_H", "-D_LARGEFILE64_SOURCE=1"]
    workloads.append(EvalWorkload(
        name="zlib_deflate_inflate",
        domain="compression",
        description="zlib 1.3.1 L1+L6 compress & inflate roundtrip on mixed structured corpus",
        harness_src=str(HARNESS_DIR / "zlib_deflate_inflate.c"),
        harness_flags=common_hflags + zflags,
        lib_groups=[SourceGroup("zlib", zfiles, zflags, cache_key="zlib")],
        link_flags=[],
    ))

    # 2. zstd 1.5.6 (L1 + L3 compress & FSE/Huffman decompress)
    zsdir = require_dir("zstd-1.5.6/lib")
    zsfiles = sorted(str(p) for p in zsdir.rglob("*.c") if "/legacy/" not in str(p))
    zsflags = [
        f"-I{zsdir}",
        f"-I{zsdir / 'common'}",
        "-DZSTD_DISABLE_ASM",
        "-DXXH_NAMESPACE=ZSTD_",
    ]
    workloads.append(EvalWorkload(
        name="zstd_compress_decompress",
        domain="compression",
        description="zstd 1.5.6 L1+L3 CCtx/DCtx compress & decompress on mixed corpus",
        harness_src=str(HARNESS_DIR / "zstd_compress_decompress.c"),
        harness_flags=common_hflags + zsflags,
        lib_groups=[SourceGroup("zstd", zsfiles, zsflags, cache_key="zstd")],
        link_flags=["-lpthread"],
    ))

    # 3. LZ4 1.10.0 (fast LZ4 + LZ4HC level-9 + safe decompress)
    lz4dir = require_dir("lz4-1.10.0/lib")
    lz4files = [str(lz4dir / "lz4.c"), str(lz4dir / "lz4hc.c")]
    lz4flags = [f"-I{lz4dir}"]
    workloads.append(EvalWorkload(
        name="lz4_fast_hc",
        domain="compression",
        description="LZ4 1.10.0 fast + HC-9 compress & safe decompress on mixed corpus",
        harness_src=str(HARNESS_DIR / "lz4_fast_hc.c"),
        harness_flags=common_hflags + lz4flags,
        lib_groups=[SourceGroup("lz4", lz4files, lz4flags, cache_key="lz4")],
        link_flags=[],
    ))

    # 4. bzip2 1.0.8 (Burrows-Wheeler suffix sort + MTF + Huffman)
    bzdir = require_dir("bzip2-1.0.8")
    bzfiles = [
        str(bzdir / name)
        for name in ("blocksort.c", "huffman.c", "crctable.c", "randtable.c",
                     "compress.c", "decompress.c", "bzlib.c")
    ]
    bzflags = [f"-I{bzdir}", "-D_POSIX_C_SOURCE=200809L"]
    workloads.append(EvalWorkload(
        name="bzip2_bwt",
        domain="compression",
        description="bzip2 1.0.8 Burrows-Wheeler block-sorting + Huffman roundtrip",
        harness_src=str(HARNESS_DIR / "bzip2_bwt.c"),
        harness_flags=common_hflags + bzflags,
        lib_groups=[SourceGroup("bzip2", bzfiles, bzflags, cache_key="bzip2")],
        link_flags=[],
    ))

    # =========================================================================
    # Domain 2: Cryptography, AEAD & Multi-Precision Math (crypto)
    # =========================================================================
    mdir = require_dir("mbedtls-2.28.9")
    mlib = mdir / "library"
    mbed_flags = [
        f"-I{hdir}",
        f"-I{mdir / 'include'}",
        f"-I{mlib}",
        "-D_POSIX_C_SOURCE=200809L",
        '-DMBEDTLS_CONFIG_FILE="mbedtls_purec_config.h"',
    ]

    # 5. mbedTLS AES-256-GCM pure C
    mbed_aes_files = [
        str(mlib / n) for n in (
            "aes.c", "gcm.c", "cipher.c", "cipher_wrap.c",
            "chacha20.c", "poly1305.c", "chachapoly.c",
            "platform_util.c", "constant_time.c",
        )
    ]
    workloads.append(EvalWorkload(
        name="mbedtls_aes_gcm",
        domain="crypto",
        description="mbedTLS 2.28.9 pure-C AES-256-GCM authenticated encrypt & decrypt",
        harness_src=str(HARNESS_DIR / "mbedtls_aes_gcm.c"),
        harness_flags=mbed_flags,
        lib_groups=[SourceGroup("mbedtls_gcm", mbed_aes_files, mbed_flags, as_archive=True)],
        link_flags=[],
    ))

    # 6. mbedTLS ChaCha20-Poly1305 AEAD pure C
    mbed_chacha_files = [
        str(mlib / n) for n in (
            "chacha20.c", "poly1305.c", "chachapoly.c", "platform_util.c", "constant_time.c",
        )
    ]
    workloads.append(EvalWorkload(
        name="mbedtls_chacha20_poly1305",
        domain="crypto",
        description="mbedTLS 2.28.9 pure-C ChaCha20-Poly1305 AEAD encrypt & decrypt",
        harness_src=str(HARNESS_DIR / "mbedtls_chacha20_poly1305.c"),
        harness_flags=mbed_flags,
        lib_groups=[SourceGroup("mbedtls_chachapoly", mbed_chacha_files, mbed_flags)],
        link_flags=[],
    ))

    # 7. mbedTLS Bignum RSA-1024/2048 Montgomery Modular Exponentiation pure C
    mbed_bn_flags = mbed_flags + ["-DEVAL_MBEDTLS_BIGNUM"]
    mbed_bn_files = [
        str(mlib / n) for n in ("bignum.c", "platform_util.c", "constant_time.c")
    ]
    workloads.append(EvalWorkload(
        name="mbedtls_bignum_rsa2048",
        domain="crypto",
        description="mbedTLS 2.28.9 pure-C 1024/2048-bit Montgomery modular exponentiation",
        harness_src=str(HARNESS_DIR / "mbedtls_bignum_rsa2048.c"),
        harness_flags=mbed_bn_flags,
        lib_groups=[SourceGroup("mbedtls_bignum", mbed_bn_files, mbed_bn_flags)],
        link_flags=[],
    ))

    # 8. mbedTLS SHA-512 + SHA-256 + HMAC outer-block hashing pure C
    mbed_sha_files = [
        str(mlib / n) for n in ("sha512.c", "sha256.c", "platform_util.c")
    ]
    workloads.append(EvalWorkload(
        name="mbedtls_sha512_hmac",
        domain="crypto",
        description="mbedTLS 2.28.9 pure-C 64-bit SHA-512 + 32-bit SHA-256 multi-block hashing",
        harness_src=str(HARNESS_DIR / "mbedtls_sha512_hmac.c"),
        harness_flags=mbed_flags,
        lib_groups=[SourceGroup("mbedtls_sha", mbed_sha_files, mbed_flags)],
        link_flags=[],
    ))

    # =========================================================================
    # Domain 3: Multimedia, DSP & Image Processing (media)
    # =========================================================================
    ffdir = require_dir("ffmpeg-7.1")
    ff_common = [
        f"-I{ffdir}",
        f"-I{ffdir / 'compat' / 'atomics' / 'gcc'}",
        "-DHAVE_AV_CONFIG_H",
        "-D_ISOC99_SOURCE",
        "-D_FILE_OFFSET_BITS=64",
        "-D_LARGEFILE_SOURCE",
        "-D_POSIX_C_SOURCE=200112",
        "-D_XOPEN_SOURCE=600",
    ]
    ff_avu_files = [str(ffdir / "libavutil" / f) for f in FFMPEG_AVUTIL_SOURCES]
    ff_sws_files = [str(ffdir / "libswscale" / f) for f in FFMPEG_SWSCALE_SOURCES]

    ff_avu_group = SourceGroup(
        "ffmpeg_avutil",
        ff_avu_files,
        ff_common + ["-DBUILDING_avutil"],
        cpu_std_flag="-std=c11",
        cache_key="ffmpeg_avutil",
        as_archive=True,
    )
    ff_sws_group = SourceGroup(
        "ffmpeg_swscale",
        ff_sws_files,
        ff_common + ["-DBUILDING_swscale"],
        cpu_std_flag="-std=c11",
        cache_key="ffmpeg_swscale",
        as_archive=True,
    )

    # 9. FFmpeg 7.1 libswscale YUV420P <-> RGBA bicubic/bilinear video resampling
    workloads.append(EvalWorkload(
        name="ffmpeg_swscale_yuv_rgba",
        domain="media",
        description="FFmpeg 7.1 pure-C libswscale YUV420P <-> RGBA bicubic/bilinear scaling",
        harness_src=str(HARNESS_DIR / "ffmpeg_swscale_yuv_rgba.c"),
        harness_flags=common_hflags + [f"-I{ffdir}"],
        lib_groups=[ff_sws_group, ff_avu_group],
        link_flags=["-lm", "-lpthread"],
    ))

    # 10. FFmpeg 7.1 libavutil pure-C FFT (float+int32) + block ciphers & hashes
    workloads.append(EvalWorkload(
        name="ffmpeg_avutil_dsp_codecs",
        domain="media",
        description="FFmpeg 7.1 pure-C AVTX 1024-pt FFT + AES/Camellia/Twofish/Blowfish/CRC/MD5/SHA",
        harness_src=str(HARNESS_DIR / "ffmpeg_avutil_dsp_codecs.c"),
        harness_flags=common_hflags + [f"-I{ffdir}"],
        lib_groups=[ff_avu_group],
        link_flags=["-lm", "-lpthread"],
    ))

    # 11. QOI lossless RGBA image codec + 2D separable Gaussian/Sobel filter pipeline
    qoidir = require_dir("qoi")
    workloads.append(EvalWorkload(
        name="image_qoi_filter",
        domain="media",
        description="QOI lossless RGBA codec + 2D separable 5-tap Gaussian & 3x3 Sobel pipeline",
        harness_src=str(HARNESS_DIR / "image_qoi_filter.c"),
        harness_flags=common_hflags + [f"-I{qoidir}"],
        lib_groups=[],
        link_flags=[],
    ))

    # =========================================================================
    # Domain 4: Language VMs & Relational Databases (vm_db)
    # =========================================================================

    # 12. Lua 5.4.7 embedded VM (N-body FP64 + GC trees + hashtab + qsort + string patterns)
    luadir = require_dir("lua-5.4.7/src")
    luafiles = sorted(
        str(p) for p in luadir.glob("*.c") if p.name not in ("lua.c", "luac.c")
    )
    luaflags = [f"-I{luadir}", "-DLUA_USE_POSIX"]
    workloads.append(EvalWorkload(
        name="lua54_compute_gc",
        domain="vm_db",
        description="Lua 5.4.7 embedded VM: N-body FP64 + binary-tree GC + hashtab + qsort + patterns",
        harness_src=str(HARNESS_DIR / "lua54_compute_gc.c"),
        harness_flags=common_hflags + luaflags,
        lib_groups=[SourceGroup("lua54", luafiles, luaflags, cache_key="lua54")],
        link_flags=["-lm", "-ldl"],
    ))

    # 13 & 14. SQLite 3.47 (shared sqlite3.o cache between OLTP and OLAP workloads!)
    sqldir = require_dir("sqlite-amalgamation-3470200")
    sqlflags = [
        f"-I{sqldir}",
        "-D_GNU_SOURCE",
        "-DSQLITE_THREADSAFE=1",
        "-DSQLITE_OMIT_LOAD_EXTENSION",
    ]
    sqlite_group = SourceGroup(
        "sqlite3",
        [str(sqldir / "sqlite3.c")],
        sqlflags,
        cache_key="sqlite3",
    )

    workloads.append(EvalWorkload(
        name="sqlite_oltp_btree",
        domain="vm_db",
        description="SQLite 3.47 in-memory OLTP: prepared INSERT/composite-index SELECT/UPDATE/DELETE",
        harness_src=str(HARNESS_DIR / "sqlite_oltp_btree.c"),
        harness_flags=common_hflags + sqlflags,
        lib_groups=[sqlite_group],
        link_flags=["-lm", "-lpthread", "-ldl"],
    ))

    workloads.append(EvalWorkload(
        name="sqlite_olap_join_agg",
        domain="vm_db",
        description="SQLite 3.47 OLAP: 3-way JOIN + GROUP BY/HAVING + correlated subquery + window SUM",
        harness_src=str(HARNESS_DIR / "sqlite_olap_join_agg.c"),
        harness_flags=common_hflags + sqlflags,
        lib_groups=[sqlite_group],
        link_flags=["-lm", "-lpthread", "-ldl"],
    ))

    # =========================================================================
    # Domain 5: Structured Parsing & High-Speed Hashing (parsing_hash)
    # =========================================================================

    # 15. yyjson 0.10.0 JSON DOM parse + traversal + serialize
    yydir = require_dir("yyjson-0.10.0/src")
    yyflags = [f"-I{yydir}"]
    workloads.append(EvalWorkload(
        name="json_dom_parse_serialize",
        domain="parsing_hash",
        description="yyjson 0.10.0 nested JSON DOM parse, traversal, & serialization (pool allocator)",
        harness_src=str(HARNESS_DIR / "json_dom_parse_serialize.c"),
        harness_flags=common_hflags + yyflags,
        lib_groups=[SourceGroup("yyjson", [str(yydir / "yyjson.c")], yyflags, cache_key="yyjson")],
        link_flags=[],
    ))

    # 16. xxHash 0.8.2 pure-C scalar XXH32 + XXH64 + XXH3_64bits
    xxdir = require_dir("xxHash-0.8.2")
    xxflags = [f"-I{xxdir}", "-DXXH_VECTOR=XXH_SCALAR", "-DXXH_NO_INLINE_HINTS"]
    workloads.append(EvalWorkload(
        name="xxhash_xxh64_xxh3",
        domain="parsing_hash",
        description="xxHash 0.8.2 pure-C scalar XXH32 + XXH64 + XXH3_64bits (small keys + 64KB blocks)",
        harness_src=str(HARNESS_DIR / "xxhash_xxh64_xxh3.c"),
        harness_flags=common_hflags + xxflags,
        lib_groups=[SourceGroup("xxhash", [str(xxdir / "xxhash.c")], xxflags, cache_key="xxhash")],
        link_flags=[],
    ))

    return workloads


# ---------------------------------------------------------------------------
# Compilation, Library Cache, Linking & In-Process Timing Engine
# ---------------------------------------------------------------------------

@dataclass
class CompiledGroup:
    objs: List[str]
    archive_path: Optional[str]
    compile_ms: float
    text_bytes: int


class RealWorldEvalRunner:
    def __init__(
        self,
        gpucc_bin: str,
        gpucc_client_bin: str,
        daemon_sock: Optional[str],
        verify: bool,
        jobs: int,
        tmp_dir: Path,
        keep_bins_dir: Optional[Path],
    ):
        self.gpucc_bin = gpucc_bin
        self.gpucc_client_bin = gpucc_client_bin
        self.verify = verify
        self.jobs = max(1, jobs)
        self.tmp_dir = tmp_dir
        self.keep_bins_dir = keep_bins_dir
        self.daemon_sock = daemon_sock or f"/tmp/gpucc_realworld_eval_{os.getpid()}.sock"
        self._daemon_active = False
        self._gpu_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._group_cache: Dict[Tuple[str, str], CompiledGroup] = {}

    def resolve_bin(self, compiler: str) -> str:
        if compiler == "gpucc":
            return self.gpucc_bin
        if compiler == "gpucc-client":
            return self.gpucc_client_bin
        return shutil.which(compiler) or compiler

    def warmup_daemon(self) -> None:
        warm_c = self.tmp_dir / "_daemon_warmup.c"
        warm_o = self.tmp_dir / "_daemon_warmup.o"
        warm_c.write_text(
            "#include <stddef.h>\n#include <stdint.h>\n#include <stdio.h>\n"
            "#include <stdlib.h>\n#include <string.h>\n#include <time.h>\n"
            "int gpucc_eval_warmup(int x) { return x + 1; }\n",
            encoding="utf-8",
        )
        self._daemon_active = True
        last_err = ""
        for attempt in range(3):
            res = run_cmd(
                [
                    self.gpucc_client_bin,
                    "--daemon-sock", self.daemon_sock,
                    "-c", str(warm_c),
                    "-o", str(warm_o),
                ],
                timeout_s=45.0,
            )
            if res.returncode == 0 and os.path.isfile(warm_o):
                return
            last_err = (res.stderr or res.stdout).strip() or f"rc={res.returncode}"
            time.sleep(1.0)
        raise RuntimeError(
            f"Failed to start/warm gpucc daemon on {self.daemon_sock} after 3 attempts: {last_err}"
        )

    def stop_daemon(self) -> None:
        if not self._daemon_active:
            return
        try:
            run_cmd(
                [self.gpucc_client_bin, "--daemon-stop", "--daemon-sock", self.daemon_sock],
                timeout_s=10.0,
            )
        finally:
            for suffix in ("", ".lock", ".pid"):
                p = self.daemon_sock + suffix
                if os.path.exists(p):
                    try:
                        os.unlink(p)
                    except OSError:
                        pass
            self._daemon_active = False

    def _compile_sources(
        self,
        label_ctx: str,
        sources: Sequence[str],
        flags: Sequence[str],
        cpu_std_flag: str,
        mode: ModeSpec,
        out_dir: Path,
    ) -> Tuple[List[str], float]:
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        comp_bin = self.resolve_bin(mode.compiler)

        if mode.is_gpu:
            cmd: List[str] = [comp_bin]
            if mode.compiler == "gpucc-client":
                self._daemon_active = True
                cmd += ["--daemon-sock", self.daemon_sock]
            if self.verify:
                cmd.append("--verify")
            cmd.append(mode.opt_flag)

            if len(sources) == 1:
                obj_path = str(out_dir / (Path(sources[0]).stem + ".o"))
                cmd += list(flags) + ["-c", sources[0], "-o", obj_path]
                with self._gpu_lock:
                    res = run_cmd(cmd, timeout_s=240.0)
                if res.timed_out or res.returncode != 0 or not os.path.isfile(obj_path):
                    raise RuntimeError(
                        f"Compile failed [{label_ctx} / {mode.label}] (rc={res.returncode}): "
                        f"{(res.stderr or res.stdout)[-800:]}"
                    )
                return [obj_path], res.elapsed_ms

            cmd += ["--outdir", str(out_dir), "--batch-size", "128"] + list(flags) + list(sources)
            with self._gpu_lock:
                res = run_cmd(cmd, timeout_s=240.0)
            if res.timed_out or res.returncode != 0:
                raise RuntimeError(
                    f"Compile failed [{label_ctx} / {mode.label}] (rc={res.returncode}): "
                    f"{(res.stderr or res.stdout)[-800:]}"
                )
            objs = sorted(str(p) for p in out_dir.glob("*.o"))
            if len(objs) < len(sources):
                raise RuntimeError(
                    f"Compile incomplete [{label_ctx} / {mode.label}]: "
                    f"expected {len(sources)} .o files, got {len(objs)}"
                )
            return objs, res.elapsed_ms

        # CPU compiler (gcc / clang)
        base_flags = [cpu_std_flag, mode.opt_flag, "-w"] + list(flags)
        if len(sources) == 1:
            src = sources[0]
            obj_path = str(out_dir / (Path(src).stem + ".o"))
            res = run_cmd([comp_bin] + base_flags + ["-c", src, "-o", obj_path], timeout_s=240.0)
            if res.timed_out or res.returncode != 0 or not os.path.isfile(obj_path):
                raise RuntimeError(
                    f"Compile failed [{label_ctx} / {mode.label}] (rc={res.returncode}): "
                    f"{(res.stderr or res.stdout)[-800:]}"
                )
            return [obj_path], res.elapsed_ms

        t0 = time.perf_counter()
        workers = min(self.jobs, len(sources))
        objs_out: List[str] = []

        def _compile_one(idx_src: Tuple[int, str]) -> str:
            idx, src = idx_src
            obj_p = str(out_dir / f"{idx:04d}_{Path(src).stem}.o")
            r = run_cmd([comp_bin] + base_flags + ["-c", src, "-o", obj_p], timeout_s=240.0)
            if r.timed_out or r.returncode != 0 or not os.path.isfile(obj_p):
                raise RuntimeError(
                    f"Compile failed [{label_ctx} / {mode.label} / {os.path.basename(src)}] "
                    f"(rc={r.returncode}): {(r.stderr or r.stdout)[-600:]}"
                )
            return obj_p

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_compile_one, it) for it in enumerate(sources)]
            for fut in concurrent.futures.as_completed(futs):
                objs_out.append(fut.result())

        objs_out.sort()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return objs_out, elapsed_ms

    def _get_or_compile_group(
        self,
        workload_name: str,
        group: SourceGroup,
        mode: ModeSpec,
    ) -> CompiledGroup:
        if group.cache_key:
            ck = (group.cache_key, mode.label)
            with self._cache_lock:
                if ck in self._group_cache:
                    return self._group_cache[ck]
            out_dir = self.tmp_dir / "lib_cache" / group.cache_key / mode.safe_tag
        else:
            out_dir = self.tmp_dir / "work" / workload_name / mode.safe_tag / f"grp_{group.tag}"

        objs, c_ms = self._compile_sources(
            f"{workload_name}:{group.tag}",
            group.sources,
            group.flags,
            group.cpu_std_flag,
            mode,
            out_dir,
        )
        text_bytes = sum_objs_text_bytes(objs)
        archive_path: Optional[str] = None
        if group.as_archive:
            archive_path = str(out_dir / f"lib{group.tag}.a")
            if os.path.exists(archive_path):
                os.unlink(archive_path)
            ares = run_cmd(["ar", "rcs", archive_path] + objs, timeout_s=60.0)
            if ares.timed_out or ares.returncode != 0 or not os.path.isfile(archive_path):
                raise RuntimeError(f"ar failed for {group.tag}: {ares.stderr}")

        cg = CompiledGroup(objs=objs, archive_path=archive_path, compile_ms=c_ms, text_bytes=text_bytes)
        if group.cache_key:
            with self._cache_lock:
                self._group_cache[(group.cache_key, mode.label)] = cg
        return cg

    def prewarm_single_file_cpu_groups(
        self,
        wl: EvalWorkload,
        modes: Sequence[ModeSpec],
    ) -> None:
        """Compile single-file cached libraries (e.g. sqlite3.c, yyjson.c) across CPU modes in parallel
        before running timed executables so wall-clock suite time is fast while timing stays idle-CPU."""
        cpu_modes = [m for m in modes if not m.is_gpu]
        if len(cpu_modes) <= 1:
            return
        tasks: List[Tuple[SourceGroup, ModeSpec]] = []
        for grp in wl.lib_groups:
            if grp.cache_key and len(grp.sources) == 1:
                for m in cpu_modes:
                    if (grp.cache_key, m.label) not in self._group_cache:
                        tasks.append((grp, m))
        if len(tasks) <= 1:
            return

        def _worker(item: Tuple[SourceGroup, ModeSpec]) -> None:
            grp, m = item
            try:
                self._get_or_compile_group(wl.name, grp, m)
            except Exception:
                # Let benchmark_one re-run and surface the exact error cleanly
                pass

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(tasks), self.jobs)) as pool:
            list(pool.map(_worker, tasks))

    def benchmark_one(
        self,
        wl: EvalWorkload,
        mode: ModeSpec,
        repeats: int,
        scale: float,
    ) -> Dict[str, Any]:
        work_dir = self.tmp_dir / "work" / wl.name / mode.safe_tag
        work_dir.mkdir(parents=True, exist_ok=True)
        harness_dir = work_dir / "harness"
        exe_path = str(work_dir / f"{wl.name}.exe")

        try:
            # 1. Compile library source groups (using session cache for shared libs)
            compiled_groups: List[CompiledGroup] = []
            for grp in wl.lib_groups:
                compiled_groups.append(self._get_or_compile_group(wl.name, grp, mode))

            # 2. Compile harness with the SAME target compiler & optimization flag
            h_objs, h_ms = self._compile_sources(
                f"{wl.name}:harness",
                [wl.harness_src],
                wl.harness_flags,
                wl.cpu_std_flag,
                mode,
                harness_dir,
            )
            h_text = sum_objs_text_bytes(h_objs)

            total_compile_ms = h_ms + sum(g.compile_ms for g in compiled_groups)
            total_text_bytes = h_text + sum(g.text_bytes for g in compiled_groups)

            # 3. Link executable (harness first, then library objs / archives in order)
            link_inputs: List[str] = list(h_objs)
            for cg in compiled_groups:
                if cg.archive_path:
                    link_inputs.append(cg.archive_path)
                else:
                    link_inputs.extend(cg.objs)

            linker = "clang" if mode.compiler == "clang" else "gcc"
            lres = run_cmd([linker] + link_inputs + wl.link_flags + ["-o", exe_path], timeout_s=120.0)
            if lres.timed_out or lres.returncode != 0 or not os.path.isfile(exe_path):
                raise RuntimeError(
                    f"Link failed [{wl.name} / {mode.label}] (rc={lres.returncode}): "
                    f"{(lres.stderr or lres.stdout)[-800:]}"
                )

            # 4. Execute `repeats` times and parse in-process CLOCK_MONOTONIC metrics
            kernel_ms_runs: List[float] = []
            throughput_runs: List[float] = []
            digests: List[str] = []
            unit = ""
            scale_arg = f"{scale:.6g}"

            for _ in range(repeats):
                rres = run_cmd([exe_path, scale_arg], timeout_s=180.0)
                if rres.timed_out or rres.returncode != 0:
                    raise RuntimeError(
                        f"Runtime failure [{wl.name} / {mode.label}] (rc={rres.returncode}, "
                        f"timeout={rres.timed_out}): {(rres.stderr or rres.stdout)[-800:]}"
                    )
                m = EVAL_RESULT_RE.search(rres.stdout)
                if not m:
                    raise RuntimeError(
                        f"Malformed output [{wl.name} / {mode.label}]: stdout={rres.stdout!r} stderr={rres.stderr!r}"
                    )
                res_name, kms_s, thr_s, res_unit, res_digest = m.groups()
                if res_name != wl.name:
                    raise RuntimeError(
                        f"Workload name mismatch: expected {wl.name}, got {res_name}"
                    )
                kernel_ms_runs.append(float(kms_s))
                throughput_runs.append(float(thr_s))
                digests.append(res_digest.lower())
                unit = res_unit

            if len(set(digests)) != 1:
                raise RuntimeError(
                    f"Non-deterministic digest across repeats for [{wl.name} / {mode.label}]: {digests}"
                )

            # 5. Optionally preserve compiled binary & .o files for downstream codegen profiler
            kept_bin: Optional[str] = None
            if self.keep_bins_dir is not None:
                dest_dir = self.keep_bins_dir / wl.name / mode.safe_tag
                objs_dest = dest_dir / "objs"
                shutil.rmtree(dest_dir, ignore_errors=True)
                objs_dest.mkdir(parents=True, exist_ok=True)
                kept_exe = dest_dir / f"{wl.name}.exe"
                shutil.copy2(exe_path, kept_exe)
                kept_bin = str(kept_exe)
                for idx_o, o_path in enumerate(h_objs):
                    shutil.copy2(o_path, objs_dest / f"harness_{idx_o}_{Path(o_path).name}")
                for g_idx, (grp, cg) in enumerate(zip(wl.lib_groups, compiled_groups)):
                    g_dir = objs_dest / f"{g_idx:02d}_{grp.tag}"
                    g_dir.mkdir(parents=True, exist_ok=True)
                    for o_path in cg.objs:
                        shutil.copy2(o_path, g_dir / Path(o_path).name)

            rec: Dict[str, Any] = {
                "status": "OK",
                "domain": wl.domain,
                "digest": digests[0],
                "compile_ms": round(total_compile_ms, 3),
                "text_bytes": total_text_bytes,
                "kernel_min_ms": round(min(kernel_ms_runs), 3),
                "kernel_median_ms": round(statistics.median(kernel_ms_runs), 3),
                "kernel_runs_ms": [round(x, 3) for x in kernel_ms_runs],
                "throughput_max": round(max(throughput_runs), 3),
                "throughput_median": round(statistics.median(throughput_runs), 3),
                "throughput_unit": unit,
            }
            if kept_bin is not None:
                rec["kept_bin"] = kept_bin
            return rec
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Aggregations, Per-Domain & Overall Geomeans, and Baseline Diff Reporting
# ---------------------------------------------------------------------------

def geomean(vals: Sequence[float]) -> Optional[float]:
    clean = [max(v, 1e-6) for v in vals if v is not None and v > 0.0]
    if not clean:
        return None
    return math.exp(sum(math.log(v) for v in clean) / len(clean))


def pick_ref_mode(modes: Sequence[ModeSpec], preferred: Sequence[str]) -> Optional[str]:
    labels = [m.label for m in modes]
    for p in preferred:
        if p in labels:
            return p
    return None


def enrich_metrics(
    results: Dict[str, Dict[str, Dict[str, Any]]],
    modes: Sequence[ModeSpec],
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    gpu_o0 = pick_ref_mode(modes, ("gpucc-client:-O0", "gpucc:-O0"))
    gcc_o2 = pick_ref_mode(modes, ("gcc:-O2", "clang:-O2"))
    gcc_o3 = pick_ref_mode(modes, ("gcc:-O3", "clang:-O3"))

    for wname, mdict in results.items():
        def _ok_val(ref_label: Optional[str], key: str) -> Optional[float]:
            if ref_label and ref_label in mdict and mdict[ref_label].get("status") == "OK":
                return mdict[ref_label].get(key)
            return None

        t_g0 = _ok_val(gpu_o0, "kernel_median_ms")
        t_c2 = _ok_val(gcc_o2, "kernel_median_ms")
        t_c3 = _ok_val(gcc_o3, "kernel_median_ms")
        sz_c2 = _ok_val(gcc_o2, "text_bytes")

        for m in modes:
            rec = mdict.get(m.label)
            if not rec or rec.get("status") != "OK":
                continue
            tm = max(rec["kernel_median_ms"], 1e-6)
            rec["speedup_vs_gpu_o0"] = round(t_g0 / tm, 4) if (t_g0 and t_g0 > 0) else None
            rec["parity_vs_gcc_o2_pct"] = round(100.0 * t_c2 / tm, 2) if (t_c2 and t_c2 > 0) else None
            rec["parity_vs_gcc_o3_pct"] = round(100.0 * t_c3 / tm, 2) if (t_c3 and t_c3 > 0) else None
            rec["size_ratio_vs_gcc_o2"] = (
                round(rec["text_bytes"] / sz_c2, 4) if (sz_c2 and sz_c2 > 0) else None
            )

    return gpu_o0, gcc_o2, gcc_o3


def aggregate_bucket(
    workload_names: Sequence[str],
    results: Dict[str, Dict[str, Dict[str, Any]]],
    modes: Sequence[ModeSpec],
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    total_w = len(workload_names)
    for m in modes:
        ml = m.label
        recs = [
            results[w][ml]
            for w in workload_names
            if w in results and ml in results[w] and results[w][ml].get("status") == "OK"
        ]
        kmin = [r["kernel_min_ms"] for r in recs]
        kmed = [r["kernel_median_ms"] for r in recs]
        cms = [r["compile_ms"] for r in recs]
        sizes = [float(r["text_bytes"]) for r in recs]
        sp0 = [r["speedup_vs_gpu_o0"] for r in recs if r.get("speedup_vs_gpu_o0") is not None]
        p2 = [r["parity_vs_gcc_o2_pct"] / 100.0 for r in recs if r.get("parity_vs_gcc_o2_pct") is not None]
        p3 = [r["parity_vs_gcc_o3_pct"] / 100.0 for r in recs if r.get("parity_vs_gcc_o3_pct") is not None]
        sz2 = [r["size_ratio_vs_gcc_o2"] for r in recs if r.get("size_ratio_vs_gcc_o2") is not None]

        out[ml] = {
            "passed": len(recs),
            "total": total_w,
            "geomean_kernel_min_ms": round(geomean(kmin) or 0.0, 3),
            "geomean_kernel_median_ms": round(geomean(kmed) or 0.0, 3),
            "total_kernel_median_ms": round(sum(kmed), 3),
            "total_compile_ms": round(sum(cms), 3),
            "total_text_bytes": int(sum(sizes)),
            "geomean_speedup_vs_gpu_o0": round(geomean(sp0), 4) if sp0 else None,
            "geomean_parity_vs_gcc_o2_pct": round(100.0 * geomean(p2), 2) if p2 else None,
            "geomean_parity_vs_gcc_o3_pct": round(100.0 * geomean(p3), 2) if p3 else None,
            "geomean_size_ratio_vs_gcc_o2": round(geomean(sz2), 4) if sz2 else None,
        }
    return out


def print_summary_tables(
    overall: Dict[str, Dict[str, Any]],
    by_domain: Dict[str, Dict[str, Dict[str, Any]]],
    modes: Sequence[ModeSpec],
    gpu_o0_ref: Optional[str],
    gcc_o2_ref: Optional[str],
    gcc_o3_ref: Optional[str],
) -> None:
    w = 128
    print("\n" + "=" * w)
    print("PER-DOMAIN GEOMETRIC-MEAN PARITY & SPEEDUP SUMMARY")
    print(
        f"  Refs: gpu-O0={gpu_o0_ref or 'N/A'} | gcc-O2={gcc_o2_ref or 'N/A'} | gcc-O3={gcc_o3_ref or 'N/A'} "
        "| Parity% = 100 * T(ref)/T(mode) [100% = parity, higher = faster]"
    )
    print("=" * w)
    for dom, dsum in by_domain.items():
        first_mode = next(iter(dsum.values()))
        print(f"\n  [Domain: {dom} ({first_mode['total']} workloads)]")
        print(
            f"  {'Mode':<18} | {'Pass':>5} | {'Kern GM ms':>10} | {'Spdup/O0':>9} | "
            f"{'Parity/gcc-O2':>13} | {'Parity/gcc-O3':>13} | {'.text/gcc-O2':>12} | {'Comp ms':>9}"
        )
        print("  " + "-" * (w - 2))
        for m in modes:
            s = dsum[m.label]
            sp0 = f"{s['geomean_speedup_vs_gpu_o0']:.3f}x" if s["geomean_speedup_vs_gpu_o0"] is not None else "N/A"
            p2 = f"{s['geomean_parity_vs_gcc_o2_pct']:.1f}%" if s["geomean_parity_vs_gcc_o2_pct"] is not None else "N/A"
            p3 = f"{s['geomean_parity_vs_gcc_o3_pct']:.1f}%" if s["geomean_parity_vs_gcc_o3_pct"] is not None else "N/A"
            sz2 = f"{s['geomean_size_ratio_vs_gcc_o2']:.3f}x" if s["geomean_size_ratio_vs_gcc_o2"] is not None else "N/A"
            print(
                f"  {m.label:<18} | {s['passed']:>2d}/{s['total']:<2d} | {s['geomean_kernel_median_ms']:>10.2f} | "
                f"{sp0:>9} | {p2:>13} | {p3:>13} | {sz2:>12} | {s['total_compile_ms']:>9.1f}"
            )

    print("\n" + "=" * w)
    print("OVERALL REAL-WORLD SUITE GEOMETRIC-MEAN SUMMARY")
    print("=" * w)
    print(
        f"{'Mode':<18} | {'Pass':>5} | {'Kern Min GM':>11} | {'Kern Med GM':>11} | "
        f"{'Spdup/O0':>9} | {'Parity/gcc-O2':>13} | {'Parity/gcc-O3':>13} | "
        f"{'.text/gcc-O2':>12} | {'.text Tot KB':>12}"
    )
    print("-" * w)
    for m in modes:
        s = overall[m.label]
        sp0 = f"{s['geomean_speedup_vs_gpu_o0']:.3f}x" if s["geomean_speedup_vs_gpu_o0"] is not None else "N/A"
        p2 = f"{s['geomean_parity_vs_gcc_o2_pct']:.1f}%" if s["geomean_parity_vs_gcc_o2_pct"] is not None else "N/A"
        p3 = f"{s['geomean_parity_vs_gcc_o3_pct']:.1f}%" if s["geomean_parity_vs_gcc_o3_pct"] is not None else "N/A"
        sz2 = f"{s['geomean_size_ratio_vs_gcc_o2']:.3f}x" if s["geomean_size_ratio_vs_gcc_o2"] is not None else "N/A"
        print(
            f"{m.label:<18} | {s['passed']:>2d}/{s['total']:<2d} | "
            f"{s['geomean_kernel_min_ms']:>11.2f} | {s['geomean_kernel_median_ms']:>11.2f} | "
            f"{sp0:>9} | {p2:>13} | {p3:>13} | {sz2:>12} | {s['total_text_bytes'] / 1024.0:>11.1f}K"
        )
    print("=" * w)


def compare_with_baseline(curr_payload: Dict[str, Any], baseline_path: str) -> Dict[str, Any]:
    with open(baseline_path, "r", encoding="utf-8") as f:
        base_payload = json.load(f)

    base_wls = base_payload.get("workloads", {})
    curr_wls = curr_payload.get("workloads", {})
    common = [w for w in curr_wls if w in base_wls]
    diffs: Dict[str, Any] = {}

    print("\n" + "=" * 112)
    print(f"BASELINE COMPARISON vs {baseline_path} ({len(common)} common workloads)")
    print("  (+% Speedup = faster generated code | -% .text Delta = smaller code | +% Parity Delta = closer to gcc-O2)")
    print("=" * 112)
    print(
        f"{'Mode':<18} | {'Kernel Speedup':>18} | {'Parity/gcc-O2 Δ':>16} | "
        f"{'.text Size Delta':>17} | {'Compile-Time Δ':>16}"
    )
    print("-" * 112)

    curr_modes = curr_payload.get("meta", {}).get("modes", [])
    for ml in curr_modes:
        b_kt, c_kt = [], []
        b_p2, c_p2 = [], []
        b_sz, c_sz = 0, 0
        b_cp, c_cp = 0.0, 0.0
        for w in common:
            br = base_wls[w].get(ml)
            cr = curr_wls[w].get(ml)
            if not br or not cr or br.get("status") != "OK" or cr.get("status") != "OK":
                continue
            b_kt.append(float(br["kernel_median_ms"]))
            c_kt.append(float(cr["kernel_median_ms"]))
            if br.get("parity_vs_gcc_o2_pct") and cr.get("parity_vs_gcc_o2_pct"):
                b_p2.append(float(br["parity_vs_gcc_o2_pct"]) / 100.0)
                c_p2.append(float(cr["parity_vs_gcc_o2_pct"]) / 100.0)
            b_sz += int(br["text_bytes"])
            c_sz += int(cr["text_bytes"])
            b_cp += float(br["compile_ms"])
            c_cp += float(cr["compile_ms"])

        if not c_kt:
            continue
        b_gm = max(geomean(b_kt) or 1e-6, 1e-6)
        c_gm = max(geomean(c_kt) or 1e-6, 1e-6)
        sp_pct = ((b_gm - c_gm) / b_gm) * 100.0
        sp_x = b_gm / c_gm
        sz_pct = ((c_sz - b_sz) / max(b_sz, 1)) * 100.0
        cp_pct = ((c_cp - b_cp) / max(b_cp, 1e-6)) * 100.0
        p2_delta = None
        p2_str = "N/A"
        if b_p2 and c_p2:
            p2_delta = round(100.0 * ((geomean(c_p2) or 0.0) - (geomean(b_p2) or 0.0)), 2)
            p2_str = f"{p2_delta:+.2f} pp"

        diffs[ml] = {
            "common_workloads": len(c_kt),
            "kernel_speedup_pct": round(sp_pct, 3),
            "kernel_speedup_x": round(sp_x, 4),
            "parity_gcc_o2_delta_pp": p2_delta,
            "text_size_delta_pct": round(sz_pct, 3),
            "compile_time_delta_pct": round(cp_pct, 3),
        }
        print(
            f"{ml:<18} | {sp_pct:>+8.2f}% ({sp_x:>5.2f}x) | {p2_str:>16} | "
            f"{sz_pct:>+16.2f}% | {cp_pct:>+15.2f}%"
        )
    print("=" * 112)
    return diffs


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Real-World Software Evaluation & In-Process Benchmark Suite for gpucc."
    )
    p.add_argument(
        "--modes",
        default=DEFAULT_MODES,
        help=f"Comma-separated compiler:opt modes (default: {DEFAULT_MODES})",
    )
    p.add_argument(
        "--domain",
        choices=("all",) + ALL_DOMAINS,
        default="all",
        help="Filter workloads by domain (default: all)",
    )
    p.add_argument(
        "--filter",
        default="",
        help="Case-insensitive substring filter on workload name or domain",
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke-evaluation scale (scale=0.25, default repeats=1)",
    )
    p.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Explicit iteration scale factor passed as argv[1] to harnesses (default: 0.25 if --quick else 1.0)",
    )
    p.add_argument(
        "--repeats",
        type=int,
        default=None,
        help="Number of execution repeats per binary (default: 1 if --quick else 3)",
    )
    p.add_argument(
        "--daemon-sock",
        default=None,
        help="Private Unix domain socket path for gpucc-client modes (auto-started and auto-stopped)",
    )
    p.add_argument(
        "--keep-bins",
        default=None,
        help="Directory to preserve compiled binaries and .o files for downstream codegen inspection",
    )
    p.add_argument(
        "--json-out",
        default=None,
        help="Write complete real-world benchmark metrics report to JSON path",
    )
    p.add_argument(
        "--compare-json",
        "--baseline-json",
        dest="compare_json",
        default=None,
        help="Compare against a previously saved JSON report and print deltas",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Pass --verify to gpucc / gpucc-client compilations",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=min(16, os.cpu_count() or 8),
        help="Worker threads for multi-file CPU compiler modes (default: min(16, nproc))",
    )
    p.add_argument(
        "--gpucc-bin",
        default=os.environ.get(
            "GPUCC_BIN",
            str(REPO_ROOT / "build" / "gpucc")
            if (REPO_ROOT / "build" / "gpucc").is_file()
            else str(MAIN_ROOT / "build" / "gpucc"),
        ),
        help="Path to gpucc binary",
    )
    p.add_argument(
        "--gpucc-client-bin",
        default=os.environ.get(
            "GPUCC_CLIENT_BIN",
            str(REPO_ROOT / "build" / "gpucc-client")
            if (REPO_ROOT / "build" / "gpucc-client").is_file()
            else str(MAIN_ROOT / "build" / "gpucc-client"),
        ),
        help="Path to gpucc-client binary",
    )
    p.add_argument(
        "--benchmarks-dir",
        default=os.environ.get(
            "GPUCC_BENCHMARKS_DIR",
            str(REPO_ROOT / "benchmarks")
            if (REPO_ROOT / "benchmarks").is_dir()
            else str(MAIN_ROOT / "benchmarks"),
        ),
        help="Path to benchmarks/ directory containing upstream C libraries",
    )
    p.add_argument(
        "--list",
        action="store_true",
        help="List all configured real-world workloads and exit",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    bench_root = Path(args.benchmarks_dir)

    workloads = build_workload_catalog(bench_root)
    if args.domain != "all":
        workloads = [w for w in workloads if w.domain == args.domain]
    if args.filter:
        needle = args.filter.lower()
        workloads = [
            w for w in workloads
            if needle in w.name.lower() or needle in w.domain.lower() or needle in w.description.lower()
        ]

    if args.list:
        print(f"Real-World Evaluation Suite ({len(workloads)} workloads):")
        for idx, w in enumerate(workloads, 1):
            n_src = 1 + sum(len(g.sources) for g in w.lib_groups)
            print(f"  {idx:02d}. [{w.domain:<12}] {w.name:<28} ({n_src:>3d} .c) - {w.description}")
        return 0

    if not workloads:
        print(f"ERROR: No workloads matched --domain={args.domain} --filter={args.filter!r}", file=sys.stderr)
        return 2

    modes = parse_modes(args.modes)
    repeats = args.repeats if args.repeats is not None else (1 if args.quick else 3)
    scale = args.scale if args.scale is not None else (0.25 if args.quick else 1.0)
    if repeats < 1 or scale <= 0.0:
        raise ValueError("--repeats must be >= 1 and --scale must be > 0")

    keep_bins_dir = Path(args.keep_bins).resolve() if args.keep_bins else None
    if keep_bins_dir is not None:
        keep_bins_dir.mkdir(parents=True, exist_ok=True)

    tmp_dir = Path(f"/tmp/gpucc_realworld_eval_{os.getpid()}")
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    runner = RealWorldEvalRunner(
        gpucc_bin=args.gpucc_bin,
        gpucc_client_bin=args.gpucc_client_bin,
        daemon_sock=args.daemon_sock,
        verify=args.verify,
        jobs=args.jobs,
        tmp_dir=tmp_dir,
        keep_bins_dir=keep_bins_dir,
    )

    t_suite_start = time.perf_counter()
    try:
        if any(m.compiler == "gpucc-client" for m in modes):
            runner.warmup_daemon()

        golden_mode = pick_ref_mode(
            modes,
            ("gcc:-O2", "gcc:-O3", "clang:-O2", "clang:-O3", "gcc:-O0", "clang:-O0"),
        ) or modes[0].label

        print(
            f"=== gpucc Real-World Software Evaluation Suite | workloads={len(workloads)} | "
            f"modes={len(modes)} | repeats={repeats} | scale={scale:g} | golden={golden_mode} ===",
            flush=True,
        )

        results: Dict[str, Dict[str, Dict[str, Any]]] = {}
        failures: List[str] = []

        for idx, wl in enumerate(workloads, 1):
            print(f"\n[{idx:02d}/{len(workloads):02d}] {wl.name} ({wl.domain}) — {wl.description}", flush=True)
            runner.prewarm_single_file_cpu_groups(wl, modes)
            w_res: Dict[str, Dict[str, Any]] = {}
            for m in modes:
                try:
                    w_res[m.label] = runner.benchmark_one(wl, m, repeats=repeats, scale=scale)
                except Exception as exc:
                    w_res[m.label] = {"status": "FAIL", "domain": wl.domain, "error": str(exc)}
                    failures.append(f"{wl.name} [{m.label}]: {exc}")
                    print(f"  {m.label:<18} | FAIL | {exc}", file=sys.stderr, flush=True)

            # Verify 64-bit deterministic digest across all passing modes against golden
            g_rec = w_res.get(golden_mode)
            golden_digest = g_rec["digest"] if (g_rec and g_rec.get("status") == "OK") else None
            if golden_digest is None:
                for m in modes:
                    if w_res[m.label].get("status") == "OK":
                        golden_digest = w_res[m.label]["digest"]
                        break

            t_g0 = None
            for cand in ("gpucc-client:-O0", "gpucc:-O0"):
                if cand in w_res and w_res[cand].get("status") == "OK":
                    t_g0 = w_res[cand]["kernel_median_ms"]
                    break
            t_c2 = None
            for cand in ("gcc:-O2", "clang:-O2"):
                if cand in w_res and w_res[cand].get("status") == "OK":
                    t_c2 = w_res[cand]["kernel_median_ms"]
                    break

            for m in modes:
                rec = w_res[m.label]
                if rec.get("status") != "OK":
                    continue
                if golden_digest and rec["digest"] != golden_digest:
                    msg = (
                        f"DIGEST MISMATCH {wl.name} [{m.label}]: "
                        f"expected {golden_digest} ({golden_mode}), got {rec['digest']}"
                    )
                    rec["status"] = "DIGEST_MISMATCH"
                    rec["error"] = msg
                    failures.append(msg)
                    print(f"  {m.label:<18} | MISMATCH | {msg}", file=sys.stderr, flush=True)
                    continue

                sp0 = f"{t_g0 / max(rec['kernel_median_ms'], 1e-6):5.2f}x" if t_g0 else "  N/A "
                p2 = f"{100.0 * t_c2 / max(rec['kernel_median_ms'], 1e-6):5.1f}%" if t_c2 else "  N/A "
                print(
                    f"  {m.label:<18} | OK | kern={rec['kernel_min_ms']:>7.2f}/{rec['kernel_median_ms']:<7.2f}ms "
                    f"| {rec['throughput_median']:>8.2f} {rec['throughput_unit']:<6} "
                    f"| sp0={sp0} | gcc2={p2} | .text={rec['text_bytes']/1024.0:>7.1f}KB "
                    f"| comp={rec['compile_ms']:>7.1f}ms | {rec['digest']}",
                    flush=True,
                )

            results[wl.name] = w_res

        gpu_o0_ref, gcc_o2_ref, gcc_o3_ref = enrich_metrics(results, modes)

        all_names = [w.name for w in workloads]
        overall_summary = aggregate_bucket(all_names, results, modes)
        domain_summary: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for dom in ALL_DOMAINS:
            dnames = [w.name for w in workloads if w.domain == dom]
            if dnames:
                domain_summary[dom] = aggregate_bucket(dnames, results, modes)

        print_summary_tables(
            overall_summary, domain_summary, modes, gpu_o0_ref, gcc_o2_ref, gcc_o3_ref
        )

        wall_s = round(time.perf_counter() - t_suite_start, 3)
        payload: Dict[str, Any] = {
            "meta": {
                "modes": [m.label for m in modes],
                "domains": list(domain_summary.keys()),
                "workloads_count": len(workloads),
                "golden_mode": golden_mode,
                "gpu_o0_reference": gpu_o0_ref,
                "gcc_o2_reference": gcc_o2_ref,
                "gcc_o3_reference": gcc_o3_ref,
                "repeats": repeats,
                "scale": scale,
                "quick": args.quick,
                "verify": args.verify,
                "keep_bins": str(keep_bins_dir) if keep_bins_dir else None,
                "wall_time_s": wall_s,
                "failures": failures,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            "summary": overall_summary,
            "by_domain": domain_summary,
            "workloads": results,
        }

        if args.compare_json:
            payload["baseline_diff"] = compare_with_baseline(payload, args.compare_json)

        if args.json_out:
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"\nSaved JSON report -> {out_p} (total wall time: {wall_s:.2f}s)", flush=True)
        else:
            print(f"\nCompleted evaluation run in {wall_s:.2f}s.", flush=True)

        if failures:
            print(f"\nERROR: {len(failures)} failure(s) detected:", file=sys.stderr)
            for fmsg in failures:
                print(f"  - {fmsg}", file=sys.stderr)
            return 1
        return 0
    finally:
        runner.stop_daemon()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
