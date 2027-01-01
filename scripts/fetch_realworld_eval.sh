#!/usr/bin/env bash
# Idempotently fetch real-world C open-source libraries into benchmarks/
# for the gpucc Real-World Software Evaluation & Benchmark Suite.
# Safe to run from either the main repo or a git worktree.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

find_main_repo_root() {
  local root="$1"
  if [ -f "${root}/.git" ]; then
    local line
    line="$(head -n 1 "${root}/.git" || true)"
    if [[ "${line}" == gitdir:* ]]; then
      local raw="${line#gitdir:}"
      raw="${raw#"${raw%%[![:space:]]*}"}"
      local gdir
      if [[ "${raw}" = /* ]]; then
        gdir="${raw}"
      else
        gdir="$(cd "${root}" && cd "${raw}" && pwd)"
      fi
      if [[ "${gdir}" == *"/.git/worktrees/"* ]]; then
        echo "${gdir%%/.git/worktrees/*}"
        return
      fi
    fi
  fi
  echo "${root}"
}

MAIN_ROOT="$(find_main_repo_root "${REPO_ROOT}")"
BENCH_DIR="${GPUCC_BENCHMARKS_DIR:-${MAIN_ROOT}/benchmarks}"
mkdir -p "${BENCH_DIR}"
cd "${BENCH_DIR}"

echo "[fetch_realworld_eval] Target benchmarks directory: ${BENCH_DIR}"

# ---------------------------------------------------------------------------
# Core existing real-world packages (idempotent fallback if missing)
# ---------------------------------------------------------------------------
if [ ! -d zlib-1.3.1 ]; then
  echo "[fetch_realworld_eval] Fetching zlib-1.3.1..."
  curl -fsSL https://github.com/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.gz | tar xz
fi

if [ ! -d lua-5.4.7 ]; then
  echo "[fetch_realworld_eval] Fetching lua-5.4.7..."
  curl -fsSL https://www.lua.org/ftp/lua-5.4.7.tar.gz | tar xz
fi

if [ ! -d zstd-1.5.6 ]; then
  echo "[fetch_realworld_eval] Fetching zstd-1.5.6..."
  curl -fsSL https://github.com/facebook/zstd/releases/download/v1.5.6/zstd-1.5.6.tar.gz | tar xz
fi

if [ ! -d mbedtls-2.28.9 ]; then
  echo "[fetch_realworld_eval] Fetching mbedtls-2.28.9..."
  curl -fsSL https://github.com/Mbed-TLS/mbedtls/archive/refs/tags/v2.28.9.tar.gz | tar xz
fi

if [ ! -d sqlite-amalgamation-3470200 ]; then
  echo "[fetch_realworld_eval] Fetching sqlite-amalgamation-3470200..."
  curl -fsSL https://www.sqlite.org/2024/sqlite-amalgamation-3470200.zip -o sqlite.zip
  unzip -q -o sqlite.zip
  rm -f sqlite.zip
fi

if [ ! -d ffmpeg-7.1 ]; then
  echo "[fetch_realworld_eval] Fetching & configuring pure-C ffmpeg-7.1..."
  curl -fsSL https://ffmpeg.org/releases/ffmpeg-7.1.tar.xz | tar xJ
  (
    cd ffmpeg-7.1
    ./configure --disable-asm --disable-inline-asm --disable-x86asm \
      --disable-doc --disable-programs --disable-network --disable-autodetect \
      --disable-zlib --disable-bzlib --disable-lzma
  )
fi

# ---------------------------------------------------------------------------
# Extended pure-C real-world evaluation packages
# ---------------------------------------------------------------------------
if [ ! -d lz4-1.10.0 ]; then
  echo "[fetch_realworld_eval] Fetching lz4-1.10.0..."
  curl -fsSL https://github.com/lz4/lz4/archive/refs/tags/v1.10.0.tar.gz | tar xz
fi

if [ ! -d xxHash-0.8.2 ]; then
  echo "[fetch_realworld_eval] Fetching xxHash-0.8.2..."
  curl -fsSL https://github.com/Cyan4973/xxHash/archive/refs/tags/v0.8.2.tar.gz | tar xz
fi

if [ ! -d yyjson-0.10.0 ]; then
  echo "[fetch_realworld_eval] Fetching yyjson-0.10.0..."
  curl -fsSL https://github.com/ibireme/yyjson/archive/refs/tags/0.10.0.tar.gz | tar xz
fi

if [ ! -d bzip2-1.0.8 ]; then
  echo "[fetch_realworld_eval] Fetching bzip2-1.0.8..."
  curl -fsSL https://sourceware.org/pub/bzip2/bzip2-1.0.8.tar.gz | tar xz
fi

if [ ! -f qoi/qoi.h ]; then
  echo "[fetch_realworld_eval] Fetching qoi (single-header lossless image codec)..."
  mkdir -p qoi
  curl -fsSL https://raw.githubusercontent.com/phoboslab/qoi/master/qoi.h -o qoi/qoi.h
  curl -fsSL https://raw.githubusercontent.com/phoboslab/qoi/master/LICENSE -o qoi/LICENSE || true
fi

echo "[fetch_realworld_eval] All real-world evaluation packages are ready in ${BENCH_DIR}:"
ls -1 "${BENCH_DIR}"
