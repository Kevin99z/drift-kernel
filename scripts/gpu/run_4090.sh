#!/usr/bin/env bash
# Build, verify and benchmark the CUDA batched environment on an RTX 4090 (sm_89). Writes build/gpu-report/*.json.
#
#   scripts/gpu/run_4090.sh                       # public synthetic vehicle and authored canal course
#   PRIVATE=/path/to/private-dir scripts/gpu/run_4090.sh
#       PRIVATE must contain orbit-training-wing.json, skills/orbit-countersteer-v2-wing/, tracks/canal-envelope-v1.json
#       and optionally runs/phaseout2-C-w0-s42/best.zip (copy them yourself; they are not part of the repository).
#
# Requires: CUDA 12.x (nvcc), CMake >= 3.18, a C++17 host compiler, Python 3.10+ with numpy, gymnasium,
# stable-baselines3, pybind11 and a CUDA build of torch. Seeds used: 58000+, never the 71000-71063 test range.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PYTHON:-python3}
OUT=$ROOT/build/gpu-report
mkdir -p "$OUT"
cd "$ROOT"
export PYTHONPATH=$ROOT/python

echo "== environment"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee "$OUT/gpu.txt"
nvcc --version | tail -2 | tee -a "$OUT/gpu.txt"
"$PY" -c "import torch, numpy; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))" | tee -a "$OUT/gpu.txt"

echo "== build (Release, DK_PYTHON, DK_CUDA, sm_89, -fmad=false)"
cmake -S . -B build/cuda -DCMAKE_BUILD_TYPE=Release -DDK_PYTHON=ON -DDK_CUDA=ON -DDK_CUDA_ARCHITECTURES=89 \
      -DPython3_EXECUTABLE="$(command -v "$PY")" 2>&1 | tail -3
cmake --build build/cuda -j"$(nproc)" 2>&1 | tee "$OUT/build.log" | grep -E "error|warning|registers|spill|stack frame" || true
ctest --test-dir build/cuda --output-on-failure | tail -3

echo "== Python tests (CPU double parity and float smoke)"
"$PY" -m unittest discover -s python/tests 2>&1 | tail -3

ARGS=()
if [ -n "${PRIVATE:-}" ]; then
  ARGS=(--config "$PRIVATE/orbit-training-wing.json" --skill "$PRIVATE/skills/orbit-countersteer-v2-wing" --track "$PRIVATE/tracks/canal-envelope-v1.json")
fi

echo "== GPU float vs CPU float, lockstep (same resets and controls)"
"$PY" scripts/gpu/compare.py --backends cpu32 cuda32 --mode lockstep --envs 256 --decisions 400 --seed 58000 "${ARGS[@]}" --json "$OUT/lockstep-cpu32-cuda32.json"
echo "== GPU float vs CPU double, lockstep"
"$PY" scripts/gpu/compare.py --backends cpu64 cuda32 --mode lockstep --envs 256 --decisions 400 --seed 58000 "${ARGS[@]}" --json "$OUT/lockstep-cpu64-cuda32.json"
echo "== outcome distributions (closed loop)"
POLICY=()
if [ -n "${PRIVATE:-}" ] && [ -f "$PRIVATE/runs/phaseout2-C-w0-s42/best.zip" ]; then POLICY=(--checkpoint "$PRIVATE/runs/phaseout2-C-w0-s42/best.zip"); fi
"$PY" scripts/gpu/compare.py --backends cpu32 cuda32 --mode outcomes --envs 256 --episodes 1024 --seed 58100 "${ARGS[@]}" "${POLICY[@]}" --json "$OUT/outcomes-cpu32-cuda32.json"
"$PY" scripts/gpu/compare.py --backends cpu64 cuda32 --mode outcomes --envs 256 --episodes 1024 --seed 58100 "${ARGS[@]}" "${POLICY[@]}" --json "$OUT/outcomes-cpu64-cuda32.json"
if [ -n "${PRIVATE:-}" ] && [ -f "$PRIVATE/human-replay/canal-470e4ed1.json" ]; then
  "$PY" scripts/gpu/compare.py --backends cpu32 cuda32 --mode lockstep --envs 64 --decisions 300 --replay "$PRIVATE/human-replay/canal-470e4ed1.json" \
        "${ARGS[@]}" --json "$OUT/lockstep-replay-cpu32-cuda32.json"
fi

echo "== throughput: 1k/4k/16k environments, AoS and word-interleaved slots, random and MLP policy"
"$PY" scripts/gpu/benchmark.py --backend cuda32 --envs 1024 4096 16384 --interleaved both --seconds 10 "${ARGS[@]}" --json "$OUT/benchmark-cuda32.json"
"$PY" scripts/gpu/benchmark.py --backend cuda32 --envs 16384 --interleaved both --policy mlp --seconds 10 "${ARGS[@]}" --json "$OUT/benchmark-cuda32-mlp.json"
OMP_NUM_THREADS=1 "$PY" scripts/gpu/benchmark.py --backend cpu32 --envs 64 --seconds 10 "${ARGS[@]}" --json "$OUT/benchmark-cpu32.json"
echo "reports in $OUT"
