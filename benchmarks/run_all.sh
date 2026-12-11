#!/usr/bin/env bash
# Reproduces every benchmark in benchmarks/ (run from anywhere; output lands next to this script).
#
# Needs: a Release build in build/ (cmake -S . -B build && cmake --build build -j2), the
# recordings in results/ (gitignored), and `sudo jetson_clocks` first so clocks are pinned.
# The live CPU-vs-GPU table additionally needs ROS 2 Jazzy (and ~/livox_ws for the launch file).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=benchmarks
REC=results/bench_open.cvms

{
    echo "date:    $(date -Is)"
    echo "commit:  $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- . ':!benchmarks' || echo ' (+ local changes)')"
    echo "power:   $(nvpmodel -q 2>/dev/null | head -1)"
    echo "cpu0:    $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq) / $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq) kHz (min / max)"
    G=/sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu
    [ -d "$G" ] && echo "gpu:     $(cat $G/min_freq) / $(cat $G/max_freq) Hz (min / max)"
} > $OUT/environment.txt

# 1. End to end, no timers: CPU baseline and the GPU in each memory mode (3 passes = 870 scans).
./build/bench_cpu "$REC" --repeat 3 > $OUT/cpu.txt
for m in explicit zerocopy managed; do
    ./build/bench_gpu "$REC" --repeat 3 --mem "$m" > "$OUT/gpu_$m.txt"
done

# 2. Per-phase breakdown of the GPU path (timers on; each phase synchronises the GPU).
for m in explicit zerocopy managed; do
    ./build/bench_gpu "$REC" --repeat 3 --mem "$m" --phases > "$OUT/gpu_${m}_phases.txt"
done

# 3. CPU-vs-GPU per-phase table from the live node, fed the same recording at 10 Hz
#    (one pass of 290 scans). Skipped when ROS 2 is not available.
if [ -f /opt/ros/jazzy/setup.bash ]; then
    set +u
    source /opt/ros/jazzy/setup.bash
    [ -f ~/livox_ws/install/setup.bash ] && source ~/livox_ws/install/setup.bash
    set -u
    timeout -s INT 35 ros2 launch launch/voxelmap_demo.launch.py cpu:=true replay:="$REC" \
        > $OUT/live_cpu_vs_gpu.log 2>&1 || true
    # keep the final comparison table printed on Ctrl-C (the node's only non-[INFO] output)
    grep '^\[voxelmap_live' $OUT/live_cpu_vs_gpu.log | grep -v '\[INFO\]' \
        | sed 's/^\[voxelmap_live-[0-9]*\] //' > $OUT/live_cpu_vs_gpu.txt || true
    rm -f $OUT/live_cpu_vs_gpu.log
fi
echo "done: $(ls $OUT)"
