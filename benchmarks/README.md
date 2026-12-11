# Benchmark results

Saved output of `run_all.sh` on the Jetson Orin Nano (MAXN_SUPER, `sudo jetson_clocks`: CPU and
GPU pinned at their maximum clocks), commit `728b850`, recording `results/bench_open.cvms`
(290 scans, about 18k points each; 3 passes, first 10 scans of each pass excluded = 870 scans).
`environment.txt` records the clocks at run time. Every run produced the same final map
(1115 occupied, 7351 inflated, 3004 heat cells), and the GPU maps are bit-identical to the CPU's.

To reproduce: build (`cmake -S . -B build && cmake --build build -j2`), put the recordings in
`results/`, run `sudo jetson_clocks`, then `./benchmarks/run_all.sh`. Close other programs
first: a busy browser on the same board added 1 ms and large spikes to a first attempt.

## Files

| File | What it is |
|---|---|
| `cpu.txt` | `bench_cpu`, COAST's CPU map, no timers |
| `gpu_explicit.txt`, `gpu_zerocopy.txt`, `gpu_managed.txt` | `bench_gpu --mem <mode>`, no timers: the end-to-end numbers |
| `gpu_*_phases.txt` | the same with `--phases`: per-phase table for each memory mode |
| `live_cpu_vs_gpu.txt` | `voxelmap_live` fed the recording at 10 Hz with both lanes on: CPU and GPU phase by phase |
| `environment.txt` | date, commit, power mode, clocks |

## Summary

End to end, `update_from_scan`, timers off (ms per scan):

| | CPU | GPU explicit | GPU zero-copy | GPU managed |
|---|---|---|---|---|
| mean | 37.24 | 12.19 | 12.05 | 12.26 |
| p95 | 40.70 | 14.27 | 13.86 | 14.12 |
| speedup (mean) | 1.0x | 3.1x | 3.1x | 3.0x |

GPU path per memory mode, with timers (ms per scan, from `gpu_*_phases.txt`):

| | explicit | zero-copy | managed |
|---|---|---|---|
| copy in + clear | 0.39 | 0.36 | 0.47 |
| kernels (inflate + band + heat) | 0.64 | 0.62 | 0.83 |
| copy out | 0.18 | 0.04 | 0.04 |
| unpack into host set/map | 1.10 | 1.04 | 1.05 |

Zero-copy removes the copy-out at no cost to the kernels; managed memory also removes it but
slows every kernel; overall the modes differ by about 1%, within run-to-run noise.

CPU vs GPU phase by phase (`live_cpu_vs_gpu.txt`, timers on, 319 scans):

| phase | CPU | GPU | speedup |
|---|---|---|---|
| raycast | 6.73 | 6.74 | 1.0x |
| inflation (4a) | 4.38 | 0.15 kernel | ~29x |
| heat (4b) | 25.01 | 0.44 kernels | ~57x |
| inflation + heat incl. copies and unpacking | 29.39 | 2.46 | 11.9x |
| KD-tree | 2.13 | 2.23 | 1.0x |
| total | 39.02 | 13.12 | 3.0x |
