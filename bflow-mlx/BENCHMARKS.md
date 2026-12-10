# Benchmark BFlow on TUM-VIE

The benchmark freezes the same event slices for the original native MLX model and the optimized implementation. It runs both cameras with `E_LU5_BD10_lowpyramid`, 12 GRU iterations, 1280 × 720 input, TUM-VIE polarity, and TF32 enabled. Cached renders draw the left camera at 1280 × 720 and show results for both cameras.

## Build on the Mac

In the VS Code terminal, use a native arm64 shell and select your Xcode installation with the Metal toolchain available. From the repository checkout, run the following commands.

```bash
cd "$HOME/Documents/git/TCSS_570/bflow-mlx"
brew install cmake hdf5 opencv ffmpeg

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_DEPLOYMENT_TARGET="$(sw_vers -productVersion)" \
  -DBFLOW_WITH_HDF5=ON -DBFLOW_BUILD_STEREO_RENDERER=ON
cmake --build build --parallel
./build/bflow-mlx --mlx-version

test -x .export-env/bin/python || python3 -m venv .export-env
.export-env/bin/python -m pip install numpy h5py hdf5plugin safetensors
```

The deployment target above matches the current Mac. Choose your intended minimum explicitly when distributing the build. CMake can find a compatible installed Metal-enabled MLX package or fetch the pinned v0.32.4. The two C++ benchmark executables use native HDF5 and MLX. A Python 3.11 or newer environment runs the benchmark orchestration, schedule generation, and comparison of saved results. PyTorch is only needed when regenerating the fixtures with the [checkpoint exporter](README.md#export-the-checkpoint-and-check-parity).

By default, the runner supplies the native filter directory bundled with `hdf5plugin` to the child processes. You can export `HDF5_PLUGIN_PATH` first to use an existing native filter directory. The TUM-VIE Blosc/Zstandard filter must load in the native HDF5 library as well as in `h5py`.

## Preflight, smoke test, and full run

Place the matching exported weights and the existing 1- and 12-iteration PyTorch fixtures in `output/`, or point the runner to them with the file arguments shown below. The files for each recording are named `<sequence>-events_left.h5` and `<sequence>-events_right.h5` inside the sequence directory. Paths are configurable.

```bash
data_root="$HOME/Documents/git/TCSS_570/data/tum-vie"

# Plan all three sequences and verify the HDF5 event datasets and filters.
.export-env/bin/python scripts/benchmark_tum_vie.py \
  --data-root "$data_root" --plan-only
```

Each plan records both camera clock bounds and the shared 250 ms reference grid. Each row names the exact half-open input interval `[ref − 312500, ref + 512500)` in microseconds and the half-open HDF5 event indices for each camera. The full run saves its own frozen schedule and verifies the recording identities and schedule hash around the native jobs.

```bash
# Smoke test the first ten complete stereo references of each sequence.
.export-env/bin/python scripts/benchmark_tum_vie.py \
  --data-root "$data_root" --sequences bike-night floor2-dark office-maze \
  --weights output/bflow-12iter.safetensors \
  --parity-1iter output/parity-1iter.safetensors \
  --parity-12iter output/parity-12iter.safetensors \
  --limit-windows 10 --repeats 1 --warmup-pairs 1 --diagnostic-pairs 2

# Measure every complete stereo reference and repeat the steady-state jobs twice.
.export-env/bin/python scripts/benchmark_tum_vie.py \
  --data-root "$data_root" --sequences bike-night floor2-dark office-maze \
  --weights output/bflow-12iter.safetensors \
  --parity-1iter output/parity-1iter.safetensors \
  --parity-12iter output/parity-12iter.safetensors \
  --output-root output/benchmarks --repeats 2 --warmup-pairs 1 --diagnostic-pairs 2
```

Each invocation gets a unique run directory. A full-resolution dense prediction is 73.7 MB per camera. Each stereo reference adds about 295 MB across both implementations per repeat, before videos and diagnostics. Set `--output-root` to an adequately sized volume for long recordings. A smoke test clips video playback to the selected reference range and its final prediction horizon. A full run replays the left recording from its first timestamp to its last, including event footage before and after predictions are available. Use `--sequences bike-night`, `--sequences floor2-dark`, or `--sequences office-maze` to run one at a time.

The primary comparison uses `--tf32 1` by default. The runner checks the PyTorch fixtures at that precision and reruns them at `--tf32 0`. Both use the original absolute and relative tolerances of `0.002`. The earlier Mac troubleshooting found that TF32 could fail the PyTorch comparison. A failed or unavailable parity check produces a nonzero exit status after the jobs and is recorded in `parity.csv`. To compare the three recordings with TF32 disabled, add `--tf32 0` to a separate invocation. Agreement between implementations and agreement with PyTorch measure numerical parity. Real-recording optical flow accuracy requires ground truth.

## What each run measures

- **Cold inference.** A separate fresh process times open and weight materialization and then the first stereo pair. This measures first use in the process with the current OS caches.
- **Steady inference.** Each implementation opens both recordings and materializes weights once. The warm-up starts at the midpoint of the selected references. It runs without saving and is excluded from batch latency and throughput. The timed batch starts with fresh application-level prediction and event buffers. A forward timer ends when the lazy graph is constructed. The evaluation timer ends when the single production `mlx::core::eval` returns. Their sum is prediction latency from prepared voxels. Batch wall time covers HDF5 reads, voxelization, graph construction, evaluation, serialization, and per-window cleanup.
- **Instrumented inference.** `--diagnostic-pairs` runs separately and forces completion of feature encoding, correlation pyramid construction, context encoding, and the degree-10 Bézier lookup and recurrent update stages. These barriers can alter fusion and memory lifetime. Stage comparisons use the same barriers and reference slices for each implementation.
- **Cached render.** Both implementations replay the same clock at 25 fps in default and debug mode. Frame slices have a 40 ms stride and a 40 ms integration interval except for a possible shorter final slice. HDF5 block reads, cached control preparation, drawing, writer submissions, and finalization have separate timers. Process wall time includes writer buffering and release. The validated `*-h264.mp4` is the VS Code playback copy. Its transcode runs separately and has its own timer.
- **Throughput and memory.** Inference rates use the timed batch wall time. Input events/s counts each occurrence in a window, including overlapping windows. `hdf5_events_read` records actual event rows fetched by each implementation. Inference real-time factor uses the union of predicted clock coverage from the first reference through the last reference plus 500 ms. Render real-time factor uses the actual replay interval and native render process wall time. Process memory comes from `task_info` and `/usr/bin/time -l`, with phase and per-window cleanup markers. `vm_stat` records system-wide counters and swap-outs independently. The two sets of counters can overlap and should be read independently.

The optimized batch retains overlapping event rows and appends only new rows, preserving source order. It scales the shared 256-channel correlation input by the binary factor `1/16` before matrix multiplication. This can avoid a separate pass over each full correlation volume. The optimized renderer reads a small companion safetensors file containing the same 252 grid samples extracted from the dense prediction. The dense float32 controls stay available for parity and subsequent processing. Sidecar generation is included in the optimized save time. Speedup is baseline time divided by optimized time. The comparison keeps the same worker configuration and reports speedup without a worker-scaling efficiency figure.

The overlay samples each visible predicted tip at the replay slice midpoint. Its support score is the number of distinct event pixels within a configurable square of radius `--support-radius` around that tip, divided by `--support-saturation` and clamped to one. Defaults are 6 sensor pixels and 12 occupied pixels. Draw opacity rises from 12% to 100% with support. The debug legend shows this scale. The nearest-event residual is the median Euclidean distance in sensor pixels from predicted positions to the nearest events in the corresponding 10 ms subintervals. The HUD and CSV show its sample count.

## Artifacts and trace

Within each run, `run_metadata.json` records source revision and status, device, macOS, MLX, build configuration, weight hash, and the binary hashes. Each sequence has `workload.json` and `reference_schedule.csv`, followed by implementation and trial directories. A cache key identifies the recordings, frozen schedule, weights, settings, implementation and trial. The renderer checks the cache key along with each camera and reference. Where provenance is known for old unkeyed cached predictions, the standalone stereo renderer accepts `--trust-legacy-cache`. The benchmark uses fresh keyed caches exclusively.

| File | Content |
|---|---|
| `results.md` | Matched inference and cached render wall times, speedup and largest timed inference stage |
| `inference_windows.csv` | Camera, reference, frozen source window, uncached status, stage timing and sampled footprint |
| `render_frames.csv` | One row per camera and frame, replay/ref clock, event counts and indices, support and debug residual, draw and writer timing |
| `memory_samples.csv` | Timestamped process and system memory with run, workload, trial and phase |
| `run_summary.csv` | Cold and warm jobs, median and p95 stage values, throughput, real-time factor, memory, finalization and transcode |
| `parity.csv` | Full dense native tensor comparisons per camera and reference, plus independent PyTorch fixtures |
| `speedups.csv` | Matched stage and wall-clock ratios with parity status and an instrumented marker |
| `errors.csv` | Missing or unreadable inputs and failed workload or render jobs |

For a Metal System Trace, pick a sequence schedule saved by preflight. Pass a new native output directory to avoid polluting a timed benchmark.

```bash
sequence=bike-night
trace_run="$(mktemp -d "$PWD/output/metal-trace.XXXXXX")"
schedule=/absolute/path/to/benchmark/bike-night/cold_reference.csv
plugin_dir="${HDF5_PLUGIN_PATH:-$(.export-env/bin/python -c 'import hdf5plugin; print(hdf5plugin.PLUGIN_PATH)')}"

xcrun xctrace record --template 'Metal System Trace' --output "$trace_run/bflow.trace" \
  --launch -- /usr/bin/env "HDF5_PLUGIN_PATH=$plugin_dir" MLX_ENABLE_TF32=1 \
  "$PWD/build/bflow-batch" \
  "$data_root/$sequence/$sequence-events_left.h5" \
  "$data_root/$sequence/$sequence-events_right.h5" \
  "$PWD/output/bflow-12iter.safetensors" "$schedule" "$trace_run/native" \
  optimized trace-only 1
```

Use a one-pair `--plan-only --limit-windows 1` reference schedule if you want to trace exactly one measured pair plus its warm-up. The trace is a separate run, so its wall time is kept outside the native comparison.
