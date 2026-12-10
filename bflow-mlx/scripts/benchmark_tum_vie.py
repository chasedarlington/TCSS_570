#!/usr/bin/env python3
"""Freeze TUM-VIE workloads and run matched native inference and render benchmarks."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import ExitStack
import csv
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time

import h5py
import hdf5plugin
import numpy as np
from safetensors import SafetensorError, safe_open


PROJECT = Path(__file__).resolve().parents[1]
SEQUENCES = ("bike-night", "floor2-dark", "office-maze")
CAMERAS = ("left", "right")
IMPLEMENTATIONS = ("baseline", "optimized")
MODEL = "E_LU5_BD10_lowpyramid"
ITERATIONS = 12
SHAPE = (1, 720, 1280, 20)
DENSE_BYTES = 4 * int(np.prod(SHAPE))
HISTORY_US, FUTURE_US = 312_500, 512_500
STRIDE_US, HORIZON_US = 250_000, 500_000
FRAME_US = 40_000
ATOL, RTOL = 0.002, 0.002
MEMORY_INTERVAL_S = 0.25
SCHEDULE_FIELDS = (
    "prediction_number", "reference_us", "input_start_us", "input_end_us_exclusive",
    "left_start_idx", "left_end_idx_exclusive", "right_start_idx", "right_end_idx_exclusive",
)


def write_csv(path, rows, fields=()):
    fields = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def file_stamp(path):
    info = path.stat()
    return {"path": str(path.resolve()), "bytes": info.st_size,
            "mtime_ns": info.st_mtime_ns, "device": info.st_dev, "inode": info.st_ino}


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def timestamp_lookup(dataset):
    chunk_size = dataset.chunks[0] if dataset.chunks else 32768

    @lru_cache(maxsize=24)
    def chunk(index):
        start = index * chunk_size
        return dataset[start:start + chunk_size]

    def lower_bound(target):
        lo, hi = 0, len(dataset)
        while lo < hi:
            mid = (lo + hi) // 2
            page, offset = divmod(mid, chunk_size)
            if int(chunk(page)[offset]) < target:
                lo = mid + 1
            else:
                hi = mid
        return lo

    return lower_bound


def prepare_workload(data, sequence, limit, destination):
    cameras = {}
    lookups = {}
    camera_errors = []
    with ExitStack() as files:
        for camera in CAMERAS:
            path = data / sequence / f"{sequence}-events_{camera}.h5"
            try:
                stamp = file_stamp(path)
                recording = files.enter_context(h5py.File(path, "r"))
                offset = int(np.asarray(recording["t_offset"]).item()) if "t_offset" in recording else 0
                columns = [recording[f"events/{key}"] for key in ("x", "y", "t", "p")]
                timestamps = columns[2]
                count = len(timestamps)
                if not count or any(column.shape != (count,) for column in columns):
                    raise ValueError("event columns must be nonempty, 1-D and the same length")
                if timestamps.dtype.kind not in "iu":
                    raise ValueError("expected integer timestamps in microseconds")
                # Touch data at both endpoints to verify native event fields and compression.
                endpoints = [(column[0], column[-1]) for column in columns]
                start, stop = (int(time_us) + offset for time_us in endpoints[2])
                if not 0 <= start < stop <= np.iinfo(np.int64).max - FUTURE_US - FRAME_US:
                    raise ValueError("invalid event timestamp endpoints")
                if any(not 0 <= x < SHAPE[2] for x in endpoints[0]) or any(
                    not 0 <= y < SHAPE[1] for y in endpoints[1]
                ):
                    raise ValueError("event coordinates outside the expected sensor size")
                if any(value not in (0, 1) for value in endpoints[3]):
                    raise ValueError("expected binary event polarity")
                cameras[camera] = {"file": stamp, "first_us": start, "last_us": stop,
                                   "event_count": count, "t_offset_us": offset}
                lookups[camera] = timestamp_lookup(timestamps)
            except (OSError, ValueError, KeyError, TypeError) as error:
                camera_errors.append(f"{sequence}/{camera}: {path}: {error}")

        if camera_errors:
            raise ValueError("\n".join(camera_errors))

        earliest = max(camera["first_us"] for camera in cameras.values()) + HISTORY_US
        latest = min(camera["last_us"] for camera in cameras.values()) - FUTURE_US
        first = ((earliest + STRIDE_US - 1) // STRIDE_US) * STRIDE_US
        last = (latest // STRIDE_US) * STRIDE_US
        refs = range(first, last + 1, STRIDE_US)
        if not refs:
            raise ValueError(f"{sequence}: no complete shared stereo windows")

        selected = refs[:limit] if limit else refs
        rows = []
        for number, ref in enumerate(selected, start=1):
            lower, upper = ref - HISTORY_US, ref + FUTURE_US
            row = dict(zip(SCHEDULE_FIELDS[:4], (number, ref, lower, upper)))
            for camera, lookup in lookups.items():
                offset = cameras[camera]["t_offset_us"]
                row[f"{camera}_start_idx"] = lookup(lower - offset)
                row[f"{camera}_end_idx_exclusive"] = lookup(upper - offset)
            rows.append(row)

    destination.mkdir()
    schedule_path = destination / "reference_schedule.csv"
    write_csv(schedule_path, rows, SCHEDULE_FIELDS)
    manifest = {
        "sequence": sequence, "cameras": cameras, "schedule_sha256": sha256(schedule_path),
        "available_pairs": len(refs), "selected_pairs": len(rows),
        "available_camera_predictions": 2 * len(refs), "selected_camera_predictions": 2 * len(rows),
        "first_ref_us": selected[0], "last_ref_us": selected[-1],
        "reference_stride_us": STRIDE_US, "input_history_us": HISTORY_US,
        "input_future_us": FUTURE_US, "model_horizon_us": HORIZON_US,
        "model": MODEL, "iterations": ITERATIONS, "input_width": SHAPE[2],
        "input_height": SHAPE[1], "polarity": "tum_vie",
        "clip_to_schedule": len(selected) != len(refs),
    }
    (destination / "workload.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest, schedule_path, rows


def check_inputs(manifest, weights, schedule):
    for camera, details in manifest["cameras"].items():
        expected = details["file"]
        if file_stamp(Path(expected["path"])) != expected:
            raise ValueError(f"{camera}: recording changed after the schedule was frozen")
    if file_stamp(weights) != manifest["weights_file"]:
        raise ValueError("Weights changed after the schedule was frozen")
    if sha256(schedule) != manifest["schedule_sha256"]:
        raise ValueError("Workload schedule changed after it was frozen")


def run_logged(command, directory, name, env=None):
    print(f"{name}: {directory}", flush=True)
    started = time.perf_counter()
    with (directory / f"{name}.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(
            list(map(str, command)), cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT,
        )
    return result.returncode, time.perf_counter() - started


class SystemMemory:
    """Sample host counters independently of the native process memory sampler."""

    def __init__(self):
        self.rows = []
        self.stop = threading.Event()
        self.thread = None
        self.error = None

    def sample(self):
        try:
            while not self.stop.is_set():
                text = subprocess.check_output(["vm_stat"], text=True, stderr=subprocess.DEVNULL)
                page = int(re.search(r"page size of (\d+) bytes", text)[1])
                fields = dict(re.findall(r"^([^:\n]+):\s*(\d+)\.", text, re.M))
                self.rows.append({
                    "wall_ns": time.time_ns(), "source": "vm_stat",
                    "system_active_bytes": page * int(fields["Pages active"]),
                    "system_wired_bytes": page * int(fields["Pages wired down"]),
                    "system_compressor_bytes": page * int(fields["Pages occupied by compressor"]),
                    "system_swapout_pages": int(fields["Swapouts"]),
                })
                self.stop.wait(MEMORY_INTERVAL_S)
        except (OSError, subprocess.CalledProcessError, TypeError, KeyError) as error:
            self.error = str(error)

    def __enter__(self):
        self.thread = threading.Thread(target=self.sample)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def percentile_fields(rows, fields):
    measured = {}
    for field in fields:
        values = [float(row[field]) for row in rows if row.get(field) not in (None, "")]
        if values:
            measured[f"{field}_median"] = statistics.median(values)
            measured[f"{field}_p95"] = (
                statistics.quantiles(values, n=100, method="inclusive")[94]
                if len(values) > 1 else values[0]
            )
    return measured


def memory_stats(process, system, windows):
    stats = {}
    footprint = lambda row: int(row["process_footprint_bytes"])
    good = [row for row in process if row.get("process_footprint_bytes")]
    baseline = next((footprint(row) for row in good if row["phase"] == "pre_batch"), None)
    startup_baseline = next((footprint(row) for row in good if row["phase"] == "baseline"), None)
    post = next((footprint(row) for row in reversed(good) if row["phase"] == "post_batch"), None)
    if startup_baseline is not None:
        stats["process_startup_baseline_bytes"] = startup_baseline
    by_window = defaultdict(list)
    in_batch = False
    batch_rows = []
    for row in good:
        if row["phase"] == "pre_batch":
            in_batch = True
        if in_batch:
            batch_rows.append(row)
            if row["camera"]:
                by_window[row["camera"], row["reference_us"]].append(row)
    for window in windows:
        samples = by_window[window["camera"], window["reference_us"]]
        if samples:
            first = footprint(samples[0])
            peak = max(map(footprint, samples))
            window.update(window_footprint_baseline_bytes=first,
                          window_footprint_peak_sampled_bytes=peak,
                          window_footprint_above_baseline_bytes=peak - first,
                          window_footprint_post_cleanup_bytes=footprint(samples[-1]))
    if batch_rows:
        peak = max(map(footprint, batch_rows))
        stats.update(process_footprint_baseline_bytes=baseline,
                     process_footprint_peak_sampled_bytes=peak,
                     process_footprint_above_baseline_bytes=peak - baseline,
                     process_footprint_post_batch_bytes=post)

    pre_time = next((int(row["wall_ns"]) for row in process if row["phase"] == "pre_batch"), None)
    post_time = next((int(row["wall_ns"]) for row in reversed(process)
                      if row["phase"] == "post_batch"), None)
    if system and pre_time is not None and post_time is not None:
        before = [row for row in system if row["wall_ns"] <= pre_time]
        during = [row for row in system if pre_time <= row["wall_ns"] <= post_time]
        if before and during:
            beginning = before[-1]
            for field in ("system_active_bytes", "system_wired_bytes", "system_compressor_bytes"):
                peak = max(row[field] for row in during)
                stats.update({f"{field}_baseline": beginning[field], f"{field}_peak_sampled": peak,
                              f"{field}_above_baseline": peak - beginning[field]})
            stats["system_swapout_pages_delta"] = (
                during[-1]["system_swapout_pages"] - beginning["system_swapout_pages"]
            )
        after = [row for row in system if row["wall_ns"] >= post_time]
        if after:
            for field in ("system_active_bytes", "system_wired_bytes", "system_compressor_bytes"):
                stats[f"{field}_post_batch"] = after[0][field]
    return stats


def align_system_samples(samples, markers):
    times = [int(row["wall_ns"]) for row in markers]
    for sample in samples:
        index = bisect_right(times, sample["wall_ns"]) - 1
        if 0 <= index < len(markers) - 1:
            yield {**sample, **{key: markers[index][key]
                                for key in ("phase", "camera", "reference_us")}}
        else:
            yield {**sample, "phase": "before_process" if index < 0 else "after_process"}


def identify(manifest, weights_digest, implementation, trial, tf32, run_id, phase):
    identity = (manifest["sequence"], manifest["schedule_sha256"], manifest["cameras"],
                manifest["model"], manifest["iterations"], manifest["input_width"],
                manifest["input_height"], manifest["polarity"], weights_digest,
                implementation, trial, tf32, run_id, phase)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def inference_run(args, env, root, manifest, schedule, implementation, trial, phase,
                  inference_rows, memory_rows, summaries):
    check_inputs(manifest, args.weights, schedule)
    folder = root / implementation / f"{phase}-{trial:02d}"
    folder.mkdir(parents=True)
    passes = folder / "native"
    identity = identify(manifest, manifest["weights_sha256"], implementation, trial,
                        args.tf32, args.run_id, phase)
    metadata = {"run_id": args.run_id, "sequence": manifest["sequence"],
                "implementation": implementation, "trial": trial, "phase": phase,
                "tf32": args.tf32}
    (folder / "cache_identity.json").write_text(json.dumps({
        **metadata, "cache_key": identity, "schedule": str(schedule.resolve()),
        "schedule_sha256": sha256(schedule), "weights_sha256": manifest["weights_sha256"],
        "cameras": manifest["cameras"],
    }, indent=2) + "\n")
    warmups = args.warmup_pairs if phase != "cold" else 0
    command = [
        "/usr/bin/time", "-l", args.build / "bflow-batch",
        *(manifest["cameras"][cam]["file"]["path"] for cam in CAMERAS),
        args.weights, schedule, passes, implementation, identity, warmups,
    ]
    if phase == "instrumented":
        command += ["--instrumented"]

    with SystemMemory() as sampler:
        code, wall = run_logged(command, folder, "inference", env)
        time.sleep(MEMORY_INTERVAL_S)  # Capture at least one post-process host sample.
    process_path = passes / "process_memory.csv"
    process = read_csv(process_path) if process_path.exists() else []
    memory_rows.extend({**metadata, "job_phase": phase, "source": "task_info", **row}
                       for row in process)
    memory_rows.extend({**metadata, "job_phase": phase, **row}
                       for row in align_system_samples(sampler.rows, process))
    if code:
        raise RuntimeError(f"Native inference failed, see {folder / 'inference.log'}")
    check_inputs(manifest, args.weights, schedule)

    windows = read_csv(passes / "native_windows.csv")
    summary, = read_csv(passes / "native_summary.csv")
    expected = read_csv(schedule)
    if len(windows) != 2 * len(expected):
        raise RuntimeError("Native job did not report every frozen camera window")
    for index, row in enumerate(windows):
        source, camera = expected[index // len(CAMERAS)], CAMERAS[index % len(CAMERAS)]
        if (row["camera"] != camera or row["reference_us"] != source["reference_us"] or
            row["source_start_idx"] != source[f"{camera}_start_idx"] or
            row["source_end_idx_exclusive"] != source[f"{camera}_end_idx_exclusive"]):
            raise RuntimeError("Native job reported a window outside the frozen workload")
    batch_s = float(summary["batch_ms"]) / 1000
    refs = [int(row["reference_us"]) for row in windows]
    covered_s = (max(refs) - min(refs) + HORIZON_US) / 1e6
    events = sum(int(row["input_events"]) for row in windows)
    actual_reads = sum(int(row["hdf5_events_read"]) for row in windows)
    mem = memory_stats(process, sampler.rows, windows)
    peak = re.search(r"^\s*(\d+)\s+peak memory footprint",
                     (folder / "inference.log").read_text(), re.M)
    stats = percentile_fields(windows, (
        "hdf5_ms", "voxelize_ms", "prepare_ms", "forward_ms", "evaluate_ms",
        "forward_and_evaluate_ms", "save_ms", "feature_encoder_ms",
        "correlation_pyramid_ms", "context_encoder_ms", "bezier_recurrent_ms",
    ))
    totals = {f"{field}_total": sum(float(row[field]) for row in windows)
              for field in ("hdf5_ms", "voxelize_ms", "forward_ms", "evaluate_ms", "save_ms")}
    inference_rows.extend({**metadata, **row} for row in windows)
    summaries.append({
        **metadata, **summary, **stats, **totals, **mem,
        "wall_s": wall, "camera_predictions": len(windows), "input_events": events,
        "hdf5_events_read": actual_reads, "covered_recording_s": covered_s,
        "input_events_per_s": events / batch_s, "camera_predictions_per_s": len(windows) / batch_s,
        "stereo_pairs_per_s": len(windows) / (2 * batch_s),
        "real_time_factor": covered_s / batch_s,
        "rtf_wall_scope": "timed prepare-through-save batch; excludes load and warm-up",
        "process_peak_footprint_bytes": int(peak[1]) if peak else "",
        "system_memory_sampler_error": sampler.error or "",
    })
    return passes, identity


def render_run(args, env, root, manifest, schedule, implementation, trial,
               inference, mode, frame_rows, memory_rows, summaries):
    check_inputs(manifest, args.weights, schedule)
    caches, identity = inference
    out = root / implementation / f"render-{trial:02d}-{mode}"
    out.mkdir()
    stem = f"{manifest['sequence']}-{implementation}-{mode}"
    native_video = out / f"{stem}-native.mp4"
    h264 = out / f"{stem}-h264.mp4"
    command = [
        "/usr/bin/time", "-l", args.build / "bflow-stereo-flow",
        *(manifest["cameras"][cam]["file"]["path"] for cam in CAMERAS), args.weights,
        caches / "left-windows", caches / "right-windows", native_video,
        "--left-only", "--cache-only", "--cache-key", identity, "--schedule", schedule,
        "--metrics", out, "--support-radius", args.support_radius,
        "--support-saturation", args.support_saturation,
    ]
    if manifest["clip_to_schedule"]:
        command += ["--clip-to-schedule"]
    if mode == "debug":
        command += ["--debug"]
    if implementation == "optimized":
        command += ["--use-render-samples"]

    with SystemMemory() as sampler:
        code, wall = run_logged(command, out, "render", env)
    metadata = {"run_id": args.run_id, "sequence": manifest["sequence"],
                "implementation": implementation, "trial": trial, "phase": f"render-{mode}",
                "tf32": args.tf32}
    memory_rows.extend({**metadata, "job_phase": f"render-{mode}", **row} for row in sampler.rows)
    if code:
        raise RuntimeError(f"Native renderer failed, see {out / 'render.log'}")
    check_inputs(manifest, args.weights, schedule)

    code, transcode_s = run_logged([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-i", native_video,
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", h264,
    ], out, "transcode")
    if code:
        raise RuntimeError(f"H.264 transcode failed, see {out / 'transcode.log'}")

    summary, = read_csv(out / "native_render_summary.csv")
    frames = read_csv(out / "native_frames.csv")
    frame_rows.extend({**metadata, **row} for row in frames)
    stats = percentile_fields([row for row in frames if row["camera"] == "left"],
                              ("draw_frame_ms", "writer_submit_frame_ms"))
    video_info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
        "stream=codec_name,width,height,nb_read_frames", "-of", "json", str(h264),
    ], text=True))["streams"][0]
    if (video_info["codec_name"] != "h264" or
        video_info["width"] * 9 != video_info["height"] * 16 or
        int(video_info["nb_read_frames"]) != int(summary["frames"])):
        raise RuntimeError(f"Unexpected H.264 video dimensions or frame count: {video_info}")
    (out / "video_validation.json").write_text(json.dumps(video_info, indent=2) + "\n")

    peak = re.search(r"^\s*(\d+)\s+peak memory footprint",
                     (out / "render.log").read_text(), re.M)
    covered_s = (int(summary["replay_end_us_exclusive"]) - int(summary["replay_start_us"])) / 1e6
    summaries.append({
        **metadata, **summary, **stats, "wall_s": wall,
        "rendered_frames_per_s": int(summary["frames"]) / wall,
        "covered_recording_s": covered_s, "real_time_factor": covered_s / wall,
        "rtf_wall_scope": "cached native render process; excludes H.264 transcode",
        "transcode_s": transcode_s, "h264_path": str(h264),
        "process_peak_footprint_bytes": int(peak[1]) if peak else "",
        "system_memory_sampler_error": sampler.error or "",
    })


def compare_tensors(expected, observed):
    with safe_open(expected, framework="np") as ref, safe_open(observed, framework="np") as pred:
        a, b = ref.get_slice("control_points"), pred.get_slice("control_points")
        if (tuple(a.get_shape()) != SHAPE or tuple(b.get_shape()) != SHAPE or
            a.get_dtype() != "F32" or b.get_dtype() != "F32"):
            raise ValueError("Unexpected control_points tensor shape or dtype")
        max_error, sum_error, outside, nonfinite, count = 0.0, 0.0, 0, 0, 0
        for row in range(0, SHAPE[1], 32):
            stop = min(row + 32, SHAPE[1])
            reference = a[:, row:stop, :, :].astype(np.float64)
            actual = b[:, row:stop, :, :].astype(np.float64)
            valid = np.isfinite(reference) & np.isfinite(actual)
            count += valid.size
            nonfinite += valid.size - int(valid.sum())
            error = np.abs(reference[valid] - actual[valid])
            if error.size:
                max_error = max(max_error, float(error.max()))
                sum_error += float(error.sum())
                outside += int(np.count_nonzero(error > ATOL + RTOL * np.abs(reference[valid])))
    return {
        "max_abs": max_error if not nonfinite else "nonfinite",
        "mean_abs": sum_error / count if not nonfinite else "nonfinite",
        "outside_tolerance": outside + nonfinite, "nonfinite": nonfinite,
        "compared_values": count, "atol": ATOL, "rtol": RTOL,
        "parity": "pass" if not (outside or nonfinite) else "fail",
    }


def compare_predictions(args, manifest, schedule, trial, runs, phase, parity):
    for row in schedule:
        ref = row["reference_us"]
        for camera in CAMERAS:
            name = f"flow-{ref:08d}.safetensors"
            expected = runs["baseline"][0] / f"{camera}-windows" / name
            observed = runs["optimized"][0] / f"{camera}-windows" / name
            metadata = {"run_id": args.run_id, "sequence": manifest["sequence"],
                        "camera": camera, "reference_us": ref, "trial": trial, "phase": phase,
                        "tf32": args.tf32, "comparison": "optimized_vs_native_baseline"}
            try:
                parity.append({**metadata, **compare_tensors(expected, observed)})
            except (OSError, ValueError, RuntimeError, KeyError, SafetensorError) as error:
                parity.append({**metadata, "parity": "missing_or_invalid", "detail": str(error)})


def torch_fixtures(args, env, root, parity):
    for tf32 in dict.fromkeys((args.tf32, 0)):
        for implementation in IMPLEMENTATIONS:
            for iters, fixture in [(1, args.parity_1iter), (12, args.parity_12iter)]:
                record = {"run_id": args.run_id, "comparison": "pytorch_fixture",
                          "implementation": implementation, "iterations": iters,
                          "tf32": tf32, "fixture": str(fixture)}
                if not fixture.is_file():
                    parity.append({**record, "parity": "missing_fixture"})
                    continue
                label = f"parity-{implementation}-tf32-{tf32}-{iters}iter"
                code, _ = run_logged([
                    args.build / "bflow-mlx", "--weights", args.weights, "--parity", fixture,
                    "--iterations", iters, "--implementation", implementation,
                    "--atol", ATOL, "--rtol", RTOL,
                ], root, label, dict(env, MLX_ENABLE_TF32=str(tf32)))
                text = (root / f"{label}.log").read_text()
                match = re.search(r"^parity=(pass|fail) (.+)$", text, re.M)
                if not match:
                    parity.append({**record, "parity": "error", "log": label + ".log"})
                    continue
                metrics = dict(token.split("=", 1) for token in match[2].split())
                parity.append({**record, **metrics,
                               "parity": "pass" if match[1] == "pass" and code == 0 else "fail",
                               "log": label + ".log"})


def speedups(summaries):
    groups = defaultdict(dict)
    for row in summaries:
        if row["phase"] != "cold":
            groups[row["sequence"], row["trial"], row["phase"]][row["implementation"]] = row
    result = []
    for (sequence, trial, phase), modes in groups.items():
        if len(modes) != 2:
            continue
        baseline, optimized = modes["baseline"], modes["optimized"]
        for metric in (
            "wall_s", "batch_ms", "load_ms", "hdf5_ms_median", "voxelize_ms_median",
            "prepare_ms_median", "forward_ms_median", "evaluate_ms_median",
            "forward_and_evaluate_ms_median", "save_ms_median",
            "correlation_pyramid_ms_median", "bezier_recurrent_ms_median",
            "event_read_ms", "prediction_prepare_ms", "draw_ms", "writer_submit_ms", "finalize_ms",
        ):
            if metric in baseline and metric in optimized and optimized[metric] > 0:
                result.append({
                    "run_id": baseline["run_id"], "sequence": sequence, "trial": trial,
                    "phase": phase, "metric": metric, "baseline": baseline[metric],
                    "optimized": optimized[metric], "speedup": baseline[metric] / optimized[metric],
                    "instrumented": phase == "instrumented", "tf32": baseline["tf32"],
                    "native_parity": baseline.get("native_parity", "unavailable"),
                    "pytorch_fixture_parity": baseline.get("pytorch_fixture_parity", "unavailable"),
                })
    return result


def resolve(project_path):
    return project_path.expanduser().resolve()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT.parent / "data/tum-vie")
    parser.add_argument("--output-root", type=Path, default=PROJECT / "output/benchmarks")
    parser.add_argument("--weights", type=Path, default=PROJECT / "output/bflow-12iter.safetensors")
    parser.add_argument("--build", type=Path, default=PROJECT / "build")
    parser.add_argument("--parity-1iter", type=Path, default=PROJECT / "output/parity-1iter.safetensors")
    parser.add_argument("--parity-12iter", type=Path, default=PROJECT / "output/parity-12iter.safetensors")
    parser.add_argument("--sequences", nargs="+", choices=(*SEQUENCES, "mocap-6dof"),
                        default=list(SEQUENCES))
    parser.add_argument("--limit-windows", type=int, help="Smoke-test only the first N references.")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmup-pairs", type=int, default=1)
    parser.add_argument("--tf32", choices=(0, 1), type=int, default=1)
    parser.add_argument("--diagnostic-pairs", type=int, default=0)
    parser.add_argument("--support-radius", type=int, default=6)
    parser.add_argument("--support-saturation", type=int, default=12)
    parser.add_argument("--render-modes", nargs="+", choices=("default", "debug"),
                        default=["default", "debug"])
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if (args.repeats < 1 or args.warmup_pairs < 1 or args.diagnostic_pairs < 0
        or (args.limit_windows is not None and args.limit_windows < 1)
        or not 0 <= args.support_radius < SHAPE[1] or args.support_saturation < 1):
        parser.error("invalid warm-up, repetitions, window limit or support settings")
    args.sequences = list(dict.fromkeys(args.sequences))
    args.render_modes = list(dict.fromkeys(args.render_modes))
    for field in ("data_root", "output_root", "weights", "build", "parity_1iter", "parity_12iter"):
        setattr(args, field, resolve(getattr(args, field)))
    return args


def check_runtime(args):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("Native MLX Metal benchmarks need arm64 macOS. Use --plan-only here.")
    for name in ("bflow-batch", "bflow-mlx", "bflow-stereo-flow"):
        if not os.access(args.build / name, os.X_OK):
            raise SystemExit(f"Missing {args.build / name}; build with HDF5 and the renderer enabled.")
    if not args.weights.is_file():
        raise SystemExit(f"Missing exported weights: {args.weights}")
    for name in ("ffmpeg", "ffprobe"):
        if shutil.which(name) is None:
            raise SystemExit(f"Missing {name}; install FFmpeg.")


def metadata_text(command):
    try:
        return subprocess.check_output(command, cwd=PROJECT, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def summarize_pair_parity(summaries, parity):
    groups = defaultdict(list)
    fixtures = defaultdict(list)
    for row in parity:
        if row["comparison"] == "optimized_vs_native_baseline":
            groups[row["sequence"], row["phase"], row["trial"]].append(row)
        elif row["comparison"] == "pytorch_fixture":
            fixtures[row["tf32"]].append(row)
    for row in summaries:
        comparison_phase = "steady" if row["phase"].startswith("render-") else row["phase"]
        checks = groups[row["sequence"], comparison_phase, row["trial"]]
        if checks:
            row["native_parity"] = "pass" if all(c["parity"] == "pass" for c in checks) else "fail"
            complete = [check for check in checks if "compared_values" in check]
            row["native_parity_camera_windows_checked"] = len(complete)
            row["native_parity_camera_windows_expected"] = sum(
                check.get("expected_camera_windows", 1) for check in checks
            )
            row["native_parity_outside_tolerance"] = sum(c["outside_tolerance"] for c in complete)
            if complete and all(c["max_abs"] != "nonfinite" for c in complete):
                row["native_parity_max_abs"] = max(c["max_abs"] for c in complete)
                row["native_parity_mean_abs"] = sum(
                    c["mean_abs"] * c["compared_values"] for c in complete
                ) / sum(c["compared_values"] for c in complete)
        fixture_checks = fixtures[row["tf32"]]
        row["pytorch_fixture_parity"] = (
            "pass" if len(fixture_checks) == 4 and all(c["parity"] == "pass" for c in fixture_checks)
            else "fail"
        )


def write_report(path, workloads, summaries, parity, tf32):
    groups = defaultdict(dict)
    for row in summaries:
        groups[row["sequence"], row["trial"], row["phase"]][row["implementation"]] = row

    def paired(phase):
        for (sequence, trial, job), modes in groups.items():
            if job == phase and len(modes) == 2:
                yield sequence, trial, modes["baseline"], modes["optimized"]

    lines = ["# TUM-VIE benchmark results", "", f"Primary MLX_ENABLE_TF32={tf32}.", "",
             "| Sequence | First reference (s) | Last reference (s) | Selected stereo pairs | Available pairs |",
             "|---|---:|---:|---:|---:|"]
    for manifest, _, _ in workloads:
        lines.append(f"| {manifest['sequence']} | {manifest['first_ref_us'] / 1e6:.3f} | "
                     f"{manifest['last_ref_us'] / 1e6:.3f} | {manifest['selected_pairs']} | "
                     f"{manifest['available_pairs']} |")
    lines += ["", "## Warm inference", "",
              "Prediction latency is graph construction plus evaluation. Batch time covers prepare through save.", "",
              "| Sequence | Trial | Baseline batch (s) | Optimized batch (s) | Speedup | "
              "Baseline median / p95 (ms) | Optimized median / p95 (ms) | Native parity |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for sequence, trial, base, opt in paired("steady"):
        baseline_s, optimized_s = float(base["batch_ms"]) / 1000, float(opt["batch_ms"]) / 1000
        lines.append(f"| {sequence} | {trial} | {baseline_s:.3f} | {optimized_s:.3f} | "
                     f"{baseline_s / optimized_s:.3f}× | "
                     f"{base['forward_and_evaluate_ms_median']:.2f} / "
                     f"{base['forward_and_evaluate_ms_p95']:.2f} | "
                     f"{opt['forward_and_evaluate_ms_median']:.2f} / "
                     f"{opt['forward_and_evaluate_ms_p95']:.2f} | {base['native_parity']} |")
    lines += ["", "## Cached video", "",
              "Rates include the native process, drawing, writer submissions and finalization. H.264 timing is separate.", "",
              "| Sequence | Trial | Mode | Frames | Baseline (s) | Optimized (s) | Speedup | "
              "Baseline / optimized frames/s |",
              "|---|---:|---|---:|---:|---:|---:|---:|"]
    for mode in ("default", "debug"):
        for sequence, trial, base, opt in paired(f"render-{mode}"):
            lines.append(f"| {sequence} | {trial} | {mode} | {base['frames']} | {base['wall_s']:.3f} | "
                         f"{opt['wall_s']:.3f} | {base['wall_s'] / opt['wall_s']:.3f}× | "
                         f"{base['rendered_frames_per_s']:.2f} / {opt['rendered_frames_per_s']:.2f} |")
    stages = dict(hdf5_ms_total="HDF5 reads", voxelize_ms_total="voxelization", forward_ms_total="graph construction",
                  evaluate_ms_total="evaluation", save_ms_total="saving")
    lines += ["", "## Largest timed inference stage", ""]
    for sequence, trial, base, opt in paired("steady"):
        old = max(stages, key=lambda stage: base[stage])
        new = max(stages, key=lambda stage: opt[stage])
        lines.append(f"- {sequence}, trial {trial} — baseline {stages[old]} "
                     f"({base[old] / 1000:.2f} s), optimized {stages[new]} ({opt[new] / 1000:.2f} s).")
    lines += ["", "## Independent PyTorch fixture checks", "",
              "| TF32 | Implementation | Iterations | Parity | Max abs | Mean abs |",
              "|---:|---|---:|---|---:|---:|"]
    for row in parity:
        if row["comparison"] == "pytorch_fixture":
            lines.append(f"| {row['tf32']} | {row['implementation']} | {row['iterations']} | "
                         f"{row['parity']} | {row.get('max_abs', '—')} | {row.get('mean_abs', '—')} |")
    lines += ["", "See `run_summary.csv` for throughput, memory, and cold-start rows. "
              "See `parity.csv` for per-camera errors and `errors.csv` for incomplete workloads."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    if not args.plan_only:
        check_runtime(args)

    args.output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(tempfile.mkdtemp(prefix=f"tum-vie-{MODEL}-tf32-{args.tf32}-{stamp}-",
                                dir=args.output_root))
    args.run_id = run.name
    print(f"Run directory: {run}", flush=True)
    errors, workloads, inference_rows, frame_rows, memory_rows, summaries, parity = (
        [], [], [], [], [], [], [],
    )
    weight_hash = sha256(args.weights) if args.weights.is_file() else None
    weight_file = file_stamp(args.weights) if weight_hash else None
    for sequence in args.sequences:
        try:
            preflight = prepare_workload(args.data_root, sequence, args.limit_windows, run / sequence)
            manifest, schedule, refs = preflight
            manifest.update(weights_sha256=weight_hash, weights_file=weight_file)
            (schedule.parent / "workload.json").write_text(json.dumps(manifest, indent=2) + "\n")
            workloads.append(preflight)
            print(f"{sequence}: {len(refs)} stereo pairs "
                  f"({manifest['first_ref_us'] / 1e6:.3f}–{manifest['last_ref_us'] / 1e6:.3f} s)",
                  flush=True)
        except (OSError, ValueError) as error:
            errors.append({"sequence": sequence, "phase": "preflight", "error": str(error)})
            print(error, file=sys.stderr, flush=True)
    write_csv(run / "errors.csv", errors, ("sequence", "phase", "error"))
    if args.plan_only or not workloads:
        return int(bool(errors))

    required_bytes = sum(
        4 * DENSE_BYTES * (1 + len(refs) * args.repeats + min(args.diagnostic_pairs, len(refs)))
        for _, _, refs in workloads
    )
    print(f"Dense prediction storage alone: about {required_bytes / 1e9:.1f} GB", flush=True)
    if required_bytes >= shutil.disk_usage(run).free:
        raise SystemExit("Not enough disk space. Use another --output-root or select fewer sequences.")

    env = dict(os.environ, HDF5_PLUGIN_PATH=os.environ.get("HDF5_PLUGIN_PATH") or
               str(hdf5plugin.PLUGIN_PATH), MLX_ENABLE_TF32=str(args.tf32))
    native_config = args.build / "CMakeCache.txt"
    build_settings = {}
    if native_config.is_file():
        prefixes = ("CMAKE_BUILD_TYPE:", "CMAKE_OSX_DEPLOYMENT_TARGET:",
                    "CMAKE_CXX_COMPILER:", "MLX_DIR:", "BFLOW_WITH_HDF5:",
                    "BFLOW_BUILD_STEREO_RENDERER:")
        build_settings = dict(
            (line.split(":", 1)[0], line.split("=", 1)[1])
            for line in native_config.read_text().splitlines()
            if line.startswith(prefixes) and "=" in line
        )
    mesh = {
        "run_id": args.run_id, "source_revision": metadata_text(["git", "rev-parse", "HEAD"]),
        "source_status": metadata_text(["git", "status", "--short", "--", "."]),
        "device": metadata_text(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "macos": platform.mac_ver()[0], "architecture": platform.machine(),
        "build_settings": build_settings, "weights_sha256": weight_hash,
        "mlx_version": metadata_text([str(args.build / "bflow-mlx"), "--mlx-version"]),
        "requested_model": MODEL, "tf32": args.tf32, "warmup_pairs": args.warmup_pairs,
        "iterations": ITERATIONS, "repeats": args.repeats,
        "diagnostic_pairs": args.diagnostic_pairs, "support_radius_px": args.support_radius,
        "support_saturation_pixels": args.support_saturation, "render_modes": args.render_modes,
        "native_binary_sha256": {name: sha256(args.build / name)
                                 for name in ("bflow-batch", "bflow-mlx", "bflow-stereo-flow")},
    }
    (run / "run_metadata.json").write_text(json.dumps(mesh, indent=2) + "\n")
    torch_fixtures(args, env, run, parity)

    def save_reports():
        summarize_pair_parity(summaries, parity)
        write_csv(run / "errors.csv", errors, ("sequence", "phase", "error"))
        write_csv(run / "inference_windows.csv", inference_rows)
        write_csv(run / "render_frames.csv", frame_rows)
        write_csv(run / "memory_samples.csv", memory_rows)
        write_csv(run / "run_summary.csv", summaries)
        write_csv(run / "parity.csv", parity)
        write_csv(run / "speedups.csv", speedups(summaries))
        write_report(run / "results.md", workloads, summaries, parity, args.tf32)

    save_reports()
    for manifest, schedule, refs in workloads:
        sequence_root = schedule.parent
        cold = sequence_root / "cold_reference.csv"
        write_csv(cold, refs[:1], SCHEDULE_FIELDS)
        trials = [("cold", 0, cold, refs[:1], sha256(cold))]
        trials.extend(("steady", index, schedule, refs, manifest["schedule_sha256"])
                      for index in range(1, args.repeats + 1))
        if args.diagnostic_pairs:
            diagnostic = sequence_root / "diagnostic_references.csv"
            subset = refs[:args.diagnostic_pairs]
            write_csv(diagnostic, subset, SCHEDULE_FIELDS)
            trials.append(("instrumented", 0, diagnostic, subset, sha256(diagnostic)))
        for phase, trial, selected, subset, digest in trials:
            available = {}
            frozen = dict(manifest, schedule_sha256=digest)
            # Alternate the order on repetitions to reduce a fixed warm disk-cache advantage.
            modes = IMPLEMENTATIONS if trial % 2 else IMPLEMENTATIONS[::-1]
            for implementation in modes:
                try:
                    available[implementation] = inference_run(
                        args, env, sequence_root, frozen, selected, implementation, trial, phase,
                        inference_rows, memory_rows, summaries,
                    )
                except (OSError, ValueError, RuntimeError, KeyError) as error:
                    errors.append({"sequence": manifest["sequence"], "implementation": implementation,
                                   "trial": trial, "phase": phase, "error": str(error)})
                    print(error, file=sys.stderr, flush=True)
            if len(available) == 2:
                compare_predictions(args, manifest, subset, trial, available, phase, parity)
            else:
                parity.append({"run_id": args.run_id, "sequence": manifest["sequence"],
                               "trial": trial, "phase": phase,
                               "comparison": "optimized_vs_native_baseline",
                               "expected_camera_windows": 2 * len(subset),
                               "parity": "missing_implementation"})
            save_reports()
            if phase != "steady":
                continue
            for implementation, caches in available.items():
                for mode in args.render_modes:
                    try:
                        render_run(args, env, sequence_root, manifest, schedule, implementation,
                                   trial, caches, mode, frame_rows, memory_rows, summaries)
                    except (OSError, ValueError, RuntimeError, KeyError,
                            subprocess.CalledProcessError) as error:
                        errors.append({"sequence": manifest["sequence"], "implementation": implementation,
                                       "trial": trial, "phase": f"render-{mode}", "error": str(error)})
                        print(error, file=sys.stderr, flush=True)
                    save_reports()

    failures = sum(row["parity"] != "pass" for row in parity)
    print(f"Results: {run} | workload/render errors: {len(errors)} | "
          f"parity failures or missing comparisons: {failures}")
    return int(bool(errors or failures))


if __name__ == "__main__":
    raise SystemExit(main())
