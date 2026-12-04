#!/usr/bin/env python3
"""Download TIDMAD data, train the RNN, and write both score files.

    python run_rnn.py

Per-band scores follow train_validate_models.py: bands 0-3, 4-9, 10-14, and
15-19, seed 42 + band start, calibrated so raw SQUID on that band scores 1.
Those rows are merged into results/scores.csv.

The paper-style score follows benchmark_paper_style.py: one Fine/Coarse
log_5.27(Lambda) over validation files 0-19. That row is merged into
results/scores_paper_benchmark.csv.

Training and validation files land in data/ (about 82 GB). Denoised files and
checkpoints land in outputs/rnn_output/. A finished band checkpoint is reused on the
next run so an interrupted job can continue. Science files are not used.
"""

from __future__ import annotations

import argparse
import os
import shutil
import ssl
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))

CACHES = (
    ("Director", "osdf-director.osg-htc.org"),
    ("SoCal", "stashcache.t2.ucsd.edu:8443"),
    ("NorCal", "osg-sunnyvale-stashcache.t2.ucsd.edu:8443"),
    ("NY", "osg-new-york-stashcache.nrp.internet2.edu:8443"),
)
N_FILES = 20
CHUNK = 8 * 1024 * 1024
DENOISED_BYTES = 4_200_000_000
DENOISED_MIN_BYTES = 3_500_000_000


def log(msg):
    print(msg, flush=True)


def file_name(kind, index):
    prefix = "abra_training_" if kind == "training" else "abra_validation_"
    folder = "ABRA_aires_training_data" if kind == "training" else "ABRA_aires_validation_data"
    return folder, f"{prefix}{index:04d}.h5"


def caches_for(name):
    if name == "auto":
        return list(CACHES)
    return [item for item in CACHES if item[0] == name]


def open_url(request, timeout=180):
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except (ssl.SSLError, urllib.error.URLError) as exc:
        reason = getattr(exc, "reason", exc)
        if not isinstance(exc, ssl.SSLError) and not isinstance(reason, ssl.SSLError):
            raise
        context = ssl._create_unverified_context()
        return urllib.request.urlopen(request, timeout=timeout, context=context)


def remote_size(url):
    request = urllib.request.Request(url, method="HEAD")
    request.add_header("User-Agent", "TIDMAD-run-rnn")
    with open_url(request, timeout=60) as response:
        length = response.headers.get("Content-Length")
    if not length:
        raise OSError(f"no Content-Length for {url}")
    return int(length)


def fetch(url, dest, expected):
    partial = dest + ".partial"
    have = os.path.getsize(partial) if os.path.exists(partial) else 0
    if have > expected:
        os.remove(partial)
        have = 0
    if have == expected:
        os.replace(partial, dest)
        return
    request = urllib.request.Request(url)
    request.add_header("User-Agent", "TIDMAD-run-rnn")
    if have:
        request.add_header("Range", f"bytes={have}-")
    try:
        response = open_url(request)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and have == expected:
            os.replace(partial, dest)
            return
        raise
    with response:
        status = getattr(response, "status", 200)
        mode = "ab" if status == 206 and have else "wb"
        written = have if mode == "ab" else 0
        if mode == "wb" and have:
            log(f"  server ignored range; restarting {os.path.basename(dest)}")
        last = time.time()
        with open(partial, mode) as handle:
            while True:
                block = response.read(CHUNK)
                if not block:
                    break
                handle.write(block)
                written += len(block)
                now = time.time()
                if now - last >= 5:
                    log(
                        f"  {os.path.basename(dest)}: "
                        f"{written / 1e9:.2f}/{expected / 1e9:.2f} GB "
                        f"({100.0 * written / expected:.1f}%)"
                    )
                    last = now
    size = os.path.getsize(partial)
    if size != expected:
        raise OSError(f"{os.path.basename(dest)} is {size} bytes, expected {expected}")
    with open(partial, "rb") as handle:
        if handle.read(8) != b"\x89HDF\r\n\x1a\n":
            os.remove(partial)
            raise OSError(f"{os.path.basename(dest)} is not an HDF5 file")
    os.replace(partial, dest)


def download_one(data_dir, kind, index, caches, preferred):
    folder, name = file_name(kind, index)
    dest = os.path.join(data_dir, name)
    ordered = list(caches)
    if preferred:
        ordered = preferred + [item for item in ordered if item[0] != preferred[0][0]]
    errors = []
    for cache_index, (cache_name, domain) in enumerate(ordered):
        # Resume only against the same cache. A later cache starts clean.
        if cache_index and os.path.exists(dest + ".partial"):
            os.remove(dest + ".partial")
        url = f"https://{domain}/ucsd/physics/ABRACADABRA/{folder}/{name}"
        try:
            expected = remote_size(url)
        except Exception as exc:
            errors.append(f"{cache_name} HEAD: {exc}")
            log(f"HEAD failed for {name} via {cache_name}: {exc}")
            continue
        if os.path.isfile(dest) and os.path.getsize(dest) == expected:
            log(f"have {name}")
            preferred[:] = [(cache_name, domain)]
            return expected
        for attempt in range(1, 4):
            try:
                log(f"download {name} via {cache_name} (attempt {attempt})")
                fetch(url, dest, expected)
                log(f"saved {dest}")
                preferred[:] = [(cache_name, domain)]
                return expected
            except Exception as exc:
                errors.append(f"{cache_name}#{attempt}: {exc}")
                log(f"failed {name} via {cache_name}: {exc}")
    raise SystemExit(f"could not download {name}:\n" + "\n".join(errors))


def local_size(path):
    size = os.path.getsize(path) if os.path.isfile(path) else 0
    partial = path + ".partial"
    if os.path.isfile(partial):
        size = max(size, os.path.getsize(partial))
    return size


def data_bytes_needed(data_dir, kinds, expected):
    needed = 0
    for kind in kinds:
        for index in range(N_FILES):
            _, name = file_name(kind, index)
            size = local_size(os.path.join(data_dir, name))
            if size < expected:
                needed += expected - size
    return needed


def ensure_space(paths_and_bytes):
    by_drive = {}
    for path, nbytes in paths_and_bytes:
        os.makedirs(path, exist_ok=True)
        drive = os.path.splitdrive(os.path.abspath(path))[0] or os.path.abspath(path)
        by_drive[drive] = by_drive.get(drive, 0) + nbytes
    for drive, nbytes in by_drive.items():
        if nbytes <= 0:
            continue
        probe = drive + os.sep if len(drive) == 2 and drive[1] == ":" else drive
        free = shutil.disk_usage(probe).free
        # Small cushion for HDF5 chunk overhead on the denoised files.
        need = nbytes + 2_000_000_000
        if free < need:
            raise SystemExit(
                f"Need about {need / 1e9:.0f} GB free on {drive} "
                f"({nbytes / 1e9:.0f} GB still to write); "
                f"{free / 1e9:.0f} GB is free."
            )


def probe_expected(caches, kind):
    folder, name = file_name(kind, 0)
    errors = []
    for cache_name, domain in caches:
        url = f"https://{domain}/ucsd/physics/ABRACADABRA/{folder}/{name}"
        try:
            return remote_size(url)
        except Exception as exc:
            errors.append(f"{cache_name}: {exc}")
            log(f"HEAD failed for {name} via {cache_name}: {exc}")
    raise SystemExit("could not reach TIDMAD data:\n" + "\n".join(errors))


def download_required(data_dir, caches, include_training):
    os.makedirs(data_dir, exist_ok=True)
    kinds = ["training", "validation"] if include_training else ["validation"]
    preferred = []
    total = 0
    for kind in kinds:
        for index in range(N_FILES):
            total += download_one(data_dir, kind, index, caches, preferred)
    log(f"data ready in {data_dir} ({total / 1e9:.1f} GB checked)")


def denoised_path(output_dir, index):
    return os.path.join(output_dir, f"abra_validation_denoised_rnn_{index:04d}.h5")


def train_and_band_score(tvm, data_dir, output_dir, scores_csv, infer_only):
    os.makedirs(output_dir, exist_ok=True)
    tvm.log(f"shared base seed {tvm.DEFAULT_SEED} (band seed = {tvm.DEFAULT_SEED} + band_start)")
    local_scores = os.path.join(output_dir, "csv", "scores.csv")
    local_rows = []

    def save_rows(rows):
        tvm.write_report(local_scores, rows)
        tvm.upsert_shared_scores(scores_csv, rows)

    for start, end in tvm.default_ranges("rnn"):
        indexes = list(range(start, end + 1))
        seed = tvm.DEFAULT_SEED + start
        checkpoint = os.path.join(output_dir, f"RNN_{start}_{end + 1}.pth")
        reuse = infer_only or os.path.isfile(checkpoint)
        if reuse and not os.path.isfile(checkpoint):
            raise SystemExit(f"missing checkpoint {checkpoint}")
        if reuse and not infer_only:
            tvm.log(f"reusing {os.path.basename(checkpoint)} for band {start}-{end}")
        tvm.log(f"=== RNN band {start}-{end} | seed {seed} ===")
        n_params, sampling_frequency, input_size, fine, coarse = tvm.run_range(
            "rnn",
            data_dir,
            data_dir,
            indexes,
            output_dir,
            seed,
            window_size=100,
            savgol_order=11,
            infer_only=reuse,
        )
        row = tvm.score_row("RNN", f"{start}-{end}", input_size, sampling_frequency, n_params, fine, coarse)
        local_rows.append(row)
        save_rows(local_rows)
    tvm.log(f"band scores merged into {scores_csv}")


def score_paper(data_dir, output_dir, paper_csv):
    missing = [
        denoised_path(output_dir, index)
        for index in range(N_FILES)
        if not (
            os.path.isfile(denoised_path(output_dir, index))
            and os.path.getsize(denoised_path(output_dir, index)) >= DENOISED_MIN_BYTES
        )
    ]
    if missing:
        raise SystemExit(
            "paper score needs all 20 denoised validation files; "
            f"missing or incomplete: {missing[:3]}"
        )
    import benchmark_paper_style as paper

    argv = [
        "benchmark_paper_style.py",
        "--valid_dir", data_dir,
        "--root", ROOT,
        "--out", paper_csv,
        "--models", "RNN",
        "--append",
        "--wait_minutes", "0",
    ]
    previous = sys.argv
    try:
        sys.argv = argv
        paper.main()
    finally:
        sys.argv = previous


def output_bytes_needed(output_dir):
    needed = 0
    for index in range(N_FILES):
        path = denoised_path(output_dir, index)
        size = os.path.getsize(path) if os.path.isfile(path) else 0
        if size < DENOISED_MIN_BYTES:
            needed += DENOISED_BYTES - size
    return needed


def main():
    parser = argparse.ArgumentParser(
        description="Download TIDMAD train/validation data, train RNN, and write both score CSVs."
    )
    parser.add_argument(
        "--data_dir",
        default=os.path.join(ROOT, "data"),
        help="Folder for abra_training_*.h5 and abra_validation_*.h5 (default: ./data).",
    )
    parser.add_argument(
        "--cache",
        default="auto",
        choices=["auto", "Director", "SoCal", "NorCal", "NY"],
        help="OSDF cache. auto tries Director, then SoCal, NorCal, and NY.",
    )
    parser.add_argument(
        "--infer_only",
        action="store_true",
        help="Skip training and load existing RNN_<start>_<end>.pth checkpoints.",
    )
    args = parser.parse_args()

    os.chdir(ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)

    import train_validate_models as tvm

    output_dir = os.path.join(ROOT, "outputs", "rnn_output")
    scores_csv = os.path.join(ROOT, "results", "scores.csv")
    paper_csv = os.path.join(ROOT, "results", "scores_paper_benchmark.csv")

    log("RNN pipeline")
    log(f"  data: {args.data_dir}")
    log(f"  checkpoints and denoised files: {output_dir}")
    log(f"  band scores -> {scores_csv}")
    log(f"  paper score -> {paper_csv}")

    tvm.require_gpu(True)
    caches = caches_for(args.cache)
    kinds = ["validation"] if args.infer_only else ["training", "validation"]
    expected = {kind: probe_expected(caches, kind) for kind in kinds}
    data_need = sum(data_bytes_needed(args.data_dir, [kind], expected[kind]) for kind in kinds)
    out_need = output_bytes_needed(output_dir)
    log(f"  still to download: {data_need / 1e9:.1f} GB; denoised output: {out_need / 1e9:.1f} GB")
    ensure_space([(args.data_dir, data_need), (output_dir, out_need)])
    download_required(args.data_dir, caches, include_training=not args.infer_only)
    train_and_band_score(tvm, args.data_dir, output_dir, scores_csv, args.infer_only)
    score_paper(args.data_dir, output_dir, paper_csv)
    log(f"done. scores in {scores_csv} and {paper_csv}")


if __name__ == "__main__":
    main()
