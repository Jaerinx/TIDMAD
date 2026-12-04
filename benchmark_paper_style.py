#!/usr/bin/env python3
"""Paper-style Benchmark 1: one Fine/Coarse score over all validation files 0-19.

Matches TIDMAD Appendix A + benchmark.py usage: frequency-split models are applied
per file range during inference; scoring is a single pass over the stitched
denoised validation set. Raw SQUID is included so score(raw) ~= 1.

Writes results/scores_paper_benchmark.csv (does not touch results/scores.csv).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time

import h5py
import numpy as np
from tqdm import tqdm

N_PER_SEC = 10_000_000
SECONDS_PER_FILE = 200
SCORE_BASE = 5.27
NOISE_FLOOR = np.finfo(np.float64).tiny
COLUMNS = [
    "Model",
    "Band",
    "Segment Size",
    "FS",
    "Parameters",
    "Fine Score",
    "Coarse Score",
    "Fine Lambda",
    "Coarse Lambda",
    "Fine Lambda Raw",
    "Coarse Lambda Raw",
]

# Models with completed (or expected) denoised validation outputs.
MODEL_SPECS = [
    # name, output_dir, filename tag, segment_size, n_params
    ("Raw", None, None, "", 0),
    ("FourierAvg", "outputs/fourier_output", "fourieravg", 10_000_000, 0),
    ("MovingAvg", "outputs/mavg_output", "movingavg", 1_000_000, 0),
    ("SGFilter", "outputs/sgfilter_output", "sgfilter", 1_000_000, 0),
    ("FCNet", "outputs/fcnet_output", "fcnet", 40_000, 323_280_840),
    ("PUNet", "outputs/punet_output", "punet", 40_000, 6_968_008),
    ("Transformer", "outputs/transformer_output", "transformer", 20_000, 42_048),
    ("WaveNet", "outputs/wavenet_output", "wavenet", 40_000, 302_784),
    ("RNN", "outputs/rnn_output", "rnn", 40_000, 1_974_528),
]


def log(msg: str) -> None:
    print(msg, flush=True)


def validation_name(index: int) -> str:
    return f"abra_validation_{index:04d}.h5"


def denoised_name(tag: str, index: int) -> str:
    return f"abra_validation_denoised_{tag}_{index:04d}.h5"


def require_files(folder: str, names: list[str]) -> list[str]:
    paths = []
    missing = []
    for name in names:
        path = os.path.join(folder, name)
        if os.path.exists(path):
            paths.append(path)
        else:
            missing.append(name)
    if missing:
        raise FileNotFoundError(f"missing under {folder}: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    return paths


def one_second_power(path: str, channel: int, second_in_file: int) -> np.ndarray:
    start = second_in_file * N_PER_SEC
    with h5py.File(path, "r") as handle:
        group = handle["timeseries"]["channel0001"]
        data = handle["timeseries"][f"channel000{channel}"]["timeseries"][start : start + N_PER_SEC]
        scaling = float(group.attrs["voltage_range_mV"]) / (2 * 128.0)
        series = np.asarray(data, dtype=np.float64) * scaling
        dt = 1.0 / float(group.attrs["sampling_frequency"])
    return dt / N_PER_SEC * (np.abs(np.fft.rfft(series)) ** 2)[1:]


def snr_at(power: np.ndarray, center: int | None = None) -> tuple[float, int]:
    if center is None:
        contrast = power[1:-1] - power[:-2] - power[2:]
        center = int(np.argmax(contrast)) + 1
    sig_lo = max(0, center - 1)
    sig_hi = min(len(power), center + 2)
    noi_lo = max(0, center - 50)
    noi_hi = min(len(power), center + 51)
    signal = float(np.sum(power[sig_lo:sig_hi]))
    noise = float(np.sum(power[noi_lo:noi_hi]) - signal)
    if not np.isfinite(noise) or noise <= 0:
        noise = float(NOISE_FLOOR)
    return signal / noise, center


def weighted_lambda(weights: np.ndarray, snrs: np.ndarray) -> float:
    return float(np.round(np.nansum(weights * snrs) / len(snrs), decimals=2) + 1e-10)


def paper_score(lam: float) -> float:
    """Table-1 style score: log_5.27(Lambda)."""
    return math.log(lam, SCORE_BASE)


def calibrated_score(lam_den: float, lam_raw: float) -> float:
    """Same numeric scale as the paper when lam_raw ~= 5.27; raw -> 1.0 always."""
    return 1.0 + math.log(lam_den / lam_raw) / math.log(SCORE_BASE)


def seconds_for_scan(n_files: int, coarse: bool) -> list[tuple[int, int]]:
    """List of (file_index, second_within_file)."""
    total = SECONDS_PER_FILE * n_files
    step = 10 if coarse else 1
    out = []
    for absolute in range(0, total, step):
        out.append((absolute // SECONDS_PER_FILE, absolute % SECONDS_PER_FILE))
    return out


def collect_reference(
    valid_dir: str,
    indexes: list[int],
    coarse: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Shared clean weights + raw SQUID SNRs for the paper-style scan."""
    raw_paths = require_files(valid_dir, [validation_name(i) for i in indexes])
    schedule = seconds_for_scan(len(indexes), coarse)
    n = len(schedule)
    clean_snr = np.zeros(n, dtype=np.float64)
    raw_snr = np.zeros(n, dtype=np.float64)
    centers = np.zeros(n, dtype=np.int64)
    label = "coarse ref" if coarse else "fine ref"
    for i, (file_i, sec) in enumerate(tqdm(schedule, desc=label)):
        clean_power = one_second_power(raw_paths[file_i], 2, sec)
        clean_snr[i], center = snr_at(clean_power)
        centers[i] = center
        raw_power = one_second_power(raw_paths[file_i], 1, sec)
        raw_snr[i] = snr_at(raw_power, center)[0]
    max_clean = float(np.nanmax(clean_snr))
    if not np.isfinite(max_clean) or max_clean <= 0:
        raise SystemExit("clean SNR is non-positive; cannot compute paper benchmark")
    weights = clean_snr / max_clean
    return weights, raw_snr, centers, schedule


def score_model_snrs(
    folder: str,
    tag: str,
    indexes: list[int],
    schedule: list[tuple[int, int]],
    centers: np.ndarray,
    coarse: bool,
) -> np.ndarray:
    paths = require_files(folder, [denoised_name(tag, i) for i in indexes])
    snrs = np.zeros(len(schedule), dtype=np.float64)
    label = f"{tag} {'coarse' if coarse else 'fine'}"
    for i, (file_i, sec) in enumerate(tqdm(schedule, desc=label)):
        power = one_second_power(paths[file_i], 1, sec)
        snrs[i] = snr_at(power, int(centers[i]))[0]
    return snrs


def wait_for_model(root: str, folder: str, tag: str, indexes: list[int], timeout_s: float) -> bool:
    names = [denoised_name(tag, i) for i in indexes]
    deadline = time.time() + timeout_s
    while True:
        missing = [n for n in names if not os.path.exists(os.path.join(root, folder, n))]
        if not missing:
            return True
        if time.time() >= deadline:
            log(f"timeout waiting for {tag}: still missing {missing[:5]}")
            return False
        log(f"waiting for {tag}: {len(missing)} files left (e.g. {missing[0]})")
        time.sleep(60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper-style full validation (0-19) denoising benchmark.")
    parser.add_argument("--valid_dir", default=r"D:\Hieu\DSC Capstone\validation")
    parser.add_argument("--root", default=r"D:\Hieu\DSC Capstone\TIDMAD")
    parser.add_argument("--out", default="results/scores_paper_benchmark.csv")
    parser.add_argument("--wait_minutes", type=int, default=180, help="Wait for incomplete models.")
    parser.add_argument("--wait_transformer_minutes", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--coarse_only", action="store_true", help="Skip fine scan (faster).")
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated model names to score (e.g. WaveNet,RNN). Default: all.",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Keep existing CSV rows for models not being re-scored; upsert by Model name.",
    )
    args = parser.parse_args()
    wait_minutes = args.wait_minutes if args.wait_transformer_minutes is None else args.wait_transformer_minutes

    indexes = list(range(20))
    out_path = args.out if os.path.isabs(args.out) else os.path.join(args.root, args.out)
    wanted = None
    if args.models:
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}

    scans = [("coarse", True)]
    if not args.coarse_only:
        scans.insert(0, ("fine", False))

    # Shared reference once per scan granularity.
    refs = {}
    for name, coarse in scans:
        log(f"=== building {name} reference over files 0-19 ===")
        weights, raw_snr, centers, schedule = collect_reference(args.valid_dir, indexes, coarse)
        lam_raw = weighted_lambda(weights, raw_snr)
        refs[name] = {
            "weights": weights,
            "raw_snr": raw_snr,
            "centers": centers,
            "schedule": schedule,
            "lam_raw": lam_raw,
        }
        log(f"{name}: Lambda_raw={lam_raw:.6g} paper_score(raw)={paper_score(lam_raw):.6f}")

    rows_by_model: dict[str, list] = {}
    if args.append and os.path.exists(out_path):
        with open(out_path, newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            for row in reader:
                if row:
                    rows_by_model[row[0]] = row
        log(f"loaded {len(rows_by_model)} existing rows from {out_path}")

    # Raw row uses paper formula (calibrated ~= paper when Lambda_raw~5.27).
    fine_lam_raw = refs["fine"]["lam_raw"] if "fine" in refs else ""
    coarse_lam_raw = refs["coarse"]["lam_raw"]
    fine_score_raw = paper_score(refs["fine"]["lam_raw"]) if "fine" in refs else ""
    coarse_score_raw = paper_score(refs["coarse"]["lam_raw"])
    if wanted is None or "Raw" in wanted:
        rows_by_model["Raw"] = [
            "Raw",
            "0-19",
            "",
            10_000_000,
            0,
            fine_score_raw,
            coarse_score_raw,
            fine_lam_raw,
            coarse_lam_raw,
            fine_lam_raw,
            coarse_lam_raw,
        ]

    def write_checkpoint() -> None:
        ordered = []
        for model, *_rest in MODEL_SPECS:
            if model in rows_by_model:
                ordered.append(rows_by_model[model])
        for model, row in rows_by_model.items():
            if model not in {m for m, *_ in MODEL_SPECS}:
                ordered.append(row)
        with open(out_path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(COLUMNS)
            writer.writerows(ordered)
        log(f"checkpoint wrote {out_path} ({len(ordered)} rows)")

    for model, folder, tag, seg, n_params in MODEL_SPECS:
        if model == "Raw":
            continue
        if wanted is not None and model not in wanted:
            continue
        model_dir = os.path.join(args.root, folder)
        ok = wait_for_model(
            args.root,
            folder,
            tag,
            indexes,
            timeout_s=wait_minutes * 60,
        )
        if not ok:
            log(f"SKIP {model}: incomplete denoised set")
            continue

        log(f"=== scoring {model} (paper-style 0-19) ===")
        fine_score = fine_lam = ""
        coarse_score = coarse_lam = ""
        for name, coarse in scans:
            ref = refs[name]
            snrs = score_model_snrs(
                model_dir, tag, indexes, ref["schedule"], ref["centers"], coarse
            )
            lam = weighted_lambda(ref["weights"], snrs)
            score = paper_score(lam)
            cal = calibrated_score(lam, ref["lam_raw"])
            log(
                f"{model} {name}: Lambda={lam:.6g} paper={score:.6f} "
                f"calibrated={cal:.6f} (raw_ref={ref['lam_raw']:.6g})"
            )
            if coarse:
                coarse_lam, coarse_score = lam, score
            else:
                fine_lam, fine_score = lam, score

        rows_by_model[model] = [
            model,
            "0-19",
            seg,
            10_000_000,
            n_params,
            fine_score,
            coarse_score,
            fine_lam,
            coarse_lam,
            fine_lam_raw if fine_lam_raw != "" else refs["coarse"]["lam_raw"],
            coarse_lam_raw,
        ]
        write_checkpoint()

    write_checkpoint()
    log(f"PAPER_BENCHMARK_DONE -> {out_path}")


if __name__ == "__main__":
    main()
