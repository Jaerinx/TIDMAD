#!/usr/bin/env python3
"""Train/validate/score classical and deep denoisers with the shared PUNet/FCNet seed.

All models use DEFAULT_SEED=42. Band-split runs use seed = 42 + band_start so each
band draws the same training windows as PUNet/FCNet. Whole-dataset runs use 42.

Frequency splitting: PUNet / Transformer / RNN train and score each band
(0-3, 4-9, 10-14, 15-19) separately. WaveNet and classical filters run on 0-19.
Per-band scores are calibrated so raw SQUID on that same file range scores 1.0.

Examples:
    python train_validate_models.py training validation -m baseline 0-19
    python train_validate_models.py training validation -m transformer
    python train_validate_models.py training validation -m wavenet 0-19
    python train_validate_models.py training validation -m rnn
"""

from __future__ import annotations

import argparse
import csv
import gc
import math
import os
import random

import h5py
import numpy as np
import torch
from scipy.signal import savgol_filter
from tqdm import tqdm

from array2h5 import create_abra_file
from network import (
    FocalLoss1D,
    PositionalUNet,
    RNNSeq2Seq,
    SimpleWaveNet,
    TransformerModel,
)

SAMPLE_SIZE = 10
MAX_INDEX = 2_000_000_000
CHECKPOINTS = (0, 4, 10, 15, 20)
DEFAULT_BANDS = ((0, 3), (4, 9), (10, 14), (15, 19))
DEFAULT_SEED = 42
SCORE_COLUMNS = ["Model", "Band", "Segment Size", "FS", "Parameters", "Fine Score", "Coarse Score"]
SCORE_BASE = 5.27
N_PER_SEC = 10_000_000
SECONDS_PER_FILE = 200
NOISE_FLOOR = np.finfo(np.float64).tiny
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

CLASSICAL = {"baseline", "mavg", "savgol"}
DEEP = {"punet", "transformer", "wavenet", "rnn"}
MODEL_LABELS = {
    "baseline": "FourierAvg",
    "mavg": "MovingAvg",
    "savgol": "SGFilter",
    "punet": "PUNet",
    "transformer": "Transformer",
    "wavenet": "WaveNet",
    "rnn": "RNN",
}
OUTPUT_DIRS = {
    "baseline": os.path.join("outputs", "fourier_output"),
    "mavg": os.path.join("outputs", "mavg_output"),
    "savgol": os.path.join("outputs", "sgfilter_output"),
    "punet": os.path.join("outputs", "punet_output"),
    "transformer": os.path.join("outputs", "transformer_output"),
    "wavenet": os.path.join("outputs", "wavenet_output"),
    "rnn": os.path.join("outputs", "rnn_output"),
}
WHOLE_DATASET_MODELS = {"baseline", "mavg", "savgol", "wavenet"}


def parse_range(text):
    try:
        start_text, end_text = text.split("-")
        start, end = int(start_text), int(end_text)
    except ValueError:
        raise argparse.ArgumentTypeError("range must look like 0-19")
    if not (0 <= start <= end <= 19):
        raise argparse.ArgumentTypeError("range must be inside 0-19, with start <= end")
    return start, end


def file_name(kind, index):
    return f"abra_{kind}_{index:04d}.h5"


def log(msg):
    print(msg, flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def require_gpu(needed):
    if not needed:
        return
    if DEVICE.type != "cuda":
        raise SystemExit("CUDA GPU is required for deep models")
    torch.cuda.set_device(DEVICE)
    torch.backends.cudnn.benchmark = True
    log(f"device {DEVICE} ({torch.cuda.get_device_name(DEVICE)})")


def free_device_memory():
    gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


def segment_size(model_key):
    if model_key == "transformer":
        return 20000
    if model_key == "baseline":
        return 10_000_000
    if model_key in ("mavg", "savgol"):
        return 1_000_000
    return 40000


def build_model(model_key):
    if model_key == "punet":
        return PositionalUNet().to(DEVICE)
    if model_key == "transformer":
        return TransformerModel().to(DEVICE)
    if model_key == "wavenet":
        return SimpleWaveNet().to(DEVICE)
    if model_key == "rnn":
        return RNNSeq2Seq().to(DEVICE)
    raise ValueError(model_key)


def count_params(model_key):
    if model_key in CLASSICAL:
        return 0
    probe = build_model(model_key)
    n = sum(p.numel() for p in probe.parameters())
    del probe
    free_device_memory()
    return n


def load_pair(path, random_index, input_size, sample_size=SAMPLE_SIZE):
    with h5py.File(path, "r") as handle:
        fs = int(handle["timeseries"]["channel0001"].attrs["sampling_frequency"])
        selected = []
        for name in ("channel0001", "channel0002"):
            raw = np.asarray(handle["timeseries"][name]["timeseries"][:MAX_INDEX])
            usable = len(raw) - (len(raw) % (sample_size * input_size))
            windows = raw[:usable].reshape(-1, sample_size, input_size)[:, random_index]
            shifted = windows.astype(np.int16)
            shifted += 128
            selected.append(shifted)
            del raw, windows
    return fs, selected[0], selected[1]


def save_model(model, model_key, start, end, output_dir):
    label = MODEL_LABELS[model_key]
    path = os.path.join(output_dir, f"{label}_{start}_{end}.pth")
    torch.save(model, path)
    log(f"saved {path}")


def train_deep(model_key, train_dir, indexes, output_dir, frequency_split, sample_size=SAMPLE_SIZE):
    input_size = segment_size(model_key)
    models = {}
    model = None
    criterion = None
    band_start = None
    sampling_frequency = None
    trained_any = False
    n_params = count_params(model_key)
    checkpoints = CHECKPOINTS if frequency_split else (indexes[0],)

    for ifile in indexes:
        start_new = model is None or (frequency_split and ifile in checkpoints)
        if start_new:
            if model is not None:
                save_model(model, model_key, band_start, ifile, output_dir)
            model = build_model(model_key)
            criterion = FocalLoss1D().to(DEVICE)
            band_start = ifile
            models[band_start] = model
            log(f"new {MODEL_LABELS[model_key]} for files {band_start} onward")

        path = os.path.join(train_dir, file_name("training", ifile))
        if not os.path.exists(path):
            log(f"missing {os.path.basename(path)}, skipping")
            continue

        random_index = np.random.randint(sample_size)
        sampling_frequency, noisy, clean = load_pair(path, random_index, input_size, sample_size)
        order = np.random.permutation(len(noisy))
        trained_any = True
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
        model.train()
        log(f"training {os.path.basename(path)} on {len(order)} windows | seed windows idx={random_index}")
        # Full runs log every 500 steps. Shorter subsamples log every 50 so a 500-window file is visible.
        log_every = 500 if sample_size == SAMPLE_SIZE else 50
        log_phase = 50 if sample_size == SAMPLE_SIZE else 0
        for step, row in enumerate(order):
            input_seq = torch.from_numpy(noisy[row]).unsqueeze(0).to(DEVICE).int()
            target_seq = torch.from_numpy(clean[row]).unsqueeze(0).to(DEVICE).long()
            loss = criterion(model(input_seq), target_seq)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % log_every == log_phase:
                log(f"Epoch: {ifile} | Batch: {step} | Loss: {loss.item():.4f}")
        del noisy, clean, optimizer
        free_device_memory()

    if not trained_any:
        raise SystemExit(f"no training files found in {train_dir} for {indexes[0]}-{indexes[-1]}")
    save_model(model, model_key, band_start, indexes[-1] + 1, output_dir)
    for net in models.values():
        net.eval()
    return models, n_params, sampling_frequency, input_size


def model_for(models, index):
    starts = [start for start in models if start <= index]
    if not starts:
        raise SystemExit(f"no trained model covers validation file {index}")
    return models[max(starts)]


def classical_denoise_chunk(model_key, noisy, window_size, savgol_order):
    if model_key == "baseline":
        # noisy: (batch, 10_000_000) — average FFT over the batch, then tile
        # the reconstructed second so the write length matches the read chunk.
        fft = np.mean(np.fft.rfft(noisy, axis=-1), axis=0)
        one = np.fft.irfft(fft, n=noisy.shape[-1])
        out = np.tile(one, noisy.shape[0])
        return np.clip(np.rint(out), 0, 255).astype(np.int16)
    if model_key == "mavg":
        kernel = np.ones(window_size, dtype=np.float64) / window_size
        flat = noisy.reshape(-1).astype(np.float64)
        out = np.convolve(flat, kernel, mode="same")
        return np.clip(np.rint(out), 0, 255).astype(np.int16)
    if model_key == "savgol":
        flat = noisy.reshape(-1).astype(np.float64)
        out = savgol_filter(flat, window_size, savgol_order)
        return np.clip(np.rint(out), 0, 255).astype(np.int16)
    raise ValueError(model_key)


def denoise_classical(model_key, valid_dir, indexes, output_dir, window_size, savgol_order):
    written = []
    input_size = segment_size(model_key)
    batch = 10 if model_key == "baseline" else 1
    step = batch * input_size
    label = MODEL_LABELS[model_key].lower()
    sampling_frequency = None

    for ifile in indexes:
        src = os.path.join(valid_dir, file_name("validation", ifile))
        if not os.path.exists(src):
            log(f"missing {os.path.basename(src)}, skipping")
            continue
        dst = os.path.join(output_dir, f"abra_validation_denoised_{label}_{ifile:04d}.h5")
        log(f"denoising {os.path.basename(src)} with {MODEL_LABELS[model_key]}")
        denoised = np.empty(MAX_INDEX, dtype=np.int8)
        injected = np.empty(MAX_INDEX, dtype=np.int8)
        with h5py.File(src, "r") as handle:
            group = handle["timeseries"]["channel0001"]
            sampling_frequency = int(group.attrs["sampling_frequency"])
            noisy_ds = handle["timeseries"]["channel0001"]["timeseries"]
            clean_ds = handle["timeseries"]["channel0002"]["timeseries"]
            length = min(MAX_INDEX, len(noisy_ds), len(clean_ds))
            length -= length % step
            for start in tqdm(range(0, length, step), desc=os.path.basename(src)):
                noisy = np.asarray(noisy_ds[start:start + step], dtype=np.int16)
                clean = np.asarray(clean_ds[start:start + step], dtype=np.int16)
                noisy = noisy + 128
                clean = clean + 128
                shaped = noisy.reshape(batch, input_size)
                out = classical_denoise_chunk(model_key, shaped, window_size, savgol_order)
                denoised[start:start + step] = np.int8(out.reshape(-1) - 128)
                injected[start:start + step] = np.int8(clean - 128)
        create_abra_file(dst, denoised[:length], injected[:length], indexed=False)
        written.append(os.path.basename(dst))
        del denoised, injected
        gc.collect()

    if not written:
        raise SystemExit(f"no validation files found in {valid_dir} for {indexes[0]}-{indexes[-1]}")
    return written, 0, sampling_frequency, input_size


def default_infer_batch(model_key):
    if model_key == "transformer":
        return 10
    if model_key in ("rnn", "wavenet"):
        return 16
    return 25


def probe_infer_batch(model, model_key, input_size, desired):
    """Pick the largest power-of-two batch <= desired that fits in VRAM."""
    if model_key not in ("rnn", "wavenet") or DEVICE.type != "cuda":
        return desired
    candidates = [b for b in (desired, 8, 4, 2) if b <= desired]
    # Deduplicate while preserving order.
    seen = set()
    ordered = []
    for b in candidates:
        if b not in seen:
            seen.add(b)
            ordered.append(b)
    model.eval()
    for batch in ordered:
        try:
            with torch.inference_mode():
                xb = torch.zeros(batch, input_size, device=DEVICE, dtype=torch.long)
                _ = model(xb).argmax(dim=1)
            free_device_memory()
            if batch != desired:
                log(f"infer batch {desired} OOM/unavailable; using batch={batch}")
            return batch
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            free_device_memory()
    raise SystemExit(f"unable to fit {model_key} inference even at batch=2")


def denoise_deep(model_key, valid_dir, indexes, models, output_dir, input_size, second_stride=1):
    written = []
    # cuDNN LSTM can flip rare near-tie argmaxes across batch sizes; keep it off for RNN.
    cudnn_was_enabled = torch.backends.cudnn.enabled
    if model_key == "rnn":
        torch.backends.cudnn.enabled = False
        log("cuDNN disabled for RNN inference")
    try:
        batch = default_infer_batch(model_key)
        # Probe once with the first covering model so later files reuse the same size.
        first_model = model_for(models, indexes[0])
        batch = probe_infer_batch(first_model, model_key, input_size, batch)
        step = batch * input_size
        label = MODEL_LABELS[model_key].lower()
        kept_seconds = list(range(0, SECONDS_PER_FILE, second_stride))
        if not kept_seconds:
            raise SystemExit(f"second_stride {second_stride} keeps no seconds")
        # Full files are ~4 GB. A packed subsample is two int8 channels of the kept seconds.
        if second_stride == 1:
            min_complete_bytes = 3_500_000_000
        else:
            min_complete_bytes = int(0.9 * 2 * len(kept_seconds) * N_PER_SEC)
            log(
                f"denoising seconds {kept_seconds[0]}..{kept_seconds[-1]} "
                f"step {second_stride} ({len(kept_seconds)} s/file)"
            )
        use_pinned = DEVICE.type == "cuda"
        host_buf = torch.empty(batch, input_size, dtype=torch.long, pin_memory=use_pinned)

        def write_windows(model, noisy, clean, dest_d, dest_i, dest_at):
            n_win = len(noisy) // input_size
            view = host_buf[:n_win]
            view.numpy()[:] = noisy.reshape(n_win, input_size)
            xb = view.to(DEVICE, non_blocking=use_pinned)
            out = model(xb).argmax(dim=1).cpu().numpy().reshape(-1)
            span = n_win * input_size
            dest_d[dest_at:dest_at + span] = np.int8(out - 128)
            dest_i[dest_at:dest_at + span] = np.int8(clean - 128)
            return span

        with torch.inference_mode():
            for ifile in indexes:
                src = os.path.join(valid_dir, file_name("validation", ifile))
                if not os.path.exists(src):
                    log(f"missing {os.path.basename(src)}, skipping")
                    continue
                dst = os.path.join(output_dir, f"abra_validation_denoised_{label}_{ifile:04d}.h5")
                if os.path.exists(dst) and os.path.getsize(dst) >= min_complete_bytes:
                    log(f"reusing existing {os.path.basename(dst)}")
                    written.append(os.path.basename(dst))
                    continue
                if os.path.exists(dst):
                    log(f"removing incomplete {os.path.basename(dst)}")
                    os.remove(dst)

                model = model_for(models, ifile)
                log(f"denoising {os.path.basename(src)} (batch={batch})")
                with h5py.File(src, "r") as handle:
                    noisy_ds = handle["timeseries"]["channel0001"]["timeseries"]
                    clean_ds = handle["timeseries"]["channel0002"]["timeseries"]
                    if second_stride == 1:
                        denoised = np.empty(MAX_INDEX, dtype=np.int8)
                        injected = np.empty(MAX_INDEX, dtype=np.int8)
                        length = min(MAX_INDEX, len(noisy_ds), len(clean_ds))
                        length -= length % step
                        for start in tqdm(range(0, length, step), desc=os.path.basename(src)):
                            noisy = np.asarray(noisy_ds[start:start + step], dtype=np.int16) + 128
                            clean = np.asarray(clean_ds[start:start + step], dtype=np.int16) + 128
                            write_windows(model, noisy, clean, denoised, injected, start)
                        create_abra_file(dst, denoised[:length], injected[:length], indexed=False)
                        del denoised, injected
                    else:
                        packed = len(kept_seconds) * N_PER_SEC
                        denoised = np.empty(packed, dtype=np.int8)
                        injected = np.empty(packed, dtype=np.int8)
                        for packed_i, second in enumerate(tqdm(kept_seconds, desc=os.path.basename(src))):
                            src_at = second * N_PER_SEC
                            dest_at = packed_i * N_PER_SEC
                            offset = 0
                            while offset < N_PER_SEC:
                                n_win = min(batch, (N_PER_SEC - offset) // input_size)
                                if n_win <= 0:
                                    raise SystemExit(
                                        f"input size {input_size} does not divide a {N_PER_SEC}-sample second"
                                    )
                                span = n_win * input_size
                                noisy = np.asarray(noisy_ds[src_at + offset:src_at + offset + span], dtype=np.int16) + 128
                                clean = np.asarray(clean_ds[src_at + offset:src_at + offset + span], dtype=np.int16) + 128
                                offset += write_windows(model, noisy, clean, denoised, injected, dest_at + offset)
                        create_abra_file(dst, denoised, injected, indexed=False)
                        del denoised, injected
                written.append(os.path.basename(dst))
                free_device_memory()
    finally:
        torch.backends.cudnn.enabled = cudnn_was_enabled

    if not written:
        raise SystemExit(f"no validation files found in {valid_dir} for {indexes[0]}-{indexes[-1]}")
    return written


def one_second_psd(path, files, channel, start):
    paths = [os.path.join(path, name) for name in files]
    file_number = start // SECONDS_PER_FILE
    start_index = N_PER_SEC * (start % SECONDS_PER_FILE)
    with h5py.File(paths[file_number], "r") as handle:
        group = handle["timeseries"]["channel0001"]
        data = handle["timeseries"][f"channel000{channel}"]["timeseries"][start_index:start_index + N_PER_SEC]
        scaling = float(group.attrs["voltage_range_mV"]) / (2 * 128.0)
        series = np.asarray(data, dtype=np.float64) * scaling
        dt = 1.0 / float(group.attrs["sampling_frequency"])
    power = dt / N_PER_SEC * (np.abs(np.fft.rfft(series)) ** 2)[1:]
    freqs = np.linspace(0, 5e6, N_PER_SEC // 2)
    return freqs, power


def signal_to_noise(freqs, power, target=None):
    """SNR at the injected peak. target=None finds the peak; otherwise use that frequency."""
    if target is None:
        contrast = power[1:-1] - power[:-2] - power[2:]
        center = int(np.argmax(contrast)) + 1
    else:
        hits = np.where(freqs == target)[0]
        if len(hits) == 0:
            raise SystemExit(f"peak frequency {target} not found in PSD frequency grid")
        center = int(hits[0])
    # Clamp windows: center < 50 would make power[center-50:] a negative slice and
    # silently read the end of the spectrum (or an empty array) instead of the noise floor.
    sig_lo = max(0, center - 1)
    sig_hi = min(len(power), center + 2)
    noi_lo = max(0, center - 50)
    noi_hi = min(len(power), center + 51)
    signal = np.sum(power[sig_lo:sig_hi])
    noise = np.sum(power[noi_lo:noi_hi]) - signal
    if not np.isfinite(noise) or noise <= 0:
        noise = NOISE_FLOOR
    return float(signal / noise), freqs[center]


def weighted_lambda(weights, snrs):
    return float(np.round(np.nansum(weights * snrs) / len(snrs), decimals=2) + 1e-10)


def calibrated_score(lam_den, lam_raw):
    """Per-band / per-range score with raw SQUID calibrated to 1.0.

    Paper uses log_5.27(Lambda) because Lambda_raw over the full validation set is 5.27.
    With frequency splitting we score each band alone, where Lambda_raw can be << 5.27
    (band 0-3 is ~0.02). Using the global base then makes even undenoised data look
    strongly negative. 1 + log(Lambda_den/Lambda_raw)/log(5.27) keeps the paper's
    scale while forcing score(raw) = 1 on every band.
    """
    return 1.0 + math.log(lam_den / lam_raw) / math.log(SCORE_BASE)


def psd_at_second(path, channel, second):
    start_index = N_PER_SEC * second
    with h5py.File(path, "r") as handle:
        group = handle["timeseries"]["channel0001"]
        data = handle["timeseries"][f"channel000{channel}"]["timeseries"][start_index:start_index + N_PER_SEC]
        if len(data) != N_PER_SEC:
            raise SystemExit(f"{os.path.basename(path)} second {second} has {len(data)} samples")
        scaling = float(group.attrs["voltage_range_mV"]) / (2 * 128.0)
        series = np.asarray(data, dtype=np.float64) * scaling
        dt = 1.0 / float(group.attrs["sampling_frequency"])
    power = dt / N_PER_SEC * (np.abs(np.fft.rfft(series)) ** 2)[1:]
    freqs = np.linspace(0, 5e6, N_PER_SEC // 2)
    return freqs, power


def denoising_score_kept(denoised_dir, denoised_files, coarse, raw_dir, raw_files, second_stride):
    """Score packed denoised files against the original seconds they were drawn from.

    Denoised second k is original second k * second_stride. Raw SQUID is read at that
    original second so the calibration stays on the same slice.
    """
    kept = list(range(0, SECONDS_PER_FILE, second_stride))
    chosen = kept[::10] if coarse else kept
    if not chosen:
        raise SystemExit("no seconds left to score")
    n = len(chosen) * len(denoised_files)
    clean_snr = np.zeros(n, dtype=np.float64)
    denoised_snr = np.zeros(n, dtype=np.float64)
    raw_snr = np.zeros(n, dtype=np.float64)
    label = "coarse score" if coarse else "fine score"
    log(f"{label}: {len(chosen)} seconds/file, stride {second_stride}")
    row = 0
    for den_name, raw_name in tqdm(list(zip(denoised_files, raw_files)), desc=label):
        den_path = os.path.join(denoised_dir, den_name)
        raw_path = os.path.join(raw_dir, raw_name)
        for orig_second in chosen:
            packed_i = kept.index(orig_second)
            freqs, clean_power = psd_at_second(den_path, 2, packed_i)
            clean_snr[row], center = signal_to_noise(freqs, clean_power)
            _, denoised_power = psd_at_second(den_path, 1, packed_i)
            denoised_snr[row] = signal_to_noise(freqs, denoised_power, center)[0]
            _, squid_power = psd_at_second(raw_path, 1, orig_second)
            raw_snr[row] = signal_to_noise(freqs, squid_power, center)[0]
            row += 1
    max_clean = np.nanmax(clean_snr)
    if not np.isfinite(max_clean) or max_clean <= 0:
        raise SystemExit("clean SNR is non-positive; cannot compute denoising score")
    weights = clean_snr / max_clean
    lam_den = weighted_lambda(weights, denoised_snr)
    lam_raw = weighted_lambda(weights, raw_snr)
    score = calibrated_score(lam_den, lam_raw)
    log(f"{label}: Lambda_den={lam_den:.6g} Lambda_raw={lam_raw:.6g} score={score:.6f}")
    return score


def denoising_score(denoised_dir, denoised_files, coarse, raw_dir, raw_files, second_stride=1):
    if second_stride != 1:
        return denoising_score_kept(
            denoised_dir, denoised_files, coarse, raw_dir, raw_files, second_stride
        )
    n = SECONDS_PER_FILE * len(denoised_files)
    if coarse:
        n //= 10
    clean_snr = np.zeros(n, dtype=np.float64)
    denoised_snr = np.zeros(n, dtype=np.float64)
    raw_snr = np.zeros(n, dtype=np.float64)
    label = "coarse score" if coarse else "fine score"
    for i in tqdm(range(n), desc=label):
        second = i * 10 if coarse else i
        freqs, clean_power = one_second_psd(denoised_dir, denoised_files, 2, second)
        clean_snr[i], center = signal_to_noise(freqs, clean_power)
        _, denoised_power = one_second_psd(denoised_dir, denoised_files, 1, second)
        denoised_snr[i] = signal_to_noise(freqs, denoised_power, center)[0]
        _, squid_power = one_second_psd(raw_dir, raw_files, 1, second)
        raw_snr[i] = signal_to_noise(freqs, squid_power, center)[0]
    max_clean = np.nanmax(clean_snr)
    if not np.isfinite(max_clean) or max_clean <= 0:
        raise SystemExit("clean SNR is non-positive; cannot compute denoising score")
    weights = clean_snr / max_clean
    lam_den = weighted_lambda(weights, denoised_snr)
    lam_raw = weighted_lambda(weights, raw_snr)
    score = calibrated_score(lam_den, lam_raw)
    log(f"{label}: Lambda_den={lam_den:.6g} Lambda_raw={lam_raw:.6g} score={score:.6f}")
    return score


def score_row(model_name, band, input_size, sampling_frequency, n_params, fine, coarse):
    return [model_name, band, input_size, sampling_frequency, n_params, fine, coarse]


def write_report(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(SCORE_COLUMNS)
        writer.writerows(rows)
    log(f"wrote {path}")
    return path


def upsert_shared_scores(path, rows):
    """Merge rows keyed by (Model, Band); new rows replace matching keys."""
    updates = {(row[0], row[1]): row for row in rows}
    merged = []
    if os.path.exists(path):
        with open(path, newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                key = (row.get("Model", ""), row.get("Band", ""))
                if key in updates:
                    merged.append(updates.pop(key))
                else:
                    merged.append([row.get(column, "") for column in SCORE_COLUMNS])
    merged.extend(updates.values())
    write_report(path, merged)


def load_existing_models(model_key, indexes, output_dir, frequency_split):
    """Load saved .pth checkpoints for infer-only resume."""
    label = MODEL_LABELS[model_key]
    input_size = segment_size(model_key)
    n_params = count_params(model_key)
    models = {}
    if frequency_split:
        # Band starts only (e.g. 0-3 → [0], not [0,4]); end is indexes[-1]+1.
        boundaries = [c for c in CHECKPOINTS if indexes[0] <= c <= indexes[-1]]
        if not boundaries or boundaries[0] != indexes[0]:
            boundaries = [indexes[0]] + [c for c in boundaries if c > indexes[0]]
        ends = boundaries[1:] + [indexes[-1] + 1]
        for start, end in zip(boundaries, ends):
            path = os.path.join(output_dir, f"{label}_{start}_{end}.pth")
            if not os.path.exists(path):
                raise SystemExit(f"missing checkpoint {path}")
            model = torch.load(path, map_location=DEVICE, weights_only=False)
            model.to(DEVICE)
            model.eval()
            models[start] = model
            log(f"loaded {path}")
    else:
        path = os.path.join(output_dir, f"{label}_{indexes[0]}_{indexes[-1] + 1}.pth")
        if not os.path.exists(path):
            raise SystemExit(f"missing checkpoint {path}")
        model = torch.load(path, map_location=DEVICE, weights_only=False)
        model.to(DEVICE)
        model.eval()
        models[indexes[0]] = model
        log(f"loaded {path}")
    return models, n_params, None, input_size


def run_range(
    model_key,
    train_dir,
    valid_dir,
    indexes,
    output_dir,
    seed,
    window_size,
    savgol_order,
    infer_only=False,
    sample_size=SAMPLE_SIZE,
    second_stride=1,
):
    set_seed(seed)
    label = MODEL_LABELS[model_key]
    log(f"{label} | files {indexes[0]}-{indexes[-1]} | seed {seed}" + (" | infer_only" if infer_only else ""))

    if model_key in CLASSICAL:
        written, n_params, sampling_frequency, input_size = denoise_classical(
            model_key, valid_dir, indexes, output_dir, window_size, savgol_order
        )
    else:
        frequency_split = model_key not in WHOLE_DATASET_MODELS
        if model_key == "wavenet":
            frequency_split = False
        if infer_only:
            models, n_params, sampling_frequency, input_size = load_existing_models(
                model_key, indexes, output_dir, frequency_split
            )
            # FS is always 10 MHz for this dataset; fill if we skip training.
            if sampling_frequency is None:
                sample = os.path.join(valid_dir, file_name("validation", indexes[0]))
                with h5py.File(sample, "r") as handle:
                    sampling_frequency = int(handle["timeseries"]["channel0001"].attrs["sampling_frequency"])
        else:
            models, n_params, sampling_frequency, input_size = train_deep(
                model_key, train_dir, indexes, output_dir, frequency_split, sample_size
            )
        written = denoise_deep(
            model_key, valid_dir, indexes, models, output_dir, input_size, second_stride
        )
        del models
        free_device_memory()

    raw_files = [file_name("validation", i) for i in indexes]
    fine = denoising_score(output_dir, written, False, valid_dir, raw_files, second_stride)
    coarse = denoising_score(output_dir, written, True, valid_dir, raw_files, second_stride)
    log(f"{label} | files {indexes[0]}-{indexes[-1]} | Fine {fine:.6f} | Coarse {coarse:.6f}")
    return n_params, sampling_frequency, input_size, fine, coarse


def default_ranges(model_key):
    # Classical baselines + WaveNet: one pass over 0-19.
    # All other deep models: frequency-split bands, trained and scored individually.
    if model_key in WHOLE_DATASET_MODELS:
        return [(0, 19)]
    return list(DEFAULT_BANDS)


def main():
    parser = argparse.ArgumentParser(description="Train/validate/score TIDMAD denoisers with shared seed 42.")
    parser.add_argument("train_dir", help="Folder of abra_training_00XX.h5 files.")
    parser.add_argument("valid_dir", help="Folder of abra_validation_00XX.h5 files.")
    parser.add_argument(
        "-m",
        "--denoising_model",
        required=True,
        choices=sorted(CLASSICAL | DEEP),
        help="Model to run.",
    )
    parser.add_argument(
        "file_range",
        nargs="?",
        type=parse_range,
        default=None,
        help="Inclusive file numbers, e.g. 0-3. Omit for default bands/whole-set.",
    )
    parser.add_argument("--output_dir", "-o", default=None, help="Output folder for models and denoised files.")
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Shared RNG seed for all models (default: {DEFAULT_SEED}). Band runs use seed+band_start.",
    )
    parser.add_argument("--scores_csv", default="results/scores.csv", help="Shared scores CSV.")
    parser.add_argument("--window_size", type=int, default=100, help="Window for mavg/savgol.")
    parser.add_argument("--savgol_order", type=int, default=11, help="Polynomial order for savgol.")
    parser.add_argument(
        "--infer_only",
        action="store_true",
        help="Skip training; load existing .pth checkpoints and resume denoising/scoring.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip training for a band when its checkpoint is already in the output folder.",
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=SAMPLE_SIZE,
        help=(
            "Keep 1/sample_size of the training windows. "
            f"Default {SAMPLE_SIZE} is 5000 windows/file. The 1-day subsample uses 100 (500 windows/file)."
        ),
    )
    parser.add_argument(
        "--second_stride",
        type=int,
        default=1,
        help="Denoise and score every Nth second of each validation file. Default 1 keeps all 200 seconds. The 1-day subsample uses 10.",
    )
    args = parser.parse_args()
    if args.sample_size < 1:
        raise SystemExit("--sample_size must be >= 1")
    if not 1 <= args.second_stride <= SECONDS_PER_FILE:
        raise SystemExit(f"--second_stride must be between 1 and {SECONDS_PER_FILE}")

    model_key = args.denoising_model
    label = MODEL_LABELS[model_key]
    output_dir = args.output_dir or OUTPUT_DIRS[model_key]
    os.makedirs(output_dir, exist_ok=True)
    require_gpu(model_key in DEEP)
    log(f"shared base seed {args.seed} (band seed = {args.seed} + band_start)")
    if args.sample_size != SAMPLE_SIZE or args.second_stride != 1:
        input_size = segment_size(model_key)
        n_windows = MAX_INDEX // (args.sample_size * input_size)
        n_seconds = len(range(0, SECONDS_PER_FILE, args.second_stride))
        log(
            f"subsample: {n_windows} train windows/file (sample_size={args.sample_size}), "
            f"{n_seconds} validation seconds/file (stride={args.second_stride})"
        )

    scores_path = os.path.join(output_dir, "csv", "scores.csv")
    local_rows = []

    def save_rows(rows):
        write_report(scores_path, rows)
        upsert_shared_scores(args.scores_csv, rows)

    ranges = [args.file_range] if args.file_range is not None else default_ranges(model_key)
    for start, end in ranges:
        indexes = list(range(start, end + 1))
        # Same scheme as PUNet/FCNet: seed + band_start so windows match across models.
        seed = args.seed + start
        checkpoint = os.path.join(output_dir, f"{label}_{start}_{end + 1}.pth")
        band_infer = args.infer_only or (args.resume and os.path.isfile(checkpoint))
        if band_infer and not args.infer_only:
            log(f"resume: reusing {os.path.basename(checkpoint)}")
        log(f"=== {label} band {start}-{end} | seed {seed} ===")
        n_params, sampling_frequency, input_size, fine, coarse = run_range(
            model_key,
            args.train_dir,
            args.valid_dir,
            indexes,
            output_dir,
            seed,
            args.window_size,
            args.savgol_order,
            infer_only=band_infer,
            sample_size=args.sample_size,
            second_stride=args.second_stride,
        )
        row = score_row(label, f"{start}-{end}", input_size, sampling_frequency, n_params, fine, coarse)
        local_rows.append(row)
        save_rows(local_rows)

    log(f"done {label}")


if __name__ == "__main__":
    main()
