"""Trích xuất 20 đặc trưng audio. Chạy: python src/feature_extraction.py --input dataset_raw --output data/features"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd

SR, N_FFT, HOP, N_MELS, N_MFCC, EPS = 22050, 2048, 512, 128, 20, 1e-10


def mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float).ravel()
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if len(values) else 0.0


def f0_values(y: np.ndarray, sr: int) -> np.ndarray:
    f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
                             sr=sr, frame_length=N_FFT, hop_length=HOP)
    return f0[np.isfinite(f0)]


def harmonic_values(y: np.ndarray, sr: int, f0: np.ndarray) -> tuple[float, float, np.ndarray, float]:
    """HNR, harmonic energy, 10 tỷ lệ harmonic và inharmonicity."""
    harmonic, noise = librosa.effects.hpss(y)
    h_energy, n_energy = float(np.mean(harmonic**2)), float(np.mean(noise**2))
    hnr = float(10 * np.log10((h_energy + EPS) / (n_energy + EPS)))
    distribution = np.zeros(10, dtype=np.float32)
    if not len(f0):
        return hnr, h_energy, distribution, 0.0
    base = float(np.median(f0))
    pitches, magnitudes = librosa.piptrack(y=harmonic, sr=sr, n_fft=N_FFT, hop_length=HOP)
    error = weight_sum = 0.0
    for order in range(1, 11):
        expected = order * base
        mask = np.abs(pitches - expected) <= expected * .03
        selected_pitch, selected_magnitude = pitches[mask], magnitudes[mask]
        distribution[order - 1] = np.sum(selected_magnitude**2)
        weight = float(np.sum(selected_magnitude))
        if weight:
            observed = float(np.sum(selected_pitch * selected_magnitude) / weight)
            error += weight * abs(observed - expected) / expected
            weight_sum += weight
    distribution /= float(np.sum(distribution) + EPS)
    return hnr, h_energy, distribution, error / (weight_sum + EPS)


def adsr(envelope: np.ndarray, sr: int) -> tuple[float, float, float, float]:
    """Ước lượng Attack, Decay, Sustain, Release (giây) từ RMS envelope."""
    maximum = float(np.max(envelope)) if len(envelope) else 0.0
    if maximum <= EPS:
        return 0., 0., 0., 0.
    attack_end, peak = int(np.argmax(envelope >= .9 * maximum)), int(np.argmax(envelope))
    low = np.flatnonzero(envelope[peak:] <= .7 * maximum)
    sustain_start = peak + int(low[0]) if len(low) else peak
    active = np.flatnonzero(envelope >= .1 * maximum)
    end = int(active[-1]) if len(active) else len(envelope) - 1
    scale = HOP / sr
    return (attack_end * scale, max(sustain_start - attack_end, 0) * scale,
            max(end - sustain_start, 0) * scale, max(len(envelope) - 1 - end, 0) * scale)


def extract_20_features(audio_path: str | Path) -> dict[str, np.ndarray | float]:
    """Trả về đúng 20 keys tương ứng với 20 feature trong bảng yêu cầu."""
    y, sr = librosa.load(audio_path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=40)
    if not len(y):
        y = np.zeros(N_FFT, dtype=np.float32)
    spectrum = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    envelope = librosa.feature.rms(S=spectrum)[0]
    f0 = f0_values(y, sr)
    pitch = librosa.hz_to_midi(f0) if len(f0) else np.empty(0)
    mel = librosa.feature.melspectrogram(S=spectrum**2, sr=sr, n_mels=N_MELS)
    mel_db = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=N_MFCC).astype(np.float32)
    delta = librosa.feature.delta(mfcc).astype(np.float32)
    hnr, h_energy, h_dist, inharmonicity = harmonic_values(y, sr, f0)
    attack, decay, sustain, release = adsr(envelope, sr)
    return {
        "f0": f0.astype(np.float32), "pitch": pitch.astype(np.float32),
        "spectral_centroid": librosa.feature.spectral_centroid(S=spectrum, sr=sr).astype(np.float32),
        "spectral_bandwidth": librosa.feature.spectral_bandwidth(S=spectrum, sr=sr).astype(np.float32),
        "spectral_rolloff": librosa.feature.spectral_rolloff(S=spectrum, sr=sr).astype(np.float32),
        "spectral_flatness": librosa.feature.spectral_flatness(S=spectrum).astype(np.float32),
        "hnr": hnr, "harmonic_energy": h_energy, "harmonic_distribution": h_dist,
        "inharmonicity": inharmonicity, "mfcc": mfcc, "delta_mfcc": delta,
        "attack": attack, "decay": decay, "sustain": sustain, "release": release,
        "envelope": envelope.astype(np.float32), "rms_energy": mean(envelope),
        "zero_crossing_rate": mean(librosa.feature.zero_crossing_rate(y, hop_length=HOP)),
        "mel_spectrogram": mel_db,
    }


def csv_row(features: dict[str, np.ndarray | float], relative: Path) -> dict[str, Any]:
    """CSV dùng mean cho feature có nhiều frame; .npz giữ dữ liệu gốc."""
    result: dict[str, Any] = {"file_path": str(relative),
                              "instrument": relative.parts[0] if len(relative.parts) > 1 else "unknown"}
    for name, value in features.items():
        result[name] = value if np.isscalar(value) else mean(value)
    result["mel_spectrogram_file"] = str(relative.with_suffix(".npz"))
    result.pop("mel_spectrogram")
    return result


def extract_dataset(input_dir: Path, output_dir: Path) -> None:
    extensions = {".wav", ".mp3", ".flac", ".ogg"}
    files = sorted(path for path in input_dir.rglob("*") if path.suffix.lower() in extensions)
    if not files:
        raise FileNotFoundError(f"Không tìm thấy file âm thanh trong {input_dir}")
    feature_root, rows = output_dir / "features", []
    for index, audio_path in enumerate(files, 1):
        relative = audio_path.relative_to(input_dir)
        features = extract_20_features(audio_path)
        saved = feature_root / relative.with_suffix(".npz")
        saved.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(saved, **features)
        rows.append(csv_row(features, relative))
        print(f"[{index}/{len(files)}] {relative}")
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "audio_features.csv", index=False)
    print(f"\nĐã lưu: {output_dir / 'audio_features.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trích xuất 20 đặc trưng audio")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extract_dataset(args.input, args.output)
