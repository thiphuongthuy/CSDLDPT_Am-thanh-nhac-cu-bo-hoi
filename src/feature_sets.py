"""Trích xuất các bộ đặc trưng âm thanh A, B, C, D trong Bảng 1 và 2.

Ví dụ:
    python src/feature_sets.py --input dataset_raw --output data/features_d.csv --set D

Mỗi hàng của CSV là một tệp âm thanh. Bộ A/B/C/D lần lượt có 24/78/17/119
chiều (không tính hai cột ``file_path`` và ``instrument``).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

from src.preprocessing import PreprocessInfo, preprocess_audio

SR = 22_050
N_FFT = 2_048
HOP_LENGTH = 512
N_MFCC = 13
EPS = np.finfo(float).eps


def _finite_mean(values: np.ndarray) -> float:
    """Trung bình an toàn cho dãy có thể có NaN (như f0 của pYIN)."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else 0.0


def _mean_std(values: np.ndarray, prefix: str) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return {
        f"{prefix}_mean": float(values.mean()) if values.size else 0.0,
        f"{prefix}_std": float(values.std()) if values.size else 0.0,
    }


def _attack_log_time(rms: np.ndarray, sr: int) -> float:
    """LAT = log10(thời gian đường bao RMS đi từ 10% đến 90% đỉnh)."""
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak <= EPS:
        return 0.0
    start = int(np.flatnonzero(rms >= 0.10 * peak)[0])
    stop = int(np.flatnonzero(rms >= 0.90 * peak)[0])
    attack_seconds = max((stop - start) * HOP_LENGTH / sr, EPS)
    return float(np.log10(attack_seconds))


def _temporal_centroid(rms: np.ndarray, sr: int) -> float:
    """Temporal centroid, tính trên đường bao RMS và trả về đơn vị giây."""
    times = librosa.frames_to_time(np.arange(rms.size), sr=sr, hop_length=HOP_LENGTH)
    return float(np.dot(times, rms) / (np.sum(rms) + EPS))


def _delta(matrix: np.ndarray, order: int) -> np.ndarray:
    """Delta an toàn cả với audio cực ngắn (librosa yêu cầu cửa sổ lẻ)."""
    frames = matrix.shape[1]
    width = min(9, frames if frames % 2 else frames - 1)
    if width < 3:
        return np.zeros_like(matrix)
    return librosa.feature.delta(matrix, order=order, width=width)


def _harmonic_features(y: np.ndarray, sr: int, f0: np.ndarray) -> dict[str, float]:
    """Tính H2--H10, OER, tristimulus, inharmonicity và HNR.

    Biên độ các hài được lấy tại các đỉnh cục bộ gần n*f0 ở từng frame hữu
    thanh, sau đó trung bình theo thời gian. Cách này bền hơn lấy một frame
    duy nhất đối với nốt có vibrato.
    """
    harmonic, residual = librosa.effects.hpss(y)
    hnr = 10.0 * np.log10((np.mean(harmonic**2) + EPS) / (np.mean(residual**2) + EPS))
    stft = np.abs(librosa.stft(harmonic, n_fft=N_FFT, hop_length=HOP_LENGTH))
    frequencies = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    usable = min(stft.shape[1], f0.size)
    amplitudes: list[np.ndarray] = []
    deviations: list[float] = []

    for frame in range(usable):
        base = f0[frame]
        if not np.isfinite(base) or base <= 0:
            continue
        spectrum = stft[:, frame]
        current = np.zeros(10, dtype=float)
        for order in range(1, 11):
            expected = order * base
            if expected >= frequencies[-1]:
                continue
            # Tìm đỉnh trong cửa sổ +/- 3% quanh vị trí hài lý thuyết.
            candidates = np.flatnonzero(np.abs(frequencies - expected) <= 0.03 * expected)
            if not candidates.size:
                continue
            index = candidates[np.argmax(spectrum[candidates])]
            current[order - 1] = spectrum[index]
            deviations.append(abs(frequencies[index] - expected) * current[order - 1] ** 2)
        amplitudes.append(current)

    if amplitudes:
        a = np.mean(amplitudes, axis=0)
    else:
        a = np.zeros(10, dtype=float)
    total = float(np.sum(a)) + EPS
    energy = a**2
    # `amplitudes` chứa tất cả các frame; dùng tổng năng lượng cùng tập frame
    # với `deviations` để inharmonicity không phụ thuộc số frame của audio.
    all_energy = float(np.sum(np.asarray(amplitudes) ** 2)) if amplitudes else 0.0
    odd = float(np.sum(energy[[2, 4, 6, 8]]))
    even = float(np.sum(energy[[1, 3, 5, 7]]))

    result = {
        # Hn là dB tương đối so với H1, như công thức trong bảng.
        f"h{order}_db": float(20 * np.log10((a[order - 1] + EPS) / (a[0] + EPS)))
        for order in range(2, 11)
    }
    result.update(
        oer=float(odd / (even + EPS)),
        tristimulus_t1=float(a[0] / total),
        tristimulus_t2=float(np.sum(a[1:4]) / total),
        tristimulus_t3=float(np.sum(a[4:]) / total),
        # Công thức chuẩn: tổng |fn-nf0| có trọng số An^2, chuẩn hoá 2/f0.
        inharmonicity=float(2 * np.sum(deviations) / ((all_energy + EPS) * (_finite_mean(f0) + EPS))),
        hnr_db=float(hnr),
    )
    return result


def extract_feature_sets_from_array(y: np.ndarray, sr: int = SR) -> dict[str, dict[str, float]]:
    """Trích xuất và trả về bốn bộ A, B, C, D từ tín hiệu âm thanh đã tiền xử lý."""
    if y.size < N_FFT:
        y = np.pad(y, (0, max(0, N_FFT - y.size)))

    spectrum = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    rms = librosa.feature.rms(S=spectrum)[0]
    frame_features = {
        "zcr": librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)[0],
        "rms": rms,
        "spectral_centroid": librosa.feature.spectral_centroid(S=spectrum, sr=sr)[0],
        "spectral_bandwidth": librosa.feature.spectral_bandwidth(S=spectrum, sr=sr)[0],
        "spectral_rolloff": librosa.feature.spectral_rolloff(S=spectrum, sr=sr)[0],
        "spectral_flatness": librosa.feature.spectral_flatness(S=spectrum)[0],
        "spectral_flux": np.sqrt(np.sum(np.diff(spectrum, axis=1) ** 2, axis=0)),
    }

    set_a = {key: value for name, values in frame_features.items() for key, value in _mean_std(values, name).items()}
    contrast = librosa.feature.spectral_contrast(S=spectrum, sr=sr)  # mặc định 6 bands => 7 giá trị
    set_a.update({f"spectral_contrast_band_{band + 1}_mean": float(value)
                  for band, value in enumerate(np.mean(contrast, axis=1))})
    set_a.update(
        attack_log_time=_attack_log_time(rms, sr),
        temporal_centroid_s=_temporal_centroid(rms, sr),
        crest_factor=float(np.max(np.abs(y)) / (np.sqrt(np.mean(y**2)) + EPS)),
    )

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    delta = _delta(mfcc, order=1)
    delta2 = _delta(mfcc, order=2)
    set_b: dict[str, float] = {}
    for group, matrix in (("mfcc", mfcc), ("delta_mfcc", delta), ("delta2_mfcc", delta2)):
        for coefficient, values in enumerate(matrix, start=1):
            set_b.update(_mean_std(values, f"{group}_{coefficient:02d}"))

    f0, _, _ = librosa.pyin(y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
                             sr=sr, frame_length=N_FFT, hop_length=HOP_LENGTH)
    set_c = _mean_std(f0, "f0_hz")
    set_c.update(_harmonic_features(y, sr, f0))

    # Các assert biến sai lệch so với Bảng 2 thành lỗi rõ ràng khi bảo trì.
    assert len(set_a) == 24, len(set_a)
    assert len(set_b) == 78, len(set_b)
    assert len(set_c) == 17, len(set_c)
    return {"A": set_a, "B": set_b, "C": set_c, "D": set_a | set_b | set_c}


def extract_feature_sets_with_info(
    audio_path: str | Path,
    max_duration_sec: float | None = 5.0,
    normalize_peak: bool = True,
) -> tuple[dict[str, dict[str, float]], PreprocessInfo]:
    """Tiền xử lý và trích xuất 4 bộ A, B, C, D kèm thông tin tiền xử lý."""
    y, sr, info = preprocess_audio(
        audio_path,
        sr=SR,
        max_duration_sec=max_duration_sec,
        normalize_peak=normalize_peak,
        min_samples=N_FFT,
    )
    return extract_feature_sets_from_array(y, sr), info


def extract_feature_sets(audio_path: str | Path) -> dict[str, dict[str, float]]:
    """Trích xuất và trả về bốn bộ A, B, C, D cho một tệp âm thanh."""
    sets, _ = extract_feature_sets_with_info(audio_path)
    return sets


def extract_dataset(input_dir: Path, output_file: Path, feature_set: str) -> None:
    """Ghi CSV một hàng/tệp; nhãn nhạc cụ lấy từ thư mục con đầu tiên."""
    extensions = {".wav", ".flac", ".mp3", ".ogg"}
    files = sorted(path for path in input_dir.rglob("*") if path.suffix.lower() in extensions)
    if not files:
        raise FileNotFoundError(f"Không có tệp âm thanh trong: {input_dir}")
    rows = []
    for index, audio_path in enumerate(files, start=1):
        relative = audio_path.relative_to(input_dir)
        row = {"file_path": str(relative), "instrument": relative.parts[0] if len(relative.parts) > 1 else "unknown"}
        row.update(extract_feature_sets(audio_path)[feature_set])
        rows.append(row)
        print(f"[{index}/{len(files)}] {relative}")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_file, index=False)
    print(f"Đã ghi {len(rows)} hàng, bộ {feature_set} ({len(rows[0]) - 2} chiều): {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trích xuất feature sets A/B/C/D cho phân loại nhạc cụ")
    parser.add_argument("--input", type=Path, required=True, help="Thư mục audio (mỗi nhạc cụ một thư mục con)")
    parser.add_argument("--output", type=Path, required=True, help="Đường dẫn CSV đầu ra")
    parser.add_argument("--set", choices=("A", "B", "C", "D"), default="D", dest="feature_set")
    args = parser.parse_args()
    extract_dataset(args.input, args.output, args.feature_set)
