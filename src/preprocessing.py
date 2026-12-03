"""Tiền xử lý tín hiệu âm thanh trước khi trích xuất đặc trưng.

Chuẩn hóa theo thiết kế ở Mục 1.7 và Mục 2.2 của báo cáo:
- Đọc audio về mono, tần số lấy mẫu 22.050 Hz.
- Cắt khoảng lặng đầu/cuối (trim với top_db=40).
- Tùy chọn giới hạn độ dài tối đa (mặc định giữ từ đầu sau khi trim để bảo toàn pha khởi âm attack).
- Tùy chọn chuẩn hóa biên độ đỉnh (peak normalization) để giảm sai khác âm lượng giữa các nguồn thu.
- Đệm 0 nếu tín hiệu ngắn hơn N_FFT (2048 mẫu).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

TARGET_SR = 22_050
N_FFT = 2_048
TOP_DB = 40.0
SHORT_THRESHOLD_SEC = 0.5
LONG_THRESHOLD_SEC = 5.0
EPS = float(np.finfo(float).eps)


@dataclass(frozen=True)
class PreprocessInfo:
    """Thông tin tóm tắt quá trình tiền xử lý của một tệp âm thanh."""

    raw_duration_sec: float
    processed_duration_sec: float
    sample_rate: int
    was_trimmed: bool
    was_truncated: bool
    was_padded: bool
    is_short: bool
    is_long: bool


def inspect_audio_file(audio_path: str | Path) -> dict[str, float | int]:
    """Đọc nhanh thông số kỹ thuật của file âm thanh bằng soundfile."""
    info = sf.info(str(audio_path))
    duration = float(info.frames / info.samplerate) if info.samplerate else 0.0
    return {
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "frames": int(info.frames),
        "duration_sec": round(duration, 4),
    }


def preprocess_audio(
    audio_path: str | Path,
    sr: int = TARGET_SR,
    top_db: float = TOP_DB,
    trim_silence: bool = True,
    max_duration_sec: float | None = LONG_THRESHOLD_SEC,
    normalize_peak: bool = True,
    min_samples: int = N_FFT,
) -> tuple[np.ndarray, int, PreprocessInfo]:
    """Tải và tiền xử lý một tệp âm thanh về dạng sẵn sàng trích xuất đặc trưng."""
    y, loaded_sr = librosa.load(str(audio_path), sr=sr, mono=True)
    raw_duration = float(y.size / loaded_sr) if loaded_sr else 0.0

    was_trimmed = False
    if trim_silence and y.size > 0:
        trimmed, _ = librosa.effects.trim(y, top_db=top_db)
        if trimmed.size > 0:
            was_trimmed = trimmed.size < y.size
            y = trimmed

    was_truncated = False
    if max_duration_sec is not None and max_duration_sec > 0:
        max_samples = int(max_duration_sec * loaded_sr)
        if y.size > max_samples:
            # Giữ phần đầu sau khi trim để bảo toàn cả pha khởi âm (attack) lẫn pha duy trì (sustain).
            y = y[:max_samples]
            was_truncated = True

    if normalize_peak and y.size > 0:
        peak = float(np.max(np.abs(y)))
        if peak > EPS:
            y = y / peak

    was_padded = False
    if y.size < min_samples:
        y = np.pad(y, (0, min_samples - y.size))
        was_padded = True

    processed_duration = float(y.size / loaded_sr) if loaded_sr else 0.0
    info = PreprocessInfo(
        raw_duration_sec=round(raw_duration, 4),
        processed_duration_sec=round(processed_duration, 4),
        sample_rate=int(loaded_sr),
        was_trimmed=was_trimmed,
        was_truncated=was_truncated,
        was_padded=was_padded,
        is_short=raw_duration < SHORT_THRESHOLD_SEC,
        is_long=raw_duration > LONG_THRESHOLD_SEC,
    )
    return y.astype(np.float32, copy=False), int(loaded_sr), info
