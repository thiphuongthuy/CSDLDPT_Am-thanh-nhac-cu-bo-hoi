"""Script nạp toàn bộ dataset_raw vào CSDL SQLite.

Chạy:
    python scripts/ingest_to_db.py

Chạy với tùy chọn:
    python scripts/ingest_to_db.py --input dataset_raw --db data/wind_instruments.db --resume
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Thêm project root vào path khi chạy từ bên ngoài src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.database import (
    get_db_summary,
    init_db,
    recompute_normalization_stats,
    save_feature_definitions,
    upsert_audio_record,
    get_connection,
)
from src.feature_sets import extract_feature_sets_from_array, SR
from src.preprocessing import inspect_audio_file, preprocess_audio

DRONE_FILES = {"drone_G2_1.wav", "drone_G3_3.wav"}
EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}


def _get_existing_paths(db_path: Path) -> set[str]:
    """Trả về tập file_path đã có trong CSDL để hỗ trợ --resume."""
    with get_connection(db_path) as conn:
        rows = conn.execute("SELECT file_path FROM audio_files").fetchall()
    return {r["file_path"] for r in rows}


def ingest(input_dir: Path, db_path: Path, resume: bool = False) -> None:
    t_start = time.time()
    print(f"[init] Khởi tạo CSDL: {db_path}")
    init_db(db_path)

    files = sorted(p for p in input_dir.rglob("*") if p.suffix.lower() in EXTENSIONS)
    if not files:
        raise FileNotFoundError(f"Không tìm thấy file âm thanh trong: {input_dir}")

    # Nạp file đầu tiên để lấy tên các đặc trưng và lưu feature_definitions
    print(f"[info] Tổng: {len(files)} file | Resume mode: {resume}")
    sample_y, sample_sr, _ = preprocess_audio(files[0], sr=SR)
    sample_sets = extract_feature_sets_from_array(sample_y, sample_sr)
    names_a = list(sample_sets["A"].keys())
    names_b = list(sample_sets["B"].keys())
    names_c = list(sample_sets["C"].keys())
    with get_connection(db_path) as conn:
        save_feature_definitions(conn, names_a, names_b, names_c)
    print(f"[info] Lưu {len(names_a)+len(names_b)+len(names_c)} chiều đặc trưng vào feature_definitions")

    existing = _get_existing_paths(db_path) if resume else set()
    success, skipped, errors = 0, 0, 0

    for idx, audio_path in enumerate(files, 1):
        relative = audio_path.relative_to(input_dir)
        rel_str = str(relative)
        parts = relative.parts

        # Nếu resume và đã tồn tại thì bỏ qua
        if resume and rel_str in existing:
            skipped += 1
            if idx % 50 == 0:
                print(f"  [{idx}/{len(files)}] (skip) {rel_str}")
            continue

        instrument = parts[0] if len(parts) > 1 else "unknown"
        is_drone = audio_path.name in DRONE_FILES

        try:
            tech = inspect_audio_file(audio_path)
            y, sr, prep_info = preprocess_audio(audio_path, sr=SR)
            sets = extract_feature_sets_from_array(y, sr)
            vec_a = list(sets["A"].values())
            vec_b = list(sets["B"].values())
            vec_c = list(sets["C"].values())

            with get_connection(db_path) as conn:
                upsert_audio_record(
                    conn,
                    file_path=rel_str,
                    filename=audio_path.name,
                    instrument=instrument,
                    raw_duration_sec=prep_info.raw_duration_sec,
                    processed_duration_sec=prep_info.processed_duration_sec,
                    sample_rate=int(tech["sample_rate"]),
                    channels=int(tech["channels"]),
                    is_short=prep_info.is_short,
                    is_long=prep_info.is_long,
                    is_drone=is_drone,
                    vec_a=vec_a,
                    vec_b=vec_b,
                    vec_c=vec_c,
                )
            success += 1
            if idx % 10 == 0 or idx == len(files):
                elapsed = time.time() - t_start
                eta = (elapsed / idx) * (len(files) - idx) if idx > 0 else 0
                print(
                    f"  [{idx}/{len(files)}] {rel_str} "
                    f"| ok={success} err={errors} skip={skipped} "
                    f"| elapsed={elapsed:.0f}s ETA={eta:.0f}s"
                )
        except Exception as exc:
            errors += 1
            print(f"  [{idx}/{len(files)}] LỖI {rel_str}: {exc}")

    print("\n[stats] Tính lại normalization_stats...")
    recompute_normalization_stats(db_path)

    summary = get_db_summary(db_path)
    elapsed_total = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"HOÀN THÀNH NẠPMFCC DỮ LIỆU ({elapsed_total:.1f}s)")
    print(f"  Tổng file trong DB : {summary['total_files']}")
    print(f"  Có vector đặc trưng: {summary['total_features']}")
    print(f"  Nhạc cụ           : {summary['total_instruments']}")
    print(f"  Nạp thành công    : {success}")
    print(f"  Đã có (bỏ qua)    : {skipped}")
    print(f"  Lỗi               : {errors}")
    print(f"{'='*60}")
    print("\nThống kê theo nhạc cụ:")
    for row in summary["by_instrument"]:
        print(
            f"  {row['instrument']:15s} | {row['family']:40s} | "
            f"{row['count']:3d} file | avg={row['avg_sec']:.2f}s "
            f"| short={row['short_count']} long={row['long_count']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nạp đặc trưng âm thanh vào CSDL SQLite")
    parser.add_argument("--input", type=Path, default=Path("dataset_raw"),
                        help="Thư mục dataset_raw")
    parser.add_argument("--db", type=Path, default=Path("data/wind_instruments.db"),
                        help="Đường dẫn file SQLite đầu ra")
    parser.add_argument("--resume", action="store_true",
                        help="Bỏ qua file đã nạp (tăng tốc khi chạy lại)")
    args = parser.parse_args()
    ingest(args.input, args.db, resume=args.resume)
