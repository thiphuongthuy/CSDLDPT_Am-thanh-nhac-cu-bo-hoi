"""Pipeline tìm kiếm âm thanh tương đồng.

Đầu vào : đường dẫn file âm thanh (.wav/.mp3/.flac/.ogg).
Đầu ra  : Top-5 file giống nhất từ CSDL, xếp giảm dần theo độ tương đồng,
           kèm đầy đủ dữ liệu trung gian (giá trị đặc trưng thô, z-score,
           khoảng cách theo từng nhóm A/B/C) để phục vụ báo cáo mục 4b.

Ví dụ:
    python src/search.py --query "dataset_raw/Flute/Flute_001.wav" --set D --metric cosine --top 5
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.database import (
    DEFAULT_DB_PATH,
    load_feature_matrix,
    load_normalization_stats,
    log_query,
)
from src.feature_sets import SR, extract_feature_sets_from_array
from src.preprocessing import inspect_audio_file, preprocess_audio
from src.similarity import (
    compute_similarity,
    get_top_k,
    per_group_distances,
    zscore_normalize,
)


@dataclass
class SearchResult:
    """Kết quả đầy đủ của một lần truy vấn."""

    query_path: str
    feature_set: str
    metric: str
    raw_duration_sec: float
    processed_duration_sec: float
    sample_rate: int
    query_vec_raw: np.ndarray
    query_vec_zscore: np.ndarray
    feature_names: list[str]
    top_k: list[dict[str, Any]]
    group_distances: np.ndarray | None = field(default=None)

    @property
    def top1(self) -> dict[str, Any] | None:
        return self.top_k[0] if self.top_k else None

    def print_summary(self) -> None:
        print(f"\n{'='*70}")
        print(f"KẾT QUẢ TÌM KIẾM: {Path(self.query_path).name}")
        print(f"  Bộ đặc trưng : {self.feature_set} ({len(self.query_vec_raw)} chiều)")
        print(f"  Độ đo        : {self.metric}")
        print(f"  Độ dài raw   : {self.raw_duration_sec:.3f}s → processed: {self.processed_duration_sec:.3f}s")
        print(f"\nTop-{len(self.top_k)} kết quả giống nhất:")
        header = f"  {'Hạng':>4} | {'Nhạc cụ':15} | {'Tương đồng':>10} | Tên file"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for r in self.top_k:
            print(
                f"  #{r['rank']:>3} | {r['instrument']:15} | "
                f"{r['similarity_pct']:>9.2f}% | {r['filename']}"
            )
        if self.group_distances is not None:
            print(f"\nKhoảng cách z-score theo nhóm (Top-{len(self.top_k)}):")
            print(f"  {'Hạng':>4} | {'Nhạc cụ':15} | {'d(A) 24d':>8} | {'d(B) 78d':>8} | {'d(C) 17d':>8}")
            print("  " + "-" * 60)
            for i, r in enumerate(self.top_k):
                if i < len(self.group_distances):
                    da, db, dc = self.group_distances[i]
                    print(
                        f"  #{r['rank']:>3} | {r['instrument']:15} | "
                        f"{da:8.3f} | {db:8.3f} | {dc:8.3f}"
                    )
        print(f"{'='*70}\n")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "query_path": self.query_path,
            "feature_set": self.feature_set,
            "metric": self.metric,
            "raw_duration_sec": self.raw_duration_sec,
            "processed_duration_sec": self.processed_duration_sec,
            "sample_rate": self.sample_rate,
            "feature_names": self.feature_names,
            "query_vec_raw": self.query_vec_raw.tolist(),
            "query_vec_zscore": self.query_vec_zscore.tolist(),
            "top_k": self.top_k,
        }
        if self.group_distances is not None:
            d["group_distances"] = self.group_distances.tolist()
        return d


def search(
    query_path: str | Path,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
    feature_set: str = "D",
    metric: str = "cosine",
    top_k: int = 5,
    exclude_self: bool = True,
    save_log: bool = True,
) -> SearchResult:
    """Tìm kiếm Top-K file âm thanh giống nhất với query_path từ CSDL."""
    t0 = time.time()
    query_path = Path(query_path)

    # 1. Tiền xử lý
    tech_info = inspect_audio_file(query_path)
    y, sr, prep_info = preprocess_audio(query_path, sr=SR)

    # 2. Trích xuất đặc trưng
    all_sets = extract_feature_sets_from_array(y, sr)
    vec_d_raw = list(all_sets["D"].values())

    if feature_set == "D":
        query_raw = np.array(vec_d_raw, dtype=np.float64)
    elif feature_set in ("A", "B", "C"):
        query_raw = np.array(list(all_sets[feature_set].values()), dtype=np.float64)
    else:
        raise ValueError(f"feature_set phải là A/B/C/D, nhận: {feature_set!r}")

    # 3. Tải ma trận CSDL và tham số chuẩn hóa
    meta_df, db_matrix, feat_names = load_feature_matrix(feature_set, db_path)
    means, stds, _ = load_normalization_stats(feature_set, db_path)

    # 4. Chuẩn hóa z-score query
    query_z = zscore_normalize(query_raw, means, stds)

    # 5. Tính điểm tương đồng
    scores = compute_similarity(query_raw, db_matrix, means, stds, metric=metric)

    # 6. Xác định audio_id để loại bỏ self nếu cần
    query_audio_id = None
    if exclude_self:
        matched = meta_df[meta_df["filename"] == query_path.name]
        if len(matched) == 1:
            query_audio_id = int(matched.iloc[0]["audio_id"])

    top_results = get_top_k(
        scores, meta_df, k=top_k,
        exclude_self=exclude_self,
        query_audio_id=query_audio_id,
    )

    # 7. Khoảng cách theo nhóm A/B/C (chỉ cho bộ D)
    group_dists = None
    if feature_set == "D" and top_results:
        query_raw_d = np.array(vec_d_raw, dtype=np.float64)
        meta_df_d, db_matrix_d, _ = load_feature_matrix("D", db_path)
        means_d, stds_d, _ = load_normalization_stats("D", db_path)
        top_indices = []
        for r in top_results:
            matched_rows = meta_df_d[meta_df_d["audio_id"] == r["audio_id"]]
            if len(matched_rows) > 0:
                top_indices.append(matched_rows.index[0])
        if top_indices:
            top_matrix = db_matrix_d[top_indices]
            group_dists = per_group_distances(query_raw_d, top_matrix, means_d, stds_d)

    elapsed = time.time() - t0

    result = SearchResult(
        query_path=str(query_path),
        feature_set=feature_set,
        metric=metric,
        raw_duration_sec=prep_info.raw_duration_sec,
        processed_duration_sec=prep_info.processed_duration_sec,
        sample_rate=int(tech_info["sample_rate"]),
        query_vec_raw=query_raw,
        query_vec_zscore=query_z,
        feature_names=feat_names,
        top_k=top_results,
        group_distances=group_dists,
    )

    if save_log and top_results:
        log_query(
            query_path=str(query_path),
            feature_set=feature_set,
            metric=metric,
            top1_instrument=top_results[0]["instrument"],
            top1_score=top_results[0]["similarity_score"],
            results=top_results,
            db_path=db_path,
        )

    print(
        f"[search] Hoàn tất ({elapsed:.2f}s) | {len(meta_df)} ứng viên "
        f"| Top-1: {top_results[0]['instrument'] if top_results else '?'} "
        f"({top_results[0]['similarity_pct']:.1f}%)"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tìm kiếm âm thanh tương đồng")
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--set", choices=("A", "B", "C", "D"), default="D", dest="feature_set")
    parser.add_argument("--metric", choices=("cosine", "euclidean"), default="cosine")
    parser.add_argument("--top", type=int, default=5, dest="top_k")
    parser.add_argument("--no-exclude-self", action="store_false", dest="exclude_self")
    args = parser.parse_args()

    result = search(
        args.query,
        db_path=args.db,
        feature_set=args.feature_set,
        metric=args.metric,
        top_k=args.top_k,
        exclude_self=args.exclude_self,
    )
    result.print_summary()
