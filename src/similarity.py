"""Module tính độ tương đồng giữa các vector đặc trưng âm thanh.

Hỗ trợ:
- Cosine Similarity (độ tương đồng hướng vector, phù hợp với bộ MFCC/phổ).
- Euclidean Distance trên vector z-score.
- Có thể chọn bộ đặc trưng A (24d), B (78d), C (17d) hoặc D (119d).
- Chuẩn hóa z-score nhất quán bằng mean/std từ CSDL.
"""
from __future__ import annotations

import numpy as np

EPS = float(np.finfo(float).eps)


def zscore_normalize(
    matrix: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
) -> np.ndarray:
    """Chuẩn hóa z-score cho ma trận (N × dim) hoặc vector (dim,) bằng mean/std từ CSDL.

    Các chiều có std ≈ 0 được giữ nguyên (không phân biệt được) thay vì chia 0.
    """
    safe_std = np.where(stds < EPS, 1.0, stds)
    return (matrix - means) / safe_std


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Tính cosine similarity giữa vector query (dim,) và ma trận (N × dim).

    Trả về mảng (N,) giá trị trong [-1, 1]; 1 = giống nhất.
    """
    q_norm = query / (np.linalg.norm(query) + EPS)
    m_norms = np.linalg.norm(matrix, axis=1, keepdims=True) + EPS
    m_normalized = matrix / m_norms
    return m_normalized @ q_norm  # (N,)


def euclidean_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Tính độ tương đồng Euclidean = 1 / (1 + distance).

    Trả về mảng (N,) giá trị trong (0, 1]; 1 = giống nhất (khoảng cách = 0).
    """
    diff = matrix - query  # broadcasting (N × dim)
    distances = np.sqrt(np.sum(diff ** 2, axis=1))  # (N,)
    return 1.0 / (1.0 + distances)


def compute_similarity(
    query_vec: np.ndarray,
    db_matrix: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    metric: str = "cosine",
) -> np.ndarray:
    """Chuẩn hóa z-score rồi tính độ tương đồng.

    Args:
        query_vec : Vector đặc trưng thô của file truy vấn (dim,).
        db_matrix : Ma trận đặc trưng thô của toàn CSDL (N × dim).
        means     : Mean từng chiều từ normalization_stats (dim,).
        stds      : Std từng chiều từ normalization_stats (dim,).
        metric    : 'cosine' hoặc 'euclidean'.

    Returns:
        scores (N,) giá trị trong [0, 1] giảm dần theo thứ tự giống nhất.
    """
    db_z = zscore_normalize(db_matrix, means, stds)
    q_z = zscore_normalize(query_vec, means, stds)

    if metric == "cosine":
        scores = cosine_similarity(q_z, db_z)
        # Chuyển từ [-1,1] sang [0,1]
        scores = (scores + 1.0) / 2.0
    elif metric == "euclidean":
        scores = euclidean_similarity(q_z, db_z)
    else:
        raise ValueError(f"metric phải là 'cosine' hoặc 'euclidean', nhận được: {metric!r}")

    return scores.astype(np.float64)


def get_top_k(
    scores: np.ndarray,
    meta_df,
    k: int = 5,
    exclude_self: bool = False,
    query_audio_id: int | None = None,
) -> list[dict]:
    """Trả về Top-K kết quả xếp giảm dần theo điểm tương đồng."""
    sorted_idx = np.argsort(scores)[::-1]
    results = []
    rank = 1
    for idx in sorted_idx:
        if exclude_self and query_audio_id is not None:
            if int(meta_df.iloc[idx]["audio_id"]) == query_audio_id:
                continue
        row = meta_df.iloc[idx]
        results.append(
            {
                "rank": rank,
                "audio_id": int(row["audio_id"]),
                "file_path": str(row["file_path"]),
                "filename": str(row["filename"]),
                "instrument": str(row["instrument"]),
                "family": str(row.get("family", "")),
                "similarity_score": float(scores[idx]),
                "similarity_pct": round(float(scores[idx]) * 100, 2),
            }
        )
        rank += 1
        if rank > k:
            break
    return results


def per_group_distances(
    query_vec: np.ndarray,
    db_matrix: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    sizes: tuple[int, int, int] = (24, 78, 17),
) -> np.ndarray:
    """Tính khoảng cách Euclidean z-score theo từng nhóm A, B, C cho các ứng viên.

    Returns:
        Ma trận (N × 3) khoảng cách theo từng nhóm A, B, C.
    """
    q_z = zscore_normalize(query_vec, means, stds)
    db_z = zscore_normalize(db_matrix, means, stds)
    a_end = sizes[0]
    b_end = a_end + sizes[1]
    result = np.zeros((db_matrix.shape[0], 3), dtype=np.float64)
    for g_idx, (s, e) in enumerate([(0, a_end), (a_end, b_end), (b_end, b_end + sizes[2])]):
        result[:, g_idx] = np.sqrt(np.sum((db_z[:, s:e] - q_z[s:e]) ** 2, axis=1))
    return result
