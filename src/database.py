"""Hệ CSDL SQLite quản trị metadata và đặc trưng âm thanh nhạc cụ bộ hơi.

Lược đồ gồm 5 bảng:
1. instruments: Danh mục 13 nhạc cụ, họ nhạc cụ, cơ chế tạo âm, nguồn dữ liệu.
2. audio_files: Thông tin kỹ thuật của từng file WAV (khóa duy nhất là file_path).
3. feature_definitions: Danh mục 119 chiều đặc trưng (tên, nhóm A/B/C, thứ tự).
4. audio_features: Vector đặc trưng A (24), B (78), C (17) và D (119) cho từng file.
5. normalization_stats: Mean và Std của từng chiều đặc trưng để chuẩn hóa z-score.
6. query_logs: Nhật ký các lần truy vấn tìm kiếm tương đồng.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "wind_instruments.db"

INSTRUMENT_CATALOG: dict[str, tuple[str, str, str]] = {
    "Flute": ("Sáo (Woodwind - Flute)", "Thổi qua cạnh (edge tone)", "Philharmonia"),
    "Piccolo": ("Sáo (Woodwind - Flute)", "Thổi qua cạnh", "FreePats / VSCO2"),
    "Recorder": ("Sáo (Woodwind - Flute)", "Thổi qua cạnh (fipple)", "FreePats / VSCO2"),
    "Ocarina": ("Sáo hình bình (Vessel flute)", "Thổi qua cạnh vào khoang kín", "FreePats / VSCO2"),
    "Oboe": ("Lưỡi gà đôi (Double reed)", "Lưỡi gà đôi, ống côn", "Philharmonia"),
    "Bassoon": ("Lưỡi gà đôi (Double reed)", "Lưỡi gà đôi, ống côn dài", "Philharmonia"),
    "Clarinet": ("Lưỡi gà đơn (Single reed)", "Lưỡi gà đơn, ống trụ", "Philharmonia"),
    "Saxophone": ("Lưỡi gà đơn (Single reed)", "Lưỡi gà đơn, ống côn", "Philharmonia"),
    "Bagpipes": ("Lưỡi gà + túi hơi", "Túi hơi cấp khí liên tục (chanter + drone)", "FreePats / VSCO2"),
    "Trumpet": ("Đồng (Brass)", "Môi rung, ống trụ–loa", "Philharmonia"),
    "French Horn": ("Đồng (Brass)", "Môi rung, ống côn dài cuộn", "Philharmonia"),
    "Trombone": ("Đồng (Brass)", "Môi rung, ống trượt", "Philharmonia"),
    "Tuba": ("Đồng (Brass)", "Môi rung, ống côn rất lớn", "Philharmonia"),
}

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS instruments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    family TEXT NOT NULL,
    mechanism TEXT NOT NULL,
    source TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audio_files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path TEXT NOT NULL UNIQUE,
    filename TEXT NOT NULL,
    instrument_id INTEGER NOT NULL,
    raw_duration_sec REAL NOT NULL,
    processed_duration_sec REAL NOT NULL,
    sample_rate INTEGER NOT NULL,
    channels INTEGER NOT NULL,
    is_short INTEGER NOT NULL DEFAULT 0,
    is_long INTEGER NOT NULL DEFAULT 0,
    is_drone INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (instrument_id) REFERENCES instruments(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS feature_definitions (
    feature_idx INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    feature_set TEXT NOT NULL CHECK (feature_set IN ('A', 'B', 'C'))
);

CREATE TABLE IF NOT EXISTS audio_features (
    audio_id INTEGER PRIMARY KEY,
    feature_dim INTEGER NOT NULL,
    vector_a_json TEXT NOT NULL,
    vector_b_json TEXT NOT NULL,
    vector_c_json TEXT NOT NULL,
    vector_d_json TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (audio_id) REFERENCES audio_files(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS normalization_stats (
    feature_idx INTEGER PRIMARY KEY,
    feature_name TEXT NOT NULL,
    feature_set TEXT NOT NULL,
    mean_val REAL NOT NULL,
    std_val REAL NOT NULL,
    FOREIGN KEY (feature_idx) REFERENCES feature_definitions(feature_idx) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS query_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query_path TEXT NOT NULL,
    feature_set TEXT NOT NULL,
    metric TEXT NOT NULL,
    top1_instrument TEXT,
    top1_score REAL,
    results_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE INDEX IF NOT EXISTS idx_audio_instrument ON audio_files(instrument_id);
CREATE INDEX IF NOT EXISTS idx_audio_filename ON audio_files(filename);
"""


@contextmanager
def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Mở kết nối SQLite với foreign keys và row_factory."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Khởi tạo cấu trúc bảng và danh mục 13 nhạc cụ."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        for name, (family, mechanism, source) in INSTRUMENT_CATALOG.items():
            conn.execute(
                """
                INSERT INTO instruments (name, family, mechanism, source)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    family = excluded.family,
                    mechanism = excluded.mechanism,
                    source = excluded.source
                """,
                (name, family, mechanism, source),
            )


def _ensure_instrument(conn: sqlite3.Connection, instrument_name: str) -> int:
    row = conn.execute("SELECT id FROM instruments WHERE name = ?", (instrument_name,)).fetchone()
    if row is not None:
        return int(row["id"])
    family, mechanism, source = INSTRUMENT_CATALOG.get(
        instrument_name, ("Khác", "Chưa phân loại", "Ngoài bộ dữ liệu")
    )
    cursor = conn.execute(
        "INSERT INTO instruments (name, family, mechanism, source) VALUES (?, ?, ?, ?)",
        (instrument_name, family, mechanism, source),
    )
    return int(cursor.lastrowid)


def save_feature_definitions(
    conn: sqlite3.Connection,
    names_a: list[str],
    names_b: list[str],
    names_c: list[str],
) -> None:
    """Lưu danh mục 119 chiều đặc trưng vào bảng feature_definitions."""
    rows: list[tuple[int, str, str]] = []
    idx = 0
    for fset, names in (("A", names_a), ("B", names_b), ("C", names_c)):
        for name in names:
            rows.append((idx, name, fset))
            idx += 1
    conn.executemany(
        """
        INSERT INTO feature_definitions (feature_idx, name, feature_set)
        VALUES (?, ?, ?)
        ON CONFLICT(feature_idx) DO UPDATE SET
            name = excluded.name,
            feature_set = excluded.feature_set
        """,
        rows,
    )


def upsert_audio_record(
    conn: sqlite3.Connection,
    *,
    file_path: str,
    filename: str,
    instrument: str,
    raw_duration_sec: float,
    processed_duration_sec: float,
    sample_rate: int,
    channels: int,
    is_short: bool,
    is_long: bool,
    is_drone: bool,
    vec_a: list[float],
    vec_b: list[float],
    vec_c: list[float],
) -> int:
    """Thêm mới hoặc cập nhật một bản ghi âm thanh và vector đặc trưng."""
    instrument_id = _ensure_instrument(conn, instrument)
    conn.execute(
        """
        INSERT INTO audio_files (
            file_path, filename, instrument_id,
            raw_duration_sec, processed_duration_sec, sample_rate, channels,
            is_short, is_long, is_drone
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(file_path) DO UPDATE SET
            filename = excluded.filename,
            instrument_id = excluded.instrument_id,
            raw_duration_sec = excluded.raw_duration_sec,
            processed_duration_sec = excluded.processed_duration_sec,
            sample_rate = excluded.sample_rate,
            channels = excluded.channels,
            is_short = excluded.is_short,
            is_long = excluded.is_long,
            is_drone = excluded.is_drone
        """,
        (
            file_path,
            filename,
            instrument_id,
            float(raw_duration_sec),
            float(processed_duration_sec),
            int(sample_rate),
            int(channels),
            int(is_short),
            int(is_long),
            int(is_drone),
        ),
    )
    audio_id = int(
        conn.execute("SELECT id FROM audio_files WHERE file_path = ?", (file_path,)).fetchone()["id"]
    )
    vec_d = vec_a + vec_b + vec_c
    conn.execute(
        """
        INSERT INTO audio_features (
            audio_id, feature_dim, vector_a_json, vector_b_json, vector_c_json, vector_d_json
        )
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(audio_id) DO UPDATE SET
            feature_dim = excluded.feature_dim,
            vector_a_json = excluded.vector_a_json,
            vector_b_json = excluded.vector_b_json,
            vector_c_json = excluded.vector_c_json,
            vector_d_json = excluded.vector_d_json,
            updated_at = datetime('now', 'localtime')
        """,
        (
            audio_id,
            len(vec_d),
            json.dumps(vec_a),
            json.dumps(vec_b),
            json.dumps(vec_c),
            json.dumps(vec_d),
        ),
    )
    return audio_id


def recompute_normalization_stats(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Tính lại mean và std trên toàn bộ vector D trong CSDL và lưu vào normalization_stats."""
    with get_connection(db_path) as conn:
        defs = conn.execute(
            "SELECT feature_idx, name, feature_set FROM feature_definitions ORDER BY feature_idx"
        ).fetchall()
        rows = conn.execute("SELECT vector_d_json FROM audio_features ORDER BY audio_id").fetchall()
        if not rows or not defs:
            return
        matrix = np.array([json.loads(r["vector_d_json"]) for r in rows], dtype=np.float64)
        means = np.mean(matrix, axis=0)
        stds = np.std(matrix, axis=0)
        stats_rows = [
            (
                int(d["feature_idx"]),
                str(d["name"]),
                str(d["feature_set"]),
                float(means[i]),
                float(stds[i]),
            )
            for i, d in enumerate(defs)
        ]
        conn.executemany(
            """
            INSERT INTO normalization_stats (feature_idx, feature_name, feature_set, mean_val, std_val)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(feature_idx) DO UPDATE SET
                feature_name = excluded.feature_name,
                feature_set = excluded.feature_set,
                mean_val = excluded.mean_val,
                std_val = excluded.std_val
            """,
            stats_rows,
        )


def delete_audio_record(file_path: str, db_path: str | Path = DEFAULT_DB_PATH) -> bool:
    """Xóa một bản ghi theo file_path (tự động cascade sang audio_features)."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM audio_files WHERE file_path = ?", (file_path,))
        return cur.rowcount > 0


def query_audio_files(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    instrument: str | None = None,
    family: str | None = None,
    is_short: bool | None = None,
    is_drone: bool | None = None,
    min_duration: float | None = None,
    max_duration: float | None = None,
) -> pd.DataFrame:
    """Truy vấn và lọc danh sách file âm thanh trong CSDL."""
    sql = """
        SELECT
            a.id, a.file_path, a.filename, i.name AS instrument, i.family, i.source,
            a.raw_duration_sec, a.processed_duration_sec, a.sample_rate, a.channels,
            a.is_short, a.is_long, a.is_drone, f.feature_dim
        FROM audio_files a
        JOIN instruments i ON a.instrument_id = i.id
        LEFT JOIN audio_features f ON a.id = f.audio_id
        WHERE 1=1
    """
    params: list[Any] = []
    if instrument:
        sql += " AND i.name = ?"
        params.append(instrument)
    if family:
        sql += " AND i.family = ?"
        params.append(family)
    if is_short is not None:
        sql += " AND a.is_short = ?"
        params.append(int(is_short))
    if is_drone is not None:
        sql += " AND a.is_drone = ?"
        params.append(int(is_drone))
    if min_duration is not None:
        sql += " AND a.raw_duration_sec >= ?"
        params.append(float(min_duration))
    if max_duration is not None:
        sql += " AND a.raw_duration_sec <= ?"
        params.append(float(max_duration))
    sql += " ORDER BY i.name, a.file_path"

    with get_connection(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def load_feature_matrix(
    feature_set: str = "D",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Tải toàn bộ metadata và ma trận đặc trưng (N x dim) cho bộ A, B, C hoặc D."""
    col_map = {
        "A": "vector_a_json",
        "B": "vector_b_json",
        "C": "vector_c_json",
        "D": "vector_d_json",
    }
    if feature_set not in col_map:
        raise ValueError(f"Bộ đặc trưng không hợp lệ: {feature_set}")

    vec_col = col_map[feature_set]
    sql = f"""
        SELECT
            a.id AS audio_id, a.file_path, a.filename, i.name AS instrument, i.family,
            a.raw_duration_sec, a.processed_duration_sec, a.is_short, a.is_drone,
            f.{vec_col} AS vector_json
        FROM audio_files a
        JOIN instruments i ON a.instrument_id = i.id
        JOIN audio_features f ON a.id = f.audio_id
        ORDER BY a.id
    """
    with get_connection(db_path) as conn:
        rows = conn.execute(sql).fetchall()
        if feature_set == "D":
            defs = conn.execute(
                "SELECT name FROM feature_definitions ORDER BY feature_idx"
            ).fetchall()
        else:
            defs = conn.execute(
                "SELECT name FROM feature_definitions WHERE feature_set = ? ORDER BY feature_idx",
                (feature_set,),
            ).fetchall()

    meta_records = []
    vectors = []
    for r in rows:
        meta_records.append(
            {
                "audio_id": int(r["audio_id"]),
                "file_path": str(r["file_path"]),
                "filename": str(r["filename"]),
                "instrument": str(r["instrument"]),
                "family": str(r["family"]),
                "raw_duration_sec": float(r["raw_duration_sec"]),
                "processed_duration_sec": float(r["processed_duration_sec"]),
                "is_short": bool(r["is_short"]),
                "is_drone": bool(r["is_drone"]),
            }
        )
        vectors.append(json.loads(r["vector_json"]))

    meta_df = pd.DataFrame(meta_records)
    matrix = np.asarray(vectors, dtype=np.float64)
    feature_names = [str(d["name"]) for d in defs]
    return meta_df, matrix, feature_names


def load_normalization_stats(
    feature_set: str = "D",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Tải mean, std và tên đặc trưng để chuẩn hóa z-score."""
    with get_connection(db_path) as conn:
        if feature_set == "D":
            rows = conn.execute(
                "SELECT feature_name, mean_val, std_val FROM normalization_stats ORDER BY feature_idx"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT feature_name, mean_val, std_val FROM normalization_stats WHERE feature_set = ? ORDER BY feature_idx",
                (feature_set,),
            ).fetchall()
    names = [str(r["feature_name"]) for r in rows]
    means = np.array([float(r["mean_val"]) for r in rows], dtype=np.float64)
    stds = np.array([float(r["std_val"]) for r in rows], dtype=np.float64)
    return means, stds, names


def log_query(
    *,
    query_path: str,
    feature_set: str,
    metric: str,
    top1_instrument: str | None,
    top1_score: float | None,
    results: list[dict[str, Any]],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Ghi nhận một lượt truy vấn vào bảng query_logs."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO query_logs (query_path, feature_set, metric, top1_instrument, top1_score, results_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (query_path, feature_set, metric, top1_instrument, top1_score, json.dumps(results, ensure_ascii=False)),
        )


def get_db_summary(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Thống kê tổng quan về CSDL hiện tại."""
    with get_connection(db_path) as conn:
        total_files = conn.execute("SELECT COUNT(*) FROM audio_files").fetchone()[0]
        total_features = conn.execute("SELECT COUNT(*) FROM audio_features").fetchone()[0]
        total_instruments = conn.execute("SELECT COUNT(*) FROM instruments").fetchone()[0]
        total_queries = conn.execute("SELECT COUNT(*) FROM query_logs").fetchone()[0]
        by_inst = conn.execute(
            """
            SELECT i.name AS instrument, i.family, COUNT(a.id) AS count,
                   ROUND(AVG(a.raw_duration_sec), 2) AS avg_sec,
                   SUM(a.is_short) AS short_count,
                   SUM(a.is_long) AS long_count
            FROM instruments i
            LEFT JOIN audio_files a ON i.id = a.instrument_id
            GROUP BY i.id
            ORDER BY i.name
            """
        ).fetchall()
    return {
        "total_files": int(total_files),
        "total_features": int(total_features),
        "total_instruments": int(total_instruments),
        "total_queries": int(total_queries),
        "by_instrument": [dict(r) for r in by_inst],
    }
