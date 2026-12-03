"""Ứng dụng Streamlit demo hệ thống tìm kiếm âm thanh nhạc cụ bộ hơi.

Chạy:
    streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.database import DEFAULT_DB_PATH, get_db_summary
from src.search import search, SearchResult

# ─────────────────────────── Cấu hình trang ───────────────────────────────
st.set_page_config(
    page_title="Hệ CSDL Âm Thanh Nhạc Cụ Bộ Hơi",
    page_icon="🎵",
    layout="wide",
)

DB_PATH = PROJECT_ROOT / "data" / "wind_instruments.db"


# ─────────────────────────── Sidebar ──────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Tham số tìm kiếm")
    feature_set = st.selectbox(
        "Bộ đặc trưng",
        ["D (119d – Kết hợp)", "A (24d – Thời gian/Phổ)", "B (78d – MFCC)", "C (17d – Điều hòa)"],
        index=0,
    )
    fset_code = feature_set[0]  # 'D', 'A', 'B', 'C'

    metric = st.selectbox("Độ đo tương đồng", ["cosine", "euclidean"], index=0)
    top_k = st.slider("Số kết quả trả về (K)", min_value=1, max_value=10, value=5)
    exclude_self = st.checkbox("Loại file query nếu đã có trong CSDL", value=True)

    st.divider()
    st.subheader("📊 Thống kê CSDL")
    if DB_PATH.exists():
        try:
            summary = get_db_summary(DB_PATH)
            st.metric("Tổng số file", summary["total_files"])
            st.metric("Số nhạc cụ", summary["total_instruments"])
            st.metric("Tổng lượt truy vấn", summary["total_queries"])
        except Exception as e:
            st.error(f"Chưa đọc được CSDL: {e}")
    else:
        st.warning("CSDL chưa được tạo. Hãy chạy scripts/ingest_to_db.py trước.")

# ─────────────────────────── Main area ────────────────────────────────────
st.title("🎵 Hệ thống tìm kiếm âm thanh nhạc cụ bộ hơi")
st.markdown(
    "Tải lên một file âm thanh (nhạc cụ bộ hơi đã có hoặc chưa có trong CSDL), "
    "hệ thống sẽ trả về **Top-K file âm thanh giống nhất** xếp giảm dần theo độ tương đồng."
)

uploaded = st.file_uploader(
    "📂 Tải lên file âm thanh",
    type=["wav", "mp3", "flac", "ogg"],
    help="Hỗ trợ WAV, MP3, FLAC, OGG.",
)

if uploaded is not None:
    # Lưu file tạm
    suffix = Path(uploaded.name).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = Path(tmp.name)

    st.audio(str(tmp_path), format=f"audio/{suffix.lstrip('.')}")
    st.caption(f"File: **{uploaded.name}** | Kích thước: {uploaded.size / 1024:.1f} KB")

    if not DB_PATH.exists():
        st.error("❌ Chưa tìm thấy CSDL. Hãy chạy `scripts/ingest_to_db.py` trước.")
    else:
        with st.spinner(f"🔍 Đang trích xuất đặc trưng và tìm kiếm (bộ {fset_code}, {metric})…"):
            try:
                result: SearchResult = search(
                    tmp_path,
                    db_path=DB_PATH,
                    feature_set=fset_code,
                    metric=metric,
                    top_k=top_k,
                    exclude_self=exclude_self,
                    save_log=True,
                )
            except Exception as err:
                st.error(f"❌ Lỗi khi tìm kiếm: {err}")
                st.stop()

        # ── Thông tin tiền xử lý ──
        st.subheader("ℹ️ Thông tin tiền xử lý")
        col1, col2, col3 = st.columns(3)
        col1.metric("Độ dài gốc", f"{result.raw_duration_sec:.3f}s")
        col2.metric("Độ dài sau xử lý", f"{result.processed_duration_sec:.3f}s")
        col3.metric("Số chiều đặc trưng", len(result.query_vec_raw))

        # ── Giá trị đặc trưng thô (10 chiều đầu) ──
        with st.expander("🔢 Giá trị đặc trưng thô và z-score (10 chiều đầu)", expanded=False):
            n_show = min(10, len(result.feature_names))
            feat_df = pd.DataFrame(
                {
                    "Tên đặc trưng": result.feature_names[:n_show],
                    "Giá trị thô": [f"{v:.5f}" for v in result.query_vec_raw[:n_show]],
                    "Giá trị z-score": [f"{v:.4f}" for v in result.query_vec_zscore[:n_show]],
                }
            )
            st.dataframe(feat_df, use_container_width=True, hide_index=True)

        # ── Kết quả Top-K ──
        st.subheader(f"🏆 Top-{top_k} kết quả giống nhất")
        rows = []
        for r in result.top_k:
            rows.append(
                {
                    "Hạng": f"#{r['rank']}",
                    "Nhạc cụ": r["instrument"],
                    "Họ nhạc cụ": r.get("family", ""),
                    "Tên file": r["filename"],
                    "Độ tương đồng": f"{r['similarity_pct']:.2f}%",
                    "Điểm số": round(r["similarity_score"], 4),
                }
            )
        top_df = pd.DataFrame(rows)
        st.dataframe(top_df, use_container_width=True, hide_index=True)

        # Hiển thị các file Top-K kèm nút nghe
        dataset_root = PROJECT_ROOT / "dataset_raw"
        st.subheader("▶️ Nghe các kết quả")
        for r in result.top_k:
            audio_file = dataset_root / r["file_path"]
            col_info, col_audio = st.columns([2, 3])
            with col_info:
                st.markdown(
                    f"**#{r['rank']}** · **{r['instrument']}** · {r['similarity_pct']:.2f}%  \n"
                    f"`{r['filename']}`"
                )
            with col_audio:
                if audio_file.exists():
                    st.audio(str(audio_file))
                else:
                    st.caption("_(file không tìm thấy trong dataset_raw)_")

        # ── Khoảng cách theo nhóm A/B/C (chỉ khi set=D) ──
        if result.group_distances is not None:
            st.subheader("📐 Khoảng cách z-score theo từng nhóm đặc trưng")
            gd_rows = []
            for i, r in enumerate(result.top_k):
                if i < len(result.group_distances):
                    da, db, dc = result.group_distances[i]
                    gd_rows.append(
                        {
                            "Hạng": f"#{r['rank']}",
                            "Nhạc cụ": r["instrument"],
                            "d(A) - Thời gian/Phổ (24d)": round(float(da), 3),
                            "d(B) - MFCC (78d)": round(float(db), 3),
                            "d(C) - Điều hòa (17d)": round(float(dc), 3),
                            "d(D) tổng": round(float(da**2 + db**2 + dc**2)**0.5, 3),
                        }
                    )
            st.dataframe(pd.DataFrame(gd_rows), use_container_width=True, hide_index=True)

        st.success("✅ Tìm kiếm hoàn tất!")

else:
    st.info("👆 Hãy tải lên một file âm thanh để bắt đầu tìm kiếm.")

    # Thống kê CSDL dạng bảng
    if DB_PATH.exists():
        try:
            summary = get_db_summary(DB_PATH)
            st.subheader("📊 Phân bố dữ liệu trong CSDL")
            inst_df = pd.DataFrame(summary["by_instrument"])
            if not inst_df.empty:
                inst_df.columns = [
                    "Nhạc cụ", "Họ nhạc cụ", "Nguồn", "Số file",
                    "TB thời lượng (s)", "File ngắn (<0.5s)", "File dài (>5s)"
                ]
                st.dataframe(inst_df, use_container_width=True, hide_index=True)
        except Exception:
            pass
