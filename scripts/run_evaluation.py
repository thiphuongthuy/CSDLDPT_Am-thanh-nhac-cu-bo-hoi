"""Script đánh giá Leave-One-Out (LOO) đầy đủ cho hệ thống tìm kiếm.
Chạy thay thế cho notebook 03_evaluation.ipynb khi không có Jupyter.
    python scripts/run_evaluation.py
"""
from __future__ import annotations
import sys, time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from sklearn.metrics import confusion_matrix

from src.database import load_feature_matrix, load_normalization_stats, get_db_summary
from src.similarity import compute_similarity, get_top_k, zscore_normalize

DB_PATH = PROJECT_ROOT / "data" / "wind_instruments.db"
FIG_DIR = PROJECT_ROOT / "data" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = PROJECT_ROOT / "data"


def evaluate_loo(feature_set: str, metric: str, top_k: int = 5) -> pd.DataFrame:
    meta_df, matrix, _ = load_feature_matrix(feature_set, DB_PATH)
    means, stds, _ = load_normalization_stats(feature_set, DB_PATH)
    n = len(meta_df)
    results = []
    for i in range(n):
        query_vec = matrix[i]
        query_id = int(meta_df.iloc[i]["audio_id"])
        true_inst = meta_df.iloc[i]["instrument"]
        true_family = meta_df.iloc[i]["family"]
        scores = compute_similarity(query_vec, matrix, means, stds, metric=metric)
        top = get_top_k(scores, meta_df, k=top_k + 1,
                        exclude_self=True, query_audio_id=query_id)[:top_k]
        top1_inst = top[0]["instrument"] if top else None
        top1_family = top[0].get("family", "") if top else None
        correct_inst = sum(1 for r in top if r["instrument"] == true_inst)
        correct_family = sum(1 for r in top if r.get("family", "") == true_family)
        relevant, prec_sum = 0, 0.0
        for rank_i, r in enumerate(top, 1):
            if r["instrument"] == true_inst:
                relevant += 1
                prec_sum += relevant / rank_i
        ap = prec_sum / min(top_k, max(correct_inst, 1))
        results.append({
            "audio_id": query_id,
            "file_path": meta_df.iloc[i]["file_path"],
            "instrument": true_inst,
            "family": true_family,
            "top1_instrument": top1_inst,
            "top1_family": top1_family,
            "p1": int(top1_inst == true_inst),
            "p1_family": int(top1_family == true_family),
            "p5": correct_inst / top_k,
            "ap": ap,
            "top1_score": top[0]["similarity_pct"] if top else 0.0,
        })
    return pd.DataFrame(results)


def main():
    t0 = time.time()
    print("=" * 60)
    summary = get_db_summary(DB_PATH)
    print(f"CSDL: {summary['total_files']} file | {summary['total_instruments']} nhạc cụ")
    print("=" * 60)

    # ── 1. LOO cho tất cả bộ đặc trưng ───────────────────────────
    all_results: dict[str, pd.DataFrame] = {}
    summary_rows = []
    for fset in ["D", "A", "B", "C"]:
        for met in ["cosine", "euclidean"]:
            key = f"{fset}_{met}"
            print(f"\n[LOO] Bộ {fset} | {met} ...", flush=True)
            df = evaluate_loo(fset, met, top_k=5)
            all_results[key] = df
            df.to_csv(DATA_DIR / f"eval_{key}.csv", index=False)
            p1   = df["p1"].mean()
            p5   = df["p5"].mean()
            map5 = df["ap"].mean()
            p1f  = df["p1_family"].mean()
            print(f"  P@1={p1*100:.1f}%  P@5={p5*100:.1f}%  MAP@5={map5*100:.1f}%  P@1(họ)={p1f*100:.1f}%")
            summary_rows.append({
                "Bộ đặc trưng": fset,
                "Số chiều": {"D":119,"A":24,"B":78,"C":17}[fset],
                "Độ đo": met,
                "P@1 (%)": round(p1*100, 2),
                "P@5 (%)": round(p5*100, 2),
                "MAP@5 (%)": round(map5*100, 2),
                "P@1 Họ (%)": round(p1f*100, 2),
            })

    summary_table = pd.DataFrame(summary_rows).sort_values("P@1 (%)", ascending=False)
    summary_table.to_csv(DATA_DIR / "eval_summary.csv", index=False)
    print("\n\n=== BẢNG TỔNG HỢP ===")
    print(summary_table.to_string(index=False))

    # ── 2. Biểu đồ so sánh bộ đặc trưng ─────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fsets = ["A", "B", "C", "D"]
    for ax_i, metric_col in enumerate(["P@1 (%)", "MAP@5 (%)"]):
        ax = axes[ax_i]
        x = np.arange(4)
        vals_cos = [summary_table[(summary_table["Bộ đặc trưng"]==f) & (summary_table["Độ đo"]=="cosine")][metric_col].values[0] for f in fsets]
        vals_euc = [summary_table[(summary_table["Bộ đặc trưng"]==f) & (summary_table["Độ đo"]=="euclidean")][metric_col].values[0] for f in fsets]
        b1 = ax.bar(x - 0.2, vals_cos, 0.35, label="Cosine", color="#4C72B0")
        b2 = ax.bar(x + 0.2, vals_euc, 0.35, label="Euclidean", color="#DD8452")
        ax.set_title(f"{metric_col} theo bộ đặc trưng", fontsize=13)
        ax.set_xticks(x); ax.set_xticklabels([f"Bộ {f}" for f in fsets])
        ax.set_ylabel("%"); ax.set_ylim(0, 100)
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        ax.bar_label(b1, fmt="%.1f", padding=2, fontsize=8)
        ax.bar_label(b2, fmt="%.1f", padding=2, fontsize=8)
    plt.suptitle("So sánh hiệu năng tìm kiếm theo bộ đặc trưng và độ đo", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_comparison_fsets.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\nĐã lưu: fig_comparison_fsets.png")

    # ── 3. Ma trận nhầm lẫn (Bộ D cosine) ───────────────────────
    df_best = all_results["D_cosine"]
    labels = sorted(df_best["instrument"].unique())
    cm = confusion_matrix(df_best["instrument"], df_best["top1_instrument"], labels=labels)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax)
    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks); ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(tick_marks); ax.set_yticklabels(labels, fontsize=9)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=8)
    ax.set_xlabel("Nhãn dự đoán (Top-1)", fontsize=11)
    ax.set_ylabel("Nhãn thực tế", fontsize=11)
    ax.set_title("Ma trận nhầm lẫn – Bộ D (119d), Cosine Similarity\n(LOO trên 623 file)", fontsize=13)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_confusion_matrix_D_cosine.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Đã lưu: fig_confusion_matrix_D_cosine.png")

    # ── 4. P@1 theo từng nhạc cụ ─────────────────────────────────
    per_inst = df_best.groupby("instrument").agg(
        P1=("p1","mean"), MAP5=("ap","mean"), Count=("audio_id","count")
    ).reset_index().sort_values("P1")
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#2ecc71" if p>=0.8 else "#f39c12" if p>=0.5 else "#e74c3c" for p in per_inst["P1"]]
    bars = ax.barh(per_inst["instrument"], per_inst["P1"]*100, color=colors)
    ax.bar_label(bars, labels=[f"{v*100:.1f}%" for v in per_inst["P1"]], padding=3, fontsize=9)
    ax.set_xlabel("Precision@1 (%)"); ax.set_xlim(0, 115)
    ax.set_title("Precision@1 theo từng nhạc cụ\n(Bộ D 119d, Cosine Similarity, LOO)", fontsize=13)
    ax.axvline(80, color="green", linestyle="--", alpha=0.5, label="80%"); ax.legend()
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_p1_per_instrument.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Đã lưu: fig_p1_per_instrument.png")

    # ── 5. Phân bố khoảng cách trong-lớp vs ngoài-lớp ───────────
    meta_df, matrix, _ = load_feature_matrix("D", DB_PATH)
    means, stds, _ = load_normalization_stats("D", DB_PATH)
    z_matrix = zscore_normalize(matrix, means, stds)
    instruments_arr = meta_df["instrument"].values
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(meta_df), size=min(150, len(meta_df)), replace=False)
    intra, inter = [], []
    for i in sample_idx:
        qi = z_matrix[i]
        diffs = z_matrix - qi
        dists = np.sqrt(np.sum(diffs**2, axis=1))
        for j, d in enumerate(dists):
            if i == j: continue
            (intra if instruments_arr[i]==instruments_arr[j] else inter).append(float(d))
    max_val = max(max(intra), max(inter)) * 1.05
    bins = np.linspace(0, max_val, 60)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(intra, bins=bins, alpha=0.6, color="#2ecc71", label=f"Trong cùng nhạc cụ (n≈{len(intra):,})")
    ax.hist(inter, bins=bins, alpha=0.6, color="#e74c3c", label=f"Khác nhạc cụ (n≈{len(inter):,})")
    ax.set_xlabel("Khoảng cách Euclidean z-score (Bộ D 119d)")
    ax.set_ylabel("Tần suất")
    ax.set_title("Phân bố khoảng cách trong-lớp và ngoài-lớp", fontsize=13)
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_distance_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Đã lưu: fig_distance_distribution.png")
    print(f"  Trung bình trong-lớp: {np.mean(intra):.3f} | Ngoài-lớp: {np.mean(inter):.3f}")

    # ── 6. Chạy 2 truy vấn mẫu để lấy kết quả trung gian (mục 4b)
    print("\n--- Truy vấn mẫu cho báo cáo mục 4b ---")
    from src.search import search
    # Mẫu 1: Flute (đã có trong CSDL)
    flute_file = PROJECT_ROOT / "dataset_raw" / "Flute" / "Flute_030.wav"
    if flute_file.exists():
        r1 = search(flute_file, db_path=DB_PATH, feature_set="D", metric="cosine", top_k=5, exclude_self=True, save_log=True)
        r1.print_summary()
        import json
        (DATA_DIR / "sample_query_flute.json").write_text(json.dumps(r1.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    # Mẫu 2: Oboe (đã có trong CSDL)
    oboe_file = PROJECT_ROOT / "dataset_raw" / "Oboe" / "Oboe_030.wav"
    if oboe_file.exists():
        r2 = search(oboe_file, db_path=DB_PATH, feature_set="D", metric="cosine", top_k=5, exclude_self=True, save_log=True)
        r2.print_summary()
        (DATA_DIR / "sample_query_oboe.json").write_text(json.dumps(r2.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n✅ ĐÁNH GIÁ HOÀN TẤT ({time.time()-t0:.0f}s)")
    print(f"   Biểu đồ : {FIG_DIR}")
    print(f"   CSV     : {DATA_DIR}")


if __name__ == "__main__":
    main()
