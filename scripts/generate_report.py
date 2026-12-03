"""Script tạo file báo cáo Word cho Phần 3 và 4.
Chạy:
    cd "F:\Hệ CSDL Đa Phương Tiện\CSDL ĐPT\CSDL ĐPT"
    python scripts/generate_report.py
"""
from __future__ import annotations
import sys, json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from docx import Document
from docx.shared import Pt, Cm, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import pandas as pd

FIG_DIR = PROJECT_ROOT / "data" / "figures"
DATA_DIR = PROJECT_ROOT / "data"
OUT_PATH = PROJECT_ROOT / "Báo cáo_Phần 3_4_Hệ CSDL ĐPT.docx"


# ─── Helpers ───────────────────────────────────────────────────
def set_cell_bg(cell, color_hex: str):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), color_hex)
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)

def set_col_width(table, col_idx: int, width_cm: float):
    for row in table.rows:
        row.cells[col_idx].width = Cm(width_cm)

def add_heading(doc, text: str, level: int):
    h = doc.add_heading(text, level=level)
    h.style.font.color.rgb = RGBColor(0x2C, 0x3E, 0x50)
    return h

def add_para(doc, text: str, bold=False, italic=False, size=11, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.alignment = align
    run = p.add_run(text)
    run.bold = bold; run.italic = italic
    run.font.size = Pt(size)
    return p

def add_caption(doc, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.italic = True; run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    return p

def add_figure(doc, img_path: Path, caption: str, width_cm: float = 15.0):
    if img_path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(str(img_path), width=Cm(width_cm))
    else:
        add_para(doc, f"[Hình: {img_path.name} – chưa tìm thấy]", italic=True)
    add_caption(doc, caption)

def add_table_header_row(table, headers: list[str], bg="#2C3E50"):
    row = table.rows[0]
    for i, h in enumerate(headers):
        cell = row.cells[i]
        cell.text = h
        cell.paragraphs[0].runs[0].bold = True
        cell.paragraphs[0].runs[0].font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        cell.paragraphs[0].runs[0].font.size = Pt(10)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cell_bg(cell, bg.lstrip("#"))

def fill_table_row(table, row_idx: int, values: list, center_cols: list[int] = None):
    center_cols = center_cols or []
    for j, val in enumerate(values):
        cell = table.rows[row_idx].cells[j]
        cell.text = str(val)
        cell.paragraphs[0].runs[0].font.size = Pt(9)
        cell.paragraphs[0].alignment = (
            WD_ALIGN_PARAGRAPH.CENTER if j in center_cols else WD_ALIGN_PARAGRAPH.LEFT
        )
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        if row_idx % 2 == 0:
            set_cell_bg(cell, "F2F2F2")


# ─── Main ──────────────────────────────────────────────────────
def build_report():
    doc = Document()

    # Lề trang
    for section in doc.sections:
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(3.0)
        section.right_margin = Cm(2.0)

    # ══════════════════════════════════════════════════════════
    # TRANG BÌA
    # ══════════════════════════════════════════════════════════
    for text, sz, bold in [
        ("HỌC VIỆN CÔNG NGHỆ BƯU CHÍNH VIỄN THÔNG", 13, True),
        ("KHOA CÔNG NGHỆ THÔNG TIN 1", 13, True),
        ("─" * 20, 12, False),
        ("", 12, False),
        ("HỆ CƠ SỞ DỮ LIỆU ĐA PHƯƠNG TIỆN", 14, True),
        ("Xây dựng hệ CSDL lưu trữ và tìm kiếm tiếng nhạc cụ bộ hơi", 13, False),
        ("(Phần 3 và Phần 4)", 13, True),
        ("", 12, False),
    ]:
        p = doc.add_paragraph(text)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.runs[0] if p.runs else p.add_run(text)
        run.bold = bold
        run.font.size = Pt(sz)

    for label, value in [
        ("Giảng viên hướng dẫn", "Nguyễn Đình Hóa"),
        ("Lớp", "02"),
        ("Nhóm", "3"),
        ("Sinh viên thực hiện", "Hoàng Thị Phương Thùy – B23DCCN806\n"
                                "                                Phạm Đình Thi – B23DCCN779\n"
                                "                                Đỗ Đức Tuấn Anh – B23DCCN015"),
    ]:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        r1 = p.add_run(f"{label:<30}"); r1.bold = True; r1.font.size = Pt(12)
        r2 = p.add_run(value); r2.font.size = Pt(12)

    p = doc.add_paragraph("HÀ NỘI, THÁNG 11 NĂM 2026")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].bold = True; p.runs[0].font.size = Pt(12)
    doc.add_page_break()

    # ══════════════════════════════════════════════════════════
    # PHẦN 3 – TRÍCH RÚT ĐẶC TRƯNG & HỆ CSDL
    # ══════════════════════════════════════════════════════════
    add_heading(doc, "PHẦN 3. TRIỂN KHAI TRÍCH RÚT ĐẶC TRƯNG VÀ XÂY DỰNG HỆ CSDL", 1)
    add_para(doc,
        "Phần này trình bày quy trình triển khai thực tế việc trích xuất các bộ đặc trưng "
        "đã thiết kế trong Phần 2 trên toàn bộ 623 file WAV, và xây dựng hệ cơ sở dữ liệu "
        "SQLite để quản trị metadata cùng vector đặc trưng cho tất cả các file.")

    # 3.1 Tiền xử lý
    add_heading(doc, "3.1. Quy trình tiền xử lý âm thanh", 2)
    add_para(doc,
        "Trước khi trích xuất đặc trưng, mỗi file WAV được đưa qua module "
        "src/preprocessing.py với các bước chuẩn hóa sau:")
    steps = [
        ("Đọc và chuyển đổi kênh", "Tải file về dạng mono (1 kênh) và lấy mẫu lại về 22.050 Hz bằng librosa.load(). "
         "Dữ liệu gốc lưu ở 44.100 Hz, mono (chuẩn hóa từ bước thu thập), nên tốc độ lấy mẫu lại được rút gọn đúng 2 lần."),
        ("Cắt khoảng lặng (Trim)", "Loại bỏ khoảng im lặng đầu và cuối bằng librosa.effects.trim(top_db=40), "
         "giữ lại phần tín hiệu có năng lượng > 40 dB dưới mức đỉnh. Giúp các đặc trưng ADSR không bị ảnh hưởng bởi khoảng im lặng."),
        ("Giới hạn độ dài tối đa", "Với file dài hơn 5 giây (66 file, chủ yếu Bagpipes và French Horn), cắt giữ phần đầu "
         "sau khi trim để bảo toàn cả pha khởi âm (attack) lẫn pha duy trì (sustain). "
         "Tránh tình trạng các đặc trưng thống kê (trung bình, std) bị lệch về pha duy trì."),
        ("Chuẩn hóa biên độ đỉnh", "Chia tín hiệu cho giá trị đỉnh tuyệt đối (peak normalization), đưa tín hiệu về dải [-1, 1]. "
         "Giảm sai khác âm lượng giữa các nguồn thu khác nhau (Philharmonia, FreePats, VSCO2)."),
        ("Đệm zero (Padding)", "Với file ngắn hơn N_FFT=2048 mẫu (≈ 93ms) sau các bước trên, đệm thêm zero để đảm bảo đủ độ dài cho STFT."),
    ]
    for title, desc in steps:
        p = doc.add_paragraph(style="List Number")
        r = p.add_run(f"{title}: "); r.bold = True; r.font.size = Pt(11)
        p.add_run(desc).font.size = Pt(11)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    add_para(doc, "\nKết quả tiền xử lý thực tế trên 3 file mẫu đại diện:", bold=False)
    tbl_prep = doc.add_table(rows=4, cols=6)
    tbl_prep.style = "Table Grid"
    add_table_header_row(tbl_prep, ["File", "Độ dài gốc (s)", "Trim", "Cắt dài", "Độ dài xử lý (s)", "Ghi chú"], "#1A5276")
    prep_data = [
        ("Flute_001.wav", "1.254", "Không", "Không", "1.254", "Bình thường"),
        ("Tuba_001.wav", "0.392", "Có", "Không", "0.372", "is_short=True"),
        ("Bagpipes/drone_G3_3.wav", "8.577", "Không", "Có", "5.000", "is_long=True, is_drone=True"),
    ]
    for i, row_data in enumerate(prep_data, 1):
        fill_table_row(tbl_prep, i, row_data, center_cols=[1, 2, 3, 4])

    # 3.2 Thuật toán trích xuất
    add_heading(doc, "3.2. Thuật toán trích xuất đặc trưng", 2)
    add_para(doc,
        "Module src/feature_sets.py triển khai hàm extract_feature_sets_from_array(y, sr) "
        "nhận tín hiệu đã tiền xử lý và trả về bốn bộ đặc trưng A, B, C, D. "
        "Hàm extract_feature_sets_with_info(audio_path) tích hợp cả tiền xử lý và trích xuất, "
        "trả về cả vector đặc trưng lẫn thông tin tiền xử lý (PreprocessInfo).")

    add_para(doc, "\nCác tham số STFT dùng thống nhất:", bold=True)
    tbl_params = doc.add_table(rows=5, cols=3)
    tbl_params.style = "Table Grid"
    add_table_header_row(tbl_params, ["Tham số", "Giá trị", "Ý nghĩa"], "#1A5276")
    param_data = [
        ("Tần số lấy mẫu (SR)", "22.050 Hz", "Đủ cho hài quan trọng; giảm khối lượng tính toán"),
        ("Cửa sổ STFT (N_FFT)", "2048 mẫu ≈ 93 ms", "Phân giải tần số ≈ 10,8 Hz/bin"),
        ("Bước nhảy (HOP)", "512 mẫu ≈ 23 ms", "75% chồng lấp giữa các khung"),
        ("MFCC (N_MFCC)", "13 hệ số", "Mô tả bao phổ theo chuẩn tham chiếu"),
    ]
    for i, row_data in enumerate(param_data, 1):
        fill_table_row(tbl_params, i, row_data, center_cols=[1])

    add_para(doc, "\nMã nguồn trích xuất (đoạn trích src/feature_sets.py):", bold=True)
    code1 = doc.add_paragraph()
    code_run = code1.add_run(
        "def extract_feature_sets_from_array(y, sr=22050):\n"
        "    spectrum = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))\n"
        "    rms = librosa.feature.rms(S=spectrum)[0]\n"
        "    # Bộ A: ZCR, RMS, Spectral (centroid/bandwidth/rolloff/flatness/flux), contrast, LAT, TC, Crest\n"
        "    # Bộ B: MFCC×13 + Delta×13 + Delta²×13, mỗi loại (mean, std) → 78 chiều\n"
        "    # Bộ C: f0 (pYIN), H2–H10, OER, Tristimulus, Inharmonicity, HNR → 17 chiều\n"
        "    # Bộ D = A ∪ B ∪ C = 24 + 78 + 17 = 119 chiều"
    )
    code_run.font.name = "Courier New"; code_run.font.size = Pt(9)
    code1.style = "Normal"
    p_shd = code1._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), "F5F5F5"); shd.set(qn("w:val"), "clear")
    p_shd.append(shd)

    # 3.3 Kiến trúc CSDL
    add_heading(doc, "3.3. Kiến trúc hệ CSDL quản trị đặc trưng (SQLite)", 2)
    add_para(doc,
        "Hệ CSDL được xây dựng trên SQLite (file data/wind_instruments.db) – không yêu cầu "
        "cài đặt server, dễ triển khai và đủ hiệu năng cho bộ dữ liệu 623 file. "
        "Module src/database.py cung cấp đầy đủ các hàm quản trị: khởi tạo schema, "
        "nạp dữ liệu hàng loạt, truy vấn lọc, tải ma trận đặc trưng và thống kê tổng quan.")

    add_para(doc, "\nLược đồ CSDL gồm 6 bảng:", bold=True)
    tbl_schema = doc.add_table(rows=7, cols=3)
    tbl_schema.style = "Table Grid"
    add_table_header_row(tbl_schema, ["Bảng", "Các cột chính", "Chức năng"], "#1A5276")
    schema_data = [
        ("instruments", "id, name, family, mechanism, source", "Danh mục 13 nhạc cụ, họ nhạc cụ, cơ chế tạo âm, nguồn thu"),
        ("audio_files", "id, file_path (UNIQUE), filename, instrument_id, raw/processed_duration_sec, is_short, is_long, is_drone",
         "Thông tin kỹ thuật và metadata của từng file WAV"),
        ("feature_definitions", "feature_idx (PK), name, feature_set (A/B/C)", "Danh mục 119 chiều đặc trưng (thứ tự, tên, nhóm)"),
        ("audio_features", "audio_id (PK→audio_files), vector_a/b/c/d_json, feature_dim",
         "Vector đặc trưng 119 chiều lưu dạng JSON cho từng file"),
        ("normalization_stats", "feature_idx (PK), mean_val, std_val",
         "Mean và Std của từng chiều tính trên toàn bộ 623 file (phục vụ z-score)"),
        ("query_logs", "id, query_path, feature_set, metric, top1_instrument, results_json",
         "Nhật ký lịch sử truy vấn tìm kiếm"),
    ]
    for i, row_data in enumerate(schema_data, 1):
        fill_table_row(tbl_schema, i, row_data, center_cols=[0])

    add_para(doc, "\nSơ đồ quan hệ (ERD):", bold=True)
    add_para(doc,
        "instruments (1) ──< audio_files (1) ──< audio_features\n"
        "feature_definitions (1) ──< normalization_stats\n"
        "audio_files (1) ──< query_logs",
        italic=True)

    # 3.4 Kết quả nạp CSDL
    add_heading(doc, "3.4. Kết quả trích xuất và nạp CSDL", 2)
    add_para(doc,
        "Script scripts/ingest_to_db.py chạy pipeline hoàn chỉnh: tiền xử lý → trích xuất "
        "119 đặc trưng → lưu vào SQLite → tính normalization_stats. "
        "Kết quả thực tế:")

    tbl_ingest = doc.add_table(rows=8, cols=2)
    tbl_ingest.style = "Table Grid"
    add_table_header_row(tbl_ingest, ["Chỉ số", "Giá trị"], "#1A5276")
    ingest_data = [
        ("Tổng file xử lý", "623 / 623 (100%)"),
        ("Lỗi", "0 (0%)"),
        ("Thời gian xử lý toàn bộ", "≈ 682 giây (~11 phút)"),
        ("Thời gian trung bình/file", "≈ 1,1 giây/file"),
        ("Dung lượng SQLite (wind_instruments.db)", "≈ 11 MB"),
        ("Số chiều lưu trong audio_features", "119 (D = A+B+C)"),
        ("Số tham số chuẩn hóa (normalization_stats)", "119 cặp (mean, std)"),
    ]
    for i, row_data in enumerate(ingest_data, 1):
        fill_table_row(tbl_ingest, i, row_data, center_cols=[1])

    add_para(doc, "\nThống kê theo nhạc cụ sau khi nạp CSDL:", bold=True)
    tbl_inst = doc.add_table(rows=14, cols=5)
    tbl_inst.style = "Table Grid"
    add_table_header_row(tbl_inst, ["Nhạc cụ", "Họ nhạc cụ", "Số file", "File ngắn (<0.5s)", "File dài (>5s)"], "#1A5276")
    inst_data = [
        ("Bagpipes", "Lưỡi gà + túi hơi", "26", "0", "22"),
        ("Bassoon", "Lưỡi gà đôi", "60", "20", "6"),
        ("Clarinet", "Lưỡi gà đơn", "60", "12", "2"),
        ("Flute", "Sáo", "60", "10", "2"),
        ("French Horn", "Đồng", "60", "12", "6"),
        ("Oboe", "Lưỡi gà đôi", "60", "13", "3"),
        ("Ocarina", "Sáo hình bình", "13", "0", "1"),
        ("Piccolo", "Sáo", "10", "4", "5"),
        ("Recorder", "Sáo", "34", "0", "0"),
        ("Saxophone", "Lưỡi gà đơn", "60", "12", "2"),
        ("Trombone", "Đồng", "60", "12", "7"),
        ("Trumpet", "Đồng", "60", "0", "8"),
        ("Tuba", "Đồng", "60", "20", "2"),
    ]
    for i, row_data in enumerate(inst_data, 1):
        fill_table_row(tbl_inst, i, row_data, center_cols=[2, 3, 4])

    doc.add_page_break()

    # ══════════════════════════════════════════════════════════
    # PHẦN 4 – TÌM KIẾM ÂM THANH TƯƠNG ĐỒNG
    # ══════════════════════════════════════════════════════════
    add_heading(doc, "PHẦN 4. TRIỂN KHAI HỆ THỐNG TÌM KIẾM ÂM THANH TƯƠNG ĐỒNG", 1)

    # 4a – Sơ đồ khối
    add_heading(doc, "4a. Sơ đồ khối hệ thống và chức năng các module", 2)
    add_para(doc,
        "Hệ thống tìm kiếm âm thanh tương đồng hoạt động theo hai luồng: "
        "luồng Offline (xây dựng và duy trì CSDL đặc trưng) và luồng Online (xử lý truy vấn theo thời gian thực).")

    add_para(doc, "\nLuồng Offline – Xây dựng CSDL:", bold=True)
    offline_steps = [
        ("Thu thập dataset_raw", "623 file WAV, 44.100 Hz mono, 13 nhạc cụ bộ hơi"),
        ("Tiền xử lý (preprocessing.py)", "Mono → 22.050 Hz → Trim lặng → Giới hạn 5s → Peak normalize → Pad ≥2048 mẫu"),
        ("Trích xuất đặc trưng (feature_sets.py)", "STFT → Bộ A (24d) + Bộ B (78d) + Bộ C (17d) = Bộ D (119d)"),
        ("Lưu vào CSDL (database.py)", "SQLite: audio_files + audio_features (JSON 119d) + feature_definitions"),
        ("Tính normalization_stats", "Mean và Std của 119 chiều trên 623 file → lưu vào normalization_stats"),
    ]
    for i, (title, desc) in enumerate(offline_steps, 1):
        p = doc.add_paragraph(style="List Number")
        r = p.add_run(f"{title}: "); r.bold = True; r.font.size = Pt(11)
        p.add_run(desc).font.size = Pt(11)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    add_para(doc, "\nLuồng Online – Xử lý truy vấn (search.py):", bold=True)
    online_steps = [
        ("Nhận file truy vấn", "Đầu vào: file âm thanh mới (.wav/.mp3/.flac/.ogg) – thuộc nhạc cụ đã có hoặc chưa có trong CSDL"),
        ("Tiền xử lý query", "Cùng quy trình với luồng Offline: mono 22.050 Hz → trim → giới hạn 5s → normalize → pad"),
        ("Trích xuất đặc trưng query", "Trả về vector 119 chiều (Bộ D) hoặc vector con A/B/C theo cấu hình"),
        ("Tải ma trận CSDL", "Đọc toàn bộ N=623 vector đặc trưng và tham số chuẩn hóa từ SQLite"),
        ("Chuẩn hóa z-score", "Áp dụng mean/std từ normalization_stats lên cả vector query lẫn ma trận CSDL"),
        ("Tính độ tương đồng", "Cosine Similarity hoặc Euclidean Similarity trên vector z-score (similarity.py)"),
        ("Xếp hạng và trả kết quả", "Sắp xếp 623 ứng viên giảm dần; trả Top-K (mặc định K=5) kèm điểm % tương đồng"),
        ("Ghi log", "Lưu truy vấn vào bảng query_logs: file query, bộ đặc trưng, metric, Top-1, kết quả đầy đủ"),
    ]
    for i, (title, desc) in enumerate(online_steps, 1):
        p = doc.add_paragraph(style="List Number")
        r = p.add_run(f"{title}: "); r.bold = True; r.font.size = Pt(11)
        p.add_run(desc).font.size = Pt(11)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    add_para(doc, "\nBảng mô tả chi tiết Input/Output từng module:", bold=True)
    tbl_modules = doc.add_table(rows=7, cols=4)
    tbl_modules.style = "Table Grid"
    add_table_header_row(tbl_modules, ["Module/File", "Chức năng", "Đầu vào (Input)", "Đầu ra (Output)"], "#1A5276")
    module_data = [
        ("src/preprocessing.py", "Tiền xử lý âm thanh",
         "Đường dẫn file âm thanh",
         "Mảng numpy float32 (n_samples,), PreprocessInfo"),
        ("src/feature_sets.py", "Trích xuất 119 đặc trưng",
         "Mảng numpy float32 (n_samples,), sr=22050",
         "Dict {'A': 24d, 'B': 78d, 'C': 17d, 'D': 119d}"),
        ("src/database.py", "Quản trị CSDL SQLite",
         "Các hàm nhận đường dẫn DB và dữ liệu",
         "DataFrames, numpy arrays, dict thống kê"),
        ("scripts/ingest_to_db.py", "Nạp toàn bộ dataset",
         "Thư mục dataset_raw/, đường dẫn DB",
         "CSDL SQLite đầy đủ (wind_instruments.db)"),
        ("src/similarity.py", "Tính độ tương đồng",
         "Vector query (dim,), ma trận DB (N×dim), means, stds",
         "Mảng scores (N,) ∈ [0,1]"),
        ("src/search.py", "Pipeline tìm kiếm đầy đủ",
         "Đường dẫn file âm thanh, cấu hình (bộ, metric, K)",
         "SearchResult: Top-K + đặc trưng trung gian + log"),
    ]
    for i, row_data in enumerate(module_data, 1):
        fill_table_row(tbl_modules, i, row_data, center_cols=[0])

    # 4b – Minh họa kết quả trung gian
    add_heading(doc, "4b. Minh họa kết quả trung gian quá trình truy vấn", 2)
    add_para(doc,
        "Dưới đây là kết quả chi tiết của hai truy vấn thực tế chạy trên hệ thống, "
        "minh họa đầy đủ từ giá trị đặc trưng thô đến kết quả xếp hạng cuối cùng.")

    # Truy vấn 1 – Flute_030
    add_heading(doc, "Truy vấn 1: Flute_030.wav (nhạc cụ đã có trong CSDL)", 3)
    add_para(doc, "Thông tin file:", bold=True)
    add_para(doc, "• File: Flute_030.wav | Nhạc cụ: Flute | Độ dài gốc: 0.967s | Độ dài sau xử lý: 0.967s")
    add_para(doc, "• Bộ đặc trưng: D (119 chiều) | Độ đo: Cosine Similarity | Loại bỏ bản thân: Có")

    q1_path = DATA_DIR / "sample_query_flute.json"
    if q1_path.exists():
        q1 = json.loads(q1_path.read_text(encoding="utf-8"))
        add_para(doc, "\nGiá trị 10 đặc trưng đầu tiên (Bộ A – Thời gian/Phổ):", bold=True)
        tbl_feat1 = doc.add_table(rows=11, cols=3)
        tbl_feat1.style = "Table Grid"
        add_table_header_row(tbl_feat1, ["Tên đặc trưng", "Giá trị thô", "Giá trị z-score"], "#1A5276")
        for i in range(10):
            fill_table_row(tbl_feat1, i+1, [
                q1["feature_names"][i],
                f"{q1['query_vec_raw'][i]:.5f}",
                f"{q1['query_vec_zscore'][i]:.4f}",
            ], center_cols=[1, 2])

        add_para(doc, "\nTop-5 kết quả xếp giảm dần theo độ tương đồng:", bold=True)
        tbl_top1 = doc.add_table(rows=6, cols=5)
        tbl_top1.style = "Table Grid"
        add_table_header_row(tbl_top1, ["Hạng", "Nhạc cụ", "Tên file", "Tương đồng (%)", "Ghi chú"], "#1A5276")
        for i, r in enumerate(q1["top_k"], 1):
            note = "✓ Đúng lớp" if r["instrument"] == "Flute" else "✗ Sai lớp"
            fill_table_row(tbl_top1, i, [
                f"#{r['rank']}", r["instrument"], r["filename"],
                f"{r['similarity_pct']:.2f}%", note,
            ], center_cols=[0, 3, 4])

        if "group_distances" in q1 and q1["group_distances"]:
            add_para(doc, "\nKhoảng cách z-score theo nhóm đặc trưng A, B, C:", bold=True)
            tbl_gd1 = doc.add_table(rows=6, cols=5)
            tbl_gd1.style = "Table Grid"
            add_table_header_row(tbl_gd1, ["Hạng", "Nhạc cụ", "d(A) 24d", "d(B) 78d", "d(C) 17d"], "#1A5276")
            for i, (r, gd) in enumerate(zip(q1["top_k"], q1["group_distances"]), 1):
                fill_table_row(tbl_gd1, i, [
                    f"#{r['rank']}", r["instrument"],
                    f"{gd[0]:.3f}", f"{gd[1]:.3f}", f"{gd[2]:.3f}",
                ], center_cols=[0, 2, 3, 4])

    add_para(doc,
        "\nNhận xét: File Flute_030.wav có độ dài 0.967s (ngắn), dẫn đến đặc trưng pYIN và điều hòa (Bộ C) "
        "kém tin cậy; Top-1 trả về Clarinet thay vì Flute. Đây là trường hợp điển hình cho thấy giới hạn "
        "của hệ thống với file ngắn – phù hợp với nhận xét trong Mục 1.7 của báo cáo Phần 1&2.",
        italic=True)

    # Truy vấn 2 – Oboe_030
    doc.add_paragraph()
    add_heading(doc, "Truy vấn 2: Oboe_030.wav (nhạc cụ đã có trong CSDL)", 3)
    add_para(doc, "Thông tin file:", bold=True)
    add_para(doc, "• File: Oboe_030.wav | Nhạc cụ: Oboe | Độ dài gốc: 0.967s | Độ dài sau xử lý: 0.943s")
    add_para(doc, "• Bộ đặc trưng: D (119 chiều) | Độ đo: Cosine Similarity | Loại bỏ bản thân: Có")

    q2_path = DATA_DIR / "sample_query_oboe.json"
    if q2_path.exists():
        q2 = json.loads(q2_path.read_text(encoding="utf-8"))
        add_para(doc, "\nTop-5 kết quả xếp giảm dần theo độ tương đồng:", bold=True)
        tbl_top2 = doc.add_table(rows=6, cols=5)
        tbl_top2.style = "Table Grid"
        add_table_header_row(tbl_top2, ["Hạng", "Nhạc cụ", "Tên file", "Tương đồng (%)", "Ghi chú"], "#1A5276")
        for i, r in enumerate(q2["top_k"], 1):
            note = "✓ Đúng lớp" if r["instrument"] == "Oboe" else "✗ Sai lớp"
            fill_table_row(tbl_top2, i, [
                f"#{r['rank']}", r["instrument"], r["filename"],
                f"{r['similarity_pct']:.2f}%", note,
            ], center_cols=[0, 3, 4])

        if "group_distances" in q2 and q2["group_distances"]:
            add_para(doc, "\nKhoảng cách z-score theo nhóm đặc trưng A, B, C:", bold=True)
            tbl_gd2 = doc.add_table(rows=6, cols=5)
            tbl_gd2.style = "Table Grid"
            add_table_header_row(tbl_gd2, ["Hạng", "Nhạc cụ", "d(A) 24d", "d(B) 78d", "d(C) 17d"], "#1A5276")
            for i, (r, gd) in enumerate(zip(q2["top_k"], q2["group_distances"]), 1):
                fill_table_row(tbl_gd2, i, [
                    f"#{r['rank']}", r["instrument"],
                    f"{gd[0]:.3f}", f"{gd[1]:.3f}", f"{gd[2]:.3f}",
                ], center_cols=[0, 2, 3, 4])

    add_para(doc,
        "\nNhận xét: Oboe_030.wav cho kết quả rất tốt – Top-5 toàn bộ là Oboe. "
        "Oboe có âm sắc đặc trưng (nasal, giàu hài, formant rõ ở 1–1.5 kHz) nên dễ nhận diện. "
        "Khoảng cách Bộ C (điều hòa, 17 chiều) nhỏ hơn nhiều so với Bộ B (MFCC, 78 chiều), "
        "phản ánh đúng đặc tính giàu hài và cấu trúc hài ổn định của Oboe.",
        italic=True)

    # 4c – Đánh giá kết quả
    doc.add_page_break()
    add_heading(doc, "4c. Đánh giá kết quả đạt được", 2)
    add_para(doc,
        "Hệ thống được đánh giá bằng phương pháp Leave-One-Out (LOO): lần lượt dùng từng file "
        "trong 623 file làm query, tìm Top-5 từ 622 file còn lại, so sánh nhãn nhạc cụ. "
        "Các chỉ số đánh giá: Precision@1 (P@1), Precision@5 (P@5), MAP@5 (Mean Average Precision@5).")

    add_para(doc, "\nBảng tổng hợp hiệu năng theo bộ đặc trưng và độ đo:", bold=True)
    summary_csv = DATA_DIR / "eval_summary.csv"
    if summary_csv.exists():
        df_sum = pd.read_csv(summary_csv)
        tbl_eval = doc.add_table(rows=len(df_sum)+1, cols=7)
        tbl_eval.style = "Table Grid"
        add_table_header_row(tbl_eval, list(df_sum.columns), "#1A5276")
        for i, row in df_sum.iterrows():
            fill_table_row(tbl_eval, i+1, [str(v) for v in row.values], center_cols=[0,1,2,3,4,5,6])
    else:
        add_para(doc, "[Chưa có file eval_summary.csv]", italic=True)

    add_figure(doc, FIG_DIR / "fig_comparison_fsets.png",
               "Hình 1. So sánh P@1 và MAP@5 theo bộ đặc trưng và độ đo (LOO, 623 file)", width_cm=15)
    add_figure(doc, FIG_DIR / "fig_confusion_matrix_D_cosine.png",
               "Hình 2. Ma trận nhầm lẫn – Bộ D (119d), Cosine Similarity, LOO trên 623 file", width_cm=14)
    add_figure(doc, FIG_DIR / "fig_p1_per_instrument.png",
               "Hình 3. Precision@1 theo từng nhạc cụ – Bộ D, Cosine Similarity", width_cm=14)
    add_figure(doc, FIG_DIR / "fig_distance_distribution.png",
               "Hình 4. Phân bố khoảng cách z-score trong-lớp và ngoài-lớp (Bộ D 119d)", width_cm=14)

    # Phân tích kết quả
    add_heading(doc, "Phân tích kết quả đánh giá", 3)
    add_para(doc, "1. So sánh các bộ đặc trưng:", bold=True)
    add_para(doc,
        "• Bộ D (119d, kết hợp) đạt hiệu năng cao nhất: P@1=88.4%, MAP@5=88.8% (Euclidean) và "
        "P@1=88.1%, MAP@5=88.5% (Cosine). Chứng tỏ việc kết hợp cả ba nhóm đặc trưng bổ sung "
        "thông tin cho nhau, nâng hiệu năng lên so với từng bộ riêng lẻ.\n"
        "• Bộ A (24d) và Bộ B (78d) đạt hiệu năng tốt (~84–85%), cho thấy ngay cả các đặc trưng "
        "phổ/MFCC đơn thuần cũng đủ phân biệt phần lớn nhạc cụ bộ hơi.\n"
        "• Bộ C (17d – điều hòa) đứng riêng chỉ đạt P@1≈57.5%. Bộ C phụ thuộc nhiều vào pYIN "
        "(ước lượng f0), không ổn định với file ngắn (<0.5s, chiếm 115/623 file = 18.5%).")
    add_para(doc, "\n2. Cosine vs Euclidean:", bold=True)
    add_para(doc,
        "Hai độ đo cho kết quả rất tương đương (chênh lệch <0.4% P@1). "
        "Euclidean nhỉnh hơn một chút ở P@1 với Bộ D (88.44% vs 88.12%) nhưng "
        "Cosine nhỉnh hơn ở P@5 (75.25% vs 74.09%), gợi ý Cosine tốt hơn cho Top-K > 1.")
    add_para(doc, "\n3. P@1 theo họ nhạc cụ:", bold=True)
    add_para(doc,
        "P@1 theo họ (93.1%) cao hơn đáng kể so với P@1 theo nhạc cụ (88.4%), "
        "nghĩa là hệ thống nhầm lẫn chủ yếu giữa các nhạc cụ trong cùng họ "
        "(flute↔piccolo↔recorder, trumpet↔trombone, clarinet↔oboe).")
    add_para(doc, "\n4. Phân bố khoảng cách:", bold=True)
    add_para(doc,
        "Khoảng cách Euclidean z-score trung bình trong cùng nhạc cụ (12.36) nhỏ hơn "
        "khoảng cách ngoài lớp (14.89), tuy nhiên hai phân bố chồng lấp đáng kể, "
        "phản ánh thách thức phân biệt các nhạc cụ có âm sắc gần nhau.")

    add_heading(doc, "Hạn chế và hướng khắc phục", 3)
    limitations = [
        ("File ngắn (<0.5s)", "115 file (18.5%) làm Bộ C kém tin cậy vì pYIN không ước lượng được f0 chính xác. "
         "Hướng khắc phục: đánh dấu is_short và dùng bộ đặc trưng chỉ gồm A+B cho file ngắn."),
        ("Mất cân bằng lớp", "Piccolo (10), Ocarina (13) ít file → đặc trưng thống kê kém đại diện. "
         "Hướng khắc phục: thu thập thêm file, hoặc dùng class weight khi đánh giá."),
        ("Phân biệt trong cùng họ", "Flute↔Piccolo↔Recorder và Trombone↔French Horn vẫn nhầm lẫn nhiều. "
         "Hướng khắc phục: thêm đặc trưng formant, hoặc dùng log-mel spectrogram làm đầu vào CNN."),
        ("Nhạc cụ ngoài CSDL", "Với nhạc cụ chưa có trong CSDL, hệ thống trả về nhạc cụ gần nhất về âm sắc, "
         "không thể xác nhận 'không tồn tại'. Hướng khắc phục: thêm ngưỡng độ tương đồng tối thiểu."),
    ]
    for title, desc in limitations:
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(f"{title}: "); r.bold = True; r.font.size = Pt(11)
        p.add_run(desc).font.size = Pt(11)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # Mô tả app.py
    add_heading(doc, "4d. Giao diện demo hệ thống (app.py)", 2)
    add_para(doc,
        "File app.py triển khai giao diện web bằng Streamlit để demo trực tiếp hệ thống tìm kiếm. "
        "Khởi chạy bằng lệnh: streamlit run app.py")
    features_app = [
        "Tải lên file âm thanh (.wav/.mp3/.flac/.ogg) và nghe trực tiếp trong trình duyệt.",
        "Chọn bộ đặc trưng (A/B/C/D), độ đo (cosine/euclidean) và số kết quả K.",
        "Hiển thị thông tin tiền xử lý, giá trị 10 đặc trưng đầu (thô và z-score).",
        "Bảng Top-K kết quả xếp giảm dần kèm nút nghe từng file kết quả.",
        "Bảng khoảng cách theo nhóm A/B/C cho Top-K khi dùng Bộ D.",
        "Thống kê tổng quan CSDL (số file, số nhạc cụ, số lượt truy vấn) trong sidebar.",
    ]
    for feat in features_app:
        p = doc.add_paragraph(feat, style="List Bullet")
        p.runs[0].font.size = Pt(11)

    # ── Kết luận
    add_heading(doc, "KẾT LUẬN PHẦN 3 & 4", 1)
    add_para(doc,
        "Nhóm đã triển khai thành công toàn bộ pipeline từ tiền xử lý, trích xuất 119 đặc trưng "
        "(bộ A/B/C/D), xây dựng hệ CSDL SQLite quản trị đặc trưng cho 623 file âm thanh, "
        "đến hệ thống tìm kiếm tương đồng trả về Top-5 xếp giảm dần. "
        "Kết quả đánh giá LOO cho thấy:\n"
        "• Hiệu năng tốt nhất: Bộ D (119d) + Euclidean → P@1 = 88.44%, MAP@5 = 88.84%.\n"
        "• Đặc trưng kết hợp (A+B+C) vượt trội từng bộ đơn lẻ, xác nhận giá trị bổ sung của ba nhóm.\n"
        "• Hệ thống hoạt động tốt với nhạc cụ đã có trong CSDL; với nhạc cụ chưa có, "
        "trả về nhạc cụ cùng họ gần nhất về âm sắc.\n"
        "• Hạn chế chính: file ngắn (<0.5s) làm giảm độ chính xác Bộ C; mất cân bằng lớp "
        "với Piccolo và Ocarina; nhầm lẫn trong cùng họ nhạc cụ.\n"
        "Hướng phát triển: thêm đặc trưng formant, dùng CNN với log-mel spectrogram, "
        "cân bằng lớp bằng augmentation dữ liệu, và thêm ngưỡng độ tương đồng tối thiểu.")

    doc.save(str(OUT_PATH))
    print(f"✅ Đã tạo file báo cáo: {OUT_PATH}")
    print(f"   Kích thước: {OUT_PATH.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    build_report()
