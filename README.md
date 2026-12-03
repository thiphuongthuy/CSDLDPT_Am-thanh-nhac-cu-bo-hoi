# Trích xuất 20 đặc trưng âm thanh

## Bộ đặc trưng A–D (theo Bảng 1 và 2)

Mô-đun [src/feature_sets.py](src/feature_sets.py) tạo một vector cố định cho
mỗi audio, phù hợp trực tiếp với các mô hình phân loại. Bốn bộ có đúng số chiều
trong bảng: A = 24, B = 78, C = 17 và D = 119.

```powershell
python src\feature_sets.py --input dataset_raw --output data\features_D.csv --set D
```

Thay `D` bằng `A`, `B` hoặc `C` để xuất riêng từng bộ. CSV gồm hai cột mô tả
`file_path`, `instrument`, sau đó là các đặc trưng số. Các phép tính dùng audio
mono 22.05 kHz, STFT 2048 mẫu và hop 512 mẫu.

File [src/feature_extraction.py](src/feature_extraction.py) trích xuất 20 đặc trưng cho từng audio trong `dataset_raw`.

## Các đặc trưng

1. `f0` (Hz) và 2. `pitch` (MIDI)
3. `spectral_centroid`; 4. `spectral_bandwidth`; 5. `spectral_rolloff`; 6. `spectral_flatness`
7. `hnr`; 8. `harmonic_energy`; 9. `harmonic_distribution` (harmonic bậc 1–10); 10. `inharmonicity`
11. `mfcc` (20 hệ số/frame); 12. `delta_mfcc`
13. `attack`; 14. `decay`; 15. `sustain`; 16. `release` (đều tính bằng giây)
17. `envelope`; 18. `rms_energy`; 19. `zero_crossing_rate`
20. `mel_spectrogram` (128 Mel bands)

> RMS Energy là năng lượng/cường độ tín hiệu; Zero Crossing Rate là tốc độ đổi dấu, thường phản ánh thành phần cao tần và nhiễu.

## Cài đặt

Cần Python 3.10+ có `pip`:

```powershell
python --version
python -m pip --version
python -m pip install -r requirements.txt
```

Nếu `python -m pip --version` báo lỗi, hãy cài Python từ [python.org](https://www.python.org/downloads/) và chọn **Add Python to PATH** khi cài.

## Chạy toàn bộ dataset

Mở PowerShell tại thư mục dự án, rồi chạy:

```powershell
python src\feature_extraction.py --input dataset_raw --output data\features
```

Hoặc chỉ chạy cho một nhạc cụ:

```powershell
python src\feature_extraction.py --input "dataset_raw\Flute" --output "data\flute_features"
```

## Kết quả

```text
data/features/
├── audio_features.csv
└── features/
    ├── Flute/Flute_001.npz
    └── Trumpet/Trumpet_001.npz
```

- `audio_features.csv`: một dòng/audio. Các feature theo frame được lấy trung bình, thuận tiện cho KNN, SVM, Random Forest.
- File `.npz`: giữ nguyên đủ 20 feature. Dùng dữ liệu này nếu cần MFCC hoặc Mel Spectrogram theo thời gian, chẳng hạn cho CNN.

Đọc một file `.npz`:

```python
import numpy as np
features = np.load("data/features/features/Flute/Flute_001.npz")
print(features.files)                         # 20 tên feature
print(features["mfcc"].shape)                 # (20, số frame)
print(features["mel_spectrogram"].shape)      # (128, số frame)
```
