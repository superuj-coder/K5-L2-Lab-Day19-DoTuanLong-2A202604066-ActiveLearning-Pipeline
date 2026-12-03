# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO), Ultralytics 8.4.214, PyTorch 2.15.0 CPU.
- **Bộ test:** 30 ảnh, gồm 124 box: `car` 89, `truck` 21 và `pedestrian` 14. Bộ test được khóa bằng SHA-256 `8398c11008d8349275aea57a73bed1ffd39327959dd71bf4dfc6e25bac9896e2` trước khi chạy baseline.
- **Cách chọn vòng 0:** dùng seed 42 và chia đều theo recording, đồng thời loại các ảnh cùng đoạn ghi cách nhau dưới 3 giây. Cách này tạo 20 ảnh đa dạng hơn so với lấy 20 frame liên tiếp và không dùng thông tin từ test.
- **Quy ước gán nhãn:** áp dụng ngưỡng chiều cao 16 px, box ôm phần nhìn thấy và bỏ bus/rơ-moóc theo guideline. Trong lần chạy này, nhãn test và round0 được khởi tạo bằng YOLO26 ở ngưỡng confidence 0,08 rồi lọc box trùng IoU > 0,90; round1 và round2 dùng nguyên pre-label của model, chỉ loại 2 box gần trùng ở round1. Vì chưa có bước rà soát thủ công từng ảnh, kết quả này là một baseline tự động và không thay thế yêu cầu tự gán/duyệt nếu quy định lớp không cho phép AI hỗ trợ.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.995 | 0.959 | 0.758 | 0.847 | 0.986 | 1.000 | 1.000 |
| round0 | 20 | 0.877 | 0.854 | 0.710 | 0.775 | 0.928 | 0.733 | 0.971 |
| round1 | 35 | 0.791 | 0.849 | 0.726 | 0.783 | 0.918 | 0.500 | 0.957 |
| round2 | 50 | 0.837 | 0.866 | 0.782 | 0.822 | 0.925 | 0.619 | 0.969 |

Các phase dùng cùng test, weight khởi tạo và cấu hình 50 epoch, ảnh 640 px, `freeze=23`, AdamW và seed 19.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 78 / 0 / 0 / 0 / 2 | `d19_191.jpg` (0,9066; 10 box ≥ 0,05): nhiều xe với confidence gần 0,5 làm tổng bất định cao. |
| round2 | 15 / 15 | 73 / 0 / 0 / 0 / 0 | `d19_157.jpg` (0,8610; 6 box ≥ 0,05): nhiều dự đoán trung gian khiến model chưa chắc chắn. |

Hai box bị xóa ở round1 là box gần trùng tại `d19_075.jpg` và `d19_141.jpg`. Số liệu trong bảng lấy trực tiếp từ `labels/roundN.edits.json` và `scores.csv`.

## 4. Phân tích

- **So với baseline COCO:** round2 thấp hơn baseline 0,158 mAP50. Theo lớp, `car` giảm 0,061, `truck` giảm 0,381 và `pedestrian` giảm 0,031. Baseline cao bất thường vì nhãn test được khởi tạo bằng chính YOLO26; đây là thiên lệch đo lường quan trọng, nên không thể kết luận baseline thực sự tốt gần tuyệt đối trên nhãn người.
- **Lớp tốt và kém:** `pedestrian` tốt nhất sau round2 (AP50 0,969), còn `truck` kém nhất (0,619). Tập train tích lũy có ít truck và model dễ nhầm truck/pickup/xe bị che thành car; recall truck chỉ 0,333 (7 TP, 14 FN).
- **Ví dụ bỏ sót:** `d19_212.jpg` có một truck bị bỏ sót; giả thuyết là xe nhỏ/xa hoặc hình dáng bị che nên confidence dưới ngưỡng. `d19_253.jpg` có một pedestrian bị bỏ sót do người nhỏ.
- **Ví dụ nhận nhầm:** `d19_111.jpg` có một car FP confidence 0,26; dự đoán sát ngưỡng có thể rơi vào vật thể xa hoặc box không đạt IoU 0,5. Ở `d19_049.jpg`, một truck thật bị model dự đoán thành car confidence 0,88, phù hợp với khó khăn phân biệt pickup/van/truck.
- **Ảnh active learning khác vòng 0:** vòng 0 được trải đều ngẫu nhiên theo recording để bao phủ dữ liệu. Vòng 1–2 tập trung vào ảnh có nhiều box confidence gần 0,5 (ví dụ `d19_191.jpg`, `d19_157.jpg`), đồng thời loại ảnh gần thời gian hoặc gần trùng hình. Vì vậy chúng khó hơn nhưng không nhất thiết cân bằng lớp; lớp truck vẫn thiếu tín hiệu.
- **Diễn biến:** round1 giảm mạnh do thêm pre-label tự động chưa được sửa thủ công và phân bố ảnh bất định khó. Round2 phục hồi 0,046 mAP50 so với round1, chủ yếu nhờ truck (+0,119) và car (+0,007), nhưng vẫn chưa vượt round0 hay baseline.

## 5. Giới hạn

- Bộ test chỉ có 30 ảnh từ ba đoạn ghi và nhiều frame cùng miền đường phố, nên khoảng tin cậy rộng và kết quả không đại diện cho thời tiết, camera, địa điểm hay mật độ giao thông khác. Các lớp cũng mất cân bằng (`car` 89 so với `truck` 21 và `pedestrian` 14).
- Hạn chế lớn nhất là nhãn được khởi tạo tự động và chưa rà thủ công từng ảnh. Điều này tạo quan hệ phụ thuộc giữa ground truth và baseline, làm AP50 baseline bị thổi phồng; các lỗi hệ thống của YOLO có thể tồn tại đồng thời ở nhãn và dự đoán.
- Tôi dừng ở round2 vì đây là vòng bắt buộc cuối và đã train đủ 50 epoch. Nếu có thêm hai giờ, tôi sẽ mở editor, ẩn box và duyệt thủ công toàn bộ test trước, sau đó rà các ảnh truck/pedestrian ở cả ba vòng, chạy lại từ round0 nếu bất kỳ nhãn train nào thay đổi, rồi mới cân nhắc round3.
