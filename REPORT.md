# Báo cáo Day 18

Mã số: 2A202603133
Link fork GitHub: https://github.com/Virgoboyy/K5-L2L3-Lab-Day18-NguyenHuyVuong-2A202603133-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (T4 GPU)

## 1. Dữ liệu và rà nhãn

Kết quả rà nhãn từ lệnh `python scripts/lab.py labels`:
- Tập `test_real` (24 ảnh): sau khi rà còn 103 `car` và 22 `person`. So với nhãn gán sẵn của YOLO26x: **giữ nguyên 124, chỉnh 1, thêm 0, xóa 18**.
- Tập `real_train` (30 ảnh): sau khi rà còn 137 `car` và 10 `person`. So với nhãn gán sẵn: **giữ nguyên 147, chỉnh 0, thêm 0, xóa 30**.

Các lỗi phổ biến của nhãn gán sẵn là gán nhầm người đang đi xe đạp/xe máy thành `person`, gán thừa các vật thể ở rất xa có kích thước nhỏ hơn 12×12 pixel hoặc gán nhầm xe buýt. Ví dụ, ở ảnh `r011.jpg` (tập `test_real`), mình đã xóa 2 box `person` không đạt quy tắc và thu gọn lại 1 box `car` cho sát phần nhìn thấy; ở ảnh `r031.jpg` (tập `test_real`) đã xóa 3 box thừa; ở ảnh `r047.jpg` và `r058.jpg` (tập `real_train`) mỗi ảnh đã xóa 2 box thừa/quá nhỏ. Trường hợp khó quyết định nhất là các xe đỗ nối đuôi nhau bị che khuất phần lớn thân xe ở vùng bóng râm (như trên `r028.jpg` và `r058.jpg`), cần phóng to kiểm tra phần nhìn thấy còn lớn hơn ngưỡng 12×12 pixel hay không để quyết định giữ hay xóa.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 59.1

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 37.3 | 61.9 | 12.7 | 51.1 |
| synth_only | 40.9 | 53.1 | 28.7 | 100.0 |

Mô hình `synth_only` đạt tuyệt đối 100.0 AP50 trên `test_synth` nhưng rớt xuống chỉ còn 40.9 AP50 trên `test_real`, tạo ra **domain gap 59.1 điểm AP50**. Ngược lại, `real_only` chỉ đạt 37.3 AP50 (đặc biệt `person` rất thấp ở mức 12.7) do tập `real_train` chỉ có 30 ảnh với vỏn vẹn 10 nhãn `person`.

Quan sát `results/synth_only_misses.jpg`, trên ảnh `r028.jpg` mô hình chỉ bắt được chiếc bán tải trắng lớn ở gần và một xe phía sau, bỏ sót hàng loạt xe đỗ san sát bị che khuất một phần cùng người đi bộ ở xa; tương tự trên `r020.jpg`, mô hình bỏ sót nhiều xe cỡ nhỏ ở hai bên ngã tư và xe van trắng bên trái. Nguyên nhân xuất phát từ khác biệt rõ rệt giữa hai domain: ảnh thật (dashcam) có ánh sáng ngược, bóng đổ gắt dưới tán cây, phản xạ kính lái và nhiều xe đỗ chồng lấn ở xa; trong khi ảnh mô phỏng CARLA có bề mặt mịn, ít nhiễu cảm biến, không có phản xạ kính lái và ít tình huống xe đỗ dày đặc che khuất nhau.

## 3. Quá trình thử nghiệm

- **Lượt `thu1`** (`real: 1`, `synth.count: 200`, không augmentation):
  - *Giả thuyết*: Trộn thêm 200 ảnh mô phỏng vào 30 ảnh thật sẽ bổ sung mạnh mẫu `person` và `car`, giúp tăng AP50 thật so với `real_only`.
  - *Kết quả*: AP50 thật tăng vọt từ 37.3 lên **51.6** (`car` 70.2, `person` 33.0; tăng +14.3 điểm).
  - *Quyết định*: Trộn synthetic rất hiệu quả. Tuy nhiên 200 ảnh synth ngẫu nhiên chứa cả ảnh ban đêm/mưa/sương trong khi ảnh thật chụp ban ngày, đồng thời tỷ lệ 30 thật / 200 synth khiến ảnh synth áp đảo. Ở lượt sau sẽ lọc ảnh synth ban ngày rõ trời và tăng lặp ảnh thật.

- **Lượt `thu2`** (`real: 3` → 90 lượt thật, lọc `synth`: `night: 0, rain: 0, fog: 0`, `count: 112`, không augmentation):
  - *Giả thuyết*: Chỉ lấy toàn bộ 112 ảnh synth ban ngày không mưa/sương (cùng điều kiện ánh sáng với ảnh thật) và lặp ảnh thật 3 lần sẽ giảm domain gap.
  - *Kết quả*: AP50 thật đạt **47.0** (`car` 68.6, `person` 25.5), giảm 4.6 điểm so với `thu1`. Việc giảm từ 200 xuống 112 ảnh synth làm mất đa dạng bối cảnh/mẫu `person`, còn lặp nguyên xi 30 ảnh thật 3 lần dễ gây overfit khi chưa có augmentation.
  - *Quyết định*: Giữ bộ dữ liệu cân bằng `90 thật + 112 synth ban ngày` nhưng bổ sung augmentation đơn giản để tránh overfit.

- **Lượt `thu3`** (từ `thu2`, thêm augmentation đơn giản: `fliplr: 0.5, hsv_h: 0.015, hsv_s: 0.5, hsv_v: 0.4, scale: 0.4, translate: 0.1`):
  - *Giả thuyết*: Biến đổi màu sắc HSV và hình học đơn giản (lật ngang, thu phóng, dịch chuyển) giúp mô hình khái quát hóa tốt hơn trên 30 ảnh thật lặp 3 lần và đa dạng hóa kích thước vật thể.
  - *Kết quả*: AP50 thật tăng mạnh lên **58.0** (+11.0 điểm so với `thu2`), `car` đạt 74.2 và `person` nhảy lên 41.9.
  - *Quyết định*: Augmentation đơn giản mang lại cải thiện rất lớn. Tiếp tục thử nghiệm augmentation nâng cao (`mosaic`, `mixup`) ở lượt sau.

- **Lượt `thu4`** (từ `thu3`, bật thêm augmentation nâng cao online: `mosaic: 0.8, mixup: 0.15`):
  - *Giả thuyết*: `mosaic` và `mixup` giúp tăng số lượng vật thể cỡ nhỏ và tình huống bị che khuất trong mỗi ảnh huấn luyện.
  - *Kết quả*: AP50 thật giảm xuống **52.0** (`car` 68.7, `person` 35.2) dù Precision tăng lên 77.9. Nguyên nhân là `mosaic` + `mixup` làm phân phối ảnh phức tạp hơn đáng kể nên 400 bước lặp ở độ phân giải 480 chưa đủ để mô hình hội tụ hết.
  - *Quyết định*: Thử hai hướng tiếp theo: (1) dùng augmentation nâng cao offline (đổi màu FDA + dán vật thể) ở `thu5`, và (2) tăng độ phân giải + số bước lặp + mở khóa backbone ở `thu6` để khai thác triệt để `mosaic` + `mixup`.

- **Lượt `thu5`** (từ `thu4`, thêm `offline`: `copies: 1, apply_to: "synth", style: "fda", paste_car: 2, paste_person: 3` → thêm 112 ảnh biến đổi):
  - *Giả thuyết*: Dùng FDA mượn phổ màu từ `real_train` lên ảnh synth và dán thêm `person`/`car` cỡ nhỏ sẽ kéo ảnh synth gần ảnh thật hơn và cải thiện mạnh lớp `person`.
  - *Kết quả*: AP50 thật bật tăng lại lên **57.9** (+5.9 điểm so với `thu4`), đặc biệt **`person` tăng mạnh từ 35.2 lên 46.7**. Khi soát `results/thu5_augmented.jpg`, ảnh sau FDA đổi tông ánh sáng rõ rệt nhưng đôi chỗ xuất hiện quầng màu nhẹ, còn một số xe dán thêm (ví dụ chiếc xe đỏ dán trên nền đường gần xe buýt CARLA) hơi thiếu bóng đổ tiếp đất, khiến `car` chỉ giữ ở mức 69.0.
  - *Quyết định*: Chuyển sang thử tối ưu cấu hình huấn luyện (`imgsz`, `iterations`, `freeze`) trên nền `thu4` để không bị nhiễu màu/viền dán từ offline nhưng vẫn học đủ sâu với `mosaic` + `mixup`.

- **Lượt `thu6`** (từ `thu4`, giữ `90 thật + 112 synth ban ngày` và `augment` gồm cả đơn giản + `mosaic`/`mixup`, nâng `imgsz: 640`, `iterations: 800`, `freeze: 0`):
  - *Giả thuyết*: Nâng độ phân giải đầu vào lên 640 giúp giữ chi tiết vật thể nhỏ ở xa, tăng 800 bước lặp giúp `mosaic` + `mixup` hội tụ đủ, và mở khóa backbone (`freeze: 0`) giúp toàn bộ mạng thích nghi với đặc trưng ảnh thật.
  - *Kết quả*: Đạt mức cao nhất **62.7 AP50** (`car` **78.2**, `person` **47.1**, Recall **70.4**, Precision **73.9**). Soát `results/thu6_batch.jpg` (các ảnh `r045.jpg`, `r054.jpg`, `r075.jpg`, `train-s-03-0057.jpg`) cho thấy sau khi ghép mosaic, thu phóng và đổi màu, cả `car` lẫn `person` vẫn rõ nét và box bám sát phần nhìn thấy. Soát `results/thu6_misses.jpg` cho thấy số khung xanh trên `r028.jpg` và `r019.jpg` tăng vượt trội so với `synth_only_misses.jpg`, chỉ còn sót một số xe bị che sâu hoặc người đứng sát nhau ở xa.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| synth_only | 0+448+0 | 400 | 480 | 10 | 40.9 | 53.1 | 28.7 | 36.8 | 83.6 | 100.0 |
| real_only | 30+0+0 | 400 | 480 | 10 | 37.3 | 61.9 | 12.7 | 49.6 | 72.9 | 51.1 |
| thu6 | 90+112+0 | 800 | 640 | 0 | 62.7 | 78.2 | 47.1 | 70.4 | 73.9 | 99.5 |
| thu3 | 90+112+0 | 400 | 480 | 10 | 58.0 | 74.2 | 41.9 | 60.0 | 74.3 | 99.8 |
| thu5 | 90+112+112 | 400 | 480 | 10 | 57.9 | 69.0 | 46.7 | 54.4 | 71.6 | 100.0 |
| thu4 | 90+112+0 | 400 | 480 | 10 | 52.0 | 68.7 | 35.2 | 53.6 | 77.9 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 51.6 | 70.2 | 33.0 | 58.4 | 73.7 | 100.0 |
| thu2 | 90+112+0 | 400 | 480 | 10 | 47.0 | 68.6 | 25.5 | 56.0 | 77.8 | 99.8 |

Cấu hình được chọn là **`thu6`** (`experiments/thu6.json`), đạt **62.7 AP50** trên tập `test_real`, cải thiện **+25.4 điểm AP50** so với baseline `real_only` (37.3 AP50), trong đó `car` tăng +16.3 điểm (61.9 → 78.2) và `person` tăng +34.4 điểm (12.7 → 47.1).

**Giới hạn của bằng chứng**: Toàn bộ 6 cấu hình thử nghiệm đều được so sánh và chọn lọc trên cùng một tập 24 ảnh `test_real` (chỉ có 103 `car` và 22 `person`). Vì kích thước tập kiểm thử rất nhỏ (mỗi 1 `person` bị phát hiện thêm hoặc sót đã làm đổi mạnh AP50 lớp `person`) và bị dùng lặp lại để chọn siêu tham số, điểm số 62.7 có nguy cơ bị lạc quan nhẹ (overfit vào tập validation `test_real`) và có thể dao động khi chạy trên seed khác hoặc trên tập ảnh chấm riêng của Coach.
