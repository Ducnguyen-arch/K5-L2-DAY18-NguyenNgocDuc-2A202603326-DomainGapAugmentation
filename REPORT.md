# Báo cáo Day 18

Mã số: 2A202603326
Link fork GitHub: https://github.com/Ducnguyen-arch/K5-L2-DAY18-NguyenNgocDuc-2A202603326-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, chạy trên CPU (Intel Xeon @ 2.20GHz, `torch+cpu`, không có GPU). Mỗi lượt 400 bước mất khoảng 16–24 phút.

## 1. Dữ liệu và rà nhãn

Kết quả lệnh `python scripts/lab.py labels`:

| Tập | Sau khi rà | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---|---:|---:|---:|---:|
| test (24 ảnh) | 80 car, 21 person | 91 | 7 | 3 | 45 |
| train (30 ảnh) | 125 car, 13 person | 128 | 5 | 5 | 44 |

Lỗi phổ biến nhất của nhãn YOLO26x gán sẵn là gán thừa: phải xóa 45 box ở tập test và 44 box ở tập train. Phần lớn box bị xóa là xe đỗ ở rất xa, nhỏ hơn khoảng 12×12 pixel hoặc bị che gần hết, và box trùng nhau trên cùng một chiếc xe. VD `r028.jpg`, nhãn gán sẵn có 13 car và 4 person, sau khi rà chỉ còn 5 car và 3 person vì dãy xe đỗ phía sau gần như không còn thấy hình dạng. `r024.jpg` giảm từ 8 xuống 3 car, còn `r014.jpg` bị xóa toàn bộ 2 box vì đó là đoạn đường trống, vật được gán chỉ là vài pixel ở cuối đường. Lỗi thứ hai là gán người đi xe đạp thành `person`: ở `r011.jpg` nên xóa 2 trong 4 person vì đó là người đang đạp xe gần gốc cây bên phải. Model cũng bỏ sót người đứng bên lề, nên thêm person ở `r026.jpg` (5 lên 6) và ở ảnh train `r058.jpg`.
Trường hợp khó quyết định là chiếc xe tải thùng màu trắng ở giữa `r011.jpg`, đây là xe tải chở hàng nên theo quy tắc vẫn tính là `car`. Một ca khó khác là người ở vỉa hè bên phải `r029.jpg` đi cạnh chiếc xe đạp: không rõ đang dắt hay đang đạp.
## 2. Baseline và domain gap

Domain gap (điểm AP50): 60.6

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 48.0 | 72.0 | 24.1 | 67.8 |
| synth_only | 39.2 | 59.2 | 19.3 | 99.8 |

Model `synth_only` gần như hoàn hảo trên ảnh mô phỏng (AP50 99.8) nhưng chỉ đạt 39.2 trên ảnh thật, nên gap là 99.8 − 39.2 = 60.6 điểm.`real_only` chỉ được 67.8 trên ảnh mô phỏng, chủ yếu vì person (40.5), cho thấy gap tồn tại theo cả hai chiều.

Trong `results/synth_only_misses.jpg`, ảnh `r028.jpg` minh họa rõ nhất: model chỉ tìm được chiếc bán tải trắng to ở góc phải, còn toàn bộ dãy xe đỗ nhỏ ở giữa và ba người đứng ở vỉa hè đều là khung đỏ. Ảnh `r032.jpg` cũng vậy, ba xe nhỏ bên trái, chiếc xe đỗ dưới bóng cây bên phải và hai người đứng ở góc phố đều bị bỏ sót, chỉ có một chiếc xe ở giữa đường được tìm thấy.

Khác biệt chính giữa hai miền là cỡ và bối cảnh của vật. Ảnh CARLA trong `results/synth_only_batch.jpg` thường có một người đứng ngay giữa khung hình trước một chiếc xe buýt to, nét và sạch, ánh sáng đồng đều hoặc ban đêm có phản chiếu mặt đường ướt. Ảnh thật thì vật nhỏ, xếp dày đặc bên lề, bị cây và xe khác che, có vệt phản chiếu của kính chắn gió, nắp capo xe ở mép dưới, ảnh bị mờ do chuyển động (`r030.jpg`) và màu ngả theo nắng chiều.

## 3. Quá trình thử nghiệm

Tất cả lượt dùng `iterations` 400, `imgsz` 480, `freeze` 10, seed 0 và lặp ảnh thật 1 lần (`real: 1`). Ảnh synthetic được lab chọn ngẫu nhiên theo seed từ toàn bộ 448 ảnh, không lọc theo điều kiện thời tiết.

**Lượt `thu1` – thêm 200 ảnh synthetic.** Giả thuyết: thêm ảnh mô phỏng giúp model thấy nhiều hình dạng xe và người hơn, nên AP50 trên ảnh thật sẽ tăng. Thay đổi so với `real_only`: `synth.count` 200, train trên 230 ảnh (`datasets/thu1/train.txt`). Kết quả: AP50 thật 48.4 (+0.4), car tăng lên 75.5 (+3.5) nhưng person giảm xuống 21.2 (−2.9). Quyết định: giảm lượng synthetic.

**Lượt `thu2` – giảm còn 100 ảnh synthetic.** Giả thuyết: tỉ lệ thật/synthetic cân bằng hơn (30/100) giữ được lợi ích về car mà ít làm hỏng miền thật. Thay đổi duy nhất: `synth.count` từ 200 xuống 100, tổng 130 ảnh. Kết quả: AP50 thật 49.3 (+1.3 so với `real_only`), car đạt cao nhất trong các lượt là 78.6, recall 64.4 và số dự đoán sai giảm từ 33 xuống 28. Tuy nhiên person vẫn yếu (20.0), vì synthetic hầu như chỉ có người đứng giữa khung hình, không giống người nhỏ ở lề đường. Quyết định: giữ 100 ảnh synthetic làm nền, từ đây thử augmentation để cải thiện person.

**Lượt `thu3` – augmentation đơn giản: lật ngang.** Giả thuyết: trong ảnh thật người và xe đỗ thường dồn về một bên lề, lật ngang với xác suất 0.5 tạo thêm biến thể vị trí và hướng mà không làm méo vật nên sẽ giúp phát hiện person. Thay đổi duy nhất so với `thu2`: `augment.fliplr` 0.5. Kết quả: AP50 thật 55.7, tăng 6.4 so với `thu2` và 7.7 so với `real_only`. Person tăng mạnh từ 20.0 lên 34.5, car giảm nhẹ còn 76.9, precision tăng lên 71.6 (25 dự đoán sai, ít nhất trong các lượt có ảnh thật). Soát `results/thu3_batch.jpg`: lật ngang giữ nguyên hình dạng nên xe ở `r046.jpg`, `r059.jpg` và người trong các ảnh CARLA như `train-s-01-0056.jpg`, `train-s-01-0030.jpg` vẫn dễ nhận ra, box vẫn ôm sát vật. Xe buýt trong ảnh CARLA không có box, đúng với quy tắc bỏ xe buýt.

**Lượt `thu4` – augmentation nâng cao: dán vật thể nhỏ.** Giả thuyết: loại vật còn bị bỏ sót nhiều nhất ở `thu3` là xe đỗ và người nhỏ đứng ở lề đường, nên dán thêm vật cỡ nhỏ vào đúng nền đường thật sẽ giúp model tìm được chúng, nhất là person. Thay đổi duy nhất so với `thu3`: `offline` với `copies` 1, `apply_to` `"real"`, `paste_car` 4, `paste_person` 3. Mỗi ảnh thật có thêm một bản sao được dán 1–4 ô tô và 0–3 người cắt từ CARLA, tổng 160 ảnh train (30 thật + 100 synthetic + 30 bản sao). Soát `results/thu4_augmented.jpg` và `results/thu4_batch.jpg`: vật được dán gần đường chân trời theo phối cảnh, box ôm sát vật dán (ví dụ `r058_c1.jpg`, `r063_c1.jpg`), xe có sẵn trong ảnh vẫn giữ box. Điểm chưa thật là vật dán không có bóng, màu và độ nét kiểu đồ họa CARLA, có khi sáng hơn cảnh xung quanh, và đôi khi người được dán đè lên một xe vừa dán (bản sao của `r045.jpg`). Kết quả: AP50 thật 58.1, tăng 2.4 so với `thu3` và 10.1 so với `real_only`. Person tăng từ 34.5 lên 40.4 và tìm đúng 12/21 người thay vì 6/21 (recall person 28.6 → 57.1), chủ yếu ở `r026.jpg` (2 → 4 người) và `r024.jpg` (0 → 2 người). Đổi lại person có 13 dự đoán sai thay vì 8. Car gần như giữ nguyên (76.9 → 75.8) nhưng ít dự đoán sai hơn (17 → 14). Recall chung tăng từ 62.4 lên 68.3, precision giữ ở 71.9. Trong `results/thu4_misses.jpg`, lỗi còn lại vẫn là vật rất nhỏ ở xa: bốn xe ở cuối đường trong `r019.jpg`, nhóm người đứng sát nhau bên trái `r015.jpg` và `r026.jpg`, dãy xe đỗ trong `r028.jpg`. Quyết định: chọn `thu4`.

File `experiments/synth_exclude.txt` (loại 7 ảnh `m002`, `m003`, `m011`, `m014`, `m022`, `m031`, `m035` chọn trong `offline/synth.html`) đã chuẩn bị để thử lọc synthetic nhưng chưa dùng trong lượt nào. Nếu có thêm thời gian, lượt kế tiếp nên là `thu4` với `copies` 1 nhưng không dán vật thể, để tách phần tăng do dán vật thể khỏi phần tăng do ảnh thật được lặp hai lần.

## 4. Kết quả và kết luận

Bảng từ `python scripts/lab.py compare`:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 48.0 | 72.0 | 24.1 | 60.4 | 64.9 | 67.8 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 39.2 | 59.2 | 19.3 | 39.6 | 90.9 | 99.8 |
| thu4 | 30+100+30 | 400 | 480 | 10 | 58.1 | 75.8 | 40.4 | 68.3 | 71.9 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 55.7 | 76.9 | 34.5 | 62.4 | 71.6 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 49.3 | 78.6 | 20.0 | 64.4 | 69.9 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 48.4 | 75.5 | 21.2 | 62.4 | 67.7 | 99.8 |

Cấu hình đã chọn: `thu4` (30 ảnh thật + 100 ảnh synthetic + `fliplr` 0.5 + 30 bản sao ảnh thật có dán xe và người nhỏ). AP50 trên 24 ảnh thật là 58.1, cao hơn `real_only` 10.1 điểm (48.0 → 58.1). Phần lớn mức tăng đến từ person (24.1 → 40.4, +16.3), car tăng ít hơn (72.0 → 75.8, +3.8), recall tăng từ 60.4 lên 68.3 và precision từ 64.9 lên 71.9. AP50 trên ảnh mô phỏng vẫn giữ 99.8 nên model không đánh đổi miền mô phỏng. Kết luận chung: trộn một lượng synthetic vừa phải (100) có lợi hơn trộn nhiều (200); lật ngang là bước tăng lớn nhất (+6.4 so với `thu2`); dán vật thể nhỏ vào ảnh thật tăng thêm 2.4 điểm, gần như toàn bộ nhờ tìm được nhiều người hơn, nhưng cũng sinh thêm dự đoán person sai.

Giới hạn của bằng chứng: cả bốn lượt được so và chọn trên cùng 24 ảnh `test_real`, chỉ có 21 person và 80 car. Với 21 person, mỗi người tìm đúng thêm làm recall person tăng gần 5 điểm, nên AP50 person rất nhạy với vài ảnh như `r026.jpg`, `r024.jpg`; việc chọn cấu hình tốt nhất trên chính tập dùng để báo cáo cũng làm con số lạc quan hơn thực tế. Mỗi lượt chỉ chạy một seed; trong lần chạy trước trên notebook, cùng cấu hình `real_only` và `synth_only` cho 49.5 và 37.2 thay vì 48.0 và 39.2, tức dao động khoảng 1.5–2 điểm giữa hai lần chạy. Vì vậy chênh lệch giữa `thu1`, `thu2` và `real_only` (dưới 1.5 điểm) chưa đủ để kết luận, và mức tăng 2.4 điểm của `thu4` so với `thu3` chỉ nhỉnh hơn dao động này một chút; chỉ khoảng cách giữa `thu3`/`thu4` và `real_only` (7.7–10.1 điểm) là đủ lớn để tin tương đối. `thu4` còn đổi hai thứ cùng lúc: ngoài vật được dán, 30 ảnh thật xuất hiện hai lần trong mỗi epoch, nên chưa tách được phần tăng do dán vật thể. Khi soát lại `thu4_augmented.jpg` cũng thấy nhãn train `r045.jpg`, `r050.jpg`, `r054.jpg` còn 4 box `car` ôm nắp capo xe mình ở mép dưới ảnh, giữ lại từ nhãn gán sẵn; bản sao chép lại các box này. Không lượt nào dự đoán capo với độ tin cậy từ 0.25 trên ảnh test, nên ảnh hưởng lên số liệu nhỏ, nhưng đây là lỗi nhãn chưa sửa. Muốn chắc chắn cần chạy thêm seed và đánh giá trên tập chấm riêng không dùng để chọn cấu hình.
