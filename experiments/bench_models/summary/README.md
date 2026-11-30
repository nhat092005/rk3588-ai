# Bench 8 model YOLO nano: tổng hợp

Gom hình, số liệu và điều cần viết báo cáo của bench 8 model phát hiện PPE (6 lớp) trên RK3588. Mỗi tầng đo một file; số lấy từ các file trong `ai/experiments/runs/` và hình trong `ai/experiments/bench_models/summary/figures/`. Chưa có kết luận chọn model: bench chỉ ghi số.

## 1. Bench đo gì

Câu hỏi: ở cùng đầu vào 640x640, kiến trúc nào trong 8 model nano cho độ chính xác và độ trễ NPU tốt, khi mọi thứ khác giữ nguyên.

| Model | Cấu hình gốc (Ultralytics 8.4.154) |
|---|---|
| YOLOv5n | `yolov5n.yaml` (bản đầu detect không anchor của Ultralytics) |
| YOLOv6n | `yolov6n.yaml` |
| YOLOv8n | `yolov8n.yaml` |
| YOLOv9t | `yolov9t.yaml` (YOLOv9 không có cỡ n, cỡ nhỏ nhất là t) |
| YOLOv10n | `yolov10n.yaml` |
| YOLO11n | `yolo11n.yaml` |
| YOLO12n | `yolo12n.yaml` |
| YOLO26n | `yolo26n.yaml` |

Cả 8 là bản cài đặt của Ultralytics, không phải repo gốc của tác giả.

## 2. Điều kiện chung

| Mục | Giá trị |
|---|---|
| Dataset | `ppe_6class`, train 2800, valid 350, test 350 ảnh, 6 lớp (Helmet, NoHelmet, NoVest, Vest, RegularHat, Person) |
| Khởi tạo | ngẫu nhiên (không dùng COCO pretrained), từ file yaml |
| Cỡ ảnh | 640x640 |
| Huấn luyện | 200 epoch, `patience` 200 (không dừng sớm), batch 16, optimizer `auto` (ra AdamW, lr 0.001), siêu tham số khác để mặc định Ultralytics |
| Seed | 0, 1, 2 (đủ 24 run) |
| Đánh giá FP32 | evaluator Protocol v2 trên tập test, PyTorch FP32 |
| INT8 | một công thức chung: xuất RKNN INT8 gốc của Ultralytics, 300 ảnh calibration (mỗi lớp ít nhất 20, seed 0, letterbox 640) |
| Độ trễ NPU | tổng thời gian `eval_perf` của đồ thị `.rknn` (có phần giải mã trong đồ thị, không có tiền xử lý, NMS và đưa box về ảnh gốc) |

Quy ước bắt buộc: `.pt` = `.rknn` = pipeline cùng một cỡ ảnh.

## 3. Ba tầng đo

| Tầng | File | Nội dung | Cần board |
|---|---|---|---|
| 1 | `tier1_fp32.md` | AP FP32 trên PC, tham số, GFLOPs, hội tụ, AP từng lớp | không |
| 2 | `tier2_latency.md` | xuất INT8, độ trễ NPU, bảng toán tử NPU hoặc CPU | có |
| 3 | `tier3_int8.md` | AP INT8 chạy trên NPU, FP32 so INT8 | có |

Model không đo được ở một tầng thì ghi "cannot measure: lý do", không bỏ khỏi bảng.

## 4. Đánh số hình

Bộ hình cuối nằm trong `figures/report/` (đánh số theo thứ tự viết báo cáo, kèm `README.md`, `tables.md`, `captions.md`); mỗi ảnh gộp tối đa 4 biểu đồ. `figures/report/README.md` có đủ bối cảnh, cách đo, số chính và giới hạn của từng hình để viết báo cáo. Nguồn số liệu và cách đo chi tiết: `figures/report/README.md`.

| Hình | Nội dung | Dạng | Tầng | Trạng thái |
|---|---|---|---|---|
| 1 | Hội tụ: val mAP50-95 theo epoch, (a) 200 epoch, (b) epoch 150 đến 200 | đường, hai ô | 1 | đã vẽ, 24 run |
| 2 | (a) số tham số, (b) GFLOPs, (c) AP50-95 FP32 cạnh INT8, (d) AP50-95 FP32 từng lớp | cột đứng và heat map, ảnh gộp 4 ô | 1 và 3 | đã vẽ |
| 3 | (a) độ trễ NPU kèm hậu xử lý CPU, (b) vị trí toán tử (NPU chia lõi, NPU một lõi, NPU không workload, CPU) | cột đứng và cột ngang chồng, ảnh gộp 2 ô | 2 | đã vẽ |
| T | Bảng tổng hợp (`figures/report/tables.md`, `table_T.tex`) | bảng | 1 đến 3 | đã có |

Các hình điểm (AP theo độ trễ, theo GFLOPs, theo số tham số) chưa vẽ: mỗi model chỉ một điểm (cỡ n), chưa có đường cong theo kích thước. Làm sau bench scaling (n, s, m, l).

## 5. Cách tạo lại

| Việc | Lệnh |
|---|---|
| 24 lần train | `tmp/03_bench/run_24.sh` (bỏ qua run đã có `eval/`, xóa và train lại run dở) |
| Tham số, GFLOPs của một run | `python -m ai.automation.pipeline.complexity <run_id>` |
| Hình, bảng và chú thích tầng 1 | `python -m scripts.plot_bench_models --out experiments/bench_models/summary/figures` |

Script vẽ `figures/report/` (hình, bảng, chú thích tiếng Anh).

## 6. Ghi chú vận hành

- Train chạy trên GPU RTX 3050 4 GB dùng chung với máy làm việc: YOLO12n seed 0 từng dừng ở epoch 134 vì hết bộ nhớ GPU và đã chạy lại đủ 200 epoch. Đóng ứng dụng dùng GPU khi train.
- Tầng 2 và 3 chạy trên board qua LAN (adb `192.168.137.49:5555`, RKNN-Toolkit2 2.3.2, RKNN runtime 2.3.2). Mỗi model xuất và đo trong một tiến trình riêng vì `Conv.default_act` của Ultralytics là thuộc tính cấp lớp (xem `tier2_latency.md` mục 4). Sau khi board khởi động lại phải bật lại adbd TCP, `rknn_server` và khóa tần số.
- Số liệu sinh ra bằng các file trong `ai/experiments/`; trọng số (`weights/`), `experiments/runs/*` và thư mục `summary/` không được git theo dõi, nên sao lưu riêng.
