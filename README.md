# ViTvsCNN

So sánh ViT nhỏ và ResNet-18 trên CIFAR-10 ở ba mức dữ liệu huấn luyện. Tuần 1–3 có bốn pilot và sáu run seed 0. Tuần 4 bổ sung 17 run (E0 seed 1–2, E1, E3) và 4 run E2 Mixup (alpha=0.2). Mỗi run 20 epoch. Toàn bộ đánh giá tập test cuối (27 run), phân tích Attention/Grad-CAM, đo FLOPs/VRAM và demo suy luận ngoại tuyến đã hoàn thành.

## Chuẩn bị

```sh
pip install -r requirements-reproduce.txt
python -m src.data --download
python -m unittest discover -s tests
```

`data/splits.npz` lưu 5.000 ảnh validation và ba tập train lồng nhau gồm 4.500, 22.500 và 45.000 ảnh. Cả hai mô hình đọc cùng tệp chỉ số.

Để cài môi trường Windows/Python 3.11/CUDA 11.8 đã kiểm chứng tái tạo, tạo virtual environment rồi cài `pip install -r requirements-reproduce.txt`. `requirements.txt` dành cho môi trường PyTorch tương thích khác.

## Dựng lại kết quả T1–T3

Tải [artifact v1](https://github.com/duc130406cp/ViTvsCNN/releases/tag/t1-t3-v1) gồm checkpoint best/last, metric từng epoch, log TensorBoard, manifest split và hình phân tích. Repo riêng tư yêu cầu tài khoản GitHub có quyền đọc. Lệnh tải dùng thông tin đăng nhập Git hoặc biến môi trường `GH_TOKEN`.

```sh
python -m scripts.artifacts fetch
python -m src.data --download
python -m scripts.reproduce --device cuda --smoke-resume
tensorboard --logdir runs
```

Có thể tải ZIP thủ công rồi giải nén bằng `python -m scripts.artifacts fetch --archive <duong-dan-zip>`. SHA256 của ZIP và từng tệp nằm trong [manifest artifact](results/artifacts.json). Lệnh khôi phục kiểm tra checksum trước khi ghi tệp.

`scripts.reproduce` dựng lại hai bảng CSV, kiểm tra log, nạp sáu best checkpoint để đánh giá validation, tạo lại đường cong và attention trên 500 ảnh validation. `--smoke-resume` kiểm tra hai run thực hai epoch trên tập 10%, mô phỏng ngắt sau epoch đầu rồi đối chiếu với chạy liên tục. `--device cpu` dùng được cho máy CPU, với dung sai validation 0,2 điểm phần trăm khi đổi precision.

## Kết quả tuần 4

[Artifact t4-v1](https://github.com/duc130406cp/ViTvsCNN/releases/tag/t4-v1) gồm 17 run trên RTX 4060: E0 seed 1–2 (12 run), E1 ở 10% và 100% seed 0 (2 run), E3 ở 10% seed 0–2 (3 run). Mỗi run có `validation.json`, `best.pt`, `last.pt`, log TensorBoard, kèm `runs/t4_log.txt`. Cần khôi phục artifact v1 trước vì artifact này dùng `data/splits.npz` và teacher seed 0.

```sh
python -m scripts.artifacts fetch
python -m scripts.artifacts fetch --manifest results/artifacts_t4.json
python -m scripts.artifacts fetch --manifest results/artifacts_t5.json
python -m scripts.make_t4_tables
```

`make_t4_tables` ghi [E0 theo seed](results/e0_runs.csv), [E0 mean ± std](results/e0_summary.csv), [E1](results/e1_validation.csv) và [E3](results/e3_validation.csv) vào `results/`. Đây là kết quả validation; kết quả đánh giá tập test cuối cho đủ 27 run nằm tại `results/test_*.csv`.

E0/E1 dùng nguyên bốn tệp huấn luyện của Tuần 1–3, xác nhận bằng `training_source_id` trong [manifest tuần 4](results/artifacts_t4.json). E3 có `distillation_source_id` riêng, tính thêm từ `src/deit.py` và `src/distill.py`. Pilot, E0 seed 0 và E2 (seed 0) chạy trên RTX 2060; E0 seed 1–2, E1 (seed 0) và E3 (seed 0–2) chạy trên RTX 4060.

Việc dựng bảng/hình sử dụng artifact đã huấn luyện. Các lệnh train bên dưới huấn luyện lại từ đầu và tạo run riêng theo môi trường thực tế.

Các run lịch sử ghi parent commit `3744c1f` do mã được chạy trước khi commit. Nội dung bốn tệp huấn luyện được xác nhận bằng `source_id` khớp commit `8e9d3761484ed6cfbed622b6b8727489a473f8ab`. Manifest artifact ghi cả hai mốc này để truy vết.

Nghiệm thu T1–T3 đã đạt trên một bản clone mới và virtual environment riêng với Python 3.11.9, PyTorch 2.7.1/CUDA 11.8 và RTX 2060. Artifact được tải từ GitHub Release và kiểm tra SHA256. Dữ liệu dùng cache CIFAR-10 được torchvision kiểm tra tính toàn vẹn. Cả 10 kiểm thử đạt, hai bảng CSV khớp, sáu checkpoint tái hiện validation, rollout/distance khớp và hai mô hình tiếp tục sau ngắt với trọng số khớp chạy liên tục.

## Pilot

```sh
python -m src.train --config configs/vit_pilot.json --fraction 1.0 --seed 2026
python -m src.train --config configs/resnet18_pilot.json --fraction 1.0 --seed 2026
python -m scripts.make_main_table --experiment pilot --protocol pilot-v1
```

Pilot nhận `--lr`, `--weight-decay`, `--epochs` và `--batch-size`. Sau khi chọn cấu hình bằng validation, kiểm tra lại ở `--fraction 0.1`. Dùng `--resume` với cùng cấu hình để tiếp tục run.

## Seed 0 và đánh giá

Giao thức `v1` dùng 20 epoch, batch 128 và AMP FP16. Chạy hai lệnh dưới đây cho từng mức `0.1`, `0.5` và `1.0`.

```sh
python -m src.train --config configs/vit_e0.json --fraction 0.1 --seed 0
python -m src.train --config configs/resnet18_e0.json --fraction 0.1 --seed 0
python -m scripts.make_main_table --protocol v1 --seed 0 --curves runs/seed0_curves.pdf
tensorboard --logdir runs
```

Mỗi run lưu `validation.json`, `best.pt`, `last.pt` và log TensorBoard trong `runs/`. `python -m src.eval --run-dir runs/<run_id>` dùng best checkpoint cho đợt đánh giá test cuối (hỗ trợ cả `vit`, `resnet18` ở E0/E1/E2 và `vit_deit` ở E3 với trung bình xác suất hai head).

[Giao thức v1](configs/protocol_v1.json) cố định split, seed, augmentation, optimizer, checkpoint và danh sách E0–E3 với 27 lượt huấn luyện (đã hoàn thành đủ 27/27 lượt trên validation và test). E1 dùng cùng cấu hình ViT với `use_pos=false`. E2 thêm Mixup (`alpha=0.2`, áp dụng mọi batch train, không Mixup khi eval) trong `src/mixup.py` để giữ nguyên `source_id` của bốn tệp nền. E3 dùng teacher CNN 10% cùng seed, đóng băng teacher, giữ augmentation cơ sở và loss hard distillation. Dự đoán và checkpoint của E3 dựa trên trung bình xác suất của head cls và head dist.

```sh
python -m src.train --config configs/vit_e1.json --fraction 0.1 --seed 0
python -m src.distill --config configs/vit_deit_e3.json --seed 0
python -m scripts.run_t4
python -m scripts.run_e2
python -m scripts.make_e2_table
python -m scripts.plot_curves
python -m src.gradcam --device cuda --fraction 1.0
python -m src.gradcam --device cuda --fraction 0.1 --out-samples results/error_samples_val_10.json --out-gradcam report/figures/gradcam_4groups_val_10.pdf --out-cm report/figures/confusion_matrix_val_10.pdf
python -m scripts.analyze_attention --device cuda
python -m scripts.analyze_e3_diagnostics --device cuda
python -m scripts.plot_architecture
python -m scripts.run_test_eval --device cuda
python -m scripts.demo_inference --device cpu --index 0
```

`src.distill` tìm teacher ResNet-18 E0 10% cùng seed trong `runs/`. `scripts.run_t4` chạy lần lượt 17 run đợt tuần 4 và `scripts.run_e2` chạy 4 run E2 Mixup; cả hai đều tiếp tục từ `last.pt` nếu bị ngắt. `scripts.make_e2_table` xuất [E2](results/e2_validation.csv), `scripts.plot_curves` vẽ đường cong E0 (3 seed) và E2 so với E0 vào `report/figures/`, `src.gradcam` xuất ma trận nhầm lẫn, [bảng lỗi theo lớp](results/val_class_errors.csv), [manifest 4 nhóm mẫu 100%](results/error_samples_val.json) / [10%](results/error_samples_val_10.json) và hình Grad-CAM, còn `scripts.analyze_attention` xuất [Attention Distance & Self-Attention Mass](results/attention_summary_val.csv) kèm hình đối chiếu Rollout–Grad-CAM trên đúng 4 nhóm mẫu. `scripts.run_test_eval` đánh giá một lần toàn bộ 27 run đã khóa trên tập test CIFAR-10 và ghi các bảng `results/test_*.csv`, [results/test_eval_log.txt](results/test_eval_log.txt) cùng hình `report/figures/e0_test_scaling.{pdf,png}` (các biểu đồ phân tích xuất song song PDF và PNG 300 DPI; riêng `demo_sample.png` xuất PNG 300 DPI). `python -m scripts.artifacts pack-t5` đóng gói 4 run E2 cùng 27 tệp `test.json` trong `runs/` (43 tệp) kèm manifest SHA256 `results/artifacts_t5.json`, và khôi phục lại bằng `python -m scripts.artifacts fetch --manifest results/artifacts_t5.json`. `scripts.demo_inference` chạy suy luận ngoại tuyến (CPU/GPU) trên một ảnh mẫu, in Top-3 xác suất và xuất hình Grad-CAM/Rollout phục vụ bảo vệ. Ngoài ra `scripts.analyze_e3_diagnostics` xuất [results/e3_diagnostics.csv](results/e3_diagnostics.csv) đo độ trùng khớp teacher của E0 và độ chính xác `best.pt` teacher trên tập train có augmentation; `scripts/plot_architecture.py` vẽ sơ đồ kiến trúc cho báo cáo và slide ([slides/Nhom01_DeTai03_Slides.pdf](slides/Nhom01_DeTai03_Slides.pdf)).

Ngân sách 20 epoch được chốt sau pilot trên RTX 2060 để bảo đảm cùng ngân sách epoch cho cả hai mô hình và ba mức dữ liệu. Pilot kiểm chứng một tổ hợp LR `0.001`, weight decay `0.05` cho mỗi mô hình, sau đó kiểm tra lại ở 10%. Kết quả phản ánh recipe và ngân sách này. Thay đổi epoch hoặc recipe cần protocol mới và chạy lại các ô đối chứng liên quan.

## Chi phí huấn luyện và dự toán lịch sử

[Bảng chi phí](results/cost.csv) lưu thời gian train/validation thực tế của sáu run, cộng thời gian ghi cặp best/last đo bổ sung năm lần. Phép đo bổ sung dùng trạng thái last trên GPU khi CUDA sẵn sàng, bao gồm chuyển tensor để ghi tệp. Đây là ước tính chi phí ghi qua hệ điều hành. Các metric lịch sử giữ định nghĩa thời gian train/validation ban đầu.

[Bảng dự toán tuần 3](results/budget.csv) là ước tính lịch sử trước đợt chạy tuần 4 cho E0 seed 1/2, E1, E2 và E3 (hiện cả 27/27 run đã hoàn thành). E1 dùng thời gian ViT tương ứng. E2 dùng hệ số dự phòng 2 lần baseline. E3 được đo bằng một epoch student và teacher thật, kèm validation và checkpoint. Để giữ 30% thời gian cho khôi phục, kiểm tra và phân tích, lấy tổng giờ ước tính chia cho 0,7. Cần đo lại khi chuyển GPU.

Trên RTX 2060 ở thời điểm lập dự toán tuần 3, 21 run còn lại dự kiến khoảng 1,86 giờ huấn luyện, tương ứng 2,66 giờ cấp phát có dự phòng.

```sh
python -m scripts.measure_cost --distillation
```

`python -m scripts.measure_flops_memory --device cuda` ghi `results/cost_flops_memory.csv`: FLOPs và MACs (= FLOPs/2) trên mỗi ảnh 1×3×32×32 (đếm bằng `FlopCounterMode`, model ở chế độ eval, chỉ tính matmul/conv) cho ViT, ResNet-18 và ViT+distill token (E3), cùng bộ nhớ GPU đỉnh (MiB) sau 20 bước train với batch 128, AMP như cấu hình chính và dữ liệu ngẫu nhiên (kết quả lưu trong repo được đo trên Tesla T4, PyTorch 2.11.0+cu130). Script không đọc dữ liệu hay checkpoint.

Notebook ViT gọi cùng mã huấn luyện. Trên Kaggle, mở notebook từ bản clone hoặc đặt `VIT_REPO` tới bản clone. Có thể đặt `VIT_CONFIG`, `FRAC`, `SEED` và `NUM_WORKERS` qua biến môi trường.

Kết quả [pilot](results/pilot_validation.csv), [seed 0](results/seed0_validation.csv) và [Milestone](report/milestone/Nhom01_DeTai03.pdf).
