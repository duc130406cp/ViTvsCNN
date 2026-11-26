# ViTvsCNN

So sánh ViT nhỏ và ResNet-18 trên CIFAR-10 ở ba mức dữ liệu huấn luyện.

## Chuẩn bị

```sh
pip install -r requirements.txt
python -m src.data --download
python -m unittest discover -s tests
```

`data/splits.npz` lưu 5.000 ảnh validation và ba tập train lồng nhau gồm 4.500, 22.500 và 45.000 ảnh. Cả hai mô hình đọc cùng tệp chỉ số.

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

Mỗi run lưu `validation.json`, `best.pt`, `last.pt` và log TensorBoard trong `runs/`. `python -m src.eval --run-dir runs/<run_id>` dùng best checkpoint cho đợt đánh giá test cuối.

Notebook ViT gọi cùng mã huấn luyện. Trên Kaggle, mở notebook từ bản clone hoặc đặt `VIT_REPO` tới bản clone. Có thể đặt `VIT_CONFIG`, `FRAC`, `SEED` và `NUM_WORKERS` qua biến môi trường.

Kết quả [pilot](results/pilot_validation.csv), [seed 0](results/seed0_validation.csv) và [Milestone](report/milestone/Nhom01_DeTai03.pdf).
