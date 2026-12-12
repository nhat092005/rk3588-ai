# Stage 2 FP32 Valid Summary (`ANC1_Slim_coco300`, seeds=[0, 1, 2])

- Valid winners: `{'s0': 'p2_best', 's1': 'p2_best', 's2': 'p2_best'}`

## 1. Aggregate `ppe_6class_4x3/valid` Metrics (Exact 576x768 Original-Space COCOeval)

| Seed | Winner | AP50-95 | AP50 | Safety AP | NoHelmet | NoVest | AP_S (orig) | AP75 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s0 | p2_best | 0.7142 | 0.9688 | 0.6798 | 0.7073 | 0.6523 | 0.4345 | 0.8277 |
| s1 | p2_best | 0.7128 | 0.9677 | 0.6788 | 0.71 | 0.6476 | 0.4358 | 0.8286 |
| s2 | p2_best | 0.712 | 0.9691 | 0.6748 | 0.7064 | 0.6432 | 0.426 | 0.8281 |
| **Mean +- Std** | - | **0.713 +- 0.0009** | **0.9685 +- 0.0006** | **0.6778 +- 0.0022** | **0.7079 +- 0.0015** | **0.6477 +- 0.0037** | **0.4321 +- 0.0043** | **0.8281 +- 0.0004** |

## 2. Per-Class Mean +- Std (`AP50-95` on valid)

| Class | Mean +- Std |
|---|---:|
| Helmet | 0.679 +- 0.0009 |
| NoHelmet | 0.7079 +- 0.0015 |
| NoVest | 0.6477 +- 0.0037 |
| Vest | 0.7404 +- 0.0037 |
| RegularHat | 0.7572 +- 0.0027 |
| Person | 0.7459 +- 0.0027 |
