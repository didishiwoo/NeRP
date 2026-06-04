# NeRP — Implicit Neural Representation Learning With Prior Embedding for Sparsely Sampled Image Reconstruction

> **学习论文**: [NeRP: Implicit Neural Representation Learning with Prior Embedding for Sparsely Sampled Image Reconstruction](https://ieeexplore.ieee.org/document/9788018) (TNNLS, 2022)
>
> **作者**: Liyue Shen, John Pauly, Lei Xing (Stanford University)
>
> **目标**: 理解隐式神经表示 (INR) 在稀疏采样重建中的范式——将重建问题重新定义为连续函数优化，利用纵向先验图像进行 prior embedding，单样本即可重建。

---

### Stage 0: 论文路线阐述

NeRP 的核心思想很直观：对于同一患者的多次扫描（如癌症治疗中的多次 CT 随访），历史图像（先验）和当前目标图像共享大部分解剖结构。NeRP 巧妙地利用这一点：

```
先验图像 ──> 训练 MLP 编码 (Prior Embedding)
                │
                ▼ 权重初始化
稀疏测量 ──> Fine-tune MLP (数据一致性约束)
                │
                ▼
遍历坐标 ──> 重建完整图像
```

这本质上是一个 **测试时优化 (test-time optimization)** 范式——不需要大规模训练数据，每个患者独立优化。相比 DiffINR 那种 diffusion + INR 串行循环的复杂管线，NeRP 简洁得多，这也是为什么它甚至能在 M2 芯片的笔记本上快速运行。

我的思考：既然 NeRP 可以用先验图像初始化 INR 权重，那能否用一个 **预训练扩散模型** 在推理时动态生成类似"先验"的引导，代替固定的先验图像？DiffINR 实际上就在做这件事，但它的方式是串行循环的，速度慢。如果能把扩散先验直接嵌入到 INR 的训练过程中，也许能达到更好的效果。

---

### Stage 1: 代码复现

## 项目结构

```
NeRP/
├── README.md                            # 本文档 — 学习路线图
├── networks.py                          #   网络定义 (Positional Encoder + SIREN)
├── train_image_regression.py            #   Phase 1: Prior Embedding
├── train_ct_recon.py                    #   Phase 2: CT 重建
├── train_image_regression_3d.py         #   3D 版 Prior Embedding
├── train_ct_recon_3d.py                 #   3D 版 CT 重建
├── test_ct_recon_3d.py                  #   3D 重建推理输出
├── utils.py                             #   工具函数 (CT 前向投影等)
├── data.py                              #   数据集定义
├── ct_geometry_projector.py             #   CT 几何投影器
├── device_patch.py                      #   设备配置补丁
│
├── configs/                             #   配置文件
│   ├── image_regression.yaml            #   Prior embedding 配置
│   ├── ct_recon.yaml                    #   CT 重建配置
│   ├── image_regression_3d.yaml         #   3D 版
│   ├── ct_recon_3d.yaml                 #   3D 版
│   ├── xie_image_regression.yaml        #   谢数据集 prior
│   └── xie_ct_recon.yaml                #   谢数据集 CT 重建
│
├── data/                                #   测试数据
│   ├── ct_data/
│   │   ├── pancs_4dct_phase1.npz        #   4D CT phase-1 (先验)
│   │   └── pancs_4dct_phase6.npz        #   4D CT phase-6 (重建目标)
│   ├── xie_prior.npz                    #   谢数据集先验
│   └── xie_target.npz                   #   谢数据集目标
│
├── img/                                 #   论文原图
│   ├── Figure_1.svg
│   └── Figure_2.svg
│
├── outputs/                             #   复现实验结果
│   ├── comparison_final.png             #   最终对比图
│   ├── comparison_grid.png              #   网格对比图
│   ├── comparison_result.png            #   结果对比图
│   ├── image_regression/                #   Prior embedding 结果
│   ├── ct_recon/                        #   CT 重建结果
│   ├── xie_image_regression/            #   谢数据集 prior
│   └── xie_ct_recon/                    #   谢数据集 CT 重建
│
├── scripts/                             #   辅助脚本
│   ├── run.py                           #   一键运行
│   ├── show_results.py                  #   结果可视化
│   ├── convert_dicom.py                 #   DICOM 转 npz
│   ├── demo_projection.py               #   投影演示
│   ├── demo_60deg.py                    #   60度有限角演示
│   └── patch_meshgrid.py                #   网格 patching
│
├── logs/                                #   TensorBoard 日志
│
└── data/ct_data/
    ├── pancs_4dct_phase1.npz             # 先验图像 (25MB)
    └── pancs_4dct_phase6.npz             # 重建目标 (25MB)
```

## 原理与算法流程

### 核心思想

NeRP 将医学图像重建视为一个**连续函数优化**问题：

```
重建图像 ≠ 学习 测量值 -> 像素 的映射
重建图像 ≡ 寻找 坐标 -> 强度 的最优连续函数
```

### 算法流程

```
Phase 1: Prior Embedding
─────────────────────────────────────────
输入: 先验图像 I_prior 的所有坐标-强度对
目标: argmin Σ || MLP(c) - I_prior(c) ||²
结果: 网络权重 φ* 编码了先验图像的结构信息

Phase 2: Network Training  
─────────────────────────────────────────
输入: 稀疏测量 y + 前向模型 A (Radon变换)
目标: argmin || A(MLP(c)) - y ||²
初始化: 使用 φ* (先验权重) 而非随机初始化
关键: 前向模型 A 可微 → 端到端优化

Phase 3: Image Inference
─────────────────────────────────────────
遍历图像所有像素坐标
输出: x* = { (c_i, MLP_θ*(c_i)) }
```

### 网络架构

```
坐标 (x, y) ──> [Positional Encoding] ──> [SIREN × 8层] ──> 像素值
                  Gaussian Fourier       256/512 神经元/层
                  Features (256维)        Sine 激活函数
                  scale=3/4
```

- **位置编码**: 高斯随机傅里叶特征，使 MLP 能学习高频信号
- **激活函数**: SIREN (正弦激活)，适合表示图像等自然信号
- **网络深度**: 8 层全连接

### 隐式正则化的两个来源

1. **网络结构先验**: MLP 本身倾向学习平滑、低频信号 (类似 Deep Image Prior)
2. **先验嵌入**: 初始化权重包含了先验图像的解剖结构信息

## 实验与结果

| 实验 | 数据 | 设置 | 最佳 PSNR |
|------|------|------|-----------|
| Prior Embedding | 4D CT phase-1 | slice 24, 1000 it | 41.11 dB |
| CT Recon (w/ prior) | 4D CT phase-6 | 20 projections, 1000 it | 34.61 dB |
| Prior Embedding (谢) | Xie prior | slice 48, 1000 it | 48.51 dB |
| CT Recon (谢, w/ prior) | Xie target | 20 projections, 1000 it | 40.79 dB |

### 结果对比图

| Prior Embedding (phase-1) | Reconstruction (phase-6, 20 proj) |
|:---:|:---:|
| ![prior](outputs/image_regression/pancs_4dct_phase1/slice24_img256_SIREN_512_256_8_L2_lr0.0001_encoder_gauss_scale4_size256/images/recon_1000_41.11dB.png) | ![recon](outputs/ct_recon/pancs_4dct_phase6_pretrain/slice24_img256_proj20_SIREN_512_256_8_L2_lr1e-05_encoder_gauss_scale4_size256/images/recon_1000_34.6dB.png) |

| Xie Prior Embedding | Xie Recon (20 proj) |
|:---:|:---:|
| ![xie_prior](outputs/xie_image_regression/xie_prior/slice48_img256_SIREN_512_256_8_L2_lr0.0001_encoder_gauss_scale4_size256/images/recon_1000_48.03dB.png) | ![xie_recon](outputs/xie_ct_recon/xie_target_pretrain/slice48_img256_proj20_SIREN_512_256_8_L2_lr1e-05_encoder_gauss_scale4_size256/images/recon_1000_40.79dB.png) |

## 关键对比与方法定位

| 方法 | 数据需求 | 推理速度 | 泛化性 | 实现复杂度 |
|------|---------|---------|--------|-----------|
| Compressed Sensing | 无训练数据 | 快 | 通用 | 中 |
| Supervised CNN | 大量配对数据 | 快 | 依赖分布 | 高 |
| Deep Image Prior | 单张图像 | 慢 | 通用 | 低 |
| **NeRP** | **1 先验 + 稀疏测量** | **中 (M2可跑)** | **患者特异** | **低** |
| DiffINR | 预训练扩散模型 | 很慢 (2080Ti) | 通用 | 高 |

### NeRP vs DiffINR

| 方面 | NeRP | DiffINR |
|------|------|---------|
| 先验来源 | 单一先验图像 | 扩散模型隐式先验 |
| INR 作用 | 主体网络 | 数据矫正模块 |
| 推理方式 | 端到端 optimize | Diffusion + INR 循环 |
| 硬件需求 | CPU / M2 即可 | GPU 必须 |
| 适用场景 | 有纵向先验 (多次扫描) | 无先验的通用重建 |

## 参考文献

- [NeRP (TNNLS, 2022)](https://ieeexplore.ieee.org/document/9788018) — 本论文
- [Deep Image Prior (CVPR, 2018)](https://arxiv.org/abs/1711.10925) — 隐式正则化理论基础
- [SIREN (NeurIPS, 2020)](https://arxiv.org/abs/2006.09661) — 正弦激活函数 INR
- [NeRF (ECCV, 2020)](https://arxiv.org/abs/2003.08934) — 位置编码 + 坐标网络的经典工作
- [DiffINR (Medical Image Analysis, 2025)](https://www.sciencedirect.com/science/article/pii/S1361841524003232) — 后续演进

---
