# NeRP 项目文件地图

> 论文: NeRP: Implicit Neural Representation Learning with Prior Embedding for Sparsely Sampled Image Reconstruction
>
> 文件结构总览，每个文件的功能一句话说明

---

## 目录结构

```
papers/NeRP/
│
├── pixi.toml                  # 项目包管理配置
├── device_patch.py            # Mac MPS 兼容层
├── README.md                  # 官方使用说明
│
├── networks.py                # ⭐ 神经网络定义
├── data.py                    # 数据集加载
├── utils.py                   # ⭐ 工具函数合集
├── ct_geometry_projector.py   # 3D CT 锥束投影
│
├── train_image_regression.py  # ⭐ Phase 1: Prior Embedding
├── train_ct_recon.py          # ⭐ Phase 2: CT 重建（2D）
├── train_image_regression_3d.py # 3D 版 Prior Embedding
├── train_ct_recon_3d.py       # 3D CT 重建
├── test_ct_recon_3d.py        # 3D 重建结果推理输出
│
├── configs/
│   ├── image_regression.yaml   # Phase 1 配置
│   ├── ct_recon.yaml           # Phase 2 配置（2D）
│   ├── image_regression_3d.yaml # 3D Phase 1 配置
│   └── ct_recon_3d.yaml        # 3D Phase 2 配置
│
├── scripts/
│   ├── patch_meshgrid.py      # PyTorch 2.x 兼容修补
│   └── run.py                 # 已废弃的设备兼容启动器
│
├── data/ct_data/
│   ├── pancs_4dct_phase1.npz  # 先验图像（4D 胰腺 CT phase-1）
│   └── pancs_4dct_phase6.npz  # 重建目标（同一患者 phase-6）
│
└── outputs/                    # 训练输出（自动生成）
    ├── image_regression/       # Phase 1 结果
    └── ct_recon/              # Phase 2 结果
```

---

## 核心训练脚本（两条主线）

### 2D 实验主线（优先使用）

```
Phase 1                        Phase 2
Prior Embedding                CT 重建
    │                              │
train_image_regression.py     train_ct_recon.py
    │                              │
    ├─ 读取先验图像                ├─ --pretrain? 加载先验权重
    ├─ 坐标 → 像素值训练           │   否: 随机初始化
    ├─ 保存权重到 checkpoint       ├─ 坐标 → 像素值
    │                              ├─ 模拟 CT 投影（20 角度）
    │                              ├─ 投影域 loss 约束
    │                              └─ 保存重建结果图像
    │
    └── CT 数据源 ────────────────┘
    pancs_4dct_phase1.npz       pancs_4dct_phase6.npz
    （先验，phase-1）             （目标，phase-6）
```

### 3D 实验主线（需要 ODL + ASTRA）

```
train_image_regression_3d.py  train_ct_recon_3d.py  test_ct_recon_3d.py
         │                           │                      │
    Prior Embedding (3D)        3D CT 重建             推理输出
                                 需要 ODL +             指定 iteration
                                 astra_cuda             加载权重
```

---

## 逐文件详解

### 项目配置

| 文件 | 角色 | 关键内容 |
|---|---|---|
| **pixi.toml** | 包管理器配置 | 定义依赖（PyTorch、numpy、opencv 等）和 task 命令别名（`prior`、`recon`、`patch`） |
| **device_patch.py** | 兼容层 | 拦截 `.cuda()` 方法调用，重定向到 MPS 设备。让原本为 CUDA 写的代码在 Mac 上无需修改即可运行 |
| **README.md** | 官方文档 | 安装步骤、运行指令、引用方式 |

### 神经网络定义（networks.py）

```
networks.py 包含三种网络结构:
┌──────────────────────────────────────────────────────┐
│                                                       │
│  Positional_Encoder                                   │
│  ┌──────────────────────────────────────────┐        │
│  │ 输入: 坐标 (x,y)                       │        │
│  │ 过程: [sin(2πBx), cos(2πBx)]           │        │
│  │       其中 B ~ N(0, σ²) 是随机高斯矩阵  │        │
│  │ 输出: 高频编码向量 (512维)             │        │
│  └──────────────────────────────────────────┘        │
│                                                       │
│  SIREN (实际使用)                                     │
│  ┌──────────────────────────────────────────┐        │
│  │ 8 层全连接 MLP                           │        │
│  │ 每层 256 神经元 + 正弦激活 (sin ωx)      │        │
│  │ 正弦激活可导、能表示高频细节              │        │
│  └──────────────────────────────────────────┘        │
│                                                       │
│  FFN (备选, 未使用)                                   │
│  ┌──────────────────────────────────────────┐        │
│  │ 同样 8 层 MLP, 但用 ReLU 激活            │        │
│  │ 论文中说对高频细节表现不如 SIREN          │        │
│  └──────────────────────────────────────────┘        │
└──────────────────────────────────────────────────────┘
```

| 类/函数 | 作用 |
|---|---|
| `Positional_Encoder` | 高斯随机傅里叶特征编码。把低维坐标映射到高频空间，使 MLP 能学习精细图像细节 |
| `SIREN` | 正弦激活函数网络（论文实际使用的模型）。8 层 MLP，每层用 sin 激活 |
| `SirenLayer` | SIREN 的单层定义，包含特殊的权重初始化方法（保持梯度稳定） |
| `FFN` | 标准 ReLU 激活 MLP（备选，论文中效果不如 SIREN） |

### 数据加载（data.py）

| 类 | 作用 | 输入格式 |
|---|---|---|
| `ImageDataset_2D` | 加载 2D CT 切片 | `.npz` 文件，key=`"data"`，shape=`(C, H, W)`，按 `img_slice` 参数取一张切片 |
| `ImageDataset_3D` | 加载 3D CT volume | 同上 `.npz`，但保留全部或裁剪的切片数 |
| `ImageDataset` | 加载自然图像（phantom） | opencv 可读的图片文件（jpg/png） |
| `create_grid` | 生成坐标网格 | 输出 shape `(H, W, 2)`，坐标值范围 `[0, 1]` |
| `create_grid_3d` | 生成 3D 坐标网格 | 输出 shape `(C, H, W, 3)` |

### 工具函数（utils.py）

| 函数 | 作用 |
|---|---|
| `get_config` | 读取 `.yaml` 配置文件 |
| `prepare_sub_folder` | 创建输出目录（`images/` + `checkpoints/`） |
| `get_data_loader` | 创建 PyTorch DataLoader。`num_workers` 默认 0（Mac 兼容） |
| `save_image_3d` | 保存 3D 重建的某几层切片为图片 |
| `map_coordinates` | **双线性插值**：PyTorch 实现的像素坐标重采样（CT 投影的核心运算） |
| `ct_parallel_project_2d` | **2D 平行束 CT 投影**：对一个角度做前向投影 |
| `ct_parallel_project_2d_batch` | 对多个角度批量做 CT 投影 |

### 3D CT 几何投影（ct_geometry_projector.py）

| 类/函数 | 作用 | 依赖 |
|---|---|---|
| `Initialization_ConeBeam` | 初始化锥束 CT 几何参数（源到物体距离、探测器尺寸等） | ODL |
| `build_conebeam_gemotry` | 构建 ODL 锥束 CT 几何 + RayTransform + FBP 算子 | ODL + ASTRA |
| `Projection_ConeBeam` | **PyTorch 模块**封装的可微锥束前向投影算子 | ODL + ASTRA |
| `FBP_ConeBeam` | 滤波反投影（FBP）重建算子（对比实验用） | ODL + ASTRA |

> ⚠️ `ct_geometry_projector.py` 需要安装 ODL 和 ASTRA 工具箱，在 Mac/Python 3.12 上兼容性差。**这就是为什么 3D 实验暂时跑不了的原因。**

### 训练脚本详解

#### train_image_regression.py（Phase 1: Prior Embedding）

```
功能: 将先验图像编码进网络参数

流程:
  1. 读取先验图像 (pancs_4dct_phase1.npz, slice 24)
  2. 创建坐标网格 (256x256)
  3. 随机初始化 MLP (SIREN, 8层, 256宽)
  4. 训练 1000 个 iteration:
     a. 坐标 → 位置编码 → MLP → 像素值
     b. loss = ||MLP(x,y) - 真实像素值||²
     c. 反向传播更新 MLP 权重
  5. 每 10 步打印 loss，每 100 步保存重建图
  6. 保存最终模型权重到 checkpoints/

输出:
  outputs/image_regression/.../checkpoints/model_001000.pt
  outputs/image_regression/.../images/recon_*.png
```

#### train_ct_recon.py（Phase 2: CT 重建）

```
功能: 从稀疏投影重建目标图像

输入:
  - --pretrain: 加载 Phase 1 的权重作为初始化
  - 不加 --pretrain: 随机初始化（对比实验）
  - 目标图像的前向投影（20 个角度的平行束投影）

流程:
  1. 加载目标图像 (pancs_4dct_phase6.npz)
  2. 模拟 CT 采集: 对目标图做 20 个角度的前向投影
     → 得到"测量数据" y_measured
  3. 训练 1000 个 iteration:
     a. 坐标 → MLP → 预测像素值
     b. 对预测图像做 CT 投影 → 预测投影
     c. loss = ||预测投影 - 真实投影||²
     d. 反向传播
  4. 周期性输出重建图到 images/
  5. 保存最终模型

关键: loss 是在投影域计算的，不是在图像域
  图像域 loss:     ||预测图 - 真值图||    ❌ 没有真值图
  投影域 loss:     ||A(预测图) - 测量值|| ✅ 只有测量值
```

#### 3D 版本

| 文件 | 与 2D 版的差异 |
|---|---|
| `train_image_regression_3d.py` | 输入是 3D 坐标 (x,y,z)，MLP 输出 3D volume。网络结构相同，但数据加载用 `ImageDataset_3D` |
| `train_ct_recon_3d.py` | 用 `ct_geometry_projector.py` 的 `Projection_ConeBeam` 做 3D 锥束投影（不再是 2D 平行束） |
| `test_ct_recon_3d.py` | 加载训练好的 checkpoint，指定 `--iter` 步数，输出重建好的 3D volume 切片图 |

### 配置文件（configs/）

| 文件 | 关键参数 |
|---|---|
| **image_regression.yaml** | `model: SIREN`, `max_iter: 1000`, `lr: 0.0001`, `img_slice: 24`, `img_size: 256` |
| **ct_recon.yaml** | `max_iter: 1000`, `lr: 0.00001`（比 prior 小 10 倍）, `num_proj: 20`（20 个投影角度） |
| **image_regression_3d.yaml** | `max_iter: 2000`, `img_size: [40, 128, 128]`, `coordinates_size: 3`（3D） |
| **ct_recon_3d.yaml** | `max_iter: 2000`, `num_proj: 20`, `proj_size: [512, 800]`（锥束探测器尺寸） |

### 兼容性脚本

| 文件 | 作用 |
|---|---|
| `scripts/patch_meshgrid.py` | 一次性修补 `data.py` 和 `utils.py` 中的 `torch.meshgrid` 调用，加上 `indexing='ij'` 参数（PyTorch 2.x 强制要求） |

### 训练数据

| 文件 | 内容 | 用途 |
|---|---|---|
| `data/ct_data/pancs_4dct_phase1.npz` | 4D 胰腺 CT，phase-1，shape `(92, 256, 256)` | Phase 1 的先验图像 |
| `data/ct_data/pancs_4dct_phase6.npz` | 同一患者，phase-6，shape `(92, 256, 256)` | Phase 2 的重建目标 |

---

## 两阶段的数据流图

```
┌──────────────────────────────────────────────────────────────┐
│                    Phase 1: Prior Embedding                    │
│                                                              │
│  pancs_4dct_phase1.npz ──> ImageDataset_2D ──> (grid, img)  │
│                                                     │        │
│               坐标 grid ──> Positional_Encoder ──> 编码特征   │
│                                                     │        │
│                编码特征 ──> SIREN MLP ──> 预测像素值         │
│                                                     │        │
│                预测值 vs 真实值 ──> L2 Loss ──> 反向传播     │
│                                                     │        │
│                   保存: model_001000.pt ───────────────────┐ │
└────────────────────────────────────────────────────────────┘│
                                                              │
┌──────────────────────────────────────────────────────────────┐│
│                   Phase 2: CT Reconstruction                ││
│                                                              ▼│
│  pancs_4dct_phase6.npz ──> ImageDataset_2D ──> (grid, img)  │
│                                      │                       │
│                 模拟 CT 采集 ────────┤                       │
│                 ct_parallel_project │                       │
│                 20 angles          │                       │
│                                      ▼                       │
│                              投影测量值 y                   │
│                                                              │
│  坐标 grid ──> Encoder ──> SIREN MLP ──> 预测图像          │
│                    ↑                          │             │
│          加载 prior 权重            模拟 CT 投影              │
│          (--pretrain)              20 angles                 │
│                                      │                       │
│                                      ▼                       │
│                               预测投影值 ŷ                   │
│                                      │                       │
│                        Loss = ||ŷ - y||²                    │
│                                      │                       │
│                             反向传播更新 MLP                 │
│                                                              │
│  输出: reconstruction image (预测图像)                       │
└──────────────────────────────────────────────────────────────┘
```

## 训练输出位置

```
outputs/
├── image_regression/
│   └── pancs_4dct_phase1/
│       └── slice24_img256_SIREN_512_256_8_L2_lr0.0001_.../
│           ├── images/
│           │   ├── test.png              # 先验图像原图
│           │   ├── recon_0100_xxdB.png    # 100 步重建
│           │   ├── recon_0200_xxdB.png    # 200 步重建
│           │   └── ...                    # 每 100 步保存一次
│           └── checkpoints/
│               └── model_001000.pt       # 最终权重
│
└── ct_recon/
    └── pancs_4dct_phase6_pretrain/
        └── slice24_img256_.../
            ├── images/
            │   ├── test.png               # 目标图像原图
            │   ├── train.png              # 20 角度投影可视化为图像
            │   ├── recon_0100_xxdB.png     # 重建结果
            │   └── ...
            └── checkpoints/
                └── model_001000.pt
```
