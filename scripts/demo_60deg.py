"""详细展示 60° 投影的计算过程"""
import torch

# 创建 4x4 图像
img = torch.tensor([[
    [0.1, 0.1, 0.9, 0.1],
    [0.1, 0.9, 0.9, 0.1],
    [0.1, 0.1, 0.1, 0.1],
    [0.1, 0.1, 0.1, 0.1]
]], dtype=torch.float32)[..., None]

h, w = 4, 4

# Step 1: 创建坐标网格 [-0.5, 0.5]
y_coords = torch.arange(h, dtype=torch.float32) / h - 0.5
x_coords = torch.arange(w, dtype=torch.float32) / w - 0.5
y_grid, x_grid = torch.meshgrid(y_coords, x_coords, indexing='ij')

print('=== Step 1: 坐标网格 (范围 -0.5 ~ 0.5) ===')
print('Y坐标矩阵:')
for i in range(4):
    print(f'  Y={i}: [{"  ".join([f"{v:.2f}" for v in y_grid[i].tolist()])}]')
print('X坐标矩阵:')
for i in range(4):
    print(f'  X={i}: [{"  ".join([f"{v:.2f}" for v in x_grid[i].tolist()])}]')
print()

# Step 2: 旋转 60°
theta = torch.tensor(60.0 * torch.pi / 180.0)
cos_t, sin_t = torch.cos(theta).item(), torch.sin(theta).item()

x_rot = x_grid * cos_t - y_grid * sin_t
y_rot = x_grid * sin_t + y_grid * cos_t

print(f'=== Step 2: 旋转 (cos60°={cos_t:.3f}, sin60°={sin_t:.3f}) ===')
print(f'  x_rot = x·{cos_t:.3f} - y·{sin_t:.3f}')
print(f'  y_rot = x·{sin_t:.3f} + y·{cos_t:.3f}')
print()
print('旋转后的 x_rot (探测器方向):')
for i in range(4):
    print(f'  Y={i}: [{"  ".join([f"{v:.2f}" for v in x_rot[i].tolist()])}]')
print('旋转后的 y_rot (射线方向):')
for i in range(4):
    print(f'  Y={i}: [{"  ".join([f"{v:.2f}" for v in y_rot[i].tolist()])}]')
print()

# Step 3: 映射回 [0, w] 范围
x_rot_pixel = (x_rot + 0.5) * w
y_rot_pixel = (y_rot + 0.5) * h

print('=== Step 3: 映射到像素坐标 [0, 4] ===')
print('x_rot 像素坐标:')
for i in range(4):
    print(f'  Y={i}: [{"  ".join([f"{v:.2f}" for v in x_rot_pixel[i].tolist()])}]')
print('y_rot 像素坐标:')
for i in range(4):
    print(f'  Y={i}: [{"  ".join([f"{v:.2f}" for v in y_rot_pixel[i].tolist()])}]')
print()

# Step 4: 对每个位置, 在原始图像中插值
print('=== Step 4: 双线性插值 ===')
print('以位置 (y_rot=1.22, x_rot=1.76) 为例 (Y=1, X=1):')
x_pos, y_pos = x_rot_pixel[1,1].item(), y_rot_pixel[1,1].item()
print(f'  四周像素:')
x_l, y_l = int(x_pos), int(y_pos)
x_r, y_r = min(x_l+1, 3), min(y_l+1, 3)
print(f'    (x_l={x_l}, y_l={y_l}) = {img[0, y_l, x_l, 0].item():.1f}')
print(f'    (x_r={x_r}, y_l={y_l}) = {img[0, y_l, x_r, 0].item():.1f}')
print(f'    (x_l={x_l}, y_r={y_r}) = {img[0, y_r, x_l, 0].item():.1f}')
print(f'    (x_r={x_r}, y_r={y_r}) = {img[0, y_r, x_r, 0].item():.1f}')
dx, dy = x_pos - x_l, y_pos - y_l
print(f'  插值权重: dx={dx:.2f}, dy={dy:.2f}')
print()

# Step 5: 显示最终结果
print('=== Step 5: 插值结果矩阵 ===')
# 手动计算每个位置的 x_rot, y_rot 和插值
print('')

# 用一个更直观的方式展示
print('''
60° 的物理含义:
      X 射线源在 60° 方向 (左斜前方)
             ●
            ╱
           ╱  ← 射线沿 60° 方向穿过
          ╱
    ┌──────────┐
    │  ░░  ▓▓  │  
    │  ▓▓▓▓▓░  │  ← 沿斜线投影
    │  ░░░░░░  │
    │  ░░░░░░  │
    └──────────┘
         ╲
          ╲
           ■ 探测器在 240° 方向 (右斜后方)

投影过程:
  1. 把图像旋转 +60°
  2. 让"斜线"变"直线"
  3. 对每一行求平均 → 得到投影
''')
