"""模拟 4x4 切片的 CT 投影演示 (含 60°)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from utils import ct_parallel_project_2d

# 创建一个 4x4 的模拟切片
img = torch.tensor([[
    [0.1, 0.1, 0.9, 0.1],
    [0.1, 0.9, 0.9, 0.1],
    [0.1, 0.1, 0.1, 0.1],
    [0.1, 0.1, 0.1, 0.1]
]], dtype=torch.float32)[..., None]  # [1, 4, 4, 1]

print('='*65)
print('原始 4x4 切片 (人体横截面)')
print('  0.1=空气/肌肉, 0.9=骨头')
print('='*65)
print('         X=0   X=1   X=2   X=3')
for y in range(4):
    vals = '  '.join([f'{img[0,y,x,0]:.1f}' for x in range(4)])
    print(f'  Y={y}   {vals}')
print()
print('立体透视:')
print('     Y')
print('     ↑')
print('   0.1  0.1  0.9  0.1')
print('   0.1  0.9  0.9  0.1')
print('   0.1  0.1  0.1  0.1')
print('   0.1  0.1  0.1  0.1  → X')
print()

for theta_deg in [0, 60, 90, 180]:
    theta = torch.tensor(theta_deg * torch.pi / 180.0)
    proj = ct_parallel_project_2d(img, theta)  # [1, 1, 4, 1]
    proj_vals = proj[0, 0, :, 0].tolist()
    proj_vals = [round(v, 2) for v in proj_vals]
    
    # 找到最大值位置
    max_idx = proj_vals.index(max(proj_vals))
    
    if theta_deg == 0:
        desc = 'X 射线从 Y 方向照射 (面前→背后)'
        det = '探测器在 X 方向, 沿 Y 求和'
    elif theta_deg == 60:
        desc = 'X 射线从 60° 方向照射 (左斜前→右斜后)'
        det = '探测器在 150° 方向, 沿 60° 斜线求和'
    elif theta_deg == 90:
        desc = 'X 射线从 X 方向照射 (左手→右手)'
        det = '探测器在 Y 方向, 沿 X 求和'
    elif theta_deg == 180:
        desc = 'X 射线从反 Y 方向照射 (背后→面前)'
        det = '探测器在 X 方向, 沿反 Y 求和'
    
    print('='*65)
    print(f'θ = {theta_deg}°: {desc}')
    print(f'  {det}')
    print('='*65)
    print(f'  投影结果 (1D信号): [{"  ".join([f"{v:.2f}" for v in proj_vals])}]')
    print(f'  最大值在位置 {max_idx} (X={max_idx}), 值={proj_vals[max_idx]:.2f}')
    
    if theta_deg == 60:
        print()
        print('  60° 的物理含义:')
        print('  ┌──────────────────┐')
        print('  │ 0.1 0.1 0.9 0.1 │  ← 60° 方向')
        print('  │ 0.1 0.9 0.9 0.1 │     沿斜线求和')
        print('  │ 0.1 0.1 0.1 0.1 │     能看到 0° 和 90°')
        print('  │ 0.1 0.1 0.1 0.1 │     都看不到的斜向结构')
        print('  └──────────────────┘')
    print()

print('='*65)
print('四个角度投影对比:')
print('='*65)
for theta_deg in [0, 60, 90, 180]:
    theta = torch.tensor(theta_deg * torch.pi / 180.0)
    proj = ct_parallel_project_2d(img, theta)
    proj_vals = [f'{v:.2f}' for v in proj[0, 0, :, 0].tolist()]
    print(f'  {theta_deg:>3}°: [{"  ".join(proj_vals)}]')

print()
print('关键观察:')
print('  不同角度看到的"密度分布"不同')
print('  0° 看出左右不对称 (X=2有骨头)')
print('  90° 看出上下不对称 (Y=0,1有骨头)')
print('  60° 看出斜向信息 (补充前两个角度的盲区)')
print('  20个角度合起来才能更好地还原原图')
