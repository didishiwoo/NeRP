"""展示 NeRP 训练结果 — 自动查找最新数据"""
import os, sys, glob
import matplotlib
matplotlib.rcParams['font.family'] = ['Arial', 'Helvetica', 'sans-serif']
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

def load_img(path):
    img = np.array(Image.open(path), dtype=np.float32) / 255.0
    # 去掉最亮和最暗的 1% 极端值，让显示集中在主体范围
    lo, hi = np.percentile(img, [1, 99])
    img = np.clip((img - lo) / (hi - lo + 1e-8), 0, 1)
    return img

base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 自动查找最近的 Phase 1 和 Phase 2 输出
p1_dirs = sorted(glob.glob(os.path.join(base, 'outputs/*_image_regression/*/*/images')))
p2_dirs = sorted(glob.glob(os.path.join(base, 'outputs/*_ct_recon/*_pretrain/*/images')))

if not p1_dirs or not p2_dirs:
    print('未找到训练输出，请先运行 pixi run xie_all')
    sys.exit(1)

p1_dir = os.path.dirname(p1_dirs[-1])  # 最新的 Phase 1
p2_dir = os.path.dirname(p2_dirs[-1])  # 最新的 Phase 2

print(f'Phase 1: {os.path.basename(os.path.dirname(p1_dir))}')
print(f'Phase 2: {os.path.basename(os.path.dirname(p2_dir))}')

# 找到最终重建图
p2_recon = sorted(glob.glob(os.path.join(p2_dir, 'images', 'recon_1000_*.png')))
p1_test = os.path.join(p1_dir, 'images', 'test.png')
p2_test = os.path.join(p2_dir, 'images', 'test.png')

if not p2_recon:
    p2_recon = sorted(glob.glob(os.path.join(p2_dir, 'images', 'recon_*.png')))
    
p2_recon_path = p2_recon[-1] if p2_recon else p2_test
p2_psnr = os.path.splitext(os.path.basename(p2_recon_path))[0].split('_')[-1]

# 三图对比
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('NeRP Reconstruction on Your CT Data', fontsize=14)

axes[0].imshow(load_img(p1_test), cmap='gray', vmin=0, vmax=1)
axes[0].set_title('Prior Image (Stnd)\nused for initialization', fontsize=11)

axes[1].imshow(load_img(p2_recon_path), cmap='gray', vmin=0, vmax=1)
axes[1].set_title(f'NeRP Reconstruction\nPSNR {p2_psnr}', fontsize=11)

axes[2].imshow(load_img(p2_test), cmap='gray', vmin=0, vmax=1)
axes[2].set_title('Ground Truth (Bone)\nfull scan reference', fontsize=11)

for ax in axes.ravel():
    ax.axis('off')

plt.tight_layout()
out_path = os.path.join(base, 'outputs', 'comparison_result.png')
plt.savefig(out_path, dpi=200, bbox_inches='tight')
print(f'\nSaved to: outputs/comparison_result.png')
print(f'Open with: open {out_path}')
