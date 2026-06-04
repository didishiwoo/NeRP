"""转换 DICOM 为 NeRP 可用格式"""
import os, sys, glob
import numpy as np

try:
    import pydicom
except ImportError:
    print("请先安装: pixi add pydicom && pixi run pip install pyjpegls")
    sys.exit(1)

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_root = os.path.join(base_dir, 'Xie_De_Chen', 'Sinus - 22479')

# 选择两个相似但不同的序列模拟"前后两次扫描"
# prior: 1.25mm Stnd (标准重建)
# target: 1.25mm Bone (骨算法重建, 边缘更锐利)
series_map = {
    'prior': ('125mm_Stnd_5', 'xie_prior.npz'),
    'target': ('125mm_Bone_4', 'xie_target.npz'),
}

for role, (folder, out_name) in series_map.items():
    folder_path = os.path.join(data_root, folder)
    files = sorted(glob.glob(os.path.join(folder_path, '*.dcm')))
    
    # 读取所有切片
    slices = []
    for f in files:
        ds = pydicom.dcmread(f)
        # 转换为 HU
        img = ds.pixel_array.astype(np.float32)
        intercept = float(getattr(ds, 'RescaleIntercept', 0))
        slope = float(getattr(ds, 'RescaleSlope', 1))
        img_hu = img * slope + intercept
        slices.append(img_hu)
    
    volume = np.stack(slices, axis=0)  # (97, 512, 512)
    
    # 归一化到 [0, 1]
    vmin, vmax = volume.min(), volume.max()
    volume_norm = (volume - vmin) / (vmax - vmin)
    
    # 保存
    out_path = os.path.join(base_dir, 'data', out_name)
    np.savez(out_path, data=volume_norm)
    
    print(f'{role}: {folder}')
    print(f'  shape: {volume_norm.shape}')
    print(f'  range: [{volume_norm.min():.4f}, {volume_norm.max():.4f}]')
    print(f'  saved to: data/{out_name}')
    print()

print('Done! 现在可以修改配置文件使用你的数据了。')
