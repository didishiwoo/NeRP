"""修补 PyTorch 2.x 的 meshgrid 兼容性（一次性的）"""

import os

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

fixes = [
    # data.py: 2D grid
    {
        'file': 'data.py',
        'old': "grid_y, grid_x = torch.meshgrid([torch.linspace(0, 1, steps=h),\n                                     torch.linspace(0, 1, steps=w)])",
        'new': "grid_y, grid_x = torch.meshgrid(\n        torch.linspace(0, 1, steps=h),\n        torch.linspace(0, 1, steps=w),\n        indexing='ij')",
    },
    # data.py: 3D grid
    {
        'file': 'data.py',
        'old': "grid_z, grid_y, grid_x = torch.meshgrid([torch.linspace(0, 1, steps=c), \\\n                                            torch.linspace(0, 1, steps=h), \\\n                                            torch.linspace(0, 1, steps=w)])",
        'new': "grid_z, grid_y, grid_x = torch.meshgrid(\n        torch.linspace(0, 1, steps=c),\n        torch.linspace(0, 1, steps=h),\n        torch.linspace(0, 1, steps=w),\n        indexing='ij')",
    },
    # utils.py: CT projection grid
    {
        'file': 'utils.py',
        'old': "\ty, x = torch.meshgrid([torch.arange(h, dtype=torch.float32) / h - 0.5,\n\t\t\t\t\t\t\ttorch.arange(w, dtype=torch.float32) / w - 0.5])",
        'new': "\ty, x = torch.meshgrid(\n\t\ttorch.arange(h, dtype=torch.float32) / h - 0.5,\n\t\ttorch.arange(w, dtype=torch.float32) / w - 0.5,\n\t\tindexing='ij')",
    },
]

patched = 0
for fix in fixes:
    path = os.path.join(base_dir, fix['file'])
    with open(path, 'r') as f:
        content = f.read()
    if fix['old'] in content:
        content = content.replace(fix['old'], fix['new'])
        with open(path, 'w') as f:
            f.write(content)
        print(f'  ✅ {fix["file"]}: meshgrid patched')
        patched += 1
    else:
        print(f'  ✓ {fix["file"]}: already patched or no match')

print(f'\nDone: {patched}/3 meshgrid calls patched')
