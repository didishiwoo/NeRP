"""
NeRP Device Compatibility Patch
让 .cuda() 代码在 Mac (MPS) 上无需修改即可运行。

用法: 在训练脚本之前 import device_patch
  DEVICE=mps python -c "import device_patch" && python train_xxx.py
"""

import os
import sys
import torch


def get_device():
    if 'DEVICE' in os.environ:
        return os.environ['DEVICE']
    if torch.backends.mps.is_available():
        return 'mps'
    elif torch.cuda.is_available():
        return 'cuda'
    else:
        return 'cpu'


DEVICE = get_device()
print(f'[device_patch] Using device: {DEVICE}', file=sys.stderr)

# Patch 1: 拦截 nn.Module.cuda() → 重定向到 .to(DEVICE)
_original_module_cuda = torch.nn.Module.cuda
def _patched_module_cuda(self, device=None):
    return self.to(DEVICE)
torch.nn.Module.cuda = _patched_module_cuda

# Patch 2: 拦截 Tensor.cuda() → 重定向到 .to(DEVICE)
_original_tensor_cuda = torch.Tensor.cuda
def _patched_tensor_cuda(self, device=None, non_blocking=False, memory_format=torch.preserve_format):
    return self.to(DEVICE)
torch.Tensor.cuda = _patched_tensor_cuda

print(f'[device_patch] All .cuda() calls will redirect to "{DEVICE}"', file=sys.stderr)
