"""包装脚本：先加载 device_patch，再运行目标训练脚本"""
import sys
import os

# 把项目根目录加入 Python 路径，才能 import device_patch
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# 先加载 device_patch
import device_patch

# 获取要运行的脚本路径和参数
# run.py 的用法: python scripts/run.py train_image_regression.py --config ...
script_path = sys.argv[1]
script_args = sys.argv[2:]

# 把参数交给目标脚本
sys.argv = [script_path] + script_args

# 在同一个进程中执行目标脚本
with open(script_path) as f:
    code = f.read()
exec(code)
