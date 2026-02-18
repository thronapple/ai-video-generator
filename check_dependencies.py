#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
检查性能测试所需依赖
"""

import sys

print("检查性能测试依赖...\n")

dependencies = {
    'numpy': 'NumPy (数值计算)',
    'psutil': 'psutil (系统监控)'
}

missing = []
for module, desc in dependencies.items():
    try:
        __import__(module)
        print(f"✅ {module:15} - {desc}")
    except ImportError:
        print(f"❌ {module:15} - {desc} (缺失)")
        missing.append(module)

if missing:
    print(f"\n⚠️  缺少依赖: {', '.join(missing)}")
    print("\n安装命令:")
    print(f"pip install {' '.join(missing)}")
    sys.exit(1)
else:
    print("\n✅ 所有依赖已安装，可以运行性能测试！")
    sys.exit(0)
