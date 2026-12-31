"""路径写法在主配置、Avatar 标定和视觉工具之间保持一致。"""

import os
from pathlib import Path


def expand_path(value: str) -> Path:
    """展开 ~ 和环境变量，保留相对路径供调用方选择基准目录。"""
    return Path(os.path.expandvars(os.path.expanduser(value)))
