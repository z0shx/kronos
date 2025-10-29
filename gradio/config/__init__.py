# 为了避免导入冲突，从 finetune.config 导入 Config
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = str(Path(__file__).parent.parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    # 尝试从 finetune.config 导入 Config
    import importlib.util
    finetune_config_path = Path(project_root) / "finetune" / "config.py"
    if finetune_config_path.exists():
        spec = importlib.util.spec_from_file_location("finetune_config_module", finetune_config_path)
        finetune_config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(finetune_config_module)
        Config = finetune_config_module.Config
    else:
        # 如果 finetune/config.py 不存在，创建一个空的 Config 类
        class Config:
            pass
except Exception:
    # 如果导入失败，创建一个空的 Config 类
    class Config:
        pass