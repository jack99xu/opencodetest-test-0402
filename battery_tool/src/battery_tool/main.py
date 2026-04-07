import sys
from pathlib import Path

# battery_tool/ is the project root; data lives at its parent level
_pkg_root = Path(__file__).parent.parent.parent  # battery_tool/
_project_root = _pkg_root.parent  # parent of battery_tool/
sys.path.insert(0, str(_pkg_root))

from battery_tool.core.config import Config
from battery_tool.core.pipeline import Pipeline


def main():
    config_path = _pkg_root / "config.yaml"
    config = Config.from_yaml(config_path)
    print(f"配置加载完成: data_root={config.data_root}, output_root={config.output_root}")

    # Run pipeline if data exists (data_root is relative to project root, not package root)
    data_root = _project_root / config.data_root
    if data_root.exists():
        pipeline = Pipeline(config)
        pipeline.run()
    else:
        print(f"数据目录不存在: {data_root}")
        print("跳过pipeline执行")


if __name__ == "__main__":
    main()