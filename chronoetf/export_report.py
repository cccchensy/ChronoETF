"""从原命令入口导出 report 目录中的报告。"""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    script = Path(__file__).resolve().parents[1] / "report" / "export_report.py"
    run_path(str(script), run_name="__main__")
