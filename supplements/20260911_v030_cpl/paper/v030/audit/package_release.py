"""Package the current verified v030 release."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parent/"figure3_install_20260909/package_current.py"),run_name="__main__")
