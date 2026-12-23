"""Public inference entry point. Identical generation implementation in py_modules."""
from pathlib import Path
import runpy
import sys

modules = Path(__file__).resolve().parent / "py_modules"
sys.path.insert(0, str(modules))
if __name__ == "__main__":
    runpy.run_path(str(modules / "predict.py"), run_name="__main__")
