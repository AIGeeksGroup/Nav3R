import os
import importlib

# List all files in the current directory
files = os.listdir(os.path.dirname(__file__))
if os.environ.get("MTU3D_QUERY_ONLY") == "1":
    files = [f for f in files if f != "pcd_mask3d_encoder.py"]

# Import each Python file
for f in files:
    module_name, ext = os.path.splitext(f)
    if ext == ".py" and module_name != "__init__":
        globals()[module_name] = importlib.import_module("." + module_name, package=__name__)
