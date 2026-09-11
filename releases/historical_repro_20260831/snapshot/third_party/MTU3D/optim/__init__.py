import os

if os.environ.get("MTU3D_QUERY_ONLY") != "1":
    from .loss import *
