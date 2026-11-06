"""MTU3D data package.

Online inference imports the concrete helpers it needs.  Avoid importing every
training dataset (and its unrelated optional dependencies) as a side effect of
loading the frozen model.
"""
