from setuptools import find_packages, setup

setup(
    name="nav3r",
    version="0.2.0",
    description="Reconstruction-to-PTv3-to-MTU3D research integration",
    packages=find_packages(
        include=["nav3r", "nav3r.*", "stream3r", "stream3r.*"]
    ),
)
