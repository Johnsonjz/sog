from setuptools import find_packages, setup

setup(
    name="sog",
    version="2.0.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy",
        "torch>=2.5",
    ],
    extras_require={
        "aoti": ["torch>=2.6"],
    },
    author="SOG contributors",
    description="Framework-agnostic Sum-of-Gaussians (SOG) long-range electrostatics for MLIPs",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    python_requires=">=3.10",
)
