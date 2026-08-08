"""Minimal setup.py — not on PyPI, just for `pip install -e .`"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_desc = f.read()

with open("requirements.txt", "r", encoding="utf-8") as f:
    deps = [line.strip() for line in f if line.strip() and not line.startswith("#")]

setup(
    name="skin-cancer-cnn",
    version="1.0.0",
    author="Dinis",
    description="CNN for skin lesion classification (ISIC dataset)",
    long_description=long_desc,
    long_description_content_type="text/markdown",
    url="https://github.com/dinis-a/skin-cancer-cnn",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=deps,
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
    ],
)
