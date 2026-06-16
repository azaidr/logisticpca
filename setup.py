from pathlib import Path

from setuptools import find_packages, setup


ROOT = Path(__file__).resolve().parent
README = ROOT / "README.md"

if README.exists():
    long_description = README.read_text(encoding="utf-8")
else:
    long_description = "Logistic PCA: Dimensionality reduction for binary data via MM algorithm."


setup(
    name="logisticpca",
    version="0.3.4",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.20",
        "scipy>=1.7",
        "scikit-learn>=1.0",
    ],
    author="Reda Abouzaid",
    author_email="azaidr00@gmail.com",
    description="Logistic PCA: Dimensionality reduction for binary data via MM algorithm.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/azaidr/logisticpca",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Healthcare Industry",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering",
        "Topic :: Scientific/Engineering :: Mathematics",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
    python_requires=">=3.8",
)