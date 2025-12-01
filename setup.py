"""
RefineBench Evaluation Library

A user-friendly library for evaluating language models on the RefineBench benchmark.
Supports multiple refinement settings and provides both turn-level and lightweight experimental environments.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="refinebench-eval",
    version="0.1.0",
    author="RefineBench Team",
    author_email="refinebench@example.com",
    description="A library for evaluating language models on the RefineBench benchmark",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/RefineBench/refinebench-eval",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov>=2.0",
            "black>=21.0",
            "flake8>=3.8",
            "mypy>=0.800",
        ],
    },
    entry_points={
        "console_scripts": [
            "refinebench-eval=refinebench_eval.cli:main",
        ],
    },
    include_package_data=True,
    package_data={
        "refinebench_eval": ["*.yaml", "*.yml", "*.json"],
    },
)
