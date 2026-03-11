from setuptools import setup, find_packages

setup(
    name="turtle_quant",
    version="0.1.0",
    description="AI-Enhanced Quantitative Research Workflow based on Turtle Trading Rules",
    packages=find_packages(exclude=["tests*", "notebooks*"]),
    python_requires=">=3.10",
    install_requires=[
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "pydantic>=2.0.0",
        "pyyaml>=6.0",
        "matplotlib>=3.7.0",
        "plotly>=5.15.0",
        "openpyxl>=3.1.0",
        "click>=8.1.0",
        "anthropic>=0.34.0",
    ],
    entry_points={
        "console_scripts": [
            "tq=cli:main",
        ],
    },
)
