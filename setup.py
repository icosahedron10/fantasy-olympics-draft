from setuptools import setup, find_packages

setup(
    name="fantasy_olympics",
    version="0.1.0",
    description="Winter Olympics Fantasy Draft Optimization System",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "xgboost>=1.5.0",
        "scipy>=1.7.0",
    ],
    python_requires=">=3.8",
)
