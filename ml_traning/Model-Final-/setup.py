from setuptools import setup, find_packages

setup(
    name="biai_fraud",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy",
        "pandas",
        "xgboost",
        "scikit-learn",
        "pyyaml",
        "pytest",
        "torch",
        "torchvision",
        "pillow",
    ],
    include_package_data=True,
    description="BFAI fraud detection package",
    author="Auto-generated",
)
