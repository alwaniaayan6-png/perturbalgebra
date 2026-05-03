from setuptools import setup, find_packages

setup(
    name="perturbalgebra",
    version="0.3.0",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
)
