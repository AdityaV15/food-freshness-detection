from setuptools import setup, find_packages

setup(
    name="food_freshness",
    version="0.1.0",
    description="Food Freshness Detection Model Project using TensorFlow",
    packages=find_packages(),
    install_requires=[
        "tensorflow>=2.8.0",
        "matplotlib",
        "pillow",
        "scikit-learn",
        "pandas",
        "tqdm",
    ],
    python_requires=">=3.8",
)
