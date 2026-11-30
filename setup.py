from setuptools import setup, find_packages

setup(
    name="churn-modelling",
    version="0.1.0",
    description="Customer churn modelling project",
    packages=find_packages(),
    install_requires=[
        "python-dotenv",
        "ipykernel",
        "numpy",
        "pandas",
        "matplotlib",
        "seaborn",
        "scikit-learn",
        "tqdm",
        "mlflow",
        "streamlit",
        "pymongo",
    ],
    python_requires=">=3.10",
)
