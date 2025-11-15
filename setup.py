from setuptools import setup, find_packages

setup(
    name="feedback_guided_kd",
    version="0.1.0",
    description="Feedback-Guided Knowledge Distillation framework demo",
    author="Mohamed Chouai",
    packages=find_packages(exclude=("tests", "tools", "projects")),
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "numpy",
        "pyyaml",
        "tqdm",
    ],
    python_requires=">=3.9",
)
