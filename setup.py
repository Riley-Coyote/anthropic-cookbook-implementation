"""Setup script for Anthropic Cookbook Implementation"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="anthropic-cookbook-implementation",
    version="1.0.0",
    author="Riley-Coyote",
    author_email="",
    description="Complete implementation of Anthropic Cookbook examples",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Riley-Coyote/anthropic-cookbook-implementation",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "anthropic>=0.3.0",
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "scikit-learn>=1.0.0",
        "pytest>=7.0.0",
        "python-dotenv>=0.19.0",
        "aiohttp>=3.8.0",
        "pydantic>=2.0.0",
        "Pillow>=9.0.0",
        "PyPDF2>=3.0.0",
        "beautifulsoup4>=4.11.0",
        "lxml>=4.9.0",
    ],
    extras_require={
        "dev": [
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.991",
            "pre-commit>=2.20.0",
            "pytest-cov>=4.0.0",
            "pytest-asyncio>=0.20.0",
        ],
        "all": [
            "openai>=1.0.0",
            "pinecone-client>=2.0.0",
            "pymongo>=4.0.0",
            "wikipedia-api>=0.5.0",
            "wolframalpha>=5.0.0",
            "deepgram-sdk>=2.0.0",
            "voyageai>=0.1.0",
            "llama-index>=0.9.0",
            "transformers>=4.30.0",
            "torch>=2.0.0",
            "sentence-transformers>=2.2.0",
        ]
    },
    entry_points={
        "console_scripts": [
            "anthropic-cookbook=examples.cli:main",
        ],
    },
)