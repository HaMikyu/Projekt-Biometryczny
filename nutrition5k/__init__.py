"""Shared Nutrition5k data code: metadata/split helpers and Lightning DataModules.

Importing the package installs the GPU limiter (nutrition5k/gpu.py, docs/gpu.md).
"""
from nutrition5k import gpu

gpu.install()
