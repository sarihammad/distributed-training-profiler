"""Distributed Training Profiler - Models Package"""

from .llama_mini import LlamaMini, create_llama_mini_config
from .resnet_ddp import ResNetDDP, create_resnet_config

__all__ = [
    'LlamaMini',
    'create_llama_mini_config',
    'ResNetDDP', 
    'create_resnet_config',
]
