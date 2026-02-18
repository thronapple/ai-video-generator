#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
模型管理模块
提供显存分配和模型生命周期管理
"""

from .vram_allocator import VRAMAllocator, get_vram_allocator
from .model_manager import ModelManager, get_model_manager

__all__ = [
    'VRAMAllocator',
    'get_vram_allocator',
    'ModelManager',
    'get_model_manager',
]
