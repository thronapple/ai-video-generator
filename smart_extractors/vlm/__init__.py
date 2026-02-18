#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
视觉语言模型模块
提供SmolVLM2等VLM的封装
"""

from .frame_sampler import (
    FrameSampler,
    SamplingStrategy,
    SampledFrame,
    SamplingResult,
)

from .smolvlm_engine import (
    SmolVLM2Engine,
    QuantizationMode,
    GenerationConfig,
    VLMResponse,
)

__all__ = [
    'FrameSampler',
    'SamplingStrategy',
    'SampledFrame',
    'SamplingResult',
    'SmolVLM2Engine',
    'QuantizationMode',
    'GenerationConfig',
    'VLMResponse',
]
