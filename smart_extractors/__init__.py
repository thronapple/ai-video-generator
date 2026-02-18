#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
智能视频片段提取器模块

提供基于AI的视频高光检测和片段提取功能：
- SmolVLM2: 视觉语言模型，支持自然语言查询
- FunClip: 语音识别+LLM分析，支持中文

主要组件：
- AIClipExtractor: 提取器基类
- SmartExtractorManager: 提取器管理器
- VRAMAllocator: 显存分配器
- ModelManager: 模型生命周期管理
"""

from .base import (
    AIModelStatus,
    ExtractorType,
    HighlightResult,
    ExtractionRequest,
    ExtractorStats,
    AIClipExtractor,
    SmartExtractorManager,
)

from .models import (
    VRAMAllocator,
    get_vram_allocator,
    ModelManager,
    get_model_manager,
)

from .config import (
    SmolVLM2Config,
    FunClipConfig,
    FusionConfig,
    VRAMConfig,
    SmartExtractorConfig,
    load_config,
    save_config,
    get_default_config,
)

# SmolVLM2提取器
from .smolvlm_extractor import SmolVLM2Extractor

# FunClip提取器
from .funclip_extractor import FunClipExtractor

# VLM组件 (可选导入)
from .vlm import (
    FrameSampler,
    SamplingStrategy,
    SmolVLM2Engine,
    QuantizationMode,
)

# ASR组件 (可选导入)
from .asr import (
    FunASREngine,
    TranscriptAnalyzer,
    LLMMode,
)

# 结果融合
from .result_fusion import ResultFusion, FusedHighlight

__version__ = '0.1.0'

__all__ = [
    # 基类和数据结构
    'AIModelStatus',
    'ExtractorType',
    'HighlightResult',
    'ExtractionRequest',
    'ExtractorStats',
    'AIClipExtractor',
    'SmartExtractorManager',

    # 模型管理
    'VRAMAllocator',
    'get_vram_allocator',
    'ModelManager',
    'get_model_manager',

    # 配置
    'SmolVLM2Config',
    'FunClipConfig',
    'FusionConfig',
    'VRAMConfig',
    'SmartExtractorConfig',
    'load_config',
    'save_config',
    'get_default_config',

    # SmolVLM2提取器
    'SmolVLM2Extractor',

    # FunClip提取器
    'FunClipExtractor',

    # VLM组件
    'FrameSampler',
    'SamplingStrategy',
    'SmolVLM2Engine',
    'QuantizationMode',

    # ASR组件
    'FunASREngine',
    'TranscriptAnalyzer',
    'LLMMode',

    # 结果融合
    'ResultFusion',
    'FusedHighlight',
]
