#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Pipeline模块
提供视频生成Pipeline的核心组件和工厂函数
"""

from .base import PipelineContext, PipelineStage, VideoGenerationPipeline
from .audio_stage import AudioProcessingStage, create_audio_stage
from .subtitle_stage import SubtitleGenerationStage, create_subtitle_stage
from .bgm_stage import BGMIntegrationStage, create_bgm_stage
from .video_stage import VideoCreationStage, create_video_stage
from .clip_extraction_stage import (
    ClipExtractionStage,
    SmartClipExtractionStage,
    create_clip_extraction_stage,
    create_smart_clip_extraction_stage
)

__all__ = [
    # 基础组件
    'PipelineContext',
    'PipelineStage',
    'VideoGenerationPipeline',
    # 处理阶段
    'AudioProcessingStage',
    'SubtitleGenerationStage',
    'BGMIntegrationStage',
    'VideoCreationStage',
    'ClipExtractionStage',
    'SmartClipExtractionStage',
    # 阶段工厂函数
    'create_audio_stage',
    'create_subtitle_stage',
    'create_bgm_stage',
    'create_video_stage',
    'create_clip_extraction_stage',
    'create_smart_clip_extraction_stage',
    # Pipeline工厂函数
    'create_standard_pipeline',
    'create_custom_pipeline'
]


def create_standard_pipeline() -> VideoGenerationPipeline:
    """创建标准视频生成Pipeline

    标准Pipeline包含以下阶段:
    1. 音频处理阶段
    2. 字幕生成阶段
    3. BGM集成阶段
    4. 视频合成阶段

    Returns:
        配置好的标准Pipeline实例
    """
    pipeline = VideoGenerationPipeline("standard_video_generation")

    # 按顺序添加各处理阶段
    pipeline.add_stage(create_audio_stage())
    pipeline.add_stage(create_subtitle_stage())
    pipeline.add_stage(create_bgm_stage())
    pipeline.add_stage(create_video_stage())

    return pipeline


def create_custom_pipeline(stages: list = None, name: str = "custom_pipeline") -> VideoGenerationPipeline:
    """创建自定义Pipeline

    Args:
        stages: 自定义阶段列表，为None时创建空Pipeline
        name: Pipeline名称

    Returns:
        配置好的自定义Pipeline实例
    """
    pipeline = VideoGenerationPipeline(name)

    if stages:
        for stage in stages:
            pipeline.add_stage(stage)

    return pipeline
