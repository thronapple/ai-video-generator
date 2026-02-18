#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
智能视频片段提取Pipeline阶段

提供基于AI的视频高光检测和片段提取能力:
- SmolVLM2: 视觉语言模型分析
- FunClip: 语音识别+LLM分析
- 结果融合: 多源结果智能合并
"""

import os
import json
from typing import Dict, Any, Optional, List

from .base import PipelineStage, PipelineContext
from logger_config import get_logger

logger = get_logger(__name__)


class ClipExtractionStage(PipelineStage):
    """
    智能视频片段提取阶段

    支持多种提取模式:
    - scene: 场景检测
    - keyword: 关键词匹配
    - game: 游戏事件检测
    - smolvlm: SmolVLM2视觉分析
    - funclip: FunClip语音分析
    - smart: 智能融合(SmolVLM2+FunClip)
    """

    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化片段提取阶段

        Args:
            config: 阶段配置
        """
        super().__init__(
            name="clip_extraction",
            description="智能视频片段提取"
        )

        self.config = config or {}
        self._extractor = None
        self._extraction_config = None

    def _load_extraction_config(self) -> Dict[str, Any]:
        """加载提取配置"""
        if self._extraction_config is not None:
            return self._extraction_config

        config_path = self.config.get(
            'config_path',
            'clip_extraction_config.json'
        )

        try:
            if os.path.exists(config_path):
                with open(config_path, 'r', encoding='utf-8') as f:
                    self._extraction_config = json.load(f)
                self.logger.info(f"加载提取配置: {config_path}")
            else:
                self._extraction_config = {}
                self.logger.warning(f"配置文件不存在: {config_path}, 使用默认配置")
        except Exception as e:
            self.logger.error(f"加载配置失败: {e}")
            self._extraction_config = {}

        return self._extraction_config

    def _get_extractor(self):
        """获取或创建提取器实例"""
        if self._extractor is None:
            try:
                from clip_extractor import IntelligentClipExtractor, ExtractionCriteria
                extraction_config = self._load_extraction_config()
                clip_config = extraction_config.get('clip_extraction', {})
                self._extractor = IntelligentClipExtractor(clip_config)
                self.logger.info("IntelligentClipExtractor已初始化")
            except ImportError as e:
                self.logger.error(f"无法导入clip_extractor: {e}")
                raise

        return self._extractor

    def validate_input(self, context: PipelineContext) -> bool:
        """验证输入参数"""
        # 检查视频源
        video_path = context.get_asset('source_video')
        if not video_path:
            video_path = context.project_config.get('video_path')

        if not video_path:
            context.add_error("未提供源视频路径")
            return False

        if not os.path.exists(video_path):
            context.add_error(f"视频文件不存在: {video_path}")
            return False

        # 保存到资产
        context.add_asset('source_video', video_path)
        return True

    def process(self, context: PipelineContext) -> PipelineContext:
        """
        执行片段提取

        Args:
            context: Pipeline上下文

        Returns:
            更新后的上下文
        """
        video_path = context.get_asset('source_video')
        self.logger.info(f"开始片段提取: {os.path.basename(video_path)}")

        # 获取提取器
        extractor = self._get_extractor()

        # 加载配置
        extraction_config = self._load_extraction_config()
        clip_config = extraction_config.get('clip_extraction', {})

        # 获取提取参数
        stage_config = context.project_config.get('clip_extraction', {})

        # 确定提取模式
        extraction_modes = stage_config.get('extraction_modes')
        if not extraction_modes:
            # 根据配置决定默认模式
            smart_config = clip_config.get('smart_extraction', {})
            if smart_config.get('enabled', False):
                extraction_modes = ['smart']
            else:
                extraction_modes = ['scene']

        self.logger.info(f"提取模式: {extraction_modes}")

        # 构建提取条件
        from clip_extractor import ExtractionCriteria

        # 获取预设
        preset_name = stage_config.get('preset', 'balanced')
        presets = extraction_config.get('extraction_presets', {})
        preset = presets.get(preset_name, {})

        criteria = ExtractionCriteria(
            min_duration=stage_config.get('min_duration', preset.get('min_duration', 3.0)),
            max_duration=stage_config.get('max_duration', preset.get('max_duration', 12.0)),
            target_duration=stage_config.get('target_duration', preset.get('target_duration', 60.0)),
            motion_preference=stage_config.get('motion_preference', preset.get('motion_preference', 'medium')),
            quality_threshold=stage_config.get('quality_threshold', preset.get('quality_threshold', 0.5)),
            max_clips=stage_config.get('max_clips', preset.get('max_clips', 8)),
            enable_audio_analysis=stage_config.get('enable_audio_analysis', False),
            keywords=stage_config.get('keywords', [])
        )

        self.logger.debug(f"提取条件: min={criteria.min_duration}s, max={criteria.max_duration}s, "
                         f"target={criteria.target_duration}s, quality>{criteria.quality_threshold}")

        # 执行提取
        clips = extractor.extract_highlights(
            video_path=video_path,
            criteria=criteria,
            extraction_modes=extraction_modes
        )

        # 保存结果
        context.add_asset('extracted_clips', clips)

        # 计算统计信息
        total_duration = sum(c.duration for c in clips)
        clip_types = {}
        for c in clips:
            clip_types[c.clip_type] = clip_types.get(c.clip_type, 0) + 1

        context.metadata['clip_extraction'] = {
            'total_clips': len(clips),
            'total_duration': total_duration,
            'extraction_modes': extraction_modes,
            'preset': preset_name,
            'clip_types': clip_types
        }

        self.logger.info(f"片段提取完成: {len(clips)} 个片段, 总时长 {total_duration:.1f}s")

        # 可选: 保存结果到文件
        if stage_config.get('save_results', True):
            results_path = os.path.join(
                context.working_dir,
                'extraction_results.json'
            )
            extractor.save_extraction_results(clips, results_path)
            context.add_asset('extraction_results_path', results_path)

        return context

    def cleanup(self, context: PipelineContext) -> None:
        """清理资源"""
        if self._extractor:
            try:
                # 清理智能提取器
                if hasattr(self._extractor, 'cleanup_smart_extractors'):
                    self._extractor.cleanup_smart_extractors()
                self.logger.debug("片段提取器资源已清理")
            except Exception as e:
                self.logger.warning(f"清理失败: {e}")

    def get_status(self) -> Dict[str, Any]:
        """获取阶段状态"""
        status = {
            'name': self.name,
            'description': self.description,
            'extractor_initialized': self._extractor is not None,
            'config_loaded': self._extraction_config is not None
        }

        if self._extractor and hasattr(self._extractor, 'smart_extractor'):
            smart = self._extractor.smart_extractor
            if smart and not smart.get('error'):
                status['smart_extractor'] = {
                    'initialized': smart.get('initialized', False),
                    'smolvlm_enabled': smart.get('smolvlm') is not None,
                    'funclip_enabled': smart.get('funclip') is not None,
                    'fusion_enabled': smart.get('fusion') is not None
                }

        return status


def create_clip_extraction_stage(config: Dict[str, Any] = None) -> ClipExtractionStage:
    """
    创建片段提取阶段实例

    Args:
        config: 阶段配置

    Returns:
        ClipExtractionStage实例
    """
    return ClipExtractionStage(config)


class SmartClipExtractionStage(ClipExtractionStage):
    """
    智能片段提取阶段 (默认使用smart模式)

    专门用于AI辅助的视频片段提取
    """

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(config)
        self.name = "smart_clip_extraction"
        self.description = "AI智能视频片段提取"

    def process(self, context: PipelineContext) -> PipelineContext:
        """执行智能提取"""
        # 强制使用smart模式
        stage_config = context.project_config.get('clip_extraction', {})
        stage_config['extraction_modes'] = ['smart']
        context.project_config['clip_extraction'] = stage_config

        return super().process(context)


def create_smart_clip_extraction_stage(config: Dict[str, Any] = None) -> SmartClipExtractionStage:
    """
    创建智能片段提取阶段实例

    Args:
        config: 阶段配置

    Returns:
        SmartClipExtractionStage实例
    """
    return SmartClipExtractionStage(config)
