#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
智能视频片段提取器基础模块
定义AI提取器的基类、数据结构和通用接口
"""

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Callable
from enum import Enum
import time

# 导入项目日志配置
try:
    from logger_config import get_logger
    logger = get_logger(__name__)
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


class AIModelStatus(Enum):
    """AI模型状态枚举"""
    UNLOADED = "unloaded"      # 未加载
    LOADING = "loading"        # 加载中
    READY = "ready"            # 就绪
    PROCESSING = "processing"  # 处理中
    ERROR = "error"            # 错误
    DEGRADED = "degraded"      # 降级模式运行


class ExtractorType(Enum):
    """提取器类型枚举"""
    SMOLVLM = "smolvlm"        # SmolVLM2视频理解
    FUNCLIP = "funclip"        # FunClip语音分析
    COMBINED = "combined"      # 融合模式


@dataclass
class HighlightResult:
    """高光片段检测结果"""
    start_time: float                        # 开始时间（秒）
    end_time: float                          # 结束时间（秒）
    confidence: float                        # 置信度 [0.0, 1.0]
    label: str                               # 标签/描述
    source: str                              # 来源: 'smolvlm', 'funclip', 'fused'
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        """片段时长"""
        return self.end_time - self.start_time

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'start_time': self.start_time,
            'end_time': self.end_time,
            'duration': self.duration,
            'confidence': self.confidence,
            'label': self.label,
            'source': self.source,
            'metadata': self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'HighlightResult':
        """从字典创建"""
        return cls(
            start_time=data['start_time'],
            end_time=data['end_time'],
            confidence=data.get('confidence', 0.5),
            label=data.get('label', ''),
            source=data.get('source', 'unknown'),
            metadata=data.get('metadata', {})
        )


@dataclass
class ExtractionRequest:
    """提取请求参数"""
    video_path: str                          # 视频文件路径
    query: Optional[str] = None              # 自然语言查询（用于SmolVLM2）
    language: str = "zh"                     # 语言代码
    min_clip_duration: float = 2.0           # 最小片段时长（秒）
    max_clip_duration: float = 30.0          # 最大片段时长（秒）
    max_clips: int = 10                      # 最大片段数量
    confidence_threshold: float = 0.6        # 置信度阈值
    use_cache: bool = True                   # 是否使用缓存

    # 高级选项
    frame_interval: float = 1.0              # 帧采样间隔（秒）
    max_frames: int = 32                     # 最大采样帧数
    asr_hotwords: List[str] = field(default_factory=list)  # ASR热词

    def validate(self) -> bool:
        """验证请求参数"""
        if not self.video_path or not os.path.exists(self.video_path):
            logger.error(f"视频文件不存在: {self.video_path}")
            return False
        if self.min_clip_duration <= 0 or self.max_clip_duration <= 0:
            logger.error("片段时长必须为正数")
            return False
        if self.min_clip_duration > self.max_clip_duration:
            logger.error("最小时长不能大于最大时长")
            return False
        if not 0 <= self.confidence_threshold <= 1:
            logger.error("置信度阈值必须在0-1之间")
            return False
        return True


@dataclass
class ExtractorStats:
    """提取器统计信息"""
    model_name: str = ""
    vram_usage_mb: int = 0
    processing_time_s: float = 0.0
    clips_found: int = 0
    is_degraded: bool = False
    error_count: int = 0


class AIClipExtractor(ABC):
    """
    AI视频片段提取器抽象基类

    所有AI提取器必须继承此类并实现抽象方法
    """

    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化提取器

        Args:
            config: 配置字典
        """
        self.config = config or {}
        self.model_status = AIModelStatus.UNLOADED
        self.vram_usage_mb = 0
        self.is_initialized = False
        self.stats = ExtractorStats()
        self._progress_callback: Optional[Callable[[float, str], None]] = None

    @property
    @abstractmethod
    def extractor_type(self) -> ExtractorType:
        """提取器类型"""
        pass

    @abstractmethod
    def get_vram_requirement(self, quality: str = 'medium') -> int:
        """
        获取显存需求（MB）

        Args:
            quality: 质量级别 ('high', 'medium', 'low')

        Returns:
            显存需求（MB）
        """
        pass

    @abstractmethod
    def initialize(self, vram_budget_mb: int = 4096) -> bool:
        """
        初始化模型

        Args:
            vram_budget_mb: 显存预算（MB）

        Returns:
            是否初始化成功
        """
        pass

    @abstractmethod
    def extract_highlights(self, request: ExtractionRequest) -> List[HighlightResult]:
        """
        提取高光片段

        Args:
            request: 提取请求

        Returns:
            高光片段列表
        """
        pass

    @abstractmethod
    def cleanup(self) -> None:
        """释放资源"""
        pass

    def can_run_on_vram(self, available_vram_mb: int, quality: str = 'medium') -> bool:
        """
        检查是否可以在给定显存下运行

        Args:
            available_vram_mb: 可用显存（MB）
            quality: 质量级别

        Returns:
            是否可以运行
        """
        required = self.get_vram_requirement(quality)
        return available_vram_mb >= required

    def set_progress_callback(self, callback: Callable[[float, str], None]) -> None:
        """
        设置进度回调

        Args:
            callback: 回调函数 (progress: 0-1, message: str)
        """
        self._progress_callback = callback

    def _report_progress(self, progress: float, message: str = "") -> None:
        """报告进度"""
        if self._progress_callback:
            self._progress_callback(progress, message)

    def get_stats(self) -> ExtractorStats:
        """获取统计信息"""
        return self.stats

    def is_ready(self) -> bool:
        """检查是否就绪"""
        return self.is_initialized and self.model_status == AIModelStatus.READY


class SmartExtractorManager:
    """
    智能提取器管理器

    管理多个AI提取器的生命周期和协调执行
    """

    def __init__(self, config: Dict[str, Any] = None):
        """
        初始化管理器

        Args:
            config: 配置字典
        """
        self.config = config or {}
        self._extractors: Dict[ExtractorType, AIClipExtractor] = {}
        self._initialized = False
        self.logger = logger

    def register_extractor(self, extractor: AIClipExtractor) -> None:
        """
        注册提取器

        Args:
            extractor: 提取器实例
        """
        self._extractors[extractor.extractor_type] = extractor
        self.logger.info(f"注册提取器: {extractor.extractor_type.value}")

    def get_extractor(self, extractor_type: ExtractorType) -> Optional[AIClipExtractor]:
        """
        获取提取器

        Args:
            extractor_type: 提取器类型

        Returns:
            提取器实例，不存在返回None
        """
        return self._extractors.get(extractor_type)

    def initialize_all(self, vram_budget_mb: int = 7500) -> bool:
        """
        初始化所有提取器

        Args:
            vram_budget_mb: 总显存预算

        Returns:
            是否全部初始化成功
        """
        success = True
        for extractor_type, extractor in self._extractors.items():
            try:
                if extractor.initialize(vram_budget_mb):
                    self.logger.info(f"{extractor_type.value} 初始化成功")
                else:
                    self.logger.warning(f"{extractor_type.value} 初始化失败")
                    success = False
            except Exception as e:
                self.logger.error(f"{extractor_type.value} 初始化异常: {e}")
                success = False

        self._initialized = success
        return success

    def cleanup_all(self) -> None:
        """清理所有提取器"""
        for extractor in self._extractors.values():
            try:
                extractor.cleanup()
            except Exception as e:
                self.logger.warning(f"清理提取器时出错: {e}")
        self._initialized = False

    def extract_with_fusion(self, request: ExtractionRequest,
                            modes: List[ExtractorType] = None) -> List[HighlightResult]:
        """
        使用指定模式提取并融合结果

        Args:
            request: 提取请求
            modes: 要使用的提取器类型列表

        Returns:
            融合后的高光片段列表
        """
        if modes is None:
            modes = list(self._extractors.keys())

        all_results = []

        for mode in modes:
            extractor = self._extractors.get(mode)
            if extractor and extractor.is_ready():
                try:
                    results = extractor.extract_highlights(request)
                    all_results.extend(results)
                    self.logger.info(f"{mode.value} 提取到 {len(results)} 个片段")
                except Exception as e:
                    self.logger.error(f"{mode.value} 提取失败: {e}")

        # TODO: 在阶段4实现结果融合
        return all_results

    @property
    def available_extractors(self) -> List[ExtractorType]:
        """可用的提取器列表"""
        return [t for t, e in self._extractors.items() if e.is_ready()]
