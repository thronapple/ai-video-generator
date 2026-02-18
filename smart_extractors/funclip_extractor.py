#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
FunClip提取器模块
基于语音识别+LLM分析的视频高光提取
"""

import time
from typing import List, Optional, Dict, Any

# 导入基类
from .base import (
    AIClipExtractor,
    HighlightResult,
    ExtractionRequest,
    ExtractorStats,
    ExtractorType,
    AIModelStatus,
)

# 导入ASR组件
from .asr.funasr_engine import FunASREngine, TranscriptionResult
from .asr.transcript_analyzer import TranscriptAnalyzer, LLMMode, AnalysisResult

# 导入模型管理
from .models import get_model_manager, get_vram_allocator
from .models.model_manager import ModelConfig

# 导入配置
from .config import FunClipConfig

# 导入异常
try:
    from exceptions import ASRProcessingError, LLMAnalysisError
except ImportError:
    class ASRProcessingError(Exception):
        pass
    class LLMAnalysisError(Exception):
        pass

# 导入日志
try:
    from logger_config import get_logger
    logger = get_logger(__name__)
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


class FunClipExtractor(AIClipExtractor):
    """
    FunClip视频高光提取器

    使用FunASR进行语音识别，然后用LLM分析转录文本
    识别精彩时刻和关键内容
    """

    # 显存需求
    VRAM_REQUIREMENTS = {
        'asr_only': 2048,
        'asr_api_llm': 2048,
        'asr_local_llm': 5120
    }

    def __init__(self, config: FunClipConfig = None):
        """
        初始化FunClip提取器

        Args:
            config: FunClip配置
        """
        super().__init__()

        self.config = config or FunClipConfig()
        self._status = AIModelStatus.UNLOADED
        self._stats = ExtractorStats()

        # 组件
        self._asr_engine: Optional[FunASREngine] = None
        self._analyzer: Optional[TranscriptAnalyzer] = None

        # 模型管理
        self._model_manager = get_model_manager()
        self._vram_allocator = get_vram_allocator()

        # 缓存
        self._transcript_cache: Dict[str, TranscriptionResult] = {}

        logger.info(f"FunClipExtractor初始化: asr={self.config.asr_model}, "
                    f"llm_mode={self.config.llm_mode}")

    @property
    def extractor_type(self) -> ExtractorType:
        return ExtractorType.FUNCLIP

    @property
    def status(self) -> AIModelStatus:
        return self._status

    @property
    def stats(self) -> ExtractorStats:
        return self._stats

    @property
    def vram_requirement_mb(self) -> int:
        """显存需求"""
        if self.config.llm_mode == "local":
            return self.VRAM_REQUIREMENTS['asr_local_llm']
        return self.VRAM_REQUIREMENTS['asr_api_llm']

    def initialize(self) -> bool:
        """
        初始化提取器

        Returns:
            是否初始化成功
        """
        if self._status == AIModelStatus.READY:
            return True

        try:
            self._status = AIModelStatus.LOADING
            logger.info("初始化FunClip提取器...")

            # 创建ASR引擎
            self._asr_engine = FunASREngine(
                model_name=self.config.asr_model,
                language=self.config.asr_language,
                hotwords=self.config.asr_hotwords,
                use_vad=True,
                use_punc=True
            )

            # 注册到模型管理器
            asr_config = ModelConfig(
                name="funasr",
                vram_mb=2048,
                loader=self._asr_engine.load,
                unloader=lambda _: self._asr_engine.unload(),
                priority=5
            )
            self._model_manager.register(asr_config)

            # 加载ASR模型
            result = self._model_manager.load("funasr")
            if result is None:
                # 直接加载
                if not self._asr_engine.load():
                    raise ASRProcessingError("无法加载FunASR模型")

            # 创建分析器
            llm_mode = LLMMode.API if self.config.llm_mode == "api" else LLMMode.LOCAL
            self._analyzer = TranscriptAnalyzer(
                mode=llm_mode,
                api_url=self.config.llm_api_url,
                api_model=self.config.llm_api_model,
                local_model=self.config.llm_local_model
            )

            # 检查LLM可用性
            if llm_mode == LLMMode.API:
                if not self._analyzer.check_api_available():
                    logger.warning("LLM API不可用，将使用基础分析模式")

            self._status = AIModelStatus.READY
            logger.info("FunClip提取器初始化完成")
            return True

        except Exception as e:
            self._status = AIModelStatus.ERROR
            logger.error(f"FunClip提取器初始化失败: {e}")
            return False

    def cleanup(self) -> None:
        """清理资源"""
        logger.info("清理FunClip提取器...")

        if self._asr_engine:
            self._asr_engine.unload()
            self._asr_engine = None

        self._model_manager.unload("funasr")
        self._analyzer = None
        self._transcript_cache.clear()
        self._status = AIModelStatus.UNLOADED

        logger.info("FunClip提取器清理完成")

    def extract_highlights(
        self,
        request: ExtractionRequest
    ) -> List[HighlightResult]:
        """
        提取视频高光

        Args:
            request: 提取请求

        Returns:
            高光结果列表
        """
        if self._status != AIModelStatus.READY:
            if not self.initialize():
                raise ASRProcessingError("FunClip提取器未就绪")

        self._status = AIModelStatus.PROCESSING
        start_time = time.time()

        try:
            # 1. 语音转录
            logger.info(f"开始语音转录: {request.video_path}")

            # 检查缓存
            cache_key = request.video_path
            if cache_key in self._transcript_cache:
                transcript = self._transcript_cache[cache_key]
                logger.info("使用缓存的转录结果")
            else:
                transcript = self._asr_engine.transcribe_from_video(
                    request.video_path,
                    chunk_size=self.config.chunk_length_s,
                    return_words=(self.config.timestamp_granularity == "word")
                )
                self._transcript_cache[cache_key] = transcript

            logger.info(f"转录完成: {len(transcript.text)}字符, "
                        f"{len(transcript.segments)}片段")

            if not transcript.text.strip():
                logger.warning("转录结果为空，无法提取高光")
                return []

            # 2. LLM分析
            logger.info("开始LLM分析...")

            # 准备片段数据
            segments = [
                {
                    "start_time": seg.start_time,
                    "end_time": seg.end_time,
                    "text": seg.text
                }
                for seg in transcript.segments
            ]

            # 构建自定义提示词（如果有查询）
            custom_prompt = None
            if request.query:
                custom_prompt = self._build_custom_prompt(request.query)

            analysis = self._analyzer.analyze(
                transcript.text,
                segments=segments,
                custom_prompt=custom_prompt
            )

            # 3. 转换结果
            highlights = self._convert_analysis_to_highlights(
                analysis,
                transcript.duration
            )

            # 4. 过滤和优化
            highlights = self._filter_highlights(
                highlights,
                request.min_confidence,
                request.min_duration,
                request.max_duration
            )

            # 更新统计
            process_time = time.time() - start_time
            self._stats.total_processed += 1
            self._stats.total_highlights += len(highlights)
            self._stats.avg_process_time = (
                (self._stats.avg_process_time * (self._stats.total_processed - 1) +
                 process_time) / self._stats.total_processed
            )

            self._status = AIModelStatus.READY
            logger.info(f"提取完成: {len(highlights)}个高光, 耗时{process_time:.1f}s")

            return highlights

        except Exception as e:
            self._status = AIModelStatus.ERROR
            logger.error(f"高光提取失败: {e}")
            raise ASRProcessingError(
                f"FunClip处理失败: {e}",
                audio_path=request.video_path,
                language=self.config.asr_language
            )

    def _build_custom_prompt(self, query: str) -> str:
        """构建自定义提示词"""
        return f"""你是一个专业的视频内容分析师。用户想要找到视频中的特定内容。

用户查询: {query}

请分析以下视频转录文本，找出与用户查询相关的精彩片段。

转录文本（带时间戳）:
{{transcript}}

请以JSON格式返回分析结果，包含以下字段：
{{
    "highlights": [
        {{
            "start_time": 开始时间(秒),
            "end_time": 结束时间(秒),
            "description": "片段描述，说明与用户查询的相关性",
            "category": "类别",
            "confidence": 置信度(0-1)
        }}
    ],
    "summary": "与用户查询相关的内容摘要",
    "topics": ["相关主题"],
    "sentiment": "整体情感"
}}

只返回JSON，不要有其他文字。"""

    def _convert_analysis_to_highlights(
        self,
        analysis: AnalysisResult,
        video_duration: float
    ) -> List[HighlightResult]:
        """将分析结果转换为高光"""
        highlights = []

        for h in analysis.highlights:
            # 验证时间范围
            start = max(0, h.start_time)
            end = min(video_duration, h.end_time)

            if start >= end:
                continue

            highlights.append(HighlightResult(
                start_time=start,
                end_time=end,
                confidence=h.confidence,
                label=h.description,
                source=ExtractorType.FUNCLIP,
                metadata={
                    "category": h.category,
                    "keywords": h.keywords,
                    "topics": analysis.topics
                }
            ))

        return highlights

    def _filter_highlights(
        self,
        highlights: List[HighlightResult],
        min_confidence: float,
        min_duration: float,
        max_duration: float
    ) -> List[HighlightResult]:
        """过滤高光结果"""
        filtered = []

        for h in highlights:
            duration = h.end_time - h.start_time

            if h.confidence < min_confidence:
                continue

            if duration < min_duration:
                continue

            if max_duration and duration > max_duration:
                # 分割过长片段
                num_parts = int(duration / max_duration) + 1
                part_duration = duration / num_parts
                for i in range(num_parts):
                    filtered.append(HighlightResult(
                        start_time=h.start_time + i * part_duration,
                        end_time=h.start_time + (i + 1) * part_duration,
                        confidence=h.confidence * 0.9,
                        label=f"{h.label} (part {i+1}/{num_parts})",
                        source=h.source,
                        metadata=h.metadata
                    ))
            else:
                filtered.append(h)

        # 按开始时间排序
        filtered.sort(key=lambda x: x.start_time)

        # 合并重叠片段
        return self._merge_overlapping(filtered)

    def _merge_overlapping(
        self,
        highlights: List[HighlightResult],
        overlap_threshold: float = 0.5
    ) -> List[HighlightResult]:
        """合并重叠的高光片段"""
        if not highlights:
            return []

        merged = [highlights[0]]

        for h in highlights[1:]:
            last = merged[-1]

            # 计算重叠
            overlap_start = max(last.start_time, h.start_time)
            overlap_end = min(last.end_time, h.end_time)
            overlap = max(0, overlap_end - overlap_start)

            shorter_duration = min(
                last.end_time - last.start_time,
                h.end_time - h.start_time
            )

            if shorter_duration > 0 and overlap / shorter_duration > overlap_threshold:
                # 合并
                merged[-1] = HighlightResult(
                    start_time=min(last.start_time, h.start_time),
                    end_time=max(last.end_time, h.end_time),
                    confidence=max(last.confidence, h.confidence),
                    label=last.label if last.confidence >= h.confidence else h.label,
                    source=ExtractorType.FUNCLIP
                )
            else:
                merged.append(h)

        return merged

    def transcribe(self, video_path: str) -> TranscriptionResult:
        """
        单独进行语音转录

        Args:
            video_path: 视频路径

        Returns:
            转录结果
        """
        if not self._asr_engine or not self._asr_engine.is_loaded:
            if not self.initialize():
                raise ASRProcessingError("ASR引擎未初始化")

        return self._asr_engine.transcribe_from_video(
            video_path,
            chunk_size=self.config.chunk_length_s,
            return_words=True
        )

    def get_status(self) -> Dict[str, Any]:
        """获取提取器状态"""
        status = {
            "type": self.extractor_type.value,
            "status": self._status.value,
            "config": {
                "asr_model": self.config.asr_model,
                "asr_language": self.config.asr_language,
                "llm_mode": self.config.llm_mode,
                "llm_model": (self.config.llm_api_model
                              if self.config.llm_mode == "api"
                              else self.config.llm_local_model)
            },
            "stats": {
                "total_processed": self._stats.total_processed,
                "total_highlights": self._stats.total_highlights,
                "avg_process_time": self._stats.avg_process_time
            },
            "cache_size": len(self._transcript_cache)
        }

        if self._asr_engine:
            status["asr"] = self._asr_engine.get_status()

        if self._analyzer:
            status["analyzer"] = self._analyzer.get_status()

        return status
