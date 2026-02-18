#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
SmolVLM2提取器模块
基于SmolVLM2视觉语言模型的视频高光提取
"""

import re
import time
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

# 导入基类
from .base import (
    AIClipExtractor,
    HighlightResult,
    ExtractionRequest,
    ExtractorStats,
    ExtractorType,
    AIModelStatus,
)

# 导入VLM组件
from .vlm.frame_sampler import FrameSampler, SamplingStrategy, SampledFrame
from .vlm.smolvlm_engine import SmolVLM2Engine, QuantizationMode, GenerationConfig

# 导入模型管理
from .models import get_model_manager, get_vram_allocator
from .models.model_manager import ModelConfig, ModelState

# 导入配置
from .config import SmolVLM2Config

# 导入异常
try:
    from exceptions import VLMProcessingError, VRAMAllocationError
except ImportError:
    class VLMProcessingError(Exception):
        pass
    class VRAMAllocationError(Exception):
        pass

# 导入日志
try:
    from logger_config import get_logger
    logger = get_logger(__name__)
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


@dataclass
class ParsedHighlight:
    """解析的高光片段"""
    start_time: float
    end_time: float
    description: str
    confidence: float = 0.8


class SmolVLM2Extractor(AIClipExtractor):
    """
    SmolVLM2视频高光提取器

    使用SmolVLM2视觉语言模型分析视频帧，
    识别精彩时刻和关键场景
    """

    # 显存需求
    VRAM_REQUIREMENTS = {
        'fp32': 6144,
        'fp16': 4096,
        'int8': 2560,
        'int4': 1536
    }

    # 默认查询模板
    DEFAULT_QUERIES = [
        "找出视频中的精彩时刻和关键场景",
        "识别视频中的重要转折点和高潮",
        "检测视频中值得关注的亮点"
    ]

    def __init__(self, config: SmolVLM2Config = None):
        """
        初始化SmolVLM2提取器

        Args:
            config: SmolVLM2配置
        """
        super().__init__()

        self.config = config or SmolVLM2Config()
        self._status = AIModelStatus.UNLOADED
        self._stats = ExtractorStats()

        # 组件
        self._engine: Optional[SmolVLM2Engine] = None
        self._sampler: Optional[FrameSampler] = None

        # 模型管理
        self._model_manager = get_model_manager()
        self._vram_allocator = get_vram_allocator()

        logger.info(f"SmolVLM2Extractor初始化: model={self.config.model_id}, "
                    f"quant={self.config.quantization}")

    @property
    def extractor_type(self) -> ExtractorType:
        return ExtractorType.SMOLVLM

    @property
    def status(self) -> AIModelStatus:
        return self._status

    @property
    def stats(self) -> ExtractorStats:
        return self._stats

    @property
    def vram_requirement_mb(self) -> int:
        """显存需求"""
        return self.VRAM_REQUIREMENTS.get(self.config.quantization, 4096)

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
            logger.info("初始化SmolVLM2提取器...")

            # 创建帧采样器
            self._sampler = FrameSampler(
                max_frames=self.config.max_frames,
                min_interval=self.config.frame_interval,
                strategy=SamplingStrategy.ADAPTIVE
            )

            # 解析量化模式
            quant_map = {
                'none': QuantizationMode.NONE,
                'fp16': QuantizationMode.FP16,
                'int8': QuantizationMode.INT8,
                'int4': QuantizationMode.INT4,
                'auto': QuantizationMode.AUTO
            }
            quant_mode = quant_map.get(self.config.quantization, QuantizationMode.FP16)

            # 创建VLM引擎
            self._engine = SmolVLM2Engine(
                model_id=self.config.model_id,
                quantization=quant_mode,
                device=self.config.device,
                enable_flash_attention=self.config.enable_flash_attention
            )

            # 注册到模型管理器
            model_config = ModelConfig(
                name="smolvlm2",
                vram_mb=self.vram_requirement_mb,
                loader=self._engine.load,
                unloader=lambda _: self._engine.unload(),
                priority=10
            )
            self._model_manager.register(model_config)

            # 加载模型
            result = self._model_manager.load("smolvlm2")
            if result is None:
                # 尝试直接加载（可能没有GPU）
                if not self._engine.load():
                    raise VRAMAllocationError(
                        "无法加载SmolVLM2模型",
                        required_mb=self.vram_requirement_mb
                    )

            self._status = AIModelStatus.READY
            logger.info("SmolVLM2提取器初始化完成")
            return True

        except Exception as e:
            self._status = AIModelStatus.ERROR
            logger.error(f"SmolVLM2提取器初始化失败: {e}")
            return False

    def cleanup(self) -> None:
        """清理资源"""
        logger.info("清理SmolVLM2提取器...")

        if self._engine:
            self._engine.unload()
            self._engine = None

        self._model_manager.unload("smolvlm2")
        self._sampler = None
        self._status = AIModelStatus.UNLOADED

        logger.info("SmolVLM2提取器清理完成")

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
                raise VLMProcessingError("SmolVLM2提取器未就绪")

        self._status = AIModelStatus.PROCESSING
        start_time = time.time()

        try:
            # 1. 采样视频帧
            logger.info(f"采样视频帧: {request.video_path}")
            sampling_result = self._sampler.sample(
                request.video_path,
                max_frames=self.config.max_frames
            )

            if not sampling_result.frames:
                logger.warning("未采样到任何帧")
                return []

            logger.info(f"采样完成: {len(sampling_result.frames)}帧, "
                        f"视频时长{sampling_result.video_duration:.1f}s")

            # 2. 准备帧数据
            frames = [f.image for f in sampling_result.frames]
            timestamps = [f.timestamp for f in sampling_result.frames]

            # 3. 构建查询
            query = request.query or self.config.default_queries[0]

            # 4. VLM分析
            logger.info(f"VLM分析: {query}")
            gen_config = GenerationConfig(
                max_new_tokens=1024,
                temperature=0.3,  # 低温度获取更确定的结果
                do_sample=False
            )

            response = self._engine.analyze_video_frames(
                frames=frames,
                query=query,
                timestamps=timestamps,
                config=gen_config
            )

            logger.debug(f"VLM响应: {response.text[:200]}...")

            # 5. 解析结果
            highlights = self._parse_response(
                response.text,
                sampling_result.video_duration,
                timestamps
            )

            # 6. 过滤和排序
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
            raise VLMProcessingError(
                f"SmolVLM2处理失败: {e}",
                video_path=request.video_path,
                query=request.query
            )

    def _parse_response(
        self,
        response_text: str,
        video_duration: float,
        timestamps: List[float]
    ) -> List[HighlightResult]:
        """
        解析VLM响应

        Args:
            response_text: VLM响应文本
            video_duration: 视频时长
            timestamps: 采样时间戳

        Returns:
            高光结果列表
        """
        highlights = []

        # 尝试多种解析模式
        # 模式1: [开始时间-结束时间]: 描述
        pattern1 = r'\[(\d+\.?\d*)\s*[s秒]?\s*[-~到至]\s*(\d+\.?\d*)\s*[s秒]?\]:\s*(.+?)(?=\n\[|\n*$)'
        matches = re.findall(pattern1, response_text, re.DOTALL)

        for match in matches:
            try:
                start = float(match[0])
                end = float(match[1])
                desc = match[2].strip()

                if 0 <= start < end <= video_duration:
                    highlights.append(HighlightResult(
                        start_time=start,
                        end_time=end,
                        confidence=0.8,
                        label=desc[:100],
                        source=ExtractorType.SMOLVLM
                    ))
            except (ValueError, IndexError):
                continue

        # 模式2: 帧N (@时间s): 描述
        if not highlights:
            pattern2 = r'帧(\d+)\s*\(@?(\d+\.?\d*)s?\):\s*(.+?)(?=\n帧|\n*$)'
            matches = re.findall(pattern2, response_text, re.DOTALL)

            for match in matches:
                try:
                    frame_idx = int(match[0]) - 1
                    timestamp = float(match[1])
                    desc = match[2].strip()

                    # 扩展为时间段
                    start = max(0, timestamp - 2)
                    end = min(video_duration, timestamp + 3)

                    highlights.append(HighlightResult(
                        start_time=start,
                        end_time=end,
                        confidence=0.75,
                        label=desc[:100],
                        source=ExtractorType.SMOLVLM
                    ))
                except (ValueError, IndexError):
                    continue

        # 模式3: 时间戳范围 (如 "从10秒到20秒")
        if not highlights:
            pattern3 = r'从?(\d+\.?\d*)\s*[s秒]?\s*[到至]\s*(\d+\.?\d*)\s*[s秒]?[,，:]?\s*(.+?)(?=从?\d+\.?\d*\s*[s秒]?\s*[到至]|\n*$)'
            matches = re.findall(pattern3, response_text, re.DOTALL)

            for match in matches:
                try:
                    start = float(match[0])
                    end = float(match[1])
                    desc = match[2].strip()

                    if 0 <= start < end <= video_duration:
                        highlights.append(HighlightResult(
                            start_time=start,
                            end_time=end,
                            confidence=0.7,
                            label=desc[:100],
                            source=ExtractorType.SMOLVLM
                        ))
                except (ValueError, IndexError):
                    continue

        # 如果都没解析出来，基于采样帧生成默认结果
        if not highlights and timestamps:
            logger.warning("无法解析VLM响应，使用采样帧时间戳")
            # 将采样帧分组为片段
            segments = self._cluster_timestamps(timestamps, video_duration)
            for start, end in segments[:5]:  # 最多5个片段
                highlights.append(HighlightResult(
                    start_time=start,
                    end_time=end,
                    confidence=0.5,
                    label="检测到的潜在精彩片段",
                    source=ExtractorType.SMOLVLM
                ))

        return highlights

    def _cluster_timestamps(
        self,
        timestamps: List[float],
        video_duration: float
    ) -> List[tuple]:
        """将时间戳聚类为片段"""
        if not timestamps:
            return []

        segments = []
        sorted_ts = sorted(timestamps)

        current_start = sorted_ts[0]
        current_end = sorted_ts[0]

        for ts in sorted_ts[1:]:
            if ts - current_end <= 3.0:  # 3秒内的帧合并
                current_end = ts
            else:
                # 扩展片段
                start = max(0, current_start - 1)
                end = min(video_duration, current_end + 2)
                if end - start >= 2:
                    segments.append((start, end))
                current_start = ts
                current_end = ts

        # 最后一个片段
        start = max(0, current_start - 1)
        end = min(video_duration, current_end + 2)
        if end - start >= 2:
            segments.append((start, end))

        return segments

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

            # 置信度过滤
            if h.confidence < min_confidence:
                continue

            # 时长过滤
            if duration < min_duration:
                continue
            if max_duration and duration > max_duration:
                # 分割过长的片段
                num_parts = int(duration / max_duration) + 1
                part_duration = duration / num_parts
                for i in range(num_parts):
                    filtered.append(HighlightResult(
                        start_time=h.start_time + i * part_duration,
                        end_time=h.start_time + (i + 1) * part_duration,
                        confidence=h.confidence * 0.9,  # 略微降低置信度
                        label=f"{h.label} (part {i+1}/{num_parts})",
                        source=h.source
                    ))
            else:
                filtered.append(h)

        # 按开始时间排序
        filtered.sort(key=lambda x: x.start_time)

        return filtered

    def get_status(self) -> Dict[str, Any]:
        """获取提取器状态"""
        status = {
            "type": self.extractor_type.value,
            "status": self._status.value,
            "config": {
                "model_id": self.config.model_id,
                "quantization": self.config.quantization,
                "max_frames": self.config.max_frames,
                "device": self.config.device
            },
            "stats": {
                "total_processed": self._stats.total_processed,
                "total_highlights": self._stats.total_highlights,
                "avg_process_time": self._stats.avg_process_time
            }
        }

        if self._engine:
            status["engine"] = self._engine.get_status()

        return status
