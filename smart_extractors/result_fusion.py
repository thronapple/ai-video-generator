#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
结果融合器模块
融合多个提取器的结果，生成最终高光列表
"""

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

# 导入基类
from .base import HighlightResult, ExtractorType
from .config import FusionConfig

# 导入日志
try:
    from logger_config import get_logger
    logger = get_logger(__name__)
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


@dataclass
class FusedHighlight:
    """融合后的高光"""
    start_time: float
    end_time: float
    confidence: float
    label: str
    sources: List[ExtractorType]
    source_results: List[HighlightResult] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    @property
    def is_multi_source(self) -> bool:
        return len(self.sources) > 1

    def to_highlight_result(self) -> HighlightResult:
        """转换为HighlightResult"""
        return HighlightResult(
            start_time=self.start_time,
            end_time=self.end_time,
            confidence=self.confidence,
            label=self.label,
            source=ExtractorType.COMBINED if self.is_multi_source else self.sources[0],
            metadata={
                "sources": [s.value for s in self.sources],
                "is_fused": self.is_multi_source,
                **self.metadata
            }
        )


@dataclass
class FusionStats:
    """融合统计"""
    total_input: int = 0
    total_output: int = 0
    merged_count: int = 0
    filtered_count: int = 0
    smolvlm_count: int = 0
    funclip_count: int = 0
    multi_source_count: int = 0


class ResultFusion:
    """
    结果融合器

    融合SmolVLM2和FunClip的结果，支持：
    - 时间重叠检测和合并
    - 置信度加权
    - 去重和过滤
    - 相邻片段合并
    """

    def __init__(self, config: FusionConfig = None):
        """
        初始化融合器

        Args:
            config: 融合配置
        """
        self.config = config or FusionConfig()
        self._stats = FusionStats()

        logger.info(f"ResultFusion初始化: smolvlm_weight={self.config.smolvlm_weight}, "
                    f"funclip_weight={self.config.funclip_weight}")

    @property
    def stats(self) -> FusionStats:
        return self._stats

    def fuse(
        self,
        smolvlm_results: List[HighlightResult] = None,
        funclip_results: List[HighlightResult] = None,
        existing_results: List[HighlightResult] = None,
        video_duration: float = None
    ) -> List[HighlightResult]:
        """
        融合多源结果

        Args:
            smolvlm_results: SmolVLM2结果
            funclip_results: FunClip结果
            existing_results: 现有结果（如scene/keyword提取）
            video_duration: 视频时长

        Returns:
            融合后的高光列表
        """
        smolvlm_results = smolvlm_results or []
        funclip_results = funclip_results or []
        existing_results = existing_results or []

        self._stats = FusionStats()
        self._stats.smolvlm_count = len(smolvlm_results)
        self._stats.funclip_count = len(funclip_results)
        self._stats.total_input = len(smolvlm_results) + len(funclip_results) + len(existing_results)

        logger.info(f"开始融合: SmolVLM2={len(smolvlm_results)}, "
                    f"FunClip={len(funclip_results)}, 现有={len(existing_results)}")

        if not self.config.enabled:
            # 融合禁用，直接合并返回
            all_results = smolvlm_results + funclip_results + existing_results
            all_results.sort(key=lambda x: x.start_time)
            return all_results

        # 1. 应用权重
        weighted_smolvlm = self._apply_weight(smolvlm_results, self.config.smolvlm_weight)
        weighted_funclip = self._apply_weight(funclip_results, self.config.funclip_weight)

        # 2. 合并所有结果
        all_results = weighted_smolvlm + weighted_funclip + existing_results

        # 3. 按时间排序
        all_results.sort(key=lambda x: x.start_time)

        # 4. 检测重叠并融合
        fused = self._fuse_overlapping(all_results)

        # 5. 合并相邻片段
        if self.config.merge_adjacent:
            fused = self._merge_adjacent(fused)

        # 6. 过滤低置信度
        filtered = [f for f in fused if f.confidence >= self.config.min_confidence]
        self._stats.filtered_count = len(fused) - len(filtered)

        # 7. 转换为HighlightResult
        final_results = [f.to_highlight_result() for f in filtered]

        self._stats.total_output = len(final_results)
        self._stats.multi_source_count = sum(1 for f in filtered if f.is_multi_source)

        logger.info(f"融合完成: 输入{self._stats.total_input}, "
                    f"输出{self._stats.total_output}, "
                    f"合并{self._stats.merged_count}, "
                    f"多源{self._stats.multi_source_count}")

        return final_results

    def _apply_weight(
        self,
        results: List[HighlightResult],
        weight: float
    ) -> List[HighlightResult]:
        """应用权重到置信度"""
        weighted = []
        for r in results:
            weighted.append(HighlightResult(
                start_time=r.start_time,
                end_time=r.end_time,
                confidence=r.confidence * weight,
                label=r.label,
                source=r.source,
                metadata=r.metadata
            ))
        return weighted

    def _fuse_overlapping(
        self,
        results: List[HighlightResult]
    ) -> List[FusedHighlight]:
        """融合重叠的结果"""
        if not results:
            return []

        fused = []
        used = set()

        for i, r1 in enumerate(results):
            if i in used:
                continue

            # 找所有与r1重叠的结果
            overlapping = [r1]
            overlapping_indices = [i]

            for j, r2 in enumerate(results[i+1:], start=i+1):
                if j in used:
                    continue

                overlap = self._calculate_overlap(r1, r2)
                if overlap >= self.config.overlap_threshold:
                    overlapping.append(r2)
                    overlapping_indices.append(j)

            # 标记已使用
            for idx in overlapping_indices:
                used.add(idx)

            # 融合重叠的结果
            fused_highlight = self._merge_highlights(overlapping)
            fused.append(fused_highlight)

            if len(overlapping) > 1:
                self._stats.merged_count += len(overlapping) - 1

        return fused

    def _calculate_overlap(
        self,
        h1: HighlightResult,
        h2: HighlightResult
    ) -> float:
        """计算两个高光的重叠度"""
        overlap_start = max(h1.start_time, h2.start_time)
        overlap_end = min(h1.end_time, h2.end_time)
        overlap = max(0, overlap_end - overlap_start)

        # 使用较短片段的时长作为分母
        shorter_duration = min(
            h1.end_time - h1.start_time,
            h2.end_time - h2.start_time
        )

        if shorter_duration <= 0:
            return 0

        return overlap / shorter_duration

    def _merge_highlights(
        self,
        highlights: List[HighlightResult]
    ) -> FusedHighlight:
        """合并多个高光为一个"""
        if len(highlights) == 1:
            h = highlights[0]
            return FusedHighlight(
                start_time=h.start_time,
                end_time=h.end_time,
                confidence=h.confidence,
                label=h.label,
                sources=[h.source],
                source_results=highlights
            )

        # 计算时间范围
        start_time = min(h.start_time for h in highlights)
        end_time = max(h.end_time for h in highlights)

        # 计算融合置信度（取最高）
        confidence = max(h.confidence for h in highlights)

        # 收集来源
        sources = list(set(h.source for h in highlights))

        # 选择最佳标签（置信度最高的）
        best = max(highlights, key=lambda h: h.confidence)
        label = best.label

        # 如果多源，标注
        if len(sources) > 1:
            label = f"[多源验证] {label}"

        return FusedHighlight(
            start_time=start_time,
            end_time=end_time,
            confidence=confidence,
            label=label,
            sources=sources,
            source_results=highlights,
            metadata={
                "merge_count": len(highlights),
                "source_labels": [h.label for h in highlights]
            }
        )

    def _merge_adjacent(
        self,
        fused: List[FusedHighlight]
    ) -> List[FusedHighlight]:
        """合并相邻片段"""
        if not fused or len(fused) < 2:
            return fused

        merged = [fused[0]]

        for current in fused[1:]:
            last = merged[-1]

            # 检查是否相邻
            gap = current.start_time - last.end_time

            if gap <= self.config.adjacent_threshold_s:
                # 合并
                merged[-1] = FusedHighlight(
                    start_time=last.start_time,
                    end_time=current.end_time,
                    confidence=max(last.confidence, current.confidence),
                    label=last.label if last.confidence >= current.confidence else current.label,
                    sources=list(set(last.sources + current.sources)),
                    source_results=last.source_results + current.source_results,
                    metadata={
                        "merged_adjacent": True,
                        "gap": gap
                    }
                )
                self._stats.merged_count += 1
            else:
                merged.append(current)

        return merged

    def analyze_sources(
        self,
        results: List[HighlightResult]
    ) -> Dict[str, Any]:
        """分析结果来源分布"""
        source_counts = defaultdict(int)
        source_durations = defaultdict(float)

        for r in results:
            source = r.source.value if hasattr(r.source, 'value') else str(r.source)
            source_counts[source] += 1
            source_durations[source] += r.end_time - r.start_time

        total = len(results)
        total_duration = sum(source_durations.values())

        return {
            "total_count": total,
            "total_duration": total_duration,
            "by_source": {
                source: {
                    "count": count,
                    "percentage": count / total * 100 if total > 0 else 0,
                    "duration": source_durations[source],
                    "duration_percentage": source_durations[source] / total_duration * 100 if total_duration > 0 else 0
                }
                for source, count in source_counts.items()
            }
        }

    def get_status(self) -> Dict[str, Any]:
        """获取融合器状态"""
        return {
            "enabled": self.config.enabled,
            "config": {
                "smolvlm_weight": self.config.smolvlm_weight,
                "funclip_weight": self.config.funclip_weight,
                "overlap_threshold": self.config.overlap_threshold,
                "min_confidence": self.config.min_confidence,
                "merge_adjacent": self.config.merge_adjacent,
                "adjacent_threshold_s": self.config.adjacent_threshold_s
            },
            "stats": {
                "total_input": self._stats.total_input,
                "total_output": self._stats.total_output,
                "merged_count": self._stats.merged_count,
                "filtered_count": self._stats.filtered_count,
                "multi_source_count": self._stats.multi_source_count
            }
        }
