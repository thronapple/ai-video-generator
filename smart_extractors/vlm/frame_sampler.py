#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
智能帧采样器模块
从视频中提取代表性帧用于VLM分析
"""

import os
import time
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
import numpy as np

# 尝试导入OpenCV
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# 导入项目日志
try:
    from logger_config import get_logger
    logger = get_logger(__name__)
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


class SamplingStrategy(Enum):
    """采样策略"""
    UNIFORM = "uniform"           # 均匀采样
    KEYFRAME = "keyframe"         # 关键帧采样
    SCENE_CHANGE = "scene_change" # 场景变化采样
    ADAPTIVE = "adaptive"         # 自适应采样
    HYBRID = "hybrid"             # 混合策略


@dataclass
class SampledFrame:
    """采样帧信息"""
    index: int                    # 帧索引
    timestamp: float              # 时间戳(秒)
    image: np.ndarray             # 图像数据 (H, W, C) BGR格式
    is_keyframe: bool = False     # 是否关键帧
    scene_score: float = 0.0      # 场景变化分数
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def image_rgb(self) -> np.ndarray:
        """获取RGB格式图像"""
        return cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)


@dataclass
class SamplingResult:
    """采样结果"""
    frames: List[SampledFrame]
    video_duration: float
    video_fps: float
    total_frames: int
    strategy_used: SamplingStrategy
    sampling_time: float


class FrameSampler:
    """
    智能帧采样器

    支持多种采样策略，针对VLM输入优化
    """

    # 默认配置
    DEFAULT_MAX_FRAMES = 16
    DEFAULT_MIN_INTERVAL = 0.5  # 最小采样间隔(秒)
    SCENE_THRESHOLD = 30.0      # 场景变化阈值

    def __init__(
        self,
        max_frames: int = DEFAULT_MAX_FRAMES,
        min_interval: float = DEFAULT_MIN_INTERVAL,
        target_size: Tuple[int, int] = None,
        strategy: SamplingStrategy = SamplingStrategy.ADAPTIVE
    ):
        """
        初始化帧采样器

        Args:
            max_frames: 最大采样帧数
            min_interval: 最小采样间隔(秒)
            target_size: 目标尺寸 (width, height)，None则保持原尺寸
            strategy: 默认采样策略
        """
        if not CV2_AVAILABLE:
            raise ImportError("OpenCV (cv2) 未安装，无法使用帧采样器")

        self.max_frames = max_frames
        self.min_interval = min_interval
        self.target_size = target_size
        self.default_strategy = strategy

        logger.info(f"FrameSampler初始化: max_frames={max_frames}, "
                    f"min_interval={min_interval}s, strategy={strategy.value}")

    def sample(
        self,
        video_path: str,
        strategy: SamplingStrategy = None,
        start_time: float = 0,
        end_time: float = None,
        max_frames: int = None
    ) -> SamplingResult:
        """
        从视频采样帧

        Args:
            video_path: 视频文件路径
            strategy: 采样策略，None则使用默认策略
            start_time: 开始时间(秒)
            end_time: 结束时间(秒)，None则到视频结尾
            max_frames: 最大帧数，None则使用默认值

        Returns:
            采样结果
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        strategy = strategy or self.default_strategy
        max_frames = max_frames or self.max_frames

        start = time.time()

        # 打开视频
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")

        try:
            # 获取视频信息
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0

            # 调整时间范围
            start_time = max(0, start_time)
            end_time = min(duration, end_time) if end_time else duration

            logger.debug(f"视频信息: {duration:.1f}s, {fps:.1f}fps, {total_frames}帧")
            logger.debug(f"采样范围: {start_time:.1f}s - {end_time:.1f}s")

            # 根据策略采样
            if strategy == SamplingStrategy.UNIFORM:
                frames = self._sample_uniform(cap, fps, start_time, end_time, max_frames)
            elif strategy == SamplingStrategy.KEYFRAME:
                frames = self._sample_keyframes(cap, fps, start_time, end_time, max_frames)
            elif strategy == SamplingStrategy.SCENE_CHANGE:
                frames = self._sample_scene_change(cap, fps, start_time, end_time, max_frames)
            elif strategy == SamplingStrategy.ADAPTIVE:
                frames = self._sample_adaptive(cap, fps, start_time, end_time, max_frames, duration)
            else:  # HYBRID
                frames = self._sample_hybrid(cap, fps, start_time, end_time, max_frames)

            sampling_time = time.time() - start

            logger.info(f"采样完成: {len(frames)}帧, 耗时{sampling_time:.2f}s")

            return SamplingResult(
                frames=frames,
                video_duration=duration,
                video_fps=fps,
                total_frames=total_frames,
                strategy_used=strategy,
                sampling_time=sampling_time
            )

        finally:
            cap.release()

    def _sample_uniform(
        self,
        cap: cv2.VideoCapture,
        fps: float,
        start_time: float,
        end_time: float,
        max_frames: int
    ) -> List[SampledFrame]:
        """均匀采样"""
        duration = end_time - start_time
        interval = max(duration / max_frames, self.min_interval)
        actual_frames = min(max_frames, int(duration / interval))

        frames = []
        for i in range(actual_frames):
            timestamp = start_time + i * interval
            frame = self._read_frame_at(cap, fps, timestamp)
            if frame is not None:
                frames.append(frame)

        return frames

    def _sample_keyframes(
        self,
        cap: cv2.VideoCapture,
        fps: float,
        start_time: float,
        end_time: float,
        max_frames: int
    ) -> List[SampledFrame]:
        """关键帧采样 - 基于I帧"""
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frames = []
        last_timestamp = -self.min_interval

        while cap.get(cv2.CAP_PROP_POS_FRAMES) < end_frame and len(frames) < max_frames:
            ret, image = cap.read()
            if not ret:
                break

            current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            timestamp = current_frame / fps

            # 检查是否是I帧（通过帧类型，某些编解码器可能不支持）
            # 简化处理：每隔一定帧数采样
            if timestamp - last_timestamp >= self.min_interval:
                if self.target_size:
                    image = cv2.resize(image, self.target_size)

                frames.append(SampledFrame(
                    index=current_frame,
                    timestamp=timestamp,
                    image=image,
                    is_keyframe=True
                ))
                last_timestamp = timestamp

        return frames

    def _sample_scene_change(
        self,
        cap: cv2.VideoCapture,
        fps: float,
        start_time: float,
        end_time: float,
        max_frames: int
    ) -> List[SampledFrame]:
        """场景变化采样"""
        start_frame = int(start_time * fps)
        end_frame = int(end_time * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frames = []
        prev_hist = None
        last_timestamp = -self.min_interval

        while cap.get(cv2.CAP_PROP_POS_FRAMES) < end_frame and len(frames) < max_frames * 2:
            ret, image = cap.read()
            if not ret:
                break

            current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            timestamp = current_frame / fps

            # 计算直方图
            hist = self._compute_histogram(image)

            if prev_hist is not None:
                # 计算直方图差异
                diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CHISQR)

                if diff > self.SCENE_THRESHOLD and timestamp - last_timestamp >= self.min_interval:
                    if self.target_size:
                        image = cv2.resize(image, self.target_size)

                    frames.append(SampledFrame(
                        index=current_frame,
                        timestamp=timestamp,
                        image=image,
                        scene_score=diff
                    ))
                    last_timestamp = timestamp

            prev_hist = hist

            # 跳帧加速
            skip = int(fps * 0.1)  # 每0.1秒检查一次
            cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame + max(1, skip))

        # 按场景变化分数排序，取top N
        frames.sort(key=lambda x: x.scene_score, reverse=True)
        return frames[:max_frames]

    def _sample_adaptive(
        self,
        cap: cv2.VideoCapture,
        fps: float,
        start_time: float,
        end_time: float,
        max_frames: int,
        total_duration: float
    ) -> List[SampledFrame]:
        """
        自适应采样

        根据视频长度和内容自动选择策略
        """
        duration = end_time - start_time

        if duration < 30:
            # 短视频：密集均匀采样
            return self._sample_uniform(cap, fps, start_time, end_time, max_frames)
        elif duration < 300:
            # 中等视频：混合策略
            return self._sample_hybrid(cap, fps, start_time, end_time, max_frames)
        else:
            # 长视频：场景变化为主
            scene_frames = self._sample_scene_change(
                cap, fps, start_time, end_time, max_frames // 2
            )

            # 补充均匀采样
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            uniform_frames = self._sample_uniform(
                cap, fps, start_time, end_time, max_frames // 2
            )

            # 合并并去重
            all_frames = scene_frames + uniform_frames
            return self._deduplicate_frames(all_frames, max_frames)

    def _sample_hybrid(
        self,
        cap: cv2.VideoCapture,
        fps: float,
        start_time: float,
        end_time: float,
        max_frames: int
    ) -> List[SampledFrame]:
        """混合采样：均匀 + 场景变化"""
        # 首尾各保留一帧
        frames = []

        # 第一帧
        first_frame = self._read_frame_at(cap, fps, start_time)
        if first_frame:
            frames.append(first_frame)

        # 最后一帧
        last_frame = self._read_frame_at(cap, fps, end_time - 0.1)
        if last_frame:
            frames.append(last_frame)

        # 中间使用场景变化采样
        remaining = max_frames - len(frames)
        if remaining > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_time * fps))
            scene_frames = self._sample_scene_change(
                cap, fps, start_time, end_time, remaining
            )
            frames.extend(scene_frames)

        # 按时间排序
        frames.sort(key=lambda x: x.timestamp)

        return self._deduplicate_frames(frames, max_frames)

    def _read_frame_at(
        self,
        cap: cv2.VideoCapture,
        fps: float,
        timestamp: float
    ) -> Optional[SampledFrame]:
        """读取指定时间戳的帧"""
        frame_idx = int(timestamp * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

        ret, image = cap.read()
        if not ret:
            return None

        if self.target_size:
            image = cv2.resize(image, self.target_size)

        return SampledFrame(
            index=frame_idx,
            timestamp=timestamp,
            image=image
        )

    def _compute_histogram(self, image: np.ndarray) -> np.ndarray:
        """计算图像直方图"""
        # 转换为HSV
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        # 计算H和S通道的直方图
        hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        return hist.flatten()

    def _deduplicate_frames(
        self,
        frames: List[SampledFrame],
        max_frames: int
    ) -> List[SampledFrame]:
        """去除重复帧"""
        if not frames:
            return []

        # 按时间排序
        frames.sort(key=lambda x: x.timestamp)

        # 去除时间太近的帧
        deduplicated = [frames[0]]
        for frame in frames[1:]:
            if frame.timestamp - deduplicated[-1].timestamp >= self.min_interval:
                deduplicated.append(frame)

        # 如果仍然太多，均匀抽取
        if len(deduplicated) > max_frames:
            indices = np.linspace(0, len(deduplicated) - 1, max_frames, dtype=int)
            deduplicated = [deduplicated[i] for i in indices]

        return deduplicated

    def get_video_info(self, video_path: str) -> Dict[str, Any]:
        """获取视频基本信息"""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频: {video_path}")

        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = total_frames / fps if fps > 0 else 0

            return {
                'fps': fps,
                'total_frames': total_frames,
                'width': width,
                'height': height,
                'duration': duration,
                'duration_str': f"{int(duration // 60)}:{int(duration % 60):02d}"
            }
        finally:
            cap.release()
