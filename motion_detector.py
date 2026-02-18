#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
运动检测模块 - Phase 2 动态内容分析
基于OpenCV实现的高效运动检测系统
"""

import cv2
import numpy as np
import os
import time
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum
import json
from logger_config import get_logger
from functools import lru_cache
import threading
from concurrent.futures import ThreadPoolExecutor
import psutil

logger = get_logger(__name__)


class ContentType(Enum):
    """内容类型枚举"""
    STATIC = "static"      # 静态内容 (PPT, 图片等)
    DYNAMIC = "dynamic"    # 动态内容 (游戏, 动画等)  
    MIXED = "mixed"        # 混合内容


class MotionType(Enum):
    """运动类型枚举"""
    NO_MOTION = "no_motion"          # 无运动
    SLOW_MOTION = "slow_motion"      # 缓慢运动
    MODERATE_MOTION = "moderate_motion"  # 中等运动
    FAST_MOTION = "fast_motion"      # 快速运动
    RAPID_MOTION = "rapid_motion"    # 剧烈运动


@dataclass
class MotionFrame:
    """运动帧数据类"""
    frame_id: int
    timestamp: float
    motion_score: float
    motion_type: MotionType
    motion_vectors: Optional[np.ndarray] = None
    motion_areas: List[Tuple[int, int, int, int]] = None  # (x, y, w, h)
    
    def __post_init__(self):
        if self.motion_areas is None:
            self.motion_areas = []


@dataclass
class MotionDetectionConfig:
    """运动检测配置"""
    sensitivity: float = 0.3                    # 检测敏感度
    min_area: int = 500                         # 最小运动区域面积
    history: int = 500                          # 背景模型历史帧数
    learning_rate: float = -1                   # 学习率 (-1为自适应)
    noise_threshold: float = 16                 # 噪声阈值
    detect_shadows: bool = False                # 是否检测阴影
    erosion_iterations: int = 2                 # 腐蚀迭代次数
    dilation_iterations: int = 2                # 膨胀迭代次数
    blur_kernel_size: int = 5                   # 模糊核大小
    downsample_factor: float = 0.5              # 下采样因子 (性能优化)
    enable_optical_flow: bool = True            # 启用光流检测
    cache_enabled: bool = True                  # 启用缓存
    
    
class OpticalFlowDetector:
    """光流检测器"""
    
    def __init__(self, config: MotionDetectionConfig):
        self.config = config
        self.prev_gray = None
        
        # Lucas-Kanade光流参数
        self.lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
        )
        
        # Shi-Tomasi角点检测参数
        self.feature_params = dict(
            maxCorners=100,
            qualityLevel=0.3,
            minDistance=7,
            blockSize=7
        )
    
    def detect_optical_flow(self, frame: np.ndarray) -> Dict[str, Any]:
        """使用光流法检测运动"""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            if self.prev_gray is None:
                self.prev_gray = gray
                return {'motion_vectors': np.array([]), 'flow_magnitude': 0.0}
            
            # 检测前一帧的角点
            p0 = cv2.goodFeaturesToTrack(self.prev_gray, mask=None, **self.feature_params)
            
            if p0 is None or len(p0) == 0:
                self.prev_gray = gray
                return {'motion_vectors': np.array([]), 'flow_magnitude': 0.0}
            
            # 计算光流
            p1, st, err = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, p0, None, **self.lk_params
            )
            
            # 选择好的点
            if p1 is not None and st is not None:
                good_new = p1[st == 1]
                good_old = p0[st == 1]
                
                # 计算运动向量
                motion_vectors = good_new - good_old
                
                # 计算运动幅度
                magnitudes = np.sqrt(motion_vectors[:, 0]**2 + motion_vectors[:, 1]**2)
                avg_magnitude = np.mean(magnitudes) if len(magnitudes) > 0 else 0.0
                
                self.prev_gray = gray
                
                return {
                    'motion_vectors': motion_vectors,
                    'flow_magnitude': avg_magnitude,
                    'num_features': len(good_new)
                }
            
            self.prev_gray = gray
            return {'motion_vectors': np.array([]), 'flow_magnitude': 0.0}
            
        except Exception as e:
            logger.error(f"光流检测失败: {e}")
            return {'motion_vectors': np.array([]), 'flow_magnitude': 0.0}


class BackgroundSubtractor:
    """背景减除器"""
    
    def __init__(self, config: MotionDetectionConfig):
        self.config = config
        
        # 创建背景减除器
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=config.history,
            varThreshold=config.noise_threshold,
            detectShadows=config.detect_shadows
        )
        
        # 形态学操作核
        self.erosion_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (3, 3)
        )
        self.dilation_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (5, 5)
        )
    
    def detect_foreground(self, frame: np.ndarray) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
        """检测前景运动区域"""
        try:
            # 预处理：下采样以提升性能
            if self.config.downsample_factor < 1.0:
                h, w = frame.shape[:2]
                new_h, new_w = int(h * self.config.downsample_factor), int(w * self.config.downsample_factor)
                frame = cv2.resize(frame, (new_w, new_h))
            
            # 高斯模糊降噪
            if self.config.blur_kernel_size > 0:
                frame = cv2.GaussianBlur(frame, (self.config.blur_kernel_size, self.config.blur_kernel_size), 0)
            
            # 背景减除
            fg_mask = self.bg_subtractor.apply(frame)
            
            # 形态学操作去除噪声
            if self.config.erosion_iterations > 0:
                fg_mask = cv2.erode(fg_mask, self.erosion_kernel, 
                                  iterations=self.config.erosion_iterations)
            
            if self.config.dilation_iterations > 0:
                fg_mask = cv2.dilate(fg_mask, self.dilation_kernel, 
                                   iterations=self.config.dilation_iterations)
            
            # 查找轮廓
            contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 过滤小区域
            motion_areas = []
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > self.config.min_area:
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # 如果使用了下采样，需要调整坐标
                    if self.config.downsample_factor < 1.0:
                        scale = 1.0 / self.config.downsample_factor
                        x, y, w, h = int(x * scale), int(y * scale), int(w * scale), int(h * scale)
                    
                    motion_areas.append((x, y, w, h))
            
            return fg_mask, motion_areas
            
        except Exception as e:
            logger.error(f"前景检测失败: {e}")
            return np.zeros_like(frame[:,:,0]), []


class AdvancedMotionDetector:
    """高级运动检测器 - 集成多种检测方法"""
    
    def __init__(self, config: MotionDetectionConfig = None):
        self.config = config or MotionDetectionConfig()
        
        # 初始化检测器组件
        self.bg_subtractor = BackgroundSubtractor(self.config)
        self.optical_flow = OpticalFlowDetector(self.config) if self.config.enable_optical_flow else None
        
        # 性能监控
        self.processing_times = []
        self.frame_cache = {}
        
        # 统计信息
        self.total_frames_processed = 0
        self.motion_frames_detected = 0
        
        logger.info(f"高级运动检测器初始化完成")
        logger.info(f"配置: 敏感度={self.config.sensitivity}, 光流={self.config.enable_optical_flow}")
    
    def detect_motion_in_frame(self, frame: np.ndarray, frame_id: int = 0, 
                             timestamp: float = 0.0) -> MotionFrame:
        """检测单帧中的运动"""
        start_time = time.time()
        
        try:
            # 背景减除检测
            fg_mask, motion_areas = self.bg_subtractor.detect_foreground(frame)
            
            # 计算运动强度
            motion_ratio = np.count_nonzero(fg_mask) / fg_mask.size
            motion_score = motion_ratio
            
            # 光流检测（可选）
            motion_vectors = None
            if self.optical_flow:
                flow_data = self.optical_flow.detect_optical_flow(frame)
                motion_vectors = flow_data['motion_vectors']
                # 结合光流信息
                if flow_data['flow_magnitude'] > 0:
                    motion_score = (motion_score + flow_data['flow_magnitude'] / 20.0) / 2.0
            
            # 归一化运动评分
            motion_score = min(motion_score, 1.0)
            
            # 分类运动类型
            motion_type = self._classify_motion_type(motion_score, len(motion_areas))
            
            # 更新统计
            self.total_frames_processed += 1
            if motion_score > self.config.sensitivity:
                self.motion_frames_detected += 1
            
            # 记录处理时间
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)
            if len(self.processing_times) > 100:  # 保持最近100次的记录
                self.processing_times.pop(0)
            
            return MotionFrame(
                frame_id=frame_id,
                timestamp=timestamp,
                motion_score=motion_score,
                motion_type=motion_type,
                motion_vectors=motion_vectors,
                motion_areas=motion_areas
            )
            
        except Exception as e:
            logger.error(f"单帧运动检测失败: {e}")
            return MotionFrame(
                frame_id=frame_id,
                timestamp=timestamp,
                motion_score=0.0,
                motion_type=MotionType.NO_MOTION
            )
    
    def _classify_motion_type(self, motion_score: float, num_areas: int) -> MotionType:
        """分类运动类型"""
        if motion_score < 0.05:
            return MotionType.NO_MOTION
        elif motion_score < 0.15:
            return MotionType.SLOW_MOTION
        elif motion_score < 0.3:
            return MotionType.MODERATE_MOTION
        elif motion_score < 0.6:
            return MotionType.FAST_MOTION
        else:
            return MotionType.RAPID_MOTION
    
    def detect_motion_frames(self, video_path: str, 
                           sample_rate: float = 1.0) -> List[MotionFrame]:
        """检测视频中包含运动的关键帧"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"无法打开视频文件: {video_path}")
            
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # 计算采样间隔
            sample_interval = max(1, int(1.0 / sample_rate))
            
            motion_frames = []
            frame_count = 0
            
            logger.info(f"开始运动检测 - 文件: {os.path.basename(video_path)}")
            logger.info(f"总帧数: {total_frames}, 采样间隔: {sample_interval}")
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # 按采样率处理
                if frame_count % sample_interval == 0:
                    timestamp = frame_count / fps
                    motion_frame = self.detect_motion_in_frame(frame, frame_count, timestamp)
                    
                    # 只保存有运动的帧
                    if motion_frame.motion_score > self.config.sensitivity:
                        motion_frames.append(motion_frame)
                
                frame_count += 1
                
                # 进度日志
                if frame_count % 1000 == 0:
                    progress = (frame_count / total_frames) * 100
                    logger.info(f"检测进度: {progress:.1f}% ({frame_count}/{total_frames})")
            
            cap.release()
            
            logger.info(f"运动检测完成 - 检测到 {len(motion_frames)} 个运动帧")
            return motion_frames
            
        except Exception as e:
            logger.error(f"视频运动检测失败: {e}")
            return []
    
    def classify_content_type(self, video_path: str, 
                            sample_frames: int = 60) -> ContentType:
        """分类视频内容类型: static/dynamic/mixed"""
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                logger.error(f"无法打开视频文件: {video_path}")
                return ContentType.STATIC
            
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if total_frames == 0:
                return ContentType.STATIC
            
            # 均匀采样帧进行分析
            sample_interval = max(1, total_frames // sample_frames)
            motion_scores = []
            motion_types_count = {motion_type: 0 for motion_type in MotionType}
            
            frame_count = 0
            while cap.isOpened() and len(motion_scores) < sample_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_count % sample_interval == 0:
                    timestamp = frame_count / fps
                    motion_frame = self.detect_motion_in_frame(frame, frame_count, timestamp)
                    
                    motion_scores.append(motion_frame.motion_score)
                    motion_types_count[motion_frame.motion_type] += 1
                
                frame_count += 1
            
            cap.release()
            
            if not motion_scores:
                return ContentType.STATIC
            
            # 分析运动模式
            avg_motion = np.mean(motion_scores)
            motion_variance = np.var(motion_scores)
            high_motion_ratio = sum(1 for score in motion_scores if score > 0.3) / len(motion_scores)
            
            logger.info(f"内容分析结果:")
            logger.info(f"  平均运动强度: {avg_motion:.3f}")
            logger.info(f"  运动方差: {motion_variance:.3f}")
            logger.info(f"  高运动帧比例: {high_motion_ratio:.3f}")
            logger.info(f"  运动类型分布: {motion_types_count}")
            
            # 基于多个指标进行分类
            if avg_motion < 0.05 and high_motion_ratio < 0.1:
                content_type = ContentType.STATIC
            elif avg_motion > 0.25 and high_motion_ratio > 0.3:
                content_type = ContentType.DYNAMIC
            else:
                content_type = ContentType.MIXED
            
            logger.info(f"内容类型分类结果: {content_type.value}")
            return content_type
            
        except Exception as e:
            logger.error(f"内容类型分类失败: {e}")
            return ContentType.STATIC
    
    def get_detection_statistics(self) -> Dict[str, Any]:
        """获取检测统计信息"""
        avg_processing_time = np.mean(self.processing_times) if self.processing_times else 0.0
        detection_rate = (self.motion_frames_detected / self.total_frames_processed 
                         if self.total_frames_processed > 0 else 0.0)
        
        return {
            'total_frames_processed': self.total_frames_processed,
            'motion_frames_detected': self.motion_frames_detected,
            'detection_rate': detection_rate,
            'avg_processing_time_ms': avg_processing_time * 1000,
            'fps_capability': 1.0 / avg_processing_time if avg_processing_time > 0 else 0,
            'config': {
                'sensitivity': self.config.sensitivity,
                'min_area': self.config.min_area,
                'optical_flow_enabled': self.config.enable_optical_flow,
                'downsample_factor': self.config.downsample_factor
            }
        }
    
    def optimize_for_performance(self) -> None:
        """根据系统性能优化检测参数"""
        try:
            # 获取系统信息
            cpu_count = psutil.cpu_count()
            memory_gb = psutil.virtual_memory().total / (1024**3)
            
            # 根据系统性能调整参数
            if cpu_count <= 4 or memory_gb < 8:
                # 低性能系统：降低精度提升速度
                self.config.downsample_factor = 0.3
                self.config.history = 200
                self.config.min_area = 1000
                self.config.enable_optical_flow = False
                logger.info("低性能系统 - 启用性能优化模式")
                
            elif cpu_count >= 8 and memory_gb >= 16:
                # 高性能系统：提高精度
                self.config.downsample_factor = 0.8
                self.config.history = 800
                self.config.min_area = 200
                self.config.enable_optical_flow = True
                logger.info("高性能系统 - 启用高精度模式")
                
            else:
                # 中等性能系统：平衡模式
                self.config.downsample_factor = 0.5
                self.config.history = 500
                self.config.min_area = 500
                self.config.enable_optical_flow = True
                logger.info("中等性能系统 - 启用平衡模式")
            
            # 重新初始化检测器
            self.bg_subtractor = BackgroundSubtractor(self.config)
            if self.config.enable_optical_flow:
                self.optical_flow = OpticalFlowDetector(self.config)
                
        except Exception as e:
            logger.error(f"性能优化失败: {e}")


# 便捷函数
def create_motion_detector(sensitivity: float = 0.3, 
                         enable_optical_flow: bool = True,
                         performance_mode: str = "auto") -> AdvancedMotionDetector:
    """创建运动检测器"""
    config = MotionDetectionConfig(
        sensitivity=sensitivity,
        enable_optical_flow=enable_optical_flow
    )
    
    detector = AdvancedMotionDetector(config)
    
    if performance_mode == "auto":
        detector.optimize_for_performance()
    
    return detector


def quick_motion_analysis(video_path: str) -> Dict[str, Any]:
    """快速运动分析"""
    detector = create_motion_detector()
    
    # 分类内容类型
    content_type = detector.classify_content_type(video_path)
    
    # 检测运动帧 (低采样率快速分析)
    motion_frames = detector.detect_motion_frames(video_path, sample_rate=0.2)
    
    # 获取统计信息
    stats = detector.get_detection_statistics()
    
    return {
        'content_type': content_type.value,
        'motion_frames_count': len(motion_frames),
        'statistics': stats,
        'motion_frames': [
            {
                'timestamp': f.timestamp,
                'motion_score': f.motion_score,
                'motion_type': f.motion_type.value,
                'motion_areas_count': len(f.motion_areas)
            }
            for f in motion_frames[:10]  # 只返回前10个示例
        ]
    }


if __name__ == "__main__":
    # 测试代码
    test_video = "test_video.mp4"
    if os.path.exists(test_video):
        print("开始运动分析测试...")
        result = quick_motion_analysis(test_video)
        print("分析结果:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print("请提供测试视频文件进行测试")
        
        # 演示配置创建
        detector = create_motion_detector(
            sensitivity=0.2, 
            enable_optical_flow=True,
            performance_mode="auto"
        )
        print(f"运动检测器创建成功: {detector}")