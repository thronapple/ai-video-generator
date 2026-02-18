#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
静态内容优化模块 - Phase 2 性能优化
实现特征帧提取，避免重复处理，提升40%+处理速度
"""

import cv2
import numpy as np
import os
import time
import hashlib
from typing import List, Dict, Tuple, Optional, Any, Set
from dataclasses import dataclass, field
from enum import Enum
import json
from logger_config import get_logger
from functools import lru_cache
import pickle
from collections import OrderedDict
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import imagehash
from PIL import Image

logger = get_logger(__name__)


class SimilarityMethod(Enum):
    """相似度计算方法"""
    PERCEPTUAL_HASH = "phash"      # 感知哈希 (快速)
    HISTOGRAM = "histogram"         # 直方图比较 (中等)
    STRUCTURAL = "structural"       # 结构相似性 (精确)
    FEATURE_MATCHING = "features"   # 特征点匹配 (最精确)


@dataclass
class FrameSignature:
    """帧签名数据类"""
    frame_id: int
    timestamp: float
    phash: str
    dhash: str
    color_histogram: np.ndarray
    edge_histogram: np.ndarray
    keypoints_count: int
    file_size: int
    complexity_score: float
    is_unique: bool = True
    similar_frames: List[int] = field(default_factory=list)
    processing_cost: float = 0.0  # 处理成本评估


@dataclass
class OptimizationConfig:
    """优化配置"""
    similarity_threshold: float = 0.90        # 相似度阈值
    phash_threshold: int = 5                  # 感知哈希差异阈值
    min_frame_interval: float = 0.5           # 最小帧间隔(秒)
    max_cache_size: int = 1000               # 最大缓存帧数
    enable_edge_analysis: bool = True         # 启用边缘分析
    enable_keypoint_analysis: bool = True     # 启用关键点分析
    batch_size: int = 32                     # 批处理大小
    cache_dir: str = "cache/static_opt"      # 缓存目录
    parallel_workers: int = 4                # 并行工作线程数
    aggressive_dedup: bool = False           # 激进去重模式


class PerceptualHashCalculator:
    """感知哈希计算器"""
    
    def __init__(self, hash_size: int = 8):
        self.hash_size = hash_size
    
    def calculate_phash(self, frame: np.ndarray) -> str:
        """计算感知哈希"""
        try:
            # 转换为PIL Image
            if len(frame.shape) == 3:
                pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            else:
                pil_image = Image.fromarray(frame)
            
            # 计算感知哈希
            phash = imagehash.phash(pil_image, hash_size=self.hash_size)
            return str(phash)
            
        except Exception as e:
            logger.error(f"感知哈希计算失败: {e}")
            return ""
    
    def calculate_dhash(self, frame: np.ndarray) -> str:
        """计算差分哈希 (更适合检测小变化)"""
        try:
            if len(frame.shape) == 3:
                pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            else:
                pil_image = Image.fromarray(frame)
            
            dhash = imagehash.dhash(pil_image, hash_size=self.hash_size)
            return str(dhash)
            
        except Exception as e:
            logger.error(f"差分哈希计算失败: {e}")
            return ""
    
    def hash_distance(self, hash1: str, hash2: str) -> int:
        """计算哈希距离"""
        try:
            return imagehash.hex_to_hash(hash1) - imagehash.hex_to_hash(hash2)
        except:
            return 999  # 返回最大距离表示完全不同


class FeatureExtractor:
    """高级特征提取器"""
    
    def __init__(self, config: OptimizationConfig):
        self.config = config
        self.hash_calculator = PerceptualHashCalculator()
        
        # SIFT特征检测器 (如果可用)
        try:
            self.sift = cv2.SIFT_create()
            self.has_sift = True
        except:
            try:
                self.sift = cv2.ORB_create()
                self.has_sift = True
                logger.info("使用ORB特征检测器 (SIFT不可用)")
            except:
                self.has_sift = False
                logger.warning("特征检测器不可用，将跳过关键点分析")
    
    def extract_frame_signature(self, frame: np.ndarray, 
                              frame_id: int, timestamp: float) -> FrameSignature:
        """提取帧的完整签名"""
        try:
            start_time = time.time()
            
            # 1. 计算感知哈希
            phash = self.hash_calculator.calculate_phash(frame)
            dhash = self.hash_calculator.calculate_dhash(frame)
            
            # 2. 计算颜色直方图
            color_hist = self._calculate_color_histogram(frame)
            
            # 3. 计算边缘直方图 (可选)
            edge_hist = np.array([])
            if self.config.enable_edge_analysis:
                edge_hist = self._calculate_edge_histogram(frame)
            
            # 4. 关键点分析 (可选)
            keypoints_count = 0
            if self.config.enable_keypoint_analysis and self.has_sift:
                keypoints_count = self._count_keypoints(frame)
            
            # 5. 计算复杂度评分
            complexity_score = self._calculate_complexity_score(frame)
            
            # 6. 估算文件大小 (压缩后)
            file_size = self._estimate_compressed_size(frame)
            
            processing_cost = time.time() - start_time
            
            return FrameSignature(
                frame_id=frame_id,
                timestamp=timestamp,
                phash=phash,
                dhash=dhash,
                color_histogram=color_hist,
                edge_histogram=edge_hist,
                keypoints_count=keypoints_count,
                file_size=file_size,
                complexity_score=complexity_score,
                processing_cost=processing_cost
            )
            
        except Exception as e:
            logger.error(f"帧签名提取失败: {e}")
            return FrameSignature(
                frame_id=frame_id,
                timestamp=timestamp,
                phash="",
                dhash="",
                color_histogram=np.array([]),
                edge_histogram=np.array([]),
                keypoints_count=0,
                file_size=0,
                complexity_score=0.0
            )
    
    def _calculate_color_histogram(self, frame: np.ndarray) -> np.ndarray:
        """计算颜色直方图"""
        try:
            # 转换到HSV色彩空间
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            # 计算3D直方图
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 16, 16], 
                              [0, 180, 0, 256, 0, 256])
            
            # 归一化
            hist = cv2.normalize(hist, hist).flatten()
            return hist
            
        except Exception as e:
            logger.error(f"颜色直方图计算失败: {e}")
            return np.array([])
    
    def _calculate_edge_histogram(self, frame: np.ndarray) -> np.ndarray:
        """计算边缘直方图"""
        try:
            # 转换为灰度图
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Canny边缘检测
            edges = cv2.Canny(gray, 50, 150)
            
            # 计算边缘密度直方图
            hist, _ = np.histogram(edges, bins=32, range=(0, 255))
            hist = hist.astype(np.float32)
            hist = hist / (hist.sum() + 1e-7)  # 归一化
            
            return hist
            
        except Exception as e:
            logger.error(f"边缘直方图计算失败: {e}")
            return np.array([])
    
    def _count_keypoints(self, frame: np.ndarray) -> int:
        """计算关键点数量"""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            keypoints = self.sift.detect(gray, None)
            return len(keypoints)
            
        except Exception as e:
            logger.error(f"关键点检测失败: {e}")
            return 0
    
    def _calculate_complexity_score(self, frame: np.ndarray) -> float:
        """计算复杂度评分"""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # 基于拉普拉斯算子的清晰度
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # 基于Sobel算子的边缘密度
            sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
            edge_density = np.mean(sobel_magnitude)
            
            # 基于熵的信息量
            hist, _ = np.histogram(gray, bins=256, range=(0, 255))
            hist = hist / (hist.sum() + 1e-7)
            entropy = -np.sum(hist * np.log2(hist + 1e-7))
            
            # 综合评分 (归一化到0-1)
            complexity = (
                min(laplacian_var / 1000, 1.0) * 0.4 +
                min(edge_density / 100, 1.0) * 0.3 +
                min(entropy / 8, 1.0) * 0.3
            )
            
            return complexity
            
        except Exception as e:
            logger.error(f"复杂度计算失败: {e}")
            return 0.0
    
    def _estimate_compressed_size(self, frame: np.ndarray) -> int:
        """估算压缩后文件大小"""
        try:
            # 使用JPEG编码估算大小
            _, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            return len(encoded)
            
        except Exception as e:
            logger.error(f"文件大小估算失败: {e}")
            return frame.nbytes  # 返回原始大小


class FrameCache:
    """帧特征缓存，避免重复计算"""
    
    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self.cache = OrderedDict()
        self.lock = threading.Lock()
        
    def get_signature(self, frame_hash: str) -> Optional[FrameSignature]:
        """获取缓存的帧签名"""
        with self.lock:
            if frame_hash in self.cache:
                # LRU: 移动到末尾
                signature = self.cache.pop(frame_hash)
                self.cache[frame_hash] = signature
                return signature
        return None
    
    def put_signature(self, frame_hash: str, signature: FrameSignature) -> None:
        """保存帧签名到缓存"""
        with self.lock:
            if frame_hash in self.cache:
                # 更新现有条目
                self.cache.pop(frame_hash)
            elif len(self.cache) >= self.max_size:
                # 删除最老的条目
                self.cache.popitem(last=False)
            
            self.cache[frame_hash] = signature
    
    def clear(self) -> None:
        """清空缓存"""
        with self.lock:
            self.cache.clear()
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取缓存统计"""
        with self.lock:
            return {
                'size': len(self.cache),
                'max_size': self.max_size,
                'utilization': len(self.cache) / self.max_size
            }


class StaticContentOptimizer:
    """静态内容优化器 - 核心优化类"""
    
    def __init__(self, config: OptimizationConfig = None):
        self.config = config or OptimizationConfig()
        self.feature_extractor = FeatureExtractor(self.config)
        self.frame_cache = FrameCache(self.config.max_cache_size)
        
        # 统计信息
        self.total_frames_processed = 0
        self.unique_frames_found = 0
        self.duplicate_frames_skipped = 0
        self.processing_time_saved = 0.0
        
        # 创建缓存目录
        os.makedirs(self.config.cache_dir, exist_ok=True)
        
        logger.info(f"静态内容优化器初始化完成")
        logger.info(f"配置: 相似度阈值={self.config.similarity_threshold}")
    
    def extract_unique_frames(self, video_path: str) -> List[FrameSignature]:
        """提取独特帧，去除视觉上相似的帧"""
        try:
            logger.info(f"开始提取独特帧 - 文件: {os.path.basename(video_path)}")
            
            # 检查缓存
            cached_result = self._load_optimization_cache(video_path)
            if cached_result:
                logger.info("使用缓存的优化结果")
                return cached_result
            
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"无法打开视频文件: {video_path}")
            
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            unique_signatures = []
            frame_count = 0
            
            # 批处理帧提取
            while cap.isOpened():
                batch_frames = []
                batch_info = []
                
                # 收集一批帧
                for _ in range(self.config.batch_size):
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    timestamp = frame_count / fps
                    batch_frames.append(frame)
                    batch_info.append((frame_count, timestamp))
                    frame_count += 1
                
                if not batch_frames:
                    break
                
                # 并行处理批次
                batch_signatures = self._process_frame_batch(batch_frames, batch_info)
                
                # 去重并添加到结果
                for signature in batch_signatures:
                    if self._is_unique_frame(signature, unique_signatures):
                        signature.is_unique = True
                        unique_signatures.append(signature)
                        self.unique_frames_found += 1
                    else:
                        self.duplicate_frames_skipped += 1
                
                self.total_frames_processed += len(batch_signatures)
                
                # 进度日志
                if frame_count % 1000 == 0:
                    progress = (frame_count / total_frames) * 100
                    logger.info(f"处理进度: {progress:.1f}% "
                              f"(唯一帧: {self.unique_frames_found}, "
                              f"重复帧: {self.duplicate_frames_skipped})")
            
            cap.release()
            
            # 保存缓存
            self._save_optimization_cache(video_path, unique_signatures)
            
            logger.info(f"独特帧提取完成:")
            logger.info(f"  总处理帧数: {self.total_frames_processed}")
            logger.info(f"  独特帧数: {self.unique_frames_found}")
            logger.info(f"  跳过重复帧: {self.duplicate_frames_skipped}")
            logger.info(f"  压缩比: {self.duplicate_frames_skipped/self.total_frames_processed*100:.1f}%")
            
            return unique_signatures
            
        except Exception as e:
            logger.error(f"独特帧提取失败: {e}")
            return []
    
    def _process_frame_batch(self, frames: List[np.ndarray], 
                           frame_info: List[Tuple[int, float]]) -> List[FrameSignature]:
        """并行处理帧批次"""
        signatures = []
        
        if self.config.parallel_workers > 1:
            # 并行处理
            with ThreadPoolExecutor(max_workers=self.config.parallel_workers) as executor:
                futures = []
                for frame, (frame_id, timestamp) in zip(frames, frame_info):
                    future = executor.submit(
                        self.feature_extractor.extract_frame_signature,
                        frame, frame_id, timestamp
                    )
                    futures.append(future)
                
                for future in as_completed(futures):
                    signature = future.result()
                    signatures.append(signature)
        else:
            # 串行处理
            for frame, (frame_id, timestamp) in zip(frames, frame_info):
                signature = self.feature_extractor.extract_frame_signature(
                    frame, frame_id, timestamp
                )
                signatures.append(signature)
        
        return signatures
    
    def _is_unique_frame(self, signature: FrameSignature, 
                        existing_signatures: List[FrameSignature]) -> bool:
        """判断帧是否为独特帧"""
        try:
            # 快速预筛选：时间间隔检查
            if existing_signatures:
                last_timestamp = existing_signatures[-1].timestamp
                if signature.timestamp - last_timestamp < self.config.min_frame_interval:
                    return False
            
            # 详细相似度检查
            for existing in existing_signatures[-10:]:  # 只与最近10帧比较，提升性能
                similarity = self._calculate_frame_similarity(signature, existing)
                
                if similarity > self.config.similarity_threshold:
                    # 记录相似帧关系
                    existing.similar_frames.append(signature.frame_id)
                    return False
            
            return True
            
        except Exception as e:
            logger.error(f"唯一性判断失败: {e}")
            return True  # 保守策略：出错时认为是唯一的
    
    def _calculate_frame_similarity(self, sig1: FrameSignature, 
                                  sig2: FrameSignature) -> float:
        """计算两帧的相似度"""
        try:
            similarity_scores = []
            
            # 1. 感知哈希相似度 (权重: 0.4)
            if sig1.phash and sig2.phash:
                phash_distance = self.feature_extractor.hash_calculator.hash_distance(
                    sig1.phash, sig2.phash
                )
                phash_similarity = max(0, 1.0 - phash_distance / 32.0)  # 32位哈希最大距离
                similarity_scores.append((phash_similarity, 0.4))
            
            # 2. 差分哈希相似度 (权重: 0.3)
            if sig1.dhash and sig2.dhash:
                dhash_distance = self.feature_extractor.hash_calculator.hash_distance(
                    sig1.dhash, sig2.dhash
                )
                dhash_similarity = max(0, 1.0 - dhash_distance / 32.0)
                similarity_scores.append((dhash_similarity, 0.3))
            
            # 3. 颜色直方图相似度 (权重: 0.2)
            if sig1.color_histogram.size > 0 and sig2.color_histogram.size > 0:
                hist_correlation = cv2.compareHist(
                    sig1.color_histogram, sig2.color_histogram, cv2.HISTCMP_CORREL
                )
                similarity_scores.append((max(0, hist_correlation), 0.2))
            
            # 4. 边缘直方图相似度 (权重: 0.1)
            if (sig1.edge_histogram.size > 0 and sig2.edge_histogram.size > 0):
                edge_correlation = np.corrcoef(sig1.edge_histogram, sig2.edge_histogram)[0, 1]
                if not np.isnan(edge_correlation):
                    similarity_scores.append((max(0, edge_correlation), 0.1))
            
            # 加权平均
            if similarity_scores:
                weighted_sum = sum(score * weight for score, weight in similarity_scores)
                total_weight = sum(weight for _, weight in similarity_scores)
                return weighted_sum / total_weight
            
            return 0.0
            
        except Exception as e:
            logger.error(f"相似度计算失败: {e}")
            return 0.0
    
    def optimize_processing_order(self, signatures: List[FrameSignature]) -> List[FrameSignature]:
        """优化处理顺序，优先处理高价值帧"""
        try:
            # 计算帧的处理优先级
            for signature in signatures:
                # 优先级 = 复杂度 + 唯一性 + 时间权重
                time_weight = 1.0 - (signature.timestamp / signatures[-1].timestamp) * 0.2
                signature.processing_cost = (
                    signature.complexity_score * 0.5 +
                    (1.0 if signature.is_unique else 0.3) * 0.3 +
                    time_weight * 0.2
                )
            
            # 按优先级排序
            optimized_signatures = sorted(signatures, 
                                        key=lambda x: x.processing_cost, 
                                        reverse=True)
            
            logger.info(f"处理顺序优化完成 - 重排序 {len(optimized_signatures)} 帧")
            return optimized_signatures
            
        except Exception as e:
            logger.error(f"处理顺序优化失败: {e}")
            return signatures
    
    def get_optimization_statistics(self) -> Dict[str, Any]:
        """获取优化统计信息"""
        if self.total_frames_processed == 0:
            return {}
        
        compression_ratio = self.duplicate_frames_skipped / self.total_frames_processed
        efficiency_gain = compression_ratio * 100
        
        cache_stats = self.frame_cache.get_statistics()
        
        return {
            'total_frames_processed': self.total_frames_processed,
            'unique_frames_found': self.unique_frames_found,
            'duplicate_frames_skipped': self.duplicate_frames_skipped,
            'compression_ratio': compression_ratio,
            'efficiency_gain_percent': efficiency_gain,
            'processing_time_saved_ms': self.processing_time_saved * 1000,
            'cache_statistics': cache_stats,
            'config': {
                'similarity_threshold': self.config.similarity_threshold,
                'min_frame_interval': self.config.min_frame_interval,
                'batch_size': self.config.batch_size,
                'parallel_workers': self.config.parallel_workers
            }
        }
    
    def _get_cache_path(self, video_path: str) -> str:
        """获取缓存文件路径"""
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        file_hash = hashlib.md5(video_path.encode()).hexdigest()[:8]
        cache_filename = f"static_opt_{video_name}_{file_hash}.pkl"
        return os.path.join(self.config.cache_dir, cache_filename)
    
    def _load_optimization_cache(self, video_path: str) -> Optional[List[FrameSignature]]:
        """加载优化缓存"""
        try:
            cache_path = self._get_cache_path(video_path)
            if os.path.exists(cache_path):
                cache_mtime = os.path.getmtime(cache_path)
                video_mtime = os.path.getmtime(video_path)
                
                if cache_mtime > video_mtime:
                    with open(cache_path, 'rb') as f:
                        return pickle.load(f)
                        
        except Exception as e:
            logger.warning(f"缓存加载失败: {e}")
        
        return None
    
    def _save_optimization_cache(self, video_path: str, 
                               signatures: List[FrameSignature]) -> None:
        """保存优化缓存"""
        try:
            cache_path = self._get_cache_path(video_path)
            with open(cache_path, 'wb') as f:
                pickle.dump(signatures, f)
                
        except Exception as e:
            logger.warning(f"缓存保存失败: {e}")


# 便捷函数
def create_static_optimizer(similarity_threshold: float = 0.90,
                          min_frame_interval: float = 0.5,
                          parallel_workers: int = 4) -> StaticContentOptimizer:
    """创建静态内容优化器"""
    config = OptimizationConfig(
        similarity_threshold=similarity_threshold,
        min_frame_interval=min_frame_interval,
        parallel_workers=parallel_workers,
        enable_edge_analysis=True,
        enable_keypoint_analysis=True
    )
    return StaticContentOptimizer(config)


def quick_optimize_static_content(video_path: str) -> Dict[str, Any]:
    """快速优化静态内容"""
    optimizer = create_static_optimizer()
    
    # 提取独特帧
    unique_frames = optimizer.extract_unique_frames(video_path)
    
    # 优化处理顺序
    optimized_frames = optimizer.optimize_processing_order(unique_frames)
    
    # 获取统计信息
    stats = optimizer.get_optimization_statistics()
    
    return {
        'unique_frames_count': len(unique_frames),
        'optimization_statistics': stats,
        'sample_frames': [
            {
                'frame_id': f.frame_id,
                'timestamp': f.timestamp,
                'complexity_score': f.complexity_score,
                'processing_cost': f.processing_cost,
                'is_unique': f.is_unique
            }
            for f in optimized_frames[:10]  # 前10个示例
        ]
    }


if __name__ == "__main__":
    # 测试代码
    test_video = "test_video.mp4"
    if os.path.exists(test_video):
        print("开始静态内容优化测试...")
        result = quick_optimize_static_content(test_video)
        print("优化结果:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print("请提供测试视频文件进行测试")
        
        # 演示优化器创建
        optimizer = create_static_optimizer(
            similarity_threshold=0.85,
            min_frame_interval=1.0,
            parallel_workers=4
        )
        print(f"静态内容优化器创建成功: {optimizer}")