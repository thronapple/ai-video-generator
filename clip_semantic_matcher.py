#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
CLIP语义匹配器 - 使用CLIP模型进行图片-文本语义匹配
"""

import os
import json
import time
import hashlib
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import pickle

# 配置日志器
from logger_config import get_logger
logger = get_logger(__name__)

# CLIP相关导入 - 安全导入
CLIP_AVAILABLE = False
try:
    import torch
    import clip
    from PIL import Image

    CLIP_AVAILABLE = True
    logger.info("✅ CLIP模型已成功加载")
except ImportError as e:
    logger.error(f"❌ CLIP模型加载失败: {e}")
    logger.error("请安装CLIP: pip install git+https://github.com/openai/CLIP.git")
    logger.error("以及依赖: pip install torch torchvision pillow")
    CLIP_AVAILABLE = False


@dataclass
class SemanticMatchResult:
    """语义匹配结果"""
    image_path: str
    text_segment: str
    similarity_score: float
    confidence_level: str
    processing_time: float
    method: str = "clip_semantic"
    metadata: Dict[str, Any] = None


class CLIPSemanticMatcher:
    """CLIP语义匹配器"""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.model = None
        self.preprocess = None
        self.device = None
        self.cache_enabled = self.config.get('cache_enabled', True)
        self.cache_dir = self.config.get('cache_dir', 'cache/clip_semantic')
        self.model_name = self.config.get('model_name', 'ViT-B/32')

        # 创建缓存目录
        if self.cache_enabled:
            os.makedirs(self.cache_dir, exist_ok=True)

        # 相似度阈值配置
        self.confidence_thresholds = {
            'high': self.config.get('high_confidence_threshold', 0.35),
            'medium': self.config.get('medium_confidence_threshold', 0.25),
            'low': self.config.get('low_confidence_threshold', 0.15)
        }

        # 初始化CLIP模型
        self._initialize_clip_model()

    def _initialize_clip_model(self):
        """初始化CLIP模型"""
        if not CLIP_AVAILABLE:
            logger.warning("⚠️ CLIP模型不可用，将使用传统匹配方法")
            return

        try:
            logger.info(f"正在加载CLIP模型: {self.model_name}")
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model, self.preprocess = clip.load(self.model_name, device=self.device)
            self.model.eval()  # 设置为评估模式
            logger.info(f"✅ CLIP模型加载成功，使用设备: {self.device}")

        except Exception as e:
            logger.error(f"❌ CLIP模型初始化失败: {e}")
            self.model = None

    def is_available(self) -> bool:
        """检查CLIP模型是否可用"""
        return CLIP_AVAILABLE and self.model is not None

    def _get_cache_key(self, image_path: str, text_segment: str) -> str:
        """生成缓存键"""
        # 使用图片路径的修改时间和文本内容生成唯一键
        try:
            img_stat = os.stat(image_path)
            content = f"{image_path}_{img_stat.st_mtime}_{text_segment}_{self.model_name}"
            return hashlib.md5(content.encode()).hexdigest()
        except:
            content = f"{image_path}_{text_segment}_{self.model_name}"
            return hashlib.md5(content.encode()).hexdigest()

    def _load_from_cache(self, cache_key: str) -> Optional[float]:
        """从缓存加载结果"""
        if not self.cache_enabled:
            return None

        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        try:
            if os.path.exists(cache_file):
                with open(cache_file, 'rb') as f:
                    return pickle.load(f)
        except Exception as e:
            logger.debug(f"💾 缓存加载失败: {e}")
        return None

    def _save_to_cache(self, cache_key: str, similarity_score: float):
        """保存结果到缓存"""
        if not self.cache_enabled:
            return

        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(similarity_score, f)
        except Exception as e:
            logger.debug(f"💾 缓存保存失败: {e}")

    def calculate_semantic_similarity(self, image_path: str, text_segment: str) -> SemanticMatchResult:
        """计算图像和文本的语义相似度"""
        start_time = time.time()

        # 检查模型可用性
        if not self.is_available():
            return self._fallback_similarity(image_path, text_segment, start_time)

        # 检查文件是否存在
        if not os.path.exists(image_path):
            logger.warning(f"⚠️ 图片文件不存在: {image_path}")
            return SemanticMatchResult(
                image_path=image_path,
                text_segment=text_segment,
                similarity_score=0.0,
                confidence_level='none',
                processing_time=time.time() - start_time,
                method='error'
            )

        # 检查缓存
        cache_key = self._get_cache_key(image_path, text_segment)
        cached_score = self._load_from_cache(cache_key)

        if cached_score is not None:
            processing_time = time.time() - start_time
            return SemanticMatchResult(
                image_path=image_path,
                text_segment=text_segment,
                similarity_score=cached_score,
                confidence_level=self._get_confidence_level(cached_score),
                processing_time=processing_time,
                method='clip_cached'
            )

        try:
            # 计算CLIP相似度
            similarity_score = self._compute_clip_similarity(image_path, text_segment)

            # 保存到缓存
            self._save_to_cache(cache_key, similarity_score)

            processing_time = time.time() - start_time

            return SemanticMatchResult(
                image_path=image_path,
                text_segment=text_segment,
                similarity_score=similarity_score,
                confidence_level=self._get_confidence_level(similarity_score),
                processing_time=processing_time,
                method='clip_semantic',
                metadata={
                    'model_name': self.model_name,
                    'device': self.device
                }
            )

        except Exception as e:
            logger.error(f"❌ CLIP计算失败: {e}")
            logger.debug(f"📋 异常详情: {traceback.format_exc()}")
            return self._fallback_similarity(image_path, text_segment, start_time)

    def _compute_clip_similarity(self, image_path: str, text_segment: str) -> float:
        """使用CLIP计算实际的语义相似度"""
        try:
            # 加载和预处理图像
            image = Image.open(image_path).convert('RGB')
            image_input = self.preprocess(image).unsqueeze(0).to(self.device)

            # 预处理文本
            # 为了提高匹配准确性，我们可以尝试多种文本描述格式
            text_variations = [
                text_segment.strip(),
                f"这是一张关于{text_segment.strip()}的图片",
                f"图片内容：{text_segment.strip()}",
                f"场景：{text_segment.strip()}"
            ]

            max_similarity = 0.0

            with torch.no_grad():
                # 编码图像
                image_features = self.model.encode_image(image_input)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

                # 尝试不同的文本变体，取最高相似度
                for text_var in text_variations:
                    try:
                        text_input = clip.tokenize([text_var]).to(self.device)
                        text_features = self.model.encode_text(text_input)
                        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

                        # 计算余弦相似度
                        similarity = torch.cosine_similarity(image_features, text_features)
                        similarity_score = similarity.item()

                        max_similarity = max(max_similarity, similarity_score)

                    except Exception as e:
                        logger.debug(f"📝 文本变体处理失败: {text_var}, 错误: {e}")
                        continue

            return max_similarity

        except Exception as e:
            logger.error(f"❌ CLIP相似度计算失败: {e}")
            logger.debug(f"📋 异常详情: {traceback.format_exc()}")
            raise

    def _get_confidence_level(self, similarity_score: float) -> str:
        """根据相似度分数确定置信度级别"""
        if similarity_score >= self.confidence_thresholds['high']:
            return 'high'
        elif similarity_score >= self.confidence_thresholds['medium']:
            return 'medium'
        elif similarity_score >= self.confidence_thresholds['low']:
            return 'low'
        else:
            return 'very_low'

    def _fallback_similarity(self, image_path: str, text_segment: str, start_time: float) -> SemanticMatchResult:
        """回退到传统相似度计算方法"""
        # 简单的关键词匹配作为回退
        image_filename = os.path.basename(image_path).lower()
        text_lower = text_segment.lower()

        # 提取关键词
        import re
        text_keywords = re.findall(r'[\u4e00-\u9fff]{2,}', text_segment)

        # 计算简单匹配度
        match_score = 0.0
        for keyword in text_keywords[:5]:  # 只考虑前5个关键词
            if keyword.lower() in image_filename:
                match_score += 0.1

        # 文件名数字匹配（如果文本中提到序号）
        numbers_in_text = re.findall(r'\d+', text_segment)
        numbers_in_filename = re.findall(r'\d+', image_filename)

        if numbers_in_text and numbers_in_filename:
            # 如果有数字匹配，给予额外分数
            common_numbers = set(numbers_in_text) & set(numbers_in_filename)
            if common_numbers:
                match_score += 0.15

        match_score = min(match_score, 0.6)  # 传统方法最高分数限制在0.6

        return SemanticMatchResult(
            image_path=image_path,
            text_segment=text_segment,
            similarity_score=match_score,
            confidence_level=self._get_confidence_level(match_score),
            processing_time=time.time() - start_time,
            method='fallback_keyword'
        )

    def batch_calculate_similarities(self, image_files: List[str], text_segments: List[str]) -> List[
        List[SemanticMatchResult]]:
        """批量计算多个图片和文本段落的相似度矩阵"""
        logger.info(f"📊 开始批量计算语义相似度矩阵: {len(image_files)} 张图片 × {len(text_segments)} 个文本段落")

        results_matrix = []
        total_calculations = len(image_files) * len(text_segments)
        completed = 0

        for i, image_path in enumerate(image_files):
            row_results = []
            for j, text_segment in enumerate(text_segments):
                result = self.calculate_semantic_similarity(image_path, text_segment)
                row_results.append(result)

                completed += 1
                if completed % 10 == 0 or completed == total_calculations:
                    progress = (completed / total_calculations) * 100
                    logger.debug(f"📊 语义匹配进度: {completed}/{total_calculations} ({progress:.1f}%)")

            results_matrix.append(row_results)

        logger.info("✅ 批量语义相似度计算完成")
        return results_matrix

    def find_best_matches(self, image_files: List[str], text_segments: List[str],
                          max_assignments: int = None) -> List[Dict[str, Any]]:
        """找到最佳的图片-文本匹配组合"""

        # 计算相似度矩阵
        similarity_matrix = self.batch_calculate_similarities(image_files, text_segments)

        # 创建分数矩阵用于优化
        score_matrix = []
        for i, row in enumerate(similarity_matrix):
            score_row = []
            for j, result in enumerate(row):
                score_row.append(result.similarity_score)
            score_matrix.append(score_row)

        # 使用贪心算法找到最佳分配
        best_matches = self._solve_assignment_greedy(score_matrix, image_files, text_segments, similarity_matrix)

        # 如果指定了最大分配数，只返回前N个最佳匹配
        if max_assignments and len(best_matches) > max_assignments:
            best_matches.sort(key=lambda x: x['similarity_score'], reverse=True)
            best_matches = best_matches[:max_assignments]

        return best_matches

    def _solve_assignment_greedy(self, score_matrix: List[List[float]], image_files: List[str],
                                 text_segments: List[str], similarity_matrix: List[List[SemanticMatchResult]]) -> List[
        Dict[str, Any]]:
        """使用贪心算法解决分配问题"""

        used_images = set()
        used_texts = set()
        assignments = []

        # 创建所有可能的(分数, 图片索引, 文本索引)元组
        all_scores = []
        for i in range(len(image_files)):
            for j in range(len(text_segments)):
                all_scores.append((score_matrix[i][j], i, j))

        # 按分数降序排序
        all_scores.sort(reverse=True)

        # 贪心分配：优先选择高分数且未被使用的组合
        for score, img_idx, text_idx in all_scores:
            if img_idx not in used_images and text_idx not in used_texts:
                # 只接受超过最低阈值的匹配
                if score >= self.confidence_thresholds['low']:
                    result = similarity_matrix[img_idx][text_idx]
                    assignment = {
                        'image_path': image_files[img_idx],
                        'image_index': img_idx,
                        'text_segment': text_segments[text_idx],
                        'text_index': text_idx,
                        'similarity_score': score,
                        'confidence_level': result.confidence_level,
                        'method': result.method,
                        'processing_time': result.processing_time
                    }
                    assignments.append(assignment)
                    used_images.add(img_idx)
                    used_texts.add(text_idx)

        logger.info(f"✅ 成功匹配 {len(assignments)} 个图片-文本对")
        return assignments

    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        if not self.cache_enabled:
            return {'cache_enabled': False}

        try:
            cache_files = [f for f in os.listdir(self.cache_dir) if f.endswith('.pkl')]
            total_size = sum(os.path.getsize(os.path.join(self.cache_dir, f)) for f in cache_files)

            return {
                'cache_enabled': True,
                'cache_dir': self.cache_dir,
                'cached_items': len(cache_files),
                'total_size_mb': total_size / (1024 * 1024),
                'model_name': self.model_name
            }
        except Exception as e:
            return {'cache_enabled': True, 'error': str(e)}

    def clear_cache(self):
        """清理缓存"""
        if not self.cache_enabled:
            return

        try:
            import shutil
            if os.path.exists(self.cache_dir):
                shutil.rmtree(self.cache_dir)
                os.makedirs(self.cache_dir, exist_ok=True)
            logger.info("✅ CLIP缓存已清理")
        except Exception as e:
            logger.error(f"❌ 缓存清理失败: {e}")
            logger.debug(f"📋 异常详情: {traceback.format_exc()}")


# 便捷函数
def create_clip_matcher(config: Dict[str, Any] = None) -> CLIPSemanticMatcher:
    """创建CLIP语义匹配器实例"""
    return CLIPSemanticMatcher(config)


def quick_image_text_match(image_path: str, text_segment: str, config: Dict[str, Any] = None) -> SemanticMatchResult:
    """快速进行单个图片-文本匹配"""
    matcher = create_clip_matcher(config)
    return matcher.calculate_semantic_similarity(image_path, text_segment)


if __name__ == "__main__":
    # 测试代码
    config = {
        'cache_enabled': True,
        'model_name': 'ViT-B/32',
        'high_confidence_threshold': 0.35,
        'medium_confidence_threshold': 0.25,
        'low_confidence_threshold': 0.15
    }

    matcher = create_clip_matcher(config)

    if matcher.is_available():
        logger.info("CLIP匹配器已就绪，可以进行语义匹配")
        logger.info(f"缓存统计: {matcher.get_cache_stats()}")
    else:
        logger.warning("CLIP模型不可用，将使用传统匹配方法")

    result = quick_image_text_match(
        "images/03.jpg",
        "这位王爷的选择让所有人大跌眼镜..."
    )

    logger.info(f"相似度: {result.similarity_score:.3f}")
    logger.info(f"置信度: {result.confidence_level}")