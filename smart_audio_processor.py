#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
智能音频处理器 - BGM智能分析与生成模块
"""

import os
import json
import time
import random
import traceback
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import hashlib
from logger_config import get_logger

logger = get_logger(__name__)

# 音频处理核心库 - 安全导入
LIBROSA_AVAILABLE = False
try:
    import librosa
    import librosa.display
    LIBROSA_AVAILABLE = True
    logger.debug("librosa 库加载成功")
except ImportError as e:
    logger.warning(f"librosa 库未安装 - 将使用简化版音频分析: {e}")
    LIBROSA_AVAILABLE = False
except AttributeError as e:
    logger.warning(f"librosa 版本兼容性问题 - 建议更新版本: {e}")
    logger.info("建议执行: pip install librosa==0.10.1 或 pip install numpy==1.21.6")
    LIBROSA_AVAILABLE = False
except Exception as e:
    logger.warning(f"librosa 库加载失败 - 音频分析功能受限: {e}")
    LIBROSA_AVAILABLE = False

PYDUB_AVAILABLE = False
try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
    logger.debug("pydub 库加载成功")
except ImportError:
    logger.warning("pydub 库未安装 - 音频处理功能受限，建议安装: pip install pydub")
    PYDUB_AVAILABLE = False

SCIPY_AVAILABLE = False
try:
    from scipy import signal
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

# 如果两个核心库都不可用，提供警告
if not LIBROSA_AVAILABLE and not PYDUB_AVAILABLE:
    logger.error("关键音频库 librosa 和 pydub 均不可用 - BGM分析功能将严重受限")
    logger.info("建议安装必要依赖: pip install pydub librosa")


@dataclass
class BGMAnalysis:
    """BGM分析结果"""
    file_path: str
    duration: float
    tempo: float
    energy: float
    mood: str
    spectral_centroid: float
    rms_energy: float
    zero_crossing_rate: float
    quality_score: float
    recommended_use: List[str]
    analysis_time: float


@dataclass
class BGMSegment:
    """BGM片段"""
    file_path: str
    start_time: float
    end_time: float
    duration: float
    analysis: BGMAnalysis
    transition_points: List[float]


class SmartAudioProcessor:
    """智能音频处理器"""

    def __init__(self, config: Dict = None):
        self.config = config or {}
        self.bgm_folder = self.config.get('bgm_folder', 'bgm')
        self.cache_folder = os.path.join(self.config.get('cache_folder', 'cache'), 'bgm_analysis')
        self.sample_rate = self.config.get('sample_rate', 22050)

        # 创建缓存文件夹
        os.makedirs(self.cache_folder, exist_ok=True)

        # BGM分析缓存
        self.analysis_cache = {}
        self._load_analysis_cache()

        # 情绪-特征映射
        self.mood_mapping = {
            'energetic': {'tempo_min': 120, 'tempo_max': 180, 'energy_min': 0.6},
            'calm': {'tempo_min': 60, 'tempo_max': 100, 'energy_min': 0.1, 'energy_max': 0.4},
            'dramatic': {'tempo_min': 80, 'tempo_max': 130, 'energy_min': 0.4},
            'mysterious': {'tempo_min': 70, 'tempo_max': 110, 'energy_min': 0.2, 'energy_max': 0.6},
            'upbeat': {'tempo_min': 110, 'tempo_max': 160, 'energy_min': 0.5},
            'romantic': {'tempo_min': 70, 'tempo_max': 120, 'energy_min': 0.3, 'energy_max': 0.7}
        }

        # 领域-情绪映射
        self.domain_mood_mapping = {
            'gaming': ['energetic', 'upbeat', 'dramatic'],
            'history': ['dramatic', 'mysterious', 'calm'],
            'tech': ['upbeat', 'energetic', 'calm'],
            'book_review': ['calm', 'romantic', 'mysterious'],
            'education': ['calm', 'upbeat'],
            'sports': ['energetic', 'upbeat', 'dramatic']
        }

    def _load_analysis_cache(self):
        """加载分析缓存"""
        cache_file = os.path.join(self.cache_folder, 'bgm_analysis_cache.json')
        try:
            if os.path.exists(cache_file):
                with open(cache_file, 'r', encoding='utf-8') as f:
                    self.analysis_cache = json.load(f)
                logger.debug(f"BGM分析缓存加载完成: {len(self.analysis_cache)} 个文件")
        except Exception as e:
            logger.warning(f"BGM分析缓存加载失败，将使用空缓存: {e}")
            self.analysis_cache = {}

    def _save_analysis_cache(self):
        """保存分析缓存"""
        cache_file = os.path.join(self.cache_folder, 'bgm_analysis_cache.json')
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.analysis_cache, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"BGM分析缓存保存失败: {e}")

    def _get_file_hash(self, file_path: str) -> str:
        """获取文件哈希值用于缓存"""
        try:
            stat = os.stat(file_path)
            hash_input = f"{file_path}_{stat.st_size}_{stat.st_mtime}"
            return hashlib.md5(hash_input.encode()).hexdigest()
        except:
            return hashlib.md5(file_path.encode()).hexdigest()

    def analyze_existing_bgm(self, file_path: str, force_refresh: bool = False) -> Optional[BGMAnalysis]:
        """分析现有BGM文件"""
        if not os.path.exists(file_path):
            logger.warning(f"BGM文件路径无效: {file_path}")
            return None

        # 检查缓存
        file_hash = self._get_file_hash(file_path)
        if not force_refresh and file_hash in self.analysis_cache:
            cached_data = self.analysis_cache[file_hash]
            return BGMAnalysis(**cached_data)

        logger.debug(f"开始分析BGM文件: {os.path.basename(file_path)}")
        analysis_start = time.time()

        try:
            if LIBROSA_AVAILABLE:
                return self._analyze_with_librosa(file_path, file_hash, analysis_start)
            elif PYDUB_AVAILABLE:
                return self._analyze_with_pydub(file_path, file_hash, analysis_start)
            else:
                return self._analyze_basic(file_path, file_hash, analysis_start)

        except Exception as e:
            logger.error(f"BGM文件分析失败 {os.path.basename(file_path)}: {e}")
            logger.debug(f"详细错误信息: {traceback.format_exc()}")
            return None

    def _analyze_with_librosa(self, file_path: str, file_hash: str, analysis_start: float) -> BGMAnalysis:
        """使用librosa进行高级分析"""
        # 加载音频
        y, sr = librosa.load(file_path, sr=self.sample_rate)
        duration = len(y) / sr

        # 节拍和节奏分析
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr)

        # 频谱质心（音色明亮度）
        spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        spectral_centroid = np.mean(spectral_centroids)

        # RMS能量（响度）
        rms = librosa.feature.rms(y=y)[0]
        rms_energy = np.mean(rms)

        # 过零率（音色特征）
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        zero_crossing_rate = np.mean(zcr)

        # 计算综合能量指数
        energy = self._calculate_energy_score(rms_energy, spectral_centroid, tempo)

        # 推断情绪
        mood = self._infer_mood(tempo, energy, spectral_centroid)

        # 质量评分
        quality_score = self._calculate_quality_score(y, sr, rms_energy, spectral_centroid)

        # 推荐用途
        recommended_use = self._get_recommended_use(mood, energy, tempo)

        analysis = BGMAnalysis(
            file_path=file_path,
            duration=duration,
            tempo=float(tempo),
            energy=float(energy),
            mood=mood,
            spectral_centroid=float(spectral_centroid),
            rms_energy=float(rms_energy),
            zero_crossing_rate=float(zero_crossing_rate),
            quality_score=float(quality_score),
            recommended_use=recommended_use,
            analysis_time=time.time() - analysis_start
        )

        # 缓存结果
        self.analysis_cache[file_hash] = analysis.__dict__
        self._save_analysis_cache()

        return analysis

    def _analyze_with_pydub(self, file_path: str, file_hash: str, analysis_start: float) -> BGMAnalysis:
        """使用pydub进行简化分析"""
        audio = AudioSegment.from_file(file_path)
        duration = len(audio) / 1000.0  # 转换为秒

        # 简化的节拍估算（基于文件名或默认值）
        tempo = self._estimate_tempo_from_filename(file_path)

        # 简化的能量计算
        rms_energy = audio.rms / 10000.0  # 归一化
        energy = min(rms_energy * 2, 1.0)

        # 简化的频谱质心估算
        spectral_centroid = 2000.0  # 默认值
        zero_crossing_rate = 0.1  # 默认值

        # 推断情绪
        mood = self._infer_mood(tempo, energy, spectral_centroid)

        # 质量评分（简化）
        quality_score = 0.7  # 默认中等质量

        # 推荐用途
        recommended_use = self._get_recommended_use(mood, energy, tempo)

        analysis = BGMAnalysis(
            file_path=file_path,
            duration=duration,
            tempo=tempo,
            energy=energy,
            mood=mood,
            spectral_centroid=spectral_centroid,
            rms_energy=rms_energy,
            zero_crossing_rate=zero_crossing_rate,
            quality_score=quality_score,
            recommended_use=recommended_use,
            analysis_time=time.time() - analysis_start
        )

        # 缓存结果
        self.analysis_cache[file_hash] = analysis.__dict__
        self._save_analysis_cache()

        return analysis

    def _analyze_basic(self, file_path: str, file_hash: str, analysis_start: float) -> BGMAnalysis:
        """基础分析（无第三方库）"""
        try:
            # 获取文件大小作为质量指标
            file_size = os.path.getsize(file_path)

            # 基于文件名推断特征
            filename = os.path.basename(file_path).lower()

            tempo = self._estimate_tempo_from_filename(file_path)
            energy = self._estimate_energy_from_filename(filename)
            mood = self._estimate_mood_from_filename(filename)

            # 估算时长（基于文件大小，粗略计算）
            estimated_duration = max(60.0, file_size / 100000)  # 粗略估算

            quality_score = 0.6  # 基础质量分
            if file_size > 3000000:  # 大于3MB
                quality_score += 0.2

            recommended_use = self._get_recommended_use(mood, energy, tempo)

            analysis = BGMAnalysis(
                file_path=file_path,
                duration=estimated_duration,
                tempo=tempo,
                energy=energy,
                mood=mood,
                spectral_centroid=2000.0,
                rms_energy=0.5,
                zero_crossing_rate=0.1,
                quality_score=quality_score,
                recommended_use=recommended_use,
                analysis_time=time.time() - analysis_start
            )

            # 缓存结果
            self.analysis_cache[file_hash] = analysis.__dict__
            self._save_analysis_cache()

            return analysis

        except Exception as e:
            logger.error(f"BGM基础分析失败: {e}")
            return None

    def _estimate_tempo_from_filename(self, file_path: str) -> float:
        """从文件名估算节拍"""
        filename = os.path.basename(file_path).lower()

        # 查找BPM标记
        import re
        bpm_match = re.search(r'(\d+)bpm', filename)
        if bpm_match:
            return float(bpm_match.group(1))

        # 基于关键词估算
        if any(kw in filename for kw in ['fast', 'energetic', 'upbeat', 'dance']):
            return 130.0
        elif any(kw in filename for kw in ['slow', 'calm', 'peaceful', 'relaxing']):
            return 80.0
        elif any(kw in filename for kw in ['dramatic', 'epic', 'cinematic']):
            return 100.0

        return 120.0  # 默认值

    def _estimate_energy_from_filename(self, filename: str) -> float:
        """从文件名估算能量"""
        if any(kw in filename for kw in ['energetic', 'upbeat', 'rock', 'electronic', 'dance']):
            return 0.8
        elif any(kw in filename for kw in ['calm', 'peaceful', 'ambient', 'soft']):
            return 0.3
        elif any(kw in filename for kw in ['dramatic', 'epic', 'intense']):
            return 0.6

        return 0.5  # 默认值

    def _estimate_mood_from_filename(self, filename: str) -> str:
        """从文件名估算情绪"""
        if any(kw in filename for kw in ['energetic', 'upbeat', 'dance', 'rock']):
            return 'energetic'
        elif any(kw in filename for kw in ['calm', 'peaceful', 'soft', 'ambient']):
            return 'calm'
        elif any(kw in filename for kw in ['dramatic', 'epic', 'cinematic', 'orchestral']):
            return 'dramatic'
        elif any(kw in filename for kw in ['mysterious', 'dark', 'suspense']):
            return 'mysterious'
        elif any(kw in filename for kw in ['romantic', 'love', 'gentle']):
            return 'romantic'

        return 'upbeat'  # 默认值

    def _calculate_energy_score(self, rms_energy: float, spectral_centroid: float, tempo: float) -> float:
        """计算综合能量指数"""
        # 归一化各个指标
        rms_norm = min(rms_energy * 10, 1.0)
        spectral_norm = min(spectral_centroid / 4000.0, 1.0)
        tempo_norm = min((tempo - 60) / 120.0, 1.0)

        # 加权平均
        energy = (rms_norm * 0.4 + spectral_norm * 0.3 + tempo_norm * 0.3)
        return float(np.clip(energy, 0.0, 1.0))

    def _infer_mood(self, tempo: float, energy: float, spectral_centroid: float) -> str:
        """推断音乐情绪"""
        # 基于特征匹配情绪
        best_mood = 'upbeat'
        best_score = 0

        for mood, criteria in self.mood_mapping.items():
            score = 0

            # 节拍匹配
            if criteria['tempo_min'] <= tempo <= criteria.get('tempo_max', 200):
                score += 2

            # 能量匹配
            if criteria['energy_min'] <= energy <= criteria.get('energy_max', 1.0):
                score += 2

            # 音色匹配（基于频谱质心）
            if mood == 'calm' and spectral_centroid < 2000:
                score += 1
            elif mood == 'energetic' and spectral_centroid > 2500:
                score += 1
            elif mood == 'dramatic' and 2000 <= spectral_centroid <= 3000:
                score += 1

            if score > best_score:
                best_score = score
                best_mood = mood

        return best_mood

    def _calculate_quality_score(self, y: np.ndarray, sr: int, rms_energy: float, spectral_centroid: float) -> float:
        """计算音频质量分数"""
        quality = 0.5  # 基础分

        # 动态范围
        dynamic_range = np.max(y) - np.min(y)
        if dynamic_range > 0.8:
            quality += 0.2

        # RMS能量（避免过低或过高）
        if 0.1 <= rms_energy <= 0.8:
            quality += 0.15

        # 频谱质心（避免极值）
        if 1000 <= spectral_centroid <= 4000:
            quality += 0.15

        return float(np.clip(quality, 0.0, 1.0))

    def _get_recommended_use(self, mood: str, energy: float, tempo: float) -> List[str]:
        """获取推荐使用场景"""
        recommendations = []

        # 基于情绪推荐
        mood_recommendations = {
            'energetic': ['gaming', 'sports', 'action'],
            'calm': ['reading', 'education', 'meditation'],
            'dramatic': ['history', 'documentary', 'trailer'],
            'mysterious': ['thriller', 'investigation', 'mystery'],
            'upbeat': ['lifestyle', 'technology', 'general'],
            'romantic': ['love_story', 'wedding', 'emotional']
        }

        recommendations.extend(mood_recommendations.get(mood, ['general']))

        # 基于能量推荐
        if energy > 0.7:
            recommendations.extend(['high_energy', 'workout', 'party'])
        elif energy < 0.3:
            recommendations.extend(['background', 'ambient', 'study'])

        # 基于节拍推荐
        if tempo > 140:
            recommendations.extend(['dance', 'fast_paced'])
        elif tempo < 80:
            recommendations.extend(['slow_motion', 'contemplative'])

        return list(set(recommendations))  # 去重

    def find_suitable_bgm(self,
                          mood: str = None,
                          energy_level: str = None,
                          domain: str = None,
                          min_duration: float = 0,
                          quality_threshold: float = 0.5) -> List[BGMAnalysis]:
        """查找合适的BGM文件"""

        suitable_bgm = []

        # 获取BGM文件列表
        bgm_files = self._get_bgm_files()

        if not bgm_files:
            logger.warning(f"BGM目录为空或无可用文件: {self.bgm_folder}")
            return []

        logger.info(f"开始分析BGM文件集合: {len(bgm_files)} 个文件")

        # 分析所有BGM文件
        for file_path in bgm_files:
            analysis = self.analyze_existing_bgm(file_path)
            if not analysis:
                continue

            # 应用筛选条件
            if analysis.quality_score < quality_threshold:
                continue

            if min_duration > 0 and analysis.duration < min_duration:
                continue

            # 情绪匹配
            if mood and analysis.mood != mood:
                continue

            # 能量级别匹配
            if energy_level:
                energy_match = self._check_energy_match(analysis.energy, energy_level)
                if not energy_match:
                    continue

            # 领域匹配
            if domain and domain not in analysis.recommended_use:
                # 检查领域-情绪映射
                domain_moods = self.domain_mood_mapping.get(domain, [])
                if domain_moods and analysis.mood not in domain_moods:
                    continue

            suitable_bgm.append(analysis)

        # 按质量分数排序
        suitable_bgm.sort(key=lambda x: x.quality_score, reverse=True)

        logger.info(f"BGM筛选完成: {len(suitable_bgm)} 个文件符合条件")
        return suitable_bgm

    def _check_energy_match(self, energy: float, energy_level: str) -> bool:
        """检查能量级别匹配"""
        if energy_level == 'low':
            return energy <= 0.4
        elif energy_level == 'medium':
            return 0.3 <= energy <= 0.7
        elif energy_level == 'high':
            return energy >= 0.6

        return True

    def _get_bgm_files(self) -> List[str]:
        """获取BGM文件列表"""
        bgm_files = []

        if not os.path.exists(self.bgm_folder):
            logger.warning(f"BGM目录不存在: {self.bgm_folder}")
            return []

        supported_formats = ['.mp3', '.wav', '.m4a', '.aac', '.ogg', '.flac']

        # 递归搜索BGM文件
        for root, dirs, files in os.walk(self.bgm_folder):
            for file in files:
                if any(file.lower().endswith(ext) for ext in supported_formats):
                    file_path = os.path.join(root, file)
                    bgm_files.append(file_path)

        return bgm_files

    def create_smart_bgm_segment(self,
                                 bgm_analysis: BGMAnalysis,
                                 target_duration: float,
                                 fade_duration: float = 1.0) -> Optional[BGMSegment]:
        """创建智能BGM片段"""

        if not PYDUB_AVAILABLE:
            logger.error("无法创建BGM片段 - pydub库不可用，请安装 pip install pydub")
            return None

        try:
            # 加载音频
            audio = AudioSegment.from_file(bgm_analysis.file_path)
            audio_duration = len(audio) / 1000.0

            if audio_duration >= target_duration:
                # 选择最佳起始点
                best_start = self._find_best_start_point(bgm_analysis, target_duration)
                end_time = best_start + target_duration

                # 提取片段
                start_ms = int(best_start * 1000)
                end_ms = int(end_time * 1000)
                segment_audio = audio[start_ms:end_ms]

            else:
                # 循环播放直到达到目标时长
                loops_needed = int(target_duration / audio_duration) + 1
                segment_audio = audio * loops_needed

                # 截取到目标时长
                target_ms = int(target_duration * 1000)
                segment_audio = segment_audio[:target_ms]

                best_start = 0
                end_time = target_duration

            # 应用淡入淡出
            if fade_duration > 0:
                fade_ms = int(fade_duration * 1000)
                segment_audio = segment_audio.fade_in(fade_ms).fade_out(fade_ms)

            # 检测转场点
            transition_points = self._detect_transition_points(bgm_analysis, best_start, end_time)

            return BGMSegment(
                file_path=bgm_analysis.file_path,
                start_time=best_start,
                end_time=end_time,
                duration=target_duration,
                analysis=bgm_analysis,
                transition_points=transition_points
            )

        except Exception as e:
            logger.error(f"BGM片段创建失败: {e}")
            return None

    def _find_best_start_point(self, analysis: BGMAnalysis, target_duration: float) -> float:
        """找到最佳起始点"""

        if not LIBROSA_AVAILABLE:
            # 简化版本：避免在开头和结尾开始
            max_start = max(0, analysis.duration - target_duration)
            if max_start <= 10:
                return 0

            # 选择1/4处开始
            return min(analysis.duration * 0.25, max_start)

        try:
            # 使用librosa分析音乐结构
            y, sr = librosa.load(analysis.file_path, sr=self.sample_rate)

            # 检测节拍
            tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
            beat_times = librosa.frames_to_time(beats, sr=sr)

            # 在可能的起始点中选择最佳的
            max_start_time = analysis.duration - target_duration

            if max_start_time <= 0:
                return 0

            # 选择在节拍上的起始点
            valid_beats = beat_times[beat_times <= max_start_time]

            if len(valid_beats) > 0:
                # 选择中间部分的节拍点
                mid_index = len(valid_beats) // 3  # 从1/3处开始
                return float(valid_beats[mid_index])

            return 0

        except Exception as e:
            logger.warning(f"BGM最佳起始点检测失败，将使用默认位置: {e}")
            return 0

    def _detect_transition_points(self, analysis: BGMAnalysis, start_time: float, end_time: float) -> List[float]:
        """检测转场点"""

        if not LIBROSA_AVAILABLE:
            # 简化版本：基于节拍估算
            tempo = analysis.tempo
            beat_interval = 60.0 / tempo

            transition_points = []
            current_time = start_time

            while current_time < end_time - beat_interval:
                current_time += beat_interval * 4  # 每4拍一个转场点
                if current_time < end_time:
                    transition_points.append(current_time - start_time)

            return transition_points

        try:
            # 使用librosa检测更精确的转场点
            y, sr = librosa.load(analysis.file_path, sr=self.sample_rate,
                                 offset=start_time, duration=end_time - start_time)

            # 检测节拍
            tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
            beat_times = librosa.frames_to_time(beats, sr=sr)

            # 检测结构边界
            chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
            segments = librosa.segment.agglomerative(chroma, k=8)
            segment_times = librosa.frames_to_time(segments, sr=sr)

            # 合并节拍点和结构边界作为转场点
            transition_points = sorted(set(list(beat_times[::4]) + list(segment_times)))

            return [float(t) for t in transition_points if 1.0 <= t <= (end_time - start_time - 1.0)]

        except Exception as e:
            logger.warning(f"BGM转场点检测失败，将使用基础节拍点: {e}")
            return []

    def process_smart_bgm(self,
                          target_duration: float,
                          mood: str = None,
                          energy_level: str = None,
                          domain: str = None,
                          output_path: str = None) -> Optional[str]:
        """处理智能BGM生成"""

        logger.info(f"智能BGM生成开始 - 时长:{target_duration:.1f}s 情绪:{mood or '自动'} 能量:{energy_level or '自动'} 领域:{domain or '通用'}")

        # 查找合适的BGM
        suitable_bgm = self.find_suitable_bgm(
            mood=mood,
            energy_level=energy_level,
            domain=domain,
            min_duration=min(target_duration * 0.3, 30),  # 至少要有目标时长的30%或30秒
            quality_threshold=0.4
        )

        if not suitable_bgm:
            logger.warning("BGM选择失败 - 当前库中无符合条件的音频文件")
            return None

        # 选择最佳BGM
        selected_bgm = suitable_bgm[0]
        logger.info(f"BGM选择成功: {os.path.basename(selected_bgm.file_path)} (情绪:{selected_bgm.mood} 能量:{selected_bgm.energy:.2f} 质量:{selected_bgm.quality_score:.2f})")

        # 生成输出路径
        if not output_path:
            timestamp = int(time.time())
            output_filename = f"smart_bgm_{selected_bgm.mood}_{timestamp}.mp3"
            output_path = os.path.join(
                os.path.dirname(selected_bgm.file_path),
                '../generated',
                output_filename
            )
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # 创建BGM片段
        segment = self.create_smart_bgm_segment(selected_bgm, target_duration)

        if not segment:
            logger.warning("BGM片段创建失败，无法生成智能BGM")
            return None

        # 导出处理后的BGM
        try:
            if not PYDUB_AVAILABLE:
                logger.warning("pydub库不可用 - 返回原始BGM文件")
                return selected_bgm.file_path

            # 重新加载和处理音频
            audio = AudioSegment.from_file(selected_bgm.file_path)

            if selected_bgm.duration >= target_duration:
                # 提取片段
                start_ms = int(segment.start_time * 1000)
                end_ms = int(segment.end_time * 1000)
                processed_audio = audio[start_ms:end_ms]
            else:
                # 循环播放
                loops_needed = int(target_duration / selected_bgm.duration) + 1
                processed_audio = audio * loops_needed
                target_ms = int(target_duration * 1000)
                processed_audio = processed_audio[:target_ms]

            # 应用淡入淡出
            fade_duration = min(1.0, target_duration * 0.05)  # 5%的时长或1秒
            fade_ms = int(fade_duration * 1000)
            processed_audio = processed_audio.fade_in(fade_ms).fade_out(fade_ms)

            # 音量标准化
            processed_audio = processed_audio.normalize()

            # 导出
            processed_audio.export(output_path, format="mp3", bitrate="192k")

            logger.info(f"智能BGM生成完成: {os.path.basename(output_path)}")
            return output_path

        except Exception as e:
            logger.error(f"BGM文件导出失败: {e}")
            logger.debug(f"导出错误详情: {traceback.format_exc()}")
            return selected_bgm.file_path  # 返回原始文件作为备选

    def batch_analyze_bgm_folder(self, folder_path: str = None) -> Dict[str, BGMAnalysis]:
        """批量分析BGM文件夹"""

        if not folder_path:
            folder_path = self.bgm_folder

        if not os.path.exists(folder_path):
            logger.warning(f"BGM批量分析失败 - 目录不存在: {folder_path}")
            return {}

        bgm_files = self._get_bgm_files()
        results = {}

        logger.info(f"BGM批量分析开始: {len(bgm_files)} 个文件")

        for i, file_path in enumerate(bgm_files, 1):
            logger.debug(f"批量分析进度: {i}/{len(bgm_files)} - {os.path.basename(file_path)}")

            analysis = self.analyze_existing_bgm(file_path)
            if analysis:
                results[file_path] = analysis

        logger.info(f"BGM批量分析完成: {len(results)}/{len(bgm_files)} 文件分析成功")
        return results

    def generate_bgm_report(self) -> str:
        """生成BGM分析报告"""

        report_lines = []
        report_lines.append("=== BGM智能分析报告 ===\n")

        # 统计信息
        analyses = self.batch_analyze_bgm_folder()

        if not analyses:
            report_lines.append("未找到可分析的BGM文件\n")
            return "\n".join(report_lines)

        # 基本统计
        total_files = len(analyses)
        total_duration = sum(a.duration for a in analyses.values())
        avg_quality = sum(a.quality_score for a in analyses.values()) / total_files

        report_lines.append(f"文件总数: {total_files}")
        report_lines.append(f"总时长: {total_duration / 60:.1f} 分钟")
        report_lines.append(f"平均质量: {avg_quality:.2f}")
        report_lines.append("")

        # 情绪分布
        mood_counts = {}
        for analysis in analyses.values():
            mood = analysis.mood
            mood_counts[mood] = mood_counts.get(mood, 0) + 1

        report_lines.append("情绪分布:")
        for mood, count in sorted(mood_counts.items()):
            percentage = (count / total_files) * 100
            report_lines.append(f"  {mood}: {count} 个 ({percentage:.1f}%)")
        report_lines.append("")

        # 能量分布
        high_energy = sum(1 for a in analyses.values() if a.energy > 0.6)
        medium_energy = sum(1 for a in analyses.values() if 0.3 <= a.energy <= 0.6)
        low_energy = sum(1 for a in analyses.values() if a.energy < 0.3)

        report_lines.append("能量分布:")
        report_lines.append(f"  高能量 (>0.6): {high_energy} 个")
        report_lines.append(f"  中能量 (0.3-0.6): {medium_energy} 个")
        report_lines.append(f"  低能量 (<0.3): {low_energy} 个")
        report_lines.append("")

        # 推荐改进
        report_lines.append("建议:")
        if mood_counts.get('calm', 0) / total_files < 0.2:
            report_lines.append("- 建议增加更多平静类型的BGM")
        if mood_counts.get('energetic', 0) / total_files < 0.2:
            report_lines.append("- 建议增加更多高能量类型的BGM")
        if avg_quality < 0.6:
            report_lines.append("- 建议提升BGM文件质量")

        return "\n".join(report_lines)


# 便捷函数
def quick_bgm_analysis(bgm_folder: str = 'bgm') -> SmartAudioProcessor:
    """快速BGM分析"""
    processor = SmartAudioProcessor({'bgm_folder': bgm_folder})
    analyses = processor.batch_analyze_bgm_folder()

    logger.info(f"BGM快速分析完成: 发现 {len(analyses)} 个有效文件")

    # 显示报告
    report = processor.generate_bgm_report()
    logger.info(f"BGM分析报告:\n{report}")

    return processor


if __name__ == "__main__":
    # 测试代码
    processor = quick_bgm_analysis()