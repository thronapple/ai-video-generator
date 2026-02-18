#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
智能视频片段提取器模块
支持场景检测、精彩片段识别、关键词匹配等功能
"""

import cv2
import numpy as np
import os
import time
import traceback
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
import json
from logger_config import get_logger

logger = get_logger(__name__)

# 尝试导入可选依赖
try:
    from scenedetect import detect, ContentDetector, ThresholdDetector

    HAS_SCENEDETECT = True
except ImportError:
    HAS_SCENEDETECT = False
    logger.warning("警告: scenedetect未安装，将使用简化的场景检测算法")

try:
    import librosa

    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False
    logger.warning("警告: librosa未安装，音频分析功能将受限")

try:
    import easyocr

    HAS_OCR = True
except ImportError:
    HAS_OCR = False
    logger.warning("警告: easyocr未安装，文字识别功能将不可用")


@dataclass
class VideoClip:
    """视频片段数据类"""
    video_path: str
    start_time: float
    end_time: float
    duration: float
    score: float
    clip_type: str  # 'highlight', 'scene', 'keyword_match', 'game_event'
    metadata: Dict[str, Any]

    @property
    def start_frame(self) -> int:
        """获取开始帧数"""
        return int(self.start_time * self.metadata.get('fps', 30))

    @property
    def end_frame(self) -> int:
        """获取结束帧数"""
        return int(self.end_time * self.metadata.get('fps', 30))


@dataclass
class ExtractionCriteria:
    """提取条件配置"""
    min_duration: float = 2.0  # 最小片段时长（秒）
    max_duration: float = 15.0  # 最大片段时长（秒）
    target_duration: float = 60.0  # 目标总时长（秒）
    motion_preference: str = "medium"  # 运动偏好: low, medium, high
    quality_threshold: float = 0.5  # 质量阈值
    max_clips: int = 10  # 最大片段数量
    enable_audio_analysis: bool = True  # 是否启用音频分析
    enable_face_detection: bool = False  # 是否启用人脸检测
    keywords: List[str] = None  # 关键词列表

    def __post_init__(self):
        if self.keywords is None:
            self.keywords = []


class BaseClipExtractor(ABC):
    """片段提取器基类"""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.cache_dir = self.config.get('cache_dir', 'cache/analysis')
        os.makedirs(self.cache_dir, exist_ok=True)

    @abstractmethod
    def extract_clips(self, video_path: str, criteria: ExtractionCriteria) -> List[VideoClip]:
        """提取视频片段"""
        pass

    def _get_video_info(self, video_path: str) -> Dict[str, Any]:
        """获取视频基本信息"""
        try:
            logger.debug(f"分析视频文件: {os.path.basename(video_path)}")
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"无法打开视频文件: {video_path}")

            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = frame_count / fps if fps > 0 else 0

            cap.release()
            
            video_info = {
                'fps': fps,
                'frame_count': frame_count,
                'width': width,
                'height': height,
                'duration': duration,
                'aspect_ratio': width / height if height > 0 else 1.0
            }
            
            logger.debug(f"视频信息: {width}x{height}, {fps:.1f}fps, {duration:.2f}秒")
            return video_info
        except Exception as e:
            logger.error(f"获取视频信息失败: {e}")
            return {}


class SceneBasedExtractor(BaseClipExtractor):
    """基于场景检测的提取器"""

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(config)
        self.scene_threshold = config.get('scene_threshold', 30.0)

    def extract_clips(self, video_path: str, criteria: ExtractionCriteria) -> List[VideoClip]:
        """基于场景检测提取片段"""
        import time
        start_time = time.time()
        
        try:
            logger.info(f"开始场景检测: {os.path.basename(video_path)}")
            logger.debug(f"提取条件 - 最小时长: {criteria.min_duration}s, 最大时长: {criteria.max_duration}s")
            logger.debug(f"目标总时长: {criteria.target_duration}s, 运动偏好: {criteria.motion_preference}")

            # 获取视频信息
            logger.debug("获取视频基本信息")
            video_info = self._get_video_info(video_path)
            if not video_info:
                logger.error("无法获取视频信息")
                return []

            # 检测场景
            logger.debug("开始检测场景边界")
            scenes = self._detect_scenes(video_path)
            if not scenes:
                logger.warning("未检测到场景边界，使用默认分割")
                return self._create_default_clips(video_path, video_info, criteria)

            logger.info(f"检测到 {len(scenes)} 个场景")

            # 评分和筛选场景
            logger.debug("开始为场景评分")
            scored_scenes = self._score_scenes(video_path, scenes, criteria, video_info)
            logger.debug(f"评分完成，有效场景: {len(scored_scenes)} 个")

            # 选择最佳片段
            logger.debug("选择最佳片段")
            selected_clips = self._select_best_clips(scored_scenes, criteria, video_info)
            
            elapsed_time = time.time() - start_time
            logger.info(f"场景检测完成，选择了 {len(selected_clips)} 个片段 (耗时: {elapsed_time:.2f}秒)")
            return selected_clips

        except Exception as e:
            logger.error(f"场景检测出错: {e}")
            traceback.print_exc()
            return []

    def _detect_scenes(self, video_path: str) -> List[Tuple[float, float]]:
        """检测场景边界"""
        if HAS_SCENEDETECT:
            logger.debug("使用scenedetect库进行场景检测")
            return self._scenedetect_analysis(video_path)
        else:
            logger.debug("使用简化场景检测算法")
            return self._simple_scene_detection(video_path)

    def _scenedetect_analysis(self, video_path: str) -> List[Tuple[float, float]]:
        """使用scenedetect库进行场景检测"""
        import time
        start_time = time.time()
        
        try:
            logger.debug(f"场景检测阈值: {self.scene_threshold}")
            scene_list = detect(video_path, ContentDetector(threshold=self.scene_threshold))
            scenes = []

            for i, scene in enumerate(scene_list):
                start_time = scene.start_time
                end_time = scene.end_time

                # 转换为秒
                start_seconds = start_time.total_seconds()
                end_seconds = end_time.total_seconds()

                scenes.append((start_seconds, end_seconds))

            elapsed_time = time.time() - start_time
            logger.debug(f"scenedetect分析完成: {len(scenes)} 个场景 (耗时: {elapsed_time:.2f}秒)")
            return scenes
        except Exception as e:
            logger.error(f"scenedetect分析失败: {e}")
            return self._simple_scene_detection(video_path)

    def _simple_scene_detection(self, video_path: str) -> List[Tuple[float, float]]:
        """简化的场景检测算法"""
        import time
        start_time = time.time()
        
        try:
            logger.debug("启动简化场景检测算法")
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return []

            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            scenes = []
            prev_frame = None
            scene_start = 0
            threshold = 0.3  # 场景变化阈值

            # 每隔30帧检测一次（约1秒）
            step = max(1, int(fps))

            for frame_num in range(0, frame_count, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()

                if not ret:
                    break

                # 转换为灰度图并缩放以提高速度
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (160, 90))

                if prev_frame is not None:
                    # 计算帧差异
                    diff = cv2.absdiff(prev_frame, gray)
                    diff_ratio = np.mean(diff) / 255.0

                    # 检测场景切换
                    if diff_ratio > threshold:
                        current_time = frame_num / fps
                        if current_time - scene_start > 2.0:  # 场景至少2秒
                            scenes.append((scene_start, current_time))
                            scene_start = current_time

                prev_frame = gray

            # 添加最后一个场景
            final_time = frame_count / fps
            if final_time - scene_start > 2.0:
                scenes.append((scene_start, final_time))

            cap.release()
            
            elapsed_time = time.time() - start_time
            logger.debug(f"简化场景检测完成: {len(scenes)} 个场景 (耗时: {elapsed_time:.2f}秒)")
            return scenes

        except Exception as e:
            logger.error(f"简化场景检测失败: {e}")
            return []

    def _score_scenes(self, video_path: str, scenes: List[Tuple[float, float]],
                      criteria: ExtractionCriteria, video_info: Dict) -> List[Tuple[Tuple[float, float], float]]:
        """为场景评分"""
        import time
        start_time = time.time()
        logger.debug(f"开始为 {len(scenes)} 个场景评分")
        
        scored_scenes = []

        for scene_start, scene_end in scenes:
            duration = scene_end - scene_start

            # 跳过太短或太长的场景
            if duration < criteria.min_duration or duration > criteria.max_duration:
                continue

            score = 0.0

            # 1. 时长评分（中等时长得分更高）
            ideal_duration = (criteria.min_duration + criteria.max_duration) / 2
            duration_score = 1.0 - abs(duration - ideal_duration) / ideal_duration
            score += duration_score * 0.3

            # 2. 运动强度评分
            motion_score = self._calculate_motion_score(video_path, scene_start, scene_end, criteria.motion_preference)
            score += motion_score * 0.4

            # 3. 视觉质量评分
            quality_score = self._calculate_visual_quality(video_path, scene_start, scene_end)
            score += quality_score * 0.3

            # 确保分数在0-1范围内
            score = max(0.0, min(1.0, score))

            if score >= criteria.quality_threshold:
                scored_scenes.append(((scene_start, scene_end), score))

        elapsed_time = time.time() - start_time
        logger.debug(f"场景评分完成: {len(scored_scenes)} 个有效场景 (耗时: {elapsed_time:.2f}秒)")
        return scored_scenes

    def _calculate_motion_score(self, video_path: str, start_time: float, end_time: float,
                                motion_preference: str) -> float:
        """计算运动强度评分"""
        try:
            logger.debug(f"计算运动评分: {start_time:.2f}s-{end_time:.2f}s")
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)

            start_frame = int(start_time * fps)
            end_frame = int(end_time * fps)

            motion_values = []
            prev_gray = None

            # 每隔5帧采样一次
            for frame_num in range(start_frame, end_frame, 5):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()

                if not ret:
                    break

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(gray, (160, 90))

                if prev_gray is not None:
                    # 计算光流
                    flow = cv2.calcOpticalFlowPyrLK(
                        prev_gray, gray,
                        np.array([[80, 45]], dtype=np.float32),  # 中心点
                        None
                    )[1]

                    if flow is not None and len(flow) > 0:
                        motion = np.linalg.norm(flow[0] - np.array([80, 45]))
                        motion_values.append(motion)

                prev_gray = gray

            cap.release()

            if not motion_values:
                return 0.5

            avg_motion = np.mean(motion_values)
            logger.debug(f"平均运动强度: {avg_motion:.2f}, 偏好: {motion_preference}")

            # 根据运动偏好调整评分
            if motion_preference == "low":
                # 低运动偏好：运动越少分数越高
                score = max(0.0, 1.0 - avg_motion / 50.0)
            elif motion_preference == "high":
                # 高运动偏好：运动越多分数越高
                score = min(1.0, avg_motion / 30.0)
            else:
                # 中等运动偏好：适中运动得分最高
                ideal_motion = 20.0
                score = max(0.0, 1.0 - abs(avg_motion - ideal_motion) / ideal_motion)
            
            logger.debug(f"运动评分: {score:.3f}")
            return score

        except Exception as e:
            logger.warning(f"计算运动评分失败: {e}")
            return 0.5

    def _calculate_visual_quality(self, video_path: str, start_time: float, end_time: float) -> float:
        """计算视觉质量评分"""
        try:
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)

            start_frame = int(start_time * fps)
            end_frame = int(end_time * fps)

            quality_scores = []

            # 采样几帧进行质量评估
            sample_frames = np.linspace(start_frame, end_frame, min(5, end_frame - start_frame))

            for frame_num in sample_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_num))
                ret, frame = cap.read()

                if not ret:
                    continue

                # 转换为灰度图
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                # 计算清晰度（拉普拉斯方差）
                laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

                # 计算对比度
                contrast = gray.std()

                # 计算亮度分布
                hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
                brightness_uniformity = 1.0 - np.std(hist) / np.mean(hist)

                # 综合质量评分
                quality = (
                        min(1.0, laplacian_var / 1000.0) * 0.4 +  # 清晰度
                        min(1.0, contrast / 80.0) * 0.4 +  # 对比度
                        brightness_uniformity * 0.2  # 亮度均匀性
                )

                quality_scores.append(quality)

            cap.release()

            return np.mean(quality_scores) if quality_scores else 0.5

        except Exception as e:
            logger.warning(f"计算视觉质量失败: {e}")
            return 0.5

    def _select_best_clips(self, scored_scenes: List[Tuple[Tuple[float, float], float]],
                           criteria: ExtractionCriteria, video_info: Dict) -> List[VideoClip]:
        """选择最佳片段"""
        # 按分数排序
        scored_scenes.sort(key=lambda x: x[1], reverse=True)

        selected_clips = []
        total_duration = 0

        for (start_time, end_time), score in scored_scenes:
            duration = end_time - start_time

            # 检查是否超过目标时长
            if total_duration + duration > criteria.target_duration:
                # 如果添加这个片段会超过目标时长，尝试截取
                remaining_time = criteria.target_duration - total_duration
                if remaining_time >= criteria.min_duration:
                    end_time = start_time + remaining_time
                    duration = remaining_time
                else:
                    break

            # 检查是否达到最大片段数
            if len(selected_clips) >= criteria.max_clips:
                break

            clip = VideoClip(
                video_path=video_info.get('path', ''),
                start_time=start_time,
                end_time=end_time,
                duration=duration,
                score=score,
                clip_type='scene',
                metadata=video_info
            )

            selected_clips.append(clip)
            total_duration += duration

            # 如果达到目标时长，停止
            if total_duration >= criteria.target_duration:
                break

        return selected_clips

    def _create_default_clips(self, video_path: str, video_info: Dict,
                              criteria: ExtractionCriteria) -> List[VideoClip]:
        """创建默认片段（当场景检测失败时）"""
        duration = video_info.get('duration', 0)
        if duration <= 0:
            return []

        clips = []
        segment_duration = min(criteria.max_duration, duration / 3)  # 分成3段

        for i in range(3):
            start_time = i * segment_duration
            end_time = min(start_time + segment_duration, duration)

            if end_time - start_time >= criteria.min_duration:
                clip = VideoClip(
                    video_path=video_path,
                    start_time=start_time,
                    end_time=end_time,
                    duration=end_time - start_time,
                    score=0.5,  # 默认评分
                    clip_type='default',
                    metadata=video_info
                )
                clips.append(clip)

        return clips


class KeywordBasedExtractor(BaseClipExtractor):
    """基于关键词的提取器"""

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(config)
        self.ocr_reader = None
        if HAS_OCR:
            try:
                self.ocr_reader = easyocr.Reader(['ch_sim', 'en'])
            except Exception as e:
                logger.error(f"OCR初始化失败: {e}")

    def extract_clips(self, video_path: str, criteria: ExtractionCriteria) -> List[VideoClip]:
        """基于关键词提取片段"""
        import time
        start_time = time.time()
        
        if not criteria.keywords or not self.ocr_reader:
            logger.warning("没有关键词或OCR不可用，跳过关键词提取")
            return []

        try:
            logger.info(f"开始关键词提取: {criteria.keywords}")
            logger.debug(f"视频文件: {os.path.basename(video_path)}")

            video_info = self._get_video_info(video_path)
            video_info['path'] = video_path

            # 检测包含关键词的时间点
            keyword_moments = self._detect_keyword_moments(video_path, criteria.keywords, video_info)

            # 创建围绕关键词的片段
            clips = self._create_keyword_clips(keyword_moments, criteria, video_info)

            elapsed_time = time.time() - start_time
            logger.info(f"关键词提取完成: 创建了 {len(clips)} 个片段 (耗时: {elapsed_time:.2f}秒)")
            return clips

        except Exception as e:
            logger.error(f"关键词提取出错: {e}")
            traceback.print_exc()
            return []

    def _detect_keyword_moments(self, video_path: str, keywords: List[str],
                                video_info: Dict) -> List[Tuple[float, str]]:
        """检测包含关键词的时间点"""
        import time
        start_time = time.time()
        logger.debug(f"开始OCR关键词检测: {keywords}")
        
        keyword_moments = []

        try:
            cap = cv2.VideoCapture(video_path)
            fps = video_info.get('fps', 30)
            frame_count = video_info.get('frame_count', 0)

            # 每隔2秒检测一次
            step = int(fps * 2)

            for frame_num in range(0, frame_count, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()

                if not ret:
                    break

                # OCR识别文字
                try:
                    results = self.ocr_reader.readtext(frame)

                    for (bbox, text, confidence) in results:
                        if confidence > 0.7:  # 置信度阈值
                            # 检查是否包含关键词
                            for keyword in keywords:
                                if keyword.lower() in text.lower():
                                    timestamp = frame_num / fps
                                    keyword_moments.append((timestamp, keyword))
                                    logger.info(f"在 {timestamp:.2f}s 发现关键词: {keyword}")
                                    break
                except Exception as e:
                    # OCR可能失败，继续处理下一帧
                    continue

            cap.release()
            
            elapsed_time = time.time() - start_time
            logger.debug(f"OCR检测完成: 找到 {len(keyword_moments)} 个关键词时刻 (耗时: {elapsed_time:.2f}秒)")

        except Exception as e:
            logger.warning(f"关键词检测失败: {e}")

        return keyword_moments

    def _create_keyword_clips(self, keyword_moments: List[Tuple[float, str]],
                              criteria: ExtractionCriteria, video_info: Dict) -> List[VideoClip]:
        """基于关键词时间点创建片段"""
        clips = []
        duration = video_info.get('duration', 0)

        for timestamp, keyword in keyword_moments:
            # 创建围绕关键词时间点的片段
            clip_duration = min(criteria.max_duration, 10.0)  # 默认10秒片段

            start_time = max(0, timestamp - clip_duration / 2)
            end_time = min(duration, start_time + clip_duration)

            # 确保片段长度符合要求
            if end_time - start_time >= criteria.min_duration:
                clip = VideoClip(
                    video_path=video_info['path'],
                    start_time=start_time,
                    end_time=end_time,
                    duration=end_time - start_time,
                    score=0.8,  # 关键词匹配的片段给较高分数
                    clip_type='keyword_match',
                    metadata={
                        **video_info,
                        'matched_keyword': keyword,
                        'keyword_timestamp': timestamp
                    }
                )
                clips.append(clip)

        return clips


class GameClipExtractor(BaseClipExtractor):
    """游戏视频专用提取器"""

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(config)
        self.game_type = config.get('game_type', 'general')
        self.kill_keywords = ['击杀', 'KILL', 'Eliminated', '淘汰', 'KO']
        self.victory_keywords = ['胜利', 'VICTORY', 'WIN', '获胜']

        # 初始化OCR
        self.ocr_reader = None
        if HAS_OCR:
            try:
                self.ocr_reader = easyocr.Reader(['ch_sim', 'en'])
            except Exception as e:
                logger.error(f"游戏OCR初始化失败: {e}")

    def extract_clips(self, video_path: str, criteria: ExtractionCriteria) -> List[VideoClip]:
        """提取游戏精彩片段"""
        import time
        start_time = time.time()
        
        try:
            logger.info(f"开始游戏视频分析: {os.path.basename(video_path)}")
            logger.debug(f"游戏类型: {self.game_type}")
            logger.debug(f"击杀关键词: {self.kill_keywords}")
            logger.debug(f"胜利关键词: {self.victory_keywords}")

            video_info = self._get_video_info(video_path)
            video_info['path'] = video_path

            clips = []

            # 1. 检测击杀时刻
            kill_clips = self._extract_kill_moments(video_path, video_info, criteria)
            clips.extend(kill_clips)

            # 2. 检测胜利时刻
            victory_clips = self._extract_victory_moments(video_path, video_info, criteria)
            clips.extend(victory_clips)

            # 3. 检测高动作强度片段
            action_clips = self._extract_action_moments(video_path, video_info, criteria)
            clips.extend(action_clips)

            # 去重和排序
            clips = self._deduplicate_clips(clips)
            clips.sort(key=lambda x: x.score, reverse=True)

            # 限制数量
            clips = clips[:criteria.max_clips]

            elapsed_time = time.time() - start_time
            logger.info(f"游戏视频分析完成: 提取了 {len(clips)} 个精彩片段 (耗时: {elapsed_time:.2f}秒)")
            
            # 统计不同类型片段
            clip_types = {}
            for clip in clips:
                event_type = clip.metadata.get('event_type', 'unknown')
                clip_types[event_type] = clip_types.get(event_type, 0) + 1
            logger.debug(f"片段类型统计: {clip_types}")
            
            return clips

        except Exception as e:
            logger.error(f"游戏视频提取出错: {e}")
            traceback.print_exc()
            return []

    def _extract_kill_moments(self, video_path: str, video_info: Dict,
                              criteria: ExtractionCriteria) -> List[VideoClip]:
        """提取击杀时刻"""
        if not self.ocr_reader:
            return []

        kill_moments = []

        try:
            cap = cv2.VideoCapture(video_path)
            fps = video_info.get('fps', 30)
            frame_count = video_info.get('frame_count', 0)

            # 每隔0.5秒检测一次
            step = int(fps * 0.5)

            for frame_num in range(0, frame_count, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()

                if not ret:
                    break

                # 只检测屏幕上半部分（通常击杀提示在这里）
                height = frame.shape[0]
                roi = frame[:height // 2, :]

                try:
                    results = self.ocr_reader.readtext(roi)

                    for (bbox, text, confidence) in results:
                        if confidence > 0.6:
                            for keyword in self.kill_keywords:
                                if keyword.lower() in text.lower():
                                    timestamp = frame_num / fps
                                    kill_moments.append(timestamp)
                                    logger.info(f"检测到击杀时刻: {timestamp:.2f}s - {text}")
                                    break
                except:
                    continue

            cap.release()

        except Exception as e:
            logger.error(f"击杀时刻检测失败: {e}")

        # 创建围绕击杀时刻的片段
        clips = []
        duration = video_info.get('duration', 0)

        for timestamp in kill_moments:
            # 击杀前2秒到后3秒
            start_time = max(0, timestamp - 2.0)
            end_time = min(duration, timestamp + 3.0)

            if end_time - start_time >= criteria.min_duration:
                clip = VideoClip(
                    video_path=video_path,
                    start_time=start_time,
                    end_time=end_time,
                    duration=end_time - start_time,
                    score=0.9,  # 击杀时刻高分
                    clip_type='game_event',
                    metadata={
                        **video_info,
                        'event_type': 'kill',
                        'event_timestamp': timestamp
                    }
                )
                clips.append(clip)

        return clips

    def _extract_victory_moments(self, video_path: str, video_info: Dict,
                                 criteria: ExtractionCriteria) -> List[VideoClip]:
        """提取胜利时刻"""
        if not self.ocr_reader:
            return []

        victory_moments = []

        try:
            cap = cv2.VideoCapture(video_path)
            fps = video_info.get('fps', 30)
            frame_count = video_info.get('frame_count', 0)

            # 主要检测视频后半段
            start_frame = int(frame_count * 0.7)
            step = int(fps * 1.0)  # 每秒检测一次

            for frame_num in range(start_frame, frame_count, step):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()

                if not ret:
                    break

                try:
                    results = self.ocr_reader.readtext(frame)

                    for (bbox, text, confidence) in results:
                        if confidence > 0.7:
                            for keyword in self.victory_keywords:
                                if keyword.lower() in text.lower():
                                    timestamp = frame_num / fps
                                    victory_moments.append(timestamp)
                                    logger.info(f"检测到胜利时刻: {timestamp:.2f}s - {text}")
                                    break
                except:
                    continue

            cap.release()

        except Exception as e:
            logger.error(f"胜利时刻检测失败: {e}")

        # 创建胜利片段
        clips = []
        duration = video_info.get('duration', 0)

        for timestamp in victory_moments:
            # 胜利前5秒到后2秒
            start_time = max(0, timestamp - 5.0)
            end_time = min(duration, timestamp + 2.0)

            if end_time - start_time >= criteria.min_duration:
                clip = VideoClip(
                    video_path=video_path,
                    start_time=start_time,
                    end_time=end_time,
                    duration=end_time - start_time,
                    score=0.95,  # 胜利时刻最高分
                    clip_type='game_event',
                    metadata={
                        **video_info,
                        'event_type': 'victory',
                        'event_timestamp': timestamp
                    }
                )
                clips.append(clip)

        return clips

    def _extract_action_moments(self, video_path: str, video_info: Dict,
                                criteria: ExtractionCriteria) -> List[VideoClip]:
        """提取高动作强度片段"""
        try:
            cap = cv2.VideoCapture(video_path)
            fps = video_info.get('fps', 30)
            frame_count = video_info.get('frame_count', 0)

            # 分析整个视频的运动强度
            window_size = int(fps * 3)  # 3秒窗口
            motion_windows = []

            for start_frame in range(0, frame_count - window_size, window_size // 2):
                end_frame = start_frame + window_size
                motion_score = self._calculate_window_motion(cap, start_frame, end_frame, fps)

                start_time = start_frame / fps
                end_time = end_frame / fps

                motion_windows.append((start_time, end_time, motion_score))

            cap.release()

            # 选择运动强度最高的片段
            motion_windows.sort(key=lambda x: x[2], reverse=True)

            clips = []
            for start_time, end_time, motion_score in motion_windows[:3]:  # 最多3个高动作片段
                if motion_score > 0.7:  # 动作强度阈值
                    clip = VideoClip(
                        video_path=video_path,
                        start_time=start_time,
                        end_time=end_time,
                        duration=end_time - start_time,
                        score=motion_score * 0.8,  # 动作片段评分
                        clip_type='game_event',
                        metadata={
                            **video_info,
                            'event_type': 'action',
                            'motion_score': motion_score
                        }
                    )
                    clips.append(clip)

            return clips

        except Exception as e:
            logger.error(f"高动作片段提取失败: {e}")
            return []

    def _calculate_window_motion(self, cap: cv2.VideoCapture, start_frame: int,
                                 end_frame: int, fps: float) -> float:
        """计算时间窗口内的运动强度"""
        try:
            motion_values = []
            prev_gray = None

            # 每隔5帧采样
            for frame_num in range(start_frame, end_frame, 5):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()

                if not ret:
                    break

                # 缩放以提高速度
                frame = cv2.resize(frame, (320, 180))
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                if prev_gray is not None:
                    # 计算帧间差异
                    diff = cv2.absdiff(prev_gray, gray)
                    motion = np.mean(diff) / 255.0
                    motion_values.append(motion)

                prev_gray = gray

            return np.mean(motion_values) if motion_values else 0.0

        except Exception as e:
            return 0.0

    def _deduplicate_clips(self, clips: List[VideoClip]) -> List[VideoClip]:
        """去除重叠的片段"""
        if not clips:
            return clips

        # 按开始时间排序
        clips.sort(key=lambda x: x.start_time)

        deduplicated = [clips[0]]

        for clip in clips[1:]:
            last_clip = deduplicated[-1]

            # 检查是否重叠
            if clip.start_time < last_clip.end_time:
                # 如果新片段评分更高，替换
                if clip.score > last_clip.score:
                    deduplicated[-1] = clip
                # 否则跳过
            else:
                deduplicated.append(clip)

        return deduplicated


class IntelligentClipExtractor:
    """智能片段提取器主类"""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}

        # 初始化不同类型的提取器
        self.scene_extractor = SceneBasedExtractor(self.config)
        self.keyword_extractor = KeywordBasedExtractor(self.config)
        self.game_extractor = GameClipExtractor(self.config)

        # 懒加载: AI智能提取器
        self._smart_extractor_manager = None

    @property
    def smart_extractor(self):
        """获取智能提取器管理器（懒加载）"""
        if self._smart_extractor_manager is None:
            try:
                from smart_extractors import (
                    SmolVLM2Extractor,
                    FunClipExtractor,
                    ResultFusion,
                    SmartExtractorConfig,
                    load_config,
                    ExtractionRequest,
                )
                from smart_extractors.config import SmolVLM2Config, FunClipConfig, FusionConfig

                # 从配置加载
                smart_config = self.config.get('smart_extraction', {})

                self._smart_extractor_manager = {
                    'smolvlm': None,
                    'funclip': None,
                    'fusion': None,
                    'config': smart_config,
                    'initialized': False
                }
                logger.info("智能提取器管理器已创建（懒加载）")
            except ImportError as e:
                logger.warning(f"smart_extractors模块不可用: {e}")
                self._smart_extractor_manager = {'error': str(e)}

        return self._smart_extractor_manager

    def _init_smart_extractors(self):
        """初始化智能提取器"""
        if self.smart_extractor.get('initialized') or self.smart_extractor.get('error'):
            return

        try:
            from smart_extractors import (
                SmolVLM2Extractor,
                FunClipExtractor,
                ResultFusion,
            )
            from smart_extractors.config import SmolVLM2Config, FunClipConfig, FusionConfig

            smart_config = self.smart_extractor['config']

            # 初始化SmolVLM2
            if smart_config.get('smolvlm', {}).get('enabled', True):
                smolvlm_cfg = SmolVLM2Config(**smart_config.get('smolvlm', {}))
                self.smart_extractor['smolvlm'] = SmolVLM2Extractor(smolvlm_cfg)
                logger.info("SmolVLM2提取器已初始化")

            # 初始化FunClip
            if smart_config.get('funclip', {}).get('enabled', True):
                funclip_cfg = FunClipConfig(**smart_config.get('funclip', {}))
                self.smart_extractor['funclip'] = FunClipExtractor(funclip_cfg)
                logger.info("FunClip提取器已初始化")

            # 初始化融合器
            fusion_cfg = FusionConfig(**smart_config.get('fusion', {}))
            self.smart_extractor['fusion'] = ResultFusion(fusion_cfg)

            self.smart_extractor['initialized'] = True
            logger.info("智能提取器初始化完成")

        except Exception as e:
            logger.error(f"智能提取器初始化失败: {e}")
            self.smart_extractor['error'] = str(e)

    def extract_highlights(self, video_path: str, criteria: ExtractionCriteria = None,
                           extraction_modes: List[str] = None) -> List[VideoClip]:
        """
        智能提取精彩片段

        Args:
            video_path: 视频文件路径
            criteria: 提取条件
            extraction_modes: 提取模式列表 ['scene', 'keyword', 'game']

        Returns:
            提取的视频片段列表
        """
        import time
        start_time = time.time()
        
        if criteria is None:
            criteria = ExtractionCriteria()

        if extraction_modes is None:
            extraction_modes = ['scene']

        try:
            logger.info(f"\n开始智能提取视频片段: {os.path.basename(video_path)}")
            logger.info(f"提取模式: {extraction_modes}")
            logger.info(f"目标时长: {criteria.target_duration}秒")
            logger.debug(f"质量阈值: {criteria.quality_threshold}, 最大片段数: {criteria.max_clips}")

            all_clips = []

            # 根据模式选择提取器
            for mode in extraction_modes:
                if mode == 'scene':
                    clips = self.scene_extractor.extract_clips(video_path, criteria)
                    all_clips.extend(clips)
                    logger.info(f"场景提取: {len(clips)} 个片段")

                elif mode == 'keyword' and criteria.keywords:
                    clips = self.keyword_extractor.extract_clips(video_path, criteria)
                    all_clips.extend(clips)
                    logger.info(f"关键词提取: {len(clips)} 个片段")

                elif mode == 'game':
                    clips = self.game_extractor.extract_clips(video_path, criteria)
                    all_clips.extend(clips)
                    logger.info(f"游戏事件提取: {len(clips)} 个片段")

                elif mode == 'smolvlm':
                    clips = self._extract_with_smolvlm(video_path, criteria)
                    all_clips.extend(clips)
                    logger.info(f"SmolVLM2提取: {len(clips)} 个片段")

                elif mode == 'funclip':
                    clips = self._extract_with_funclip(video_path, criteria)
                    all_clips.extend(clips)
                    logger.info(f"FunClip提取: {len(clips)} 个片段")

                elif mode == 'smart':
                    clips = self._extract_smart(video_path, criteria)
                    all_clips.extend(clips)
                    logger.info(f"智能融合提取: {len(clips)} 个片段")

            # 去重和优化
            logger.debug(f"开始优化片段选择，初始片段: {len(all_clips)} 个")
            final_clips = self._optimize_clip_selection(all_clips, criteria)
            
            elapsed_time = time.time() - start_time
            total_duration = sum(c.duration for c in final_clips)
            logger.info(f"智能提取完成: 最终选择 {len(final_clips)} 个片段，总时长: {total_duration:.2f}秒 (耗时: {elapsed_time:.2f}秒)")
            
            # 详细统计
            if final_clips:
                avg_score = sum(c.score for c in final_clips) / len(final_clips)
                max_score = max(c.score for c in final_clips)
                min_score = min(c.score for c in final_clips)
                logger.debug(f"片段评分统计 - 平均: {avg_score:.3f}, 最高: {max_score:.3f}, 最低: {min_score:.3f}")

            return final_clips

        except Exception as e:
            logger.error(f"智能提取失败: {e}")
            traceback.print_exc()
            return []

    def _extract_with_smolvlm(self, video_path: str, criteria: ExtractionCriteria) -> List[VideoClip]:
        """
        使用SmolVLM2提取视频高光

        Args:
            video_path: 视频路径
            criteria: 提取条件

        Returns:
            VideoClip列表
        """
        try:
            # 确保智能提取器已初始化
            self._init_smart_extractors()

            if self.smart_extractor.get('error'):
                logger.warning(f"SmolVLM2不可用: {self.smart_extractor['error']}")
                return []

            smolvlm = self.smart_extractor.get('smolvlm')
            if not smolvlm:
                logger.warning("SmolVLM2提取器未启用")
                return []

            # 导入必要类
            from smart_extractors import ExtractionRequest

            # 创建提取请求
            request = ExtractionRequest(
                video_path=video_path,
                query="找出视频中的精彩高光时刻",
                min_duration=criteria.min_duration,
                max_duration=criteria.max_duration,
                min_confidence=criteria.quality_threshold
            )

            # 执行提取
            logger.info("开始SmolVLM2视频分析...")
            highlights = smolvlm.extract_highlights(request)

            # 获取视频信息
            video_info = self.scene_extractor._get_video_info(video_path)
            video_info['path'] = video_path

            # 转换为VideoClip
            clips = self._convert_highlights_to_clips(highlights, video_info, 'smolvlm')
            logger.info(f"SmolVLM2提取完成: {len(clips)} 个片段")

            return clips

        except Exception as e:
            logger.error(f"SmolVLM2提取失败: {e}")
            traceback.print_exc()
            return []

    def _extract_with_funclip(self, video_path: str, criteria: ExtractionCriteria) -> List[VideoClip]:
        """
        使用FunClip提取视频高光

        Args:
            video_path: 视频路径
            criteria: 提取条件

        Returns:
            VideoClip列表
        """
        try:
            # 确保智能提取器已初始化
            self._init_smart_extractors()

            if self.smart_extractor.get('error'):
                logger.warning(f"FunClip不可用: {self.smart_extractor['error']}")
                return []

            funclip = self.smart_extractor.get('funclip')
            if not funclip:
                logger.warning("FunClip提取器未启用")
                return []

            # 导入必要类
            from smart_extractors import ExtractionRequest

            # 创建提取请求
            request = ExtractionRequest(
                video_path=video_path,
                query="找出视频中的精彩内容和关键时刻",
                min_duration=criteria.min_duration,
                max_duration=criteria.max_duration,
                min_confidence=criteria.quality_threshold
            )

            # 执行提取
            logger.info("开始FunClip语音分析...")
            highlights = funclip.extract_highlights(request)

            # 获取视频信息
            video_info = self.scene_extractor._get_video_info(video_path)
            video_info['path'] = video_path

            # 转换为VideoClip
            clips = self._convert_highlights_to_clips(highlights, video_info, 'funclip')
            logger.info(f"FunClip提取完成: {len(clips)} 个片段")

            return clips

        except Exception as e:
            logger.error(f"FunClip提取失败: {e}")
            traceback.print_exc()
            return []

    def _extract_smart(self, video_path: str, criteria: ExtractionCriteria) -> List[VideoClip]:
        """
        智能融合提取 - 结合SmolVLM2和FunClip

        Args:
            video_path: 视频路径
            criteria: 提取条件

        Returns:
            融合后的VideoClip列表
        """
        try:
            # 确保智能提取器已初始化
            self._init_smart_extractors()

            if self.smart_extractor.get('error'):
                logger.warning(f"智能提取器不可用: {self.smart_extractor['error']}")
                return []

            from smart_extractors import ExtractionRequest

            smolvlm = self.smart_extractor.get('smolvlm')
            funclip = self.smart_extractor.get('funclip')
            fusion = self.smart_extractor.get('fusion')

            if not fusion:
                logger.warning("结果融合器未初始化")
                return []

            # 创建提取请求
            request = ExtractionRequest(
                video_path=video_path,
                query="找出视频中的精彩高光时刻",
                min_duration=criteria.min_duration,
                max_duration=criteria.max_duration,
                min_confidence=criteria.quality_threshold
            )

            smolvlm_results = []
            funclip_results = []

            # SmolVLM2提取
            if smolvlm:
                try:
                    logger.info("执行SmolVLM2分析...")
                    smolvlm_results = smolvlm.extract_highlights(request)
                    logger.info(f"SmolVLM2返回 {len(smolvlm_results)} 个高光")
                except Exception as e:
                    logger.warning(f"SmolVLM2分析失败: {e}")

            # FunClip提取
            if funclip:
                try:
                    logger.info("执行FunClip分析...")
                    funclip_results = funclip.extract_highlights(request)
                    logger.info(f"FunClip返回 {len(funclip_results)} 个高光")
                except Exception as e:
                    logger.warning(f"FunClip分析失败: {e}")

            # 获取视频时长
            video_info = self.scene_extractor._get_video_info(video_path)
            video_info['path'] = video_path
            video_duration = video_info.get('duration', 0)

            # 融合结果
            logger.info("融合多源结果...")
            fused_results = fusion.fuse(
                smolvlm_results=smolvlm_results,
                funclip_results=funclip_results,
                video_duration=video_duration
            )

            # 转换为VideoClip
            clips = self._convert_highlights_to_clips(fused_results, video_info, 'smart')
            logger.info(f"智能融合完成: {len(clips)} 个片段")

            return clips

        except Exception as e:
            logger.error(f"智能融合提取失败: {e}")
            traceback.print_exc()
            return []

    def _convert_highlights_to_clips(
        self,
        highlights: List,
        video_info: Dict[str, Any],
        source: str
    ) -> List[VideoClip]:
        """
        将HighlightResult转换为VideoClip

        Args:
            highlights: HighlightResult列表
            video_info: 视频信息
            source: 来源标识

        Returns:
            VideoClip列表
        """
        clips = []

        for h in highlights:
            try:
                duration = h.end_time - h.start_time
                clip = VideoClip(
                    video_path=video_info.get('path', ''),
                    start_time=h.start_time,
                    end_time=h.end_time,
                    duration=duration,
                    score=h.confidence,
                    clip_type=f'ai_{source}',
                    metadata={
                        **video_info,
                        'label': h.label,
                        'source': h.source.value if hasattr(h.source, 'value') else str(h.source),
                        'ai_metadata': h.metadata if hasattr(h, 'metadata') else {}
                    }
                )
                clips.append(clip)
            except Exception as e:
                logger.warning(f"转换高光结果失败: {e}")
                continue

        return clips

    def cleanup_smart_extractors(self):
        """清理智能提取器资源"""
        if self._smart_extractor_manager and self._smart_extractor_manager.get('initialized'):
            try:
                smolvlm = self._smart_extractor_manager.get('smolvlm')
                if smolvlm:
                    smolvlm.cleanup()

                funclip = self._smart_extractor_manager.get('funclip')
                if funclip:
                    funclip.cleanup()

                self._smart_extractor_manager['initialized'] = False
                logger.info("智能提取器资源已清理")
            except Exception as e:
                logger.error(f"清理智能提取器失败: {e}")

    def _optimize_clip_selection(self, clips: List[VideoClip],
                                 criteria: ExtractionCriteria) -> List[VideoClip]:
        """优化片段选择"""
        if not clips:
            logger.debug("没有片段需要优化")
            return []

        # 1. 去重重叠片段
        logger.debug("去除重叠片段")
        clips = self._remove_overlaps(clips)
        logger.debug(f"去重后剩余: {len(clips)} 个片段")

        # 2. 按评分排序
        logger.debug("按评分排序片段")
        clips.sort(key=lambda x: x.score, reverse=True)

        # 3. 选择最佳组合
        logger.debug("选择最佳片段组合")
        selected_clips = []
        total_duration = 0

        for clip in clips:
            # 检查时长限制
            if total_duration + clip.duration > criteria.target_duration:
                remaining_time = criteria.target_duration - total_duration
                if remaining_time >= criteria.min_duration:
                    # 截取部分片段
                    clip.end_time = clip.start_time + remaining_time
                    clip.duration = remaining_time
                    selected_clips.append(clip)
                break

            # 检查数量限制
            if len(selected_clips) >= criteria.max_clips:
                break

            selected_clips.append(clip)
            total_duration += clip.duration

        # 4. 按时间顺序排序
        logger.debug("按时间顺序排序最终片段")
        selected_clips.sort(key=lambda x: x.start_time)
        
        logger.debug(f"优化完成: 选择了 {len(selected_clips)} 个片段，总时长: {sum(c.duration for c in selected_clips):.2f}秒")
        return selected_clips

    def _remove_overlaps(self, clips: List[VideoClip]) -> List[VideoClip]:
        """移除重叠片段"""
        if not clips:
            return clips

        # 按开始时间排序
        clips.sort(key=lambda x: x.start_time)

        non_overlapping = [clips[0]]

        for clip in clips[1:]:
            last_clip = non_overlapping[-1]

            # 检查重叠
            if clip.start_time < last_clip.end_time:
                # 选择评分更高的片段
                if clip.score > last_clip.score:
                    non_overlapping[-1] = clip
            else:
                non_overlapping.append(clip)

        return non_overlapping

    def save_extraction_results(self, clips: List[VideoClip], output_path: str):
        """保存提取结果到JSON文件"""
        try:
            logger.debug(f"保存提取结果到: {output_path}")
            
            results = {
                'extraction_time': time.time(),
                'total_clips': len(clips),
                'total_duration': sum(c.duration for c in clips),
                'clips': [
                    {
                        'video_path': clip.video_path,
                        'start_time': clip.start_time,
                        'end_time': clip.end_time,
                        'duration': clip.duration,
                        'score': clip.score,
                        'clip_type': clip.clip_type,
                        'metadata': clip.metadata
                    }
                    for clip in clips
                ]
            }

            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

            file_size = os.path.getsize(output_path)
            logger.info(f"提取结果已保存到: {output_path} ({file_size} 字节)")
            logger.debug(f"保存的片段详情: {len(clips)} 个片段，总时长 {sum(c.duration for c in clips):.2f}秒")

        except Exception as e:
            logger.error(f"保存提取结果失败: {e}")


# 使用示例
if __name__ == "__main__":
    # 配置
    config = {
        'cache_dir': 'cache/clip_analysis',
        'scene_threshold': 25.0,
        'game_type': 'lol'
    }

    # 创建提取器
    extractor = IntelligentClipExtractor(config)

    # 设置提取条件
    criteria = ExtractionCriteria(
        min_duration=3.0,
        max_duration=12.0,
        target_duration=60.0,
        motion_preference="high",
        quality_threshold=0.6,
        max_clips=8,
        keywords=['击杀', '胜利', '精彩']
    )

    # 提取片段
    video_path = "test_video.mp4"
    clips = extractor.extract_highlights(
        video_path,
        criteria,
        extraction_modes=['scene', 'game', 'keyword']
    )

    # 保存结果
    extractor.save_extraction_results(clips, "extraction_results.json")

    # 打印结果
    for i, clip in enumerate(clips):
        logger.info(f"片段{i + 1}: {clip.start_time:.2f}s-{clip.end_time:.2f}s, "
              f"评分:{clip.score:.2f}, 类型:{clip.clip_type}")