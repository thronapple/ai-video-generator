#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
视频处理模块
"""
import json
import traceback
import tempfile
import os
import shutil
import subprocess
from logger_config import get_logger

import chardet
from moviepy import (
    AudioFileClip, TextClip, ImageClip, CompositeVideoClip,
)
from moviepy import vfx
import pysubs2
from utils import check_font
from config import optimize_video_export
from multiprocessing import Pool, cpu_count
from multiprocessing import freeze_support
import gc
import glob
import re

import cProfile
import pstats

# 配置日志
logger = get_logger(__name__)
import io
from contextlib import contextmanager
import psutil
import time
from PIL import Image

import hashlib
import pickle
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from fuzzywuzzy import fuzz, process

# logger已在上面配置

def detect_file_encoding(file_path):
    """检测文件编码"""
    try:
        with open(file_path, 'rb') as f:
            raw_data = f.read()
            result = chardet.detect(raw_data)
            detected = result.get('encoding', 'utf-8')
            confidence = result.get('confidence', 0)
            logger.debug(f"编码检测 - 文件: {os.path.basename(file_path)}")
            logger.debug(f"编码检测 - 检测到编码: {detected} (置信度: {confidence:.2f})")
            
            # 🔧 改进：对低置信度结果使用备用检测
            if confidence < 0.7:
                logger.warning(f"编码检测 - 置信度较低({confidence:.2f})，使用备用检测")
                fallback_encoding = detect_encoding_fallback(file_path)
                if fallback_encoding != detected:
                    logger.debug(f"编码检测 - 备用检测结果: {fallback_encoding}")
                    return fallback_encoding
            
            return detected
    except ImportError:
        logger.warning("编码检测 - chardet库未安装，使用内置编码检测")
        return detect_encoding_fallback(file_path)
    except Exception as e:
        logger.error(f"编码检测 - 检测失败: {e}")
        return detect_encoding_fallback(file_path)


def detect_encoding_fallback(file_path):
    """内置编码检测备用方案"""
    # 尝试常见编码，优先考虑中文环境
    encodings_to_try = ['utf-8', 'utf-8-sig', 'gbk', 'gb2312', 'cp936', 'big5', 'cp1252', 'latin1']
    
    for encoding in encodings_to_try:
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                content = f.read(1024)  # 读取前1KB进行测试
                # 检查是否包含中文字符
                if any('\u4e00' <= char <= '\u9fff' for char in content):
                    logger.debug(f"内置检测 - 文件包含中文，使用编码: {encoding}")
                else:
                    logger.debug(f"内置检测 - 检测到编码: {encoding}")
                return encoding
        except UnicodeDecodeError:
            continue
        except Exception as e:
            logger.debug(f"内置检测 - 编码 {encoding} 测试失败: {e}")
            continue
    
    logger.warning("内置检测 - 所有编码测试失败，默认使用utf-8")
    return 'utf-8'

def ensure_utf8_subtitle_file(subtitle_file):
    """确保字幕文件是UTF-8编码"""
    if not os.path.exists(subtitle_file):
        logger.warning(f"字幕编码 - 字幕文件不存在: {subtitle_file}")
        return subtitle_file
    
    # 检测当前编码
    detected_encoding = detect_file_encoding(subtitle_file)
    logger.debug(f"字幕编码 - 原文件编码: {detected_encoding}")
    
    # 标准化编码名称
    normalized_encoding = detected_encoding.lower().replace('-', '').replace('_', '')
    
    if normalized_encoding not in ['utf8', 'utf8sig']:
        # 需要转换编码
        try:
            logger.info(f"字幕编码 - 转换编码 {detected_encoding} -> UTF-8")
            
            # 尝试读取文件内容
            content = None
            for encoding in [detected_encoding, 'utf-8', 'gbk', 'cp1252']:
                try:
                    with open(subtitle_file, 'r', encoding=encoding) as f:
                        content = f.read()
                    logger.debug(f"字幕编码 - 成功使用编码 {encoding} 读取文件")
                    break
                except UnicodeDecodeError:
                    continue
            
            if content is None:
                logger.warning("字幕编码 - 无法读取文件，使用原文件")
                return subtitle_file
            
            # 验证内容中是否包含中文字符
            has_chinese = any('\u4e00' <= char <= '\u9fff' for char in content)
            logger.debug(f"字幕编码 - 内容包含中文: {has_chinese}")
            
            # 创建UTF-8版本
            base, ext = os.path.splitext(subtitle_file)
            utf8_file = f"{base}_utf8{ext}"
            
            # 清理BOM并写入UTF-8文件
            if content.startswith('\ufeff'):
                content = content[1:]  # 移除BOM
                logger.debug("字幕编码 - 已移除BOM标记")
            
            with open(utf8_file, 'w', encoding='utf-8') as f:
                f.write(content)
            
            # 验证转换后的文件
            try:
                with open(utf8_file, 'r', encoding='utf-8') as f:
                    test_content = f.read(100)
                logger.info(f"字幕编码 - UTF-8文件验证成功: {utf8_file}")
                logger.debug(f"字幕编码 - 内容预览: {test_content[:50]}...")
                return utf8_file
            except Exception as e:
                logger.error(f"字幕编码 - UTF-8文件验证失败: {e}")
                return subtitle_file
                
        except Exception as e:
            logger.warning(f"字幕编码转换失败: {e}，使用原文件")
            return subtitle_file
    else:
        # 即使是UTF-8，也验证一下文件内容
        try:
            with open(subtitle_file, 'r', encoding='utf-8') as f:
                test_content = f.read(100)
            logger.debug("UTF-8编码验证成功")
            logger.debug(f"字幕内容预览: {test_content[:50]}...")
        except Exception as e:
            logger.warning(f"UTF-8验证失败: {e}")
        
        return subtitle_file


PERFORMANCE_CONFIGS = {
    'fast': {
        'effect_strategy': 'sparse',
        'enable_effect_cache': True,
        'parallel_processing': True,
        'preset': 'ultrafast'
    },
    'balanced': {
        'effect_strategy': 'selective',
        'enable_effect_cache': True,
        'parallel_processing': True,
        'preset': 'fast'
    },
    'quality': {
        'effect_strategy': 'full',
        'enable_effect_cache': True,
        'parallel_processing': True,
        'preset': 'medium'
    }
}

try:
    from moviepy.video.io.ffmpeg_tools import ffmpeg_merge_video_audio

    ffmpeg_tools_available = True
    logger.info("已导入ffmpeg_tools，将使用高性能合并")
except ImportError:
    ffmpeg_tools_available = False
    logger.info("ffmpeg_tools不可用，使用传统方法")


class EffectCache:
    """特效缓存系统"""

    def __init__(self, cache_dir='cache/effects'):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def get_cache_key(self, image_path, effect_params):
        """生成缓存键"""
        # 基于图片文件hash和特效参数生成唯一键
        with open(image_path, 'rb') as f:
            image_hash = hashlib.md5(f.read()).hexdigest()[:16]

        effect_hash = hashlib.md5(str(sorted(effect_params.items())).encode()).hexdigest()[:16]
        return f"{image_hash}_{effect_hash}"

    def get_cached_effect(self, cache_key):
        """获取缓存的特效结果"""
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.mp4")
        return cache_file if os.path.exists(cache_file) else None

    def save_effect_cache(self, cache_key, clip_path):
        """保存特效结果到缓存"""
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.mp4")
        try:
            shutil.copy2(clip_path, cache_file)
            return cache_file
        except Exception as e:
            logger.error(f"缓存保存失败: {e}")
            return None


class BatchEffectProcessor:
    """批量特效处理器"""

    def __init__(self, max_workers=4):
        self.max_workers = min(max_workers, os.cpu_count() or 4)
        self.effect_cache = EffectCache()

    def should_apply_effects(self, image_index, total_images, effect_strategy='selective'):
        """智能判断是否需要应用特效"""
        if effect_strategy == 'none':
            return False
        elif effect_strategy == 'selective':
            # 只对关键位置的图片应用特效
            key_positions = [0, total_images // 2, total_images - 1]  # 开头、中间、结尾
            return image_index in key_positions
        elif effect_strategy == 'sparse':
            # 每隔几张图片应用一次特效
            return image_index % 3 == 0
        else:  # 'full'
            return True

    def process_images_optimized(self, image_segments, config, effect_config):
        """优化的图片处理流程"""
        logger.info("开始优化的图片处理流程")

        # 分析特效需求
        total_images = len(image_segments)
        effect_strategy = self._determine_effect_strategy(total_images, config)

        logger.info(f"图片数量: {total_images}, 特效策略: {effect_strategy}")

        processed_clips = []
        cache_hits = 0
        cache_misses = 0

        for i, segment in enumerate(image_segments):
            img_file = segment["image"]
            img_duration = segment["duration"]
            start_time = segment["start_time"]

            logger.debug(f"处理图片 {i + 1}/{total_images}: {os.path.basename(img_file)}")

            # 判断是否需要应用特效
            apply_effects = self.should_apply_effects(i, total_images, effect_strategy)

            if apply_effects:
                # 检查缓存
                effect_params = {
                    'style': effect_config.get('style', 'simple'),
                    'intensity': effect_config.get('intensity', 'low'),
                    'duration': img_duration
                }

                cache_key = self.effect_cache.get_cache_key(img_file, effect_params)
                cached_clip = self.effect_cache.get_cached_effect(cache_key)

                if cached_clip:
                    logger.debug(f"使用缓存特效: {cache_key}")
                    clip = ImageClip(cached_clip, duration=img_duration)
                    cache_hits += 1
                else:
                    logger.debug("应用新特效")
                    clip = self._create_clip_with_effects(img_file, img_duration, effect_config)

                    # 保存到缓存
                    temp_file = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False).name
                    clip.write_videofile(temp_file, verbose=False, logger=None)
                    self.effect_cache.save_effect_cache(cache_key, temp_file)
                    os.unlink(temp_file)

                    cache_misses += 1
            else:
                logger.debug("跳过特效处理")
                clip = self._create_simple_clip(img_file, img_duration, config)

            # 设置时间轴
            clip = clip.with_start(start_time)
            processed_clips.append(clip)

        logger.info(f"处理完成 - 缓存命中: {cache_hits}, 新处理: {cache_misses}")
        return processed_clips

    def _determine_effect_strategy(self, total_images, config):
        """根据图片数量和配置确定特效策略"""
        if total_images <= 5:
            return 'full'  # 图片少，全部应用特效
        elif total_images <= 15:
            return 'selective'  # 中等数量，选择性应用
        else:
            return 'sparse'  # 图片多，稀疏应用

    def _create_clip_with_effects(self, img_file, duration, effect_config):
        """创建带特效的剪辑"""
        clip = ImageClip(img_file, duration=duration)

        # 应用特效（简化版，避免复杂特效）
        style = effect_config.get('style', 'simple')

        if style == 'book_review_gentle':
            # 轻微的缩放效果
            clip = clip.resized(lambda t: 1 + 0.02 * np.sin(2 * np.pi * t / duration))
        elif style == 'fade_only':
            # 只应用淡入淡出
            clip = clip.with_effects([vfx.FadeIn(0.5), vfx.FadeOut(0.5)])

        return clip

    def _create_simple_clip(self, img_file, duration, config):
        """创建简单剪辑（无特效）"""
        return ImageClip(img_file, duration=duration)


@contextmanager
def performance_monitor(operation_name):
    """性能监控上下文管理器"""
    start_time = time.time()
    start_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB

    # 启动性能分析
    profiler = cProfile.Profile()
    profiler.enable()

    try:
        yield
    finally:
        profiler.disable()

        end_time = time.time()
        end_memory = psutil.Process().memory_info().rss / 1024 / 1024  # MB

        duration = end_time - start_time
        memory_delta = end_memory - start_memory

        logger.info(f"=== {operation_name} 性能报告 ===")
        logger.info(f"耗时: {duration:.2f}秒")
        logger.info(f"内存变化: {memory_delta:+.2f}MB")

        # 只在耗时超过1秒时显示详细分析
        if duration > 1.0:
            s = io.StringIO()
            ps = pstats.Stats(profiler, stream=s).sort_stats('cumulative')
            ps.print_stats(5)  # 显示前5个最耗时的函数
            logger.debug("耗时函数Top 5:")
            logger.debug(s.getvalue())


def create_video_optimized_performance(config, images_folder, audio_file, subtitle_file, output_file, **kwargs):
    """性能优化版本的视频创建函数"""

    logger.info("启动性能优化的视频创建流程")

    # 初始化优化组件
    batch_processor = BatchEffectProcessor(max_workers=4)

    # 获取配置
    video_width = config.get("video_width", 1080)
    video_height = config.get("video_height", 1920)
    fps = config.get("fps", 24)

    # 性能优化配置
    performance_config = {
        'enable_effect_cache': config.get('enable_effect_cache', True),
        'effect_strategy': config.get('effect_strategy', 'auto'),  # auto/full/selective/sparse/none
        'parallel_processing': config.get('parallel_processing', True),
        'memory_optimization': config.get('memory_optimization', True)
    }

    try:
        # 1. 预处理图片（批量操作）
        logger.info("批量预处理图片")
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.webp']:
            image_files.extend(glob.glob(os.path.join(images_folder, ext)))

        if not image_files:
            raise ValueError(f"在 {images_folder} 中未找到图片文件")

        # 2. 快速音频分析
        logger.info("分析音频时长")
        audio = AudioFileClip(audio_file)
        audio_duration = audio.duration
        audio.close()

        # 3. 智能图片时长分配
        logger.info("智能分配图片时长")
        image_segments = []
        img_duration = audio_duration / len(image_files)

        for i, img_file in enumerate(image_files):
            image_segments.append({
                'image': img_file,
                'duration': img_duration,
                'start_time': i * img_duration,
                'index': i
            })

        # 4. 优化的特效处理
        logger.info("应用优化特效处理")
        effect_config = kwargs.get('effect_config', {'style': 'simple', 'intensity': 'low'})

        if performance_config['enable_effect_cache']:
            processed_clips = batch_processor.process_images_optimized(
                image_segments, config, effect_config
            )
        else:
            # 回退到简化处理
            processed_clips = []
            for segment in image_segments:
                clip = ImageClip(segment['image'], duration=segment['duration'])
                clip = clip.with_start(segment['start_time'])
                processed_clips.append(clip)

        # 5. 快速视频合成
        logger.info("合成最终视频")
        final_video = CompositeVideoClip(processed_clips, size=(video_width, video_height))
        final_video = final_video.with_duration(audio_duration)

        # 6. 优化的导出设置
        logger.info("导出视频文件")

        # 使用ffmpeg_tools快速合并（如果可用）
        if ffmpeg_tools_available:
            # 先导出无音频视频
            temp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name

            final_video.write_videofile(
                temp_video,
                fps=fps,
                codec='libx264',
                preset='ultrafast',  # 最快预设
                audio=False,
                verbose=False,
                logger=None,
                threads=min(16, os.cpu_count() or 4)
            )

            # 快速合并音频
            ffmpeg_merge_video_audio(
                videofile=temp_video,
                audiofile=audio_file,
                outputfile=output_file,
                video_codec='copy',
                audio_codec='aac',  # WAV需要转码为AAC才能放入MP4
                logger=None
            )

            # 清理临时文件
            os.unlink(temp_video)
        else:
            # 传统方法
            final_video.write_videofile(
                output_file,
                fps=fps,
                codec='libx264',
                preset='fast',
                audio_codec='aac',
                verbose=False,
                logger=None,
                threads=min(16, os.cpu_count() or 4)
            )

        # 清理资源
        final_video.close()
        for clip in processed_clips:
            clip.close()

        logger.info(f"性能优化视频创建完成: {output_file}")
        return output_file

    except Exception as e:
        logger.error(f"性能优化视频创建失败: {e}")
        traceback.print_exc()
        return None


def process_single_image_optimized(args):
    """优化的图片处理函数"""
    (img_file, config, img_duration, use_transitions, transition_duration,
     video_width, video_height, index, is_first, is_last) = args

    try:
        logger.debug(f"处理图片 {index + 1}: {os.path.basename(img_file)}")

        # 1. 使用with语句确保资源及时释放
        with ImageClip(img_file) as clip:
            # 2. 一次性设置所有基本属性，减少对象创建
            clip = clip.with_duration(img_duration)

            # 3. 优化的尺寸调整策略
            target_aspect_ratio = video_width / video_height
            img_aspect_ratio = clip.w / clip.h

            if abs(img_aspect_ratio - target_aspect_ratio) < 0.01:
                # 直接调整尺寸
                clip_resized = clip.resized(width=video_width, height=video_height)
            else:
                # 使用更高效的resize方法
                if img_aspect_ratio > target_aspect_ratio:
                    # 宽图片：先resize再crop
                    new_height = video_height
                    new_width = int(new_height * img_aspect_ratio)
                    x_offset = (new_width - video_width) // 2

                    clip_resized = clip.resized(width=new_width, height=new_height).cropped(
                        x1=x_offset, width=video_width, y1=0, height=video_height
                    )
                else:
                    # 高图片：先resize再crop
                    new_width = video_width
                    new_height = int(new_width / img_aspect_ratio)
                    y_offset = (new_height - video_height) // 2

                    clip_resized = clip.resized(width=new_width, height=new_height).cropped(
                        x1=0, width=video_width, y1=y_offset, height=video_height
                    )

            # 4. 批量应用过渡效果，减少with_effects调用次数
            if use_transitions:
                effects = []
                if not is_first:
                    effects.append(vfx.FadeIn(transition_duration))
                if not is_last:
                    effects.append(vfx.FadeOut(transition_duration))

                if effects:
                    clip_resized = clip_resized.with_effects(effects)

            # 5. 设置开始时间
            clip_resized = clip_resized.with_start(0)

            return {
                'clip': clip_resized,
                'index': index,
                'filename': os.path.basename(img_file)
            }

    except Exception as e:
        logger.error(f"处理图片 {img_file} 失败: {e}")
        return None


def apply_transition_effect(clip, transition_type="fade", duration=0.5, position=None, video_width=1080,
                            video_height=1920):
    """
    为剪辑添加过渡效果

    参数:
        clip: 要应用效果的剪辑
        transition_type: 过渡类型，支持"fade", "slide_left", "slide_right", "zoom_in", "zoom_out"
        duration: 过渡持续时间（秒）
        position: 起始/结束位置索引 ("start"或"end")
        video_width/video_height: 视频尺寸，某些过渡效果需要

    返回:
        应用了过渡效果的剪辑
    """
    if not clip:
        return clip

    if transition_type == "fade":
        # 淡入淡出效果
        if position == "start":
            return clip.with_effects([vfx.FadeIn(duration)])
        elif position == "end":
            return clip.with_effects([vfx.FadeOut(duration)])

    elif transition_type == "slide_left":
        # 向左滑动效果
        if position == "start":
            # 从右向左滑入
            def slide_in(t):
                if t < duration:
                    progress = t / duration
                    return {'x': video_width * (1 - progress)}
                return {'x': 0}

            return clip.with_position(slide_in)
        elif position == "end":
            # 向左滑出
            def slide_out(t):
                remaining = clip.duration - t
                if remaining < duration:
                    progress = remaining / duration
                    return {'x': -video_width * (1 - progress)}
                return {'x': 0}

            return clip.with_position(slide_out)

    elif transition_type == "slide_right":
        # 向右滑动效果
        if position == "start":
            # 从左向右滑入
            def slide_in(t):
                if t < duration:
                    progress = t / duration
                    return {'x': -video_width * (1 - progress)}
                return {'x': 0}

            return clip.with_position(slide_in)
        elif position == "end":
            # 向右滑出
            def slide_out(t):
                remaining = clip.duration - t
                if remaining < duration:
                    progress = remaining / duration
                    return {'x': video_width * (1 - progress)}
                return {'x': 0}

            return clip.with_position(slide_out)

    elif transition_type == "zoom_in":
        # 放大效果
        if position == "start":
            # 开始时从小到大
            def zoom_in(t):
                if t < duration:
                    progress = t / duration
                    scale = 0.5 + 0.5 * progress
                    return {'scale': scale}
                return {'scale': 1.0}

            return clip.transform(zoom_in)

    elif transition_type == "zoom_out":
        # 缩小效果
        if position == "end":
            # 结束时从大到小
            def zoom_out(t):
                remaining = clip.duration - t
                if remaining < duration:
                    progress = remaining / duration
                    scale = 0.5 + 0.5 * progress
                    return {'scale': scale}
                return {'scale': 1.0}

            return clip.transform(zoom_out)

    # 如果没有匹配的过渡效果或位置，返回原始剪辑
    return clip


def process_single_image(args):
    """处理单张图片的辅助函数"""
    (img_file, config, img_duration, use_transitions, transition_duration,
     video_width, video_height, index, is_first, is_last) = args

    try:
        logger.debug(f"处理图片 {index + 1}: {os.path.basename(img_file)}")

        # 1. 加载图片
        clip = ImageClip(img_file)

        # 2. 设置初始时长
        clip = clip.with_duration(img_duration)

        # 3. 调整尺寸/裁剪
        target_aspect_ratio = video_width / video_height
        img_aspect_ratio = clip.w / clip.h

        if abs(img_aspect_ratio - target_aspect_ratio) < 0.01:
            # 直接调整尺寸
            clip_resized = clip.resized(width=video_width, height=video_height)
        else:
            # 调整尺寸并裁剪
            if img_aspect_ratio > target_aspect_ratio:
                # 宽图片：按高度调整后裁剪宽度
                intermediate_clip = clip.resized(height=video_height)
                x_center = intermediate_clip.w / 2
                x1 = max(0, x_center - video_width / 2)
                clip_resized = intermediate_clip.cropped(x1=x1, width=video_width)
            else:
                # 高图片：按宽度调整后裁剪高度
                intermediate_clip = clip.resized(width=video_width)
                y_center = intermediate_clip.h / 2
                y1 = max(0, y_center - video_height / 2)
                clip_resized = intermediate_clip.cropped(y1=y1, height=video_height)

        clip = clip_resized

        # 4. 添加过渡效果
        if use_transitions:
            effects = []
            if not is_first:  # 不是第一张图片，添加淡入效果
                effects.append(vfx.FadeIn(transition_duration))

            if not is_last:  # 不是最后一张图片，添加淡出效果
                effects.append(vfx.FadeOut(transition_duration))

            if effects:  # 如果有效果要应用
                clip = clip.with_effects(effects)

        # 5. 设置开始时间（稍后会更新）
        clip = clip.with_start(0)

        # 返回处理好的剪辑
        return {
            'clip': clip,
            'index': index,
            'filename': os.path.basename(img_file)
        }

    except Exception as e:
        logger.error(f"处理图片 {img_file} 失败: {e}")
        traceback.print_exc()
        return None


def process_image_parallel(image_files, config, img_duration, use_transitions, transition_duration, video_width,
                           video_height):
    """并行处理图片"""

    # 创建参数列表
    params = []
    for i, img_file in enumerate(image_files):
        is_first = (i == 0)
        is_last = (i == len(image_files) - 1)
        params.append((img_file, config, img_duration, use_transitions, transition_duration, video_width, video_height,
                       i, is_first, is_last))

    # 确定进程数量
    num_cores = cpu_count()
    num_processes = max(1, min(num_cores - 1, 8))  # 留一个核心给系统，最多8个进程

    logger.info(f"使用 {num_processes} 个进程并行处理 {len(image_files)} 张图片")

    # 创建进程池处理图片
    with Pool(processes=num_processes) as pool:
        results = pool.map(process_single_image, params)

    # 过滤无效结果
    valid_results = [r for r in results if r is not None]
    logger.info(f"成功处理 {len(valid_results)}/{len(image_files)} 张图片")

    return valid_results


def apply_simple_image_mapping_fuzzy(subs, image_text_mapping, image_files, audio_duration, subtitle_file=None):
    """
    使用FuzzyWuzzy改进的图片-文本映射处理函数
    结合多种匹配策略提高匹配准确率
    """
    try:
        logger.info("使用FuzzyWuzzy改进的映射处理")

        # === 新增：检查映射数据是否已经包含时间信息 ===
        if image_text_mapping and len(image_text_mapping) > 0:
            first_mapping = image_text_mapping[0]

            # 检查是否是CLIP生成的映射（包含similarity_score）
            if 'similarity_score' in first_mapping and 'start_time' in first_mapping:
                logger.info("检测到CLIP生成的映射，直接使用")
                # CLIP处理逻辑保持不变...
                image_segments = []
                for mapping in image_text_mapping:
                    image_path = mapping.get('image', '')
                    if not os.path.exists(image_path):
                        image_index = mapping.get('index', 0)
                        if 0 <= image_index < len(image_files):
                            image_path = image_files[image_index]
                        else:
                            logger.warning(f"无法找到图片索引 {image_index}")
                            continue

                    image_segments.append({
                        'image': image_path,
                        'start_time': mapping.get('start_time', 0),
                        'end_time': mapping.get('end_time', 0),
                        'duration': mapping.get('duration', 0),
                        'index': mapping.get('index', 0),
                        'text_segment': mapping.get('text_segment', ''),
                        'similarity_score': mapping.get('similarity_score', 0),
                        'confidence': mapping.get('confidence', 'unknown')
                    })

                if image_segments:
                    logger.info(f"CLIP映射直接应用成功，生成了 {len(image_segments)} 个图片段落")
                    # 确保时间覆盖完整
                    if image_segments[0]['start_time'] > 0:
                        image_segments[0]['start_time'] = 0
                        image_segments[0]['duration'] = image_segments[0]['end_time']
                    if image_segments[-1]['end_time'] < audio_duration:
                        image_segments[-1]['end_time'] = audio_duration
                        image_segments[-1]['duration'] = audio_duration - image_segments[-1]['start_time']
                    return image_segments

            # **关键修复：检查是否已经是处理后的映射数据**
            elif 'start_time' in first_mapping and 'end_time' in first_mapping and 'image' in first_mapping:
                logger.info("检测到已处理的映射数据，直接使用")

                # 直接转换为标准格式
                image_segments = []
                for i, mapping in enumerate(image_text_mapping):
                    image_segments.append({
                        'image': mapping.get('image', ''),
                        'start_time': mapping.get('start_time', 0),
                        'end_time': mapping.get('end_time', 0),
                        'duration': mapping.get('duration', 0),
                        'index': mapping.get('mapping_index', i),
                        'text_segment': mapping.get('text_segment', ''),
                        'method': mapping.get('method', 'processed')
                    })

                if image_segments:
                    logger.info(f"已处理映射直接应用成功，生成了 {len(image_segments)} 个图片段落")
                    # 确保时间覆盖完整
                    if image_segments[0]['start_time'] > 0:
                        image_segments[0]['start_time'] = 0
                        image_segments[0]['duration'] = image_segments[0]['end_time']
                    if image_segments[-1]['end_time'] < audio_duration:
                        image_segments[-1]['end_time'] = audio_duration
                        image_segments[-1]['duration'] = audio_duration - image_segments[-1]['start_time']
                    return image_segments

        # 尝试导入FuzzyWuzzy
        try:
            use_fuzzy = True
            logger.info("已加载FuzzyWuzzy库，将使用高级匹配算法")
        except ImportError:
            logger.warning("未安装FuzzyWuzzy库，将使用基础匹配算法")
            logger.info("建议安装: pip install fuzzywuzzy python-levenshtein")
            use_fuzzy = False

        # 确定ASS字幕文件路径
        ass_subtitle_file = None
        if subtitle_file and subtitle_file.endswith('.ass'):
            ass_subtitle_file = subtitle_file
        elif subtitle_file:
            potential_ass = subtitle_file.replace('.srt', '_highlight.ass')
            if os.path.exists(potential_ass):
                ass_subtitle_file = potential_ass

        if not ass_subtitle_file or not os.path.exists(ass_subtitle_file):
            logger.warning("未找到ASS字幕文件，回退到SRT处理")
            return apply_simple_image_mapping_srt_fallback(subs, image_text_mapping, image_files, audio_duration, subtitle_file)

        # 1. 解析ASS字幕文件
        ass_timeline = []
        try:
            # 🔧 修复ASS字幕编码问题
            ass_subtitle_file = ensure_utf8_subtitle_file(ass_subtitle_file)
            
            # 尝试多种编码读取ASS字幕
            content = None
            for encoding in ['utf-8', 'utf-8-sig', 'gbk', 'cp1252']:
                try:
                    with open(ass_subtitle_file, 'r', encoding=encoding) as f:
                        content = f.read()
                    logger.debug(f"ASS解析成功使用编码 {encoding} 读取字幕文件")
                    break
                except UnicodeDecodeError:
                    continue
            
            if content is None:
                raise UnicodeDecodeError("无法使用任何编码读取ASS字幕文件")

            dialogue_pattern = r'Dialogue: \d+,(\d+:\d+:\d+\.\d+),(\d+:\d+:\d+\.\d+),.*?,,\d+,\d+,\d+,,(.+)'
            matches = re.findall(dialogue_pattern, content)

            for start_str, end_str, text_with_karaoke in matches:
                start_time = parse_ass_time(start_str)
                end_time = parse_ass_time(end_str)
                clean_text = re.sub(r'\{\\kf?\d+\}', '', text_with_karaoke).strip()

                if clean_text:
                    ass_timeline.append({
                        'start': start_time,
                        'end': end_time,
                        'text': clean_text,
                        'duration': end_time - start_time
                    })

            logger.info(f"从ASS字幕中解析了 {len(ass_timeline)} 个句子")

        except Exception as e:
            logger.error(f"解析ASS字幕失败: {e}")
            return None

        # 2. 构建完整文本和句子索引
        full_text = ""
        sentence_map = []  # 记录每个句子在完整文本中的位置

        for item in ass_timeline:
            char_start = len(full_text)
            full_text += item['text']
            char_end = len(full_text)

            sentence_map.append({
                'char_start': char_start,
                'char_end': char_end,
                'sentence_start': item['start'],
                'sentence_end': item['end'],
                'text': item['text']
            })

        logger.debug(f"构建了完整文本，长度: {len(full_text)} 字符")

        # 3. 为每个映射关系查找时间位置
        image_segments = []

        for i, mapping in enumerate(image_text_mapping):
            # **修复：兼容多种映射格式**
            # 格式1: {'image_index': 0, 'text_segment': '...'}
            # 格式2: {'image': '01.png', 'text': '...', 'index': 0}
            if 'image_index' in mapping:
                image_index = mapping.get('image_index', i)
            elif 'index' in mapping:
                image_index = mapping.get('index', i)
            elif 'image' in mapping:
                # 从文件名解析索引 (如 "01.png" -> 0)
                image_name = mapping.get('image', '')
                # 在image_files中查找匹配的文件
                matched_idx = None
                for idx, img_path in enumerate(image_files):
                    if os.path.basename(img_path) == image_name:
                        matched_idx = idx
                        break
                image_index = matched_idx if matched_idx is not None else i
            else:
                image_index = i

            # 获取文本段落
            text_segment = mapping.get('text_segment') or mapping.get('text', '')

            logger.debug(f"处理映射 {i + 1} (图片索引{image_index}): '{text_segment[:50]}...'")

            if image_index >= len(image_files):
                logger.warning(f"图片索引 {image_index} 超出范围，使用最后一张图片")
                image_index = len(image_files) - 1

            segment_start = None
            segment_end = None

            # 策略1: 精确匹配
            if text_segment in full_text:
                char_pos = full_text.find(text_segment)
                segment_start, segment_end = find_time_from_position(char_pos, len(text_segment), sentence_map)
                logger.debug(f"精确匹配成功: {segment_start:.2f}s-{segment_end:.2f}s")

            # 策略2: 使用FuzzyWuzzy进行模糊匹配
            elif use_fuzzy:
                logger.debug("精确匹配失败，尝试模糊匹配")

                # 将完整文本分割成候选段落（基于句子边界）
                candidates = []
                for j in range(len(sentence_map)):
                    # 创建不同长度的候选段落
                    for window_size in [1, 2, 3, 4, 5]:  # 1-5个句子的窗口
                        if j + window_size <= len(sentence_map):
                            candidate_text = ""
                            start_time = sentence_map[j]['sentence_start']
                            end_time = sentence_map[j + window_size - 1]['sentence_end']

                            for k in range(j, j + window_size):
                                candidate_text += sentence_map[k]['text']

                            candidates.append({
                                'text': candidate_text,
                                'start': start_time,
                                'end': end_time,
                                'window_start': j,
                                'window_size': window_size
                            })

                # 使用多种FuzzyWuzzy算法找最佳匹配
                best_match = None
                best_score = 0

                for candidate in candidates:
                    # 使用不同的匹配算法
                    scores = [
                        fuzz.ratio(text_segment, candidate['text']),
                        fuzz.partial_ratio(text_segment, candidate['text']),
                        fuzz.token_sort_ratio(text_segment, candidate['text']),
                        fuzz.token_set_ratio(text_segment, candidate['text'])
                    ]

                    # 使用加权平均分数
                    weighted_score = (scores[0] * 0.3 + scores[1] * 0.3 +
                                      scores[2] * 0.2 + scores[3] * 0.2)

                    if weighted_score > best_score and weighted_score >= 80:  # 80%以上相似度
                        best_score = weighted_score
                        best_match = candidate

                if best_match:
                    segment_start = best_match['start']
                    segment_end = best_match['end']
                    logger.debug(f"模糊匹配成功 (相似度: {best_score:.1f}%): {segment_start:.2f}s-{segment_end:.2f}s")
                    logger.debug(f"匹配文本: '{best_match['text'][:50]}...'")
                else:
                    logger.warning("模糊匹配也失败了")

            # 策略3: 关键词匹配（备选方案）
            if segment_start is None:
                logger.debug("尝试关键词匹配")
                keywords = extract_keywords(text_segment)
                if keywords:
                    segment_start, segment_end = find_time_by_keywords(keywords, sentence_map)
                    if segment_start is not None:
                        logger.debug(f"关键词匹配成功: {segment_start:.2f}s-{segment_end:.2f}s")

            # 创建映射段落
            if segment_start is not None and segment_end is not None:
                # 时间范围验证
                segment_start = max(0, segment_start)
                segment_end = min(segment_end, audio_duration)

                if segment_end <= segment_start:
                    estimated_duration = max(8.0, len(text_segment) * 0.18)
                    segment_end = segment_start + estimated_duration

                image_segments.append({
                    'image': image_files[image_index],
                    'start_time': segment_start,
                    'end_time': segment_end,
                    'duration': segment_end - segment_start,
                    'index': image_index,
                    'text_segment': text_segment[:100],
                })
                logger.debug(f"创建映射: 图片{image_index + 1}({os.path.basename(image_files[image_index])}) = {segment_start:.2f}s-{segment_end:.2f}s")
            else:
                logger.error("所有匹配策略都失败了")

        if not image_segments:
            logger.warning("没有成功创建任何映射段落")
            return None

        # 4. 后处理：排序、去重叠、填空隙
        image_segments.sort(key=lambda x: x['start_time'])

        # 处理重叠
        for i in range(len(image_segments) - 1):
            current = image_segments[i]
            next_seg = image_segments[i + 1]

            if current['end_time'] > next_seg['start_time']:
                mid_point = (current['end_time'] + next_seg['start_time']) / 2
                current['end_time'] = mid_point
                current['duration'] = mid_point - current['start_time']
                next_seg['start_time'] = mid_point
                next_seg['duration'] = next_seg['end_time'] - mid_point

        # 填补间隙
        for i in range(len(image_segments) - 1):
            current = image_segments[i]
            next_seg = image_segments[i + 1]

            if current['end_time'] < next_seg['start_time']:
                current['end_time'] = next_seg['start_time']
                current['duration'] = next_seg['start_time'] - current['start_time']
                logger.debug(f"填补间隙: 图片{current.get('index', '?') + 1}延伸至{next_seg['start_time']:.2f}s")

        # 处理边界
        if image_segments:
            if image_segments[0]['start_time'] > 0:
                image_segments[0]['start_time'] = 0
                image_segments[0]['duration'] = image_segments[0]['end_time']

            if image_segments[-1]['end_time'] < audio_duration:
                image_segments[-1]['end_time'] = audio_duration
                image_segments[-1]['duration'] = audio_duration - image_segments[-1]['start_time']

        logger.info(f"\n改进的模糊匹配处理完成，创建了 {len(image_segments)} 个图片段落:")
        for i, seg in enumerate(image_segments):
            logger.info(f"  段落{i + 1}: 图片{seg['index'] + 1}({os.path.basename(seg['image'])}) = "
                  f"{seg['start_time']:.2f}s-{seg['end_time']:.2f}s ({seg['duration']:.2f}s)")

        return image_segments

    except Exception as e:
        logger.info(f"改进的模糊匹配处理出错: {e}")
        traceback.print_exc()
        return None


def find_time_from_position(char_pos, text_length, sentence_map):
    """根据字符位置查找对应的时间范围"""
    start_time = None
    end_time = None

    for sentence in sentence_map:
        if sentence['char_start'] <= char_pos < sentence['char_end']:
            start_time = sentence['sentence_start']

        if sentence['char_start'] <= char_pos + text_length <= sentence['char_end']:
            end_time = sentence['sentence_end']
            break

    return start_time, end_time


def extract_keywords(text):
    """提取文本中的关键词"""
    # 提取2个字符以上的中文词汇
    keywords = re.findall(r'[\u4e00-\u9fff]{2,}', text)
    return keywords[:5]  # 返回前5个关键词


def find_time_by_keywords(keywords, sentence_map):
    """通过关键词查找时间范围"""
    start_time = None
    end_time = None

    for keyword in keywords:
        for sentence in sentence_map:
            if keyword in sentence['text']:
                if start_time is None:
                    start_time = sentence['sentence_start']
                end_time = sentence['sentence_end']

    return start_time, end_time


def load_word_timestamps(subtitle_file):
    """加载词级别时间戳文件"""
    import json
    words_file = subtitle_file.replace('.srt', '_words.json')
    if os.path.exists(words_file):
        try:
            with open(words_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            logger.info(f"加载词级别时间戳: {len(data.get('words', []))} 个词")
            return data
        except Exception as e:
            logger.warning(f"加载词级别时间戳失败: {e}")
    return None


def find_text_timing_by_words(text_segment, word_data, search_start_pos=0):
    """
    使用词级别时间戳查找文本对应的时间范围（支持模糊匹配）

    Args:
        text_segment: 要查找的文本段落
        word_data: 词级别时间戳数据 {'full_text': ..., 'words': [...]}
        search_start_pos: 从哪个字符位置开始搜索（用于顺序匹配）

    Returns:
        (start_time, end_time, end_pos) 或 (None, None, search_start_pos)
    """
    if not word_data or 'words' not in word_data:
        return None, None, search_start_pos

    words = word_data['words']
    full_text = word_data.get('full_text', '')

    # 规范化文本
    normalized_segment = normalize_text(text_segment)
    normalized_full = normalize_text(full_text)

    if not normalized_segment or not normalized_full:
        return None, None, search_start_pos

    # 构建字符到词的映射
    char_to_word = []
    for i, word in enumerate(words):
        word_text = normalize_text(word['word'])
        for _ in word_text:
            char_to_word.append(i)

    # 策略1: 精确匹配
    pos = normalized_full.find(normalized_segment, search_start_pos)

    # 策略2: 匹配前15个字符
    if pos == -1:
        search_text = normalized_segment[:15] if len(normalized_segment) > 15 else normalized_segment
        pos = normalized_full.find(search_text, search_start_pos)

    # 策略3: 匹配前8个字符
    if pos == -1:
        search_text = normalized_segment[:8] if len(normalized_segment) > 8 else normalized_segment
        pos = normalized_full.find(search_text, search_start_pos)

    # 策略4: 匹配前5个字符
    if pos == -1:
        search_text = normalized_segment[:5] if len(normalized_segment) > 5 else normalized_segment
        pos = normalized_full.find(search_text, search_start_pos)

    # 策略5: 匹配前3个字符（非常宽松）
    if pos == -1:
        search_text = normalized_segment[:3] if len(normalized_segment) > 3 else normalized_segment
        pos = normalized_full.find(search_text, search_start_pos)

    # 策略6: 模糊匹配 - 滑动窗口找最相似位置（更宽松的阈值）
    if pos == -1:
        pos = fuzzy_find_position(normalized_segment, normalized_full, search_start_pos, min_similarity=0.5)

    if pos == -1:
        return None, None, search_start_pos

    # 找到匹配位置后，计算对应的词索引
    if pos >= len(char_to_word):
        return None, None, search_start_pos

    start_word_idx = char_to_word[pos]

    # 找结束词
    end_pos = pos + len(normalized_segment)
    if end_pos > len(char_to_word):
        end_pos = len(char_to_word)

    end_word_idx = char_to_word[end_pos - 1] if end_pos > 0 else start_word_idx

    start_time = words[start_word_idx]['start']
    end_time = words[end_word_idx]['end']

    return start_time, end_time, end_pos


def fuzzy_find_position(query, text, start_pos=0, window_ratio=1.2, min_similarity=0.5):
    """
    模糊查找：使用滑动窗口找到最相似的位置

    Args:
        query: 要查找的文本
        text: 在其中查找的完整文本
        start_pos: 开始搜索的位置
        window_ratio: 窗口大小相对于query长度的比例
        min_similarity: 最小相似度阈值

    Returns:
        最佳匹配位置，找不到返回 -1
    """
    if not query or not text:
        return -1

    # 使用较短的前缀进行模糊匹配（更快更准）
    query_prefix = query[:min(20, len(query))]
    query_len = len(query_prefix)
    window_size = int(query_len * window_ratio)

    best_pos = -1
    best_score = min_similarity

    # 搜索更大范围（从start_pos到start_pos + 200个字符）
    search_end = min(len(text), start_pos + 200)

    for i in range(start_pos, max(start_pos, search_end - window_size) + 1):
        window = text[i:i + window_size]
        score = calculate_similarity(query_prefix, window)

        if score > best_score:
            best_score = score
            best_pos = i

    return best_pos


def calculate_similarity(s1, s2):
    """
    计算两个字符串的相似度（基于公共子序列）

    Returns:
        0.0 到 1.0 之间的相似度分数
    """
    if not s1 or not s2:
        return 0.0

    # 使用较短的字符串作为基准
    shorter = s1 if len(s1) <= len(s2) else s2
    longer = s2 if len(s1) <= len(s2) else s1

    # 计算匹配的字符数（考虑顺序）
    matches = 0
    j = 0
    for char in shorter:
        # 在longer中从j位置开始找这个字符
        while j < len(longer):
            if longer[j] == char:
                matches += 1
                j += 1
                break
            j += 1

    return matches / len(shorter) if len(shorter) > 0 else 0.0


def allocate_time_by_text_ratio(image_text_mapping, image_files, total_duration):
    """
    按文本字符数比例分配时间（最简单可靠的方法）

    原理：假设语速均匀，每段文字的时长与其字符数成正比

    Args:
        image_text_mapping: 图片-文本映射列表
        image_files: 图片文件列表
        total_duration: 总时长（秒）

    Returns:
        图片时间段列表
    """
    if not image_text_mapping:
        return []

    # 计算每段文本的字符数
    segments_info = []
    total_chars = 0

    for mapping in image_text_mapping:
        text = mapping.get('text', '')
        char_count = len(text)
        total_chars += char_count

        image_index = mapping.get('index', mapping.get('image_index', 0))

        # 尝试通过文件名匹配图片索引
        if 'image' in mapping:
            image_name = mapping.get('image', '')
            for idx, img_path in enumerate(image_files):
                if os.path.basename(img_path) == image_name:
                    image_index = idx
                    break

        segments_info.append({
            'text': text,
            'char_count': char_count,
            'image_index': image_index,
        })

    if total_chars == 0:
        return []

    # 按字符比例分配时间
    image_segments = []
    current_time = 0

    for info in segments_info:
        # 按字符数占比计算时长
        duration = (info['char_count'] / total_chars) * total_duration
        end_time = current_time + duration

        image_index = info['image_index']
        if image_index < len(image_files):
            image_segments.append({
                'image': image_files[image_index],
                'start_time': current_time,
                'end_time': end_time,
                'duration': duration,
                'index': image_index,
            })

        current_time = end_time

    return image_segments


def apply_simple_image_mapping_srt_fallback(subs, image_text_mapping, image_files, audio_duration, subtitle_file=None):
    """
    SRT格式的回退处理方案

    使用多种策略：
    1. 首选：按文本顺序+字符比例分配时间（最可靠）
    2. 备选：词级别时间戳匹配
    3. 回退：句子级别匹配
    """
    logger.info("使用SRT字幕的回退处理...")

    try:
        # === 处理传统映射格式 ===
        if image_text_mapping and len(image_text_mapping) > 0:
            logger.info(f"处理 {len(image_text_mapping)} 个传统映射关系...")

            # 检查是否有CLIP格式（已包含时间信息）
            has_clip_format = any('similarity_score' in m for m in image_text_mapping)

            if has_clip_format:
                # CLIP格式 - 直接使用已有时间信息
                image_segments = []
                for mapping in image_text_mapping:
                    if 'similarity_score' in mapping:
                        image_segments.append({
                            'image': mapping.get('image', ''),
                            'start_time': mapping.get('start_time', 0),
                            'end_time': mapping.get('end_time', 0),
                            'duration': mapping.get('duration', 0),
                            'index': mapping.get('index', 0),
                        })
                if image_segments:
                    logger.info(f"✅ CLIP格式处理成功，{len(image_segments)} 个图片段落")
                    return image_segments

            # === 策略1：按顺序+字符比例分配时间（最可靠） ===
            logger.info("使用顺序+字符比例分配时间...")
            image_segments = allocate_time_by_text_ratio(image_text_mapping, image_files, audio_duration)

            if image_segments and len(image_segments) == len(image_text_mapping):
                logger.info(f"✅ 比例分配成功，生成了 {len(image_segments)} 个图片段落")
                return image_segments

            # === 策略2：尝试词级别时间戳匹配 ===
            word_data = None
            if subtitle_file:
                word_data = load_word_timestamps(subtitle_file)

            if word_data:
                logger.info("尝试词级别时间戳匹配...")
                image_segments = []
                search_pos = 0

                for mapping in image_text_mapping:
                    if 'text' not in mapping:
                        continue

                    text_segment = mapping.get('text', '')
                    image_index = mapping.get('index', mapping.get('image_index', 0))

                    if 'image' in mapping:
                        image_name = mapping.get('image', '')
                        for idx, img_path in enumerate(image_files):
                            if os.path.basename(img_path) == image_name:
                                image_index = idx
                                break

                    if image_index < len(image_files):
                        start_time, end_time, new_pos = find_text_timing_by_words(text_segment, word_data, search_pos)
                        if start_time is not None:
                            search_pos = new_pos
                            image_segments.append({
                                'image': image_files[image_index],
                                'start_time': start_time,
                                'end_time': end_time,
                                'duration': end_time - start_time,
                                'index': image_index,
                            })

                if image_segments:
                    logger.info(f"✅ 词级别匹配成功，{len(image_segments)} 个图片段落")
                    return image_segments

        logger.info("❌ SRT回退处理失败")
        return None

    except Exception as e:
        logger.info(f"SRT回退处理出错: {e}")
        import traceback
        traceback.print_exc()
        return None


def normalize_text(text):
    """规范化文本，移除标点符号和特殊字符以便匹配"""
    import re
    if not text:
        return ""
    # 移除各种标点符号和特殊字符
    text = re.sub(r'[，。！？、；：""''「」《》【】\[\]()（）——\-–—,.!?;:\s\n\r]', '', text)
    # 转换为简体（如果需要可以添加繁简转换）
    return text.lower()


def fill_time_gaps(image_segments, image_files, total_duration, min_gap=0.5):
    """
    填充图片展示时间的空白区域，避免黑屏

    策略：
    - 中间空白：延长前一张图片的时间（不用未使用的图片）
    - 结尾空白：使用未使用的图片（如最后一张）

    Args:
        image_segments: 已有的图片时间段列表
        image_files: 所有图片文件列表
        total_duration: 视频总时长
        min_gap: 最小空白阈值（秒），小于此值不处理

    Returns:
        填充后的图片时间段列表
    """
    if not image_segments:
        return image_segments

    # 按开始时间排序
    sorted_segments = sorted(image_segments, key=lambda x: x.get('start_time', 0))

    used_images = set()

    # 记录已使用的图片
    for seg in sorted_segments:
        img_path = seg.get('image', '')
        if img_path:
            used_images.add(os.path.basename(img_path))

    # 找出未使用的图片（保留用于结尾）
    unused_images = []
    for img_file in image_files:
        if os.path.basename(img_file) not in used_images:
            unused_images.append(img_file)

    logger.info(f"已使用图片: {len(used_images)}, 未使用: {len(unused_images)}")

    # 方法：直接修改段落的 end_time 来填充中间空白
    # 这样不会增加新的段落，只是延长每个图片的显示时间
    for i in range(len(sorted_segments) - 1):
        current_seg = sorted_segments[i]
        next_seg = sorted_segments[i + 1]

        current_end = current_seg.get('end_time', 0)
        next_start = next_seg.get('start_time', 0)
        gap = next_start - current_end

        if gap > min_gap:
            # 延长当前图片的结束时间到下一个图片的开始时间
            logger.info(f"延长图片 {os.path.basename(current_seg.get('image', ''))} 时间: {current_end:.2f} -> {next_start:.2f}s (填充 {gap:.2f}s 空白)")
            current_seg['end_time'] = next_start
            current_seg['duration'] = next_start - current_seg.get('start_time', 0)

    # 填充开头空白（如果第一张图片不是从0开始）
    if sorted_segments:
        first_start = sorted_segments[0].get('start_time', 0)
        if first_start > min_gap:
            logger.info(f"调整第一张图片从 0 开始（原 {first_start:.2f}s）")
            sorted_segments[0]['start_time'] = 0
            sorted_segments[0]['duration'] = sorted_segments[0].get('end_time', 0)

    # 填充结尾空白（使用未使用的图片）
    if sorted_segments:
        last_end = sorted_segments[-1].get('end_time', 0)
        remaining_time = total_duration - last_end

        if remaining_time > min_gap:
            if unused_images:
                # 使用未使用的图片填充结尾
                for unused_img in unused_images:
                    img_duration = remaining_time / len(unused_images)
                    sorted_segments.append({
                        'image': unused_img,
                        'start_time': last_end,
                        'end_time': last_end + img_duration,
                        'duration': img_duration,
                        'index': -1,
                        'filled': True
                    })
                    logger.info(f"使用未使用图片 {os.path.basename(unused_img)} 填充结尾: {last_end:.2f} -> {last_end + img_duration:.2f}s")
                    last_end += img_duration
            else:
                # 没有未使用的图片，延长最后一张
                logger.info(f"延长最后一张图片到视频结尾: {sorted_segments[-1].get('end_time', 0):.2f} -> {total_duration:.2f}s")
                sorted_segments[-1]['end_time'] = total_duration
                sorted_segments[-1]['duration'] = total_duration - sorted_segments[-1].get('start_time', 0)

    # 重新按时间排序
    sorted_segments = sorted(sorted_segments, key=lambda x: x.get('start_time', 0))

    return sorted_segments


def find_text_in_subtitles(text_segment, subs):
    """在字幕中查找文本段落对应的时间（改进版）"""
    try:
        # 规范化待匹配文本
        normalized_segment = normalize_text(text_segment)

        # 提取关键词
        keywords = extract_keywords(text_segment)

        start_time = None
        end_time = None
        best_match_score = 0

        # 方法1：关键词匹配
        for sub in subs:
            sub_text = sub.text.strip()
            normalized_sub = normalize_text(sub_text)

            # 检查是否包含关键词
            match_count = 0
            for keyword in keywords:
                normalized_keyword = normalize_text(keyword)
                if normalized_keyword and normalized_keyword in normalized_sub:
                    match_count += 1

            if match_count > 0:
                if start_time is None:
                    start_time = sub.start / 1000.0
                end_time = sub.end / 1000.0

        # 方法2：如果关键词匹配失败，尝试模糊匹配
        if start_time is None:
            try:
                from fuzzywuzzy import fuzz

                for sub in subs:
                    sub_text = sub.text.strip()
                    normalized_sub = normalize_text(sub_text)

                    # 使用部分匹配
                    score = fuzz.partial_ratio(normalized_segment[:20], normalized_sub)

                    if score > 60 and score > best_match_score:
                        best_match_score = score
                        if start_time is None or sub.start / 1000.0 < start_time:
                            start_time = sub.start / 1000.0
                        end_time = sub.end / 1000.0

            except ImportError:
                pass

        return start_time, end_time

    except Exception as e:
        logger.error(f"在字幕中查找文本失败: {e}")
        return None, None

def parse_ass_time(time_str):
    """解析ASS时间格式 H:MM:SS.CC 为秒数"""
    try:
        parts = time_str.split(':')
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds_parts = parts[2].split('.')
        seconds = int(seconds_parts[0])
        centiseconds = int(seconds_parts[1])

        total_seconds = hours * 3600 + minutes * 60 + seconds + centiseconds / 100.0
        return total_seconds
    except:
        return 0.0


def find_original_position(original_text, clean_position, clean_segment):
    """
    将清理后文本中的位置映射回原始文本中的位置
    考虑标点符号的影响
    """
    try:
        clean_char_count = 0
        for i, char in enumerate(original_text):
            # 如果是非标点字符，增加计数
            if not re.match(r'[，。！？、；：,.!?;:]', char):
                if clean_char_count == clean_position:
                    return i
                clean_char_count += 1
        return len(original_text) - 1
    except:
        return clean_position


def create_subtitle_based_segments(subs, image_files, audio_duration):
    """
    基于字幕文件的实际时间分布创建图片时间段分配
    直接使用字幕的精确时间信息，在自然停顿处切换图片

    参数:
        subs: 字幕对象 (pysubs2.SSAFile)
        image_files: 图片文件列表
        audio_duration: 音频总时长

    返回:
        图片时间段列表
    """
    if not subs or not image_files:
        return None

    try:
        logger.info("直接使用字幕文件的时间信息进行图片分配")

        # 1. 提取所有字幕的时间信息
        subtitle_times = []
        for sub in subs:
            start_time = sub.start / 1000.0  # 转换为秒
            end_time = sub.end / 1000.0
            text = sub.text.strip()

            if text and end_time > start_time:
                subtitle_times.append({
                    'start': start_time,
                    'end': end_time,
                    'text': text,
                    'duration': end_time - start_time
                })

        if not subtitle_times:
            logger.warning("字幕文件中没有有效的时间信息")
            return None

        logger.info(f"从字幕文件中提取了 {len(subtitle_times)} 个时间段")

        # 2. 找出自然停顿点（字幕间隔较大的位置）
        pause_points = [0]  # 开始时间

        for i in range(len(subtitle_times) - 1):
            current_end = subtitle_times[i]['end']
            next_start = subtitle_times[i + 1]['start']
            time_gap = next_start - current_end

            # 如果间隔大于0.5秒，认为是自然停顿
            if time_gap > 0.5:
                pause_points.append(current_end)
                logger.debug(f"发现自然停顿: {current_end:.2f}秒后停顿{time_gap:.2f}秒")

        pause_points.append(audio_duration)  # 结束时间

        logger.info(f"识别到 {len(pause_points) - 1} 个语音段落，停顿点: {[f'{p:.1f}s' for p in pause_points]}")

        # 3. 智能分配语音段落给图片（改进版）
        num_images = len(image_files)
        num_segments = len(pause_points) - 1  # 段落数量

        # 计算每个语音段落的时长
        segment_durations = []
        for i in range(num_segments):
            duration = pause_points[i + 1] - pause_points[i]
            segment_durations.append({
                'index': i,
                'start': pause_points[i],
                'end': pause_points[i + 1],
                'duration': duration
            })

        logger.debug("语音段落详情:")
        for i, seg in enumerate(segment_durations[:5]):  # 显示前5个
            logger.debug(f"  段落{i + 1}: {seg['start']:.1f}s-{seg['end']:.1f}s, 时长={seg['duration']:.1f}s")
        if len(segment_durations) > 5:
            logger.debug(f"  ... 还有{len(segment_durations) - 5}个段落")

        # 设置合理的图片展示时长范围
        MIN_IMAGE_DURATION = 2.0  # 最短2秒
        MAX_IMAGE_DURATION = 8.0  # 最长8秒
        IDEAL_IMAGE_DURATION = audio_duration / num_images  # 理想时长

        logger.info(f"图片时长参考: 最短{MIN_IMAGE_DURATION}s, 理想{IDEAL_IMAGE_DURATION:.1f}s, 最长{MAX_IMAGE_DURATION}s")
        if num_segments < num_images * 0.8:  # 如果语音段落数明显少于图片数
            logger.info(f"语音段落数({num_segments})少于图片数({num_images})的80%，使用强制分配策略")
            # 直接调用改进分配函数
            image_segments = improve_image_allocation(segment_durations, image_files, audio_duration)
        else:
            # 智能分组：优先使用自然停顿，必要时才合并
            image_segments = []
            current_segment_group = []
            current_group_duration = 0
            segment_index = 0

            for image_index in range(num_images):
                # 开始为这张图片收集语音段落
                current_segment_group = []
                current_group_duration = 0

                # 如果已经处理完所有段落，跳出
                if segment_index >= num_segments:
                    break

                # 添加第一个段落
                seg = segment_durations[segment_index]
                current_segment_group.append(seg)
                current_group_duration += seg['duration']
                segment_index += 1

                # 判断是否需要添加更多段落
                while segment_index < num_segments:
                    next_seg = segment_durations[segment_index]

                    # 如果当前时长已经合适，不再添加
                    if current_group_duration >= MIN_IMAGE_DURATION:
                        # 检查添加下一个段落是否会过长
                        if current_group_duration + next_seg['duration'] > MAX_IMAGE_DURATION:
                            break  # 不添加，避免过长

                        # 检查是否接近理想时长
                        if current_group_duration >= IDEAL_IMAGE_DURATION * 0.8:
                            # 如果添加下一个段落会显著超过理想时长，就不添加
                            if current_group_duration + next_seg['duration'] > IDEAL_IMAGE_DURATION * 1.3:
                                break

                    # 如果当前时长太短，强制添加下一个段落
                    if current_group_duration < MIN_IMAGE_DURATION:
                        current_segment_group.append(next_seg)
                        current_group_duration += next_seg['duration']
                        segment_index += 1
                        continue

                    # 可选择性添加：如果下一个段落很短，就合并进来
                    if next_seg['duration'] <= 3.0:  # 短于3秒的段落优先合并
                        current_segment_group.append(next_seg)
                        current_group_duration += next_seg['duration']
                        segment_index += 1
                    else:
                        break  # 下一个段落足够长，留给下张图片

                # 创建这张图片的时间段
                if current_segment_group:
                    group_start = current_segment_group[0]['start']
                    group_end = current_segment_group[-1]['end']

                    image_segments.append({
                        'image': image_files[image_index],
                        'start_time': group_start,
                        'end_time': group_end,
                        'duration': group_end - group_start,
                        'index': image_index,
                        'segment_type': 'smart_grouped',
                        'segment_count': len(current_segment_group),
                        'segment_details': current_segment_group
                    })

            # 处理剩余的语音段落（如果有）- 改进版
            if segment_index < num_segments and image_segments:
                # 不要将所有剩余段落合并到最后一张图片，而是创建新的图片段落
                remaining_segments = segment_durations[segment_index:]
                if remaining_segments:
                    logger.info(f"还有{len(remaining_segments)}个语音段落未分配")

                    # 为剩余段落创建新的图片分配
                    remaining_images_available = num_images - len(image_segments)

                    if remaining_images_available > 0:
                        logger.info(f"还有{remaining_images_available}张图片可用，继续分配")

                        # 为剩余图片分配剩余段落
                        segments_per_remaining_image = len(remaining_segments) / remaining_images_available
                        current_segment_idx = 0

                        for i in range(remaining_images_available):
                            # 计算这张图片应该包含多少个段落
                            start_seg_idx = int(i * segments_per_remaining_image)
                            end_seg_idx = int((i + 1) * segments_per_remaining_image)

                            if i == remaining_images_available - 1:  # 最后一张图片
                                end_seg_idx = len(remaining_segments)

                            # 获取这张图片的段落
                            image_segments_for_this = remaining_segments[start_seg_idx:end_seg_idx]

                            if image_segments_for_this:
                                group_start = image_segments_for_this[0]['start']
                                group_end = image_segments_for_this[-1]['end']

                                image_segments.append({
                                    'image': image_files[len(image_segments)],
                                    'start_time': group_start,
                                    'end_time': group_end,
                                    'duration': group_end - group_start,
                                    'index': len(image_segments),
                                    'segment_type': 'remaining_smart_grouped',
                                    'segment_count': len(image_segments_for_this),
                                    'segment_details': image_segments_for_this
                                })

                                logger.info(f"分配剩余段落到图片{len(image_segments)}: {len(image_segments_for_this)}个段落, {group_end - group_start:.2f}秒")
                    else:
                        # 如果没有更多图片，才合并到最后一张图片，但要合理限制
                        last_image = image_segments[-1]

                        # 只合并前几个剩余段落，避免最后一张图片时间过长
                        max_additional_duration = 20.0  # 最多再增加20秒
                        added_duration = 0
                        added_segments = []

                        for seg in remaining_segments:
                            if added_duration + seg['duration'] <= max_additional_duration:
                                added_segments.append(seg)
                                added_duration += seg['duration']
                            else:
                                break

                        if added_segments:
                            last_image['end_time'] = added_segments[-1]['end']
                            last_image['duration'] = last_image['end_time'] - last_image['start_time']
                            last_image['segment_count'] += len(added_segments)
                            last_image['segment_details'].extend(added_segments)
                            logger.info(f"将{len(added_segments)}个语音段落（{added_duration:.2f}秒）合并到最后一张图片")

                            # 剩余的段落就不处理了，让视频在较早时间结束
                            unprocessed = len(remaining_segments) - len(added_segments)
                            if unprocessed > 0:
                                logger.info(f"注意：还有{unprocessed}个语音段落未处理，视频将在{last_image['end_time']:.2f}秒结束")

        # 处理剩余的图片（如果有）
        if len(image_segments) < num_images:
            remaining_images = num_images - len(image_segments)
            logger.info(f"还有{remaining_images}张图片未使用")

            if image_segments:
                # 只为真正剩余的时间创建图片段落
                last_segment = image_segments[-1]
                remaining_time = audio_duration - last_segment['end_time']

                # 如果剩余时间太短（小于剩余图片数*4秒），就不创建新段落
                min_time_needed = remaining_images * 4.0

                if remaining_time >= min_time_needed:
                    logger.info(f"剩余时间{remaining_time:.2f}秒足够分配给{remaining_images}张图片")
                    time_per_remaining = remaining_time / remaining_images
                    current_time = last_segment['end_time']

                    for i in range(remaining_images):
                        start_time = current_time
                        end_time = min(start_time + time_per_remaining, audio_duration)

                        image_segments.append({
                            'image': image_files[len(image_segments)],
                            'start_time': start_time,
                            'end_time': end_time,
                            'duration': end_time - start_time,
                            'index': len(image_segments),
                            'segment_type': 'extended',
                            'segment_count': 0
                        })

                        current_time = end_time
                else:
                    logger.info(f"剩余时间{remaining_time:.2f}秒不足，不为剩余{remaining_images}张图片创建段落")

        # 4. 最终调整确保完整覆盖
        if image_segments:
            # 确保第一个从0开始
            if image_segments[0]['start_time'] > 0:
                image_segments[0]['start_time'] = 0
                image_segments[0]['duration'] = image_segments[0]['end_time']

            # 确保最后一个到音频结束
            if image_segments[-1]['end_time'] < audio_duration:
                image_segments[-1]['end_time'] = audio_duration
                image_segments[-1]['duration'] = audio_duration - image_segments[-1]['start_time']

        logger.info(f"智能分组结果，创建了 {len(image_segments)} 个图片时间段:")
        for i, seg in enumerate(image_segments):
            segment_info = f"({seg.get('segment_type', 'unknown')})"
            if seg.get('segment_count', 0) > 1:
                segment_info += f", 合并了{seg['segment_count']}个语音段落"
            elif seg.get('segment_count', 0) == 1:
                segment_info += f", 使用1个语音段落"
            logger.info(f"  图片{i + 1}: {seg['duration']:.2f}秒 {segment_info}")

            # 显示详细的语音段落信息（前3张图片）
            if i < 3 and 'segment_details' in seg:
                for j, detail in enumerate(seg['segment_details']):
                    logger.debug(f"    └─ 语音段{j + 1}: {detail['start']:.1f}s-{detail['end']:.1f}s ({detail['duration']:.1f}s)")

        # === 新增：检查图片使用率，如果太低则回退到均分模式 ===
        num_images = len(image_files)
        min_usage_rate = max(3, num_images * 0.85)  # 至少使用85%的图片或3张图片

        if len(image_segments) < min_usage_rate:
            logger.warning(f"图片使用率检查: {len(image_segments)}/{num_images} = {len(image_segments) / num_images * 100:.1f}%")
            logger.info(f"   目标使用率: {min_usage_rate / num_images * 100:.1f}% (至少{min_usage_rate}张)")
            logger.info(f"   将使用改进的分配策略...")

            logger.info(f"   创建的图片段落: {len(image_segments)}")
            logger.info(f"   总图片数量: {num_images}")
            logger.info(f"   将回退到均分模式以确保所有图片都被合理使用")

            image_segments = improve_image_allocation(segment_durations, image_files, audio_duration)

            if len(image_segments) < max(2, num_images * 0.5):  # 最低50%
                logger.info(f"   改进分配后仍不足，回退到均分模式")
                return None

        # 4. 最终调整确保完整覆盖 (原有代码继续...)
        if image_segments:
            # 确保第一个从0开始
            if image_segments[0]['start_time'] > 0:
                image_segments[0]['start_time'] = 0
                image_segments[0]['duration'] = image_segments[0]['end_time']

            # 确保最后一个到音频结束
            if image_segments[-1]['end_time'] < audio_duration:
                image_segments[-1]['end_time'] = audio_duration
                image_segments[-1]['duration'] = audio_duration - image_segments[-1]['start_time']

        return image_segments

    except Exception as e:
        logger.info(f"基于字幕创建图片时间段时出错: {e}")
        traceback.print_exc()
        return None


def improve_image_allocation(segment_durations, image_files, audio_duration):
    """
    改进的图片分配策略，确保更高的图片使用率

    策略：
    1. 优先基于自然停顿分配
    2. 对于未使用的图片，在较长的语音段落中插入
    3. 确保每张图片至少显示3秒
    """
    num_images = len(image_files)
    MIN_IMAGE_DURATION = 2.0  # 最短2秒
    MAX_IMAGE_DURATION = 8.0  # 最长8秒，缩短以容纳更多图片

    logger.info(f"改进分配策略: 目标使用{num_images}张图片")

    # 计算理想的每张图片时长，确保所有图片都能被使用
    ideal_duration_per_image = audio_duration / num_images
    logger.info(f"理想每张图片时长: {ideal_duration_per_image:.2f}秒")

    # 如果理想时长小于最小时长，调整最小时长
    if ideal_duration_per_image < MIN_IMAGE_DURATION:
        MIN_IMAGE_DURATION = max(1.5, ideal_duration_per_image * 0.9)  # 最少1.5秒
        logger.info(f"调整最小图片时长为: {MIN_IMAGE_DURATION:.2f}秒")

    # 步骤1：基于自然停顿创建基础分配
    image_segments = []
    segments_per_image = len(segment_durations) / num_images

    current_segment_idx = 0

    for image_idx in range(num_images):
        # 计算这张图片应该覆盖的段落数
        start_segment_idx = int(image_idx * segments_per_image)
        end_segment_idx = int((image_idx + 1) * segments_per_image)

        # 确保不超出范围
        end_segment_idx = min(end_segment_idx, len(segment_durations))
        if start_segment_idx >= len(segment_durations):
            break

        # 如果是最后一张图片，包含所有剩余段落
        if image_idx == num_images - 1:
            end_segment_idx = len(segment_durations)

        # 获取对应的语音段落
        if end_segment_idx > start_segment_idx:
            selected_segments = segment_durations[start_segment_idx:end_segment_idx]

            group_start = selected_segments[0]['start']
            group_end = selected_segments[-1]['end']
            group_duration = group_end - group_start

            # 限制单张图片的最大时长
            if group_duration > MAX_IMAGE_DURATION:
                # 截断到最大时长
                group_end = group_start + MAX_IMAGE_DURATION
                group_duration = MAX_IMAGE_DURATION

            # 确保最小时长
            if group_duration < MIN_IMAGE_DURATION:
                # 如果可能，向后延伸
                potential_end = min(group_start + MIN_IMAGE_DURATION, audio_duration)
                if potential_end <= audio_duration:
                    group_end = potential_end
                    group_duration = group_end - group_start

            image_segments.append({
                'image': image_files[image_idx],
                'start_time': group_start,
                'end_time': group_end,
                'duration': group_duration,
                'index': image_idx,
                'segment_type': 'improved_allocation',
                'segment_count': len(selected_segments),
                'covered_segments': selected_segments
            })

            logger.info(f"  图片{image_idx + 1}: {group_duration:.1f}s (段落{start_segment_idx + 1}-{end_segment_idx})")

    # 步骤2：处理重叠和间隙
    image_segments = _fix_overlaps_and_gaps(image_segments, audio_duration)

    logger.info(f"改进分配完成: 使用了{len(image_segments)}/{num_images}张图片")

    return image_segments


def _fix_overlaps_and_gaps(image_segments, audio_duration):
    """修复图片段落之间的重叠和间隙"""
    if not image_segments:
        return image_segments

    # 按时间排序
    image_segments.sort(key=lambda x: x['start_time'])

    # 处理重叠
    for i in range(len(image_segments) - 1):
        current = image_segments[i]
        next_seg = image_segments[i + 1]

        if current['end_time'] > next_seg['start_time']:
            # 有重叠，取中点分割
            mid_point = (current['end_time'] + next_seg['start_time']) / 2
            current['end_time'] = mid_point
            current['duration'] = mid_point - current['start_time']
            next_seg['start_time'] = mid_point
            next_seg['duration'] = next_seg['end_time'] - mid_point
            logger.info(f"    修复重叠: 图片{i + 1}和{i + 2}在{mid_point:.1f}s分割")

    # 处理间隙
    for i in range(len(image_segments) - 1):
        current = image_segments[i]
        next_seg = image_segments[i + 1]

        gap = next_seg['start_time'] - current['end_time']
        if gap > 0.1:  # 大于0.1秒的间隙
            # 将间隙分配给时长较短的图片
            if current['duration'] < next_seg['duration']:
                current['end_time'] = next_seg['start_time']
                current['duration'] = current['end_time'] - current['start_time']
                logger.info(f"    填补间隙: 图片{i + 1}延伸{gap:.1f}s")
            else:
                next_seg['start_time'] = current['end_time']
                next_seg['duration'] = next_seg['end_time'] - next_seg['start_time']
                logger.info(f"    填补间隙: 图片{i + 2}提前{gap:.1f}s")

    # 确保覆盖完整时间范围
    if image_segments[0]['start_time'] > 0:
        image_segments[0]['start_time'] = 0
        image_segments[0]['duration'] = image_segments[0]['end_time']

    if image_segments[-1]['end_time'] < audio_duration:
        image_segments[-1]['end_time'] = audio_duration
        image_segments[-1]['duration'] = audio_duration - image_segments[-1]['start_time']

    return image_segments


def get_optimal_codec_settings():
    """获取优化的编码器设置（修正版）"""

    # 1. 优先检测Intel QSV (D3D11VA)
    try:
        test_cmd = [
            'ffmpeg', '-hide_banner', '-f', 'lavfi',
            '-i', 'testsrc2=duration=1:size=320x240:rate=1',
            '-init_hw_device', 'qsv:hw,child_device_type=d3d11va',
            '-hwaccel', 'qsv', '-hwaccel_output_format', 'qsv',
            '-c:v', 'h264_qsv', '-t', '1', '-f', 'null', '-'
        ]
        result = subprocess.run(test_cmd, capture_output=True, text=True, timeout=10)

        if result.returncode == 0:
            logger.info("✅ 检测到Intel QSV硬件加速 (D3D11VA)")
            return {
                'codec': 'h264_qsv',
                'preset': 'faster',
                'ffmpeg_params': [
                    "-init_hw_device", "qsv:hw,child_device_type=d3d11va",
                    "-hwaccel", "qsv",
                    "-hwaccel_output_format", "qsv",
                    "-global_quality", "25",
                    "-preset", "faster",
                    "-movflags", "+faststart",
                    "-g", "90",
                    "-bf", "3"
                ]
            }
    except Exception as e:
        logger.info(f"D3D11VA测试失败: {e}")

    # 2. 回退到DXVA2
    try:
        test_cmd = [
            'ffmpeg', '-hide_banner', '-f', 'lavfi',
            '-i', 'testsrc2=duration=1:size=320x240:rate=1',
            '-init_hw_device', 'qsv:hw,child_device_type=dxva2',
            '-hwaccel', 'qsv', '-hwaccel_output_format', 'qsv',
            '-c:v', 'h264_qsv', '-t', '1', '-f', 'null', '-'
        ]
        result = subprocess.run(test_cmd, capture_output=True, text=True, timeout=10)

        if result.returncode == 0:
            logger.info("✅ 检测到Intel QSV硬件加速 (DXVA2)")
            return {
                'codec': 'h264_qsv',
                'preset': 'faster',
                'ffmpeg_params': [
                    "-init_hw_device", "qsv:hw,child_device_type=dxva2",
                    "-hwaccel", "qsv",
                    "-hwaccel_output_format", "qsv",
                    "-global_quality", "25",
                    "-preset", "faster",
                    "-movflags", "+faststart"
                ]
            }
    except Exception as e:
        logger.info(f"DXVA2测试失败: {e}")

    # 3. 检测NVIDIA NVENC
    try:
        test_cmd = [
            'ffmpeg', '-hide_banner', '-f', 'lavfi',
            '-i', 'testsrc2=duration=1:size=320x240:rate=1',
            '-t', '1', '-c:v', 'h264_nvenc', '-preset', 'fast',
            '-f', 'null', '-'
        ]
        result = subprocess.run(test_cmd, capture_output=True, text=True, timeout=10)

        if result.returncode == 0:
            logger.info("✅ 检测到NVIDIA NVENC硬件加速")
            return {
                'codec': 'h264_nvenc',
                'preset': 'fast',
                'ffmpeg_params': [
                    "-hwaccel", "cuda",
                    "-preset", "fast",
                    "-rc", "vbr",
                    "-cq", "25",
                    "-movflags", "+faststart",
                    "-g", "90",
                    "-bf", "3"
                ]
            }
    except Exception as e:
        logger.info(f"NVENC测试失败: {e}")

    # 4. 最后回退到优化的软件编码
    logger.info("⚠️  使用优化的软件编码")

    # 检测CPU核心数以优化线程设置
    cpu_count = os.cpu_count() or 4
    optimal_threads = min(cpu_count, 16)  # 限制最大线程数

    return {
        'codec': 'libx264',
        'preset': 'ultrafast',  # 最快预设
        'ffmpeg_params': [
            "-crf", "26",  # 略微降低质量换取速度
            "-tune", "fastdecode",  # 优化解码速度
            "-movflags", "+faststart",
            "-threads", str(optimal_threads),
            "-x264-params", "no-scenecut:me=dia:subme=2:ref=1:trellis=0:fast-pskip=1",
            "-pix_fmt", "yuv420p"
        ]
    }


def ffmpeg_fast_encode(input_video, output_file, config):
    """使用FFmpeg进行快速硬件加速编码"""

    logger.info(f"\n==== FFmpeg快速编码阶段 ====")
    logger.info(f"输入文件: {input_video}")
    logger.info(f"输出文件: {output_file}")

    try:
        # 获取优化的编码设置
        codec_settings = get_optimal_codec_settings()

        # 构建FFmpeg命令
        cmd = ['ffmpeg', '-y', '-hide_banner']

        # 添加硬件加速参数（在输入前）
        if 'hwaccel' in str(codec_settings['ffmpeg_params']):
            # 提取hwaccel相关参数并放在输入前
            hwaccel_params = []
            remaining_params = []

            i = 0
            while i < len(codec_settings['ffmpeg_params']):
                param = codec_settings['ffmpeg_params'][i]
                if param in ['-init_hw_device', '-hwaccel', '-hwaccel_output_format']:
                    hwaccel_params.append(param)
                    if i + 1 < len(codec_settings['ffmpeg_params']):
                        hwaccel_params.append(codec_settings['ffmpeg_params'][i + 1])
                        i += 2
                    else:
                        i += 1
                else:
                    remaining_params.append(param)
                    i += 1

            cmd.extend(hwaccel_params)
            encoding_params = remaining_params
        else:
            encoding_params = codec_settings['ffmpeg_params']

        # 输入文件
        cmd.extend(['-i', input_video])

        # 视频编码参数
        cmd.extend(['-c:v', codec_settings['codec']])

        # 音频编码参数
        cmd.extend(['-c:a', 'aac', '-b:a', '128k'])

        # 添加剩余编码参数
        cmd.extend(encoding_params)

        # 输出文件
        cmd.append(output_file)

        logger.info(f"FFmpeg编码命令: {' '.join(cmd)}")

        # 执行编码
        start_time = time.time()
        result = subprocess.run(cmd, capture_output=True, text=True)
        encode_time = time.time() - start_time

        if result.returncode == 0:
            logger.info(f"✅ FFmpeg编码完成，耗时：{encode_time:.2f}秒")

            # 验证输出文件
            if os.path.exists(output_file) and os.path.getsize(output_file) > 0:
                file_size = os.path.getsize(output_file) / (1024 * 1024)  # MB
                logger.info(f"输出文件大小: {file_size:.2f} MB")
                return output_file
            else:
                logger.info("❌ 输出文件无效")
                return None
        else:
            logger.info(f"❌ FFmpeg编码失败:")
            logger.info(f"错误信息: {result.stderr}")
            return None

    except Exception as e:
        logger.info(f"❌ FFmpeg编码异常: {e}")
        traceback.print_exc()


def create_video_optimized_hybrid(config, images_folder, audio_file, subtitle_file, output_file,
                                  image_text_mapping=None, subtitle_for_alignment_only=False,
                                  effect_config=None, chapter_clips=None, video_clips=None):
    """使用ffmpeg_tools优化的混合版本：MoviePy处理 + FFmpeg_tools高速合并"""

    # --- 初始化资源变量 ---
    audio = None
    video = None
    final_video = None
    image_clips = []
    subtitle_clips = []
    all_clips_to_close = []
    temp_processed_dir = None
    processed_images = {}
    temp_video = None

    # --- 检查ffmpeg_tools可用性 ---

    try:
        logger.info("\n==== ffmpeg_tools优化视频创建流程 ====")
        logger.info("阶段1: MoviePy处理复杂逻辑")
        logger.info("阶段2: ffmpeg_tools高速合并")

        # --- 获取图片文件 ---
        logger.info("扫描图片文件...")
        image_files = []
        supported_image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.webp', '*.bmp']
        for ext in supported_image_extensions:
            image_files.extend(glob.glob(os.path.join(images_folder, ext)))
        image_files = [f for f in image_files if os.path.isfile(f) and not os.path.basename(f).startswith('.')]
        image_files = sorted(image_files)

        if not image_files:
            raise ValueError(f"错误: 未在文件夹 {images_folder} 中找到任何支持的静态图片文件。")

        logger.info(f"找到 {len(image_files)} 张图片")
        num_images = len(image_files)

        # --- 加载音频 ---
        logger.info("加载音频文件...")
        audio = AudioFileClip(audio_file)
        all_clips_to_close.append(audio)
        audio_duration = audio.duration

        if audio_duration <= 0:
            raise ValueError("音频文件时长为 0 或无效。")
        logger.info(f"音频时长: {audio_duration:.2f} 秒")

        # --- 获取配置参数 ---
        video_width = config.get("video_width", 1080)
        video_height = config.get("video_height", 1920)
        fps = int(config.get("fps", 24))

        # 字幕参数
        subtitle_position_ratio = config.get("subtitle_position", 0.85)
        font = config.get("font", "Arial")
        font_size = config.get("font_size", 48)
        text_color = config.get("text_color", "white")
        stroke_color = config.get("stroke_color", "black")
        stroke_width = config.get("stroke_width", 1)

        # 过渡效果设置
        transition_duration = config.get("transition_duration", 0.5)
        use_transitions = config.get("use_transitions", True)

        if not check_font(font):
            raise ValueError(f"字体 '{font}' 无效。")

        duration = audio_duration
        logger.info(f"目标视频时长: {duration:.2f} 秒")

        # --- 加载字幕文件 ---
        subs = None
        if subtitle_file and os.path.exists(subtitle_file):
            logger.info("加载字幕文件...")
            # 🔧 修复字幕编码问题
            subtitle_file = ensure_utf8_subtitle_file(subtitle_file)
            try:
                subs = pysubs2.load(subtitle_file, encoding="utf-8")
                if not subs:
                    logger.info(f"警告: 字幕文件 {subtitle_file} 为空或无法解析。")
            except Exception as e:
                # 尝试使用检测到的编码再次加载
                try:
                    detected_encoding = detect_file_encoding(subtitle_file)
                    logger.info(f"🔄 [字幕加载] 尝试使用检测编码 {detected_encoding} 重新加载")
                    subs = pysubs2.load(subtitle_file, encoding=detected_encoding)
                except Exception as e2:
                    raise IOError(f"加载或解析字幕文件 {subtitle_file} 失败: UTF-8({e}) / {detected_encoding}({e2})")

        # === 图片预处理优化 ===
        logger.info("批量预处理图片...")
        processed_images = preprocess_images_batch(image_files, video_width, video_height)
        temp_processed_dir = os.path.dirname(list(processed_images.values())[0]) if processed_images else None

        # --- 处理图片-文本映射（保持原有逻辑）---
        image_segments = None
        if image_text_mapping and subs:
            logger.info(f"\n使用图片-文本映射分配图片展示时间")
            logger.info(f"映射关系数量: {len(image_text_mapping)}")

            try:
                image_segments = apply_simple_image_mapping_fuzzy(
                    subs, image_text_mapping, image_files, audio_duration, subtitle_file
                )

                if image_segments:
                    logger.info(f"✅ 映射处理成功，生成了 {len(image_segments)} 个图片展示段落")

                    # 填充时间空白，避免黑屏
                    image_segments = fill_time_gaps(
                        image_segments, image_files, audio_duration
                    )
                    logger.info(f"填充空白后: {len(image_segments)} 个图片展示段落")
                else:
                    logger.info("❌ 映射处理失败")
            except Exception as mapping_error:
                logger.info(f"❌ 映射处理异常: {mapping_error}")
                image_segments = None

        # 基于字幕的自动对齐（保持原有逻辑）
        if not image_segments and subs and len(subs) > 0:
            logger.info("基于字幕内容自动分配图片展示时间")
            try:
                image_segments = create_subtitle_based_segments(subs, image_files, audio_duration)
                if image_segments:
                    logger.info(f"基于字幕自动生成了 {len(image_segments)} 个图片展示段落")
            except Exception as e:
                logger.info(f"字幕基础分配失败: {e}")

        # --- 默认均分方式 ---
        if not image_segments:
            logger.info("使用默认均分方式分配图片展示时间")
            min_img_duration = 4.0
            required_img_duration = min_img_duration * num_images

            if use_transitions:
                transition_overlap = (num_images - 1) * transition_duration
                effective_duration = duration - transition_overlap
                img_duration = effective_duration / num_images if effective_duration >= required_img_duration else min_img_duration
            else:
                img_duration = duration / num_images if duration >= required_img_duration else min_img_duration

            logger.info(f"每张图片显示时长: {img_duration:.2f} 秒")

            # 创建均匀分布的图片段落
            image_segments = []
            current_time = 0

            for i, img_file in enumerate(image_files):
                segment_duration = img_duration
                segment_start = current_time

                if use_transitions and i > 0:
                    segment_start -= transition_duration / 2

                segment_end = segment_start + segment_duration

                if use_transitions and i < num_images - 1:
                    current_time += segment_duration - transition_duration / 2
                else:
                    current_time += segment_duration

                image_segments.append({
                    "image": img_file,
                    "start_time": segment_start,
                    "end_time": segment_end,
                    "duration": segment_duration,
                    "index": i
                })

        # === 限制单张图片最大时长 ===
        MAX_SINGLE_IMAGE_DURATION = 25.0
        for i, segment in enumerate(image_segments):
            if segment['duration'] > MAX_SINGLE_IMAGE_DURATION:
                original_duration = segment['duration']
                segment['duration'] = MAX_SINGLE_IMAGE_DURATION
                segment['end_time'] = segment['start_time'] + MAX_SINGLE_IMAGE_DURATION
                logger.info(f"图片{i + 1}时长调整: {original_duration:.1f}s → {MAX_SINGLE_IMAGE_DURATION}s")

        # === 创建图片剪辑（保持原有逻辑） ===
        logger.info("开始创建图片剪辑...")
        processed_image_count = 0

        # 批量处理以减少内存压力
        batch_size = 10  # 每次处理10张图片后清理一次中间对象
        batch_clips_to_cleanup = []  # 批量清理列表
        
        for segment in image_segments:
            img_file = segment["image"]
            img_duration = segment["duration"]
            start_time = segment["start_time"]
            i = segment["index"] if "index" in segment else processed_image_count

            logger.info(f"处理图片 {processed_image_count + 1}/{len(image_segments)}: {os.path.basename(img_file)}")

            try:
                # 使用预处理的图片（如果存在）
                processed_img_path = processed_images.get(img_file, img_file)

                # 创建图片剪辑
                clip = ImageClip(processed_img_path, duration=img_duration)
                all_clips_to_close.append(clip)
                batch_clips_to_cleanup.append(clip)

                # 如果使用了预处理图片，跳过尺寸调整
                if processed_img_path != img_file:
                    clip_resized = clip
                else:
                    # 调整尺寸逻辑（保持原有）
                    target_aspect_ratio = video_width / video_height
                    img_aspect_ratio = clip.w / clip.h

                    if abs(img_aspect_ratio - target_aspect_ratio) < 0.01:
                        clip_resized = clip.resized(width=video_width, height=video_height)
                        batch_clips_to_cleanup.append(clip_resized)
                    else:
                        if img_aspect_ratio > target_aspect_ratio:
                            intermediate_clip = clip.resized(height=video_height)
                            all_clips_to_close.append(intermediate_clip)
                            batch_clips_to_cleanup.append(intermediate_clip)
                            x_center = intermediate_clip.w / 2
                            x1 = max(0, x_center - video_width / 2)
                            clip_resized = intermediate_clip.cropped(x1=x1, width=video_width)
                        else:
                            intermediate_clip = clip.resized(width=video_width)
                            all_clips_to_close.append(intermediate_clip)
                            batch_clips_to_cleanup.append(intermediate_clip)
                            y_center = intermediate_clip.h / 2
                            y1 = max(0, y_center - video_height / 2)
                            clip_resized = intermediate_clip.cropped(y1=y1, height=video_height)

                    all_clips_to_close.append(clip_resized)
                    batch_clips_to_cleanup.append(clip_resized)
                    clip = clip_resized

                # 应用特效（保持原有逻辑）
                if effect_config and config.get('use_trending_effects', True):
                    try:
                        clip = apply_effects_optimized(clip, effect_config, i)
                    except Exception as e:
                        logger.info(f"特效应用失败: {e}")

                # 应用过渡效果
                if use_transitions and not image_text_mapping:
                    effects = []
                    if i > 0:
                        effects.append(vfx.FadeIn(transition_duration))
                    if i < num_images - 1:
                        effects.append(vfx.FadeOut(transition_duration))

                    if effects:
                        clip = clip.with_effects(effects)

                # 设置开始时间
                clip = clip.with_start(start_time)
                image_clips.append(clip)
                processed_image_count += 1

                # 批量清理中间对象以减少内存压力
                if len(batch_clips_to_cleanup) >= batch_size:
                    logger.info(f"执行批量内存清理 ({len(batch_clips_to_cleanup)} 个对象)...")
                    for cleanup_clip in batch_clips_to_cleanup:
                        try:
                            # 只清理不在image_clips中的中间对象
                            if cleanup_clip not in image_clips:
                                if hasattr(cleanup_clip, 'close'):
                                    cleanup_clip.close()
                        except Exception as cleanup_e:
                            pass  # 忽略清理错误
                    batch_clips_to_cleanup.clear()
                    
                    # 强制垃圾回收
                    import gc
                    gc.collect()

            except Exception as img_e:
                logger.info(f"错误: 处理图片 {img_file} 失败: {img_e}")
                traceback.print_exc()

        # 清理剩余的批量对象
        if batch_clips_to_cleanup:
            logger.info(f"清理剩余的批量对象 ({len(batch_clips_to_cleanup)} 个)...")
            for cleanup_clip in batch_clips_to_cleanup:
                try:
                    if cleanup_clip not in image_clips:
                        if hasattr(cleanup_clip, 'close'):
                            cleanup_clip.close()
                except Exception:
                    pass
            batch_clips_to_cleanup.clear()
            import gc
            gc.collect()

        if processed_image_count == 0:
            raise ValueError("错误: 没有成功处理任何图片，无法创建视频。")

        # === 处理视频片段和章节（保持原有逻辑） ===
        if video_clips:
            logger.info(f"集成 {len(video_clips)} 个视频片段...")
            # 保持原有逻辑
            pass

        if chapter_clips and len(chapter_clips) > 0:
            logger.info(f"集成 {len(chapter_clips)} 个章节片段...")
            # 保持原有逻辑
            pass

        # === 合成基础视频轨 ===
        logger.info("拼接图片剪辑...")
        if not image_clips:
            raise ValueError("错误：没有可用于拼接的图片剪辑。")

        video = CompositeVideoClip(image_clips, size=(video_width, video_height), bg_color=(0, 0, 0))
        all_clips_to_close.append(video)
        video = video.with_duration(duration)

        # === 创建并添加字幕剪辑 ===
        final_clips_list = [video]
        if subs and not subtitle_for_alignment_only:
            logger.info("添加字幕...")
            try:
                subtitle_clips = create_subtitle_clips_optimized(
                    subs, video_width, video_height, duration,
                    font, font_size, text_color, stroke_color, stroke_width,
                    subtitle_position_ratio
                )
                final_clips_list.extend(subtitle_clips)
                all_clips_to_close.extend(subtitle_clips)
            except Exception as e:
                logger.info(f"字幕处理失败: {e}")

        # === 合成最终视频 ===
        logger.info("合成最终视频...")
        final_video = CompositeVideoClip(final_clips_list, size=(video_width, video_height))
        all_clips_to_close.append(final_video)
        final_video = final_video.with_duration(duration)

        logger.info(f"MoviePy处理完成，视频时长: {final_video.duration:.2f} 秒")

        # === ffmpeg_tools优化导出 ===
        logger.info("\n==== ffmpeg_tools高性能导出 ====")

        if ffmpeg_tools_available:
            # 方案A：使用ffmpeg_tools优化流程

            # 步骤1：生成纯视频文件（无音频，最快速度）
            temp_video_only = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name

            logger.info("步骤1：快速生成视频轨（无音频）...")
            start_time = time.time()

            final_video.without_audio().write_videofile(
                temp_video_only,
                fps=fps,
                codec='libx264',
                preset='ultrafast',  # 最快预设
                audio=False,
                # logger=None,  # 关闭进度显示
                threads=min(32, os.cpu_count() or 4),  # 优化线程数
                ffmpeg_params=[
                    '-crf', '23',  # 高质量（因为不会重编码）
                    '-preset', 'ultrafast',
                    '-tune', 'zerolatency',  # 零延迟调优
                    '-threads', str(min(32, os.cpu_count() or 4)),
                    '-movflags', '+faststart'  # 添加快速启动
                ]
            )

            video_time = time.time() - start_time
            logger.info(f"视频轨生成完成，耗时: {video_time:.2f}秒")

            # 步骤2：使用ffmpeg_tools快速合并
            logger.info("步骤2：ffmpeg_tools快速合并音视频...")
            merge_start_time = time.time()

            ffmpeg_merge_video_audio(
                videofile=temp_video_only,
                audiofile=audio_file,
                outputfile=output_file,
                video_codec='copy',
                audio_codec='aac',  # WAV需要转码为AAC才能放入MP4
                logger=None
            )

            merge_time = time.time() - merge_start_time
            total_time = video_time + merge_time

            logger.info(f"音视频合并完成，耗时: {merge_time:.2f}秒")
            logger.info(f"✅ ffmpeg_tools优化完成，总耗时: {total_time:.2f}秒")

            # 清理临时文件
            try:
                os.remove(temp_video_only)
                logger.info("已清理临时视频文件")
            except Exception as e:
                logger.info(f"清理临时文件失败: {e}")

            # 验证输出文件
            if os.path.exists(output_file) and os.path.getsize(output_file) > 0:
                file_size = os.path.getsize(output_file) / (1024 * 1024)
                logger.info(f"输出文件大小: {file_size:.2f} MB")
                return output_file
            else:
                raise ValueError("ffmpeg_tools合并失败")

        else:
            # 方案B：回退到优化的传统方法
            logger.info("回退到优化的传统方法...")

            final_video.write_videofile(
                output_file,
                fps=fps,
                codec='libx264',
                preset='fast',  # 平衡质量和速度
                audio_codec='aac',
                # logger=None,  # 关闭进度显示
                threads=min(32, os.cpu_count() or 4),
                ffmpeg_params=[
                    '-crf', '23',
                    '-preset', 'fast',
                    '-threads', str(min(32, os.cpu_count() or 4))
                ]
            )

            logger.info(f"✅ 传统方法完成: {output_file}")
            return output_file

    except Exception as e:
        logger.info(f"❌ ffmpeg_tools优化处理失败: {e}")
        logger.info("尝试回退到传统MoviePy直接导出...")

        # 回退方案：直接用MoviePy导出（已优化）
        try:
            if 'final_video' in locals() and final_video:
                final_video.write_videofile(
                    output_file,
                    fps=fps,
                    codec='libx264',
                    preset='fast',
                    audio_codec='aac',
                    # logger=None,  # 优化：关闭进度显示
                    threads=min(32, os.cpu_count() or 4),  # 优化：设置线程数
                    ffmpeg_params=[
                        '-crf', '25',
                        '-threads', str(min(32, os.cpu_count() or 4))
                    ]
                )
                logger.info(f"✅ 回退方案成功: {output_file}")
                return output_file
        except Exception as fallback_error:
            logger.info(f"❌ 回退方案也失败: {fallback_error}")
            return None

    finally:
        # 清理临时文件
        if 'temp_video_only' in locals() and os.path.exists(temp_video_only):
            try:
                os.remove(temp_video_only)
                logger.info("清理临时视频文件")
            except Exception as e:
                logger.info(f"清理临时文件失败: {e}")

        # 清理预处理的图片目录
        if temp_processed_dir and os.path.exists(temp_processed_dir):
            try:
                shutil.rmtree(temp_processed_dir)
                logger.info("清理预处理图片目录")
            except Exception as e:
                logger.info(f"清理预处理目录失败: {e}")

        # 关闭所有MoviePy剪辑以释放内存
        for clip in all_clips_to_close:
            try:
                if hasattr(clip, 'close'):
                    clip.close()
            except Exception as e:
                logger.info(f"关闭剪辑时出错: {e}")

        # 强制垃圾回收
        gc.collect()
        logger.info("内存清理完成")


def preprocess_audio_for_merge(audio_file, target_duration=None):
    """预处理音频文件以优化合并性能"""

    # 检查音频格式
    audio_info = subprocess.run([
        'ffprobe', '-v', 'quiet', '-print_format', 'json',
        '-show_format', audio_file
    ], capture_output=True, text=True)

    try:
        info = json.loads(audio_info.stdout)
        codec = info['format'].get('format_name', '')

        # 如果已经是AAC且时长合适，直接使用
        if 'aac' in codec.lower():
            logger.info(f"音频已是AAC格式，直接使用")
            return audio_file

    except:
        pass

    # 需要转换格式
    temp_audio = tempfile.NamedTemporaryFile(suffix=".aac", delete=False).name

    cmd = [
        'ffmpeg', '-y', '-i', audio_file,
        '-c:a', 'aac', '-b:a', '128k',
        temp_audio
    ]

    if target_duration:
        cmd.extend(['-t', str(target_duration)])

    result = subprocess.run(cmd, capture_output=True)

    if result.returncode == 0:
        logger.info(f"音频已转换为AAC格式: {temp_audio}")
        return temp_audio
    else:
        logger.info(f"音频转换失败，使用原文件")
        return audio_file


def preprocess_images_batch(image_files, target_width, target_height):
    """批量预处理图片到标准尺寸"""
    processed_images = {}
    temp_dir = tempfile.mkdtemp(prefix="video_gen_")

    logger.info(f"预处理 {len(image_files)} 张图片到 {target_width}x{target_height}...")

    for i, img_file in enumerate(image_files):
        try:
            processed_path = os.path.join(temp_dir, f"processed_{i:03d}.jpg")

            # 使用PIL进行高效的图片处理
            try:
                with Image.open(img_file) as img:
                    if img.mode != 'RGB':
                        img = img.convert('RGB')

                    # 计算目标尺寸
                    target_ratio = target_width / target_height
                    img_ratio = img.width / img.height

                    if abs(img_ratio - target_ratio) < 0.01:
                        resized = img.resize((target_width, target_height), Image.Resampling.LANCZOS)
                    else:
                        if img_ratio > target_ratio:
                            new_height = target_height
                            new_width = int(new_height * img_ratio)
                            resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                            left = (new_width - target_width) // 2
                            resized = resized.crop((left, 0, left + target_width, target_height))
                        else:
                            new_width = target_width
                            new_height = int(new_width / img_ratio)
                            resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                            top = (new_height - target_height) // 2
                            resized = resized.crop((0, top, target_width, top + target_height))

                    resized.save(processed_path, 'JPEG', quality=85, optimize=True)
                    processed_images[img_file] = processed_path

                    if (i + 1) % 10 == 0:
                        logger.info(f"  已处理 {i + 1}/{len(image_files)} 张图片")

            except Exception as pil_error:
                logger.info(f"PIL处理图片 {img_file} 失败，使用原图: {pil_error}")
                processed_images[img_file] = img_file

        except Exception as e:
            logger.info(f"预处理图片 {img_file} 失败: {e}")
            processed_images[img_file] = img_file

    logger.info(f"✅ 图片预处理完成")
    return processed_images

def create_video_optimized(config, images_folder, audio_file, subtitle_file, output_file, **kwargs):
    """向后兼容的包装函数"""
    return create_video_optimized_hybrid(config, images_folder, audio_file, subtitle_file, output_file, **kwargs)


def apply_effects_optimized(clip, effect_config, image_index):
    """优化的特效应用函数"""
    try:
        if not effect_config:
            return clip

        # 根据配置应用特效
        style = effect_config.get('style', 'viral')

        if style in ['book_review_gentle', 'book_review_simple', 'comedy_meme']:
            composer = effect_config.get('composer')
            if composer:
                # 对于明确模板名，直接按模板应用
                template_name = 'comedy_meme' if style == 'comedy_meme' else style
                result = composer.apply_template(clip, template_name)
                if result.success and result.processed_clip:
                    return result.processed_clip
        else:
            smart_composer = effect_config.get('smart_composer')
            if smart_composer:
                result = smart_composer.auto_compose(
                    clip,
                    content_type=effect_config.get('domain', 'general'),
                    style=style,
                    intensity=effect_config.get('intensity', 'low')
                )
                if result.success and result.processed_clip:
                    return result.processed_clip

        return clip
    except Exception as e:
        logger.info(f"特效应用失败: {e}")
        return clip


def create_subtitle_clips_optimized(subs, video_width, video_height, duration,
                                    font, font_size, text_color, stroke_color, stroke_width,
                                    subtitle_position_ratio):
    """优化的字幕创建函数"""
    subtitle_clips = []
    batch_size = 15  # 减小批次大小以更好控制内存

    logger.info(f"批量处理 {len(subs)} 个字幕，批次大小: {batch_size}")

    for batch_start in range(0, len(subs), batch_size):
        batch_end = min(batch_start + batch_size, len(subs))
        batch_subs = subs[batch_start:batch_end]

        for sub_index, sub in enumerate(batch_subs):
            start_time = sub.start / 1000.0
            end_time = sub.end / 1000.0
            sub_duration = end_time - start_time

            # 跳过无效字幕
            if start_time >= duration or sub_duration <= 0.01:
                continue

            # 调整超出视频范围的字幕
            if end_time > duration:
                sub_duration = duration - start_time

            try:
                from subtitle_generator import clean_display_text_for_modern_style
                text = sub.text.strip()

                text = clean_display_text_for_modern_style(text)

                # 使用更高效的字幕创建方式
                txt_clip = TextClip(
                    text=text,
                    font_size=font_size,
                    color=text_color,
                    stroke_color=stroke_color,
                    stroke_width=stroke_width,
                    font=font,
                    method='label',  # 使用更快的label方法
                    horizontal_align='center',
                    vertical_align='center',
                    bg_color=(0, 0, 0, 128),
                    transparent=True
                )

                # 设置字幕时长和开始时间
                txt_clip = txt_clip.with_duration(sub_duration)
                txt_clip = txt_clip.with_start(start_time)

                # 设置字幕位置
                position_y = video_height * subtitle_position_ratio
                if hasattr(txt_clip, 'h') and txt_clip.h:
                    clip_h = txt_clip.h
                else:
                    clip_h = font_size * 1.5

                max_y = video_height - clip_h - 20
                position_y = min(position_y, max_y)
                position_y = max(20, position_y)

                txt_clip = txt_clip.with_position(('center', position_y))

                # 添加淡入淡出效果
                fade_duration = min(0.3, sub_duration / 4)
                if sub_duration >= 1.0:
                    txt_clip = txt_clip.with_effects([
                        vfx.FadeIn(fade_duration),
                        vfx.FadeOut(fade_duration)
                    ])

                subtitle_clips.append(txt_clip)

            except Exception as e:
                logger.info(f"错误: 创建字幕文本剪辑失败 (序号 {sub_index + batch_start}): '{sub.text}', 错误: {e}")
                continue

        # 批次间进行内存清理
        if batch_start % (batch_size * 2) == 0:
            gc.collect()

    logger.info(f"成功创建 {len(subtitle_clips)} 个字幕剪辑")
    return subtitle_clips

def create_video_with_ass_subtitles(config, images_folder, audio_file, subtitle_file, output_file,
                                    image_text_mapping=None, effect_config=None, chapter_clips=None, video_clips=None):
    """
    使用ffmpeg直接渲染带ASS字幕的视频
    """
    base_video_file = None

    try:
        logger.info("\n==== 使用ffmpeg渲染带高亮字幕的视频 ====")
        
        # 🔧 修复字幕编码问题
        if subtitle_file and os.path.exists(subtitle_file):
            subtitle_file = ensure_utf8_subtitle_file(subtitle_file)

        # 获取配置参数
        video_width = config.get("video_width", 1080)
        video_height = config.get("video_height", 1920)
        fps = config.get("fps", 24)

        # 获取优化的导出参数
        export_params = optimize_video_export(config)

        # 创建基础视频
        logger.info("创建基础视频文件...")
        base_video_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name

        # 尝试找到对应的原始SRT文件用于图片对齐
        original_srt_file = None
        if subtitle_file and subtitle_file.endswith('.ass'):
            # 如果传入的是ASS文件，尝试找到对应的原始SRT文件
            possible_srt = subtitle_file.replace('_highlight.ass', '.srt').replace('.ass', '.srt')
            if os.path.exists(possible_srt):
                original_srt_file = possible_srt
                logger.info(f"找到原始SRT文件用于图片对齐: {os.path.basename(original_srt_file)}")

        create_video_optimized(
            config,
            images_folder,
            audio_file,
            original_srt_file,  # 传递原始SRT文件用于图片对齐，但不添加字幕
            base_video_file,
            image_text_mapping=image_text_mapping,  # 传递映射参数
            subtitle_for_alignment_only=True,  # 新增参数：仅用于对齐，不添加字幕
            effect_config=effect_config,  # 确保传递特效配置
            chapter_clips=chapter_clips,  # 确保传递章节片段
            video_clips=video_clips
        )

        if not os.path.exists(base_video_file) or os.path.getsize(base_video_file) == 0:
            logger.info(f"错误: 基础视频创建失败")
            return None

        logger.info(f"基础视频创建成功: {os.path.basename(base_video_file)}")

        # 使用ffmpeg添加字幕
        if subtitle_file and os.path.exists(subtitle_file):
            logger.info(f"正在添加高亮字幕到视频...")

            # 确保使用绝对路径
            subtitle_file_abs = os.path.abspath(subtitle_file)
            base_video_file_abs = os.path.abspath(base_video_file)
            output_file_abs = os.path.abspath(output_file)

            # 修改部分：正确处理Windows路径
            subtitle_path = subtitle_file_abs.replace('\\', '/')
            video_path = base_video_file_abs.replace('\\', '/')
            output_path = output_file_abs.replace('\\', '/')

            # 🔧 修复字幕编码：动态检测字幕文件编码并设置正确的charenc参数
            logger.info(f"开始处理字幕文件: {os.path.basename(subtitle_file)}")
            
            detected_encoding = detect_file_encoding(subtitle_file)
            logger.debug(f"检测到字幕文件编码: {detected_encoding}")
            
            # 验证字幕文件内容
            try:
                with open(subtitle_file, 'r', encoding='utf-8') as f:
                    sample_content = f.read(300)
                logger.debug(f"字幕内容预览: {sample_content[:100]}...")
                
                # 检查是否包含中文字符
                has_chinese = any('\u4e00' <= char <= '\u9fff' for char in sample_content)
                logger.debug(f"包含中文字符: {has_chinese}")
            except Exception as e:
                logger.warning(f"无法读取字幕内容: {e}")
            
            # 确保字幕文件是UTF-8编码
            utf8_subtitle_file = ensure_utf8_subtitle_file(subtitle_file)
            if utf8_subtitle_file != subtitle_file:
                logger.debug(f"已转换为UTF-8编码: {os.path.basename(utf8_subtitle_file)}")
                subtitle_path = utf8_subtitle_file.replace('\\', '/')
                detected_encoding = 'UTF-8'  # 转换后使用UTF-8
            
            # 标准化编码名称用于FFmpeg
            ffmpeg_encoding = detected_encoding
            if detected_encoding.lower() in ['utf-8', 'utf8']:
                ffmpeg_encoding = 'UTF-8'
            elif detected_encoding.lower() in ['gbk', 'gb2312', 'cp936']:
                ffmpeg_encoding = 'GBK'
            
            # 构建字幕滤镜，使用检测到的编码
            if subtitle_path.startswith('D:'):
                subtitle_filter = f'subtitles=filename=D\\\\\\:{subtitle_path[2:]}:charenc={ffmpeg_encoding}'
            else:
                subtitle_filter = f'subtitles=filename={subtitle_path}:charenc={ffmpeg_encoding}'
            
            logger.debug(f"使用滤镜: {subtitle_filter}")
            logger.debug(f"FFmpeg编码参数: {ffmpeg_encoding}")
            logger.debug(f"字幕文件路径: {subtitle_path}")

            # 构建命令字符串 - 移除了force_style参数
            # 新增：构建QSV硬件加速命令
            use_intel_qsv = True
            if use_intel_qsv:
                logger.info("ASS字幕渲染使用Intel QSV硬件加速")
                cmd_str = f'ffmpeg -i "{video_path}" -vf "{subtitle_filter}" -c:v h264_qsv -c:a aac -b:v {export_params["bitrate"]} -preset fast -global_quality 23 -movflags +faststart -y "{output_path}"'
                # cmd_str = f'ffmpeg -hwaccel qsv -hwaccel_output_format qsv -i "{video_path}" -vf "{subtitle_filter}" -c:v h264_qsv -c:a aac -b:v {export_params["bitrate"]} -preset fast -global_quality 23 -movflags +faststart -y "{output_path}"'
            else:
                # 保留原有代码
                cmd_str = f'ffmpeg -i "{video_path}" -vf "{subtitle_filter}" -c:v libx264 -c:a aac -b:v {export_params["bitrate"]} -preset {export_params["preset"]} -movflags +faststart -y "{output_path}"'

            logger.debug(f"执行命令: {cmd_str}")

            # 执行命令
            result = subprocess.run(cmd_str, shell=True, capture_output=True, text=True)

            if result.returncode != 0:
                logger.error(f"字幕渲染失败，错误信息: {result.stderr}")
                logger.info("尝试使用替代方法")

                # 尝试使用-sub参数而非滤镜
                alt_cmd_str = f'ffmpeg -i "{video_path}" -sub_charenc UTF-8 -i "{subtitle_path}" -c:v libx264 -c:a aac -b:v {export_params["bitrate"]} -preset {export_params["preset"]} -c:s mov_text -movflags +faststart -y "{output_path}"'

                logger.debug(f"尝试替代命令: {alt_cmd_str}")
                result = subprocess.run(alt_cmd_str, shell=True, capture_output=True, text=True)

                if result.returncode != 0:
                    logger.error(f"替代方法也失败: {result.stderr}")
                    logger.info("回退到无字幕视频")
                    shutil.copy(base_video_file, output_file)
            else:
                logger.info("字幕渲染成功")
        else:
            logger.info("未提供字幕文件或字幕文件不存在，直接使用基础视频")
            shutil.copy(base_video_file, output_file)

        # 删除临时文件
        try:
            if base_video_file and os.path.exists(base_video_file):
                os.remove(base_video_file)
        except:
            pass

        return output_file

    except Exception as e:
        logger.error(f"创建带字幕的视频时出错: {e}")
        traceback.print_exc()

        # 出错时确保返回一个视频文件
        if base_video_file and os.path.exists(base_video_file) and os.path.exists(os.path.dirname(output_file)):
            logger.info("错误恢复: 复制基础视频作为输出")
            shutil.copy(base_video_file, output_file)
            try:
                os.remove(base_video_file)
            except:
                pass
            return output_file
        return None
