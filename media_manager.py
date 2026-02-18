#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
媒体资源管理器 - 防止MoviePy内存泄漏
"""

import os
import traceback
from contextlib import contextmanager
from typing import List, Union, Optional
from logger_config import get_logger

logger = get_logger(__name__)

try:
    from moviepy import (
        AudioFileClip, VideoFileClip, ImageClip, 
        CompositeVideoClip, TextClip
    )
    MOVIEPY_AVAILABLE = True
except ImportError:
    MOVIEPY_AVAILABLE = False
    logger.warning("MoviePy库不可用 - 媒体管理器将被禁用，请安装: pip install moviepy")


class MediaClipManager:
    """媒体剪辑管理器，自动清理资源"""
    
    def __init__(self):
        self.clips = []
    
    def add_clip(self, clip):
        """添加剪辑到管理器"""
        if clip and hasattr(clip, 'close'):
            self.clips.append(clip)
        return clip
    
    def cleanup_all(self):
        """清理所有剪辑"""
        for clip in self.clips:
            try:
                if hasattr(clip, 'close'):
                    clip.close()
            except Exception as e:
                logger.debug(f"清理媒体剪辑时出错: {e}")
        self.clips.clear()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup_all()


@contextmanager
def managed_audio_clip(audio_file: str):
    """安全的音频剪辑上下文管理器"""
    if not MOVIEPY_AVAILABLE:
        raise RuntimeError("MoviePy not available")
    
    clip = None
    try:
        clip = AudioFileClip(audio_file)
        yield clip
    except Exception as e:
        logger.error(f"音频剪辑创建失败 {os.path.basename(audio_file)}: {e}")
        raise
    finally:
        if clip:
            try:
                clip.close()
            except Exception as e:
                logger.debug(f"音频剪辑资源清理时出错 {os.path.basename(audio_file)}: {e}")


@contextmanager
def managed_image_clip(image_file: str, duration: float = None):
    """安全的图片剪辑上下文管理器"""
    if not MOVIEPY_AVAILABLE:
        raise RuntimeError("MoviePy not available")
    
    clip = None
    try:
        if duration is not None:
            clip = ImageClip(image_file, duration=duration)
        else:
            clip = ImageClip(image_file)
        yield clip
    except Exception as e:
        logger.error(f"图片剪辑创建失败 {os.path.basename(image_file)}: {e}")
        raise
    finally:
        if clip:
            try:
                clip.close()
            except Exception as e:
                logger.debug(f"图片剪辑资源清理时出错 {os.path.basename(image_file)}: {e}")


@contextmanager
def managed_video_clip(video_file: str):
    """安全的视频剪辑上下文管理器"""
    if not MOVIEPY_AVAILABLE:
        raise RuntimeError("MoviePy not available")
    
    clip = None
    try:
        clip = VideoFileClip(video_file)
        yield clip
    except Exception as e:
        logger.error(f"视频剪辑创建失败 {os.path.basename(video_file)}: {e}")
        raise
    finally:
        if clip:
            try:
                clip.close()
            except Exception as e:
                logger.debug(f"视频剪辑资源清理时出错 {os.path.basename(video_file)}: {e}")


class SafeCompositeManager:
    """安全的合成视频管理器"""
    
    def __init__(self):
        self.clips_to_cleanup = []
        self.composite_clip = None
    
    def create_composite(self, clips: List, size: tuple = None):
        """创建合成视频并管理资源"""
        if not MOVIEPY_AVAILABLE:
            raise RuntimeError("MoviePy not available")
        
        try:
            # 记录需要清理的clips
            self.clips_to_cleanup.extend(clips)
            
            # 创建合成视频
            if size:
                self.composite_clip = CompositeVideoClip(clips, size=size)
            else:
                self.composite_clip = CompositeVideoClip(clips)
                
            return self.composite_clip
            
        except Exception as e:
            logger.error(f"合成视频创建失败: {e}")
            self.cleanup()
            raise
    
    def cleanup(self):
        """清理所有资源"""
        # 清理合成视频
        if self.composite_clip:
            try:
                self.composite_clip.close()
            except Exception as e:
                logger.debug(f"合成视频资源清理时出错: {e}")
            self.composite_clip = None
        
        # 清理原始clips
        for clip in self.clips_to_cleanup:
            try:
                if hasattr(clip, 'close'):
                    clip.close()
            except Exception as e:
                logger.debug(f"原始剪辑资源清理时出错: {e}")
        
        self.clips_to_cleanup.clear()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()


def safe_get_audio_duration(audio_file: str) -> float:
    """安全获取音频时长，自动管理资源"""
    try:
        with managed_audio_clip(audio_file) as audio:
            return audio.duration
    except Exception as e:
        logger.error(f"音频时长获取失败 {os.path.basename(audio_file)}: {e}")
        raise


def cleanup_clips(clip_list: List):
    """专门的剪辑清理函数"""
    for clip in clip_list:
        try:
            if hasattr(clip, 'close'):
                clip.close()
        except Exception as e:
            logger.warning(f"清理剪辑时出错: {e}")
    clip_list.clear()


# 全局剪辑管理器实例
global_clip_manager = MediaClipManager()


def register_clip_for_cleanup(clip):
    """注册剪辑到全局清理器"""
    return global_clip_manager.add_clip(clip)


def cleanup_all_global_clips():
    """清理所有全局注册的剪辑"""
    global_clip_manager.cleanup_all()


# 在程序退出时自动清理
import atexit
atexit.register(cleanup_all_global_clips)