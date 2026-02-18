#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
文本转语音模块
"""
import os
import glob
import time
import pysubs2
from logger_config import get_logger
logger = get_logger(__name__)


def generate_ttsmaker_filename(audio_folder):
    """生成TTSMaker音频文件名，格式为ttsmaker-file-YYYY-MM-DD-HH-MM-SS.mp3"""
    current_time = time.localtime()
    filename = f"ttsmaker-file-{current_time.tm_year}-{current_time.tm_mon}-{current_time.tm_mday}-{current_time.tm_hour}-{current_time.tm_min}-{current_time.tm_sec}.mp3"
    full_path = os.path.join(audio_folder, filename)
    logger.debug(f"生成TTSMaker文件名: {filename}")
    return full_path


def check_ttsmaker_audio_exists(audio_folder):
    """检查audio文件夹中是否已有当天使用TTSMaker生成的音频文件"""
    logger.debug(f"检查TTSMaker音频文件: {audio_folder}")
    current_date = time.strftime("%Y-%m-%d")

    # 获取所有mp3文件
    audio_files = glob.glob(os.path.join(audio_folder, "*.mp3"))
    logger.debug(f"找到 {len(audio_files)} 个mp3文件")

    # 检查是否有符合条件的文件（包含"ttsmaker"和当天日期）
    for audio_file in audio_files:
        filename = os.path.basename(audio_file)
        if "ttsmaker" in filename and current_date.replace('-', '-') in filename:
            logger.info(f"找到当天已生成的TTSMaker音频文件: {filename}")
            return audio_file

    logger.debug(f"未找到当天的TTSMaker音频文件 ({current_date})")
    return None


def validate_audio_file(audio_file):
    """验证音频文件是否有效"""
    if not os.path.exists(audio_file):
        logger.error(f"音频文件不存在: {audio_file}")
        return False
        
    # 检查文件大小
    file_size = os.path.getsize(audio_file)
    if file_size == 0:
        logger.error(f"音频文件为空: {audio_file}")
        return False
    
    # 检查文件格式
    _, ext = os.path.splitext(audio_file)
    supported_formats = ['.mp3', '.wav', '.m4a', '.aac']
    if ext.lower() not in supported_formats:
        logger.warning(f"音频文件格式可能不支持: {ext}, 支持的格式: {supported_formats}")
    
    logger.debug(f"音频文件验证成功: {os.path.basename(audio_file)} ({file_size} 字节)")
    return True


def detect_tts_engine():
    """检测可用的TTS引擎"""
    available_engines = []
    
    # 检查Edge TTS
    try:
        import edge_tts
        available_engines.append('edge_tts')
        logger.debug("检测到Edge TTS引擎")
    except ImportError:
        logger.debug("Edge TTS未安装")
    
    # 检查pyttsx3
    try:
        import pyttsx3
        available_engines.append('pyttsx3')
        logger.debug("检测到pyttsx3引擎")
    except ImportError:
        logger.debug("pyttsx3未安装")
    
    # 检查gTTS
    try:
        import gtts
        available_engines.append('gtts')
        logger.debug("检测到gTTS引擎")
    except ImportError:
        logger.debug("gTTS未安装")
    
    if available_engines:
        logger.info(f"可用的TTS引擎: {', '.join(available_engines)}")
    else:
        logger.warning("未检测到任何TTS引擎")
    
    return available_engines


def get_audio_info(audio_file):
    """获取音频文件信息"""
    if not validate_audio_file(audio_file):
        return None
    
    try:
        # 尝试使用utils中的音频时长获取功能
        from utils import get_audio_duration
        duration = get_audio_duration(audio_file)
        
        file_size = os.path.getsize(audio_file)
        _, ext = os.path.splitext(audio_file)
        
        info = {
            'file_path': audio_file,
            'filename': os.path.basename(audio_file),
            'duration': duration,
            'file_size': file_size,
            'format': ext.lower().lstrip('.'),
            'file_size_mb': round(file_size / (1024 * 1024), 2)
        }
        
        logger.debug(f"音频信息: {info['filename']} - {info['duration']:.2f}秒, {info['file_size_mb']}MB")
        return info
        
    except Exception as e:
        logger.error(f"获取音频信息失败: {e}")
        return None


# 这里可以添加其他TTS功能，例如与edge_tts_py的集成
# 注意：edge_tts_py似乎是一个外部模块，如果是自定义模块，
# 需要将其纳入到该项目的代码结构中