#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
通用工具函数模块
"""
import importlib.util
import subprocess
import sys
from PIL import ImageFont
from moviepy import (
    AudioFileClip
)
import os
import platform
from moviepy import TextClip
from logger_config import get_logger
logger = get_logger(__name__)

def check_and_install_package(package_name):
    """检查并安装所需的Python包"""
    if importlib.util.find_spec(package_name) is None:
        logger.warning(f"安装缺失的包: {package_name}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])


def check_ffmpeg():
    """检查ffmpeg是否已安装"""
    try:
        result = subprocess.run(['ffmpeg', '-version'],
                                capture_output=True, text=True, check=False)
        if result.returncode == 0:
            logger.info(f"检测到ffmpeg: {result.stdout.splitlines()[0]}")
            return True
        return False
    except:
        return False


def check_font(font_name_or_path):
    """
    检查指定的字体名称或路径是否可以被 Pillow 加载
    """
    try:
        ImageFont.truetype(font_name_or_path, size=10)
        logger.info(f"字体 '{font_name_or_path}' 加载成功。")
        return True
    except IOError:
        logger.error(f"错误: 无法加载字体 '{font_name_or_path}'。")
        logger.error("请检查:")
        logger.error(f"1. 如果 '{font_name_or_path}' 是字体名称, 请确保名称完全正确 (可能区分大小写) 且已在操作系统中安装。")
        logger.error(f"2. 如果 '{font_name_or_path}' 是字体文件的路径, 请确保路径正确无误且文件确实存在。")
        logger.error("提示:")
        logger.error("  - Windows: 检查 C:\\Windows\\Fonts 目录或使用 '字符映射表'。")
        logger.error("  - macOS: 使用 '字体册 (Font Book)' 应用检查。")
        logger.error("  - Linux: 使用 `fc-list` 命令查找已安装字体。")
        logger.error(
            "  - 建议在 config.json 中直接提供字体文件的完整路径以增加可靠性, 例如: 'C:/Windows/Fonts/simhei.ttf' 或 '/usr/share/fonts/truetype/wqy/wqy-microhei.ttc'。")
        return False
    except Exception as e:
        logger.error(f"检查字体 '{font_name_or_path}' 时发生未知错误: {e}")
        return False


# 音频时长缓存
_audio_duration_cache = {}

def get_audio_duration(audio_file):
    """获取音频文件时长(秒) - 使用安全的资源管理和缓存"""
    import os
    logger.debug(f"开始获取音频时长: {os.path.basename(audio_file)}")
    
    # 生成缓存键（文件路径 + 修改时间）
    try:
        abs_path = os.path.abspath(audio_file)
        if os.path.exists(abs_path):
            mtime = os.path.getmtime(abs_path)
            cache_key = f"{abs_path}:{mtime}"
            
            # 检查缓存
            if cache_key in _audio_duration_cache:
                logger.debug(f"使用缓存的音频时长: {os.path.basename(audio_file)}")
                return _audio_duration_cache[cache_key]
        else:
            cache_key = None
    except Exception:
        cache_key = None
    
    try:
        # 尝试使用新的安全管理器
        from media_manager import managed_audio_clip
        with managed_audio_clip(audio_file) as audio:
            duration = audio.duration
            # 缓存结果
            if cache_key:
                _audio_duration_cache[cache_key] = duration
                logger.debug(f"缓存音频时长: {os.path.basename(audio_file)} = {duration:.2f}秒")
            return duration
    except ImportError:
        # 回退到原始方法（保持兼容性）
        audio = None
        try:
            audio = AudioFileClip(audio_file)
            duration = audio.duration
            # 缓存结果
            if cache_key:
                _audio_duration_cache[cache_key] = duration
                logger.debug(f"缓存音频时长: {os.path.basename(audio_file)} = {duration:.2f}秒")
            return duration
        except Exception as e:
            logger.error(f"错误：无法读取音频文件 {audio_file}: {e}")
            raise
        finally:
            if audio:
                try:
                    audio.close()
                except Exception as close_e:
                    logger.error(f"关闭音频文件 {audio_file} 时出错: {close_e}")


def clear_audio_duration_cache():
    """清空音频时长缓存"""
    global _audio_duration_cache
    _audio_duration_cache.clear()
    logger.info("音频时长缓存已清空")


def scan_files(folder, extensions, recursive=False, exclude_hidden=True):
    """
    通用文件扫描器 - 消除重复的文件扫描代码
    
    Args:
        folder: 要扫描的文件夹路径
        extensions: 文件扩展名列表，如 ['*.jpg', '*.png'] 或 ['.jpg', '.png']
        recursive: 是否递归搜索子文件夹
        exclude_hidden: 是否排除隐藏文件（以.开头的文件）
    
    Returns:
        匹配的文件路径列表，按修改时间排序
    """
    import glob
    import os
    
    if not os.path.isdir(folder):
        logger.warning(f"文件夹不存在: {folder}")
        return []
    
    files = []
    
    # 标准化扩展名格式
    normalized_extensions = []
    for ext in extensions:
        if ext.startswith('*.'):
            normalized_extensions.append(ext)
        elif ext.startswith('.'):
            normalized_extensions.append('*' + ext)
        else:
            normalized_extensions.append('*.' + ext)
    
    # 搜索文件
    pattern_prefix = "**/" if recursive else ""
    
    for ext in normalized_extensions:
        pattern = os.path.join(folder, pattern_prefix + ext)
        found_files = glob.glob(pattern, recursive=recursive)
        files.extend(found_files)
    
    # 过滤隐藏文件
    if exclude_hidden:
        original_count = len(files)
        files = [f for f in files if not os.path.basename(f).startswith('.')]
        if original_count != len(files):
            logger.debug(f"过滤了 {original_count - len(files)} 个隐藏文件")
    
    # 确保文件存在且是文件（不是目录）
    files = [f for f in files if os.path.isfile(f)]
    
    # 按修改时间排序（最新的在前）
    try:
        files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    except Exception as e:
        # 如果获取修改时间失败，按文件名排序
        logger.debug(f"无法按修改时间排序，使用文件名排序: {e}")
        files.sort()
    
    logger.debug(f"扫描文件完成: {folder}, 找到 {len(files)} 个文件")
    return files


# 预定义的常用文件类型
AUDIO_EXTENSIONS = ['*.mp3', '*.wav', '*.m4a', '*.aac', '*.ogg', '*.flac']
IMAGE_EXTENSIONS = ['*.jpg', '*.jpeg', '*.png', '*.webp', '*.bmp', '*.gif']
VIDEO_EXTENSIONS = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv']
TEXT_EXTENSIONS = ['*.txt', '*.md', '*.rtf']


def scan_audio_files(folder, recursive=False):
    """扫描音频文件"""
    return scan_files(folder, AUDIO_EXTENSIONS, recursive)


def scan_image_files(folder, recursive=False):
    """扫描图片文件"""
    return scan_files(folder, IMAGE_EXTENSIONS, recursive)


def scan_video_files(folder, recursive=False):
    """扫描视频文件"""
    return scan_files(folder, VIDEO_EXTENSIONS, recursive)


def scan_text_files(folder, recursive=False):
    """扫描文本文件"""
    return scan_files(folder, TEXT_EXTENSIONS, recursive)


def format_time(ms):
    """将毫秒转换为ASS时间格式 (H:MM:SS.CC)"""
    s, ms = divmod(ms, 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:01d}:{m:02d}:{s:02d}.{ms // 10:02d}"


def check_fonts():
    """检测系统可用字体"""
    logger.info("检测系统字体...")

    system = platform.system()
    logger.info(f"操作系统: {system}")

    if system == "Windows":
        font_paths = [
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/msyh.ttc",  # 微软雅黑
            "C:/Windows/Fonts/simsun.ttc",  # 宋体
            "C:/Windows/Fonts/calibri.ttf",
            "C:/Windows/Fonts/times.ttf"
        ]
    elif system == "Darwin":  # macOS
        font_paths = [
            "/System/Library/Fonts/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
            "/System/Library/Fonts/Times.ttc"
        ]
    else:  # Linux
        font_paths = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/TTF/arial.ttf",
            "/usr/share/fonts/truetype/droid/DroidSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
        ]

    available_fonts = []

    logger.info("\n检查字体文件:")
    for font_path in font_paths:
        if os.path.exists(font_path):
            logger.info(f"  ✅ {font_path}")
            available_fonts.append(font_path)
        else:
            logger.warning(f"  ❌ {font_path} (不存在)")

    # 测试字体是否可用
    logger.info(f"\n测试字体兼容性:")

    for font_path in available_fonts[:3]:  # 只测试前3个
        try:
            test_clip = TextClip(
                text="Test",
                font=font_path,
                font_size=50,
                color='white',
                duration=1
            )
            logger.info(f"  ✅ {font_path} - MoviePy兼容")
            test_clip.close()
        except Exception as e:
            logger.error(f"  ❌ {font_path} - MoviePy不兼容: {e}")

    # 推荐字体
    if available_fonts:
        recommended = available_fonts[0]
        logger.info(f"\n🎯 推荐使用字体: {recommended}")
        return recommended
    else:
        logger.warning(f"\n⚠️  未找到字体文件，尝试使用系统字体名称")
        if system == "Windows":
            return "Arial"
        else:
            return "DejaVu Sans"


if __name__ == "__main__":
    check_fonts()