#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
书评短视频自动化生成工具 - 兼容版
"""

from .main import main
from .config import load_config, optimize_video_export
from .utils import check_and_install_package, check_ffmpeg, get_audio_duration
from .subtitle_generator import (
    create_subtitles, create_subtitles_improved, create_highlighted_ass_subtitles_with_text,
    merge_word_level_subtitles_to_sentence
)
from .video_processor import create_video_optimized, create_video_with_ass_subtitles
from .audio_processor import mix_audio_with_bgm

__version__ = "1.0.0"