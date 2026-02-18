#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
语音识别模块
提供FunASR等ASR引擎的封装
"""

from .funasr_engine import (
    FunASREngine,
    TranscriptSegment,
    TranscriptWord,
    TranscriptionResult,
)

from .transcript_analyzer import (
    TranscriptAnalyzer,
    LLMMode,
    AnalysisHighlight,
    AnalysisResult,
)

__all__ = [
    'FunASREngine',
    'TranscriptSegment',
    'TranscriptWord',
    'TranscriptionResult',
    'TranscriptAnalyzer',
    'LLMMode',
    'AnalysisHighlight',
    'AnalysisResult',
]
