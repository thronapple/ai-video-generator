#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
音频处理阶段模块
负责音频生成、选择和验证的Pipeline阶段
"""

import os
import glob
import time
import tempfile
from typing import Dict, Any, Optional, List
from pathlib import Path

from pipeline.base import PipelineStage, PipelineContext
from exceptions import AudioProcessingError, FileProcessingError, DependencyError, handle_pipeline_error
from models import AudioProcessingParams, FileInfo, ProcessingResult
from logger_config import get_logger

logger = get_logger(__name__)


class AudioProcessingStage(PipelineStage):
    """音频处理阶段

    负责：
    1. TTS音频生成（如果启用）
    2. 现有音频文件选择和验证
    3. 音频文件信息提取
    4. 音频质量检查
    """

    def __init__(self):
        super().__init__(
            name="audio_processing",
            description="音频生成和处理阶段"
        )

    def validate_input(self, context: PipelineContext) -> bool:
        """验证输入参数"""
        try:
            # 检查必需的配置
            if 'text_folder' not in context.project_config:
                self.logger.error("缺少text_folder配置")
                return False

            if 'audio_folder' not in context.project_config:
                self.logger.error("缺少audio_folder配置")
                return False

            # 检查目录存在性
            text_folder = context.project_config['text_folder']
            if not os.path.exists(text_folder):
                self.logger.error(f"文本目录不存在: {text_folder}")
                return False

            # 确保音频目录存在
            audio_folder = context.project_config['audio_folder']
            os.makedirs(audio_folder, exist_ok=True)

            return True

        except Exception as e:
            self.logger.error(f"输入验证失败: {e}")
            return False

    def process(self, context: PipelineContext) -> PipelineContext:
        """处理音频生成或选择"""
        try:
            # 提取配置
            config = context.project_config.get('config', {})
            text_folder = context.project_config['text_folder']
            audio_folder = context.project_config['audio_folder']

            # 创建音频处理参数
            audio_params = self._extract_audio_params(config)

            # 加载文本内容
            text_content = self._load_text_content(text_folder)
            context.add_asset('text_content', text_content)

            # 处理音频（TTS生成或现有文件选择）
            audio_result = self._process_audio(audio_params, text_content, text_folder, audio_folder)

            # 验证音频文件
            audio_info = self._validate_audio_file(audio_result.data)

            # 更新上下文
            context.add_asset('audio_file', audio_result.data)
            context.add_asset('audio_info', audio_info)
            context.add_asset('audio_duration', audio_info.duration)
            context.add_asset('audio_params', audio_params)

            # 如果有词级SRT（Edge TTS生成的），保存到context
            word_level_srt = audio_result.metadata.get('word_level_srt')
            if word_level_srt:
                context.add_asset('word_level_srt', word_level_srt)
                self.logger.info(f"Edge TTS词级SRT已保存到上下文: {os.path.basename(word_level_srt)}")

            # 添加处理结果到元数据
            context.metadata['audio_processing'] = {
                'method': 'tts' if audio_params.use_edge_tts else 'existing',
                'audio_file': os.path.basename(audio_result.data),
                'duration': audio_info.duration,
                'format': audio_info.format,
                'size': audio_info.size,
                'has_word_level_srt': word_level_srt is not None
            }

            # 记录警告
            for warning in audio_result.warnings:
                context.add_warning(f"音频处理: {warning}")

            self.logger.info(f"音频处理完成: {os.path.basename(audio_result.data)}")
            self.logger.info(f"音频时长: {audio_info.duration:.2f}秒")

            return context

        except Exception as e:
            error = handle_pipeline_error(e, self.name)
            self.logger.error(f"音频处理失败: {error}")
            raise error

    def _extract_audio_params(self, config: Dict[str, Any]) -> AudioProcessingParams:
        """提取音频处理参数"""
        return AudioProcessingParams(
            use_edge_tts=config.get("use_edge_tts", False),
            tts_voice=config.get("tts_voice", "zh-CN-YunjianNeural"),
            tts_rate=config.get("tts_rate", "-5%"),
            tts_volume=config.get("tts_volume", "+0%"),
            tts_pitch=config.get("tts_pitch", "+0Hz"),
            use_pronunciation_fixes=config.get("use_pronunciation_fixes", False),
            quality_preset=config.get("audio_quality", "standard")
        )

    def _load_text_content(self, text_folder: str) -> str:
        """加载文本内容"""
        try:
            # 查找文本文件
            text_files = glob.glob(os.path.join(text_folder, "*.txt"))
            if not text_files:
                raise FileProcessingError(
                    f"文本目录为空: {text_folder}",
                    file_path=text_folder,
                    operation="scan"
                )

            text_file = text_files[0]
            self.logger.debug(f"使用文本文件: {os.path.basename(text_file)}")

            # 读取文本内容
            with open(text_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()

            if not content:
                raise FileProcessingError(
                    "文本文件为空",
                    file_path=text_file,
                    operation="read"
                )

            self.logger.info(f"文本内容加载成功，长度: {len(content)} 字符")
            return content

        except Exception as e:
            if isinstance(e, (FileProcessingError, AudioProcessingError)):
                raise
            raise FileProcessingError(
                f"文本加载失败: {str(e)}",
                file_path=text_folder,
                operation="read"
            )

    def _process_audio(
        self,
        audio_params: AudioProcessingParams,
        text_content: str,
        text_folder: str,
        audio_folder: str
    ) -> ProcessingResult:
        """处理音频生成或选择"""
        if audio_params.use_edge_tts:
            return self._generate_tts_audio(audio_params, text_content, audio_folder)
        else:
            return self._select_existing_audio(audio_folder)

    def _generate_tts_audio(
        self,
        audio_params: AudioProcessingParams,
        text_content: str,
        audio_folder: str
    ) -> ProcessingResult:
        """生成TTS音频"""
        try:
            # 检查Edge TTS依赖
            try:
                import edge_tts_py
            except ImportError:
                raise DependencyError(
                    "Edge TTS模块未安装，请安装: pip install edge-tts",
                    dependency="edge-tts"
                )

            # 生成文件名
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            audio_file = os.path.join(audio_folder, f"tts_{timestamp}.wav")

            self.logger.info("开始TTS音频生成...")

            # 生成音频
            generated_audio, generated_srt = edge_tts_py.generate_speech_for_book_review(
                text_content,
                audio_file,
                None,  # 不需要SRT输出路径
                voice=audio_params.tts_voice,
                rate=audio_params.tts_rate,
                volume=audio_params.tts_volume,
                pitch=audio_params.tts_pitch,
                use_pronunciation_fixes=audio_params.use_pronunciation_fixes
            )

            # 验证生成结果
            if not generated_audio or not os.path.exists(generated_audio):
                raise AudioProcessingError(
                    "TTS生成失败：未生成音频文件",
                    audio_file=audio_file
                )

            # 检查文件大小
            file_size = os.path.getsize(generated_audio)
            if file_size < 1024:  # 小于1KB可能是空文件
                raise AudioProcessingError(
                    f"TTS生成的音频文件过小: {file_size} bytes",
                    audio_file=generated_audio
                )

            self.logger.info(f"TTS音频生成成功: {os.path.basename(generated_audio)}")

            # 检查词级SRT文件
            word_level_srt = None
            if generated_srt and os.path.exists(generated_srt):
                self.logger.info(f"Edge TTS词级SRT生成成功: {os.path.basename(generated_srt)}")
                word_level_srt = generated_srt

            return ProcessingResult(
                success=True,
                data=generated_audio,
                metadata={
                    'method': 'tts',
                    'voice': audio_params.tts_voice,
                    'file_size': file_size,
                    'word_level_srt': word_level_srt  # 保存词级SRT路径
                }
            )

        except Exception as e:
            if isinstance(e, (DependencyError, AudioProcessingError)):
                raise
            raise AudioProcessingError(
                f"TTS生成失败: {str(e)}",
                stage="audio_processing"
            )

    def _select_existing_audio(self, audio_folder: str) -> ProcessingResult:
        """选择现有音频文件"""
        try:
            # 支持的音频格式
            audio_extensions = ["*.mp3", "*.wav", "*.m4a", "*.aac", "*.ogg", "*.flac"]

            # 查找音频文件
            audio_files = []
            for ext in audio_extensions:
                audio_files.extend(glob.glob(os.path.join(audio_folder, ext)))

            if not audio_files:
                raise AudioProcessingError(
                    f"音频目录为空: {audio_folder}",
                    audio_file=audio_folder
                )

            # 按修改时间排序，选择最新的
            audio_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
            selected_audio = audio_files[0]

            self.logger.info(f"选择现有音频文件: {os.path.basename(selected_audio)}")

            # 准备警告信息
            warnings = []
            if len(audio_files) > 1:
                warnings.append(f"找到{len(audio_files)}个音频文件，选择最新的: {os.path.basename(selected_audio)}")

            return ProcessingResult(
                success=True,
                data=selected_audio,
                warnings=warnings,
                metadata={
                    'method': 'existing',
                    'total_files': len(audio_files),
                    'selected_file': os.path.basename(selected_audio)
                }
            )

        except Exception as e:
            if isinstance(e, AudioProcessingError):
                raise
            raise AudioProcessingError(
                f"现有音频选择失败: {str(e)}",
                audio_file=audio_folder
            )

    def _validate_audio_file(self, audio_file: str) -> FileInfo:
        """验证音频文件并获取信息"""
        try:
            if not os.path.exists(audio_file):
                raise AudioProcessingError(
                    f"音频文件不存在: {audio_file}",
                    audio_file=audio_file
                )

            # 获取文件基本信息
            file_size = os.path.getsize(audio_file)
            file_format = Path(audio_file).suffix.lstrip('.')

            # 获取音频时长
            try:
                from utils import get_audio_duration
                duration = get_audio_duration(audio_file)
            except Exception as e:
                self.logger.warning(f"获取音频时长失败: {e}")
                duration = None

            # 验证音频时长
            if duration is not None and duration <= 0:
                raise AudioProcessingError(
                    f"音频文件时长无效: {duration}秒",
                    audio_file=audio_file
                )

            # 创建文件信息
            audio_info = FileInfo(
                path=audio_file,
                size=file_size,
                format=file_format,
                duration=duration,
                metadata={
                    'validation_passed': True,
                    'validation_time': time.time()
                }
            )

            self.logger.debug(f"音频文件验证成功: {os.path.basename(audio_file)}")
            if duration:
                self.logger.debug(f"音频时长: {duration:.2f}秒")

            return audio_info

        except Exception as e:
            if isinstance(e, AudioProcessingError):
                raise
            raise AudioProcessingError(
                f"音频文件验证失败: {str(e)}",
                audio_file=audio_file
            )

    def cleanup(self, context: PipelineContext) -> None:
        """清理临时资源"""
        try:
            # 清理可能的临时文件
            # 注意：不删除生成的音频文件，因为后续阶段需要使用
            pass

        except Exception as e:
            self.logger.warning(f"音频阶段清理失败: {e}")


# 便利函数
def create_audio_stage() -> AudioProcessingStage:
    """创建音频处理阶段实例"""
    return AudioProcessingStage()