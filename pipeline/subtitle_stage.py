#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
字幕生成阶段模块
负责字幕生成、时间同步和格式化的Pipeline阶段
"""

import json
import os
import re
import time
import tempfile
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path

from pipeline.base import PipelineStage, PipelineContext
from exceptions import SubtitleProcessingError, FileProcessingError, handle_pipeline_error
from models import SubtitleProcessingParams, FileInfo, ProcessingResult
from logger_config import get_logger

logger = get_logger(__name__)


class SubtitleGenerationStage(PipelineStage):
    """字幕生成阶段

    负责：
    1. 字幕文件生成（基于文本和音频时长）
    2. 时间同步和分段
    3. 字幕格式化和样式设置
    4. SRT文件输出
    """

    def __init__(self):
        super().__init__(
            name="subtitle_generation",
            description="字幕生成和时间同步阶段"
        )

    def validate_input(self, context: PipelineContext) -> bool:
        """验证输入参数"""
        try:
            # 检查必需的资产
            text_content = context.get_asset('text_content')
            if not text_content:
                self.logger.error("缺少文本内容资产")
                return False

            audio_duration = context.get_asset('audio_duration')
            if not audio_duration or audio_duration <= 0:
                self.logger.error("缺少有效的音频时长信息")
                return False

            config = context.project_config.get('config', {})
            if config.get('subtitle_use_asr_alignment', False):
                audio_file = context.get_asset('audio_file')
                if not audio_file or not os.path.exists(audio_file):
                    self.logger.error("缺少有效的音频文件用于ASR对齐")
                    return False

            # 检查字幕目录配置
            if 'subtitles_folder' not in context.project_config:
                self.logger.error("缺少subtitles_folder配置")
                return False

            # 确保字幕目录存在
            subtitles_folder = context.project_config['subtitles_folder']
            os.makedirs(subtitles_folder, exist_ok=True)

            return True

        except Exception as e:
            self.logger.error(f"输入验证失败: {e}")
            return False

    def process(self, context: PipelineContext) -> PipelineContext:
        """处理字幕生成"""
        try:
            # 提取配置和资产
            config = context.project_config.get('config', {})
            text_content = context.get_asset('text_content')
            audio_duration = context.get_asset('audio_duration')
            audio_file = context.get_asset('audio_file')
            subtitles_folder = context.project_config['subtitles_folder']

            # 创建字幕处理参数
            subtitle_params = self._extract_subtitle_params(config)

            # 检查是否有Edge TTS生成的词级SRT
            word_level_srt = context.get_asset('word_level_srt')
            use_karaoke_subtitle = config.get('use_karaoke_subtitle', False)

            # 如果有词级SRT且启用了卡拉OK字幕，优先使用高亮字幕
            if word_level_srt and use_karaoke_subtitle:
                self.logger.info("检测到Edge TTS词级SRT，使用高亮字幕生成...")
                subtitle_result = self._generate_highlighted_subtitles_from_word_srt(
                    word_level_srt,
                    text_content,
                    subtitles_folder,
                    subtitle_params,
                    config
                )

                # 更新上下文并返回
                if subtitle_result and subtitle_result.success:
                    self._update_context_with_subtitle(context, subtitle_result, subtitle_params, audio_duration)
                    return context

            use_asr_alignment = config.get('subtitle_use_asr_alignment', False)
            subtitle_result = None

            if not use_asr_alignment:
                # 优先检查是否有已存在的字幕文件
                existing_subtitle = self._find_existing_subtitle(subtitles_folder)
                if existing_subtitle:
                    self.logger.info(f"使用已有字幕文件: {os.path.basename(existing_subtitle)}")
                    subtitle_result = ProcessingResult(
                        success=True,
                        data=existing_subtitle,
                        warnings=[],
                        metadata={'segments_count': self._count_subtitle_segments(existing_subtitle)}
                    )

            if subtitle_result is None:
                image_text_mapping = (
                    context.get_asset('image_text_mapping')
                    or context.project_config.get('image_text_mapping')
                    or context.metadata.get('image_text_mapping')
                )

                if use_asr_alignment:
                    try:
                        subtitle_result = self._generate_subtitles_with_asr(
                            subtitle_params,
                            text_content,
                            audio_duration,
                            subtitles_folder,
                            audio_file,
                            config,
                            image_text_mapping
                        )
                    except SubtitleProcessingError as e:
                        self.logger.warning(f"ASR对齐失败，回退到比例分配: {e}")
                        subtitle_result = self._generate_subtitles(
                            subtitle_params,
                            text_content,
                            audio_duration,
                            subtitles_folder
                        )
                else:
                    # 生成字幕内容
                    subtitle_result = self._generate_subtitles(
                        subtitle_params,
                        text_content,
                        audio_duration,
                        subtitles_folder
                    )

            # 验证字幕文件
            subtitle_info = self._validate_subtitle_file(subtitle_result.data)

            # 更新上下文
            context.add_asset('subtitle_file', subtitle_result.data)
            context.add_asset('subtitle_info', subtitle_info)
            context.add_asset('subtitle_params', subtitle_params)

            aligned_image_mapping = subtitle_result.metadata.get('aligned_image_text_mapping')
            if aligned_image_mapping:
                context.add_asset('image_text_mapping', aligned_image_mapping)
                context.metadata['image_text_mapping'] = {
                    'source': 'asr_alignment',
                    'count': len(aligned_image_mapping)
                }

            # 添加处理结果到元数据
            try:
                context.metadata['subtitle_processing'] = {
                    'subtitle_file': os.path.basename(subtitle_result.data),
                    'segments_count': subtitle_result.metadata.get('segments_count', 0),
                    'total_duration': audio_duration,
                    'format': subtitle_params.subtitle_format.value if hasattr(subtitle_params.subtitle_format, 'value') else str(subtitle_params.subtitle_format),
                    'style': 'modern' if subtitle_params.modern_style else 'classic'
                }
            except Exception as e:
                self.logger.error(f"设置字幕元数据失败: {e}")
                self.logger.debug(f"subtitle_params类型: {type(subtitle_params)}")
                self.logger.debug(f"subtitle_format类型: {type(subtitle_params.subtitle_format)}")
                raise

            # 记录警告
            for warning in subtitle_result.warnings:
                context.add_warning(f"字幕生成: {warning}")
            fallback_segments = subtitle_result.metadata.get('fallback_segments', 0)
            if fallback_segments:
                context.add_warning(f"字幕生成: {fallback_segments} 个段落使用ASR兜底")

            self.logger.info(f"字幕生成完成: {os.path.basename(subtitle_result.data)}")
            self.logger.info(f"字幕段数: {subtitle_result.metadata.get('segments_count', 0)}")

            return context

        except Exception as e:
            error = handle_pipeline_error(e, self.name)
            self.logger.error(f"字幕生成失败: {error}")
            raise error

    def _find_existing_subtitle(self, subtitles_folder: str) -> Optional[str]:
        """查找已存在的字幕文件"""
        try:
            if not os.path.exists(subtitles_folder):
                return None

            # 支持的字幕格式
            subtitle_extensions = ['.srt', '.ass', '.ssa', '.vtt']

            # 查找字幕文件（按修改时间排序，最新的优先）
            subtitle_files = []
            for ext in subtitle_extensions:
                files = list(Path(subtitles_folder).glob(f'*{ext}'))
                subtitle_files.extend(files)

            if not subtitle_files:
                return None

            # 按修改时间排序，返回最新的
            subtitle_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            latest_subtitle = str(subtitle_files[0])

            self.logger.info(f"找到已有字幕文件: {os.path.basename(latest_subtitle)}")
            return latest_subtitle

        except Exception as e:
            self.logger.warning(f"查找字幕文件失败: {e}")
            return None

    def _count_subtitle_segments(self, subtitle_file: str) -> int:
        """统计字幕段落数"""
        try:
            with open(subtitle_file, 'r', encoding='utf-8') as f:
                content = f.read()

            # 简单统计：SRT格式中每个段落以数字开头
            import re
            segments = re.findall(r'^\d+\s*$', content, re.MULTILINE)
            return len(segments)

        except Exception as e:
            self.logger.warning(f"统计字幕段落失败: {e}")
            return 0

    def _extract_subtitle_params(self, config: Dict[str, Any]) -> SubtitleProcessingParams:
        """提取字幕处理参数"""
        from models import SubtitleFormat

        # 处理 subtitle_format，确保是枚举类型
        subtitle_format_value = config.get("subtitle_format", "srt")
        if isinstance(subtitle_format_value, str):
            try:
                subtitle_format = SubtitleFormat(subtitle_format_value.lower())
            except ValueError:
                self.logger.warning(f"无效的字幕格式: {subtitle_format_value}，使用默认值 srt")
                subtitle_format = SubtitleFormat.SRT
        else:
            subtitle_format = subtitle_format_value

        return SubtitleProcessingParams(
            max_line_length=config.get("subtitle_max_line_length", 25),
            font_size=config.get("subtitle_font_size", 48),
            font_family=config.get("subtitle_font_family", "Arial"),
            position=config.get("subtitle_position", 0.85),
            background_opacity=config.get("subtitle_bg_opacity", 0.7),
            text_color=config.get("subtitle_text_color", "white"),
            stroke_color=config.get("subtitle_stroke_color", "black"),
            stroke_width=config.get("subtitle_stroke_width", 1),
            subtitle_format=subtitle_format,
            enable_highlights=config.get("subtitle_enable_highlights", True),
            modern_style=config.get("subtitle_modern_style", True),
            metadata=config.get("subtitle_metadata", {})
        )

    def _generate_subtitles(
        self,
        subtitle_params: SubtitleProcessingParams,
        text_content: str,
        audio_duration: float,
        subtitles_folder: str
    ) -> ProcessingResult:
        """生成字幕内容"""
        try:
            # 生成输出文件名
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            subtitle_file = os.path.join(subtitles_folder, f"subtitles_{timestamp}.srt")

            self.logger.info("开始字幕生成...")

            # 分段文本
            segments = self._segment_text(text_content, subtitle_params)

            # 计算时间分配
            timed_segments = self._calculate_timing(segments, audio_duration)

            # 生成SRT内容
            srt_content = self._generate_srt_content(timed_segments, subtitle_params)

            # 写入文件
            with open(subtitle_file, 'w', encoding='utf-8') as f:
                f.write(srt_content)

            # 验证生成结果
            if not os.path.exists(subtitle_file):
                raise SubtitleProcessingError(
                    "字幕文件生成失败：文件未创建",
                    subtitle_file=subtitle_file
                )

            file_size = os.path.getsize(subtitle_file)
            if file_size < 10:  # 小于10字节可能是空文件
                raise SubtitleProcessingError(
                    f"字幕文件过小: {file_size} bytes",
                    subtitle_file=subtitle_file
                )

            self.logger.info(f"字幕文件生成成功: {os.path.basename(subtitle_file)}")

            # 收集警告
            warnings = []
            if len(segments) < 2:
                warnings.append("文本过短，建议增加内容以获得更好的字幕效果")

            if audio_duration > 300:  # 5分钟
                warnings.append("音频较长，建议检查字幕时间分配是否合理")

            return ProcessingResult(
                success=True,
                data=subtitle_file,
                warnings=warnings,
                metadata={
                    'segments_count': len(timed_segments),
                    'file_size': file_size,
                    'avg_segment_duration': audio_duration / len(timed_segments) if timed_segments else 0
                }
            )

        except Exception as e:
            if isinstance(e, SubtitleProcessingError):
                raise
            raise SubtitleProcessingError(
                f"字幕生成失败: {str(e)}"
            )

    def _generate_subtitles_with_asr(
        self,
        subtitle_params: SubtitleProcessingParams,
        text_content: str,
        audio_duration: float,
        subtitles_folder: str,
        audio_file: str,
        config: Dict[str, Any],
        image_text_mapping: Optional[List[Dict[str, Any]]] = None
    ) -> ProcessingResult:
        """Generate subtitles using ASR word timestamps and align with original text."""
        try:
            if not audio_file or not os.path.exists(audio_file):
                raise SubtitleProcessingError(
                    "ASR对齐失败：音频文件不存在"
                )

            timestamp = time.strftime("%Y%m%d_%H%M%S")
            subtitle_file = os.path.join(subtitles_folder, f"subtitles_{timestamp}.srt")

            asr_result = self._run_asr_alignment(audio_file, config)
            words = asr_result['words']

            normalized_full, char_to_word, word_char_start = self._build_word_index(words)
            if not normalized_full or not char_to_word:
                raise SubtitleProcessingError(
                    "ASR对齐失败：无有效文本用于匹配"
                )

            segments = self._segment_text(text_content, subtitle_params)

            aligned_segments, stats = self._align_segments_to_words(
                segments,
                words,
                normalized_full,
                char_to_word,
                word_char_start,
                audio_duration,
                config,
                subtitle_params
            )

            if not aligned_segments:
                raise SubtitleProcessingError(
                    "ASR对齐失败：未生成有效字幕段落"
                )

            srt_content = self._generate_srt_from_segments(aligned_segments, subtitle_params)

            with open(subtitle_file, 'w', encoding='utf-8') as f:
                f.write(srt_content)

            if not os.path.exists(subtitle_file):
                raise SubtitleProcessingError(
                    "字幕文件生成失败：文件未创建",
                    subtitle_file=subtitle_file
                )

            file_size = os.path.getsize(subtitle_file)
            if file_size < 10:
                raise SubtitleProcessingError(
                    f"字幕文件过小: {file_size} bytes",
                    subtitle_file=subtitle_file
                )

            words_json_path = self._write_words_json(subtitle_file, words, asr_result['full_text'], aligned_segments)

            ass_path = None
            use_karaoke = config.get('use_karaoke_subtitle') or config.get('skip_moviepy_subtitle')
            if use_karaoke:
                ass_path = subtitle_file.replace('.srt', '_highlight.ass')
                self._generate_ass_from_segments(aligned_segments, ass_path, subtitle_params, config)
                self.logger.info(f"生成ASR高亮字幕: {os.path.basename(ass_path)}")

            aligned_mapping = None
            if image_text_mapping:
                aligned_mapping = self._align_image_text_mapping(
                    image_text_mapping,
                    words,
                    normalized_full,
                    char_to_word,
                    word_char_start,
                    audio_duration,
                    config
                )

            warnings = []
            if stats['fallback_segments'] > 0:
                warnings.append(f"有 {stats['fallback_segments']} 个字幕段落使用ASR兜底")

            if stats['low_coverage_segments'] > 0:
                warnings.append(f"有 {stats['low_coverage_segments']} 个字幕段落匹配覆盖率偏低")

            # 如果生成了ASS高亮字幕，优先使用ASS文件
            final_subtitle_file = ass_path if ass_path and os.path.exists(ass_path) else subtitle_file

            return ProcessingResult(
                success=True,
                data=final_subtitle_file,  # 返回ASS文件（如果存在）
                warnings=warnings,
                metadata={
                    'segments_count': len(aligned_segments),
                    'file_size': file_size,
                    'avg_segment_duration': audio_duration / len(aligned_segments) if aligned_segments else 0,
                    'fallback_segments': stats['fallback_segments'],
                    'low_coverage_segments': stats['low_coverage_segments'],
                    'words_json': words_json_path,
                    'ass_file': ass_path,
                    'srt_file': subtitle_file,  # 同时保存SRT文件路径
                    'aligned_image_text_mapping': aligned_mapping,
                    'subtitle_type': 'karaoke_highlighted_asr' if ass_path else 'plain_srt'
                }
            )

        except SubtitleProcessingError:
            raise
        except Exception as e:
            raise SubtitleProcessingError(
                f"ASR字幕生成失败: {str(e)}"
            )

    def _run_asr_alignment(self, audio_file: str, config: Dict[str, Any]) -> Dict[str, Any]:
        """Run ASR to collect word timestamps for alignment."""
        engine_name = config.get("subtitle_asr_engine", "funasr")
        if engine_name != "funasr":
            raise SubtitleProcessingError(
                f"不支持的ASR引擎: {engine_name}"
            )

        try:
            from smart_extractors.asr.funasr_engine import FunASREngine
        except ImportError as e:
            raise SubtitleProcessingError(
                "ASR对齐失败：FunASR未安装"
            ) from e

        hotwords = config.get('subtitle_asr_hotwords') or config.get('asr_hotwords') or []
        model_name = config.get('subtitle_asr_model') or config.get('asr_model', 'paraformer')
        device = config.get('subtitle_asr_device') or config.get('asr_device', 'auto')
        use_vad = config.get('subtitle_asr_use_vad', False)
        use_punc = config.get('subtitle_asr_use_punc', True)

        engine = FunASREngine(
            model_name=model_name,
            language='zh',
            device=device,
            hotwords=hotwords,
            use_vad=use_vad,
            use_punc=use_punc
        )

        result = engine.transcribe(audio_file, return_words=True)

        words = []
        if result.words:
            for word in result.words:
                word_text = str(word.word).strip()
                if not word_text:
                    continue
                words.append({
                    'word': word_text,
                    'start': float(word.start_time),
                    'end': float(word.end_time)
                })

        if not words:
            raise SubtitleProcessingError(
                "ASR对齐失败：未返回词级时间戳"
            )

        full_text = "".join([w['word'] for w in words])

        return {
            'words': words,
            'full_text': full_text,
            'result': result
        }

    def _segment_text(self, text_content: str, params: SubtitleProcessingParams) -> List[str]:
        """将文本分段"""
        try:
            # 清理文本
            text = text_content.strip()
            if not text:
                raise SubtitleProcessingError("文本内容为空")

            # 按句号、问号、感叹号分句
            sentences = []
            current_sentence = ""

            for char in text:
                current_sentence += char
                if char in ['。', '？', '！', '.', '?', '!']:
                    if current_sentence.strip():
                        sentences.append(current_sentence.strip())
                        current_sentence = ""

            # 处理最后一句（如果没有结束标点）
            if current_sentence.strip():
                sentences.append(current_sentence.strip())

            # 根据最大行长度进一步分割
            segments = []
            for sentence in sentences:
                if len(sentence) <= params.max_line_length:
                    segments.append(sentence)
                else:
                    # 长句子需要分割
                    words = list(sentence)  # 中文按字符分割
                    current_segment = ""

                    for word in words:
                        if len(current_segment + word) <= params.max_line_length:
                            current_segment += word
                        else:
                            if current_segment:
                                segments.append(current_segment)
                            current_segment = word

                    if current_segment:
                        segments.append(current_segment)

            # 确保至少有一个段落
            if not segments:
                segments = [text[:params.max_line_length]]

            self.logger.debug(f"文本分为 {len(segments)} 个段落")
            return segments

        except Exception as e:
            raise SubtitleProcessingError(
                f"文本分段失败: {str(e)}"
            )

    def _calculate_timing(self, segments: List[str], total_duration: float) -> List[Tuple[str, float, float]]:
        """计算时间分配"""
        try:
            if not segments:
                raise SubtitleProcessingError("没有文本段落可用于时间分配")

            # 基于文本长度分配时间
            segment_lengths = [len(segment) for segment in segments]
            total_length = sum(segment_lengths)

            if total_length == 0:
                raise SubtitleProcessingError("文本总长度为0")

            timed_segments = []
            current_time = 0.0

            for i, (segment, length) in enumerate(zip(segments, segment_lengths)):
                # 根据文本长度比例分配时间
                duration = (length / total_length) * total_duration

                # 最小持续时间1秒，最大持续时间15秒
                duration = max(1.0, min(15.0, duration))

                start_time = current_time
                end_time = current_time + duration

                # 确保不超过总时长
                if end_time > total_duration:
                    end_time = total_duration
                    duration = end_time - start_time

                timed_segments.append((segment, start_time, end_time))
                current_time = end_time

                # 如果已经到达总时长，停止分配
                if current_time >= total_duration:
                    break

            # 调整最后一个段落以匹配总时长
            if timed_segments and current_time < total_duration:
                last_segment = timed_segments[-1]
                timed_segments[-1] = (last_segment[0], last_segment[1], total_duration)

            self.logger.debug(f"时间分配完成，{len(timed_segments)} 个段落")
            return timed_segments

        except Exception as e:
            raise SubtitleProcessingError(
                f"时间分配失败: {str(e)}"
            )

    def _generate_srt_content(
        self,
        timed_segments: List[Tuple[str, float, float]],
        params: SubtitleProcessingParams
    ) -> str:
        """生成SRT格式内容"""
        try:
            srt_lines = []

            for i, (text, start_time, end_time) in enumerate(timed_segments, 1):
                # 段落编号
                srt_lines.append(str(i))

                # 时间戳
                start_timestamp = self._format_timestamp(start_time)
                end_timestamp = self._format_timestamp(end_time)
                srt_lines.append(f"{start_timestamp} --> {end_timestamp}")

                # 文本内容（可能包含样式）
                formatted_text = self._format_subtitle_text(text, params)
                srt_lines.append(formatted_text)

                # 空行分隔
                srt_lines.append("")

            return "\n".join(srt_lines)

        except Exception as e:
            raise SubtitleProcessingError(
                f"SRT内容生成失败: {str(e)}"
            )

    def _generate_srt_from_segments(
        self,
        timed_segments: List[Dict[str, Any]],
        params: SubtitleProcessingParams
    ) -> str:
        """Generate SRT content from aligned segment dicts."""
        try:
            srt_lines = []
            for i, segment in enumerate(timed_segments, 1):
                srt_lines.append(str(i))
                start_timestamp = self._format_timestamp(segment['start'])
                end_timestamp = self._format_timestamp(segment['end'])
                srt_lines.append(f"{start_timestamp} --> {end_timestamp}")

                display_text = segment.get('display_text') or segment.get('text', '')
                formatted_text = self._format_subtitle_text(display_text, params)
                srt_lines.append(formatted_text)
                srt_lines.append("")

            return "\n".join(srt_lines)
        except Exception as e:
            raise SubtitleProcessingError(
                f"SRT内容生成失败: {str(e)}"
            )

    def _format_timestamp(self, seconds: float) -> str:
        """格式化时间戳为SRT格式"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        milliseconds = int((seconds % 1) * 1000)

        return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"

    def _format_subtitle_text(self, text: str, params: SubtitleProcessingParams) -> str:
        """格式化字幕文本"""
        text = self._sanitize_display_text(text, params)
        if not text:
            return text

        if not params.modern_style:
            return text

        # 现代样式可以添加一些格式化
        # 这里可以根据需要添加颜色、字体等标记
        formatted_text = text

        # 如果启用高亮，可以标记重要词汇
        if params.enable_highlights:
            # 简单的关键词高亮示例
            keywords = ['重要', '关键', '核心', '主要']
            for keyword in keywords:
                if keyword in formatted_text:
                    formatted_text = formatted_text.replace(
                        keyword,
                        f"<font color=\"yellow\">{keyword}</font>"
                    )

        return formatted_text

    def _sanitize_display_text(self, text: str, params: SubtitleProcessingParams) -> str:
        """Normalize subtitle text for display and avoid line breaks."""
        if not text:
            return ""

        text = text.replace('\\N', ' ').replace('\\n', ' ')
        text = text.replace('\n', ' ').replace('\r', ' ')

        # Replace quoted content with bracketed content.
        text = re.sub(r'“([^”]+)”', r'[\1]', text)
        text = re.sub(r'‘([^’]+)’', r'[\1]', text)
        text = re.sub(r'「([^」]+)」', r'[\1]', text)
        text = re.sub(r'『([^』]+)』', r'[\1]', text)
        text = re.sub(r'"([^"]+)"', r'[\1]', text)
        text = re.sub(r"'([^']+)'", r'[\1]', text)

        # Remove punctuation and normalize separators.
        text = re.sub(r'[。\.]', '', text)
        text = re.sub(r'[，,、]', ' ', text)
        text = re.sub(r'[：:]', '', text)
        text = re.sub(r'[！!]', '', text)

        # Optionally strip square brackets.
        text = text.replace('[', '').replace(']', '')

        # Collapse whitespace.
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _generate_ass_from_segments(
        self,
        aligned_segments: List[Dict[str, Any]],
        output_ass: str,
        subtitle_params: SubtitleProcessingParams,
        config: Dict[str, Any]
    ) -> None:
        """Generate ASS karaoke subtitles from aligned segments."""
        if not aligned_segments:
            return

        os.makedirs(os.path.dirname(output_ass) if os.path.dirname(output_ass) else '.', exist_ok=True)

        video_width = int(config.get("video_width", 1080))
        video_height = int(config.get("video_height", 1920))
        font_name = config.get("font", subtitle_params.font_family or "Arial")
        font_size = int(config.get("font_size", subtitle_params.font_size))
        margin_v = int(video_height * (1 - subtitle_params.position))

        with open(output_ass, 'w', encoding='utf-8') as f:
            f.write("[Script Info]\n")
            f.write("ScriptType: v4.00+\n")
            f.write(f"PlayResX: {video_width}\n")
            f.write(f"PlayResY: {video_height}\n")
            f.write("ScaledBorderAndShadow: yes\n\n")

            f.write("[V4+ Styles]\n")
            f.write("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
                    "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
                    "Alignment, MarginL, MarginR, MarginV, Encoding\n")
            f.write(
                f"Style: Karaoke,{font_name},{font_size},&H00FFFFFF,&H0000FFFF,&H00000000,&H80000000,"
                f"-1,0,0,0,100,100,0,0,1,2,1,2,20,20,{margin_v},1\n\n"
            )

            f.write("[Events]\n")
            f.write("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")

            for segment in aligned_segments:
                start_time = segment['start']
                end_time = segment['end']
                if end_time <= start_time:
                    continue

                display_text = segment.get('display_text') or segment.get('text', '')
                display_text = self._sanitize_display_text(display_text, subtitle_params)
                if not display_text:
                    continue

                duration = end_time - start_time
                non_space_count = len([ch for ch in display_text if ch.strip()])
                if non_space_count == 0:
                    continue

                per_char_cs = max(1, int((duration / non_space_count) * 100))
                karaoke_text = ""
                for char in display_text:
                    if not char.strip():
                        karaoke_text += "{\\kf1}" + char
                    else:
                        karaoke_text += "{\\kf" + str(per_char_cs) + "}" + char

                start_str = self._format_ass_time(start_time)
                end_str = self._format_ass_time(end_time)
                f.write(f"Dialogue: 0,{start_str},{end_str},Karaoke,,0,0,0,,{karaoke_text}\n")

    def _format_ass_time(self, seconds: float) -> str:
        """Format seconds to ASS time (H:MM:SS.CS)."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        centiseconds = int((seconds - int(seconds)) * 100)
        return f"{hours:d}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"

    def _align_segments_to_words(
        self,
        segments: List[str],
        words: List[Dict[str, Any]],
        normalized_full: str,
        char_to_word: List[int],
        word_char_start: List[int],
        audio_duration: float,
        config: Dict[str, Any],
        subtitle_params: SubtitleProcessingParams
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """Align text segments to ASR word timestamps."""
        min_coverage = float(config.get('subtitle_alignment_min_coverage', 0.7))
        min_duration = float(config.get('subtitle_alignment_min_duration', 0.3))
        allow_fallback = config.get('subtitle_alignment_fallback_to_asr', True)

        aligned_segments = []
        search_pos = 0
        word_index = 0
        last_end_time = 0.0
        fallback_segments = 0
        low_coverage_segments = 0

        for segment in segments:
            if not segment.strip():
                continue

            match = self._find_text_timing_by_words(
                segment,
                normalized_full,
                char_to_word,
                words,
                search_pos,
                min_coverage
            )

            if match['matched']:
                start_time = match['start']
                end_time = match['end']
                search_pos = match['end_pos']
                word_index = max(word_index, match['end_word_idx'] + 1)
                text = segment
                source = 'aligned'

                if match['coverage'] < min_coverage:
                    low_coverage_segments += 1
            else:
                if not allow_fallback:
                    continue

                fallback = self._fallback_from_words(
                    words,
                    word_index,
                    segment,
                    audio_duration,
                    min_duration
                )
                if not fallback:
                    continue

                text = fallback['text']
                start_time = fallback['start']
                end_time = fallback['end']
                word_index = fallback['end_word_idx'] + 1
                if word_char_start:
                    next_pos = word_char_start[min(word_index, len(word_char_start) - 1)]
                    search_pos = max(search_pos, next_pos)
                fallback_segments += 1
                source = 'fallback'

            if start_time < last_end_time:
                start_time = last_end_time

            if end_time <= start_time:
                end_time = min(audio_duration, start_time + min_duration)

            last_end_time = end_time

            display_text = self._sanitize_display_text(text, subtitle_params)
            if not display_text:
                display_text = text.strip()

            aligned_segments.append({
                'text': text,
                'display_text': display_text,
                'start': start_time,
                'end': end_time,
                'source': source,
                'coverage': match['coverage']
            })

        if aligned_segments and last_end_time < audio_duration:
            aligned_segments[-1]['end'] = audio_duration

        return aligned_segments, {
            'fallback_segments': fallback_segments,
            'low_coverage_segments': low_coverage_segments
        }

    def _align_image_text_mapping(
        self,
        image_text_mapping: List[Dict[str, Any]],
        words: List[Dict[str, Any]],
        normalized_full: str,
        char_to_word: List[int],
        word_char_start: List[int],
        audio_duration: float,
        config: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Align image mappings to ASR timestamps for gap-free timing."""
        min_coverage = float(config.get('subtitle_alignment_min_coverage', 0.7))
        min_duration = float(config.get('image_alignment_min_duration', 0.5))

        aligned = []
        search_pos = 0
        word_index = 0
        last_end_time = 0.0

        for mapping in image_text_mapping:
            text = mapping.get('text', '')
            match = self._find_text_timing_by_words(
                text,
                normalized_full,
                char_to_word,
                words,
                search_pos,
                min_coverage
            )

            if match['matched']:
                start_time = match['start']
                end_time = match['end']
                search_pos = match['end_pos']
                word_index = max(word_index, match['end_word_idx'] + 1)
                coverage = match['coverage']
                source = 'aligned'
            else:
                fallback = self._fallback_from_words(
                    words,
                    word_index,
                    text,
                    audio_duration,
                    min_duration
                )
                if not fallback:
                    continue

                start_time = fallback['start']
                end_time = fallback['end']
                word_index = fallback['end_word_idx'] + 1
                if word_char_start:
                    next_pos = word_char_start[min(word_index, len(word_char_start) - 1)]
                    search_pos = max(search_pos, next_pos)
                coverage = 0.0
                source = 'fallback'

            if start_time < last_end_time:
                start_time = last_end_time

            if end_time <= start_time:
                end_time = min(audio_duration, start_time + min_duration)

            last_end_time = end_time

            new_mapping = dict(mapping)
            new_mapping['start_time'] = start_time
            new_mapping['end_time'] = end_time
            new_mapping['duration'] = end_time - start_time
            new_mapping['similarity_score'] = coverage
            new_mapping['alignment_source'] = source
            aligned.append(new_mapping)

        if aligned and last_end_time < audio_duration:
            aligned[-1]['end_time'] = audio_duration
            aligned[-1]['duration'] = audio_duration - aligned[-1]['start_time']

        return aligned

    def _find_text_timing_by_words(
        self,
        text_segment: str,
        normalized_full: str,
        char_to_word: List[int],
        words: List[Dict[str, Any]],
        search_start: int,
        min_coverage: float
    ) -> Dict[str, Any]:
        """Find timing for a text segment using ASR word timestamps."""
        normalized_segment = self._normalize_text_for_alignment(text_segment)
        if not normalized_segment:
            return {'matched': False, 'coverage': 0.0}

        match = self._find_match_position(normalized_segment, normalized_full, search_start, min_coverage)
        if not match:
            return {'matched': False, 'coverage': 0.0}

        pos, match_len, coverage = match
        if pos >= len(char_to_word):
            return {'matched': False, 'coverage': 0.0}

        end_pos = min(pos + match_len - 1, len(char_to_word) - 1)
        start_word_idx = char_to_word[pos]
        end_word_idx = char_to_word[end_pos]

        return {
            'matched': True,
            'start': words[start_word_idx]['start'],
            'end': words[end_word_idx]['end'],
            'end_pos': pos + match_len,
            'start_word_idx': start_word_idx,
            'end_word_idx': end_word_idx,
            'coverage': coverage
        }

    def _find_match_position(
        self,
        normalized_segment: str,
        normalized_full: str,
        search_start: int,
        min_coverage: float
    ) -> Optional[Tuple[int, int, float]]:
        if search_start >= len(normalized_full):
            return None

        pos = normalized_full.find(normalized_segment, search_start)
        if pos != -1:
            return pos, len(normalized_segment), 1.0

        for prefix_len in (15, 8, 5):
            if len(normalized_segment) <= prefix_len:
                continue
            prefix = normalized_segment[:prefix_len]
            pos = normalized_full.find(prefix, search_start)
            if pos != -1:
                coverage = prefix_len / max(len(normalized_segment), 1)
                if coverage >= min_coverage:
                    return pos, prefix_len, coverage

        match = self._fuzzy_find_position(normalized_segment, normalized_full, search_start, min_coverage)
        return match

    def _fuzzy_find_position(
        self,
        normalized_segment: str,
        normalized_full: str,
        search_start: int,
        min_coverage: float
    ) -> Optional[Tuple[int, int, float]]:
        if not normalized_segment or not normalized_full:
            return None

        query_prefix = normalized_segment[:min(20, len(normalized_segment))]
        query_len = len(query_prefix)
        window_size = max(1, int(query_len * 1.2))

        best_pos = None
        best_score = min_coverage
        search_end = min(len(normalized_full), search_start + 200)

        for i in range(search_start, max(search_start, search_end - window_size) + 1):
            window = normalized_full[i:i + window_size]
            score = self._calculate_similarity(query_prefix, window)
            if score > best_score:
                best_score = score
                best_pos = i

        if best_pos is None:
            return None

        match_len = int(best_score * len(normalized_segment))
        match_len = max(1, min(match_len, len(normalized_segment)))
        return best_pos, match_len, best_score

    def _calculate_similarity(self, s1: str, s2: str) -> float:
        if not s1 or not s2:
            return 0.0

        shorter = s1 if len(s1) <= len(s2) else s2
        longer = s2 if len(s1) <= len(s2) else s1

        matches = 0
        j = 0
        for char in shorter:
            while j < len(longer):
                if longer[j] == char:
                    matches += 1
                    j += 1
                    break
                j += 1

        return matches / len(shorter) if shorter else 0.0

    def _build_word_index(
        self,
        words: List[Dict[str, Any]]
    ) -> Tuple[str, List[int], List[int]]:
        normalized_parts = []
        char_to_word = []
        word_char_start = []
        current_pos = 0

        for idx, word in enumerate(words):
            word_text = self._normalize_text_for_alignment(word['word'])
            word_char_start.append(current_pos)

            if not word_text:
                continue

            normalized_parts.append(word_text)
            for _ in word_text:
                char_to_word.append(idx)
            current_pos += len(word_text)

        return "".join(normalized_parts), char_to_word, word_char_start

    def _normalize_text_for_alignment(self, text: str) -> str:
        if not text:
            return ""
        text = re.sub(r'[，。！？、；：""\'`「」《》【】\[\]()（）——\-–—,.!?;:\s\n\r]', '', text)
        return text.lower()

    def _fallback_from_words(
        self,
        words: List[Dict[str, Any]],
        start_word_idx: int,
        original_text: str,
        audio_duration: float,
        min_duration: float
    ) -> Optional[Dict[str, Any]]:
        if start_word_idx >= len(words):
            return None

        target_chars = len(self._normalize_text_for_alignment(original_text))
        max_words = max(1, min(30, target_chars + 5))

        collected_words = []
        char_count = 0
        idx = start_word_idx

        while idx < len(words) and (char_count < target_chars or not collected_words):
            word_text = words[idx]['word']
            collected_words.append(word_text)
            char_count += len(self._normalize_text_for_alignment(word_text)) or len(word_text)
            idx += 1
            if len(collected_words) >= max_words:
                break

        if not collected_words:
            return None

        end_word_idx = idx - 1
        start_time = words[start_word_idx]['start']
        end_time = words[end_word_idx]['end']

        if end_time < start_time:
            end_time = start_time + min_duration

        end_time = min(end_time, audio_duration)

        # 关键修复：使用原始文本而不是ASR识别的文本（避免错别字）
        return {
            'text': original_text,  # 使用原文，而不是ASR识别的文字
            'start': start_time,
            'end': end_time,
            'end_word_idx': end_word_idx
        }

    def _write_words_json(
        self,
        subtitle_file: str,
        words: List[Dict[str, Any]],
        full_text: str,
        aligned_segments: List[Dict[str, Any]]
    ) -> str:
        words_path = subtitle_file.replace('.srt', '_words.json')
        data = {
            'full_text': full_text,
            'words': words,
            'segments': [
                {
                    'text': segment.get('display_text', segment.get('text', '')),
                    'start': round(segment['start'], 3),
                    'end': round(segment['end'], 3),
                    'source': segment.get('source', '')
                }
                for segment in aligned_segments
            ]
        }

        with open(words_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        return words_path

    def _validate_subtitle_file(self, subtitle_file: str) -> FileInfo:
        """验证字幕文件并获取信息"""
        try:
            if not os.path.exists(subtitle_file):
                raise SubtitleProcessingError(
                    f"字幕文件不存在: {subtitle_file}",
                    subtitle_file=subtitle_file
                )

            # 获取文件基本信息
            file_size = os.path.getsize(subtitle_file)
            file_format = Path(subtitle_file).suffix.lstrip('.')

            # 验证文件内容
            try:
                with open(subtitle_file, 'r', encoding='utf-8') as f:
                    content = f.read()

                # 验证字幕文件格式
                if not content.strip():
                    raise SubtitleProcessingError(
                        "字幕文件为空",
                        subtitle_file=subtitle_file
                    )

                # 根据文件格式进行验证
                if file_format == 'ass':
                    # ASS格式验证：检查是否包含必要的节
                    required_sections = ['[Script Info]', '[V4+ Styles]', '[Events]']
                    missing_sections = [sec for sec in required_sections if sec not in content]
                    if missing_sections:
                        self.logger.warning(f"ASS文件缺少某些节: {missing_sections}")
                elif file_format == 'srt':
                    # SRT格式验证：检查基本结构
                    lines = content.strip().split('\n')
                    if len(lines) < 3:
                        raise SubtitleProcessingError(
                            "SRT字幕文件格式不正确",
                            subtitle_file=subtitle_file
                        )

            except UnicodeDecodeError:
                raise SubtitleProcessingError(
                    "字幕文件编码错误",
                    subtitle_file=subtitle_file
                )

            # 创建文件信息
            subtitle_info = FileInfo(
                path=subtitle_file,
                size=file_size,
                format=file_format,
                metadata={
                    'validation_passed': True,
                    'validation_time': time.time(),
                    'content_length': len(content)
                }
            )

            self.logger.debug(f"字幕文件验证成功: {os.path.basename(subtitle_file)}")
            return subtitle_info

        except Exception as e:
            if isinstance(e, SubtitleProcessingError):
                raise
            raise SubtitleProcessingError(
                f"字幕文件验证失败: {str(e)}",
                subtitle_file=subtitle_file
            )

    def _generate_highlighted_subtitles_from_word_srt(
        self,
        word_level_srt: str,
        text_content: str,
        subtitles_folder: str,
        subtitle_params: SubtitleProcessingParams,
        config: Dict[str, Any]
    ) -> ProcessingResult:
        """使用Edge TTS词级SRT生成高亮字幕"""
        try:
            # 导入高亮字幕生成函数
            from subtitle_generator import create_highlighted_ass_subtitles_with_text

            # 生成输出文件名
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_ass = os.path.join(subtitles_folder, f"subtitles_highlighted_{timestamp}.ass")

            self.logger.info("开始生成带高亮效果的ASS字幕...")

            # 获取字体配置
            font = config.get("font", subtitle_params.font_family or "Arial")
            time_offset = int(config.get("subtitle_time_offset", 0))
            duration_factor = float(config.get("subtitle_duration_factor", 1.0))

            # 生成高亮字幕
            result_ass = create_highlighted_ass_subtitles_with_text(
                word_level_srt=word_level_srt,
                original_text=text_content,
                output_ass=output_ass,
                font=font,
                time_offset=time_offset,
                duration_factor=duration_factor
            )

            if not result_ass or not os.path.exists(result_ass):
                raise SubtitleProcessingError(
                    "高亮字幕生成失败：文件未创建",
                    subtitle_file=output_ass
                )

            file_size = os.path.getsize(result_ass)
            if file_size < 10:
                raise SubtitleProcessingError(
                    f"高亮字幕文件过小: {file_size} bytes",
                    subtitle_file=result_ass
                )

            self.logger.info(f"高亮字幕生成成功: {os.path.basename(result_ass)}")

            # 统计字幕段落数
            segments_count = self._count_ass_segments(result_ass)

            return ProcessingResult(
                success=True,
                data=result_ass,
                warnings=[],
                metadata={
                    'segments_count': segments_count,
                    'file_size': file_size,
                    'subtitle_type': 'karaoke_highlighted',
                    'source': 'edge_tts_word_level'
                }
            )

        except Exception as e:
            if isinstance(e, SubtitleProcessingError):
                raise
            raise SubtitleProcessingError(
                f"高亮字幕生成失败: {str(e)}"
            )

    def _count_ass_segments(self, ass_file: str) -> int:
        """统计ASS字幕段落数"""
        try:
            with open(ass_file, 'r', encoding='utf-8') as f:
                content = f.read()

            # ASS格式中每个Dialogue行是一个段落
            dialogue_lines = [line for line in content.split('\n') if line.startswith('Dialogue:')]
            return len(dialogue_lines)

        except Exception as e:
            self.logger.warning(f"统计ASS字幕段落失败: {e}")
            return 0

    def _update_context_with_subtitle(
        self,
        context: PipelineContext,
        subtitle_result: ProcessingResult,
        subtitle_params: SubtitleProcessingParams,
        audio_duration: float
    ) -> None:
        """更新上下文与字幕处理结果"""
        # 验证字幕文件
        subtitle_info = self._validate_subtitle_file(subtitle_result.data)

        # 更新上下文
        context.add_asset('subtitle_file', subtitle_result.data)
        context.add_asset('subtitle_info', subtitle_info)
        context.add_asset('subtitle_params', subtitle_params)

        # 添加处理结果到元数据
        context.metadata['subtitle_processing'] = {
            'subtitle_file': os.path.basename(subtitle_result.data),
            'segments_count': subtitle_result.metadata.get('segments_count', 0),
            'total_duration': audio_duration,
            'format': subtitle_params.subtitle_format.value,
            'style': 'modern' if subtitle_params.modern_style else 'classic',
            'subtitle_type': subtitle_result.metadata.get('subtitle_type', 'standard')
        }

        # 记录警告
        for warning in subtitle_result.warnings:
            context.add_warning(f"字幕生成: {warning}")

        self.logger.info(f"字幕生成完成: {os.path.basename(subtitle_result.data)}")
        self.logger.info(f"字幕段数: {subtitle_result.metadata.get('segments_count', 0)}")

    def cleanup(self, context: PipelineContext) -> None:
        """清理临时资源"""
        try:
            # 字幕生成通常不需要清理临时文件
            # 生成的字幕文件是最终产物，应该保留
            pass

        except Exception as e:
            self.logger.warning(f"字幕阶段清理失败: {e}")


# 便利函数
def create_subtitle_stage() -> SubtitleGenerationStage:
    """创建字幕生成阶段实例"""
    return SubtitleGenerationStage()
