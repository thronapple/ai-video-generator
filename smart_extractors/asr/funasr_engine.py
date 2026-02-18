#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
FunASR引擎模块
封装FunASR语音识别模型（Paraformer）
"""

import os
import time
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass, field

# 尝试导入FunASR
try:
    from funasr import AutoModel
    FUNASR_AVAILABLE = True
except ImportError:
    FUNASR_AVAILABLE = False

# 尝试导入音频处理
try:
    import librosa
    import soundfile as sf
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False

# 导入日志
try:
    from logger_config import get_logger
    logger = get_logger(__name__)
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


@dataclass
class TranscriptSegment:
    """转录片段"""
    text: str
    start_time: float
    end_time: float
    confidence: float = 1.0
    speaker: str = None


@dataclass
class TranscriptWord:
    """转录词"""
    word: str
    start_time: float
    end_time: float
    confidence: float = 1.0


@dataclass
class TranscriptionResult:
    """转录结果"""
    text: str                                  # 完整文本
    segments: List[TranscriptSegment]          # 片段列表
    words: List[TranscriptWord] = None         # 词级别时间戳
    language: str = "zh"                       # 检测到的语言
    duration: float = 0                        # 音频时长
    process_time: float = 0                    # 处理时间
    metadata: Dict[str, Any] = field(default_factory=dict)


class FunASREngine:
    """
    FunASR引擎

    封装阿里达摩院FunASR语音识别模型
    支持Paraformer-Large中文识别
    """

    # 模型配置
    MODELS = {
        'paraformer-large': 'iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch',
        'paraformer': 'iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch',
        'paraformer-en': 'iic/speech_paraformer-large_asr_nat-en-16k-common-vocab10020',
    }

    # 显存需求 (MB)
    VRAM_REQUIREMENTS = {
        'paraformer-large': 2048,
        'paraformer': 2048,
        'paraformer-en': 2048,
    }

    def __init__(
        self,
        model_name: str = 'paraformer-large',
        language: str = 'zh',
        device: str = 'auto',
        hotwords: List[str] = None,
        use_vad: bool = True,
        use_punc: bool = True
    ):
        """
        初始化FunASR引擎

        Args:
            model_name: 模型名称
            language: 语言 ('zh', 'en')
            device: 设备 ('auto', 'cuda', 'cpu')
            hotwords: 热词列表
            use_vad: 是否使用语音活动检测
            use_punc: 是否使用标点恢复
        """
        if not FUNASR_AVAILABLE:
            raise ImportError("funasr未安装，请运行: pip install funasr modelscope")

        self.model_name = model_name
        self.language = language
        self.device = self._resolve_device(device)
        self.hotwords = hotwords or []
        self.use_vad = use_vad
        self.use_punc = use_punc

        self.model = None
        self._is_loaded = False

        logger.info(f"FunASREngine初始化: model={model_name}, "
                    f"lang={language}, device={self.device}")

    def _resolve_device(self, device: str) -> str:
        """解析设备"""
        if device == "auto":
            try:
                import torch
                if torch.cuda.is_available():
                    return "cuda"
            except ImportError:
                pass
            return "cpu"
        return device

    @property
    def is_loaded(self) -> bool:
        """模型是否已加载"""
        return self._is_loaded

    @property
    def estimated_vram_mb(self) -> int:
        """估算的显存需求"""
        return self.VRAM_REQUIREMENTS.get(self.model_name, 2048)

    def load(self) -> bool:
        """
        加载模型

        Returns:
            是否加载成功
        """
        if self._is_loaded:
            return True

        try:
            logger.info(f"加载FunASR模型: {self.model_name}")
            start_time = time.time()

            # 获取模型ID
            model_id = self.MODELS.get(self.model_name, self.model_name)

            # 加载模型
            self.model = AutoModel(
                model=model_id,
                device=self.device,
                vad_model="iic/speech_fsmn_vad_zh-cn-16k-common-pytorch" if self.use_vad else None,
                punc_model="iic/punc_ct-transformer_cn-en-common-vocab471067-large" if self.use_punc else None,
            )

            self._is_loaded = True
            load_time = time.time() - start_time

            logger.info(f"FunASR模型加载完成: {load_time:.1f}s")
            return True

        except Exception as e:
            logger.error(f"FunASR模型加载失败: {e}")
            self._is_loaded = False
            return False

    def unload(self) -> bool:
        """
        卸载模型

        Returns:
            是否卸载成功
        """
        if not self._is_loaded:
            return True

        try:
            logger.info("卸载FunASR模型")

            del self.model
            self.model = None

            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

            import gc
            gc.collect()

            self._is_loaded = False
            logger.info("FunASR模型卸载完成")
            return True

        except Exception as e:
            logger.error(f"FunASR模型卸载失败: {e}")
            return False

    def transcribe(
        self,
        audio_path: str,
        chunk_size: int = 30,
        return_words: bool = True
    ) -> TranscriptionResult:
        """
        转录音频

        Args:
            audio_path: 音频文件路径
            chunk_size: 分块大小(秒)
            return_words: 是否返回词级别时间戳

        Returns:
            转录结果
        """
        if not self._is_loaded:
            if not self.load():
                raise RuntimeError("FunASR模型未加载")

        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"音频文件不存在: {audio_path}")

        try:
            start_time = time.time()

            # 获取音频时长
            duration = self._get_audio_duration(audio_path)

            # 执行识别
            # 如果需要词级时间戳，添加word_timestamp参数
            generate_kwargs = {
                'input': audio_path,
                'batch_size_s': chunk_size,
            }

            if self.hotwords:
                generate_kwargs['hotword'] = self.hotwords

            # 关键：启用词级时间戳
            # 不同版本的FunASR可能使用不同的参数名
            if return_words:
                # 方法1: 新版FunASR使用word_timestamp_type
                generate_kwargs['word_timestamp_type'] = 'word'
                logger.info(f"🔍 启用词级时间戳: word_timestamp_type='word'")
                # 方法2: 某些版本使用timestamp_type
                # generate_kwargs['timestamp_type'] = 'word'

            logger.info(f"📋 FunASR generate参数: {list(generate_kwargs.keys())}")

            try:
                result = self.model.generate(**generate_kwargs)
            except TypeError as e:
                # 如果参数不支持，尝试不带word_timestamp参数
                if 'word_timestamp_type' in str(e) or 'timestamp_type' in str(e):
                    logger.warning(f"FunASR模型不支持词级时间戳参数，尝试默认方式: {e}")
                    generate_kwargs.pop('word_timestamp_type', None)
                    generate_kwargs.pop('timestamp_type', None)
                    result = self.model.generate(**generate_kwargs)
                else:
                    raise

            process_time = time.time() - start_time

            # 调试：打印结果结构以帮助诊断（使用INFO级别确保可见）
            if return_words:
                logger.info(f"🔍 FunASR返回结果类型: {type(result)}")
                if isinstance(result, list) and len(result) > 0:
                    logger.info(f"🔍 结果项数量: {len(result)}")
                    if isinstance(result[0], dict):
                        logger.info(f"🔍 结果字典键: {list(result[0].keys())}")

                        # 检查timestamp字段
                        if 'timestamp' in result[0]:
                            timestamps = result[0]['timestamp']
                            logger.info(f"🔍 timestamp字段类型: {type(timestamps)}, 长度: {len(timestamps) if timestamps else 0}")

                            if timestamps and len(timestamps) > 0:
                                # 显示前3个时间戳的完整结构
                                ts_sample = timestamps[:3] if len(timestamps) > 3 else timestamps
                                logger.info(f"🔍 时间戳样例 (前{len(ts_sample)}个):")
                                for i, ts in enumerate(ts_sample):
                                    logger.info(f"    [{i}] {ts} (类型: {type(ts)}, 长度: {len(ts) if isinstance(ts, (list, tuple)) else 'N/A'})")

                        # 检查其他可能包含词级信息的字段
                        for key in ['words', 'word_info', 'details', 'token_timestamp']:
                            if key in result[0]:
                                logger.info(f"🔍 发现字段 '{key}': {type(result[0][key])}")

            # 解析结果
            return self._parse_result(result, duration, process_time, return_words)

        except Exception as e:
            logger.error(f"转录失败: {e}")
            raise

    def transcribe_from_video(
        self,
        video_path: str,
        temp_audio_path: str = None,
        **kwargs
    ) -> TranscriptionResult:
        """
        从视频转录

        Args:
            video_path: 视频文件路径
            temp_audio_path: 临时音频文件路径
            **kwargs: 传递给transcribe的参数

        Returns:
            转录结果
        """
        import tempfile

        # 提取音频
        if temp_audio_path is None:
            temp_audio_path = tempfile.mktemp(suffix='.wav')

        try:
            self._extract_audio(video_path, temp_audio_path)
            return self.transcribe(temp_audio_path, **kwargs)
        finally:
            # 清理临时文件
            if os.path.exists(temp_audio_path) and temp_audio_path.startswith(tempfile.gettempdir()):
                os.remove(temp_audio_path)

    def _extract_audio(self, video_path: str, audio_path: str) -> None:
        """从视频提取音频"""
        try:
            import subprocess
            cmd = [
                'ffmpeg', '-y', '-i', video_path,
                '-vn', '-acodec', 'pcm_s16le',
                '-ar', '16000', '-ac', '1',
                audio_path
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            logger.debug(f"音频提取完成: {audio_path}")
        except Exception as e:
            logger.error(f"音频提取失败: {e}")
            raise

    def _get_audio_duration(self, audio_path: str) -> float:
        """获取音频时长"""
        try:
            if AUDIO_AVAILABLE:
                duration = librosa.get_duration(path=audio_path)
                return duration
            else:
                # 使用ffprobe
                import subprocess
                cmd = [
                    'ffprobe', '-v', 'quiet',
                    '-show_entries', 'format=duration',
                    '-of', 'default=noprint_wrappers=1:nokey=1',
                    audio_path
                ]
                result = subprocess.run(cmd, capture_output=True, text=True)
                return float(result.stdout.strip())
        except Exception:
            return 0

    def _parse_result(
        self,
        result: Any,
        duration: float,
        process_time: float,
        return_words: bool
    ) -> TranscriptionResult:
        """解析FunASR结果"""
        segments = []
        words = []
        full_text = ""

        if isinstance(result, list) and len(result) > 0:
            for item in result:
                if isinstance(item, dict):
                    text = item.get('text', '')
                    full_text += text + " "

                    # 解析时间戳
                    if 'timestamp' in item:
                        timestamps = item['timestamp']
                        if timestamps:
                            segment_start = None
                            segment_end = None

                            # 关键修复：FunASR返回的格式是 [start, end]，文字在text字段中
                            # 需要将text分割并与时间戳配对
                            text_chars = []
                            if text and return_words:
                                # FunASR的text格式是空格分隔的字符，如 "明 朝 那 些 事"
                                text_chars = [c for c in text.replace(' ', '').strip() if c]

                            # 处理词级时间戳
                            for idx, ts in enumerate(timestamps):
                                if isinstance(ts, (list, tuple)) and len(ts) >= 2:
                                    start = ts[0] / 1000.0  # 毫秒转秒
                                    end = ts[1] / 1000.0

                                    # 记录段落时间范围
                                    if segment_start is None or start < segment_start:
                                        segment_start = start
                                    if segment_end is None or end > segment_end:
                                        segment_end = end

                                    # 词级别时间戳处理
                                    if return_words:
                                        # 方法1：时间戳包含文字（三元组格式：[start, end, word]）
                                        if len(ts) >= 3:
                                            word_text = str(ts[2]).strip()
                                            if word_text:
                                                words.append(TranscriptWord(
                                                    word=word_text,
                                                    start_time=start,
                                                    end_time=end
                                                ))
                                        # 方法2：时间戳不包含文字，从text字段提取（FunASR常见格式）
                                        elif text_chars and idx < len(text_chars):
                                            word_text = text_chars[idx]
                                            if word_text:
                                                words.append(TranscriptWord(
                                                    word=word_text,
                                                    start_time=start,
                                                    end_time=end
                                                ))

                            # 创建段落（使用完整文本和时间范围）
                            if text.strip():
                                segments.append(TranscriptSegment(
                                    text=text.strip(),
                                    start_time=segment_start if segment_start is not None else 0,
                                    end_time=segment_end if segment_end is not None else duration
                                ))

                    # 句子级别时间戳（备用格式）
                    elif 'sentence_info' in item:
                        for sent in item['sentence_info']:
                            segments.append(TranscriptSegment(
                                text=sent.get('text', ''),
                                start_time=sent.get('start', 0) / 1000.0,
                                end_time=sent.get('end', 0) / 1000.0
                            ))

        # 如果没有解析到segments，创建一个默认的
        if not segments and full_text.strip():
            segments.append(TranscriptSegment(
                text=full_text.strip(),
                start_time=0,
                end_time=duration
            ))

        # 使用INFO级别确保日志可见
        logger.info(f"📊 解析结果: 文本长度={len(full_text)}, "
                    f"段落数={len(segments)}, 词数={len(words) if return_words else 'N/A'}")

        if return_words:
            if words and len(words) > 0:
                logger.info(f"✅ 成功提取词级时间戳: {len(words)} 个词")
                # 显示前3个词作为示例
                sample_words = words[:3]
                logger.info(f"📝 词级时间戳示例: {[(w.word, f'{w.start_time:.2f}s-{w.end_time:.2f}s') for w in sample_words]}")
            else:
                logger.warning(f"⚠️ 未能提取词级时间戳（words列表为空）")

        return TranscriptionResult(
            text=full_text.strip(),
            segments=segments,
            words=words if (return_words and words) else None,
            language=self.language,
            duration=duration,
            process_time=process_time,
            metadata={
                'model': self.model_name,
                'device': self.device,
                'word_count': len(words) if return_words else 0
            }
        )

    def get_status(self) -> Dict[str, Any]:
        """获取引擎状态"""
        return {
            "model_name": self.model_name,
            "language": self.language,
            "device": self.device,
            "is_loaded": self._is_loaded,
            "estimated_vram_mb": self.estimated_vram_mb,
            "use_vad": self.use_vad,
            "use_punc": self.use_punc,
            "hotwords_count": len(self.hotwords)
        }
