#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
音频字幕生成工具
- 支持从 Fish Speech 生成音频
- 支持从音频生成 SRT 字幕（使用 Whisper）
"""

import os
import sys
from pathlib import Path
from typing import Optional, List, Dict, Any

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))


def generate_audio_fish_speech(
    text: str,
    output_path: str,
    reference_audio: Optional[str] = None,
    reference_text: str = "",
    server_url: str = "http://localhost:7860/",
    temperature: float = 0.8,
    top_p: float = 0.8,
    repetition_penalty: float = 1.1,
    seed: int = 0
) -> Optional[str]:
    """
    使用 Fish Speech 生成音频

    Args:
        text: 要转换的文本
        output_path: 输出音频路径
        reference_audio: 参考音频文件路径（用于音色克隆）
        reference_text: 参考音频对应的文本
        server_url: Fish Speech 服务器地址
        temperature: 生成温度
        top_p: Top-P 采样参数
        repetition_penalty: 重复惩罚
        seed: 随机种子（0为随机）

    Returns:
        生成的音频文件路径，失败返回 None
    """
    try:
        from gradio_client import Client, handle_file

        print(f"连接 Fish Speech 服务器: {server_url}")
        client = Client(server_url)

        # 准备参考音频
        ref_audio = None
        if reference_audio and os.path.exists(reference_audio):
            ref_audio = handle_file(reference_audio)
            print(f"使用参考音频: {reference_audio}")

        print(f"生成音频，文本长度: {len(text)} 字符")

        result = client.predict(
            text=text,
            reference_id="",
            reference_audio=ref_audio,
            reference_text=reference_text,
            max_new_tokens=0,
            chunk_length=300,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            temperature=temperature,
            seed=seed,
            use_memory_cache="on",
            api_name="/partial"
        )

        # result[0] 是生成的音频文件路径
        generated_audio = result[0]

        if generated_audio and os.path.exists(generated_audio):
            # 复制到目标路径
            import shutil
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            shutil.copy2(generated_audio, output_path)
            print(f"音频已保存: {output_path}")
            return output_path
        else:
            print("音频生成失败")
            return None

    except ImportError:
        print("请安装 gradio_client: pip install gradio_client")
        return None
    except Exception as e:
        print(f"Fish Speech 调用失败: {e}")
        return None


def generate_subtitles_whisper(
    audio_path: str,
    output_srt_path: str,
    model_size: str = "medium",
    language: str = "zh",
    device: str = "auto"
) -> Optional[str]:
    """
    使用 Whisper 从音频生成 SRT 字幕

    Args:
        audio_path: 音频文件路径
        output_srt_path: 输出 SRT 文件路径
        model_size: Whisper 模型大小 (tiny, base, small, medium, large)
        language: 语言代码
        device: 设备 (auto, cpu, cuda)

    Returns:
        生成的 SRT 文件路径，失败返回 None
    """
    try:
        import whisper

        print(f"加载 Whisper 模型: {model_size}")

        # 自动选择设备
        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"

        model = whisper.load_model(model_size, device=device)

        print(f"转录音频: {audio_path}")
        result = model.transcribe(
            audio_path,
            language=language,
            word_timestamps=True,  # 启用词级时间戳
            verbose=False
        )

        # 生成 SRT 文件
        os.makedirs(os.path.dirname(output_srt_path) if os.path.dirname(output_srt_path) else '.', exist_ok=True)

        with open(output_srt_path, 'w', encoding='utf-8') as f:
            for i, segment in enumerate(result["segments"], 1):
                start_time = format_srt_time(segment['start'])
                end_time = format_srt_time(segment['end'])
                text = segment['text'].strip()

                f.write(f"{i}\n")
                f.write(f"{start_time} --> {end_time}\n")
                f.write(f"{text}\n\n")

        print(f"字幕已生成: {output_srt_path}")
        print(f"共 {len(result['segments'])} 个字幕段落")

        return output_srt_path

    except ImportError:
        print("请安装 openai-whisper: pip install openai-whisper")
        return None
    except Exception as e:
        print(f"Whisper 转录失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def generate_subtitles_faster_whisper(
    audio_path: str,
    output_srt_path: str,
    model_size: str = "medium",
    language: str = "zh",
    device: str = "auto"
) -> Optional[str]:
    """
    使用 faster-whisper 从音频生成 SRT 字幕（更快，资源占用更少）
    同时生成词级别时间戳 JSON 文件用于精确匹配

    Args:
        audio_path: 音频文件路径
        output_srt_path: 输出 SRT 文件路径
        model_size: 模型大小 (tiny, base, small, medium, large-v2, large-v3)
        language: 语言代码
        device: 设备 (auto, cpu, cuda)

    Returns:
        生成的 SRT 文件路径，失败返回 None
    """
    try:
        from faster_whisper import WhisperModel
        import json

        print(f"加载 faster-whisper 模型: {model_size}")

        # 自动选择设备
        if device == "auto":
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"

        compute_type = "float16" if device == "cuda" else "int8"

        model = WhisperModel(model_size, device=device, compute_type=compute_type)

        print(f"转录音频: {audio_path}")
        segments, info = model.transcribe(
            audio_path,
            language=language,
            word_timestamps=True,
            vad_filter=True  # 语音活动检测，提高准确度
        )

        # 生成 SRT 文件和词级别时间戳
        os.makedirs(os.path.dirname(output_srt_path) if os.path.dirname(output_srt_path) else '.', exist_ok=True)

        segment_list = list(segments)
        all_words = []  # 词级别时间戳
        full_text = ""  # 完整文本

        with open(output_srt_path, 'w', encoding='utf-8') as f:
            for i, segment in enumerate(segment_list, 1):
                start_time = format_srt_time(segment.start)
                end_time = format_srt_time(segment.end)
                text = segment.text.strip()
                full_text += text

                f.write(f"{i}\n")
                f.write(f"{start_time} --> {end_time}\n")
                f.write(f"{text}\n\n")

                # 收集词级别时间戳
                if hasattr(segment, 'words') and segment.words:
                    for word in segment.words:
                        all_words.append({
                            'word': word.word,
                            'start': round(word.start, 3),
                            'end': round(word.end, 3)
                        })

        # 保存词级别时间戳到 JSON 文件
        word_timestamps_path = output_srt_path.replace('.srt', '_words.json')
        with open(word_timestamps_path, 'w', encoding='utf-8') as f:
            json.dump({
                'full_text': full_text,
                'words': all_words,
                'segments': [
                    {
                        'text': seg.text.strip(),
                        'start': round(seg.start, 3),
                        'end': round(seg.end, 3)
                    }
                    for seg in segment_list
                ]
            }, f, ensure_ascii=False, indent=2)

        print(f"字幕已生成: {output_srt_path}")
        print(f"词级别时间戳: {word_timestamps_path}")
        print(f"共 {len(segment_list)} 个字幕段落, {len(all_words)} 个词")
        print(f"检测语言: {info.language}, 概率: {info.language_probability:.2%}")

        return output_srt_path

    except ImportError:
        print("请安装 faster-whisper: pip install faster-whisper")
        return None
    except Exception as e:
        print(f"faster-whisper 转录失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def format_srt_time(seconds: float) -> str:
    """将秒数转换为 SRT 时间格式 (HH:MM:SS,mmm)"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def split_by_punctuation(text: str, timestamps: List) -> List[Dict]:
    """
    根据标点符号和时间戳拆分文本为句子

    Args:
        text: 完整文本
        timestamps: 字级时间戳列表 [[start, end], ...]

    Returns:
        句子列表 [{'start': float, 'end': float, 'text': str}, ...]
    """
    import re

    # 中文标点符号（句子结束符）
    sentence_endings = r'[。！？；，、]'

    segments = []
    current_text = ""
    current_start = None
    char_index = 0

    for i, char in enumerate(text):
        if char_index < len(timestamps):
            ts = timestamps[char_index]
            if current_start is None:
                current_start = ts[0] / 1000.0

            current_text += char
            current_end = ts[1] / 1000.0
            char_index += 1

            # 检查是否是句子结束
            if re.match(sentence_endings, char) and len(current_text) > 5:
                segments.append({
                    'start': current_start,
                    'end': current_end,
                    'text': current_text.strip()
                })
                current_text = ""
                current_start = None

    # 处理剩余文本
    if current_text.strip() and current_start is not None:
        segments.append({
            'start': current_start,
            'end': current_end if 'current_end' in dir() else current_start + 5,
            'text': current_text.strip()
        })

    return segments


def split_text_estimate_time(text: str, total_duration: float) -> List[Dict]:
    """
    按标点符号拆分文本并估算时间（无精确时间戳时使用）

    Args:
        text: 完整文本
        total_duration: 音频总时长（秒）

    Returns:
        句子列表
    """
    import re

    # 按句子结束符拆分
    sentences = re.split(r'([。！？])', text)

    # 合并标点和句子
    merged = []
    for i in range(0, len(sentences) - 1, 2):
        sentence = sentences[i] + (sentences[i + 1] if i + 1 < len(sentences) else '')
        if sentence.strip():
            merged.append(sentence.strip())

    # 处理最后一个
    if len(sentences) % 2 == 1 and sentences[-1].strip():
        merged.append(sentences[-1].strip())

    if not merged:
        merged = [text]

    # 按字符数估算时间
    total_chars = sum(len(s) for s in merged)
    if total_chars == 0:
        return [{'start': 0, 'end': total_duration, 'text': text}]

    segments = []
    current_time = 0

    for sentence in merged:
        duration = (len(sentence) / total_chars) * total_duration
        segments.append({
            'start': current_time,
            'end': current_time + duration,
            'text': sentence
        })
        current_time += duration

    return segments


def generate_subtitles_funasr(
    audio_path: str,
    output_srt_path: str,
) -> Optional[str]:
    """
    使用 FunASR 从音频生成 SRT 字幕（阿里达摩院，国内下载快）

    Args:
        audio_path: 音频文件路径
        output_srt_path: 输出 SRT 文件路径

    Returns:
        生成的 SRT 文件路径，失败返回 None
    """
    try:
        from funasr import AutoModel

        # 临时禁用代理（避免代理超时问题）
        proxy_env_vars = ['HTTP_PROXY', 'HTTPS_PROXY', 'http_proxy', 'https_proxy']
        saved_proxies = {}
        for var in proxy_env_vars:
            if var in os.environ:
                saved_proxies[var] = os.environ.pop(var)
                print(f"临时禁用代理: {var}")

        print("加载 FunASR Paraformer 模型...")
        print("(首次使用会从 ModelScope 下载)")

        try:
            # 简化配置，只使用必要的模型（不使用说话人识别模型）
            model = AutoModel(
                model="paraformer-zh",
                vad_model="fsmn-vad",
                punc_model="ct-punc",
            )
        finally:
            # 恢复代理设置
            for var, value in saved_proxies.items():
                os.environ[var] = value

        print(f"转录音频: {audio_path}")
        result = model.generate(
            input=audio_path,
            batch_size_s=300,
            return_raw_text=False,
        )

        if not result or len(result) == 0:
            print("转录结果为空")
            return None

        # 调试：打印结果结构
        print(f"FunASR 返回 {len(result)} 个结果块")

        # 解析结果
        os.makedirs(os.path.dirname(output_srt_path) if os.path.dirname(output_srt_path) else '.', exist_ok=True)

        segments = []
        for item in result:
            if isinstance(item, dict):
                print(f"结果键: {item.keys()}")

                # 检查是否有 sentence_info（句子级时间戳）
                if 'sentence_info' in item and item['sentence_info']:
                    print(f"找到 sentence_info: {len(item['sentence_info'])} 个句子")
                    for sent in item['sentence_info']:
                        segments.append({
                            'start': sent.get('start', 0) / 1000.0,
                            'end': sent.get('end', 0) / 1000.0,
                            'text': sent.get('text', '').strip()
                        })

                # 检查是否有 timestamp（字级时间戳）- 用于按标点拆分
                elif 'timestamp' in item and item['timestamp']:
                    timestamps = item['timestamp']
                    text = item.get('text', '')
                    print(f"找到 timestamp: {len(timestamps)} 个时间点")

                    # 按标点符号拆分成句子
                    segments.extend(
                        split_by_punctuation(text, timestamps)
                    )

                else:
                    # 没有时间戳，尝试从文本按标点拆分（估算时间）
                    text = item.get('text', str(item))
                    if text.strip():
                        # 获取总时长
                        try:
                            from pydub import AudioSegment
                            audio = AudioSegment.from_file(audio_path)
                            total_duration = len(audio) / 1000.0
                        except:
                            total_duration = 60.0  # 默认60秒

                        segments.extend(
                            split_text_estimate_time(text, total_duration)
                        )

        # 最终检查：如果只有1个长段落，强制按标点拆分
        if len(segments) == 1 and len(segments[0]['text']) > 50:
            print("检测到单一长段落，按标点强制拆分...")
            single_seg = segments[0]
            total_duration = single_seg['end'] - single_seg['start']
            segments = split_text_estimate_time(single_seg['text'], total_duration)
            # 调整起始时间
            base_start = single_seg['start']
            for seg in segments:
                seg['start'] += base_start
                seg['end'] += base_start
            print(f"拆分后: {len(segments)} 个段落")

        # 写入 SRT 文件
        with open(output_srt_path, 'w', encoding='utf-8') as f:
            for i, seg in enumerate(segments, 1):
                start_time = format_srt_time(seg['start'])
                end_time = format_srt_time(seg['end'])
                text = seg['text']
                if text:
                    f.write(f"{i}\n")
                    f.write(f"{start_time} --> {end_time}\n")
                    f.write(f"{text}\n\n")

        print(f"字幕已生成: {output_srt_path}")
        print(f"共 {len(segments)} 个字幕段落")

        return output_srt_path

    except ImportError:
        print("=" * 50)
        print("请安装 FunASR:")
        print("  pip install funasr modelscope")
        print("=" * 50)
        return None
    except Exception as e:
        print(f"FunASR 转录失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def generate_audio_and_subtitles(
    text: str,
    output_folder: str,
    project_name: str = "output",
    use_fish_speech: bool = True,
    fish_speech_url: str = "http://localhost:7860/",
    reference_audio: Optional[str] = None,
    reference_text: str = "",
    whisper_model: str = "medium",
    use_faster_whisper: bool = True
) -> Dict[str, Any]:
    """
    一键生成音频和字幕

    Args:
        text: 要转换的文本
        output_folder: 输出目录
        project_name: 项目名称
        use_fish_speech: 是否使用 Fish Speech 生成音频
        fish_speech_url: Fish Speech 服务器地址
        reference_audio: 参考音频（用于音色克隆）
        reference_text: 参考音频文本
        whisper_model: Whisper 模型大小
        use_faster_whisper: 是否使用 faster-whisper

    Returns:
        包含音频和字幕路径的字典
    """
    os.makedirs(output_folder, exist_ok=True)

    result = {
        'success': False,
        'audio_file': None,
        'subtitle_file': None,
        'error': None
    }

    audio_path = os.path.join(output_folder, f"{project_name}.wav")
    srt_path = os.path.join(output_folder, f"{project_name}.srt")

    # 步骤1: 生成音频
    if use_fish_speech:
        print("\n=== 步骤1: 使用 Fish Speech 生成音频 ===")
        audio_file = generate_audio_fish_speech(
            text=text,
            output_path=audio_path,
            reference_audio=reference_audio,
            reference_text=reference_text,
            server_url=fish_speech_url
        )
        if not audio_file:
            result['error'] = "音频生成失败"
            return result
        result['audio_file'] = audio_file
    else:
        # 假设音频已存在
        if os.path.exists(audio_path):
            result['audio_file'] = audio_path
        else:
            result['error'] = f"音频文件不存在: {audio_path}"
            return result

    # 步骤2: 生成字幕
    print("\n=== 步骤2: 使用 Whisper 生成字幕 ===")

    if use_faster_whisper:
        subtitle_file = generate_subtitles_faster_whisper(
            audio_path=result['audio_file'],
            output_srt_path=srt_path,
            model_size=whisper_model
        )
    else:
        subtitle_file = generate_subtitles_whisper(
            audio_path=result['audio_file'],
            output_srt_path=srt_path,
            model_size=whisper_model
        )

    if not subtitle_file:
        result['error'] = "字幕生成失败"
        return result

    result['subtitle_file'] = subtitle_file
    result['success'] = True

    print("\n=== 完成 ===")
    print(f"音频文件: {result['audio_file']}")
    print(f"字幕文件: {result['subtitle_file']}")

    return result


def generate_subtitles_for_existing_audio(
    audio_path: str,
    output_srt_path: Optional[str] = None,
    engine: str = "funasr",
    whisper_model: str = "medium",
) -> Optional[str]:
    """
    为已有音频生成字幕（便捷函数）

    Args:
        audio_path: 音频文件路径
        output_srt_path: 输出 SRT 路径（默认与音频同目录同名）
        engine: 引擎选择 (funasr, whisper, faster-whisper)
        whisper_model: Whisper 模型大小（仅 whisper 引擎使用）

    Returns:
        生成的 SRT 文件路径
    """
    if not os.path.exists(audio_path):
        print(f"音频文件不存在: {audio_path}")
        return None

    if output_srt_path is None:
        base = os.path.splitext(audio_path)[0]
        output_srt_path = f"{base}.srt"

    print(f"为音频生成字幕: {audio_path}")
    print(f"使用引擎: {engine}")

    if engine == "funasr":
        return generate_subtitles_funasr(
            audio_path=audio_path,
            output_srt_path=output_srt_path
        )
    elif engine == "faster-whisper":
        return generate_subtitles_faster_whisper(
            audio_path=audio_path,
            output_srt_path=output_srt_path,
            model_size=whisper_model
        )
    else:  # whisper
        return generate_subtitles_whisper(
            audio_path=audio_path,
            output_srt_path=output_srt_path,
            model_size=whisper_model
        )


def generate_ass_karaoke_precise(
    mapping_file: str,
    words_json_file: str,
    output_ass_path: str,
    style: dict = None
) -> Optional[str]:
    """
    使用真实词级别时间戳生成精确的卡拉OK字幕

    Args:
        mapping_file: image_text_mapping.json 路径
        words_json_file: output_words.json 路径（词级别时间戳）
        output_ass_path: 输出 ASS 文件路径
        style: 样式配置

    Returns:
        生成的 ASS 文件路径
    """
    import json
    import re

    def normalize(text):
        return re.sub(r'[，。！？、；：""''「」《》【】\[\]()（）——\-–—,.!?;:\s]', '', text).lower()

    # 默认样式 - 使用楷体保持与视频字幕一致
    default_style = {
        'font_name': 'SimKai',           # 楷体
        'font_size': 52,                 # 与run_video.py一致
        'primary_color': '&H00FFFFFF',
        'secondary_color': '&H0000FFFF',
        'outline_color': '&H00000000',
        'back_color': '&H80000000',
        'bold': 0,                       # 不加粗
        'outline': 3,                    # 描边稍大
        'shadow': 1,
        'alignment': 2,                  # 底部居中
        'margin_v': 80,                  # 底部边距
    }
    if style:
        default_style.update(style)
    style = default_style

    try:
        # 1. 加载映射文件
        with open(mapping_file, 'r', encoding='utf-8') as f:
            mappings = json.load(f)
        print(f"加载映射文件: {len(mappings)} 个文本段落")

        # 2. 加载词级别时间戳
        with open(words_json_file, 'r', encoding='utf-8') as f:
            word_data = json.load(f)
        words = word_data.get('words', [])
        full_text = word_data.get('full_text', '')
        print(f"加载词时间戳: {len(words)} 个词")

        # 3. 构建字符到词的映射
        normalized_full = normalize(full_text)
        char_to_word_idx = []
        for i, word in enumerate(words):
            word_text = normalize(word['word'])
            for _ in word_text:
                char_to_word_idx.append(i)

        # 4. 生成 ASS 文件
        os.makedirs(os.path.dirname(output_ass_path) if os.path.dirname(output_ass_path) else '.', exist_ok=True)

        with open(output_ass_path, 'w', encoding='utf-8') as f:
            # ASS 头部
            f.write("[Script Info]\n")
            f.write("ScriptType: v4.00+\n")
            f.write("PlayResX: 1920\n")
            f.write("PlayResY: 1080\n\n")

            # 样式 - 卡拉OK效果：未播放是黄色，播放后变白色
            f.write("[V4+ Styles]\n")
            f.write("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n")
            # PrimaryColour=黄色(播放后), SecondaryColour=白色(播放前)
            f.write(f"Style: Karaoke,{style['font_name']},{style['font_size']},&H0000FFFF,&H00FFFFFF,{style['outline_color']},{style['back_color']},{style['bold']},0,0,0,100,100,0,0,1,{style['outline']},{style['shadow']},{style['alignment']},10,10,{style['margin_v']},1\n\n")

            # 事件
            f.write("[Events]\n")
            f.write("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")

            search_pos = 0
            subtitle_count = 0
            last_end_time = 0.0  # 跟踪上一条字幕结束时间，避免时间重叠
            MIN_DURATION = 0.3   # 最小字幕持续时间（秒）

            for mapping in mappings:
                original_text = mapping.get('text', '')
                if not original_text:
                    continue

                normalized_seg = normalize(original_text)

                # 在转录文本中找到这段的位置
                pos = normalized_full.find(normalized_seg[:15], search_pos)
                if pos == -1:
                    pos = normalized_full.find(normalized_seg[:8], search_pos)
                if pos == -1:
                    pos = normalized_full.find(normalized_seg[:5], search_pos)
                if pos == -1:
                    # 模糊匹配 - 找最相似的位置
                    pos = search_pos

                # 获取这段的起止词索引
                if pos < len(char_to_word_idx):
                    start_word_idx = char_to_word_idx[pos]
                else:
                    continue

                end_char_pos = min(pos + len(normalized_seg), len(char_to_word_idx) - 1)
                end_word_idx = char_to_word_idx[end_char_pos] if end_char_pos < len(char_to_word_idx) else len(words) - 1

                # 获取时间
                seg_start = words[start_word_idx]['start']
                seg_end = words[end_word_idx]['end']

                # 按标点拆分成短句（限制18字，最少6字）
                sentences = split_into_sentences(original_text, max_chars=18, min_chars=6)
                seg_words = words[start_word_idx:end_word_idx + 1]

                if not seg_words:
                    continue

                # 计算这段的总字符数用于时间分配
                total_seg_chars = len(normalize(original_text))
                seg_duration = seg_end - seg_start

                # 为每个句子生成字幕
                current_seg_time = seg_start
                for sentence in sentences:
                    if not sentence.strip():
                        continue

                    sent_normalized = normalize(sentence)
                    sent_char_count = len(sent_normalized)

                    # 按字符比例分配时间
                    if total_seg_chars > 0:
                        sent_duration = (sent_char_count / total_seg_chars) * seg_duration
                    else:
                        sent_duration = seg_duration / len(sentences)

                    # 确保最小持续时间
                    sent_duration = max(sent_duration, MIN_DURATION)

                    sent_start_time = current_seg_time
                    sent_end_time = sent_start_time + sent_duration

                    # 确保不超过段落结束时间
                    if sent_end_time > seg_end:
                        sent_end_time = seg_end

                    # 确保时间不重叠
                    if sent_start_time < last_end_time:
                        sent_start_time = last_end_time

                    # 确保有效时长
                    if sent_end_time <= sent_start_time:
                        sent_end_time = sent_start_time + MIN_DURATION

                    # 生成卡拉OK标签
                    actual_duration = sent_end_time - sent_start_time
                    karaoke_text = ""
                    non_punct_count = len(sent_normalized)

                    for char in sentence:
                        if char in '，。！？、；：""''「」《》【】——-–—':
                            karaoke_text += f"{{\\kf5}}{char}"
                        else:
                            # 估算每个字的时长（厘秒）
                            char_duration_cs = max(8, int((actual_duration / max(non_punct_count, 1)) * 100))
                            karaoke_text += f"{{\\kf{char_duration_cs}}}{char}"

                    start_str = format_ass_time(sent_start_time)
                    end_str = format_ass_time(sent_end_time)
                    f.write(f"Dialogue: 0,{start_str},{end_str},Karaoke,,0,0,0,,{karaoke_text}\n")
                    subtitle_count += 1

                    # 更新时间追踪
                    current_seg_time = sent_end_time
                    last_end_time = sent_end_time

                search_pos = end_char_pos

        print(f"\n✅ 精确卡拉OK字幕已生成: {output_ass_path}")
        print(f"   共 {subtitle_count} 条字幕")
        return output_ass_path

    except Exception as e:
        print(f"生成字幕失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def generate_ass_karaoke(
    mapping_file: str,
    audio_file: str,
    output_ass_path: str,
    style: dict = None,
    time_offset: float = 0.0
) -> Optional[str]:
    """
    生成带卡拉OK高亮效果的 ASS 字幕

    效果：当前播放的字高亮显示，已播放变色，未播放灰色

    Args:
        mapping_file: image_text_mapping.json 路径
        audio_file: 音频文件路径
        output_ass_path: 输出 ASS 文件路径
        style: 样式配置
        time_offset: 时间偏移（秒），正值=字幕延迟，负值=字幕提前

    Returns:
        生成的 ASS 文件路径
    """
    import json
    import re

    # 默认样式
    default_style = {
        'font_name': 'Microsoft YaHei',
        'font_size': 48,
        'primary_color': '&H00FFFFFF',    # 白色 (当前/已播放)
        'secondary_color': '&H0000FFFF',  # 黄色 (高亮)
        'outline_color': '&H00000000',    # 黑色描边
        'back_color': '&H80000000',       # 半透明背景
        'bold': -1,
        'outline': 2,
        'shadow': 1,
        'alignment': 2,  # 底部居中
        'margin_v': 60,  # 底部边距
    }

    if style:
        default_style.update(style)
    style = default_style

    try:
        # 1. 获取音频时长
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_file(audio_file)
            total_duration = len(audio) / 1000.0
        except:
            try:
                import wave
                with wave.open(audio_file, 'rb') as wf:
                    total_duration = wf.getnframes() / float(wf.getframerate())
            except:
                total_duration = 74.0

        print(f"音频时长: {total_duration:.2f} 秒")

        # 2. 加载映射文件
        with open(mapping_file, 'r', encoding='utf-8') as f:
            mappings = json.load(f)

        # 3. 收集所有文本并计算时间
        total_chars = sum(len(m.get('text', '')) for m in mappings)
        print(f"总字符数: {total_chars}")

        # 4. 生成 ASS 文件
        os.makedirs(os.path.dirname(output_ass_path) if os.path.dirname(output_ass_path) else '.', exist_ok=True)

        with open(output_ass_path, 'w', encoding='utf-8') as f:
            # ASS 头部
            f.write("[Script Info]\n")
            f.write("ScriptType: v4.00+\n")
            f.write("PlayResX: 1920\n")
            f.write("PlayResY: 1080\n")
            f.write("Timer: 100.0000\n")
            f.write("\n")

            # 样式定义
            f.write("[V4+ Styles]\n")
            f.write("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n")
            f.write(f"Style: Default,{style['font_name']},{style['font_size']},{style['primary_color']},{style['secondary_color']},{style['outline_color']},{style['back_color']},{style['bold']},0,0,0,100,100,0,0,1,{style['outline']},{style['shadow']},{style['alignment']},10,10,{style['margin_v']},1\n")
            f.write(f"Style: Karaoke,{style['font_name']},{style['font_size']},&H0000FFFF,&H00FFFFFF,{style['outline_color']},{style['back_color']},{style['bold']},0,0,0,100,100,0,0,1,{style['outline']},{style['shadow']},{style['alignment']},10,10,{style['margin_v']},1\n")
            f.write("\n")

            # 事件（字幕行）
            f.write("[Events]\n")
            f.write("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")

            current_time = 0
            subtitle_index = 0

            for mapping in mappings:
                text = mapping.get('text', '')
                if not text:
                    continue

                # 计算这段文本的时长
                segment_duration = (len(text) / total_chars) * total_duration
                segment_end = current_time + segment_duration

                # 按标点拆分成短句
                sentences = split_into_sentences(text, max_chars=25)

                # 为每个句子分配时间
                seg_chars = sum(len(s) for s in sentences)
                seg_current = current_time

                for sentence in sentences:
                    if not sentence.strip():
                        continue

                    sent_duration = (len(sentence) / seg_chars) * segment_duration if seg_chars > 0 else 1
                    sent_end = seg_current + sent_duration

                    # 生成卡拉OK效果
                    karaoke_text = generate_karaoke_tags(sentence, sent_duration)

                    # 格式化时间（应用偏移）
                    adjusted_start = max(0, seg_current + time_offset)
                    adjusted_end = max(0, sent_end + time_offset)
                    start_str = format_ass_time(adjusted_start)
                    end_str = format_ass_time(adjusted_end)

                    # 写入字幕行
                    f.write(f"Dialogue: 0,{start_str},{end_str},Karaoke,,0,0,0,,{karaoke_text}\n")

                    subtitle_index += 1
                    seg_current = sent_end

                current_time = segment_end

        print(f"\n✅ ASS 卡拉OK字幕已生成: {output_ass_path}")
        print(f"   共 {subtitle_index} 条字幕")

        return output_ass_path

    except Exception as e:
        print(f"生成ASS字幕失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def split_into_sentences(text: str, max_chars: int = 18, min_chars: int = 6) -> List[str]:
    """
    将文本拆分成适合显示的短句（避免换行）

    Args:
        text: 原始文本
        max_chars: 每行最大字符数
        min_chars: 每行最小字符数，过短的句子会合并
    """
    import re

    # 按标点拆分（包括破折号）
    sentences = re.split(r'([，。！？、；：」——])', text)

    # 重新组合（标点附加到前一句）
    combined = []
    current = ""
    for part in sentences:
        if re.match(r'^[，。！？、；：」——]+$', part):
            current += part
        else:
            if current:
                combined.append(current)
            current = part
    if current:
        combined.append(current)

    # 处理超长和过短句子
    result = []
    for sent in combined:
        sent = sent.strip()
        if not sent:
            continue

        # 如果句子超过max_chars，强制拆分
        if len(sent) > max_chars:
            # 尝试在中间找个好的拆分点
            remaining = sent
            while len(remaining) > max_chars:
                # 从max_chars位置往前找标点或破折号
                split_pos = -1
                for i in range(min(max_chars, len(remaining)) - 1, min_chars - 1, -1):
                    if remaining[i] in '，、：；——':
                        split_pos = i + 1
                        break

                if split_pos > 0:
                    result.append(remaining[:split_pos])
                    remaining = remaining[split_pos:]
                else:
                    # 没有好的拆分点，强制切分
                    result.append(remaining[:max_chars])
                    remaining = remaining[max_chars:]

            if remaining:
                # 处理剩余部分：如果太短（<=3字），即使超出max_chars也强制合并
                if result and len(remaining) <= 3:
                    result[-1] += remaining
                elif result and len(remaining) < min_chars and len(result[-1]) + len(remaining) <= max_chars + 2:
                    # 允许略微超出max_chars来合并短句
                    result[-1] += remaining
                else:
                    result.append(remaining)
        else:
            # 合并过短的句子（少于min_chars个字符）
            if result and len(sent) < min_chars and len(result[-1]) + len(sent) <= max_chars + 2:
                result[-1] += sent
            else:
                result.append(sent)

    # 最终检查：再次合并过短的句子（<=3字强制合并）
    if len(result) > 1:
        final_result = [result[0]]
        for sent in result[1:]:
            # 3字以下强制合并，不管长度
            if len(sent) <= 3:
                final_result[-1] += sent
            elif len(sent) < min_chars and len(final_result[-1]) + len(sent) <= max_chars + 3:
                final_result[-1] += sent
            else:
                final_result.append(sent)
        result = final_result

    return result if result else [text]


def generate_karaoke_tags(text: str, duration: float) -> str:
    """
    为文本生成卡拉OK标签

    使用 ASS 的 \\kf 标签实现逐字填充效果
    """
    if not text or duration <= 0:
        return text

    # 计算每个字符的时长（厘秒）
    char_count = len(text)
    char_duration_cs = int((duration / char_count) * 100)  # 转换为厘秒

    # 最小持续时间
    if char_duration_cs < 5:
        char_duration_cs = 5

    # 生成卡拉OK标签
    result = ""
    for char in text:
        if char in '，。！？、；：""''「」《》【】':
            # 标点符号时间很短
            result += f"{{\\kf5}}{char}"
        else:
            result += f"{{\\kf{char_duration_cs}}}{char}"

    return result


def format_ass_time(seconds: float) -> str:
    """将秒数转换为 ASS 时间格式 (H:MM:SS.cc)"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    centisecs = int((seconds - int(seconds)) * 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centisecs:02d}"


def generate_srt_by_ratio(
    mapping_file: str,
    audio_file: str,
    output_srt_path: str,
    max_chars_per_line: int = 20
) -> Optional[str]:
    """
    使用字符比例分配时间生成字幕（与图片时间同步）

    原理：按文本字符数比例分配音频时长

    Args:
        mapping_file: image_text_mapping.json 路径
        audio_file: 音频文件路径（用于获取时长）
        output_srt_path: 输出 SRT 文件路径
        max_chars_per_line: 每行最大字符数

    Returns:
        生成的 SRT 文件路径，失败返回 None
    """
    import json
    import re

    try:
        # 1. 获取音频时长
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_file(audio_file)
            total_duration = len(audio) / 1000.0
        except:
            try:
                import wave
                with wave.open(audio_file, 'rb') as wf:
                    frames = wf.getnframes()
                    rate = wf.getframerate()
                    total_duration = frames / float(rate)
            except:
                print(f"无法读取音频时长，使用默认74秒")
                total_duration = 74.0

        print(f"音频时长: {total_duration:.2f} 秒")

        # 2. 加载映射文件
        with open(mapping_file, 'r', encoding='utf-8') as f:
            mappings = json.load(f)
        print(f"加载映射文件: {len(mappings)} 个文本段落")

        # 3. 计算总字符数
        total_chars = sum(len(m.get('text', '')) for m in mappings)
        print(f"总字符数: {total_chars}")

        if total_chars == 0:
            print("没有文本内容")
            return None

        # 4. 按比例分配时间并拆分成短句
        final_segments = []
        current_time = 0

        for mapping in mappings:
            text = mapping.get('text', '')
            if not text:
                continue

            # 计算这段文本的时长
            segment_duration = (len(text) / total_chars) * total_duration
            segment_end = current_time + segment_duration

            # 按标点拆分成短句
            sentences = re.split(r'([，。！？、；：])', text)

            # 重新组合（标点附加到前一句）
            combined = []
            current = ""
            for part in sentences:
                if re.match(r'^[，。！？、；：]$', part):
                    current += part
                else:
                    if current:
                        combined.append(current)
                    current = part
            if current:
                combined.append(current)

            # 过滤和合并
            filtered = []
            for sent in combined:
                sent = sent.strip()
                if not sent:
                    continue
                if filtered and len(sent) < 4 and len(filtered[-1]) + len(sent) <= max_chars_per_line:
                    filtered[-1] += sent
                else:
                    filtered.append(sent)

            if not filtered:
                filtered = [text]

            # 按字符数分配时间
            seg_total_chars = sum(len(s) for s in filtered)
            if seg_total_chars == 0:
                seg_total_chars = 1

            seg_current = current_time
            for sent in filtered:
                sent_duration = (len(sent) / seg_total_chars) * segment_duration
                final_segments.append({
                    'start': seg_current,
                    'end': seg_current + sent_duration,
                    'text': sent
                })
                seg_current += sent_duration

            current_time = segment_end

        # 5. 写入 SRT 文件
        os.makedirs(os.path.dirname(output_srt_path) if os.path.dirname(output_srt_path) else '.', exist_ok=True)

        with open(output_srt_path, 'w', encoding='utf-8') as f:
            for i, seg in enumerate(final_segments, 1):
                start_time = format_srt_time(seg['start'])
                end_time = format_srt_time(seg['end'])
                text = seg['text']
                if text:
                    f.write(f"{i}\n")
                    f.write(f"{start_time} --> {end_time}\n")
                    f.write(f"{text}\n\n")

        print(f"\n✅ 字幕已生成: {output_srt_path}")
        print(f"   共 {len(final_segments)} 个字幕段落")
        print(f"   时间范围: 0.00s - {current_time:.2f}s")

        return output_srt_path

    except Exception as e:
        print(f"生成字幕失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def generate_srt_from_original_text(
    mapping_file: str,
    words_json_file: str,
    output_srt_path: str,
    max_chars_per_line: int = 25
) -> Optional[str]:
    """
    使用原始文案 + 词级别时间戳生成精确字幕

    Args:
        mapping_file: image_text_mapping.json 路径
        words_json_file: output_words.json 路径（词级别时间戳）
        output_srt_path: 输出 SRT 文件路径
        max_chars_per_line: 每行最大字符数

    Returns:
        生成的 SRT 文件路径，失败返回 None
    """
    import json
    import re

    def normalize_text(text):
        """移除标点符号用于匹配"""
        if not text:
            return ""
        text = re.sub(r'[，。！？、；：""''「」《》【】\[\]()（）——\-–—,.!?;:\s\n\r]', '', text)
        return text.lower()

    try:
        # 1. 加载映射文件（原始正确文案）
        with open(mapping_file, 'r', encoding='utf-8') as f:
            mappings = json.load(f)
        print(f"加载映射文件: {len(mappings)} 个文本段落")

        # 2. 加载词级别时间戳
        with open(words_json_file, 'r', encoding='utf-8') as f:
            word_data = json.load(f)
        words = word_data.get('words', [])
        full_text = word_data.get('full_text', '')
        print(f"加载词级别时间戳: {len(words)} 个词")

        # 3. 规范化完整文本，建立字符到词的映射
        normalized_full = normalize_text(full_text)

        # 建立字符位置 -> 词索引的映射
        char_to_word_idx = []
        for i, word in enumerate(words):
            word_text = normalize_text(word['word'])
            for _ in word_text:
                char_to_word_idx.append(i)

        print(f"规范化文本长度: {len(normalized_full)}, 字符映射长度: {len(char_to_word_idx)}")

        # 4. 为每个文本段落查找时间
        segments = []
        search_pos = 0  # 从上次位置继续搜索，确保顺序匹配

        for mapping in mappings:
            original_text = mapping.get('text', '')
            if not original_text:
                continue

            normalized_segment = normalize_text(original_text)

            # 在规范化文本中查找位置
            pos = normalized_full.find(normalized_segment, search_pos)

            if pos == -1:
                # 尝试部分匹配（前20个字符）
                search_text = normalized_segment[:20] if len(normalized_segment) > 20 else normalized_segment
                pos = normalized_full.find(search_text, search_pos)

            if pos == -1:
                print(f"  警告: 无法匹配文本 '{original_text[:30]}...'")
                continue

            # 找到开始和结束的词索引
            end_pos = pos + len(normalized_segment)
            if end_pos > len(char_to_word_idx):
                end_pos = len(char_to_word_idx)

            if pos < len(char_to_word_idx) and end_pos > 0:
                start_word_idx = char_to_word_idx[pos]
                end_word_idx = char_to_word_idx[end_pos - 1] if end_pos > 0 else start_word_idx

                start_time = words[start_word_idx]['start']
                end_time = words[end_word_idx]['end']

                segments.append({
                    'start': start_time,
                    'end': end_time,
                    'text': original_text
                })

                print(f"  匹配: {original_text[:25]}... -> {start_time:.2f}s - {end_time:.2f}s")

                # 更新搜索位置
                search_pos = pos + len(normalized_segment)

        if not segments:
            print("没有成功匹配任何段落")
            return None

        # 5. 将长文本拆分成适合显示的短句
        final_segments = []

        for seg in segments:
            text = seg['text']
            start = seg['start']
            end = seg['end']
            duration = end - start

            # 按标点符号拆分
            sentences = re.split(r'([，。！？、；：])', text)

            # 重新组合（标点符号附加到前一句）
            combined = []
            current = ""
            for i, part in enumerate(sentences):
                if re.match(r'^[，。！？、；：]$', part):
                    current += part
                else:
                    if current:
                        combined.append(current)
                    current = part
            if current:
                combined.append(current)

            # 过滤空句子并合并过短的句子
            filtered = []
            for sent in combined:
                sent = sent.strip()
                if not sent:
                    continue
                # 如果最后一个句子太短，合并到前一个
                if filtered and len(sent) < 5 and len(filtered[-1]) + len(sent) <= max_chars_per_line:
                    filtered[-1] += sent
                else:
                    filtered.append(sent)

            if not filtered:
                filtered = [text]

            # 按字符数分配时间
            total_chars = sum(len(s) for s in filtered)
            if total_chars == 0:
                total_chars = 1

            current_time = start
            for sent in filtered:
                sent_duration = (len(sent) / total_chars) * duration
                final_segments.append({
                    'start': current_time,
                    'end': current_time + sent_duration,
                    'text': sent
                })
                current_time += sent_duration

        # 6. 写入 SRT 文件
        os.makedirs(os.path.dirname(output_srt_path) if os.path.dirname(output_srt_path) else '.', exist_ok=True)

        with open(output_srt_path, 'w', encoding='utf-8') as f:
            for i, seg in enumerate(final_segments, 1):
                start_time = format_srt_time(seg['start'])
                end_time = format_srt_time(seg['end'])
                text = seg['text']
                if text:
                    f.write(f"{i}\n")
                    f.write(f"{start_time} --> {end_time}\n")
                    f.write(f"{text}\n\n")

        print(f"\n✅ 字幕已生成: {output_srt_path}")
        print(f"   共 {len(final_segments)} 个字幕段落")

        return output_srt_path

    except Exception as e:
        print(f"生成字幕失败: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============ 命令行接口 ============

def main():
    import argparse

    parser = argparse.ArgumentParser(description="音频字幕生成工具")
    subparsers = parser.add_subparsers(dest='command', help='可用命令')

    # 子命令: subtitle - 从音频生成字幕
    sub_parser = subparsers.add_parser('subtitle', help='从音频生成字幕')
    sub_parser.add_argument('audio', help='音频文件路径')
    sub_parser.add_argument('-o', '--output', help='输出 SRT 文件路径')
    sub_parser.add_argument('-e', '--engine', default='funasr',
                          choices=['funasr', 'whisper', 'faster-whisper'],
                          help='ASR 引擎 (默认: funasr，国内下载快)')
    sub_parser.add_argument('-m', '--model', default='medium',
                          choices=['tiny', 'base', 'small', 'medium', 'large', 'large-v2', 'large-v3'],
                          help='Whisper 模型大小 (仅 whisper 引擎使用)')

    # 子命令: tts - 使用 Fish Speech 生成音频
    tts_parser = subparsers.add_parser('tts', help='使用 Fish Speech 生成音频')
    tts_parser.add_argument('text_file', help='文本文件路径')
    tts_parser.add_argument('-o', '--output', required=True, help='输出音频路径')
    tts_parser.add_argument('--ref-audio', help='参考音频（用于音色克隆）')
    tts_parser.add_argument('--ref-text', default='', help='参考音频文本')
    tts_parser.add_argument('--server', default='http://localhost:7860/', help='Fish Speech 服务器地址')

    # 子命令: full - 完整流程（TTS + 字幕）
    full_parser = subparsers.add_parser('full', help='完整流程：生成音频和字幕')
    full_parser.add_argument('text_file', help='文本文件路径')
    full_parser.add_argument('-o', '--output-folder', required=True, help='输出目录')
    full_parser.add_argument('-n', '--name', default='output', help='项目名称')
    full_parser.add_argument('--ref-audio', help='参考音频')
    full_parser.add_argument('--server', default='http://localhost:7860/', help='Fish Speech 服务器地址')
    full_parser.add_argument('-m', '--model', default='medium', help='Whisper 模型大小')

    # 子命令: merge - 合并原始文案和词时间戳生成精确字幕
    merge_parser = subparsers.add_parser('merge', help='用原始文案 + 词时间戳生成精确字幕')
    merge_parser.add_argument('mapping_file', help='image_text_mapping.json 路径')
    merge_parser.add_argument('words_file', help='output_words.json 路径（词级别时间戳）')
    merge_parser.add_argument('-o', '--output', required=True, help='输出 SRT 文件路径')
    merge_parser.add_argument('--max-chars', type=int, default=25, help='每行最大字符数 (默认: 25)')

    # 子命令: ratio - 按字符比例生成字幕（与图片时间同步）
    ratio_parser = subparsers.add_parser('ratio', help='按字符比例生成字幕（推荐，与图片同步）')
    ratio_parser.add_argument('mapping_file', help='image_text_mapping.json 路径')
    ratio_parser.add_argument('audio_file', help='音频文件路径')
    ratio_parser.add_argument('-o', '--output', required=True, help='输出 SRT 文件路径')
    ratio_parser.add_argument('--max-chars', type=int, default=20, help='每行最大字符数 (默认: 20)')

    # 子命令: karaoke - 生成卡拉OK高亮字幕（基于字符比例）
    karaoke_parser = subparsers.add_parser('karaoke', help='生成卡拉OK高亮字幕（基于字符比例）')
    karaoke_parser.add_argument('mapping_file', help='image_text_mapping.json 路径')
    karaoke_parser.add_argument('audio_file', help='音频文件路径')
    karaoke_parser.add_argument('-o', '--output', required=True, help='输出 ASS 文件路径')
    karaoke_parser.add_argument('--font', default='Microsoft YaHei', help='字体名称')
    karaoke_parser.add_argument('--font-size', type=int, default=48, help='字体大小')
    karaoke_parser.add_argument('--delay', type=float, default=0.3, help='字幕延迟秒数（默认0.3秒，正值=延迟）')

    # 子命令: karaoke2 - 生成精确卡拉OK字幕（基于词时间戳，更准确）
    karaoke2_parser = subparsers.add_parser('karaoke2', help='生成精确卡拉OK字幕（基于词时间戳，推荐）')
    karaoke2_parser.add_argument('mapping_file', help='image_text_mapping.json 路径')
    karaoke2_parser.add_argument('words_file', help='output_words.json 路径')
    karaoke2_parser.add_argument('-o', '--output', required=True, help='输出 ASS 文件路径')
    karaoke2_parser.add_argument('--font', default='Microsoft YaHei', help='字体名称')
    karaoke2_parser.add_argument('--font-size', type=int, default=48, help='字体大小')

    args = parser.parse_args()

    if args.command == 'subtitle':
        generate_subtitles_for_existing_audio(
            audio_path=args.audio,
            output_srt_path=args.output,
            engine=args.engine,
            whisper_model=args.model
        )

    elif args.command == 'tts':
        with open(args.text_file, 'r', encoding='utf-8') as f:
            text = f.read()
        generate_audio_fish_speech(
            text=text,
            output_path=args.output,
            reference_audio=args.ref_audio,
            reference_text=args.ref_text,
            server_url=args.server
        )

    elif args.command == 'full':
        with open(args.text_file, 'r', encoding='utf-8') as f:
            text = f.read()
        generate_audio_and_subtitles(
            text=text,
            output_folder=args.output_folder,
            project_name=args.name,
            fish_speech_url=args.server,
            reference_audio=args.ref_audio,
            whisper_model=args.model
        )

    elif args.command == 'merge':
        generate_srt_from_original_text(
            mapping_file=args.mapping_file,
            words_json_file=args.words_file,
            output_srt_path=args.output,
            max_chars_per_line=args.max_chars
        )

    elif args.command == 'ratio':
        generate_srt_by_ratio(
            mapping_file=args.mapping_file,
            audio_file=args.audio_file,
            output_srt_path=args.output,
            max_chars_per_line=args.max_chars
        )

    elif args.command == 'karaoke':
        generate_ass_karaoke(
            mapping_file=args.mapping_file,
            audio_file=args.audio_file,
            output_ass_path=args.output,
            style={
                'font_name': args.font,
                'font_size': args.font_size,
            },
            time_offset=args.delay
        )

    elif args.command == 'karaoke2':
        generate_ass_karaoke_precise(
            mapping_file=args.mapping_file,
            words_json_file=args.words_file,
            output_ass_path=args.output,
            style={
                'font_name': args.font,
                'font_size': args.font_size,
            }
        )

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
