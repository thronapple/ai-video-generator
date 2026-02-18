#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
视频转字幕工具
- 从视频中提取音频
- 使用 ASR 引擎（FunASR/Whisper）生成字幕
"""

import os
import sys
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, List, Dict, Any

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.audio_subtitle_generator import (
    generate_subtitles_funasr,
    generate_subtitles_faster_whisper,
    generate_subtitles_whisper,
    format_srt_time
)


def extract_audio_from_video(
    video_path: str,
    output_audio_path: Optional[str] = None,
    audio_format: str = "wav",
    sample_rate: int = 16000,
    mono: bool = True
) -> Optional[str]:
    """
    从视频文件中提取音频

    Args:
        video_path: 视频文件路径
        output_audio_path: 输出音频路径（默认与视频同目录同名）
        audio_format: 音频格式 (wav, mp3, m4a)
        sample_rate: 采样率（默认16000，适合语音识别）
        mono: 是否转为单声道（默认True，适合语音识别）

    Returns:
        提取的音频文件路径，失败返回 None
    """
    if not os.path.exists(video_path):
        print(f"视频文件不存在: {video_path}")
        return None

    # 确定输出路径
    if output_audio_path is None:
        base = os.path.splitext(video_path)[0]
        output_audio_path = f"{base}.{audio_format}"

    # 确保输出目录存在
    output_dir = os.path.dirname(output_audio_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print(f"正在从视频提取音频...")
    print(f"  输入: {video_path}")
    print(f"  输出: {output_audio_path}")

    # 构建 FFmpeg 命令
    cmd = [
        "ffmpeg",
        "-i", video_path,
        "-vn",  # 不处理视频
        "-acodec", "pcm_s16le" if audio_format == "wav" else "libmp3lame",
        "-ar", str(sample_rate),  # 采样率
    ]

    if mono:
        cmd.extend(["-ac", "1"])  # 单声道

    cmd.extend([
        "-y",  # 覆盖输出
        output_audio_path
    ])

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace'
        )

        if result.returncode != 0:
            print(f"FFmpeg 错误: {result.stderr}")
            return None

        if os.path.exists(output_audio_path):
            # 获取音频时长
            duration = get_audio_duration(output_audio_path)
            print(f"音频提取成功: {output_audio_path}")
            if duration:
                print(f"  时长: {duration:.2f} 秒")
            return output_audio_path
        else:
            print("音频提取失败：输出文件不存在")
            return None

    except FileNotFoundError:
        print("错误：未找到 FFmpeg，请确保已安装 FFmpeg 并添加到 PATH")
        print("  Windows: https://ffmpeg.org/download.html")
        print("  Linux: sudo apt install ffmpeg")
        return None
    except Exception as e:
        print(f"提取音频时出错: {e}")
        return None


def get_audio_duration(audio_path: str) -> Optional[float]:
    """获取音频时长（秒）"""
    try:
        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            audio_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            return float(result.stdout.strip())
    except:
        pass

    # 备选方案：使用 pydub
    try:
        from pydub import AudioSegment
        audio = AudioSegment.from_file(audio_path)
        return len(audio) / 1000.0
    except:
        pass

    return None


def get_video_info(video_path: str) -> Dict[str, Any]:
    """获取视频信息"""
    info = {
        'duration': None,
        'width': None,
        'height': None,
        'fps': None,
        'audio_codec': None,
        'video_codec': None
    }

    try:
        cmd = [
            "ffprobe",
            "-v", "quiet",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            import json
            data = json.loads(result.stdout)

            # 格式信息
            if 'format' in data:
                info['duration'] = float(data['format'].get('duration', 0))

            # 流信息
            for stream in data.get('streams', []):
                if stream['codec_type'] == 'video':
                    info['width'] = stream.get('width')
                    info['height'] = stream.get('height')
                    info['video_codec'] = stream.get('codec_name')
                    # FPS
                    fps_str = stream.get('r_frame_rate', '0/1')
                    if '/' in fps_str:
                        num, den = fps_str.split('/')
                        if int(den) > 0:
                            info['fps'] = int(num) / int(den)
                elif stream['codec_type'] == 'audio':
                    info['audio_codec'] = stream.get('codec_name')

    except Exception as e:
        print(f"获取视频信息失败: {e}")

    return info


def video_to_subtitle(
    video_path: str,
    output_srt_path: Optional[str] = None,
    engine: str = "funasr",
    whisper_model: str = "medium",
    keep_audio: bool = False,
    audio_output_path: Optional[str] = None
) -> Optional[str]:
    """
    从视频生成字幕（主函数）

    Args:
        video_path: 视频文件路径
        output_srt_path: 输出字幕路径（默认与视频同目录同名）
        engine: ASR 引擎 (funasr, whisper, faster-whisper)
        whisper_model: Whisper 模型大小
        keep_audio: 是否保留提取的音频文件
        audio_output_path: 音频输出路径（如果指定）

    Returns:
        生成的字幕文件路径，失败返回 None
    """
    if not os.path.exists(video_path):
        print(f"视频文件不存在: {video_path}")
        return None

    print("=" * 50)
    print("视频转字幕工具")
    print("=" * 50)

    # 获取视频信息
    video_info = get_video_info(video_path)
    print(f"\n视频信息:")
    print(f"  文件: {os.path.basename(video_path)}")
    if video_info['duration']:
        minutes = int(video_info['duration'] // 60)
        seconds = video_info['duration'] % 60
        print(f"  时长: {minutes}分{seconds:.1f}秒")
    if video_info['width'] and video_info['height']:
        print(f"  分辨率: {video_info['width']}x{video_info['height']}")

    # 确定字幕输出路径
    if output_srt_path is None:
        base = os.path.splitext(video_path)[0]
        output_srt_path = f"{base}.srt"

    # 确定音频路径
    if audio_output_path:
        temp_audio = audio_output_path
        use_temp = False
    elif keep_audio:
        base = os.path.splitext(video_path)[0]
        temp_audio = f"{base}_audio.wav"
        use_temp = False
    else:
        # 使用临时文件
        temp_dir = tempfile.gettempdir()
        temp_audio = os.path.join(temp_dir, f"video_audio_{os.getpid()}.wav")
        use_temp = True

    try:
        # 步骤1：提取音频
        print(f"\n[步骤1/2] 提取音频...")
        audio_path = extract_audio_from_video(video_path, temp_audio)
        if not audio_path:
            print("音频提取失败")
            return None

        # 步骤2：生成字幕
        print(f"\n[步骤2/2] 生成字幕 (引擎: {engine})...")

        if engine == "funasr":
            srt_path = generate_subtitles_funasr(
                audio_path=audio_path,
                output_srt_path=output_srt_path
            )
        elif engine == "faster-whisper":
            srt_path = generate_subtitles_faster_whisper(
                audio_path=audio_path,
                output_srt_path=output_srt_path,
                model_size=whisper_model
            )
        else:  # whisper
            srt_path = generate_subtitles_whisper(
                audio_path=audio_path,
                output_srt_path=output_srt_path,
                model_size=whisper_model
            )

        if srt_path:
            print("\n" + "=" * 50)
            print("处理完成!")
            print(f"  字幕文件: {srt_path}")
            if keep_audio or audio_output_path:
                print(f"  音频文件: {audio_path}")
            print("=" * 50)
            return srt_path
        else:
            print("字幕生成失败")
            return None

    finally:
        # 清理临时音频文件
        if use_temp and os.path.exists(temp_audio):
            try:
                os.remove(temp_audio)
            except:
                pass


def batch_video_to_subtitle(
    video_folder: str,
    output_folder: Optional[str] = None,
    engine: str = "funasr",
    extensions: List[str] = None
) -> List[str]:
    """
    批量处理文件夹中的视频

    Args:
        video_folder: 视频文件夹路径
        output_folder: 输出文件夹（默认与视频同目录）
        engine: ASR 引擎
        extensions: 视频扩展名列表

    Returns:
        成功生成的字幕文件列表
    """
    if extensions is None:
        extensions = ['.mp4', '.mkv', '.avi', '.mov', '.wmv', '.flv', '.webm', '.m4v']

    if not os.path.isdir(video_folder):
        print(f"文件夹不存在: {video_folder}")
        return []

    # 查找视频文件
    video_files = []
    for ext in extensions:
        video_files.extend(Path(video_folder).glob(f"*{ext}"))
        video_files.extend(Path(video_folder).glob(f"*{ext.upper()}"))

    if not video_files:
        print(f"未找到视频文件: {video_folder}")
        return []

    print(f"找到 {len(video_files)} 个视频文件")

    results = []
    for i, video_path in enumerate(video_files, 1):
        print(f"\n{'='*50}")
        print(f"处理 [{i}/{len(video_files)}]: {video_path.name}")
        print('='*50)

        # 确定输出路径
        if output_folder:
            os.makedirs(output_folder, exist_ok=True)
            output_srt = os.path.join(output_folder, f"{video_path.stem}.srt")
        else:
            output_srt = None

        srt_path = video_to_subtitle(
            video_path=str(video_path),
            output_srt_path=output_srt,
            engine=engine
        )

        if srt_path:
            results.append(srt_path)

    print(f"\n\n{'='*50}")
    print(f"批量处理完成: {len(results)}/{len(video_files)} 成功")
    print('='*50)

    return results


# ============ 命令行接口 ============

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="视频转字幕工具 - 从视频提取音频并生成字幕",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单个视频转字幕（使用 FunASR，推荐国内用户）
  python video_to_subtitle.py video.mp4

  # 指定输出路径
  python video_to_subtitle.py video.mp4 -o output.srt

  # 使用 Whisper 引擎
  python video_to_subtitle.py video.mp4 -e faster-whisper -m large-v3

  # 保留提取的音频
  python video_to_subtitle.py video.mp4 --keep-audio

  # 批量处理文件夹
  python video_to_subtitle.py --batch ./videos/
        """
    )

    parser.add_argument('video', nargs='?', help='视频文件路径')
    parser.add_argument('-o', '--output', help='输出字幕文件路径')
    parser.add_argument('-e', '--engine', default='funasr',
                       choices=['funasr', 'whisper', 'faster-whisper'],
                       help='ASR 引擎 (默认: funasr，国内下载快)')
    parser.add_argument('-m', '--model', default='medium',
                       choices=['tiny', 'base', 'small', 'medium', 'large', 'large-v2', 'large-v3'],
                       help='Whisper 模型大小 (仅 whisper 引擎使用)')
    parser.add_argument('--keep-audio', action='store_true',
                       help='保留提取的音频文件')
    parser.add_argument('--audio-output', help='指定音频输出路径')

    # 批量处理
    parser.add_argument('--batch', metavar='FOLDER',
                       help='批量处理文件夹中的所有视频')
    parser.add_argument('--output-folder',
                       help='批量处理时的输出文件夹')

    # 仅提取音频
    parser.add_argument('--extract-only', action='store_true',
                       help='仅提取音频，不生成字幕')

    args = parser.parse_args()

    # 批量处理模式
    if args.batch:
        batch_video_to_subtitle(
            video_folder=args.batch,
            output_folder=args.output_folder,
            engine=args.engine
        )
        return

    # 单文件处理
    if not args.video:
        parser.print_help()
        return

    # 仅提取音频
    if args.extract_only:
        output = args.audio_output or args.output
        if not output:
            base = os.path.splitext(args.video)[0]
            output = f"{base}.wav"
        extract_audio_from_video(args.video, output)
        return

    # 视频转字幕
    video_to_subtitle(
        video_path=args.video,
        output_srt_path=args.output,
        engine=args.engine,
        whisper_model=args.model,
        keep_audio=args.keep_audio,
        audio_output_path=args.audio_output
    )


if __name__ == "__main__":
    main()
