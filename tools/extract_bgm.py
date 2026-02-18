#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
视频BGM提取工具 - 使用 Demucs 深度学习模型分离音源

功能:
  - 从视频中提取音频
  - 使用 Demucs 模型将音频分离为人声和伴奏
  - 输出纯BGM（去除人声后的背景音乐）

使用示例:
    # 基础用法 - 提取视频BGM
    python extract_bgm.py input.mp4

    # 指定输出路径
    python extract_bgm.py input.mp4 -o bgm.mp3

    # 同时输出人声
    python extract_bgm.py input.mp4 --vocals

    # 四轨分离（人声/鼓/贝斯/其他）
    python extract_bgm.py input.mp4 --stems 4

    # 从音频文件直接分离
    python extract_bgm.py audio.mp3

依赖安装:
    pip install demucs
"""

import os
import sys
import argparse
import subprocess
import tempfile
import shutil
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from logger_config import get_logger
logger = get_logger(__name__)

# 支持的媒体格式
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mkv', '.mov', '.flv', '.wmv', '.webm', '.m4v', '.ts'}
AUDIO_EXTENSIONS = {'.mp3', '.wav', '.flac', '.aac', '.ogg', '.m4a', '.wma', '.opus'}

# Demucs 模型选择
DEMUCS_MODELS = {
    'htdemucs': '默认模型，速度和质量平衡（推荐）',
    'htdemucs_ft': '微调版，质量更高但更慢',
    'mdx_extra': 'MDX架构，适合流行音乐',
    'mdx_extra_q': 'MDX量化版，速度更快',
}


def check_dependencies():
    """检查必要依赖"""
    missing = []

    # 检查 demucs
    try:
        import demucs
        logger.debug(f"demucs 已安装")
    except ImportError:
        missing.append('demucs')

    # 检查 torch
    try:
        import torch
        gpu_available = torch.cuda.is_available()
        logger.debug(f"torch 已安装, GPU: {'可用' if gpu_available else '不可用'}")
    except ImportError:
        missing.append('torch')

    # 检查 ffmpeg
    try:
        result = subprocess.run(
            ['ffmpeg', '-version'],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            logger.debug("ffmpeg 已安装")
        else:
            missing.append('ffmpeg')
    except (FileNotFoundError, subprocess.TimeoutExpired):
        missing.append('ffmpeg')

    return missing


def extract_audio_from_video(video_path: str, output_audio: str) -> bool:
    """从视频中提取音频轨道"""
    try:
        logger.info(f"正在从视频中提取音频: {os.path.basename(video_path)}")

        cmd = [
            'ffmpeg', '-y',
            '-i', video_path,
            '-vn',              # 不要视频
            '-acodec', 'pcm_s16le',  # WAV 格式，无损
            '-ar', '44100',     # 44.1kHz 采样率
            '-ac', '2',         # 立体声
            output_audio
        ]

        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300
        )

        if result.returncode != 0:
            logger.error(f"ffmpeg 提取音频失败: {result.stderr[:500]}")
            return False

        if os.path.exists(output_audio) and os.path.getsize(output_audio) > 0:
            size_mb = os.path.getsize(output_audio) / 1024 / 1024
            logger.info(f"音频提取成功: {size_mb:.1f} MB")
            return True

        logger.error("提取的音频文件为空")
        return False

    except subprocess.TimeoutExpired:
        logger.error("ffmpeg 提取音频超时")
        return False
    except Exception as e:
        logger.error(f"提取音频失败: {e}")
        return False


def separate_with_demucs(audio_path: str, output_dir: str,
                         model: str = 'htdemucs',
                         stems: int = 2,
                         device: str = None) -> dict:
    """使用 Demucs 分离音源

    Args:
        audio_path: 输入音频路径
        output_dir: 输出目录
        model: Demucs 模型名称
        stems: 分离轨道数 (2=人声+伴奏, 4=人声+鼓+贝斯+其他)
        device: 计算设备 (cuda/cpu/None=自动)

    Returns:
        dict: 分离后的音频文件路径 {'vocals': path, 'no_vocals': path, ...}
    """
    try:
        import torch

        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'

        logger.info(f"开始音源分离...")
        logger.info(f"  模型: {model}")
        logger.info(f"  轨道: {stems}")
        logger.info(f"  设备: {device}")

        # 选择模型
        if stems == 2:
            actual_model = model
        else:
            actual_model = model

        # 构建 demucs 命令
        cmd = [
            sys.executable, '-m', 'demucs',
            '--out', output_dir,
            '--name', actual_model,
            '-d', device,
        ]

        if stems == 2:
            cmd.append('--two-stems=vocals')

        cmd.append(audio_path)

        logger.info(f"执行: {' '.join(cmd)}")

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1800,  # 30分钟超时
        )

        if result.returncode != 0:
            logger.error(f"Demucs 分离失败: {result.stderr[:1000]}")
            return {}

        # 查找输出文件
        audio_name = Path(audio_path).stem
        model_output_dir = os.path.join(output_dir, actual_model, audio_name)

        if not os.path.exists(model_output_dir):
            logger.error(f"输出目录不存在: {model_output_dir}")
            # 尝试查找实际输出位置
            for root, dirs, files in os.walk(output_dir):
                if files:
                    model_output_dir = root
                    logger.info(f"找到实际输出目录: {model_output_dir}")
                    break

        results = {}
        for f in os.listdir(model_output_dir):
            filepath = os.path.join(model_output_dir, f)
            if os.path.isfile(filepath):
                stem_name = Path(f).stem
                results[stem_name] = filepath
                size_mb = os.path.getsize(filepath) / 1024 / 1024
                logger.info(f"  {stem_name}: {f} ({size_mb:.1f} MB)")

        return results

    except subprocess.TimeoutExpired:
        logger.error("Demucs 处理超时（超过30分钟）")
        return {}
    except Exception as e:
        logger.error(f"音源分离失败: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        return {}


def convert_audio(input_path: str, output_path: str,
                  format: str = 'mp3', bitrate: str = '320k') -> bool:
    """转换音频格式"""
    try:
        ext = Path(output_path).suffix.lower()

        if ext == '.wav':
            codec = 'pcm_s16le'
            cmd = ['ffmpeg', '-y', '-i', input_path, '-acodec', codec, output_path]
        elif ext == '.flac':
            codec = 'flac'
            cmd = ['ffmpeg', '-y', '-i', input_path, '-acodec', codec, output_path]
        else:
            codec = 'libmp3lame'
            cmd = [
                'ffmpeg', '-y', '-i', input_path,
                '-acodec', codec, '-b:a', bitrate,
                output_path
            ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)

        if result.returncode == 0 and os.path.exists(output_path):
            return True

        logger.error(f"音频转换失败: {result.stderr[:300]}")
        return False

    except Exception as e:
        logger.error(f"音频转换失败: {e}")
        return False


def get_audio_duration(filepath: str) -> float:
    """获取音频时长（秒）"""
    try:
        cmd = [
            'ffprobe', '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            filepath
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            return float(result.stdout.strip())
    except Exception:
        pass
    return 0.0


def main():
    parser = argparse.ArgumentParser(
        description='视频BGM提取工具 - 使用 Demucs 深度学习模型分离音源',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s video.mp4                          # 提取BGM，输出为 video_bgm.mp3
  %(prog)s video.mp4 -o my_bgm.mp3           # 指定输出文件名
  %(prog)s video.mp4 --vocals                 # 同时输出人声轨道
  %(prog)s video.mp4 --stems 4               # 四轨分离（人声/鼓/贝斯/其他）
  %(prog)s audio.mp3                          # 直接从音频文件分离
  %(prog)s video.mp4 --model htdemucs_ft      # 使用高质量模型
  %(prog)s video.mp4 --format wav             # 输出WAV无损格式
  %(prog)s --list-models                      # 列出可用模型

注意:
  首次运行会自动下载模型（约300MB），请确保网络畅通。
  有 NVIDIA GPU 时会自动使用 GPU 加速。
        """
    )

    parser.add_argument(
        'input_file',
        nargs='?',
        help='输入视频或音频文件路径'
    )

    parser.add_argument(
        '-o', '--output',
        help='输出BGM文件路径 (默认: 输入文件名_bgm.mp3)'
    )

    parser.add_argument(
        '--vocals',
        action='store_true',
        help='同时输出人声轨道'
    )

    parser.add_argument(
        '--stems',
        type=int,
        choices=[2, 4],
        default=2,
        help='分离轨道数: 2=人声+伴奏(默认), 4=人声+鼓+贝斯+其他'
    )

    parser.add_argument(
        '--model',
        default='htdemucs',
        choices=list(DEMUCS_MODELS.keys()),
        help='Demucs模型 (默认: htdemucs)'
    )

    parser.add_argument(
        '--device',
        choices=['cuda', 'cpu'],
        default=None,
        help='计算设备 (默认: 自动检测)'
    )

    parser.add_argument(
        '--format',
        default='mp3',
        choices=['mp3', 'wav', 'flac'],
        help='输出音频格式 (默认: mp3)'
    )

    parser.add_argument(
        '--bitrate',
        default='320k',
        help='MP3输出比特率 (默认: 320k)'
    )

    parser.add_argument(
        '--list-models',
        action='store_true',
        help='列出可用的Demucs模型'
    )

    args = parser.parse_args()

    # 列出模型
    if args.list_models:
        print("\n" + "="*60)
        print("可用的 Demucs 模型:")
        print("="*60)
        for name, desc in DEMUCS_MODELS.items():
            print(f"  {name:<20} - {desc}")
        print("\n" + "="*60)
        print("使用方法: --model <模型名>")
        print("="*60 + "\n")
        return

    # 检查输入文件
    if not args.input_file:
        parser.print_help()
        print("\n错误: 请指定输入文件")
        sys.exit(1)

    if not os.path.exists(args.input_file):
        logger.error(f"输入文件不存在: {args.input_file}")
        sys.exit(1)

    # 检查依赖
    missing = check_dependencies()
    if missing:
        logger.error("缺少必要依赖:")
        for dep in missing:
            if dep == 'demucs':
                logger.error(f"  - {dep}: pip install demucs")
            elif dep == 'torch':
                logger.error(f"  - {dep}: pip install torch")
            elif dep == 'ffmpeg':
                logger.error(f"  - {dep}: 请安装 ffmpeg 并添加到 PATH")
        sys.exit(1)

    # 判断输入类型
    input_path = Path(args.input_file)
    input_ext = input_path.suffix.lower()
    is_video = input_ext in VIDEO_EXTENSIONS
    is_audio = input_ext in AUDIO_EXTENSIONS

    if not is_video and not is_audio:
        logger.warning(f"未知的文件格式: {input_ext}，将尝试作为音频处理")
        is_audio = True

    # 创建临时工作目录
    work_dir = tempfile.mkdtemp(prefix='bgm_extract_')
    logger.debug(f"工作目录: {work_dir}")

    try:
        # 步骤1: 提取/准备音频
        if is_video:
            audio_for_separation = os.path.join(work_dir, 'extracted_audio.wav')
            if not extract_audio_from_video(args.input_file, audio_for_separation):
                logger.error("从视频提取音频失败")
                sys.exit(1)
        else:
            audio_for_separation = args.input_file

        # 获取音频时长
        duration = get_audio_duration(audio_for_separation)
        if duration > 0:
            minutes = int(duration // 60)
            seconds = int(duration % 60)
            logger.info(f"音频时长: {minutes}分{seconds}秒")

        # 步骤2: Demucs 音源分离
        separation_output = os.path.join(work_dir, 'separated')
        separated = separate_with_demucs(
            audio_path=audio_for_separation,
            output_dir=separation_output,
            model=args.model,
            stems=args.stems,
            device=args.device,
        )

        if not separated:
            logger.error("音源分离失败")
            sys.exit(1)

        # 步骤3: 输出结果
        output_ext = f'.{args.format}'
        input_stem = input_path.stem

        # 确定BGM轨道（非人声部分）
        bgm_key = 'no_vocals' if 'no_vocals' in separated else 'other'
        if bgm_key not in separated:
            # 四轨模式下，合并非人声轨道
            non_vocal_keys = [k for k in separated if k != 'vocals']
            if non_vocal_keys:
                bgm_key = non_vocal_keys[0]
            else:
                logger.error("未找到BGM轨道")
                sys.exit(1)

        # 输出BGM
        if args.output:
            bgm_output = args.output
        else:
            bgm_output = str(input_path.parent / f"{input_stem}_bgm{output_ext}")

        bgm_source = separated[bgm_key]

        if Path(bgm_source).suffix.lower() == output_ext:
            shutil.copy2(bgm_source, bgm_output)
        else:
            if not convert_audio(bgm_source, bgm_output,
                                 format=args.format, bitrate=args.bitrate):
                # 回退: 直接复制原始分离文件
                shutil.copy2(bgm_source, bgm_output)

        logger.info(f"BGM 输出: {bgm_output}")

        # 输出人声（如果指定）
        vocals_output = None
        if args.vocals and 'vocals' in separated:
            vocals_output = str(input_path.parent / f"{input_stem}_vocals{output_ext}")
            vocals_source = separated['vocals']

            if Path(vocals_source).suffix.lower() == output_ext:
                shutil.copy2(vocals_source, vocals_output)
            else:
                if not convert_audio(vocals_source, vocals_output,
                                     format=args.format, bitrate=args.bitrate):
                    shutil.copy2(vocals_source, vocals_output)

            logger.info(f"人声输出: {vocals_output}")

        # 四轨模式输出所有轨道
        if args.stems == 4:
            for stem_name, stem_path in separated.items():
                if stem_name in ('vocals', bgm_key):
                    continue  # 已经输出了
                stem_output = str(
                    input_path.parent / f"{input_stem}_{stem_name}{output_ext}"
                )
                if Path(stem_path).suffix.lower() == output_ext:
                    shutil.copy2(stem_path, stem_output)
                else:
                    convert_audio(stem_path, stem_output,
                                  format=args.format, bitrate=args.bitrate)
                logger.info(f"{stem_name} 输出: {stem_output}")

        # 打印结果摘要
        print("\n" + "="*60)
        print("BGM 提取完成!")
        print("="*60)
        print(f"输入文件:  {args.input_file}")
        if duration > 0:
            print(f"音频时长:  {minutes}分{seconds}秒")
        print(f"使用模型:  {args.model}")
        print(f"BGM文件:   {bgm_output}")
        bgm_size = os.path.getsize(bgm_output) / 1024 / 1024
        print(f"文件大小:  {bgm_size:.1f} MB")

        if vocals_output and os.path.exists(vocals_output):
            vocals_size = os.path.getsize(vocals_output) / 1024 / 1024
            print(f"人声文件:  {vocals_output} ({vocals_size:.1f} MB)")

        if args.stems == 4:
            print(f"分离模式:  四轨 (vocals/drums/bass/other)")

        print("="*60)

    finally:
        # 清理临时目录
        try:
            shutil.rmtree(work_dir, ignore_errors=True)
            logger.debug("已清理临时目录")
        except Exception:
            pass


if __name__ == '__main__':
    main()
