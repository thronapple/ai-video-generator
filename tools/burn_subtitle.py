#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
字幕烧录工具 - 使用 ffmpeg 将 ASS 字幕烧录到视频中
支持卡拉OK高亮效果
"""

import os
import sys
import subprocess
import argparse


def burn_subtitle(
    video_path: str,
    subtitle_path: str,
    output_path: str = None,
    use_hardware: bool = True
) -> str:
    """
    使用 ffmpeg 将字幕烧录到视频中

    Args:
        video_path: 输入视频路径
        subtitle_path: 字幕文件路径 (ASS/SRT)
        output_path: 输出视频路径 (默认: 原文件名_subtitled.mp4)
        use_hardware: 是否使用硬件加速

    Returns:
        输出视频路径
    """
    if not os.path.exists(video_path):
        print(f"错误: 视频文件不存在: {video_path}")
        return None

    if not os.path.exists(subtitle_path):
        print(f"错误: 字幕文件不存在: {subtitle_path}")
        return None

    # 默认输出路径
    if output_path is None:
        base, ext = os.path.splitext(video_path)
        output_path = f"{base}_subtitled{ext}"

    print(f"输入视频: {video_path}")
    print(f"字幕文件: {subtitle_path}")
    print(f"输出视频: {output_path}")

    # 处理 Windows 路径（ffmpeg 需要特殊转义）
    subtitle_path_escaped = subtitle_path.replace('\\', '/').replace(':', '\\:')

    # 构建 ffmpeg 命令
    if use_hardware:
        # 尝试使用 Intel QSV 硬件加速
        cmd = [
            'ffmpeg', '-y',
            '-i', video_path,
            '-vf', f"subtitles='{subtitle_path_escaped}'",
            '-c:v', 'h264_qsv',
            '-c:a', 'copy',
            '-preset', 'fast',
            '-global_quality', '23',
            '-movflags', '+faststart',
            output_path
        ]
    else:
        # 使用软件编码
        cmd = [
            'ffmpeg', '-y',
            '-i', video_path,
            '-vf', f"subtitles='{subtitle_path_escaped}'",
            '-c:v', 'libx264',
            '-c:a', 'copy',
            '-preset', 'medium',
            '-crf', '23',
            '-movflags', '+faststart',
            output_path
        ]

    print(f"\n执行命令: {' '.join(cmd)}")
    print("\n开始烧录字幕...")

    try:
        # 使用 errors='ignore' 避免编码问题
        result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='ignore')

        if result.returncode != 0:
            print(f"硬件加速失败，尝试软件编码...")
            # 回退到软件编码
            cmd = [
                'ffmpeg', '-y',
                '-i', video_path,
                '-vf', f"subtitles='{subtitle_path_escaped}'",
                '-c:v', 'libx264',
                '-c:a', 'copy',
                '-preset', 'medium',
                '-crf', '23',
                '-movflags', '+faststart',
                output_path
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='ignore')

            if result.returncode != 0:
                print(f"错误: {result.stderr}")
                return None

        # 验证输出文件
        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            file_size = os.path.getsize(output_path) / (1024 * 1024)
            print(f"\n✅ 字幕烧录完成: {output_path}")
            print(f"   文件大小: {file_size:.1f} MB")
            return output_path
        else:
            print(f"错误: 输出文件未生成或为空")
            return None

    except FileNotFoundError:
        print("错误: 找不到 ffmpeg，请确保已安装并添加到 PATH")
        return None
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(description="字幕烧录工具 - 将 ASS/SRT 字幕烧录到视频")
    parser.add_argument('video', help='输入视频文件路径')
    parser.add_argument('subtitle', help='字幕文件路径 (ASS/SRT)')
    parser.add_argument('-o', '--output', help='输出视频路径')
    parser.add_argument('--no-hw', action='store_true', help='禁用硬件加速')

    args = parser.parse_args()

    burn_subtitle(
        video_path=args.video,
        subtitle_path=args.subtitle,
        output_path=args.output,
        use_hardware=not args.no_hw
    )


if __name__ == "__main__":
    main()
