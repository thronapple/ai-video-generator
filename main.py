#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
书评短视频自动化生成工具 - Pipeline架构版本

新的main.py使用重构后的Pipeline架构，提供更好的模块化、错误处理和可维护性。
原有的main.py已备份为main_legacy_backup.py
"""

import os
import sys
import json
import time
import traceback
from typing import Dict, Any, Optional, Callable

# 导入新的Pipeline架构
from pipeline_main import create_video_with_pipeline, create_video_legacy_compatible, validate_project_config
from models import create_project_config_from_dict, ProjectConfig
from exceptions import VideoProcessingError, ConfigurationError
from logger_config import get_logger

# 保持向后兼容的导入
from config import load_config
from utils import check_and_install_package, check_ffmpeg

logger = get_logger(__name__)


def generate_video_from_project(project_config: Dict[str, Any], progress_callback: Optional[Callable] = None) -> Dict[str, Any]:
    """
    从项目配置生成视频的核心函数 - Pipeline版本

    这是新的主入口函数，使用Pipeline架构替代原有的monolithic实现

    Args:
        project_config: 项目配置字典
        progress_callback: 进度回调函数 callback(stage, progress, message)

    Returns:
        包含成功状态和结果信息的字典
    """
    try:
        logger.info("=== 开始视频生成 (Pipeline架构) ===")

        # 验证项目配置
        validation_result = validate_project_config(project_config)
        if not validation_result['valid']:
            error_msg = f"项目配置验证失败: {'; '.join(validation_result['errors'])}"
            logger.error(error_msg)
            return {
                'success': False,
                'error': error_msg,
                'validation_errors': validation_result['errors'],
                'validation_warnings': validation_result['warnings']
            }

        # 记录配置摘要
        config_summary = validation_result['config_summary']
        logger.info(f"项目: {config_summary.get('name', 'Unknown')}")
        logger.info(f"域类型: {config_summary.get('domain', 'Unknown')}")
        logger.info(f"TTS: {'启用' if config_summary.get('use_edge_tts') else '禁用'}")
        logger.info(f"BGM: {'启用' if config_summary.get('use_bgm') else '禁用'}")

        # 处理警告
        for warning in validation_result['warnings']:
            logger.warning(warning)

        if progress_callback:
            progress_callback('validation', 5, '配置验证完成')

        # 使用Pipeline架构生成视频
        result = create_video_with_pipeline(project_config, progress_callback)

        if result['success']:
            logger.info("=== 视频生成成功 ===")
            logger.info(f"输出文件: {result['output_file']}")
            logger.info(f"总耗时: {result['execution_time']:.2f}秒")

            # 记录阶段时间
            for stage, timing in result['stage_timings'].items():
                logger.info(f"  {stage}: {timing:.2f}秒")

            # 处理警告
            for warning in result['warnings']:
                logger.warning(f"Pipeline警告: {warning}")

            return {
                'success': True,
                'output_file': result['output_file'],
                'video_info': result['video_info'],
                'execution_time': result['execution_time'],
                'stage_timings': result['stage_timings'],
                'warnings': result['warnings'],
                'metadata': result['metadata']
            }
        else:
            logger.error("=== 视频生成失败 ===")
            logger.error(f"错误: {result['error']}")

            # 记录详细错误信息
            if 'errors' in result:
                for error in result['errors']:
                    logger.error(f"详细错误: {error}")

            return {
                'success': False,
                'error': result['error'],
                'errors': result.get('errors', []),
                'warnings': result.get('warnings', []),
                'error_type': result.get('error_type'),
                'recovery_suggestions': result.get('recovery_suggestions', [])
            }

    except Exception as e:
        error_msg = f"视频生成过程发生未预期错误: {str(e)}"
        logger.error(error_msg)
        logger.debug(f"详细错误信息: {traceback.format_exc()}")

        return {
            'success': False,
            'error': error_msg,
            'error_type': type(e).__name__,
            'traceback': traceback.format_exc()
        }


def create_video(
    config: Dict[str, Any],
    images_folder: str,
    audio_file: str,
    output_path: str,
    subtitle_file: Optional[str] = None,
    progress_callback: Optional[Callable] = None,
    **kwargs
) -> Dict[str, Any]:
    """
    Legacy兼容接口 - 保持与原有main函数相同的签名

    这个函数保持向后兼容性，内部使用新的Pipeline架构

    Args:
        config: 视频配置字典
        images_folder: 图片目录路径
        audio_file: 音频文件路径
        output_path: 输出视频路径
        subtitle_file: 字幕文件路径（可选）
        progress_callback: 进度回调函数
        **kwargs: 其他参数

    Returns:
        处理结果字典
    """
    try:
        logger.info("=== Legacy接口调用 ===")
        logger.info(f"图片目录: {images_folder}")
        logger.info(f"音频文件: {audio_file}")
        logger.info(f"输出路径: {output_path}")

        # 使用Legacy兼容函数
        result = create_video_legacy_compatible(
            config=config,
            images_folder=images_folder,
            audio_file=audio_file,
            output_path=output_path,
            subtitle_file=subtitle_file,
            progress_callback=progress_callback,
            **kwargs
        )

        if result['success']:
            logger.info("Legacy接口执行成功")
        else:
            logger.error(f"Legacy接口执行失败: {result['error']}")

        return result

    except Exception as e:
        error_msg = f"Legacy接口执行失败: {str(e)}"
        logger.error(error_msg)
        logger.debug(f"详细错误: {traceback.format_exc()}")

        return {
            'success': False,
            'error': error_msg,
            'error_type': type(e).__name__
        }


# 保持原有的工具函数
def setup_environment():
    """环境检查和设置"""
    try:
        logger.info("检查系统环境...")

        # 检查FFmpeg
        if not check_ffmpeg():
            logger.warning("FFmpeg检查失败，某些功能可能不可用")

        # 检查必需的包
        required_packages = ['moviepy', 'numpy', 'PIL', 'edge-tts']
        for package in required_packages:
            try:
                check_and_install_package(package)
            except Exception as e:
                logger.warning(f"包检查失败 {package}: {e}")

        logger.info("环境检查完成")
        return True

    except Exception as e:
        logger.error(f"环境设置失败: {e}")
        return False


def create_project_config_from_args(
    images_folder: str,
    audio_file: str,
    output_path: str,
    config: Dict[str, Any],
    **kwargs
) -> Dict[str, Any]:
    """从参数创建项目配置"""

    project_config = {
        'project_id': kwargs.get('project_id', f'project_{int(time.time())}'),
        'name': kwargs.get('name', os.path.basename(output_path).split('.')[0]),
        'domain': kwargs.get('domain', 'tech'),
        'project_dir': kwargs.get('project_dir', os.path.dirname(output_path)),
        'images_folder': images_folder,
        'audio_folder': os.path.dirname(audio_file),
        'text_folder': kwargs.get('text_folder', os.path.dirname(audio_file)),
        'subtitles_folder': kwargs.get('subtitles_folder', os.path.dirname(output_path)),
        'output_folder': os.path.dirname(output_path),
        'config': config
    }

    return project_config


def quick_test():
    """快速测试Pipeline功能"""
    try:
        logger.info("=== Pipeline快速测试 ===")

        # 测试Pipeline架构
        from pipeline_main import quick_test_pipeline
        if quick_test_pipeline():
            logger.info("✅ Pipeline架构测试通过")
        else:
            logger.error("❌ Pipeline架构测试失败")
            return False

        # 测试配置验证
        test_config = {
            'project_id': 'test',
            'name': 'Quick Test',
            'domain': 'tech',
            'config': {
                'use_edge_tts': False,
                'use_bgm': False
            }
        }

        validation = validate_project_config(test_config)
        if validation['valid'] or len(validation['errors']) == 0:
            logger.info("✅ 配置验证功能正常")
        else:
            logger.info("⚠️ 配置验证检测到问题（正常，因为缺少目录）")

        logger.info("=== 快速测试完成 ===")
        return True

    except Exception as e:
        logger.error(f"快速测试失败: {e}")
        return False


def main():
    """主函数 - 用于直接执行脚本时的测试"""
    try:
        print("🚀 视频生成工具 - Pipeline架构版本")
        print("=" * 50)

        # 环境检查
        if not setup_environment():
            print("❌ 环境检查失败")
            return False

        # 快速测试
        if not quick_test():
            print("❌ 快速测试失败")
            return False

        print("✅ 所有检查通过！")
        print("")
        print("📘 使用说明:")
        print("1. 通过Web界面: python app.py")
        print("2. 通过API调用: generate_video_from_project(project_config)")
        print("3. Legacy接口: create_video(config, images_folder, audio_file, output_path)")
        print("")
        print("📚 详细文档请参阅 README.md")

        return True

    except Exception as e:
        print(f"❌ 主函数执行失败: {e}")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)