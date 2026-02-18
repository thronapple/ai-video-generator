#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Pipeline主入口模块
提供新的基于Pipeline的视频生成接口，替代原有的monolithic main函数
"""

import os
import time
from typing import Dict, Any, Optional, Callable, Union
from pathlib import Path

from pipeline import create_standard_pipeline, create_custom_pipeline, PipelineContext
from models import create_project_config_from_dict, ProjectConfig
from exceptions import VideoProcessingError, ConfigurationError, handle_pipeline_error
from logger_config import get_logger

logger = get_logger(__name__)


def create_video_with_pipeline(
    project_config: Union[Dict[str, Any], ProjectConfig],
    progress_callback: Optional[Callable[[str, int, str], None]] = None
) -> Dict[str, Any]:
    """使用Pipeline架构创建视频

    这是新的视频生成主函数，替代原有的monolithic main函数

    Args:
        project_config: 项目配置字典或ProjectConfig对象
        progress_callback: 进度回调函数，接收(stage, progress, message)

    Returns:
        包含成功状态、输出文件路径、执行时间等信息的字典

    Raises:
        VideoProcessingError: 视频处理失败时抛出
    """
    try:
        # 标准化项目配置
        if isinstance(project_config, dict):
            config = create_project_config_from_dict(project_config)
        elif isinstance(project_config, ProjectConfig):
            config = project_config
        else:
            raise ConfigurationError(
                f"不支持的项目配置类型: {type(project_config)}"
            )

        logger.info(f"开始Pipeline视频生成: {config.name}")
        logger.info(f"项目ID: {config.project_id}")
        logger.info(f"内容域: {config.domain}")

        # 确保目录存在
        config.ensure_directories()

        # 创建标准Pipeline
        pipeline = create_standard_pipeline()

        # 转换为Pipeline兼容的配置格式
        pipeline_config = config.to_legacy_format()

        # 执行Pipeline
        result = pipeline.execute(pipeline_config, progress_callback)

        if result['success']:
            # 提取关键信息
            context = result['context']
            video_file = context.get_asset('video_file')
            video_info = context.get_asset('video_info')

            success_result = {
                'success': True,
                'output_file': video_file,
                'video_info': {
                    'path': video_file,
                    'size': video_info.size if video_info else 0,
                    'duration': video_info.duration if video_info else 0,
                    'format': video_info.format if video_info else 'unknown'
                },
                'execution_time': result['total_time'],
                'stage_timings': result['stage_timings'],
                'warnings': result['warnings'],
                'metadata': context.metadata,
                'pipeline_info': pipeline.get_pipeline_info()
            }

            logger.info(f"视频生成成功: {os.path.basename(video_file)}")
            logger.info(f"总耗时: {result['total_time']:.2f}秒")

            return success_result

        else:
            # 处理失败情况
            error_result = {
                'success': False,
                'error': result['error'],
                'errors': result.get('errors', []),
                'warnings': result.get('warnings', []),
                'partial_assets': result.get('partial_assets', {}),
                'pipeline_info': pipeline.get_pipeline_info()
            }

            logger.error(f"视频生成失败: {result['error']}")
            return error_result

    except Exception as e:
        error = handle_pipeline_error(e, "pipeline_main")
        logger.error(f"Pipeline执行失败: {error}")

        return {
            'success': False,
            'error': str(error),
            'error_type': error.__class__.__name__,
            'error_context': error.get_error_context() if hasattr(error, 'get_error_context') else {},
            'recovery_suggestions': error.recovery_suggestions if hasattr(error, 'recovery_suggestions') else []
        }


def create_video_legacy_compatible(
    config: Dict[str, Any],
    images_folder: str,
    audio_file: str,
    output_path: str,
    subtitle_file: Optional[str] = None,
    progress_callback: Optional[Callable] = None,
    **kwargs
) -> Dict[str, Any]:
    """Legacy兼容接口

    保持与原有main函数相同的接口，便于逐步迁移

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
        # 构造项目配置
        project_config = {
            'project_id': kwargs.get('project_id', 'legacy_project'),
            'name': kwargs.get('name', 'Legacy Video Project'),
            'domain': kwargs.get('domain', 'tech'),
            'project_dir': kwargs.get('project_dir', os.path.dirname(output_path)),
            'images_folder': images_folder,
            'audio_folder': os.path.dirname(audio_file),
            'text_folder': kwargs.get('text_folder', os.path.dirname(audio_file)),
            'subtitles_folder': kwargs.get('subtitles_folder', os.path.dirname(output_path)),
            'output_folder': os.path.dirname(output_path),
            'config': config
        }

        # 调用新的Pipeline接口
        result = create_video_with_pipeline(project_config, progress_callback)

        # 转换结果格式以保持兼容性
        if result['success']:
            return {
                'success': True,
                'output_file': result['output_file'],
                'processing_time': result['execution_time'],
                'warnings': result['warnings'],
                'metadata': result['metadata']
            }
        else:
            return {
                'success': False,
                'error': result['error'],
                'errors': result.get('errors', []),
                'warnings': result.get('warnings', [])
            }

    except Exception as e:
        error = handle_pipeline_error(e, "legacy_compatible")
        logger.error(f"Legacy兼容接口失败: {error}")

        return {
            'success': False,
            'error': str(error),
            'error_type': error.__class__.__name__
        }


def validate_project_config(project_config: Union[Dict, ProjectConfig]) -> Dict[str, Any]:
    """验证项目配置

    Args:
        project_config: 项目配置

    Returns:
        验证结果字典，包含是否通过和错误列表
    """
    try:
        if isinstance(project_config, dict):
            config = create_project_config_from_dict(project_config)
        else:
            config = project_config

        # 检查必需目录
        paths = config.get_absolute_paths()
        errors = []
        warnings = []

        # 检查文本目录
        if not os.path.exists(paths['text_folder']):
            errors.append(f"文本目录不存在: {paths['text_folder']}")

        # 检查图片目录
        if not os.path.exists(paths['images_folder']):
            errors.append(f"图片目录不存在: {paths['images_folder']}")
        else:
            # 检查图片文件
            image_extensions = ['.jpg', '.jpeg', '.png', '.webp', '.bmp']
            image_files = []
            for ext in image_extensions:
                image_files.extend(Path(paths['images_folder']).glob(f'*{ext}'))
                image_files.extend(Path(paths['images_folder']).glob(f'*{ext.upper()}'))

            if not image_files:
                errors.append(f"图片目录为空: {paths['images_folder']}")

        # 检查音频配置
        audio_params = config.audio_params
        if audio_params.use_edge_tts:
            # 检查TTS配置
            if not audio_params.tts_voice:
                warnings.append("TTS语音未配置，将使用默认语音")

        # 检查BGM配置
        bgm_params = config.bgm_params
        if bgm_params.use_bgm:
            bgm_folder = paths.get('bgm_folder')
            if bgm_folder and os.path.exists(bgm_folder):
                # 检查BGM文件
                bgm_extensions = ['.mp3', '.wav', '.m4a', '.aac', '.ogg']
                bgm_files = []
                for ext in bgm_extensions:
                    bgm_files.extend(Path(bgm_folder).glob(f'*{ext}'))

                if not bgm_files:
                    warnings.append(f"BGM目录为空: {bgm_folder}")

        return {
            'valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings,
            'config_summary': {
                'project_id': config.project_id,
                'name': config.name,
                'domain': config.domain,
                'use_edge_tts': config.audio_params.use_edge_tts,
                'use_bgm': config.bgm_params.use_bgm,
                'paths': paths
            }
        }

    except Exception as e:
        return {
            'valid': False,
            'errors': [f"配置验证失败: {str(e)}"],
            'warnings': [],
            'config_summary': {}
        }


# 便利函数用于快速测试
def quick_test_pipeline():
    """快速测试Pipeline功能"""
    try:
        from pipeline import create_standard_pipeline

        # 创建测试Pipeline
        pipeline = create_standard_pipeline()

        # 获取Pipeline信息
        info = pipeline.get_pipeline_info()

        print("=== Pipeline测试 ===")
        print(f"Pipeline名称: {info['name']}")
        print(f"阶段数量: {info['total_stages']}")
        print("阶段列表:")
        for stage in info['stages']:
            print(f"  - {stage['name']}: {stage['description']}")

        print("✅ Pipeline架构测试通过")
        return True

    except Exception as e:
        print(f"❌ Pipeline测试失败: {e}")
        return False


if __name__ == "__main__":
    # 运行快速测试
    quick_test_pipeline()