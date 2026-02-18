#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
视频创建阶段模块
负责最终视频合成、特效应用和输出的Pipeline阶段
"""

import os
import glob
import time
import tempfile
from typing import Dict, Any, Optional, List
from pathlib import Path

from pipeline.base import PipelineStage, PipelineContext
from effects_composer import EffectsComposer, SmartComposer
from exceptions import VideoCreationError, FileProcessingError, DependencyError, handle_pipeline_error
from models import VideoCreationParams, FileInfo, ProcessingResult, create_video_params_from_legacy
from logger_config import get_logger

logger = get_logger(__name__)


class VideoCreationStage(PipelineStage):
    """视频创建阶段

    负责：
    1. 收集所有必需的资产（图片、音频、字幕）
    2. 调用视频处理模块进行合成
    3. 应用特效和转场
    4. 生成最终视频文件
    """

    def __init__(self):
        super().__init__(
            name="video_creation",
            description="视频合成和最终输出阶段"
        )

    def validate_input(self, context: PipelineContext) -> bool:
        """验证输入参数"""
        try:
            # 检查必需的资产
            final_audio_file = context.get_asset('final_audio_file')
            if not final_audio_file or not os.path.exists(final_audio_file):
                self.logger.error("缺少最终音频文件")
                return False

            # 检查图片目录
            images_folder = context.project_config.get('images_folder')
            if not images_folder or not os.path.exists(images_folder):
                self.logger.error(f"图片目录不存在: {images_folder}")
                return False

            # 检查输出配置
            output_folder = context.project_config.get('output_folder')
            if not output_folder:
                self.logger.error("缺少output_folder配置")
                return False

            # 确保输出目录存在
            os.makedirs(output_folder, exist_ok=True)

            # 验证图片文件
            image_files = self._get_image_files(images_folder)
            if not image_files:
                self.logger.error(f"图片目录为空: {images_folder}")
                return False

            return True

        except Exception as e:
            self.logger.error(f"输入验证失败: {e}")
            return False

    def process(self, context: PipelineContext) -> PipelineContext:
        """处理视频创建"""
        try:
            # 提取配置和资产
            config = context.project_config.get('config', {})
            final_audio_file = context.get_asset('final_audio_file')
            subtitle_file = context.get_asset('subtitle_file')
            images_folder = context.project_config['images_folder']
            output_folder = context.project_config['output_folder']

            # 生成输出文件路径
            output_file = self._generate_output_path(output_folder, context)

            # 创建视频参数对象
            video_params = self._create_video_params(
                context, final_audio_file, subtitle_file, images_folder, output_file
            )

            # 验证视频参数
            validation_errors = video_params.validate()
            if validation_errors:
                raise VideoCreationError(
                    f"视频参数验证失败: {'; '.join(validation_errors)}",
                    output_path=output_file
                )

            # 执行视频创建
            video_result = self._create_video(video_params, context)

            # 验证输出文件
            video_info = self._validate_video_file(video_result.data)

            # 更新上下文
            context.add_asset('video_file', video_result.data)
            context.add_asset('video_info', video_info)
            context.add_asset('video_params', video_params)

            # 添加处理结果到元数据
            context.metadata['video_creation'] = {
                'video_file': os.path.basename(video_result.data),
                'video_size': video_info.size,
                'video_format': video_info.format,
                'video_duration': video_info.duration,
                'effects_applied': video_result.metadata.get('effects_applied', False),
                'transitions_applied': video_result.metadata.get('transitions_applied', False),
                'processing_time': video_result.metadata.get('processing_time', 0)
            }

            # 记录警告
            for warning in video_result.warnings:
                context.add_warning(f"视频创建: {warning}")

            self.logger.info(f"视频创建完成: {os.path.basename(video_result.data)}")
            self.logger.info(f"视频大小: {video_info.size / (1024*1024):.1f}MB")
            if video_info.duration:
                self.logger.info(f"视频时长: {video_info.duration:.2f}秒")

            return context

        except Exception as e:
            error = handle_pipeline_error(e, self.name)
            self.logger.error(f"视频创建失败: {error}")
            raise error

    def _get_image_files(self, images_folder: str) -> List[str]:
        """获取图片文件列表"""
        try:
            image_extensions = ['.jpg', '.jpeg', '.png', '.webp', '.bmp']
            image_files = []

            for ext in image_extensions:
                pattern = os.path.join(images_folder, f'*{ext}')
                image_files.extend(glob.glob(pattern))
                pattern = os.path.join(images_folder, f'*{ext.upper()}')
                image_files.extend(glob.glob(pattern))

            # 排序以确保一致的处理顺序
            image_files.sort()
            return image_files

        except Exception as e:
            raise FileProcessingError(
                f"获取图片文件失败: {str(e)}",
                file_path=images_folder,
                operation="scan"
            )

    def _generate_output_path(self, output_folder: str, context: PipelineContext) -> str:
        """生成输出文件路径"""
        # 获取项目名称或使用时间戳
        project_name = context.project_config.get('name', 'video')
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        # 清理项目名称中的特殊字符
        safe_project_name = "".join(c for c in project_name if c.isalnum() or c in (' ', '-', '_')).strip()
        if not safe_project_name:
            safe_project_name = "video"

        filename = f"{safe_project_name}_{timestamp}.mp4"
        return os.path.join(output_folder, filename)

    def _create_video_params(
        self,
        context: PipelineContext,
        audio_file: str,
        subtitle_file: Optional[str],
        images_folder: str,
        output_file: str
    ) -> VideoCreationParams:
        """创建视频参数对象"""
        try:
            config = context.project_config.get('config', {})

            # 获取其他可选资产 - 优先从asset获取，否则从project_config或metadata获取
            image_text_mapping = context.get_asset('image_text_mapping')
            if not image_text_mapping:
                # 尝试从项目配置中获取
                image_text_mapping = context.project_config.get('image_text_mapping')
            if not image_text_mapping:
                # 尝试从 metadata 中获取
                image_text_mapping = context.metadata.get('image_text_mapping')
            if image_text_mapping:
                self.logger.info(f"加载图片映射: {len(image_text_mapping)} 条")
            effect_config = context.get_asset('effect_config')
            # 若上游未注入特效配置，则根据config构建一个轻量回退，便于直接在Pipeline使用
            if not effect_config:
                style = config.get('effect_style')
                if not style:
                    # 根据领域给出合理默认
                    domain = context.project_config.get('domain', 'tech')
                    style = 'book_review_gentle' if domain == 'book_review' else 'viral'

                intensity = config.get('effect_intensity', 'medium')
                use_trending = config.get('use_trending_effects', True)

                if use_trending:
                    effects_composer = EffectsComposer()
                    smart_composer = SmartComposer(effects_composer)
                    effect_config = {
                        'composer': effects_composer,
                        'smart_composer': smart_composer,
                        'style': style,
                        'domain': context.project_config.get('domain', 'tech'),
                        'intensity': intensity
                    }
                    # 注入供后续阶段/模块使用
                    context.add_asset('effect_config', effect_config)
            chapter_clips = context.get_asset('chapter_clips')
            video_clips = context.get_asset('video_clips')

            # 创建视频参数对象
            video_params = create_video_params_from_legacy(
                config=config,
                images_folder=images_folder,
                audio_file=audio_file,
                output_path=output_file,
                subtitle_file=subtitle_file,
                image_text_mapping=image_text_mapping,
                effect_config=effect_config,
                chapter_clips=chapter_clips,
                video_clips=video_clips,
                # 视频配置
                video_width=config.get('video_width', 1080),
                video_height=config.get('video_height', 1920),
                fps=config.get('fps', 24),
                # 质量配置
                quality_preset=config.get('quality_preset', 'standard'),
                bitrate=config.get('bitrate', '5000k'),
                export_preset=config.get('export_preset', 'medium'),
                # 处理选项
                enable_effects=config.get('enable_effects', True),
                enable_transitions=config.get('enable_transitions', True),
                parallel_processing=config.get('parallel_processing', True)
            )

            return video_params

        except Exception as e:
            raise VideoCreationError(
                f"创建视频参数失败: {str(e)}",
                output_path=output_file
            )

    def _create_video(self, video_params: VideoCreationParams, context: PipelineContext) -> ProcessingResult:
        """执行视频创建"""
        try:
            # 检查视频处理依赖
            try:
                from video_processor import create_video_optimized, create_video_with_ass_subtitles
            except ImportError:
                try:
                    from main import create_video  # 回退到主模块
                    create_video_optimized = create_video
                except ImportError:
                    raise DependencyError(
                        "缺少视频处理模块，请确保video_processor或main模块可用",
                        dependency="video_processor"
                    )

            self.logger.info("开始视频创建...")
            start_time = time.time()

            # 准备参数（兼容原有接口）
            legacy_params = self._prepare_legacy_params(video_params, context)
            config = video_params.config

            # 根据配置/字幕类型决定是否走ASS渲染
            subtitle_file = legacy_params.get('subtitle_file')
            use_karaoke = bool(config.get('use_karaoke_subtitle')) or bool(config.get('skip_moviepy_subtitle'))
            use_ass = False

            if subtitle_file and os.path.exists(subtitle_file):
                subtitle_lower = subtitle_file.lower()
                if subtitle_lower.endswith(('.ass', '.ssa')):
                    use_ass = True

            if use_karaoke:
                use_ass = True
                if subtitle_file and subtitle_file.lower().endswith('.srt'):
                    potential_ass = subtitle_file.replace('.srt', '_highlight.ass')
                    alt_ass = subtitle_file.replace('.srt', '.ass')
                    if os.path.exists(potential_ass):
                        subtitle_file = potential_ass
                    elif os.path.exists(alt_ass):
                        subtitle_file = alt_ass

            if subtitle_file != legacy_params.get('subtitle_file'):
                legacy_params['subtitle_file'] = subtitle_file

            create_video_fn = create_video_with_ass_subtitles if use_ass else create_video_optimized

            # 调用视频创建函数
            result = create_video_fn(**legacy_params)

            processing_time = time.time() - start_time

            # 检查结果 - 兼容字符串返回值和字典返回值
            if isinstance(result, str):
                # 返回的是文件路径字符串
                output_file = result
                if not result or not os.path.exists(result):
                    raise VideoCreationError(
                        f"视频创建失败: 输出文件不存在",
                        output_path=video_params.output_path
                    )
            elif isinstance(result, dict):
                # 返回的是字典
                if not result or not result.get('success', False):
                    error_msg = result.get('error', '未知错误') if result else '视频创建函数返回空结果'
                    raise VideoCreationError(
                        f"视频创建失败: {error_msg}",
                        output_path=video_params.output_path
                    )
                output_file = result.get('output_file', video_params.output_path)
            else:
                raise VideoCreationError(
                    f"视频创建失败: 返回值类型不正确",
                    output_path=video_params.output_path
                )

            # 验证输出文件
            if not os.path.exists(output_file):
                raise VideoCreationError(
                    "视频创建失败：输出文件未生成",
                    output_path=output_file
                )

            file_size = os.path.getsize(output_file)
            if file_size < 1024:  # 小于1KB可能有问题
                raise VideoCreationError(
                    f"视频文件过小: {file_size} bytes",
                    output_path=output_file
                )

            # 收集警告
            warnings = []
            if isinstance(result, dict) and result.get('warnings'):
                warnings.extend(result['warnings'])

            if processing_time > 300:  # 5分钟
                warnings.append(f"视频处理耗时较长: {processing_time:.1f}秒")

            self.logger.info(f"视频创建成功，耗时: {processing_time:.2f}秒")

            return ProcessingResult(
                success=True,
                data=output_file,
                warnings=warnings,
                metadata={
                    'processing_time': processing_time,
                    'file_size': file_size,
                    'effects_applied': result.get('effects_applied', False) if isinstance(result, dict) else False,
                    'transitions_applied': result.get('transitions_applied', False) if isinstance(result, dict) else False,
                    'original_result': result
                }
            )

        except Exception as e:
            if isinstance(e, (VideoCreationError, DependencyError)):
                raise
            raise VideoCreationError(
                f"视频创建过程失败: {str(e)}",
                output_path=video_params.output_path
            )

    def _prepare_legacy_params(self, video_params: VideoCreationParams, context: PipelineContext) -> Dict[str, Any]:
        """准备传统接口参数"""
        return {
            'config': video_params.config,
            'images_folder': video_params.images_folder,
            'audio_file': video_params.audio_file,
            'output_file': video_params.output_path,
            'subtitle_file': video_params.subtitle_file,
            'image_text_mapping': video_params.image_text_mapping,
            'effect_config': video_params.effect_config,
            'chapter_clips': video_params.chapter_clips,
            'video_clips': video_params.video_clips
        }

    def _validate_video_file(self, video_file: str) -> FileInfo:
        """验证视频文件并获取信息"""
        try:
            if not os.path.exists(video_file):
                raise VideoCreationError(
                    f"视频文件不存在: {video_file}",
                    output_path=video_file
                )

            # 获取文件基本信息
            file_size = os.path.getsize(video_file)
            file_format = Path(video_file).suffix.lstrip('.')

            # 获取视频时长
            duration = None
            try:
                from utils import get_video_duration
                duration = get_video_duration(video_file)
            except Exception as e:
                self.logger.warning(f"获取视频时长失败: {e}")
                # 尝试从音频时长推断
                try:
                    from utils import get_audio_duration
                    # 假设视频时长与音频时长相近
                    duration = get_audio_duration(video_file)
                except Exception:
                    pass

            # 验证视频时长
            if duration is not None and duration <= 0:
                raise VideoCreationError(
                    f"视频文件时长无效: {duration}秒",
                    output_path=video_file
                )

            # 创建文件信息
            video_info = FileInfo(
                path=video_file,
                size=file_size,
                format=file_format,
                duration=duration,
                metadata={
                    'validation_passed': True,
                    'validation_time': time.time(),
                    'is_final_video': True
                }
            )

            self.logger.debug(f"视频文件验证成功: {os.path.basename(video_file)}")
            if duration:
                self.logger.debug(f"视频时长: {duration:.2f}秒")

            return video_info

        except Exception as e:
            if isinstance(e, VideoCreationError):
                raise
            raise VideoCreationError(
                f"视频文件验证失败: {str(e)}",
                output_path=video_file
            )

    def cleanup(self, context: PipelineContext) -> None:
        """清理临时资源"""
        try:
            # 视频创建可能会产生临时文件
            # 最终的视频文件应该保留
            # 可以在这里清理中间步骤产生的临时文件

            # 清理可能的临时目录
            temp_dirs = [
                context.get_asset('temp_effects_dir'),
                context.get_asset('temp_transitions_dir'),
                context.get_asset('temp_render_dir')
            ]

            for temp_dir in temp_dirs:
                if temp_dir and os.path.exists(temp_dir):
                    try:
                        import shutil
                        shutil.rmtree(temp_dir)
                        self.logger.debug(f"清理临时目录: {temp_dir}")
                    except Exception as e:
                        self.logger.warning(f"清理临时目录失败 {temp_dir}: {e}")

        except Exception as e:
            self.logger.warning(f"视频阶段清理失败: {e}")


# 便利函数
def create_video_stage() -> VideoCreationStage:
    """创建视频创建阶段实例"""
    return VideoCreationStage()
