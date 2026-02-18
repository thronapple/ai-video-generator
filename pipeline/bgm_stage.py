#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
BGM集成阶段模块
负责背景音乐选择、音量调节和音频混合的Pipeline阶段
"""

import os
import glob
import time
import tempfile
from typing import Dict, Any, Optional, List
from pathlib import Path

from pipeline.base import PipelineStage, PipelineContext
from exceptions import BGMProcessingError, FileProcessingError, DependencyError, handle_pipeline_error
from models import BGMProcessingParams, FileInfo, ProcessingResult
from logger_config import get_logger

logger = get_logger(__name__)


class BGMIntegrationStage(PipelineStage):
    """BGM集成阶段

    负责：
    1. BGM文件选择（自动或手动）
    2. 音量调节和淡入淡出
    3. 音频混合和时长匹配
    4. 生成最终音频文件
    """

    def __init__(self):
        super().__init__(
            name="bgm_integration",
            description="BGM集成和音频混合阶段"
        )

    def validate_input(self, context: PipelineContext) -> bool:
        """验证输入参数"""
        try:
            # 检查必需的资产
            audio_file = context.get_asset('audio_file')
            if not audio_file or not os.path.exists(audio_file):
                self.logger.error("缺少有效的音频文件")
                return False

            audio_duration = context.get_asset('audio_duration')
            if not audio_duration or audio_duration <= 0:
                self.logger.error("缺少有效的音频时长信息")
                return False

            # 检查BGM相关配置
            bgm_params = self._extract_bgm_params(context.project_config.get('config', {}))

            # 如果启用BGM，检查BGM目录或文件
            if bgm_params.use_bgm:
                bgm_folder = context.project_config.get('bgm_folder')
                if not bgm_folder:
                    # 使用默认BGM目录
                    project_dir = context.project_config.get('project_dir', '.')
                    bgm_folder = os.path.join(project_dir, 'bgm')
                    context.project_config['bgm_folder'] = bgm_folder

                os.makedirs(bgm_folder, exist_ok=True)

            return True

        except Exception as e:
            self.logger.error(f"输入验证失败: {e}")
            return False

    def process(self, context: PipelineContext) -> PipelineContext:
        """处理BGM集成"""
        try:
            # 提取配置和资产
            config = context.project_config.get('config', {})
            audio_file = context.get_asset('audio_file')
            audio_duration = context.get_asset('audio_duration')

            # 创建BGM处理参数
            bgm_params = self._extract_bgm_params(config)

            # 处理BGM（如果启用）
            if bgm_params.use_bgm:
                bgm_result = self._integrate_bgm(
                    bgm_params,
                    audio_file,
                    audio_duration,
                    context
                )

                # 更新音频文件和信息
                context.add_asset('audio_file', bgm_result.data)
                context.add_asset('final_audio_file', bgm_result.data)

                # 验证最终音频文件
                final_audio_info = self._validate_audio_file(bgm_result.data)
                context.add_asset('final_audio_info', final_audio_info)

                # 添加处理结果到元数据
                context.metadata['bgm_processing'] = {
                    'bgm_enabled': True,
                    'bgm_file': bgm_result.metadata.get('bgm_file', 'auto_selected'),
                    'final_audio_file': os.path.basename(bgm_result.data),
                    'bgm_volume': bgm_params.bgm_volume,
                    'original_volume': bgm_params.original_volume,
                    'processing_method': bgm_result.metadata.get('method', 'unknown')
                }

                # 记录警告
                for warning in bgm_result.warnings:
                    context.add_warning(f"BGM处理: {warning}")

                self.logger.info(f"BGM集成完成: {os.path.basename(bgm_result.data)}")

            else:
                # BGM未启用，使用原始音频
                context.add_asset('final_audio_file', audio_file)
                context.add_asset('final_audio_info', context.get_asset('audio_info'))

                context.metadata['bgm_processing'] = {
                    'bgm_enabled': False,
                    'final_audio_file': os.path.basename(audio_file),
                    'processing_method': 'passthrough'
                }

                self.logger.info("BGM未启用，使用原始音频")

            # 保存BGM参数
            context.add_asset('bgm_params', bgm_params)

            return context

        except Exception as e:
            error = handle_pipeline_error(e, self.name)
            self.logger.error(f"BGM集成失败: {error}")
            raise error

    def _extract_bgm_params(self, config: Dict[str, Any]) -> BGMProcessingParams:
        """提取BGM处理参数"""
        return BGMProcessingParams(
            use_bgm=config.get("use_bgm", True),
            bgm_volume=config.get("bgm_volume", 0.1),
            original_volume=config.get("original_volume", 1.0),
            fade_duration=config.get("bgm_fade_duration", 3.0),
            loop_bgm=config.get("bgm_loop", True),
            auto_select=config.get("bgm_auto_select", False),
            preferred_mood=config.get("bgm_preferred_mood"),
            metadata=config.get("bgm_metadata", {})
        )

    def _integrate_bgm(
        self,
        bgm_params: BGMProcessingParams,
        audio_file: str,
        audio_duration: float,
        context: PipelineContext
    ) -> ProcessingResult:
        """集成BGM到音频"""
        try:
            # 选择BGM文件
            bgm_file = self._select_bgm_file(bgm_params, context)

            if not bgm_file:
                # 没有BGM文件可用，返回原始音频
                return ProcessingResult(
                    success=True,
                    data=audio_file,
                    warnings=["未找到合适的BGM文件，使用原始音频"],
                    metadata={'method': 'no_bgm', 'bgm_file': None}
                )

            # 生成输出文件名
            output_dir = os.path.dirname(audio_file)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            output_file = os.path.join(output_dir, f"final_audio_{timestamp}.wav")

            self.logger.info(f"开始BGM混合: {os.path.basename(bgm_file)}")

            # 执行音频混合
            mixed_audio = self._mix_audio_with_bgm(
                audio_file,
                bgm_file,
                output_file,
                bgm_params,
                audio_duration
            )

            # 验证混合结果
            if not os.path.exists(mixed_audio):
                raise BGMProcessingError(
                    "BGM混合失败：输出文件未生成",
                    bgm_file=bgm_file
                )

            file_size = os.path.getsize(mixed_audio)
            if file_size < 1024:  # 小于1KB可能有问题
                raise BGMProcessingError(
                    f"BGM混合的音频文件过小: {file_size} bytes",
                    bgm_file=mixed_audio
                )

            self.logger.info(f"BGM混合成功: {os.path.basename(mixed_audio)}")

            return ProcessingResult(
                success=True,
                data=mixed_audio,
                metadata={
                    'method': 'mixed',
                    'bgm_file': os.path.basename(bgm_file),
                    'original_file': os.path.basename(audio_file),
                    'file_size': file_size
                }
            )

        except Exception as e:
            if isinstance(e, BGMProcessingError):
                raise
            raise BGMProcessingError(
                f"BGM集成失败: {str(e)}",
                stage="bgm_integration"
            )

    def _select_bgm_file(self, bgm_params: BGMProcessingParams, context: PipelineContext) -> Optional[str]:
        """选择BGM文件"""
        try:
            bgm_folder = context.project_config.get('bgm_folder')
            if not bgm_folder or not os.path.exists(bgm_folder):
                self.logger.warning(f"BGM目录不存在: {bgm_folder}")
                return None

            # 支持的BGM格式
            bgm_extensions = ["*.mp3", "*.wav", "*.m4a", "*.aac", "*.ogg", "*.flac"]

            # 查找BGM文件
            bgm_files = []
            for ext in bgm_extensions:
                bgm_files.extend(glob.glob(os.path.join(bgm_folder, ext)))

            if not bgm_files:
                self.logger.warning(f"BGM目录为空: {bgm_folder}")
                return None

            # 选择策略
            if bgm_params.auto_select:
                # 自动选择（简单策略：按文件名或随机）
                selected_bgm = self._auto_select_bgm(bgm_files, bgm_params)
            else:
                # 手动选择（选择第一个或按修改时间排序）
                bgm_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)
                selected_bgm = bgm_files[0]

            self.logger.info(f"选择BGM文件: {os.path.basename(selected_bgm)}")

            if len(bgm_files) > 1:
                self.logger.debug(f"找到{len(bgm_files)}个BGM文件，选择: {os.path.basename(selected_bgm)}")

            return selected_bgm

        except Exception as e:
            self.logger.warning(f"BGM文件选择失败: {e}")
            return None

    def _auto_select_bgm(self, bgm_files: List[str], bgm_params: BGMProcessingParams) -> str:
        """自动选择BGM文件"""
        # 基于文件名和偏好情绪选择
        if bgm_params.preferred_mood:
            mood = bgm_params.preferred_mood.lower()

            # 按情绪关键词匹配
            mood_keywords = {
                'calm': ['calm', 'peaceful', 'soft', 'gentle', 'quiet'],
                'energetic': ['energy', 'upbeat', 'fast', 'dynamic', 'active'],
                'dramatic': ['dramatic', 'intense', 'epic', 'powerful', 'strong']
            }

            keywords = mood_keywords.get(mood, [mood])

            # 查找匹配的文件
            for bgm_file in bgm_files:
                filename = os.path.basename(bgm_file).lower()
                if any(keyword in filename for keyword in keywords):
                    return bgm_file

        # 如果没有匹配的，返回第一个
        return bgm_files[0]

    def _mix_audio_with_bgm(
        self,
        audio_file: str,
        bgm_file: str,
        output_file: str,
        bgm_params: BGMProcessingParams,
        target_duration: float
    ) -> str:
        """混合音频和BGM"""
        try:
            # 尝试使用SmartAudioProcessor
            try:
                from smart_audio_processor import SmartAudioProcessor
                processor = SmartAudioProcessor()

                # 调用BGM混合功能
                result = processor.mix_bgm_audio(
                    original_audio=audio_file,
                    bgm_file=bgm_file,
                    output_path=output_file,
                    bgm_volume=bgm_params.bgm_volume,
                    original_volume=bgm_params.original_volume,
                    fade_duration=bgm_params.fade_duration,
                    loop_bgm=bgm_params.loop_bgm,
                    target_duration=target_duration
                )

                if result.get('success'):
                    return result.get('output_file', output_file)
                else:
                    raise BGMProcessingError(f"SmartAudioProcessor混合失败: {result.get('error')}")

            except (AttributeError, ImportError, Exception) as e:
                # 回退到原始audio_processor
                self.logger.info(f"SmartAudioProcessor不可用({e})，使用传统audio_processor进行BGM混合")

                try:
                    from audio_processor import mix_audio_with_bgm
                    # 构造 config 字典 - bgm_folder需要是绝对路径
                    bgm_folder_path = os.path.dirname(bgm_file)
                    bgm_config = {
                        'project_dir': '',  # 空字符串，因为bgm_folder是绝对路径
                        'bgm_folder': bgm_folder_path,
                        'bgm_volume': bgm_params.bgm_volume,
                        'original_volume': bgm_params.original_volume,
                        'bgm_fade_duration': bgm_params.fade_duration,
                        'bgm_loop': bgm_params.loop_bgm,
                        'use_bgm': True
                    }
                    mixed_file = mix_audio_with_bgm(
                        original_audio_file=audio_file,
                        output_audio_file=output_file,
                        config=bgm_config
                    )
                    return mixed_file if mixed_file else output_file
                except ImportError:
                    raise DependencyError(
                        "缺少音频处理模块，请确保audio_processor或smart_audio_processor可用",
                        dependency="audio_processor"
                    )

        except Exception as e:
            if isinstance(e, (BGMProcessingError, DependencyError)):
                raise
            raise BGMProcessingError(
                f"音频混合失败: {str(e)}",
                bgm_file=bgm_file
            )

    def _validate_audio_file(self, audio_file: str) -> FileInfo:
        """验证音频文件并获取信息"""
        try:
            if not os.path.exists(audio_file):
                raise BGMProcessingError(
                    f"音频文件不存在: {audio_file}",
                    bgm_file=audio_file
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
                raise BGMProcessingError(
                    f"音频文件时长无效: {duration}秒",
                    bgm_file=audio_file
                )

            # 创建文件信息
            audio_info = FileInfo(
                path=audio_file,
                size=file_size,
                format=file_format,
                duration=duration,
                metadata={
                    'validation_passed': True,
                    'validation_time': time.time(),
                    'is_final_audio': True
                }
            )

            self.logger.debug(f"音频文件验证成功: {os.path.basename(audio_file)}")
            if duration:
                self.logger.debug(f"音频时长: {duration:.2f}秒")

            return audio_info

        except Exception as e:
            if isinstance(e, BGMProcessingError):
                raise
            raise BGMProcessingError(
                f"音频文件验证失败: {str(e)}",
                bgm_file=audio_file
            )

    def cleanup(self, context: PipelineContext) -> None:
        """清理临时资源"""
        try:
            # BGM处理可能会产生临时文件
            # 但最终的混合音频文件应该保留
            # 可以在这里清理中间步骤产生的临时文件
            pass

        except Exception as e:
            self.logger.warning(f"BGM阶段清理失败: {e}")


# 便利函数
def create_bgm_stage() -> BGMIntegrationStage:
    """创建BGM集成阶段实例"""
    return BGMIntegrationStage()