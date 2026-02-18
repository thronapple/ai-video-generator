#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
统一异常处理模块
定义视频生成系统的异常层次结构和错误处理机制
"""

from typing import Optional, Dict, Any, List
from dataclasses import dataclass
import traceback
import time


@dataclass
class ErrorContext:
    """错误上下文信息"""
    stage: str
    timestamp: float
    details: Dict[str, Any]
    recovery_suggestions: List[str]

    def __post_init__(self):
        if not hasattr(self, 'timestamp') or self.timestamp is None:
            self.timestamp = time.time()


class VideoProcessingError(Exception):
    """视频处理基础异常类

    所有视频生成相关异常的基类，提供统一的错误处理接口
    """

    def __init__(
        self,
        message: str,
        stage: str = None,
        original_error: Exception = None,
        error_code: str = None,
        context: Dict[str, Any] = None,
        recovery_suggestions: List[str] = None
    ):
        super().__init__(message)
        self.message = message
        self.stage = stage
        self.original_error = original_error
        self.error_code = error_code
        self.context = context or {}
        self.recovery_suggestions = recovery_suggestions or []
        self.timestamp = time.time()

        # 如果有原始错误，保存其traceback
        if original_error:
            self.original_traceback = ''.join(traceback.format_exception(
                type(original_error), original_error, original_error.__traceback__
            ))
        else:
            self.original_traceback = None

    def get_error_context(self) -> ErrorContext:
        """获取错误上下文"""
        return ErrorContext(
            stage=self.stage or "unknown",
            timestamp=self.timestamp,
            details=self.context,
            recovery_suggestions=self.recovery_suggestions
        )

    def get_full_error_info(self) -> Dict[str, Any]:
        """获取完整错误信息"""
        return {
            'error_type': self.__class__.__name__,
            'message': self.message,
            'stage': self.stage,
            'error_code': self.error_code,
            'timestamp': self.timestamp,
            'context': self.context,
            'recovery_suggestions': self.recovery_suggestions,
            'original_error': str(self.original_error) if self.original_error else None,
            'original_traceback': self.original_traceback
        }

    def __str__(self) -> str:
        error_info = [self.message]
        if self.stage:
            error_info.append(f"阶段: {self.stage}")
        if self.error_code:
            error_info.append(f"错误代码: {self.error_code}")
        return " | ".join(error_info)


class ConfigurationError(VideoProcessingError):
    """配置错误异常

    配置文件加载、解析或验证失败时抛出
    """

    def __init__(self, message: str, config_file: str = None, **kwargs):
        super().__init__(message, stage="configuration", **kwargs)
        self.config_file = config_file

        # 添加通用的恢复建议
        if not self.recovery_suggestions:
            self.recovery_suggestions = [
                "检查配置文件格式是否正确",
                "验证配置文件路径是否存在",
                "确认配置项值是否在有效范围内",
                "参考默认配置文件示例"
            ]


class AudioProcessingError(VideoProcessingError):
    """音频处理异常

    音频生成、处理或分析失败时抛出
    """

    def __init__(self, message: str, audio_file: str = None, **kwargs):
        super().__init__(message, stage="audio_processing", **kwargs)
        self.audio_file = audio_file

        # 添加音频相关的恢复建议
        if not self.recovery_suggestions:
            self.recovery_suggestions = [
                "检查音频文件是否存在且可读",
                "验证音频文件格式是否支持",
                "确认音频文件没有损坏",
                "检查Edge TTS配置和网络连接"
            ]


class SubtitleProcessingError(VideoProcessingError):
    """字幕处理异常

    字幕生成、解析或格式化失败时抛出
    """

    def __init__(self, message: str, subtitle_file: str = None, **kwargs):
        super().__init__(message, stage="subtitle_processing", **kwargs)
        self.subtitle_file = subtitle_file

        if not self.recovery_suggestions:
            self.recovery_suggestions = [
                "检查文本文件编码是否正确",
                "验证字幕时间格式是否有效",
                "确认音频时长匹配",
                "检查字幕生成器配置"
            ]


class VideoCreationError(VideoProcessingError):
    """视频创建异常

    视频合成、渲染或输出失败时抛出
    """

    def __init__(self, message: str, output_path: str = None, **kwargs):
        super().__init__(message, stage="video_creation", **kwargs)
        self.output_path = output_path

        if not self.recovery_suggestions:
            self.recovery_suggestions = [
                "检查输出目录是否有写入权限",
                "验证磁盘空间是否充足",
                "确认所有输入文件完整",
                "检查FFmpeg安装和配置"
            ]


class BGMProcessingError(VideoProcessingError):
    """BGM处理异常

    背景音乐处理失败时抛出
    """

    def __init__(self, message: str, bgm_file: str = None, **kwargs):
        super().__init__(message, stage="bgm_processing", **kwargs)
        self.bgm_file = bgm_file

        if not self.recovery_suggestions:
            self.recovery_suggestions = [
                "检查BGM文件是否存在",
                "验证BGM文件格式",
                "确认音频时长匹配",
                "检查音量设置范围"
            ]


class FileProcessingError(VideoProcessingError):
    """文件处理异常

    文件读取、写入或格式转换失败时抛出
    """

    def __init__(self, message: str, file_path: str = None, operation: str = None, **kwargs):
        super().__init__(message, stage="file_processing", **kwargs)
        self.file_path = file_path
        self.operation = operation

        if not self.recovery_suggestions:
            self.recovery_suggestions = [
                "检查文件路径是否正确",
                "验证文件权限设置",
                "确认文件格式是否支持",
                "检查磁盘空间和权限"
            ]


class DependencyError(VideoProcessingError):
    """依赖错误异常

    必需的库、工具或服务不可用时抛出
    """

    def __init__(self, message: str, dependency: str = None, **kwargs):
        super().__init__(message, stage="dependency_check", **kwargs)
        self.dependency = dependency

        if not self.recovery_suggestions:
            self.recovery_suggestions = [
                f"安装缺失的依赖: {dependency}" if dependency else "安装缺失的依赖",
                "检查Python包是否正确安装",
                "验证外部工具路径配置",
                "更新包管理器和依赖版本"
            ]


class ValidationError(VideoProcessingError):
    """验证错误异常

    输入参数或数据验证失败时抛出
    """

    def __init__(self, message: str, field: str = None, value: Any = None, **kwargs):
        super().__init__(message, stage="validation", **kwargs)
        self.field = field
        self.value = value

        if not self.recovery_suggestions:
            self.recovery_suggestions = [
                "检查输入参数格式和类型",
                "验证数值范围是否合理",
                "确认必需字段不为空",
                "参考API文档和示例"
            ]


# 错误处理工具函数

def handle_pipeline_error(error: Exception, stage: str = None) -> VideoProcessingError:
    """将普通异常转换为Pipeline异常

    Args:
        error: 原始异常
        stage: 发生错误的阶段

    Returns:
        转换后的Pipeline异常
    """
    if isinstance(error, VideoProcessingError):
        return error

    # 根据错误类型进行智能转换
    if isinstance(error, FileNotFoundError):
        return FileProcessingError(
            f"文件未找到: {str(error)}",
            stage=stage,
            original_error=error,
            operation="read"
        )
    elif isinstance(error, PermissionError):
        return FileProcessingError(
            f"文件权限错误: {str(error)}",
            stage=stage,
            original_error=error,
            operation="access"
        )
    elif isinstance(error, ImportError):
        return DependencyError(
            f"依赖导入失败: {str(error)}",
            stage=stage,
            original_error=error
        )
    elif isinstance(error, ValueError):
        return ValidationError(
            f"参数验证错误: {str(error)}",
            stage=stage,
            original_error=error
        )
    else:
        # 默认转换为通用错误
        return VideoProcessingError(
            f"未知错误: {str(error)}",
            stage=stage,
            original_error=error
        )


def create_error_recovery_guide(error: VideoProcessingError) -> Dict[str, Any]:
    """创建错误恢复指南

    Args:
        error: Pipeline异常

    Returns:
        错误恢复指南
    """
    return {
        'error_summary': {
            'type': error.__class__.__name__,
            'message': error.message,
            'stage': error.stage,
            'timestamp': error.timestamp
        },
        'immediate_actions': error.recovery_suggestions[:3],  # 前3个最重要的建议
        'detailed_suggestions': error.recovery_suggestions,
        'context_info': error.context,
        'troubleshooting_steps': [
            "1. 检查错误消息中的具体细节",
            "2. 验证输入文件和配置",
            "3. 查看日志文件获取更多信息",
            "4. 尝试使用默认配置重新运行",
            "5. 如果问题持续，请联系技术支持"
        ],
        'prevention_tips': [
            "定期备份重要文件",
            "验证配置文件语法",
            "保持依赖库版本更新",
            "监控系统资源使用情况"
        ]
    }


# 错误日志记录器
class ErrorLogger:
    """错误日志记录器"""

    def __init__(self, logger=None):
        self.logger = logger
        if not logger:
            from logger_config import get_logger
            self.logger = get_logger("error_handler")

    def log_error(self, error: VideoProcessingError, additional_context: Dict[str, Any] = None):
        """记录错误信息

        Args:
            error: Pipeline异常
            additional_context: 额外上下文信息
        """
        error_info = error.get_full_error_info()
        if additional_context:
            error_info['additional_context'] = additional_context

        self.logger.error(f"Pipeline错误 - {error}")
        self.logger.debug(f"错误详情: {error_info}")

        # 记录恢复建议
        if error.recovery_suggestions:
            self.logger.info("恢复建议:")
            for i, suggestion in enumerate(error.recovery_suggestions, 1):
                self.logger.info(f"  {i}. {suggestion}")

        # 如果有原始错误，记录详细traceback
        if error.original_traceback:
            self.logger.debug(f"原始错误traceback:\n{error.original_traceback}")


# 全局错误日志记录器实例
error_logger = ErrorLogger()


# ============================================================================
# 智能提取器相关异常
# ============================================================================

class SmartExtractorError(VideoProcessingError):
    """智能提取器基础异常

    SmolVLM2、FunClip等AI提取器相关错误的基类
    """

    def __init__(
        self,
        message: str,
        extractor_type: str = None,
        **kwargs
    ):
        super().__init__(message, stage="smart_extraction", **kwargs)
        self.extractor_type = extractor_type

        if not self.recovery_suggestions:
            self.recovery_suggestions = [
                "检查GPU显存是否充足",
                "验证模型文件是否完整",
                "尝试降低模型精度(如使用INT8量化)",
                "检查网络连接(如需下载模型)"
            ]


class VRAMAllocationError(SmartExtractorError):
    """显存分配异常

    GPU显存不足或分配失败时抛出
    """

    def __init__(
        self,
        message: str,
        required_mb: int = None,
        available_mb: int = None,
        model_name: str = None,
        **kwargs
    ):
        super().__init__(message, **kwargs)
        self.required_mb = required_mb
        self.available_mb = available_mb
        self.model_name = model_name
        self.error_code = "VRAM_ALLOCATION_FAILED"

        self.recovery_suggestions = [
            f"需要{required_mb}MB显存，当前可用{available_mb}MB" if required_mb and available_mb else "检查显存使用情况",
            "关闭其他占用GPU的应用程序",
            "尝试使用更低精度的量化模式(FP16→INT8)",
            "启用顺序执行模式而非并行执行",
            "考虑使用CPU降级模式(速度较慢但可用)",
            "减少batch_size或max_frames参数"
        ]


class ModelLoadError(SmartExtractorError):
    """模型加载异常

    AI模型加载、初始化或下载失败时抛出
    """

    def __init__(
        self,
        message: str,
        model_id: str = None,
        model_path: str = None,
        fallback_available: bool = False,
        **kwargs
    ):
        super().__init__(message, **kwargs)
        self.model_id = model_id
        self.model_path = model_path
        self.fallback_available = fallback_available
        self.error_code = "MODEL_LOAD_FAILED"

        self.recovery_suggestions = [
            f"检查模型 {model_id} 是否已下载" if model_id else "检查模型是否已下载",
            "验证模型文件完整性(可尝试重新下载)",
            "检查HuggingFace/ModelScope网络连接",
            "确认transformers/funasr库版本兼容",
            "使用降级模型(如可用)" if fallback_available else "尝试使用其他提取模式"
        ]


class ASRProcessingError(SmartExtractorError):
    """语音识别异常

    FunASR等语音识别处理失败时抛出
    """

    def __init__(
        self,
        message: str,
        audio_path: str = None,
        language: str = None,
        **kwargs
    ):
        super().__init__(message, extractor_type="funclip", **kwargs)
        self.audio_path = audio_path
        self.language = language
        self.error_code = "ASR_PROCESSING_FAILED"

        self.recovery_suggestions = [
            "检查音频文件格式是否支持(推荐WAV/MP3)",
            "验证音频采样率(推荐16kHz)",
            "确认音频时长不超过限制",
            f"检查语言设置是否正确(当前: {language})" if language else "检查语言设置",
            "尝试分段处理长音频"
        ]


class VLMProcessingError(SmartExtractorError):
    """视觉语言模型异常

    SmolVLM2等VLM处理失败时抛出
    """

    def __init__(
        self,
        message: str,
        video_path: str = None,
        frame_count: int = None,
        query: str = None,
        **kwargs
    ):
        super().__init__(message, extractor_type="smolvlm", **kwargs)
        self.video_path = video_path
        self.frame_count = frame_count
        self.query = query
        self.error_code = "VLM_PROCESSING_FAILED"

        self.recovery_suggestions = [
            "检查视频文件是否可读",
            f"减少采样帧数(当前: {frame_count})" if frame_count else "减少采样帧数",
            "降低图像分辨率以节省显存",
            "简化查询语句",
            "尝试使用INT8量化模式"
        ]


class ResultFusionError(SmartExtractorError):
    """结果融合异常

    多源结果融合处理失败时抛出
    """

    def __init__(
        self,
        message: str,
        source_count: int = None,
        **kwargs
    ):
        super().__init__(message, extractor_type="fusion", **kwargs)
        self.source_count = source_count
        self.error_code = "RESULT_FUSION_FAILED"

        self.recovery_suggestions = [
            "检查各提取器结果是否有效",
            "验证时间戳格式一致性",
            "调整融合权重配置",
            "尝试单独使用某一提取器"
        ]


class LLMAnalysisError(SmartExtractorError):
    """LLM分析异常

    LLM API调用或本地推理失败时抛出
    """

    def __init__(
        self,
        message: str,
        llm_mode: str = None,
        api_url: str = None,
        **kwargs
    ):
        super().__init__(message, extractor_type="funclip", **kwargs)
        self.llm_mode = llm_mode
        self.api_url = api_url
        self.error_code = "LLM_ANALYSIS_FAILED"

        if llm_mode == "api":
            self.recovery_suggestions = [
                f"检查API服务是否运行: {api_url}" if api_url else "检查API服务状态",
                "验证API端点URL配置",
                "检查网络连接",
                "尝试切换到本地LLM模式"
            ]
        else:
            self.recovery_suggestions = [
                "检查本地LLM模型是否已安装",
                "验证Ollama服务是否运行",
                "检查显存是否足够运行本地LLM",
                "尝试切换到API模式"
            ]