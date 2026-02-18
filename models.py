#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
数据模型定义模块
定义视频生成系统中使用的数据结构和参数对象
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Union
from enum import Enum
import time
from pathlib import Path


class ProcessingStatus(Enum):
    """处理状态枚举"""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class VideoFormat(Enum):
    """视频格式枚举"""
    MP4 = "mp4"
    AVI = "avi"
    MOV = "mov"
    MKV = "mkv"


class AudioFormat(Enum):
    """音频格式枚举"""
    MP3 = "mp3"
    WAV = "wav"
    AAC = "aac"
    OGG = "ogg"


class SubtitleFormat(Enum):
    """字幕格式枚举"""
    SRT = "srt"
    ASS = "ass"
    VTT = "vtt"


@dataclass
class ProcessingResult:
    """处理结果基类"""
    success: bool
    data: Any = None
    error_message: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    processing_time: Optional[float] = None

    def add_warning(self, warning: str) -> None:
        """添加警告"""
        self.warnings.append(warning)

    def add_metadata(self, key: str, value: Any) -> None:
        """添加元数据"""
        self.metadata[key] = value

    def is_success(self) -> bool:
        """检查是否成功"""
        return self.success

    def has_warnings(self) -> bool:
        """检查是否有警告"""
        return len(self.warnings) > 0


@dataclass
class FileInfo:
    """文件信息"""
    path: str
    size: Optional[int] = None
    format: Optional[str] = None
    duration: Optional[float] = None  # 对于音视频文件
    created_at: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = time.time()

        # 从路径推断格式
        if self.format is None:
            self.format = Path(self.path).suffix.lstrip('.')

    @property
    def filename(self) -> str:
        """获取文件名"""
        return Path(self.path).name

    @property
    def exists(self) -> bool:
        """检查文件是否存在"""
        return Path(self.path).exists()


@dataclass
class AudioProcessingParams:
    """音频处理参数"""
    use_edge_tts: bool = False
    tts_voice: str = "zh-CN-YunjianNeural"
    tts_rate: str = "-5%"
    tts_volume: str = "+0%"
    tts_pitch: str = "+0Hz"
    use_pronunciation_fixes: bool = False
    target_format: AudioFormat = AudioFormat.WAV
    quality_preset: str = "standard"  # low, standard, high
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SubtitleProcessingParams:
    """字幕处理参数"""
    max_line_length: int = 25
    font_size: int = 48
    font_family: str = "Arial"
    position: float = 0.85  # 垂直位置 (0-1)
    background_opacity: float = 0.7
    text_color: str = "white"
    stroke_color: str = "black"
    stroke_width: int = 1
    subtitle_format: SubtitleFormat = SubtitleFormat.SRT
    enable_highlights: bool = True
    modern_style: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BGMProcessingParams:
    """BGM处理参数"""
    use_bgm: bool = True
    bgm_volume: float = 0.1  # 0-1
    original_volume: float = 1.0  # 0-1
    fade_duration: float = 3.0  # 秒
    loop_bgm: bool = True
    auto_select: bool = False
    preferred_mood: Optional[str] = None  # calm, energetic, dramatic
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # 验证音量范围
        self.bgm_volume = max(0.0, min(1.0, self.bgm_volume))
        self.original_volume = max(0.0, min(1.0, self.original_volume))


@dataclass
class VideoCreationParams:
    """视频创建参数对象

    封装视频创建所需的所有参数，替代原有的长参数列表
    """
    # 基础配置
    config: Dict[str, Any]

    # 输入路径
    images_folder: str
    audio_file: str
    output_path: str

    # 可选输入
    subtitle_file: Optional[str] = None
    image_text_mapping: Optional[List[Dict]] = None
    effect_config: Optional[Dict] = None
    chapter_clips: Optional[List] = None
    video_clips: Optional[List] = None

    # 视频配置
    video_width: int = 1080
    video_height: int = 1920
    fps: int = 24
    video_format: VideoFormat = VideoFormat.MP4

    # 质量配置
    quality_preset: str = "standard"  # low, standard, high, ultra
    bitrate: str = "5000k"
    export_preset: str = "medium"

    # 处理选项
    enable_effects: bool = True
    enable_transitions: bool = True
    parallel_processing: bool = True

    # 元数据
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # 验证路径存在性
        if not Path(self.images_folder).exists():
            raise ValueError(f"图片目录不存在: {self.images_folder}")

        if not Path(self.audio_file).exists():
            raise ValueError(f"音频文件不存在: {self.audio_file}")

        # 确保输出目录存在
        output_dir = Path(self.output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)

    def get_input_files(self) -> Dict[str, FileInfo]:
        """获取输入文件信息"""
        files = {}

        # 音频文件
        files['audio'] = FileInfo(path=self.audio_file)

        # 字幕文件
        if self.subtitle_file and Path(self.subtitle_file).exists():
            files['subtitle'] = FileInfo(path=self.subtitle_file)

        # 图片文件
        image_exts = ['.jpg', '.jpeg', '.png', '.webp', '.bmp']
        image_files = []
        for ext in image_exts:
            image_files.extend(Path(self.images_folder).glob(f'*{ext}'))
            image_files.extend(Path(self.images_folder).glob(f'*{ext.upper()}'))

        files['images'] = [FileInfo(path=str(img)) for img in sorted(image_files)]

        return files

    def validate(self) -> List[str]:
        """验证参数有效性

        Returns:
            验证错误列表，空列表表示验证通过
        """
        errors = []

        # 检查必需参数
        if not self.config:
            errors.append("config 不能为空")

        if not self.images_folder:
            errors.append("images_folder 不能为空")

        if not self.audio_file:
            errors.append("audio_file 不能为空")

        if not self.output_path:
            errors.append("output_path 不能为空")

        # 检查数值范围
        if self.fps <= 0:
            errors.append("fps 必须大于0")

        if self.video_width <= 0 or self.video_height <= 0:
            errors.append("视频尺寸必须大于0")

        return errors


@dataclass
class ProjectConfig:
    """项目配置"""
    project_id: str
    name: str
    description: str = ""
    domain: str = "tech"  # 内容领域

    # 目录配置
    project_dir: str = "."
    images_folder: str = "images"
    audio_folder: str = "audio"
    text_folder: str = "text"
    subtitles_folder: str = "subtitles"
    output_folder: str = "output"

    # 处理参数
    audio_params: AudioProcessingParams = field(default_factory=AudioProcessingParams)
    subtitle_params: SubtitleProcessingParams = field(default_factory=SubtitleProcessingParams)
    bgm_params: BGMProcessingParams = field(default_factory=BGMProcessingParams)

    # 通用配置
    config: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def get_absolute_paths(self) -> Dict[str, str]:
        """获取绝对路径"""
        base_path = Path(self.project_dir).absolute()
        return {
            'project_dir': str(base_path),
            'images_folder': str(base_path / self.images_folder),
            'audio_folder': str(base_path / self.audio_folder),
            'text_folder': str(base_path / self.text_folder),
            'subtitles_folder': str(base_path / self.subtitles_folder),
            'output_folder': str(base_path / self.output_folder)
        }

    def ensure_directories(self) -> None:
        """确保所有目录存在"""
        paths = self.get_absolute_paths()
        for folder_name, folder_path in paths.items():
            if folder_name != 'project_dir':  # 输出目录才需要创建
                Path(folder_path).mkdir(parents=True, exist_ok=True)

    def to_legacy_format(self) -> Dict[str, Any]:
        """转换为原有的项目配置格式

        为了保持向后兼容性
        """
        paths = self.get_absolute_paths()

        # 合并音频参数到config
        config = self.config.copy()
        config.update({
            'use_edge_tts': self.audio_params.use_edge_tts,
            'tts_voice': self.audio_params.tts_voice,
            'tts_rate': self.audio_params.tts_rate,
            'tts_volume': self.audio_params.tts_volume,
            'tts_pitch': self.audio_params.tts_pitch,
            'use_pronunciation_fixes': self.audio_params.use_pronunciation_fixes,

            # 字幕参数
            'subtitle_max_line_length': self.subtitle_params.max_line_length,
            'subtitle_font_size': self.subtitle_params.font_size,
            'subtitle_position': self.subtitle_params.position,
            'subtitle_bg_opacity': self.subtitle_params.background_opacity,

            # BGM参数
            'use_bgm': self.bgm_params.use_bgm,
            'bgm_volume': self.bgm_params.bgm_volume,
            'original_volume': self.bgm_params.original_volume,
            'bgm_fade_duration': self.bgm_params.fade_duration,
            'bgm_loop': self.bgm_params.loop_bgm
        })

        # 包含 image_text_mapping（如果存在）
        result = {
            'project_id': self.project_id,
            'name': self.name,
            'domain': self.domain,
            'config': config,
            **paths
        }

        # 从 metadata 中提取 image_text_mapping
        if self.metadata.get('image_text_mapping'):
            result['image_text_mapping'] = self.metadata['image_text_mapping']

        return result


@dataclass
class ProgressInfo:
    """进度信息"""
    stage: str
    progress: int  # 0-100
    message: str
    timestamp: float = field(default_factory=time.time)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'stage': self.stage,
            'progress': self.progress,
            'message': self.message,
            'timestamp': self.timestamp,
            'details': self.details
        }


# 便利函数

def create_video_params_from_legacy(
    config: Dict[str, Any],
    images_folder: str,
    audio_file: str,
    output_path: str,
    subtitle_file: Optional[str] = None,
    **kwargs
) -> VideoCreationParams:
    """从原有参数格式创建VideoCreationParams

    用于向后兼容
    """
    return VideoCreationParams(
        config=config,
        images_folder=images_folder,
        audio_file=audio_file,
        output_path=output_path,
        subtitle_file=subtitle_file,
        **kwargs
    )


def create_project_config_from_dict(data: Dict[str, Any]) -> ProjectConfig:
    """从字典创建项目配置"""
    # 提取基础信息
    project_id = data.get('project_id', 'default')
    name = data.get('name', 'Untitled Project')
    description = data.get('description', '')
    domain = data.get('domain', 'tech')

    # 提取目录配置
    project_dir = data.get('project_dir', '.')
    images_folder = data.get('images_folder', 'images')
    audio_folder = data.get('audio_folder', 'audio')
    text_folder = data.get('text_folder', 'text')
    subtitles_folder = data.get('subtitles_folder', 'subtitles')
    output_folder = data.get('output_folder', 'output')

    # 提取配置信息
    config = data.get('config', {})

    # 创建处理参数
    audio_params = AudioProcessingParams(
        use_edge_tts=config.get('use_edge_tts', False),
        tts_voice=config.get('tts_voice', 'zh-CN-YunjianNeural'),
        tts_rate=config.get('tts_rate', '-5%'),
        tts_volume=config.get('tts_volume', '+0%'),
        tts_pitch=config.get('tts_pitch', '+0Hz'),
        use_pronunciation_fixes=config.get('use_pronunciation_fixes', False)
    )

    subtitle_params = SubtitleProcessingParams(
        max_line_length=config.get('subtitle_max_line_length', 25),
        font_size=config.get('subtitle_font_size', 48),
        position=config.get('subtitle_position', 0.85),
        background_opacity=config.get('subtitle_bg_opacity', 0.7)
    )

    bgm_params = BGMProcessingParams(
        use_bgm=config.get('use_bgm', True),
        bgm_volume=config.get('bgm_volume', 0.1),
        original_volume=config.get('original_volume', 1.0),
        fade_duration=config.get('bgm_fade_duration', 3.0),
        loop_bgm=config.get('bgm_loop', True)
    )

    # 构建 metadata，保留原有 metadata 并添加 image_text_mapping
    metadata = data.get('metadata', {})
    if 'image_text_mapping' in data:
        metadata['image_text_mapping'] = data['image_text_mapping']

    return ProjectConfig(
        project_id=project_id,
        name=name,
        description=description,
        domain=domain,
        project_dir=project_dir,
        images_folder=images_folder,
        audio_folder=audio_folder,
        text_folder=text_folder,
        subtitles_folder=subtitles_folder,
        output_folder=output_folder,
        audio_params=audio_params,
        subtitle_params=subtitle_params,
        bgm_params=bgm_params,
        config=config,
        metadata=metadata
    )