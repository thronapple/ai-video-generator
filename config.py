#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
配置管理模块 - Pipeline架构支持版本
"""
import json
import os
import psutil
import traceback
from typing import Dict, Any, Optional
from datetime import datetime

# 配置日志器
from logger_config import get_logger
logger = get_logger(__name__)

# 导入Pipeline相关模块
from models import create_project_config_from_dict, ProjectConfig
from pipeline_main import validate_project_config

class UnifiedConfigManager:
    """统一配置管理器"""

    def __init__(self):
        self._config_cache = {}
        self._last_modified = {}
        self._config_files = {
            'main': 'config.json',
            'intelligent_mapping': 'intelligent_mapping_config.json',
            'intelligent_material': 'intelligent_material_config.json'
        }

    def _get_default_config(self) -> Dict[str, Any]:
        """获取默认配置（保持原有默认值不变）"""
        return {
            "project_dir": ".",
            "images_folder": "images",
            "audio_folder": "audio",
            "text_folder": "text",
            "subtitles_folder": "subtitles",
            "output_folder": "output",
            "output_format": "mp4",
            "video_width": 1080,
            "video_height": 1920,
            "fps": 24,
            "font": "Arial",
            "font_size": 48,
            "text_color": "white",
            "stroke_color": "black",
            "stroke_width": 1,
            # 过渡效果相关配置
            "use_transitions": True,  # 是否使用过渡效果
            "transition_duration": 0.8,  # 过渡持续时间（秒）
            "transition_type": "fade",  # 过渡类型: "fade", "slide_left", "slide_right", "zoom_in", "zoom_out"
            "random_transitions": False,  # 是否随机选择过渡效果
            # 导出相关配置
            "export_preset": "faster",
            "export_bitrate": "5000k",
            "subtitle_max_line_length": 25,  # 每条字幕最大字符数
            "subtitle_font_size": 48,  # 字幕字体大小
            "subtitle_position": 0.85,  # 字幕垂直位置
            "subtitle_bg_opacity": 0.7,  # 字幕背景透明度（0-1）
            "subtitle_method": "label",  # 字幕渲染方法，"label"为单行
            "subtitle_generator": "estimate",  # 字幕生成方法，可选："estimate", "aeneas", "crisperwhisper"
            "use_edge_tts": True,  # 是否使用 Edge TTS 生成音频
            "tts_voice": "zh-CN-YunxiNeural",  # 默认中文男声
            "tts_rate": "-5%",  # 语速，默认略慢
            "tts_volume": "+0%",  # 音量
            "tts_pitch": "+0Hz",  # 音调
            "use_pronunciation_fixes": False,  # 是否使用发音纠正功能
            # BGM相关配置（新增）
            "bgm_folder": "bgm",  # BGM文件夹路径
            "use_bgm": True,  # 是否使用BGM
            "bgm_volume": 0.1,  # BGM音量比例(0-1)
            "original_volume": 1.0,  # 原始音频音量比例(0-1)
            "bgm_fade_duration": 3.0,  # BGM淡入淡出时长(秒)
            "bgm_loop": True,  # 是否循环播放BGM
        }

    def _load_single_config(self, config_file: str) -> Dict[str, Any]:
        """加载单个配置文件"""
        try:
            if not os.path.exists(config_file):
                return {}

            # 检查文件是否修改
            current_mtime = os.path.getmtime(config_file)
            if config_file in self._last_modified:
                if current_mtime <= self._last_modified[config_file]:
                    # 使用缓存
                    return self._config_cache.get(config_file, {})

            # 读取配置文件
            with open(config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)

            # 更新缓存
            self._config_cache[config_file] = config
            self._last_modified[config_file] = current_mtime

            logger.debug(f"从 {config_file} 加载配置成功")
            return config

        except json.JSONDecodeError as e:
            logger.error(f"❌ 配置文件 {config_file} JSON格式错误: {e}")
            logger.info(f"💡 请检查配置文件的JSON语法")
            raise ValueError(f"配置文件 {config_file} 格式错误: {e}")
        except Exception as e:
            logger.warning(f"⚠️ 加载配置文件 {config_file} 失败: {e}")
            logger.debug(f"📋 异常详情: {traceback.format_exc()}")
            return {}

    def _merge_configs(self, *configs: Dict[str, Any]) -> Dict[str, Any]:
        """合并多个配置字典"""
        merged = {}
        for config in configs:
            if config:
                merged.update(config)
        return merged

    def _validate_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """验证配置的有效性"""
        # 数值范围验证
        if 'fps' in config and config['fps'] <= 0:
            logger.warning("⚠️ fps 必须大于0，重置为默认值24")
            config['fps'] = 24

        if 'video_width' in config and config['video_width'] <= 0:
            logger.warning("⚠️ video_width 必须大于0，重置为默认值1080")
            config['video_width'] = 1080

        if 'video_height' in config and config['video_height'] <= 0:
            logger.warning("⚠️ video_height 必须大于0，重置为默认值1920")
            config['video_height'] = 1920

        # BGM音量范围验证
        if 'bgm_volume' in config:
            if not 0 <= config['bgm_volume'] <= 1:
                logger.warning("⚠️ bgm_volume 必须在0-1之间，重置为默认值0.1")
                config['bgm_volume'] = 0.1

        if 'original_volume' in config:
            if not 0 <= config['original_volume'] <= 1:
                logger.warning("⚠️ original_volume 必须在0-1之间，重置为默认值1.0")
                config['original_volume'] = 1.0

        # 字幕位置验证
        if 'subtitle_position' in config:
            if not 0 <= config['subtitle_position'] <= 1:
                logger.warning("⚠️ subtitle_position 必须在0-1之间，重置为默认值0.85")
                config['subtitle_position'] = 0.85

        return config

    def load_unified_config(self) -> Dict[str, Any]:
        """加载并合并所有配置文件"""
        # 获取默认配置
        config = self._get_default_config()

        # 加载主配置文件
        main_config = self._load_single_config(self._config_files['main'])
        if main_config:
            config.update(main_config)
            logger.info(f"✅ 从 {self._config_files['main']} 加载配置成功")
        else:
            logger.warning(f"⚠️ 未找到配置文件 {self._config_files['main']}，将使用默认配置")

        # 加载智能映射配置
        mapping_config = self._load_single_config(self._config_files['intelligent_mapping'])
        if mapping_config:
            config.update(mapping_config)
            logger.info("✅ 智能映射配置已加载")
        else:
            logger.debug("📝 未找到智能映射配置文件")

        # 加载智能素材配置
        material_config = self._load_single_config(self._config_files['intelligent_material'])
        if material_config:
            config.update(material_config)
            logger.info("✅ 智能素材配置已加载")
        else:
            logger.debug("📝 未找到智能素材配置文件")

        # 验证配置
        config = self._validate_config(config)

        return config

    def clear_cache(self):
        """清空配置缓存"""
        self._config_cache.clear()
        self._last_modified.clear()
        logger.info("💾 配置缓存已清空")

# 全局配置管理器实例
_config_manager = UnifiedConfigManager()

def load_config(config_file="config.json"):
    """加载配置文件（保持原有接口不变）"""
    if config_file == "config.json":
        # 使用统一配置管理器
        return _config_manager.load_unified_config()
    else:
        # 兼容自定义配置文件路径
        return _config_manager._load_single_config(config_file)


def load_intelligent_mapping_config():
    """加载智能映射配置（保持原有接口不变）"""
    return _config_manager._load_single_config('intelligent_mapping_config.json')

def load_config_enhanced():
    """增强版配置加载函数（保持原有接口不变）"""
    return _config_manager.load_unified_config()

def optimize_video_export(config):
    """根据系统性能优化视频导出参数（保持原有逻辑不变）"""
    # 获取CPU核心数
    cpu_cores = os.cpu_count() or 4
    threads = min(cpu_cores, 16)  # 最多使用16个线程

    # 尝试获取系统内存 (GB)
    system_memory = 8  # 默认值
    try:
        system_memory = psutil.virtual_memory().total / (1024 ** 3)
        logger.debug(f"💾 检测到系统内存: {system_memory:.1f}GB")
    except ImportError:
        logger.warning("⚠️ 未安装psutil库，无法获取系统内存信息，使用默认值")
        logger.info("💡 安装命令: pip install psutil")

    # 根据系统性能选择合适的导出预设
    if system_memory > 16 and cpu_cores >= 8:
        preset = "fast"  # 高性能系统
        bitrate = "6000k"
    elif system_memory > 8 and cpu_cores >= 4:
        preset = "medium"  # 中等性能系统
        bitrate = "5000k"
    else:
        preset = "faster"  # 低性能系统
        bitrate = "4000k"

    # 获取配置中的自定义设置
    custom_preset = config.get("export_preset")
    custom_bitrate = config.get("export_bitrate")

    # 自定义设置优先
    if custom_preset:
        preset = custom_preset
    if custom_bitrate:
        bitrate = custom_bitrate

    logger.info(f"🎥 视频导出参数: 预设={preset}, 比特率={bitrate}, 线程数={threads}")
    logger.debug(f"📊 系统配置: CPU核心={cpu_cores}, 内存={system_memory:.1f}GB")

    return {
        "preset": preset,
        "bitrate": bitrate,
        "threads": threads
    }

def get_config_manager() -> UnifiedConfigManager:
    """获取配置管理器实例"""
    return _config_manager


def reload_config():
    """重新加载配置（清除缓存后重新加载）"""
    _config_manager.clear_cache()
    return _config_manager.load_unified_config()


def get_config_value(key: str, default: Any = None) -> Any:
    """获取单个配置项的值"""
    config = _config_manager.load_unified_config()
    return config.get(key, default)


def update_config_cache(config_file: str):
    """更新指定配置文件的缓存"""
    if config_file in _config_manager._config_cache:
        del _config_manager._config_cache[config_file]
    if config_file in _config_manager._last_modified:
        del _config_manager._last_modified[config_file]


# ==================== Pipeline架构配置支持 ====================

def load_pipeline_config(config_file: str = "config.json") -> Dict[str, Any]:
    """
    加载Pipeline架构兼容的配置

    Args:
        config_file: 配置文件路径

    Returns:
        Pipeline格式的配置字典
    """
    try:
        # 加载原始配置
        if os.path.exists(config_file):
            with open(config_file, 'r', encoding='utf-8') as f:
                config = json.load(f)
        else:
            logger.warning(f"配置文件不存在: {config_file}，使用默认配置")
            config = _config_manager._get_default_config()

        # 检查是否已经是Pipeline格式
        if 'project_id' in config and 'config' in config:
            logger.info("检测到Pipeline格式配置")
            return config

        # 转换为Pipeline格式
        pipeline_config = convert_legacy_to_pipeline_config(config, config_file)

        logger.info("Legacy配置已转换为Pipeline格式")
        return pipeline_config

    except Exception as e:
        logger.error(f"加载Pipeline配置失败: {e}")
        return create_default_pipeline_config()


def convert_legacy_to_pipeline_config(legacy_config: Dict[str, Any], config_file: str = "config.json") -> Dict[str, Any]:
    """
    将Legacy配置转换为Pipeline格式

    Args:
        legacy_config: 原始配置字典
        config_file: 配置文件路径

    Returns:
        Pipeline格式的配置字典
    """
    try:
        # 推断项目信息
        project_dir = os.path.dirname(os.path.abspath(config_file))
        project_name = legacy_config.get('project_name', os.path.basename(project_dir))

        # 构造Pipeline配置
        pipeline_config = {
            'project_id': legacy_config.get('project_id', f'converted_{int(datetime.now().timestamp())}'),
            'name': project_name,
            'description': legacy_config.get('description', f'从 {config_file} 转换的项目'),
            'domain': detect_domain_from_config(legacy_config),
            'project_dir': project_dir,

            # 目录配置
            'images_folder': legacy_config.get('images_folder', 'images'),
            'audio_folder': legacy_config.get('audio_folder', 'audio'),
            'text_folder': legacy_config.get('text_folder', 'text'),
            'subtitles_folder': legacy_config.get('subtitles_folder', 'subtitles'),
            'output_folder': legacy_config.get('output_folder', 'output'),

            # 处理配置
            'config': extract_processing_config(legacy_config)
        }

        # 转换相对路径为绝对路径
        for folder_key in ['images_folder', 'audio_folder', 'text_folder', 'subtitles_folder', 'output_folder']:
            folder_path = pipeline_config[folder_key]
            if not os.path.isabs(folder_path):
                pipeline_config[folder_key] = os.path.join(project_dir, folder_path)

        return pipeline_config

    except Exception as e:
        logger.error(f"Legacy配置转换失败: {e}")
        return create_default_pipeline_config()


def detect_domain_from_config(config: Dict[str, Any]) -> str:
    """
    从配置中检测内容域类型

    Args:
        config: 配置字典

    Returns:
        域类型字符串
    """
    if 'domain' in config:
        return config['domain']

    # 基于配置内容推断
    config_str = json.dumps(config, ensure_ascii=False).lower()

    domain_keywords = {
        'gaming': ['游戏', '电竞', 'gaming', 'game'],
        'tech': ['科技', '技术', 'tech', 'technology'],
        'book': ['书评', '读书', 'book', 'review'],
        'history': ['历史', 'history', '古代'],
        'science': ['科学', 'science', '研究']
    }

    for domain, keywords in domain_keywords.items():
        if any(keyword in config_str for keyword in keywords):
            return domain

    return 'tech'  # 默认域


def extract_processing_config(legacy_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    提取处理相关的配置

    Args:
        legacy_config: 原始配置字典

    Returns:
        处理配置字典
    """
    processing_config = {}

    # 视频配置
    processing_config.update({
        'video_width': legacy_config.get('video_width', 1080),
        'video_height': legacy_config.get('video_height', 1920),
        'fps': legacy_config.get('fps', 24),
        'quality_preset': legacy_config.get('quality_preset', 'standard'),
        'bitrate': legacy_config.get('bitrate', '5000k')
    })

    # 音频配置
    processing_config.update({
        'use_edge_tts': legacy_config.get('use_edge_tts', False),
        'tts_voice': legacy_config.get('tts_voice', 'zh-CN-YunjianNeural'),
        'tts_rate': legacy_config.get('tts_rate', '-5%'),
        'tts_volume': legacy_config.get('tts_volume', '+0%'),
        'tts_pitch': legacy_config.get('tts_pitch', '+0Hz'),
        'use_pronunciation_fixes': legacy_config.get('use_pronunciation_fixes', False)
    })

    # 字幕配置
    processing_config.update({
        'subtitle_max_line_length': legacy_config.get('subtitle_max_line_length', 25),
        'subtitle_font_size': legacy_config.get('subtitle_font_size', 48),
        'subtitle_position': legacy_config.get('subtitle_position', 0.85),
        'subtitle_bg_opacity': legacy_config.get('subtitle_bg_opacity', 0.7),
        'subtitle_enable_highlights': legacy_config.get('subtitle_enable_highlights', True),
        'subtitle_modern_style': legacy_config.get('subtitle_modern_style', True)
    })

    # BGM配置
    processing_config.update({
        'use_bgm': legacy_config.get('use_bgm', True),
        'bgm_volume': legacy_config.get('bgm_volume', 0.1),
        'original_volume': legacy_config.get('original_volume', 1.0),
        'bgm_fade_duration': legacy_config.get('bgm_fade_duration', 3.0),
        'bgm_loop': legacy_config.get('bgm_loop', True)
    })

    # 特效配置
    processing_config.update({
        'enable_effects': legacy_config.get('enable_effects', True),
        'enable_transitions': legacy_config.get('enable_transitions', True),
        'effects_intensity': legacy_config.get('effects_intensity', 'medium')
    })

    # 性能配置
    processing_config.update({
        'parallel_processing': legacy_config.get('parallel_processing', True),
        'enable_gpu_acceleration': legacy_config.get('enable_gpu_acceleration', False)
    })

    # 保留其他未分类的配置
    for key, value in legacy_config.items():
        if key not in processing_config and not key.endswith('_folder') and key not in [
            'project_id', 'project_name', 'description', 'domain'
        ]:
            processing_config[key] = value

    return processing_config


def create_default_pipeline_config() -> Dict[str, Any]:
    """
    创建默认的Pipeline配置

    Returns:
        默认Pipeline配置字典
    """
    return {
        'project_id': f'default_{int(datetime.now().timestamp())}',
        'name': '默认项目',
        'description': '系统默认生成的项目配置',
        'domain': 'tech',
        'project_dir': '.',
        'images_folder': 'images',
        'audio_folder': 'audio',
        'text_folder': 'text',
        'subtitles_folder': 'subtitles',
        'output_folder': 'output',
        'config': {
            'video_width': 1080,
            'video_height': 1920,
            'fps': 24,
            'use_edge_tts': False,
            'use_bgm': True,
            'enable_effects': True,
            'quality_preset': 'standard'
        }
    }


def validate_and_fix_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    验证并修复配置

    Args:
        config: 输入配置字典

    Returns:
        验证和修复后的配置字典
    """
    try:
        # 使用Pipeline验证
        validation_result = validate_project_config(config)

        if not validation_result['valid']:
            logger.warning("配置验证失败，尝试自动修复")

            # 尝试自动修复
            fixed_config = config.copy()

            # 修复必需字段
            if 'project_id' not in fixed_config:
                fixed_config['project_id'] = f'auto_fixed_{int(datetime.now().timestamp())}'

            if 'name' not in fixed_config:
                fixed_config['name'] = '自动修复的项目'

            if 'domain' not in fixed_config:
                fixed_config['domain'] = 'tech'

            if 'config' not in fixed_config:
                fixed_config['config'] = {}

            # 再次验证
            validation_result = validate_project_config(fixed_config)

            if validation_result['valid']:
                logger.info("配置自动修复成功")
                return fixed_config
            else:
                logger.error("配置自动修复失败，使用默认配置")
                return create_default_pipeline_config()

        # 记录警告
        for warning in validation_result['warnings']:
            logger.warning(f"配置警告: {warning}")

        return config

    except Exception as e:
        logger.error(f"配置验证失败: {e}")
        return create_default_pipeline_config()


def save_pipeline_config(config: Dict[str, Any], config_file: str = "config.json"):
    """
    保存Pipeline配置到文件

    Args:
        config: 配置字典
        config_file: 配置文件路径
    """
    try:
        # 验证配置
        validated_config = validate_and_fix_config(config)

        # 备份原文件
        if os.path.exists(config_file):
            backup_file = f"{config_file}.backup_{int(datetime.now().timestamp())}"
            import shutil
            shutil.copy2(config_file, backup_file)
            logger.info(f"原配置已备份到: {backup_file}")

        # 保存新配置
        with open(config_file, 'w', encoding='utf-8') as f:
            json.dump(validated_config, f, indent=2, ensure_ascii=False)

        # 清理缓存
        update_config_cache(config_file)

        logger.info(f"Pipeline配置已保存到: {config_file}")

    except Exception as e:
        logger.error(f"保存Pipeline配置失败: {e}")
        raise


def create_project_config_wrapper(config_data: Dict[str, Any]) -> ProjectConfig:
    """
    创建ProjectConfig对象的包装函数

    Args:
        config_data: 配置数据字典

    Returns:
        ProjectConfig对象
    """
    try:
        # 确保是Pipeline格式
        if 'project_id' not in config_data:
            config_data = convert_legacy_to_pipeline_config(config_data)

        # 验证配置
        config_data = validate_and_fix_config(config_data)

        # 创建ProjectConfig对象
        return create_project_config_from_dict(config_data)

    except Exception as e:
        logger.error(f"创建ProjectConfig对象失败: {e}")
        default_config = create_default_pipeline_config()
        return create_project_config_from_dict(default_config)