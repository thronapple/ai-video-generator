#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
智能提取器配置模块
定义配置数据类和加载/保存功能
"""

import os
import json
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional

# 导入项目日志
try:
    from logger_config import get_logger
    logger = get_logger(__name__)
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


@dataclass
class SmolVLM2Config:
    """SmolVLM2配置"""
    enabled: bool = True
    model_id: str = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
    quantization: str = "fp16"  # 'none', 'fp16', 'int8', 'auto'
    max_frames: int = 16
    frame_interval: float = 1.0  # 秒
    batch_size: int = 1
    enable_flash_attention: bool = True
    device: str = "auto"  # 'auto', 'cuda', 'cpu'
    default_queries: List[str] = field(default_factory=lambda: [
        "找出视频中的精彩时刻和关键场景",
        "识别视频中的重要转折点",
        "检测视频中的高潮和亮点"
    ])
    cache_embeddings: bool = True


@dataclass
class FunClipConfig:
    """FunClip配置"""
    enabled: bool = True
    asr_model: str = "paraformer-large"
    asr_language: str = "zh"
    asr_hotwords: List[str] = field(default_factory=list)
    chunk_length_s: int = 30
    timestamp_granularity: str = "word"  # 'word', 'segment'

    # LLM配置
    llm_mode: str = "api"  # 'api', 'local'
    llm_api_url: str = "http://localhost:11434/api/generate"
    llm_api_model: str = "qwen2.5:7b"
    llm_local_model: str = "qwen2.5:3b"

    # 分析配置
    analysis_prompt: str = """分析以下视频转录文本，找出其中的精彩时刻、重要内容和关键转折点。
请以JSON格式返回，包含以下字段：
- highlights: 精彩时刻列表，每个包含 start_time, end_time, description, confidence
"""


@dataclass
class FusionConfig:
    """结果融合配置"""
    enabled: bool = True
    smolvlm_weight: float = 0.6
    funclip_weight: float = 0.4
    overlap_threshold: float = 0.5  # 重叠度阈值
    min_confidence: float = 0.6
    merge_adjacent: bool = True
    adjacent_threshold_s: float = 2.0  # 相邻片段合并阈值（秒）


@dataclass
class VRAMConfig:
    """显存配置"""
    limit_mb: int = 7500  # 8GB GPU的可用预算
    auto_detect: bool = True
    safety_margin_mb: int = 256
    allow_cpu_fallback: bool = True
    cpu_thread_count: int = 4


@dataclass
class CacheConfig:
    """缓存配置"""
    enabled: bool = True
    dir: str = "cache/smart_extractors"
    max_size_mb: int = 1024
    ttl_hours: int = 24


@dataclass
class SmartExtractorConfig:
    """智能提取器总配置"""
    enabled: bool = True
    enabled_extractors: List[str] = field(default_factory=lambda: ['smolvlm', 'funclip'])
    execution_mode: str = "sequential"  # 'parallel', 'sequential', 'auto'

    # 子配置
    smolvlm: SmolVLM2Config = field(default_factory=SmolVLM2Config)
    funclip: FunClipConfig = field(default_factory=FunClipConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    vram: VRAMConfig = field(default_factory=VRAMConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SmartExtractorConfig':
        """从字典创建"""
        # 处理嵌套配置
        smolvlm_data = data.get('smolvlm', {})
        funclip_data = data.get('funclip', {})
        fusion_data = data.get('fusion', {})
        vram_data = data.get('vram', {})
        cache_data = data.get('cache', {})

        return cls(
            enabled=data.get('enabled', True),
            enabled_extractors=data.get('enabled_extractors', ['smolvlm', 'funclip']),
            execution_mode=data.get('execution_mode', 'sequential'),
            smolvlm=SmolVLM2Config(**smolvlm_data) if smolvlm_data else SmolVLM2Config(),
            funclip=FunClipConfig(**funclip_data) if funclip_data else FunClipConfig(),
            fusion=FusionConfig(**fusion_data) if fusion_data else FusionConfig(),
            vram=VRAMConfig(**vram_data) if vram_data else VRAMConfig(),
            cache=CacheConfig(**cache_data) if cache_data else CacheConfig(),
        )

    def validate(self) -> List[str]:
        """
        验证配置

        Returns:
            错误信息列表，空列表表示验证通过
        """
        errors = []

        # 验证权重
        total_weight = self.fusion.smolvlm_weight + self.fusion.funclip_weight
        if abs(total_weight - 1.0) > 0.01:
            errors.append(f"融合权重之和应为1.0，当前为{total_weight}")

        # 验证显存
        if self.vram.limit_mb < 2000:
            errors.append(f"显存限制太低: {self.vram.limit_mb}MB，至少需要2000MB")

        # 验证量化选项
        valid_quantizations = ['none', 'fp16', 'int8', 'auto']
        if self.smolvlm.quantization not in valid_quantizations:
            errors.append(f"无效的量化选项: {self.smolvlm.quantization}")

        # 验证LLM模式
        if self.funclip.llm_mode not in ['api', 'local']:
            errors.append(f"无效的LLM模式: {self.funclip.llm_mode}")

        return errors


def get_default_config() -> SmartExtractorConfig:
    """获取默认配置"""
    return SmartExtractorConfig()


def load_config(config_path: str = None) -> SmartExtractorConfig:
    """
    加载配置

    Args:
        config_path: 配置文件路径，None则使用默认路径

    Returns:
        配置对象
    """
    if config_path is None:
        # 查找默认配置文件
        possible_paths = [
            'smart_extractors/config/default_config.json',
            'config/smart_extractor_config.json',
            'smart_extractor_config.json',
        ]
        for path in possible_paths:
            if os.path.exists(path):
                config_path = path
                break

    if config_path and os.path.exists(config_path):
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 如果有smart_extraction键，使用其值
            if 'smart_extraction' in data:
                data = data['smart_extraction']

            config = SmartExtractorConfig.from_dict(data)
            logger.info(f"加载配置: {config_path}")
            return config

        except Exception as e:
            logger.warning(f"加载配置失败: {e}，使用默认配置")

    return get_default_config()


def save_config(config: SmartExtractorConfig, config_path: str) -> bool:
    """
    保存配置

    Args:
        config: 配置对象
        config_path: 保存路径

    Returns:
        是否保存成功
    """
    try:
        # 确保目录存在
        os.makedirs(os.path.dirname(os.path.abspath(config_path)), exist_ok=True)

        data = {'smart_extraction': config.to_dict()}

        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"保存配置: {config_path}")
        return True

    except Exception as e:
        logger.error(f"保存配置失败: {e}")
        return False
