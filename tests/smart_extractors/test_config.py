#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
智能提取器配置测试
测试配置数据类和加载/保存功能
"""

import pytest
import json
import sys
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from smart_extractors.config import (
    SmolVLM2Config,
    FunClipConfig,
    FusionConfig,
    VRAMConfig,
    CacheConfig,
    SmartExtractorConfig,
    load_config,
    save_config,
    get_default_config,
)


class TestSmolVLM2Config:
    """SmolVLM2配置测试"""

    def test_default_values(self):
        """测试默认值"""
        config = SmolVLM2Config()

        assert config.enabled is True
        assert config.model_id == "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
        assert config.quantization == "fp16"
        assert config.max_frames == 16
        assert config.frame_interval == 1.0
        assert config.batch_size == 1
        assert config.enable_flash_attention is True
        assert config.device == "auto"
        assert len(config.default_queries) > 0

    def test_custom_values(self):
        """测试自定义值"""
        config = SmolVLM2Config(
            enabled=False,
            quantization="int8",
            max_frames=8
        )

        assert config.enabled is False
        assert config.quantization == "int8"
        assert config.max_frames == 8


class TestFunClipConfig:
    """FunClip配置测试"""

    def test_default_values(self):
        """测试默认值"""
        config = FunClipConfig()

        assert config.enabled is True
        assert config.asr_model == "paraformer-large"
        assert config.asr_language == "zh"
        assert config.llm_mode == "api"
        assert config.llm_api_url == "http://localhost:11434/api/generate"

    def test_llm_modes(self):
        """测试LLM模式"""
        api_config = FunClipConfig(llm_mode="api")
        local_config = FunClipConfig(llm_mode="local")

        assert api_config.llm_mode == "api"
        assert local_config.llm_mode == "local"


class TestFusionConfig:
    """融合配置测试"""

    def test_default_weights(self):
        """测试默认权重"""
        config = FusionConfig()

        assert config.smolvlm_weight == 0.6
        assert config.funclip_weight == 0.4
        assert config.smolvlm_weight + config.funclip_weight == 1.0

    def test_custom_weights(self):
        """测试自定义权重"""
        config = FusionConfig(
            smolvlm_weight=0.7,
            funclip_weight=0.3
        )

        assert config.smolvlm_weight == 0.7
        assert config.funclip_weight == 0.3


class TestVRAMConfig:
    """显存配置测试"""

    def test_default_values(self):
        """测试默认值"""
        config = VRAMConfig()

        assert config.limit_mb == 7500
        assert config.auto_detect is True
        assert config.safety_margin_mb == 256
        assert config.allow_cpu_fallback is True


class TestSmartExtractorConfig:
    """总配置测试"""

    def test_default_config(self):
        """测试默认配置"""
        config = SmartExtractorConfig()

        assert config.enabled is True
        assert 'smolvlm' in config.enabled_extractors
        assert 'funclip' in config.enabled_extractors
        assert config.execution_mode == "sequential"
        assert isinstance(config.smolvlm, SmolVLM2Config)
        assert isinstance(config.funclip, FunClipConfig)
        assert isinstance(config.fusion, FusionConfig)
        assert isinstance(config.vram, VRAMConfig)

    def test_to_dict(self):
        """测试转换为字典"""
        config = SmartExtractorConfig()
        data = config.to_dict()

        assert isinstance(data, dict)
        assert 'enabled' in data
        assert 'smolvlm' in data
        assert 'funclip' in data
        assert 'fusion' in data
        assert 'vram' in data

    def test_from_dict(self):
        """测试从字典创建"""
        data = {
            'enabled': False,
            'execution_mode': 'parallel',
            'smolvlm': {
                'enabled': False,
                'max_frames': 8
            },
            'funclip': {
                'llm_mode': 'local'
            }
        }

        config = SmartExtractorConfig.from_dict(data)

        assert config.enabled is False
        assert config.execution_mode == 'parallel'
        assert config.smolvlm.enabled is False
        assert config.smolvlm.max_frames == 8
        assert config.funclip.llm_mode == 'local'

    def test_validate_valid_config(self):
        """测试验证有效配置"""
        config = SmartExtractorConfig()
        errors = config.validate()

        assert len(errors) == 0

    def test_validate_invalid_weights(self):
        """测试验证无效权重"""
        config = SmartExtractorConfig()
        config.fusion.smolvlm_weight = 0.8
        config.fusion.funclip_weight = 0.8  # 总和1.6

        errors = config.validate()

        assert len(errors) > 0
        assert any("权重" in e for e in errors)

    def test_validate_invalid_vram(self):
        """测试验证无效显存"""
        config = SmartExtractorConfig()
        config.vram.limit_mb = 1000  # 太低

        errors = config.validate()

        assert len(errors) > 0
        assert any("显存" in e for e in errors)

    def test_validate_invalid_quantization(self):
        """测试验证无效量化"""
        config = SmartExtractorConfig()
        config.smolvlm.quantization = "invalid"

        errors = config.validate()

        assert len(errors) > 0
        assert any("量化" in e for e in errors)


class TestConfigIO:
    """配置加载保存测试"""

    def test_get_default_config(self):
        """测试获取默认配置"""
        config = get_default_config()

        assert isinstance(config, SmartExtractorConfig)
        assert config.enabled is True

    def test_save_and_load_config(self):
        """测试保存和加载配置"""
        config = SmartExtractorConfig()
        config.smolvlm.max_frames = 32  # 修改一个值

        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            temp_path = f.name

        try:
            # 保存
            success = save_config(config, temp_path)
            assert success is True

            # 加载
            loaded_config = load_config(temp_path)

            assert loaded_config.smolvlm.max_frames == 32
            assert loaded_config.enabled == config.enabled

        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_load_config_file_not_found(self):
        """测试加载不存在的配置文件"""
        config = load_config("/nonexistent/path/config.json")

        # 应该返回默认配置
        assert isinstance(config, SmartExtractorConfig)
        assert config.enabled is True

    def test_load_config_with_smart_extraction_key(self):
        """测试加载带smart_extraction键的配置"""
        data = {
            'smart_extraction': {
                'enabled': False,
                'smolvlm': {
                    'max_frames': 24
                }
            }
        }

        with tempfile.NamedTemporaryFile(suffix='.json', delete=False, mode='w') as f:
            json.dump(data, f)
            temp_path = f.name

        try:
            config = load_config(temp_path)

            assert config.enabled is False
            assert config.smolvlm.max_frames == 24

        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)


class TestDefaultConfigFile:
    """默认配置文件测试"""

    def test_default_config_json_exists(self):
        """测试默认配置JSON文件存在"""
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            'smart_extractors', 'config', 'default_config.json'
        )

        assert os.path.exists(config_path)

    def test_default_config_json_valid(self):
        """测试默认配置JSON有效"""
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            'smart_extractors', 'config', 'default_config.json'
        )

        with open(config_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        assert 'smart_extraction' in data
        assert 'smolvlm' in data['smart_extraction']
        assert 'funclip' in data['smart_extraction']
        assert 'fusion' in data['smart_extraction']
        assert 'vram' in data['smart_extraction']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
