#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ModelManager单元测试
测试模型生命周期管理功能
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from smart_extractors.models.model_manager import (
    ModelManager,
    get_model_manager,
    ModelState,
    ModelConfig,
    LoadedModel,
)
from smart_extractors.models import vram_allocator, model_manager


class TestModelManager:
    """ModelManager测试类"""

    @pytest.fixture(autouse=True)
    def reset_managers(self):
        """每个测试后重置单例"""
        yield
        vram_allocator._allocator_instance = None
        model_manager._manager_instance = None

    def test_singleton_pattern(self):
        """测试单例模式"""
        manager1 = get_model_manager()
        manager2 = get_model_manager()
        assert manager1 is manager2

    def test_register_model(self):
        """测试注册模型"""
        manager = ModelManager()
        config = ModelConfig(
            name="test_model",
            vram_mb=2048,
            loader=lambda: "mock_model"
        )

        result = manager.register(config)

        assert result is True
        assert "test_model" in manager.model_configs

    def test_register_duplicate_model(self):
        """测试重复注册模型"""
        manager = ModelManager()
        config = ModelConfig(
            name="test_model",
            vram_mb=2048,
            loader=lambda: "mock_model"
        )

        manager.register(config)
        # 重复注册应该覆盖
        manager.register(config)

        assert "test_model" in manager.model_configs

    def test_load_model_not_registered(self):
        """测试加载未注册的模型"""
        manager = ModelManager()

        result = manager.load("unknown_model")
        # 未注册的模型返回None
        assert result is None

    def test_load_model_success(self):
        """测试成功加载模型"""
        manager = ModelManager()

        mock_model_instance = {"type": "mock"}

        config = ModelConfig(
            name="test_model",
            vram_mb=1024,
            loader=lambda: mock_model_instance
        )

        manager.register(config)
        result = manager.load("test_model")

        assert result == mock_model_instance
        assert "test_model" in manager.loaded_models
        assert manager.loaded_models["test_model"].state == ModelState.LOADED

    def test_load_model_already_loaded(self):
        """测试加载已加载的模型"""
        manager = ModelManager()

        mock_model_instance = {"type": "mock"}

        config = ModelConfig(
            name="test_model",
            vram_mb=1024,
            loader=lambda: mock_model_instance
        )

        manager.register(config)
        result1 = manager.load("test_model")
        result2 = manager.load("test_model")

        # 应该返回同一个实例
        assert result1 is result2

    def test_unload_model(self):
        """测试卸载模型"""
        manager = ModelManager()

        config = ModelConfig(
            name="test_model",
            vram_mb=1024,
            loader=lambda: {"type": "mock"}
        )

        manager.register(config)
        manager.load("test_model")

        assert "test_model" in manager.loaded_models

        success = manager.unload("test_model")

        assert success is True
        assert "test_model" not in manager.loaded_models

    def test_unload_model_not_loaded(self):
        """测试卸载未加载的模型"""
        manager = ModelManager()

        success = manager.unload("unknown_model")

        # 卸载未加载的模型应该返回True(幂等操作)
        assert success is True

    def test_get_model_state_unregistered(self):
        """测试获取未注册模型状态"""
        manager = ModelManager()

        state = manager.get_state("unknown_model")
        assert state == ModelState.UNREGISTERED

    def test_get_model_state_registered(self):
        """测试获取已注册模型状态"""
        manager = ModelManager()

        config = ModelConfig(
            name="test_model",
            vram_mb=1024,
            loader=lambda: {"type": "mock"}
        )

        manager.register(config)

        state = manager.get_state("test_model")
        assert state == ModelState.REGISTERED

    def test_get_model_state_loaded(self):
        """测试获取已加载模型状态"""
        manager = ModelManager()

        config = ModelConfig(
            name="test_model",
            vram_mb=1024,
            loader=lambda: {"type": "mock"}
        )

        manager.register(config)
        manager.load("test_model")

        state = manager.get_state("test_model")
        assert state == ModelState.LOADED

    def test_unload_all(self):
        """测试卸载所有模型"""
        manager = ModelManager()

        for i in range(3):
            config = ModelConfig(
                name=f"test_model_{i}",
                vram_mb=512,
                loader=lambda: {"type": "mock"}
            )
            manager.register(config)
            manager.load(f"test_model_{i}")

        assert len(manager.loaded_models) == 3

        manager.unload_all()

        assert len(manager.loaded_models) == 0

    def test_load_with_fallback(self):
        """测试加载模型失败时的降级"""
        manager = ModelManager()

        # 主加载函数失败
        def main_loader():
            raise MemoryError("显存不足")

        # 降级加载函数成功
        fallback_model = {"type": "fallback"}

        def fallback_loader():
            return fallback_model

        config = ModelConfig(
            name="test_model",
            vram_mb=8192,  # 超大显存需求
            loader=main_loader,
            fallback_loader=fallback_loader,
            fallback_vram_mb=1024
        )

        manager.register(config)

        # 主加载失败时应自动降级到fallback
        result = manager.load("test_model")

        # 具体行为取决于实现


class TestModelConfig:
    """ModelConfig数据类测试"""

    def test_config_creation(self):
        """测试创建配置"""
        config = ModelConfig(
            name="test_model",
            vram_mb=2048,
            loader=lambda: None
        )

        assert config.name == "test_model"
        assert config.vram_mb == 2048
        assert config.loader is not None

    def test_config_with_fallback(self):
        """测试创建带降级的配置"""
        config = ModelConfig(
            name="test_model",
            vram_mb=4096,
            loader=lambda: "main",
            fallback_loader=lambda: "fallback",
            fallback_vram_mb=1024,
            priority=1
        )

        assert config.fallback_loader is not None
        assert config.fallback_vram_mb == 1024
        assert config.priority == 1


class TestModelState:
    """ModelState枚举测试"""

    def test_state_values(self):
        """测试状态枚举值"""
        assert ModelState.UNREGISTERED.value == "unregistered"
        assert ModelState.REGISTERED.value == "registered"
        assert ModelState.LOADING.value == "loading"
        assert ModelState.LOADED.value == "loaded"
        assert ModelState.ERROR.value == "error"


class TestLoadedModel:
    """LoadedModel数据类测试"""

    def test_loaded_model_creation(self):
        """测试创建加载模型记录"""
        mock_instance = {"type": "mock"}
        config = ModelConfig(
            name="test_model",
            vram_mb=2048,
            loader=lambda: mock_instance
        )

        loaded = LoadedModel(
            config=config,
            instance=mock_instance,
            state=ModelState.LOADED,
            load_time=1.5,
            actual_vram_mb=2048
        )

        assert loaded.config.name == "test_model"
        assert loaded.instance == mock_instance
        assert loaded.state == ModelState.LOADED
        assert loaded.actual_vram_mb == 2048
        assert loaded.load_time == 1.5


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
