#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
模型生命周期管理器
统一管理AI模型的加载、卸载和切换
"""

import gc
import threading
import time
from typing import Dict, Any, Optional, Callable, List
from dataclasses import dataclass, field
from enum import Enum

from .vram_allocator import VRAMAllocator, get_vram_allocator, AllocationStatus

# 尝试导入torch
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# 导入项目日志
try:
    from logger_config import get_logger
    logger = get_logger(__name__)
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


class ModelState(Enum):
    """模型状态"""
    UNREGISTERED = "unregistered"
    REGISTERED = "registered"
    LOADING = "loading"
    LOADED = "loaded"
    UNLOADING = "unloading"
    ERROR = "error"


@dataclass
class ModelConfig:
    """模型配置"""
    name: str                                  # 模型唯一名称
    vram_mb: int                               # 显存需求（MB）
    loader: Callable[[], Any]                  # 加载函数
    unloader: Optional[Callable[[Any], None]] = None  # 卸载函数
    fallback_loader: Optional[Callable[[], Any]] = None  # 降级加载函数
    fallback_vram_mb: int = 0                  # 降级显存需求
    priority: int = 0                          # 优先级
    preload: bool = False                      # 是否预加载
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LoadedModel:
    """已加载模型信息"""
    config: ModelConfig
    instance: Any
    state: ModelState
    load_time: float
    is_fallback: bool = False
    actual_vram_mb: int = 0


class ModelManager:
    """
    模型生命周期管理器

    功能：
    - 注册和管理多个AI模型
    - 显存感知的自动加载/卸载
    - 降级策略支持
    - 并发安全
    """

    def __init__(self, vram_allocator: VRAMAllocator = None):
        """
        初始化模型管理器

        Args:
            vram_allocator: 显存分配器，None则使用全局单例
        """
        self._allocator = vram_allocator or get_vram_allocator()
        self._configs: Dict[str, ModelConfig] = {}
        self._loaded: Dict[str, LoadedModel] = {}
        self._lock = threading.RLock()

        logger.info(f"ModelManager初始化: 显存预算={self._allocator.budget_mb}MB")

    @property
    def loaded_models(self) -> Dict[str, 'LoadedModel']:
        """已加载的模型"""
        return self._loaded.copy()

    @property
    def model_configs(self) -> Dict[str, 'ModelConfig']:
        """注册的模型配置"""
        return self._configs.copy()

    def register(self, config: ModelConfig) -> bool:
        """
        注册模型

        Args:
            config: 模型配置

        Returns:
            是否注册成功
        """
        with self._lock:
            if config.name in self._configs:
                logger.warning(f"模型 {config.name} 已注册，将覆盖")

            self._configs[config.name] = config
            logger.info(f"注册模型: {config.name} (需要 {config.vram_mb}MB)")
            return True

    def register_simple(self, name: str, vram_mb: int,
                        loader: Callable[[], Any],
                        unloader: Callable[[Any], None] = None,
                        priority: int = 0) -> bool:
        """
        简化注册

        Args:
            name: 模型名称
            vram_mb: 显存需求
            loader: 加载函数
            unloader: 卸载函数
            priority: 优先级

        Returns:
            是否注册成功
        """
        config = ModelConfig(
            name=name,
            vram_mb=vram_mb,
            loader=loader,
            unloader=unloader,
            priority=priority
        )
        return self.register(config)

    def is_registered(self, name: str) -> bool:
        """检查模型是否已注册"""
        return name in self._configs

    def is_loaded(self, name: str) -> bool:
        """检查模型是否已加载"""
        return name in self._loaded and self._loaded[name].state == ModelState.LOADED

    def get_state(self, name: str) -> ModelState:
        """
        获取模型状态

        Args:
            name: 模型名称

        Returns:
            模型状态
        """
        with self._lock:
            if name in self._loaded:
                return self._loaded[name].state
            elif name in self._configs:
                return ModelState.REGISTERED
            else:
                return ModelState.UNREGISTERED

    def get_model(self, name: str) -> Optional[Any]:
        """
        获取模型实例

        Args:
            name: 模型名称

        Returns:
            模型实例，未加载返回None
        """
        with self._lock:
            if name in self._loaded and self._loaded[name].state == ModelState.LOADED:
                return self._loaded[name].instance
            return None

    def load(self, name: str, force_reload: bool = False) -> Optional[Any]:
        """
        加载模型

        Args:
            name: 模型名称
            force_reload: 是否强制重新加载

        Returns:
            模型实例，失败返回None
        """
        with self._lock:
            # 检查是否已注册
            if name not in self._configs:
                logger.error(f"模型 {name} 未注册")
                return None

            config = self._configs[name]

            # 检查是否已加载
            if not force_reload and self.is_loaded(name):
                logger.debug(f"模型 {name} 已加载，返回缓存实例")
                return self._loaded[name].instance

            # 如果强制重新加载，先卸载
            if force_reload and self.is_loaded(name):
                self.unload(name)

            # 尝试分配显存
            status, allocated = self._allocator.request_allocation(
                name, config.vram_mb, config.priority
            )

            if status == AllocationStatus.INSUFFICIENT_VRAM:
                # 尝试释放其他模型
                freed = self._free_vram_for(config.vram_mb)
                if freed:
                    status, allocated = self._allocator.request_allocation(
                        name, config.vram_mb, config.priority
                    )

            if status != AllocationStatus.SUCCESS:
                # 尝试降级加载
                if config.fallback_loader and config.fallback_vram_mb > 0:
                    logger.warning(f"尝试降级加载 {name}")
                    return self._load_fallback(name, config)
                else:
                    logger.error(f"无法加载 {name}: 显存不足")
                    return None

            # 执行加载
            return self._execute_load(name, config, is_fallback=False)

    def _load_fallback(self, name: str, config: ModelConfig) -> Optional[Any]:
        """降级加载"""
        status, allocated = self._allocator.request_allocation(
            f"{name}_fallback", config.fallback_vram_mb, config.priority
        )

        if status != AllocationStatus.SUCCESS:
            logger.error(f"降级加载 {name} 失败: 显存不足")
            return None

        try:
            logger.info(f"降级加载 {name}...")
            start_time = time.time()

            instance = config.fallback_loader()

            load_time = time.time() - start_time

            self._loaded[name] = LoadedModel(
                config=config,
                instance=instance,
                state=ModelState.LOADED,
                load_time=load_time,
                is_fallback=True,
                actual_vram_mb=config.fallback_vram_mb
            )

            logger.info(f"降级加载 {name} 成功 ({load_time:.2f}s)")
            return instance

        except Exception as e:
            logger.error(f"降级加载 {name} 失败: {e}")
            self._allocator.release_allocation(f"{name}_fallback")
            return None

    def _execute_load(self, name: str, config: ModelConfig,
                      is_fallback: bool = False) -> Optional[Any]:
        """执行模型加载"""
        try:
            logger.info(f"加载模型 {name}...")
            start_time = time.time()

            # 更新状态
            if name in self._loaded:
                self._loaded[name].state = ModelState.LOADING
            else:
                self._loaded[name] = LoadedModel(
                    config=config,
                    instance=None,
                    state=ModelState.LOADING,
                    load_time=0
                )

            # 执行加载
            instance = config.loader()

            load_time = time.time() - start_time

            # 更新状态
            self._loaded[name].instance = instance
            self._loaded[name].state = ModelState.LOADED
            self._loaded[name].load_time = load_time
            self._loaded[name].is_fallback = is_fallback
            self._loaded[name].actual_vram_mb = config.vram_mb

            logger.info(f"模型 {name} 加载成功 ({load_time:.2f}s, {config.vram_mb}MB)")
            return instance

        except Exception as e:
            logger.error(f"加载模型 {name} 失败: {e}")
            self._loaded[name].state = ModelState.ERROR
            self._allocator.release_allocation(name)

            # 尝试降级
            if not is_fallback and config.fallback_loader:
                logger.warning(f"主加载失败，尝试降级加载 {name}")
                return self._load_fallback(name, config)

            return None

    def unload(self, name: str) -> bool:
        """
        卸载模型

        Args:
            name: 模型名称

        Returns:
            是否卸载成功
        """
        with self._lock:
            if name not in self._loaded:
                logger.warning(f"模型 {name} 未加载")
                return False

            loaded = self._loaded[name]

            if loaded.state == ModelState.UNLOADING:
                logger.warning(f"模型 {name} 正在卸载中")
                return False

            loaded.state = ModelState.UNLOADING

            try:
                # 执行自定义卸载
                if loaded.config.unloader and loaded.instance:
                    loaded.config.unloader(loaded.instance)

                # 释放引用
                loaded.instance = None

                # 释放显存分配
                alloc_name = f"{name}_fallback" if loaded.is_fallback else name
                self._allocator.release_allocation(alloc_name)

                # 强制清理
                if TORCH_AVAILABLE and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()

                # 移除记录
                del self._loaded[name]

                logger.info(f"模型 {name} 卸载成功")
                return True

            except Exception as e:
                logger.error(f"卸载模型 {name} 失败: {e}")
                loaded.state = ModelState.ERROR
                return False

    def unload_all(self) -> int:
        """
        卸载所有模型

        Returns:
            卸载的模型数量
        """
        with self._lock:
            names = list(self._loaded.keys())
            count = 0

            for name in names:
                if self.unload(name):
                    count += 1

            logger.info(f"卸载了 {count} 个模型")
            return count

    def _free_vram_for(self, required_mb: int) -> int:
        """
        释放显存以满足需求

        Args:
            required_mb: 需要的显存

        Returns:
            释放的显存量
        """
        available = self._allocator.get_available_vram()
        if available >= required_mb:
            return 0

        need_to_free = required_mb - available
        freed = 0

        # 按优先级从低到高排序已加载的模型
        loaded_by_priority = sorted(
            self._loaded.items(),
            key=lambda x: x[1].config.priority
        )

        for name, loaded in loaded_by_priority:
            if freed >= need_to_free:
                break

            vram = loaded.actual_vram_mb
            logger.info(f"释放低优先级模型 {name} 以获取 {vram}MB 显存")

            if self.unload(name):
                freed += vram

        return freed

    def get_loaded_models(self) -> List[str]:
        """获取已加载的模型列表"""
        with self._lock:
            return [name for name, m in self._loaded.items()
                    if m.state == ModelState.LOADED]

    def get_status(self) -> Dict[str, Any]:
        """获取管理器状态"""
        with self._lock:
            loaded_info = {}
            for name, model in self._loaded.items():
                loaded_info[name] = {
                    'state': model.state.value,
                    'vram_mb': model.actual_vram_mb,
                    'is_fallback': model.is_fallback,
                    'load_time': model.load_time
                }

            return {
                'registered_models': list(self._configs.keys()),
                'loaded_models': loaded_info,
                'allocator_status': self._allocator.get_allocation_summary()
            }


# 全局单例
_global_manager: Optional[ModelManager] = None
_manager_lock = threading.Lock()


def get_model_manager() -> ModelManager:
    """
    获取全局ModelManager单例

    Returns:
        ModelManager实例
    """
    global _global_manager

    with _manager_lock:
        if _global_manager is None:
            _global_manager = ModelManager()
        return _global_manager


def reset_model_manager() -> None:
    """重置全局模型管理器"""
    global _global_manager

    with _manager_lock:
        if _global_manager is not None:
            _global_manager.unload_all()
            _global_manager = None
