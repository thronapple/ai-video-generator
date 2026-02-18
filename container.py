#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
依赖注入容器
提供组件的依赖管理和注入功能，解耦组件依赖关系
"""

import inspect
from typing import Dict, Any, Type, Callable, Optional, TypeVar, Union
from abc import ABC, abstractmethod
import threading
from contextlib import contextmanager

from logger_config import get_logger

logger = get_logger(__name__)

T = TypeVar('T')


class DIContainer:
    """依赖注入容器"""

    def __init__(self):
        self._services: Dict[str, Any] = {}
        self._factories: Dict[str, Callable] = {}
        self._singletons: Dict[str, Any] = {}
        self._scoped: Dict[str, Any] = {}
        self._lock = threading.RLock()
        self._scope_stack = []

    def register_singleton(self, name: str, factory: Callable[[], T]) -> 'DIContainer':
        """
        注册单例服务

        Args:
            name: 服务名称
            factory: 工厂函数

        Returns:
            自身实例，支持链式调用
        """
        with self._lock:
            self._factories[name] = factory
            self._services[name] = 'singleton'
            logger.debug(f"注册单例服务: {name}")
        return self

    def register_transient(self, name: str, factory: Callable[[], T]) -> 'DIContainer':
        """
        注册瞬态服务（每次获取都创建新实例）

        Args:
            name: 服务名称
            factory: 工厂函数

        Returns:
            自身实例，支持链式调用
        """
        with self._lock:
            self._factories[name] = factory
            self._services[name] = 'transient'
            logger.debug(f"注册瞬态服务: {name}")
        return self

    def register_scoped(self, name: str, factory: Callable[[], T]) -> 'DIContainer':
        """
        注册作用域服务（在同一作用域内复用）

        Args:
            name: 服务名称
            factory: 工厂函数

        Returns:
            自身实例，支持链式调用
        """
        with self._lock:
            self._factories[name] = factory
            self._services[name] = 'scoped'
            logger.debug(f"注册作用域服务: {name}")
        return self

    def register_instance(self, name: str, instance: T) -> 'DIContainer':
        """
        注册实例（直接注册已创建的实例）

        Args:
            name: 服务名称
            instance: 服务实例

        Returns:
            自身实例，支持链式调用
        """
        with self._lock:
            self._singletons[name] = instance
            self._services[name] = 'instance'
            logger.debug(f"注册实例服务: {name}")
        return self

    def register_class(self, name: str, cls: Type[T], *args, **kwargs) -> 'DIContainer':
        """
        注册类（自动创建工厂函数）

        Args:
            name: 服务名称
            cls: 类型
            *args: 构造参数
            **kwargs: 构造关键字参数

        Returns:
            自身实例，支持链式调用
        """
        def factory():
            return cls(*args, **kwargs)

        return self.register_singleton(name, factory)

    def get(self, name: str) -> Any:
        """
        获取服务实例

        Args:
            name: 服务名称

        Returns:
            服务实例

        Raises:
            KeyError: 服务未注册
        """
        if name not in self._services:
            raise KeyError(f"服务未注册: {name}")

        service_type = self._services[name]

        if service_type == 'instance':
            return self._singletons[name]

        elif service_type == 'singleton':
            if name not in self._singletons:
                with self._lock:
                    if name not in self._singletons:  # 双重检查
                        logger.debug(f"创建单例服务: {name}")
                        self._singletons[name] = self._factories[name]()
            return self._singletons[name]

        elif service_type == 'transient':
            logger.debug(f"创建瞬态服务: {name}")
            return self._factories[name]()

        elif service_type == 'scoped':
            scope_key = id(threading.current_thread()) if self._scope_stack else 'global'
            scoped_key = f"{scope_key}:{name}"

            if scoped_key not in self._scoped:
                logger.debug(f"创建作用域服务: {name}")
                self._scoped[scoped_key] = self._factories[name]()
            return self._scoped[scoped_key]

        else:
            raise ValueError(f"未知的服务类型: {service_type}")

    def try_get(self, name: str, default: T = None) -> Optional[T]:
        """
        尝试获取服务实例，如果不存在返回默认值

        Args:
            name: 服务名称
            default: 默认值

        Returns:
            服务实例或默认值
        """
        try:
            return self.get(name)
        except KeyError:
            return default

    def contains(self, name: str) -> bool:
        """
        检查服务是否已注册

        Args:
            name: 服务名称

        Returns:
            是否已注册
        """
        return name in self._services

    def remove(self, name: str) -> bool:
        """
        移除服务注册

        Args:
            name: 服务名称

        Returns:
            是否成功移除
        """
        if name not in self._services:
            return False

        with self._lock:
            del self._services[name]
            if name in self._factories:
                del self._factories[name]
            if name in self._singletons:
                del self._singletons[name]

            # 清理作用域实例
            scoped_keys = [k for k in self._scoped.keys() if k.endswith(f":{name}")]
            for key in scoped_keys:
                del self._scoped[key]

            logger.debug(f"移除服务: {name}")
        return True

    @contextmanager
    def scope(self):
        """
        创建作用域上下文

        Usage:
            with container.scope():
                service = container.get('scoped_service')
        """
        scope_id = id(threading.current_thread())
        self._scope_stack.append(scope_id)
        try:
            yield
        finally:
            self._scope_stack.pop()
            # 清理当前作用域的实例
            scope_keys = [k for k in self._scoped.keys() if k.startswith(f"{scope_id}:")]
            for key in scope_keys:
                del self._scoped[key]

    def auto_wire(self, func: Callable) -> Callable:
        """
        自动装配装饰器，自动注入函数参数

        Args:
            func: 要装配的函数

        Returns:
            装配后的函数
        """
        sig = inspect.signature(func)

        def wrapper(*args, **kwargs):
            # 获取函数参数信息
            bound = sig.bind_partial(*args, **kwargs)
            bound.apply_defaults()

            # 自动注入缺失的参数
            for param_name, param in sig.parameters.items():
                if param_name not in bound.arguments:
                    if self.contains(param_name):
                        bound.arguments[param_name] = self.get(param_name)
                    elif param.annotation != param.empty and hasattr(param.annotation, '__name__'):
                        # 尝试根据类型注解获取服务
                        type_name = param.annotation.__name__
                        if self.contains(type_name):
                            bound.arguments[param_name] = self.get(type_name)

            return func(*bound.args, **bound.kwargs)

        return wrapper

    def clear(self):
        """清理所有注册的服务"""
        with self._lock:
            self._services.clear()
            self._factories.clear()
            self._singletons.clear()
            self._scoped.clear()
            logger.debug("清理所有服务")

    def get_service_info(self) -> Dict[str, Dict[str, Any]]:
        """
        获取所有服务的信息

        Returns:
            服务信息字典
        """
        info = {}
        for name, service_type in self._services.items():
            info[name] = {
                'type': service_type,
                'is_singleton_created': name in self._singletons,
                'has_factory': name in self._factories
            }
        return info


class ServiceRegistry:
    """服务注册表，提供更高级的服务管理功能"""

    def __init__(self, container: DIContainer):
        self.container = container
        self._interfaces: Dict[Type, str] = {}

    def register_for_interface(self, interface: Type[T], implementation: Type[T], name: Optional[str] = None) -> 'ServiceRegistry':
        """
        为接口注册实现

        Args:
            interface: 接口类型
            implementation: 实现类型
            name: 服务名称，默认使用接口名称

        Returns:
            自身实例，支持链式调用
        """
        service_name = name or interface.__name__
        self.container.register_class(service_name, implementation)
        self._interfaces[interface] = service_name
        logger.debug(f"为接口 {interface.__name__} 注册实现: {implementation.__name__}")
        return self

    def get_implementation(self, interface: Type[T]) -> T:
        """
        根据接口获取实现实例

        Args:
            interface: 接口类型

        Returns:
            实现实例
        """
        if interface not in self._interfaces:
            raise KeyError(f"接口未注册: {interface.__name__}")

        service_name = self._interfaces[interface]
        return self.container.get(service_name)


# 全局容器实例
_global_container = DIContainer()
_service_registry = ServiceRegistry(_global_container)


def get_container() -> DIContainer:
    """获取全局依赖注入容器"""
    return _global_container


def get_service_registry() -> ServiceRegistry:
    """获取全局服务注册表"""
    return _service_registry


def inject(name: str):
    """
    依赖注入装饰器

    Args:
        name: 服务名称
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            service = _global_container.get(name)
            return func(service, *args, **kwargs)
        return wrapper
    return decorator


def auto_wire(func: Callable) -> Callable:
    """
    自动装配装饰器的全局版本

    Args:
        func: 要装配的函数

    Returns:
        装配后的函数
    """
    return _global_container.auto_wire(func)


# Pipeline组件的默认注册
def register_pipeline_services():
    """注册Pipeline架构的默认服务"""
    try:
        from pipeline.audio_stage import AudioProcessingStage
        from pipeline.subtitle_stage import SubtitleGenerationStage
        from pipeline.bgm_stage import BGMIntegrationStage
        from pipeline.video_stage import VideoCreationStage
        from pipeline.base import VideoGenerationPipeline

        container = get_container()

        # 注册Pipeline阶段
        container.register_class('AudioProcessingStage', AudioProcessingStage)
        container.register_class('SubtitleGenerationStage', SubtitleGenerationStage)
        container.register_class('BGMIntegrationStage', BGMIntegrationStage)
        container.register_class('VideoCreationStage', VideoCreationStage)

        # 注册主Pipeline
        container.register_class('VideoGenerationPipeline', VideoGenerationPipeline)

        logger.info("Pipeline服务已注册到依赖注入容器")

    except ImportError as e:
        logger.warning(f"Pipeline组件导入失败，跳过服务注册: {e}")


# 初始化默认服务
register_pipeline_services()