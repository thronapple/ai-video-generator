#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
依赖注入容器测试
测试DIContainer的核心功能和服务管理
"""

import os
import sys
import unittest
import threading
import time
from unittest.mock import Mock, patch

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from container import DIContainer, ServiceRegistry, get_container, auto_wire, inject


class TestService:
    """测试服务类"""
    def __init__(self, value="test"):
        self.value = value
        self.created_at = time.time()

    def get_value(self):
        return self.value


class TestInterface:
    """测试接口"""
    pass


class TestImplementation(TestInterface):
    """测试实现"""
    def __init__(self):
        self.name = "TestImplementation"


class TestDIContainer(unittest.TestCase):
    """依赖注入容器测试类"""

    def setUp(self):
        """设置测试环境"""
        self.container = DIContainer()

    def tearDown(self):
        """清理测试环境"""
        self.container.clear()

    def test_container_initialization(self):
        """测试容器初始化"""
        self.assertIsNotNone(self.container)
        self.assertEqual(len(self.container._services), 0)

    def test_register_singleton(self):
        """测试单例服务注册"""
        def factory():
            return TestService("singleton")

        result = self.container.register_singleton("test_service", factory)

        # 验证链式调用
        self.assertIs(result, self.container)

        # 验证注册成功
        self.assertTrue(self.container.contains("test_service"))
        self.assertEqual(self.container._services["test_service"], "singleton")

    def test_register_transient(self):
        """测试瞬态服务注册"""
        def factory():
            return TestService("transient")

        self.container.register_transient("test_service", factory)

        self.assertTrue(self.container.contains("test_service"))
        self.assertEqual(self.container._services["test_service"], "transient")

    def test_register_scoped(self):
        """测试作用域服务注册"""
        def factory():
            return TestService("scoped")

        self.container.register_scoped("test_service", factory)

        self.assertTrue(self.container.contains("test_service"))
        self.assertEqual(self.container._services["test_service"], "scoped")

    def test_register_instance(self):
        """测试实例注册"""
        instance = TestService("instance")
        self.container.register_instance("test_service", instance)

        self.assertTrue(self.container.contains("test_service"))
        self.assertEqual(self.container._services["test_service"], "instance")

    def test_register_class(self):
        """测试类注册"""
        self.container.register_class("test_service", TestService, "class_value")

        self.assertTrue(self.container.contains("test_service"))
        self.assertEqual(self.container._services["test_service"], "singleton")

    def test_get_singleton_service(self):
        """测试获取单例服务"""
        def factory():
            return TestService("singleton")

        self.container.register_singleton("test_service", factory)

        # 获取两次服务
        service1 = self.container.get("test_service")
        service2 = self.container.get("test_service")

        # 验证是同一个实例
        self.assertIs(service1, service2)
        self.assertEqual(service1.value, "singleton")

    def test_get_transient_service(self):
        """测试获取瞬态服务"""
        def factory():
            return TestService("transient")

        self.container.register_transient("test_service", factory)

        # 获取两次服务
        service1 = self.container.get("test_service")
        service2 = self.container.get("test_service")

        # 验证是不同的实例
        self.assertIsNot(service1, service2)
        self.assertEqual(service1.value, "transient")
        self.assertEqual(service2.value, "transient")

    def test_get_scoped_service(self):
        """测试获取作用域服务"""
        def factory():
            return TestService("scoped")

        self.container.register_scoped("test_service", factory)

        with self.container.scope():
            # 在同一作用域内获取两次服务
            service1 = self.container.get("test_service")
            service2 = self.container.get("test_service")

            # 验证是同一个实例
            self.assertIs(service1, service2)

        with self.container.scope():
            # 在新作用域内获取服务
            service3 = self.container.get("test_service")

            # 验证是不同的实例
            self.assertIsNot(service1, service3)

    def test_get_instance_service(self):
        """测试获取实例服务"""
        instance = TestService("instance")
        self.container.register_instance("test_service", instance)

        retrieved_instance = self.container.get("test_service")

        self.assertIs(retrieved_instance, instance)

    def test_get_nonexistent_service(self):
        """测试获取不存在的服务"""
        with self.assertRaises(KeyError):
            self.container.get("nonexistent_service")

    def test_try_get_service(self):
        """测试尝试获取服务"""
        # 测试不存在的服务
        result = self.container.try_get("nonexistent_service", "default")
        self.assertEqual(result, "default")

        # 测试存在的服务
        instance = TestService("test")
        self.container.register_instance("test_service", instance)

        result = self.container.try_get("test_service")
        self.assertIs(result, instance)

    def test_remove_service(self):
        """测试移除服务"""
        def factory():
            return TestService("test")

        self.container.register_singleton("test_service", factory)
        self.assertTrue(self.container.contains("test_service"))

        # 移除服务
        result = self.container.remove("test_service")
        self.assertTrue(result)
        self.assertFalse(self.container.contains("test_service"))

        # 尝试移除不存在的服务
        result = self.container.remove("nonexistent_service")
        self.assertFalse(result)

    def test_scope_context_manager(self):
        """测试作用域上下文管理器"""
        def factory():
            return TestService("scoped")

        self.container.register_scoped("test_service", factory)

        # 测试作用域外获取
        service_outside = self.container.get("test_service")

        with self.container.scope():
            service_inside1 = self.container.get("test_service")
            service_inside2 = self.container.get("test_service")

            # 作用域内应该是同一个实例
            self.assertIs(service_inside1, service_inside2)

            # 作用域内外应该是不同实例
            self.assertIsNot(service_outside, service_inside1)

    def test_auto_wire_decorator(self):
        """测试自动装配装饰器"""
        self.container.register_instance("test_service", TestService("autowired"))

        @self.container.auto_wire
        def test_function(test_service: TestService):
            return test_service.value

        result = test_function()
        self.assertEqual(result, "autowired")

    def test_clear_container(self):
        """测试清理容器"""
        self.container.register_instance("service1", TestService("1"))
        self.container.register_instance("service2", TestService("2"))

        self.assertEqual(len(self.container._services), 2)

        self.container.clear()

        self.assertEqual(len(self.container._services), 0)
        self.assertEqual(len(self.container._singletons), 0)

    def test_get_service_info(self):
        """测试获取服务信息"""
        instance = TestService("test")
        self.container.register_instance("instance_service", instance)
        self.container.register_singleton("singleton_service", lambda: TestService("singleton"))

        info = self.container.get_service_info()

        self.assertIn("instance_service", info)
        self.assertIn("singleton_service", info)

        self.assertEqual(info["instance_service"]["type"], "instance")
        self.assertEqual(info["singleton_service"]["type"], "singleton")

    def test_thread_safety(self):
        """测试线程安全"""
        def factory():
            time.sleep(0.01)  # 模拟创建时间
            return TestService("thread_safe")

        self.container.register_singleton("thread_service", factory)

        results = []

        def get_service():
            service = self.container.get("thread_service")
            results.append(service)

        # 创建多个线程同时获取服务
        threads = [threading.Thread(target=get_service) for _ in range(10)]

        for thread in threads:
            thread.start()

        for thread in threads:
            thread.join()

        # 验证所有结果都是同一个实例
        first_service = results[0]
        for service in results:
            self.assertIs(service, first_service)

    def test_complex_dependency_chain(self):
        """测试复杂依赖链"""
        class ServiceA:
            def __init__(self):
                self.name = "A"

        class ServiceB:
            def __init__(self, service_a):
                self.service_a = service_a
                self.name = "B"

        class ServiceC:
            def __init__(self, service_b):
                self.service_b = service_b
                self.name = "C"

        # 注册服务
        self.container.register_singleton("ServiceA", lambda: ServiceA())
        self.container.register_singleton("ServiceB", lambda: ServiceB(self.container.get("ServiceA")))
        self.container.register_singleton("ServiceC", lambda: ServiceC(self.container.get("ServiceB")))

        # 获取顶层服务
        service_c = self.container.get("ServiceC")

        # 验证依赖链
        self.assertEqual(service_c.name, "C")
        self.assertEqual(service_c.service_b.name, "B")
        self.assertEqual(service_c.service_b.service_a.name, "A")


class TestServiceRegistry(unittest.TestCase):
    """服务注册表测试类"""

    def setUp(self):
        """设置测试环境"""
        self.container = DIContainer()
        self.registry = ServiceRegistry(self.container)

    def tearDown(self):
        """清理测试环境"""
        self.container.clear()

    def test_register_for_interface(self):
        """测试接口实现注册"""
        result = self.registry.register_for_interface(TestInterface, TestImplementation)

        # 验证链式调用
        self.assertIs(result, self.registry)

        # 验证注册成功
        self.assertTrue(self.container.contains("TestInterface"))

    def test_get_implementation(self):
        """测试获取接口实现"""
        self.registry.register_for_interface(TestInterface, TestImplementation)

        implementation = self.registry.get_implementation(TestInterface)

        self.assertIsInstance(implementation, TestImplementation)
        self.assertEqual(implementation.name, "TestImplementation")

    def test_get_unregistered_interface(self):
        """测试获取未注册的接口"""
        class UnregisteredInterface:
            pass

        with self.assertRaises(KeyError):
            self.registry.get_implementation(UnregisteredInterface)


class TestGlobalFunctions(unittest.TestCase):
    """全局函数测试类"""

    def test_get_container(self):
        """测试获取全局容器"""
        container = get_container()
        self.assertIsInstance(container, DIContainer)

        # 多次调用应该返回同一个实例
        container2 = get_container()
        self.assertIs(container, container2)

    def test_inject_decorator(self):
        """测试注入装饰器"""
        service = TestService("injected")
        get_container().register_instance("test_service", service)

        @inject("test_service")
        def test_function(injected_service):
            return injected_service.value

        result = test_function()
        self.assertEqual(result, "injected")

    def test_global_auto_wire(self):
        """测试全局自动装配"""
        service = TestService("global_autowired")
        get_container().register_instance("test_service", service)

        @auto_wire
        def test_function(test_service: TestService):
            return test_service.value

        result = test_function()
        self.assertEqual(result, "global_autowired")


if __name__ == '__main__':
    unittest.main()