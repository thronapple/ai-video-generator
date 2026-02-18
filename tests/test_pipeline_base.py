#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Pipeline基础架构单元测试
验证Pipeline基础组件的功能
"""

import unittest
import tempfile
import os
import shutil
import time
from unittest.mock import Mock, patch

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.base import PipelineContext, PipelineStage, VideoGenerationPipeline
from exceptions import VideoProcessingError


class MockStage(PipelineStage):
    """用于测试的Mock阶段"""

    def __init__(self, name: str, should_fail: bool = False, delay: float = 0):
        super().__init__(name, f"Mock stage: {name}")
        self.should_fail = should_fail
        self.delay = delay
        self.processed = False

    def process(self, context: PipelineContext) -> PipelineContext:
        """处理逻辑"""
        if self.delay > 0:
            time.sleep(self.delay)

        if self.should_fail:
            raise ValueError(f"Mock stage {self.name} failed intentionally")

        self.processed = True
        context.add_asset(f"{self.name}_result", f"Processed by {self.name}")
        return context


class TestPipelineContext(unittest.TestCase):
    """PipelineContext测试类"""

    def setUp(self):
        """测试前准备"""
        self.project_config = {
            'project_id': 'test_project',
            'name': 'Test Project',
            'config': {'test_setting': 'value'}
        }
        self.working_dir = "/tmp/test"

    def test_init(self):
        """测试初始化"""
        context = PipelineContext(
            project_config=self.project_config,
            working_dir=self.working_dir
        )

        self.assertEqual(context.project_config, self.project_config)
        self.assertEqual(context.working_dir, self.working_dir)
        self.assertIsInstance(context.assets, dict)
        self.assertIsInstance(context.metadata, dict)
        self.assertIsInstance(context.errors, list)
        self.assertIsInstance(context.warnings, list)

        # 检查元数据初始化
        self.assertIn('created_at', context.metadata)
        self.assertIn('stage_timings', context.metadata)

    def test_add_get_asset(self):
        """测试资产添加和获取"""
        context = PipelineContext(
            project_config=self.project_config,
            working_dir=self.working_dir
        )

        # 添加资产
        context.add_asset('test_key', 'test_value')
        context.add_asset('number_key', 42)

        # 获取资产
        self.assertEqual(context.get_asset('test_key'), 'test_value')
        self.assertEqual(context.get_asset('number_key'), 42)
        self.assertIsNone(context.get_asset('nonexistent_key'))
        self.assertEqual(context.get_asset('nonexistent_key', 'default'), 'default')

    def test_error_warning_handling(self):
        """测试错误和警告处理"""
        context = PipelineContext(
            project_config=self.project_config,
            working_dir=self.working_dir
        )

        # 添加错误和警告
        context.add_error("Test error 1")
        context.add_error("Test error 2")
        context.add_warning("Test warning 1")

        # 验证
        self.assertTrue(context.has_errors())
        self.assertEqual(len(context.errors), 2)
        self.assertEqual(len(context.warnings), 1)
        self.assertIn("Test error 1", context.errors)
        self.assertIn("Test warning 1", context.warnings)

    def test_no_errors(self):
        """测试无错误状态"""
        context = PipelineContext(
            project_config=self.project_config,
            working_dir=self.working_dir
        )

        self.assertFalse(context.has_errors())
        self.assertEqual(len(context.errors), 0)


class TestPipelineStage(unittest.TestCase):
    """PipelineStage测试类"""

    def setUp(self):
        """测试前准备"""
        self.context = PipelineContext(
            project_config={'test': 'config'},
            working_dir="/tmp"
        )

    def test_stage_init(self):
        """测试阶段初始化"""
        stage = MockStage("test_stage")

        self.assertEqual(stage.name, "test_stage")
        self.assertEqual(stage.description, "Mock stage: test_stage")
        self.assertIsNotNone(stage.logger)
        self.assertIsNone(stage._start_time)
        self.assertIsNone(stage._end_time)

    def test_stage_execute_success(self):
        """测试阶段执行成功"""
        stage = MockStage("success_stage")

        result_context = stage.execute(self.context)

        self.assertTrue(stage.processed)
        self.assertEqual(result_context.get_asset('success_stage_result'), 'Processed by success_stage')
        self.assertIsNotNone(stage.execution_time)
        self.assertIn('success_stage', result_context.metadata['stage_timings'])

    def test_stage_execute_failure(self):
        """测试阶段执行失败"""
        stage = MockStage("failure_stage", should_fail=True)

        with self.assertRaises(ValueError) as cm:
            stage.execute(self.context)

        self.assertIn("failed intentionally", str(cm.exception))
        self.assertTrue(self.context.has_errors())
        self.assertIsNotNone(stage.execution_time)

    def test_validate_input_default(self):
        """测试默认输入验证"""
        stage = MockStage("test_stage")
        result = stage.validate_input(self.context)
        self.assertTrue(result)  # 默认实现返回True

    def test_cleanup_default(self):
        """测试默认清理"""
        stage = MockStage("test_stage")
        # 默认实现不应抛异常
        try:
            stage.cleanup(self.context)
        except Exception as e:
            self.fail(f"Default cleanup raised exception: {e}")

    def test_execution_time_property(self):
        """测试执行时间属性"""
        stage = MockStage("timed_stage", delay=0.1)

        # 执行前无执行时间
        self.assertIsNone(stage.execution_time)

        # 执行后有执行时间
        stage.execute(self.context)
        self.assertIsNotNone(stage.execution_time)
        self.assertGreater(stage.execution_time, 0.05)  # 至少0.05秒


class TestVideoGenerationPipeline(unittest.TestCase):
    """VideoGenerationPipeline测试类"""

    def setUp(self):
        """测试前准备"""
        self.project_config = {
            'project_id': 'test_pipeline',
            'project_dir': '/tmp/test'
        }

    def test_pipeline_init(self):
        """测试Pipeline初始化"""
        pipeline = VideoGenerationPipeline("test_pipeline")

        self.assertEqual(pipeline.name, "test_pipeline")
        self.assertEqual(len(pipeline.stages), 0)
        self.assertIsNotNone(pipeline.logger)

    def test_add_remove_stages(self):
        """测试添加和移除阶段"""
        pipeline = VideoGenerationPipeline("test_pipeline")
        stage1 = MockStage("stage1")
        stage2 = MockStage("stage2")

        # 添加阶段
        pipeline.add_stage(stage1)
        pipeline.add_stage(stage2)
        self.assertEqual(len(pipeline.stages), 2)

        # 获取阶段
        retrieved_stage = pipeline.get_stage("stage1")
        self.assertEqual(retrieved_stage, stage1)

        # 移除阶段
        result = pipeline.remove_stage("stage1")
        self.assertTrue(result)
        self.assertEqual(len(pipeline.stages), 1)

        # 移除不存在的阶段
        result = pipeline.remove_stage("nonexistent")
        self.assertFalse(result)

    def test_pipeline_execute_success(self):
        """测试Pipeline执行成功"""
        pipeline = VideoGenerationPipeline("success_pipeline")
        stage1 = MockStage("stage1")
        stage2 = MockStage("stage2")

        pipeline.add_stage(stage1)
        pipeline.add_stage(stage2)

        # 执行Pipeline
        result = pipeline.execute(self.project_config)

        # 验证结果
        self.assertTrue(result['success'])
        self.assertEqual(result['message'], 'Pipeline执行完成')
        self.assertIsNotNone(result['total_time'])
        self.assertIn('stage_timings', result)
        self.assertEqual(len(result['warnings']), 0)

        # 验证阶段都执行了
        self.assertTrue(stage1.processed)
        self.assertTrue(stage2.processed)

        # 验证资产传递
        context = result['context']
        self.assertEqual(context.get_asset('stage1_result'), 'Processed by stage1')
        self.assertEqual(context.get_asset('stage2_result'), 'Processed by stage2')

    def test_pipeline_execute_stage_failure(self):
        """测试Pipeline中阶段失败"""
        pipeline = VideoGenerationPipeline("failure_pipeline")
        stage1 = MockStage("stage1")
        stage2 = MockStage("stage2", should_fail=True)
        stage3 = MockStage("stage3")

        pipeline.add_stage(stage1)
        pipeline.add_stage(stage2)
        pipeline.add_stage(stage3)

        # 执行Pipeline
        result = pipeline.execute(self.project_config)

        # 验证失败结果
        self.assertFalse(result['success'])
        self.assertIn('error', result)
        self.assertIn('stage2', result['error'])

        # 验证第一阶段执行了，第三阶段没执行
        self.assertTrue(stage1.processed)
        self.assertFalse(stage3.processed)

    def test_pipeline_execute_with_progress_callback(self):
        """测试带进度回调的Pipeline执行"""
        pipeline = VideoGenerationPipeline("progress_pipeline")
        stage1 = MockStage("stage1", delay=0.05)
        stage2 = MockStage("stage2", delay=0.05)

        pipeline.add_stage(stage1)
        pipeline.add_stage(stage2)

        # 记录进度调用
        progress_calls = []

        def progress_callback(stage, progress, message):
            progress_calls.append((stage, progress, message))

        # 执行Pipeline
        result = pipeline.execute(self.project_config, progress_callback)

        # 验证进度回调
        self.assertTrue(result['success'])
        self.assertGreater(len(progress_calls), 0)

        # 检查最后一个调用是完成状态
        final_call = progress_calls[-1]
        self.assertEqual(final_call[0], 'completed')
        self.assertEqual(final_call[1], 100)

    def test_pipeline_info(self):
        """测试Pipeline信息获取"""
        pipeline = VideoGenerationPipeline("info_pipeline")
        stage1 = MockStage("stage1")
        stage2 = MockStage("stage2")

        pipeline.add_stage(stage1)
        pipeline.add_stage(stage2)

        # 执行前获取信息
        info = pipeline.get_pipeline_info()
        self.assertEqual(info['name'], 'info_pipeline')
        self.assertEqual(info['total_stages'], 2)
        self.assertIsNone(info['total_execution_time'])

        # 执行后获取信息
        pipeline.execute(self.project_config)
        info = pipeline.get_pipeline_info()
        self.assertIsNotNone(info['total_execution_time'])

    def test_empty_pipeline_execution(self):
        """测试空Pipeline执行"""
        pipeline = VideoGenerationPipeline("empty_pipeline")

        result = pipeline.execute(self.project_config)

        self.assertTrue(result['success'])
        self.assertEqual(len(result['stage_timings']), 0)


class TestPipelineStageValidation(unittest.TestCase):
    """Pipeline阶段验证测试"""

    def test_stage_validation_failure(self):
        """测试阶段验证失败"""
        class FailingValidationStage(PipelineStage):
            def __init__(self):
                super().__init__("failing_validation", "Always fails validation")

            def validate_input(self, context: PipelineContext) -> bool:
                return False

            def process(self, context: PipelineContext) -> PipelineContext:
                return context

        stage = FailingValidationStage()
        context = PipelineContext(
            project_config={'test': 'config'},
            working_dir="/tmp"
        )

        with self.assertRaises(ValueError) as cm:
            stage.execute(context)

        self.assertIn("输入验证失败", str(cm.exception))


class TestPipelineStageCleanup(unittest.TestCase):
    """Pipeline阶段清理测试"""

    def test_cleanup_exception_handling(self):
        """测试清理异常处理"""
        class CleanupFailureStage(PipelineStage):
            def __init__(self):
                super().__init__("cleanup_failure", "Cleanup always fails")

            def process(self, context: PipelineContext) -> PipelineContext:
                context.add_asset("test", "value")
                return context

            def cleanup(self, context: PipelineContext) -> None:
                raise RuntimeError("Cleanup failed")

        stage = CleanupFailureStage()
        context = PipelineContext(
            project_config={'test': 'config'},
            working_dir="/tmp"
        )

        # 清理失败不应影响主要处理
        result_context = stage.execute(context)
        self.assertEqual(result_context.get_asset("test"), "value")


if __name__ == '__main__':
    unittest.main()