#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
性能测试套件
验证Pipeline架构相比Legacy版本的性能表现
"""

import os
import sys
import unittest
import time
import tempfile
import shutil
import psutil
import threading
from typing import Dict, List, Tuple
from unittest.mock import Mock, patch

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pipeline_main import create_video_with_pipeline
from main import create_video
from logger_config import get_logger

logger = get_logger(__name__)


class PerformanceTestCase(unittest.TestCase):
    """性能测试基类"""

    def setUp(self):
        """设置测试环境"""
        self.test_dir = tempfile.mkdtemp()

        # 创建测试项目结构
        self.project_dir = os.path.join(self.test_dir, "perf_test")
        self.images_folder = os.path.join(self.project_dir, "images")
        self.audio_folder = os.path.join(self.project_dir, "audio")
        self.text_folder = os.path.join(self.project_dir, "text")
        self.output_folder = os.path.join(self.project_dir, "output")

        for folder in [self.project_dir, self.images_folder, self.audio_folder,
                      self.text_folder, self.output_folder]:
            os.makedirs(folder, exist_ok=True)

        # 创建测试文件
        self.audio_file = os.path.join(self.audio_folder, "test_audio.wav")
        with open(self.audio_file, 'w') as f:
            f.write("fake audio content")

        # 创建测试图片
        for i in range(10):
            img_path = os.path.join(self.images_folder, f"test_image_{i}.jpg")
            with open(img_path, 'w') as f:
                f.write(f"fake image content {i}")

    def tearDown(self):
        """清理测试环境"""
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def measure_execution_time(self, func, *args, **kwargs) -> Tuple[float, any]:
        """
        测量函数执行时间

        Args:
            func: 要测量的函数
            *args: 函数参数
            **kwargs: 函数关键字参数

        Returns:
            (执行时间, 函数返回值)
        """
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        return execution_time, result

    def measure_memory_usage(self, func, *args, **kwargs) -> Tuple[Dict, any]:
        """
        测量函数内存使用

        Args:
            func: 要测量的函数
            *args: 函数参数
            **kwargs: 函数关键字参数

        Returns:
            (内存使用信息, 函数返回值)
        """
        process = psutil.Process()

        # 测量前的内存使用
        memory_before = process.memory_info()

        # 执行函数
        result = func(*args, **kwargs)

        # 测量后的内存使用
        memory_after = process.memory_info()

        memory_info = {
            'before_rss': memory_before.rss,
            'after_rss': memory_after.rss,
            'diff_rss': memory_after.rss - memory_before.rss,
            'before_vms': memory_before.vms,
            'after_vms': memory_after.vms,
            'diff_vms': memory_after.vms - memory_before.vms
        }

        return memory_info, result


class TestPipelinePerformance(PerformanceTestCase):
    """Pipeline架构性能测试"""

    def create_pipeline_config(self):
        """创建Pipeline测试配置"""
        return {
            'project_id': 'perf_test',
            'name': '性能测试项目',
            'domain': 'tech',
            'project_dir': self.project_dir,
            'images_folder': self.images_folder,
            'audio_folder': self.audio_folder,
            'text_folder': self.text_folder,
            'output_folder': self.output_folder,
            'config': {
                'use_edge_tts': False,  # 简化测试
                'use_bgm': False,
                'video_width': 720,
                'video_height': 1280,
                'fps': 24,
                'enable_effects': False,
                'enable_transitions': False
            }
        }

    def create_legacy_config(self):
        """创建Legacy测试配置"""
        return {
            'use_edge_tts': False,
            'use_bgm': False,
            'video_width': 720,
            'video_height': 1280,
            'fps': 24,
            'enable_effects': False,
            'enable_transitions': False
        }

    @patch('pipeline.audio_stage.AudioProcessingStage.process')
    @patch('pipeline.subtitle_stage.SubtitleGenerationStage.process')
    @patch('pipeline.bgm_stage.BGMIntegrationStage.process')
    @patch('pipeline.video_stage.VideoCreationStage.process')
    def test_pipeline_execution_time(self, mock_video, mock_bgm, mock_subtitle, mock_audio):
        """测试Pipeline执行时间"""
        # 模拟各阶段快速执行
        from pipeline.base import PipelineContext

        def create_fast_stage_process(stage_name):
            def mock_process(context):
                time.sleep(0.01)  # 模拟少量处理时间
                if stage_name == 'video':
                    context.output_file = os.path.join(self.output_folder, 'test_output.mp4')
                    with open(context.output_file, 'w') as f:
                        f.write("fake video content")
                return context
            return mock_process

        mock_audio.side_effect = create_fast_stage_process('audio')
        mock_subtitle.side_effect = create_fast_stage_process('subtitle')
        mock_bgm.side_effect = create_fast_stage_process('bgm')
        mock_video.side_effect = create_fast_stage_process('video')

        config = self.create_pipeline_config()

        # 测量执行时间
        execution_time, result = self.measure_execution_time(
            create_video_with_pipeline, config
        )

        # 验证结果
        self.assertTrue(result['success'])
        self.assertLess(execution_time, 1.0)  # 应该在1秒内完成

        logger.info(f"Pipeline执行时间: {execution_time:.3f}秒")

    @patch('main.create_video_legacy_compatible')
    def test_legacy_execution_time(self, mock_legacy):
        """测试Legacy执行时间"""
        # 模拟Legacy执行
        def mock_legacy_func(*args, **kwargs):
            time.sleep(0.05)  # 模拟更长的处理时间
            return {
                'success': True,
                'output_file': os.path.join(self.output_folder, 'legacy_output.mp4')
            }

        mock_legacy.side_effect = mock_legacy_func

        config = self.create_legacy_config()

        # 测量执行时间
        execution_time, result = self.measure_execution_time(
            create_video,
            config=config,
            images_folder=self.images_folder,
            audio_file=self.audio_file,
            output_path=os.path.join(self.output_folder, 'legacy_output.mp4')
        )

        # 验证结果
        self.assertTrue(result['success'])

        logger.info(f"Legacy执行时间: {execution_time:.3f}秒")

    @patch('pipeline.audio_stage.AudioProcessingStage.process')
    @patch('pipeline.subtitle_stage.SubtitleGenerationStage.process')
    @patch('pipeline.bgm_stage.BGMIntegrationStage.process')
    @patch('pipeline.video_stage.VideoCreationStage.process')
    def test_pipeline_memory_usage(self, mock_video, mock_bgm, mock_subtitle, mock_audio):
        """测试Pipeline内存使用"""
        # 模拟各阶段
        from pipeline.base import PipelineContext

        def create_memory_stage_process(stage_name):
            def mock_process(context):
                # 模拟一些内存分配
                dummy_data = [0] * 1000  # 小量内存分配
                if stage_name == 'video':
                    context.output_file = os.path.join(self.output_folder, 'test_output.mp4')
                    with open(context.output_file, 'w') as f:
                        f.write("fake video content")
                return context
            return mock_process

        mock_audio.side_effect = create_memory_stage_process('audio')
        mock_subtitle.side_effect = create_memory_stage_process('subtitle')
        mock_bgm.side_effect = create_memory_stage_process('bgm')
        mock_video.side_effect = create_memory_stage_process('video')

        config = self.create_pipeline_config()

        # 测量内存使用
        memory_info, result = self.measure_memory_usage(
            create_video_with_pipeline, config
        )

        # 验证结果
        self.assertTrue(result['success'])

        # 内存增长应该是合理的（小于100MB）
        memory_increase_mb = memory_info['diff_rss'] / (1024 * 1024)
        self.assertLess(memory_increase_mb, 100)

        logger.info(f"Pipeline内存增长: {memory_increase_mb:.2f}MB")

    def test_concurrent_pipeline_execution(self):
        """测试并发Pipeline执行性能"""

        @patch('pipeline.audio_stage.AudioProcessingStage.process')
        @patch('pipeline.subtitle_stage.SubtitleGenerationStage.process')
        @patch('pipeline.bgm_stage.BGMIntegrationStage.process')
        @patch('pipeline.video_stage.VideoCreationStage.process')
        def run_concurrent_test(mock_video, mock_bgm, mock_subtitle, mock_audio):
            from pipeline.base import PipelineContext

            def create_concurrent_stage_process(stage_name):
                def mock_process(context):
                    time.sleep(0.02)  # 模拟处理时间
                    if stage_name == 'video':
                        output_file = os.path.join(self.output_folder, f'concurrent_{threading.current_thread().ident}.mp4')
                        context.output_file = output_file
                        with open(output_file, 'w') as f:
                            f.write(f"fake video content {threading.current_thread().ident}")
                    return context
                return mock_process

            mock_audio.side_effect = create_concurrent_stage_process('audio')
            mock_subtitle.side_effect = create_concurrent_stage_process('subtitle')
            mock_bgm.side_effect = create_concurrent_stage_process('bgm')
            mock_video.side_effect = create_concurrent_stage_process('video')

            num_concurrent = 5
            results = []
            threads = []

            def execute_pipeline(thread_id):
                config = self.create_pipeline_config()
                config['project_id'] = f'concurrent_test_{thread_id}'

                start_time = time.time()
                result = create_video_with_pipeline(config)
                end_time = time.time()

                results.append({
                    'thread_id': thread_id,
                    'execution_time': end_time - start_time,
                    'success': result['success']
                })

            # 启动并发执行
            start_total_time = time.time()

            for i in range(num_concurrent):
                thread = threading.Thread(target=execute_pipeline, args=(i,))
                threads.append(thread)
                thread.start()

            # 等待所有线程完成
            for thread in threads:
                thread.join()

            end_total_time = time.time()
            total_time = end_total_time - start_total_time

            # 验证结果
            self.assertEqual(len(results), num_concurrent)
            for result in results:
                self.assertTrue(result['success'])

            # 计算性能指标
            avg_execution_time = sum(r['execution_time'] for r in results) / len(results)

            logger.info(f"并发执行总时间: {total_time:.3f}秒")
            logger.info(f"平均单个执行时间: {avg_execution_time:.3f}秒")
            logger.info(f"并发效率: {(avg_execution_time * num_concurrent / total_time):.2f}")

            # 并发执行应该比串行执行更高效
            sequential_time = avg_execution_time * num_concurrent
            self.assertLess(total_time, sequential_time * 0.8)  # 至少20%的效率提升

        run_concurrent_test()

    def test_large_project_performance(self):
        """测试大项目性能"""
        # 创建更多测试文件
        for i in range(50):
            img_path = os.path.join(self.images_folder, f"large_test_image_{i}.jpg")
            with open(img_path, 'w') as f:
                f.write(f"fake large image content {i}" * 100)  # 更大的文件

        @patch('pipeline.audio_stage.AudioProcessingStage.process')
        @patch('pipeline.subtitle_stage.SubtitleGenerationStage.process')
        @patch('pipeline.bgm_stage.BGMIntegrationStage.process')
        @patch('pipeline.video_stage.VideoCreationStage.process')
        def run_large_project_test(mock_video, mock_bgm, mock_subtitle, mock_audio):
            from pipeline.base import PipelineContext

            def create_large_stage_process(stage_name):
                def mock_process(context):
                    # 模拟处理大量文件的时间
                    time.sleep(0.1)
                    if stage_name == 'video':
                        context.output_file = os.path.join(self.output_folder, 'large_test_output.mp4')
                        with open(context.output_file, 'w') as f:
                            f.write("fake large video content")
                    return context
                return mock_process

            mock_audio.side_effect = create_large_stage_process('audio')
            mock_subtitle.side_effect = create_large_stage_process('subtitle')
            mock_bgm.side_effect = create_large_stage_process('bgm')
            mock_video.side_effect = create_large_stage_process('video')

            config = self.create_pipeline_config()

            # 测量大项目执行时间和内存
            start_memory = psutil.Process().memory_info().rss
            execution_time, result = self.measure_execution_time(
                create_video_with_pipeline, config
            )
            end_memory = psutil.Process().memory_info().rss

            # 验证结果
            self.assertTrue(result['success'])

            memory_increase_mb = (end_memory - start_memory) / (1024 * 1024)

            logger.info(f"大项目执行时间: {execution_time:.3f}秒")
            logger.info(f"大项目内存增长: {memory_increase_mb:.2f}MB")

            # 性能应该在合理范围内
            self.assertLess(execution_time, 2.0)  # 2秒内完成
            self.assertLess(memory_increase_mb, 200)  # 内存增长小于200MB

        run_large_project_test()

    def test_progress_callback_performance(self):
        """测试进度回调对性能的影响"""

        @patch('pipeline.audio_stage.AudioProcessingStage.process')
        @patch('pipeline.subtitle_stage.SubtitleGenerationStage.process')
        @patch('pipeline.bgm_stage.BGMIntegrationStage.process')
        @patch('pipeline.video_stage.VideoCreationStage.process')
        def run_progress_test(mock_video, mock_bgm, mock_subtitle, mock_audio):
            from pipeline.base import PipelineContext

            def create_progress_stage_process(stage_name):
                def mock_process(context):
                    time.sleep(0.01)
                    if stage_name == 'video':
                        context.output_file = os.path.join(self.output_folder, 'progress_test_output.mp4')
                        with open(context.output_file, 'w') as f:
                            f.write("fake video content")
                    return context
                return mock_process

            mock_audio.side_effect = create_progress_stage_process('audio')
            mock_subtitle.side_effect = create_progress_stage_process('subtitle')
            mock_bgm.side_effect = create_progress_stage_process('bgm')
            mock_video.side_effect = create_progress_stage_process('video')

            config = self.create_pipeline_config()

            # 测试无进度回调
            time_without_callback, result1 = self.measure_execution_time(
                create_video_with_pipeline, config
            )

            # 测试有进度回调
            progress_calls = []
            def progress_callback(stage, progress, message):
                progress_calls.append((stage, progress, message))

            time_with_callback, result2 = self.measure_execution_time(
                create_video_with_pipeline, config, progress_callback
            )

            # 验证结果
            self.assertTrue(result1['success'])
            self.assertTrue(result2['success'])
            self.assertTrue(len(progress_calls) > 0)

            # 进度回调不应该显著影响性能（增加不超过20%）
            performance_overhead = (time_with_callback - time_without_callback) / time_without_callback
            self.assertLess(performance_overhead, 0.2)

            logger.info(f"无进度回调时间: {time_without_callback:.3f}秒")
            logger.info(f"有进度回调时间: {time_with_callback:.3f}秒")
            logger.info(f"进度回调性能开销: {performance_overhead*100:.1f}%")
            logger.info(f"进度回调次数: {len(progress_calls)}")

        run_progress_test()


class TestPerformanceComparison(PerformanceTestCase):
    """Pipeline vs Legacy性能对比测试"""

    def test_initialization_overhead(self):
        """测试初始化开销对比"""

        # 测试Pipeline初始化时间
        start_time = time.time()
        from pipeline_main import create_video_with_pipeline
        pipeline_init_time = time.time() - start_time

        # 测试Legacy初始化时间
        start_time = time.time()
        from main import create_video
        legacy_init_time = time.time() - start_time

        logger.info(f"Pipeline初始化时间: {pipeline_init_time:.6f}秒")
        logger.info(f"Legacy初始化时间: {legacy_init_time:.6f}秒")

        # Pipeline初始化开销应该是可接受的
        self.assertLess(pipeline_init_time, 0.1)

    def test_configuration_validation_performance(self):
        """测试配置验证性能"""
        from pipeline_main import validate_project_config

        config = {
            'project_id': 'validation_test',
            'name': '验证测试',
            'domain': 'tech',
            'config': {
                'video_width': 1080,
                'video_height': 1920
            }
        }

        # 测试配置验证时间
        execution_time, result = self.measure_execution_time(
            validate_project_config, config
        )

        # 配置验证应该很快
        self.assertLess(execution_time, 0.1)
        self.assertTrue(result['valid'])

        logger.info(f"配置验证时间: {execution_time:.6f}秒")


if __name__ == '__main__':
    # 设置日志级别
    import logging
    logging.basicConfig(level=logging.INFO)

    unittest.main(verbosity=2)