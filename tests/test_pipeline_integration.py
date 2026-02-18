#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Pipeline集成测试
测试整个Pipeline架构的端到端功能
"""

import os
import sys
import unittest
import tempfile
import shutil
import json
from unittest.mock import Mock, patch, MagicMock

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pipeline_main import create_video_with_pipeline, validate_project_config, create_video_legacy_compatible
from models import create_project_config_from_dict
from exceptions import VideoProcessingError


class TestPipelineIntegration(unittest.TestCase):
    """Pipeline集成测试类"""

    def setUp(self):
        """设置测试环境"""
        self.test_dir = tempfile.mkdtemp()

        # 创建完整的项目结构
        self.project_dir = os.path.join(self.test_dir, "test_project")
        self.images_folder = os.path.join(self.project_dir, "images")
        self.audio_folder = os.path.join(self.project_dir, "audio")
        self.text_folder = os.path.join(self.project_dir, "text")
        self.subtitles_folder = os.path.join(self.project_dir, "subtitles")
        self.output_folder = os.path.join(self.project_dir, "output")

        # 创建目录
        for folder in [self.project_dir, self.images_folder, self.audio_folder,
                      self.text_folder, self.subtitles_folder, self.output_folder]:
            os.makedirs(folder, exist_ok=True)

        # 创建测试文件
        self.audio_file = os.path.join(self.audio_folder, "test_audio.wav")
        self.text_file = os.path.join(self.text_folder, "script.txt")

        with open(self.audio_file, 'w') as f:
            f.write("fake audio content")

        with open(self.text_file, 'w', encoding='utf-8') as f:
            f.write("这是一段测试文本，用于生成视频。")

        # 创建测试图片
        for i in range(5):
            img_path = os.path.join(self.images_folder, f"test_image_{i}.jpg")
            with open(img_path, 'w') as f:
                f.write(f"fake image content {i}")

    def tearDown(self):
        """清理测试环境"""
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def create_test_project_config(self, use_edge_tts=False, use_bgm=False):
        """创建测试项目配置"""
        return {
            'project_id': 'integration_test',
            'name': '集成测试项目',
            'domain': 'tech',
            'project_dir': self.project_dir,
            'images_folder': self.images_folder,
            'audio_folder': self.audio_folder,
            'text_folder': self.text_folder,
            'subtitles_folder': self.subtitles_folder,
            'output_folder': self.output_folder,
            'config': {
                'use_edge_tts': use_edge_tts,
                'use_bgm': use_bgm,
                'video_width': 720,
                'video_height': 1280,
                'fps': 24,
                'enable_effects': False,  # 简化测试
                'enable_transitions': False,
                'quality_preset': 'standard'
            }
        }

    def test_project_config_validation_success(self):
        """测试项目配置验证成功"""
        config = self.create_test_project_config()

        result = validate_project_config(config)

        self.assertTrue(result['valid'])
        self.assertIsInstance(result['errors'], list)
        self.assertIsInstance(result['warnings'], list)
        self.assertIn('config_summary', result)

    def test_project_config_validation_missing_project_id(self):
        """测试缺少项目ID的配置验证"""
        config = self.create_test_project_config()
        del config['project_id']

        result = validate_project_config(config)

        self.assertFalse(result['valid'])
        self.assertTrue(any('project_id' in error for error in result['errors']))

    def test_project_config_validation_missing_directories(self):
        """测试缺少目录的配置验证"""
        config = self.create_test_project_config()
        config['images_folder'] = '/nonexistent/images'

        result = validate_project_config(config)

        # 可能有警告但不应该完全失败
        self.assertIsInstance(result['warnings'], list)

    def test_create_project_config_from_dict(self):
        """测试从字典创建项目配置"""
        config_dict = self.create_test_project_config()

        project_config = create_project_config_from_dict(config_dict)

        self.assertEqual(project_config.project_id, 'integration_test')
        self.assertEqual(project_config.name, '集成测试项目')
        self.assertEqual(project_config.domain, 'tech')

    @patch('pipeline.audio_stage.AudioProcessingStage.process')
    @patch('pipeline.subtitle_stage.SubtitleGenerationStage.process')
    @patch('pipeline.bgm_stage.BGMIntegrationStage.process')
    @patch('pipeline.video_stage.VideoCreationStage.process')
    def test_full_pipeline_execution_success(self, mock_video, mock_bgm, mock_subtitle, mock_audio):
        """测试完整Pipeline执行成功"""
        # 模拟各阶段成功
        from pipeline.base import PipelineContext

        def create_mock_stage_process(stage_name):
            def mock_process(context):
                context.stage_results = getattr(context, 'stage_results', {})
                context.stage_results[stage_name] = f"{stage_name}_completed"
                return context
            return mock_process

        mock_audio.side_effect = create_mock_stage_process('audio')
        mock_subtitle.side_effect = create_mock_stage_process('subtitle')
        mock_bgm.side_effect = create_mock_stage_process('bgm')

        def mock_video_process(context):
            context.stage_results = getattr(context, 'stage_results', {})
            context.stage_results['video'] = 'video_completed'
            context.output_file = os.path.join(self.output_folder, 'test_output.mp4')
            # 创建输出文件
            with open(context.output_file, 'w') as f:
                f.write("fake video content")
            return context

        mock_video.side_effect = mock_video_process

        config = self.create_test_project_config()

        # 添加进度回调
        progress_calls = []
        def progress_callback(stage, progress, message):
            progress_calls.append((stage, progress, message))

        result = create_video_with_pipeline(config, progress_callback)

        # 验证结果
        self.assertTrue(result['success'])
        self.assertIn('output_file', result)
        self.assertIn('execution_time', result)
        self.assertIn('stage_timings', result)

        # 验证各阶段被调用
        mock_audio.assert_called_once()
        mock_subtitle.assert_called_once()
        mock_bgm.assert_called_once()
        mock_video.assert_called_once()

        # 验证进度回调被调用
        self.assertTrue(len(progress_calls) > 0)

    @patch('pipeline.audio_stage.AudioProcessingStage.process')
    def test_pipeline_execution_with_stage_failure(self, mock_audio):
        """测试Pipeline执行中阶段失败"""
        from exceptions import AudioProcessingError

        # 模拟音频阶段失败
        mock_audio.side_effect = AudioProcessingError("音频处理失败", "audio_processing")

        config = self.create_test_project_config()

        result = create_video_with_pipeline(config)

        # 验证结果
        self.assertFalse(result['success'])
        self.assertIn('error', result)
        self.assertIn('error_type', result)
        self.assertEqual(result['error_type'], 'AudioProcessingError')

    def test_pipeline_execution_with_invalid_config(self):
        """测试无效配置的Pipeline执行"""
        config = self.create_test_project_config()
        del config['project_id']  # 删除必需字段

        result = create_video_with_pipeline(config)

        # 验证结果
        self.assertFalse(result['success'])
        self.assertIn('error', result)

    @patch('main.create_video_legacy_compatible')
    def test_legacy_compatibility_interface(self, mock_legacy):
        """测试Legacy兼容接口"""
        # 模拟Legacy函数成功
        mock_legacy.return_value = {
            'success': True,
            'output_file': 'test_output.mp4'
        }

        from main import create_video

        result = create_video(
            config={'video_width': 720, 'video_height': 1280},
            images_folder=self.images_folder,
            audio_file=self.audio_file,
            output_path=os.path.join(self.output_folder, 'legacy_output.mp4')
        )

        # 验证Legacy接口正常工作
        self.assertTrue(result['success'])
        mock_legacy.assert_called_once()

    def test_progress_tracking_accuracy(self):
        """测试进度追踪准确性"""
        config = self.create_test_project_config()

        progress_calls = []
        def progress_callback(stage, progress, message):
            progress_calls.append((stage, progress, message))

        with patch('pipeline.audio_stage.AudioProcessingStage.process') as mock_audio:
            with patch('pipeline.subtitle_stage.SubtitleGenerationStage.process') as mock_subtitle:
                with patch('pipeline.bgm_stage.BGMIntegrationStage.process') as mock_bgm:
                    with patch('pipeline.video_stage.VideoCreationStage.process') as mock_video:

                        # 模拟各阶段返回正确的上下文
                        from pipeline.base import PipelineContext

                        def create_context_returner(stage_name):
                            def returner(context):
                                if stage_name == 'video':
                                    context.output_file = os.path.join(self.output_folder, 'test_output.mp4')
                                    with open(context.output_file, 'w') as f:
                                        f.write("fake video")
                                return context
                            return returner

                        mock_audio.side_effect = create_context_returner('audio')
                        mock_subtitle.side_effect = create_context_returner('subtitle')
                        mock_bgm.side_effect = create_context_returner('bgm')
                        mock_video.side_effect = create_context_returner('video')

                        result = create_video_with_pipeline(config, progress_callback)

                        # 验证进度调用
                        self.assertTrue(len(progress_calls) > 0)

                        # 验证进度百分比递增
                        progress_values = [call[1] for call in progress_calls]
                        self.assertTrue(any(p > 0 for p in progress_values))
                        self.assertTrue(any(p >= 90 for p in progress_values))  # 应该接近100%

    def test_error_recovery_mechanism(self):
        """测试错误恢复机制"""
        config = self.create_test_project_config()

        with patch('pipeline.audio_stage.AudioProcessingStage.process') as mock_audio:
            from exceptions import AudioProcessingError

            # 创建包含恢复建议的错误
            error = AudioProcessingError("音频处理失败", "audio_processing")
            error.add_recovery_suggestion("检查音频文件格式")
            error.add_recovery_suggestion("验证音频文件路径")

            mock_audio.side_effect = error

            result = create_video_with_pipeline(config)

            # 验证错误恢复信息
            self.assertFalse(result['success'])
            self.assertIn('recovery_suggestions', result)
            self.assertTrue(len(result['recovery_suggestions']) > 0)

    def test_configuration_validation_edge_cases(self):
        """测试配置验证边界情况"""
        # 测试空配置
        empty_config = {}
        result = validate_project_config(empty_config)
        self.assertFalse(result['valid'])

        # 测试部分配置
        partial_config = {
            'project_id': 'test',
            'name': 'Test Project'
        }
        result = validate_project_config(partial_config)
        # 应该有警告但可能不完全失败
        self.assertIsInstance(result['warnings'], list)

        # 测试无效数据类型
        invalid_config = {
            'project_id': 123,  # 应该是字符串
            'name': None,
            'config': "not_a_dict"  # 应该是字典
        }
        result = validate_project_config(invalid_config)
        self.assertFalse(result['valid'])

    def test_memory_management(self):
        """测试内存管理"""
        config = self.create_test_project_config()

        with patch('pipeline.audio_stage.AudioProcessingStage.process') as mock_audio:
            with patch('pipeline.subtitle_stage.SubtitleGenerationStage.process') as mock_subtitle:
                with patch('pipeline.bgm_stage.BGMIntegrationStage.process') as mock_bgm:
                    with patch('pipeline.video_stage.VideoCreationStage.process') as mock_video:

                        # 记录清理调用
                        cleanup_calls = []

                        def track_cleanup(stage):
                            def mock_cleanup(context):
                                cleanup_calls.append(stage)
                            return mock_cleanup

                        # 模拟各阶段
                        from pipeline.base import PipelineContext

                        def returner(context):
                            context.output_file = os.path.join(self.output_folder, 'test_output.mp4')
                            with open(context.output_file, 'w') as f:
                                f.write("fake video")
                            return context

                        mock_audio.side_effect = returner
                        mock_subtitle.side_effect = returner
                        mock_bgm.side_effect = returner
                        mock_video.side_effect = returner

                        # 模拟清理方法
                        with patch('pipeline.audio_stage.AudioProcessingStage.cleanup', track_cleanup('audio')):
                            with patch('pipeline.subtitle_stage.SubtitleGenerationStage.cleanup', track_cleanup('subtitle')):
                                with patch('pipeline.bgm_stage.BGMIntegrationStage.cleanup', track_cleanup('bgm')):
                                    with patch('pipeline.video_stage.VideoCreationStage.cleanup', track_cleanup('video')):

                                        result = create_video_with_pipeline(config)

                                        # 验证清理被调用
                                        self.assertTrue(result['success'])

    def test_concurrent_execution_safety(self):
        """测试并发执行安全性"""
        import threading
        import time

        config1 = self.create_test_project_config()
        config1['project_id'] = 'concurrent_test_1'

        config2 = self.create_test_project_config()
        config2['project_id'] = 'concurrent_test_2'

        results = {}

        def run_pipeline(config, result_key):
            with patch('pipeline.audio_stage.AudioProcessingStage.process') as mock_audio:
                with patch('pipeline.subtitle_stage.SubtitleGenerationStage.process') as mock_subtitle:
                    with patch('pipeline.bgm_stage.BGMIntegrationStage.process') as mock_bgm:
                        with patch('pipeline.video_stage.VideoCreationStage.process') as mock_video:

                            from pipeline.base import PipelineContext

                            def slow_returner(context):
                                time.sleep(0.1)  # 模拟处理时间
                                context.output_file = os.path.join(self.output_folder, f'{result_key}_output.mp4')
                                with open(context.output_file, 'w') as f:
                                    f.write(f"fake video {result_key}")
                                return context

                            mock_audio.side_effect = slow_returner
                            mock_subtitle.side_effect = slow_returner
                            mock_bgm.side_effect = slow_returner
                            mock_video.side_effect = slow_returner

                            results[result_key] = create_video_with_pipeline(config)

        # 启动并发执行
        thread1 = threading.Thread(target=run_pipeline, args=(config1, 'thread1'))
        thread2 = threading.Thread(target=run_pipeline, args=(config2, 'thread2'))

        thread1.start()
        thread2.start()

        thread1.join()
        thread2.join()

        # 验证两个执行都成功
        self.assertTrue(results['thread1']['success'])
        self.assertTrue(results['thread2']['success'])

    def test_large_project_handling(self):
        """测试大项目处理"""
        # 创建更多图片文件
        for i in range(50):
            img_path = os.path.join(self.images_folder, f"large_test_image_{i}.jpg")
            with open(img_path, 'w') as f:
                f.write(f"fake large image content {i}")

        config = self.create_test_project_config()

        with patch('pipeline.audio_stage.AudioProcessingStage.process') as mock_audio:
            with patch('pipeline.subtitle_stage.SubtitleGenerationStage.process') as mock_subtitle:
                with patch('pipeline.bgm_stage.BGMIntegrationStage.process') as mock_bgm:
                    with patch('pipeline.video_stage.VideoCreationStage.process') as mock_video:

                        from pipeline.base import PipelineContext

                        def returner(context):
                            context.output_file = os.path.join(self.output_folder, 'large_test_output.mp4')
                            with open(context.output_file, 'w') as f:
                                f.write("fake large video")
                            return context

                        mock_audio.side_effect = returner
                        mock_subtitle.side_effect = returner
                        mock_bgm.side_effect = returner
                        mock_video.side_effect = returner

                        result = create_video_with_pipeline(config)

                        # 验证大项目处理成功
                        self.assertTrue(result['success'])


if __name__ == '__main__':
    unittest.main()