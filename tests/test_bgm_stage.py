#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
BGM集成阶段测试
测试BGM阶段的核心功能和错误处理
"""

import os
import sys
import unittest
import tempfile
import shutil
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from pipeline.bgm_stage import BGMIntegrationStage
from pipeline.base import PipelineContext
from models import BGMParams
from exceptions import BGMProcessingError


class TestBGMIntegrationStage(unittest.TestCase):
    """BGM集成阶段测试类"""

    def setUp(self):
        """设置测试环境"""
        self.test_dir = tempfile.mkdtemp()
        self.stage = BGMIntegrationStage()

        # 创建测试音频文件
        self.primary_audio = os.path.join(self.test_dir, "primary.wav")
        self.bgm_file = os.path.join(self.test_dir, "bgm.mp3")
        self.output_file = os.path.join(self.test_dir, "mixed.wav")

        # 创建虚拟音频文件
        with open(self.primary_audio, 'w') as f:
            f.write("fake audio content")
        with open(self.bgm_file, 'w') as f:
            f.write("fake bgm content")

    def tearDown(self):
        """清理测试环境"""
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def create_test_context(self, use_bgm=True, bgm_file=None):
        """创建测试上下文"""
        bgm_params = BGMParams(
            primary_audio=self.primary_audio,
            bgm_file=bgm_file or (self.bgm_file if use_bgm else None),
            bgm_volume=0.1,
            original_volume=1.0,
            fade_duration=3.0,
            output_file=self.output_file
        )

        config = {
            'use_bgm': use_bgm,
            'bgm_volume': 0.1,
            'original_volume': 1.0,
            'bgm_fade_duration': 3.0,
            'bgm_loop': True
        }

        context = PipelineContext()
        context.audio_file = self.primary_audio
        context.bgm_params = bgm_params
        context.config = config
        context.temp_files = []

        return context

    def test_stage_initialization(self):
        """测试阶段初始化"""
        self.assertEqual(self.stage.stage_name, "bgm_integration")
        self.assertIsNotNone(self.stage.stage_name)

    def test_validate_inputs_success(self):
        """测试输入验证成功"""
        context = self.create_test_context()

        # 应该验证成功
        self.assertTrue(self.stage.validate_inputs(context))

    def test_validate_inputs_missing_audio(self):
        """测试缺少主音频文件的验证"""
        context = self.create_test_context()
        context.audio_file = "/nonexistent/audio.wav"

        with self.assertRaises(BGMProcessingError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("主音频文件不存在", str(cm.exception))

    def test_validate_inputs_missing_bgm_config(self):
        """测试缺少BGM参数的验证"""
        context = self.create_test_context()
        context.bgm_params = None

        with self.assertRaises(BGMProcessingError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("BGM参数未设置", str(cm.exception))

    @patch('pipeline.bgm_stage.AudioFileClip')
    @patch('pipeline.bgm_stage.CompositeAudioClip')
    def test_process_with_bgm_success(self, mock_composite, mock_audio_clip):
        """测试启用BGM的成功处理"""
        # 模拟音频文件
        mock_primary = Mock()
        mock_primary.duration = 60.0
        mock_bgm = Mock()
        mock_bgm.duration = 30.0

        mock_audio_clip.side_effect = [mock_primary, mock_bgm]

        # 模拟音频处理
        mock_looped_bgm = Mock()
        mock_bgm.loop.return_value = mock_looped_bgm

        mock_volume_adjusted_bgm = Mock()
        mock_looped_bgm.volumex.return_value = mock_volume_adjusted_bgm

        mock_volume_adjusted_primary = Mock()
        mock_primary.volumex.return_value = mock_volume_adjusted_primary

        # 模拟合成音频
        mock_final_audio = Mock()
        mock_composite.return_value = mock_final_audio

        # 执行处理
        context = self.create_test_context(use_bgm=True)
        result = self.stage.process(context)

        # 验证结果
        self.assertIsInstance(result, PipelineContext)
        self.assertEqual(result.audio_file, self.output_file)

        # 验证音频处理调用
        mock_audio_clip.assert_any_call(self.primary_audio)
        mock_audio_clip.assert_any_call(self.bgm_file)
        mock_bgm.loop.assert_called_once()
        mock_final_audio.write_audiofile.assert_called_once()

    def test_process_without_bgm(self):
        """测试禁用BGM的处理"""
        context = self.create_test_context(use_bgm=False)

        result = self.stage.process(context)

        # 验证结果
        self.assertIsInstance(result, PipelineContext)
        self.assertEqual(result.audio_file, self.primary_audio)  # 应该保持原音频文件

    @patch('pipeline.bgm_stage.AudioFileClip')
    def test_process_missing_bgm_file(self, mock_audio_clip):
        """测试BGM文件不存在的处理"""
        context = self.create_test_context(use_bgm=True, bgm_file="/nonexistent/bgm.mp3")

        with self.assertRaises(BGMProcessingError) as cm:
            self.stage.process(context)

        self.assertIn("BGM文件不存在", str(cm.exception))

    @patch('pipeline.bgm_stage.AudioFileClip')
    def test_process_audio_loading_error(self, mock_audio_clip):
        """测试音频加载错误"""
        mock_audio_clip.side_effect = Exception("音频加载失败")

        context = self.create_test_context()

        with self.assertRaises(BGMProcessingError) as cm:
            self.stage.process(context)

        self.assertIn("音频文件加载失败", str(cm.exception))

    @patch('pipeline.bgm_stage.AudioFileClip')
    @patch('pipeline.bgm_stage.CompositeAudioClip')
    def test_process_mixing_error(self, mock_composite, mock_audio_clip):
        """测试音频混合错误"""
        # 模拟音频文件正常加载
        mock_primary = Mock()
        mock_primary.duration = 60.0
        mock_bgm = Mock()
        mock_bgm.duration = 30.0

        mock_audio_clip.side_effect = [mock_primary, mock_bgm]

        # 模拟混合失败
        mock_composite.side_effect = Exception("音频混合失败")

        context = self.create_test_context()

        with self.assertRaises(BGMProcessingError) as cm:
            self.stage.process(context)

        self.assertIn("BGM混合失败", str(cm.exception))

    def test_process_progress_callback(self):
        """测试进度回调"""
        context = self.create_test_context(use_bgm=False)

        # 添加进度回调
        progress_calls = []
        def progress_callback(stage, progress, message):
            progress_calls.append((stage, progress, message))

        context.progress_callback = progress_callback

        result = self.stage.process(context)

        # 验证进度回调被调用
        self.assertTrue(len(progress_calls) > 0)
        self.assertTrue(any("BGM" in call[2] for call in progress_calls))

    @patch('pipeline.bgm_stage.os.path.getsize')
    def test_validate_audio_file_size(self, mock_getsize):
        """测试音频文件大小验证"""
        # 模拟大文件
        mock_getsize.return_value = 500 * 1024 * 1024  # 500MB

        context = self.create_test_context()

        with self.assertRaises(BGMProcessingError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("音频文件过大", str(cm.exception))

    def test_cleanup_temp_files(self):
        """测试临时文件清理"""
        context = self.create_test_context()

        # 创建临时文件
        temp_file = os.path.join(self.test_dir, "temp_bgm.wav")
        with open(temp_file, 'w') as f:
            f.write("temp content")

        context.temp_files.append(temp_file)

        # 执行清理
        self.stage.cleanup(context)

        # 验证临时文件被删除
        self.assertFalse(os.path.exists(temp_file))

    def test_get_bgm_file_auto_selection(self):
        """测试BGM文件自动选择"""
        context = self.create_test_context(use_bgm=True, bgm_file=None)
        context.bgm_params.bgm_file = None

        # 模拟BGM目录中有文件
        bgm_dir = os.path.join(self.test_dir, "bgm")
        os.makedirs(bgm_dir, exist_ok=True)
        auto_bgm_file = os.path.join(bgm_dir, "auto_bgm.mp3")
        with open(auto_bgm_file, 'w') as f:
            f.write("auto bgm content")

        with patch.object(self.stage, '_auto_select_bgm', return_value=auto_bgm_file):
            result = self.stage.process(context)

            self.assertIsInstance(result, PipelineContext)

    def test_bgm_volume_validation(self):
        """测试BGM音量参数验证"""
        context = self.create_test_context()

        # 测试无效音量
        context.bgm_params.bgm_volume = 2.0  # 超过1.0

        with self.assertRaises(BGMProcessingError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("BGM音量", str(cm.exception))

    def test_fade_duration_validation(self):
        """测试淡入淡出时长验证"""
        context = self.create_test_context()

        # 测试无效淡入淡出时长
        context.bgm_params.fade_duration = -1.0

        with self.assertRaises(BGMProcessingError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("淡入淡出时长", str(cm.exception))

    @patch('pipeline.bgm_stage.AudioFileClip')
    def test_bgm_duration_shorter_than_primary(self, mock_audio_clip):
        """测试BGM时长短于主音频的情况"""
        # 模拟主音频更长
        mock_primary = Mock()
        mock_primary.duration = 120.0  # 2分钟
        mock_bgm = Mock()
        mock_bgm.duration = 30.0  # 30秒

        mock_audio_clip.side_effect = [mock_primary, mock_bgm]

        # 模拟循环BGM
        mock_looped_bgm = Mock()
        mock_bgm.loop.return_value = mock_looped_bgm

        context = self.create_test_context()

        with patch('pipeline.bgm_stage.CompositeAudioClip') as mock_composite:
            mock_final = Mock()
            mock_composite.return_value = mock_final

            result = self.stage.process(context)

            # 验证BGM被循环
            mock_bgm.loop.assert_called_once()

    def test_error_recovery_suggestions(self):
        """测试错误恢复建议"""
        context = self.create_test_context()
        context.audio_file = "/nonexistent/audio.wav"

        with self.assertRaises(BGMProcessingError) as cm:
            self.stage.validate_inputs(context)

        error = cm.exception
        self.assertTrue(len(error.recovery_suggestions) > 0)
        self.assertTrue(any("检查" in suggestion for suggestion in error.recovery_suggestions))


if __name__ == '__main__':
    unittest.main()