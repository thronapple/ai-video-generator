#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
AudioProcessingStage单元测试
验证音频处理阶段的各项功能
"""

import unittest
import tempfile
import os
import shutil
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.audio_stage import AudioProcessingStage
from pipeline.base import PipelineContext
from models import AudioProcessingParams, FileInfo, ProcessingResult
from exceptions import AudioProcessingError, FileProcessingError, DependencyError


class TestAudioProcessingStage(unittest.TestCase):
    """AudioProcessingStage测试类"""

    def setUp(self):
        """测试前准备"""
        self.stage = AudioProcessingStage()
        self.temp_dir = tempfile.mkdtemp()

        # 创建测试目录
        self.text_folder = os.path.join(self.temp_dir, "text")
        self.audio_folder = os.path.join(self.temp_dir, "audio")
        os.makedirs(self.text_folder)
        os.makedirs(self.audio_folder)

        # 创建测试文本文件
        self.test_text_file = os.path.join(self.text_folder, "test.txt")
        with open(self.test_text_file, 'w', encoding='utf-8') as f:
            f.write("这是一个测试文本内容，用于音频处理测试。")

        # 创建测试上下文
        self.context = PipelineContext(
            project_config={
                'text_folder': self.text_folder,
                'audio_folder': self.audio_folder,
                'config': {
                    'use_edge_tts': False,
                    'tts_voice': 'zh-CN-YunjianNeural',
                    'tts_rate': '-5%',
                    'use_pronunciation_fixes': False
                }
            },
            working_dir=self.temp_dir
        )

    def tearDown(self):
        """测试后清理"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_init(self):
        """测试初始化"""
        self.assertEqual(self.stage.name, "audio_processing")
        self.assertEqual(self.stage.description, "音频生成和处理阶段")

    def test_validate_input_success(self):
        """测试输入验证成功"""
        result = self.stage.validate_input(self.context)
        self.assertTrue(result)

    def test_validate_input_missing_text_folder(self):
        """测试缺少text_folder配置"""
        context = PipelineContext(
            project_config={'audio_folder': self.audio_folder},
            working_dir=self.temp_dir
        )
        result = self.stage.validate_input(context)
        self.assertFalse(result)

    def test_validate_input_missing_audio_folder(self):
        """测试缺少audio_folder配置"""
        context = PipelineContext(
            project_config={'text_folder': self.text_folder},
            working_dir=self.temp_dir
        )
        result = self.stage.validate_input(context)
        self.assertFalse(result)

    def test_validate_input_text_folder_not_exists(self):
        """测试文本目录不存在"""
        context = PipelineContext(
            project_config={
                'text_folder': '/nonexistent/path',
                'audio_folder': self.audio_folder
            },
            working_dir=self.temp_dir
        )
        result = self.stage.validate_input(context)
        self.assertFalse(result)

    def test_extract_audio_params(self):
        """测试音频参数提取"""
        config = {
            'use_edge_tts': True,
            'tts_voice': 'zh-CN-XiaoxiaoNeural',
            'tts_rate': '+10%',
            'tts_volume': '+5%',
            'tts_pitch': '+50Hz',
            'use_pronunciation_fixes': True,
            'audio_quality': 'high'
        }

        params = self.stage._extract_audio_params(config)

        self.assertIsInstance(params, AudioProcessingParams)
        self.assertTrue(params.use_edge_tts)
        self.assertEqual(params.tts_voice, 'zh-CN-XiaoxiaoNeural')
        self.assertEqual(params.tts_rate, '+10%')
        self.assertEqual(params.tts_volume, '+5%')
        self.assertEqual(params.tts_pitch, '+50Hz')
        self.assertTrue(params.use_pronunciation_fixes)
        self.assertEqual(params.quality_preset, 'high')

    def test_load_text_content_success(self):
        """测试文本内容加载成功"""
        content = self.stage._load_text_content(self.text_folder)
        self.assertEqual(content, "这是一个测试文本内容，用于音频处理测试。")

    def test_load_text_content_no_files(self):
        """测试文本目录为空"""
        empty_dir = os.path.join(self.temp_dir, "empty")
        os.makedirs(empty_dir)

        with self.assertRaises(FileProcessingError) as cm:
            self.stage._load_text_content(empty_dir)

        self.assertIn("文本目录为空", str(cm.exception))

    def test_load_text_content_empty_file(self):
        """测试空文本文件"""
        empty_file = os.path.join(self.text_folder, "empty.txt")
        with open(empty_file, 'w', encoding='utf-8') as f:
            f.write("")

        # 删除原测试文件，只保留空文件
        os.remove(self.test_text_file)

        with self.assertRaises(FileProcessingError) as cm:
            self.stage._load_text_content(self.text_folder)

        self.assertIn("文本文件为空", str(cm.exception))

    def test_select_existing_audio_success(self):
        """测试选择现有音频文件成功"""
        # 创建测试音频文件
        test_audio = os.path.join(self.audio_folder, "test.mp3")
        with open(test_audio, 'wb') as f:
            f.write(b"fake audio content")

        result = self.stage._select_existing_audio(self.audio_folder)

        self.assertIsInstance(result, ProcessingResult)
        self.assertTrue(result.success)
        self.assertEqual(result.data, test_audio)
        self.assertEqual(result.metadata['method'], 'existing')

    def test_select_existing_audio_multiple_files(self):
        """测试多个音频文件时选择最新的"""
        # 创建多个音频文件
        audio1 = os.path.join(self.audio_folder, "audio1.mp3")
        audio2 = os.path.join(self.audio_folder, "audio2.wav")

        with open(audio1, 'wb') as f:
            f.write(b"audio1 content")

        # 稍后创建第二个文件
        import time
        time.sleep(0.1)
        with open(audio2, 'wb') as f:
            f.write(b"audio2 content")

        result = self.stage._select_existing_audio(self.audio_folder)

        self.assertTrue(result.success)
        self.assertEqual(result.data, audio2)  # 应该选择最新的
        self.assertTrue(len(result.warnings) > 0)  # 应该有警告

    def test_select_existing_audio_no_files(self):
        """测试音频目录为空"""
        with self.assertRaises(AudioProcessingError) as cm:
            self.stage._select_existing_audio(self.audio_folder)

        self.assertIn("音频目录为空", str(cm.exception))

    @patch('utils.get_audio_duration')
    def test_validate_audio_file_success(self, mock_get_duration):
        """测试音频文件验证成功"""
        # 创建测试音频文件
        test_audio = os.path.join(self.audio_folder, "test.wav")
        with open(test_audio, 'wb') as f:
            f.write(b"fake audio content")

        mock_get_duration.return_value = 10.5

        audio_info = self.stage._validate_audio_file(test_audio)

        self.assertIsInstance(audio_info, FileInfo)
        self.assertEqual(audio_info.path, test_audio)
        self.assertEqual(audio_info.format, 'wav')
        self.assertEqual(audio_info.duration, 10.5)
        self.assertGreater(audio_info.size, 0)

    def test_validate_audio_file_not_exists(self):
        """测试音频文件不存在"""
        nonexistent_file = os.path.join(self.audio_folder, "nonexistent.mp3")

        with self.assertRaises(AudioProcessingError) as cm:
            self.stage._validate_audio_file(nonexistent_file)

        self.assertIn("音频文件不存在", str(cm.exception))

    @patch('utils.get_audio_duration')
    def test_validate_audio_file_invalid_duration(self, mock_get_duration):
        """测试音频时长无效"""
        test_audio = os.path.join(self.audio_folder, "test.wav")
        with open(test_audio, 'wb') as f:
            f.write(b"fake audio content")

        mock_get_duration.return_value = 0

        with self.assertRaises(AudioProcessingError) as cm:
            self.stage._validate_audio_file(test_audio)

        self.assertIn("音频文件时长无效", str(cm.exception))

    @patch('edge_tts_py.generate_speech_for_book_review')
    def test_generate_tts_audio_success(self, mock_generate):
        """测试TTS音频生成成功"""
        # 模拟TTS生成成功
        test_audio = os.path.join(self.audio_folder, "generated.wav")
        with open(test_audio, 'wb') as f:
            f.write(b"fake generated audio content")

        mock_generate.return_value = (test_audio, None)

        params = AudioProcessingParams(use_edge_tts=True)
        result = self.stage._generate_tts_audio(params, "测试文本", self.audio_folder)

        self.assertTrue(result.success)
        self.assertEqual(result.metadata['method'], 'tts')
        mock_generate.assert_called_once()

    @patch('edge_tts_py.generate_speech_for_book_review')
    def test_generate_tts_audio_no_output(self, mock_generate):
        """测试TTS生成失败（无输出文件）"""
        mock_generate.return_value = (None, None)

        params = AudioProcessingParams(use_edge_tts=True)

        with self.assertRaises(AudioProcessingError) as cm:
            self.stage._generate_tts_audio(params, "测试文本", self.audio_folder)

        self.assertIn("TTS生成失败", str(cm.exception))

    def test_generate_tts_audio_missing_dependency(self):
        """测试缺少Edge TTS依赖"""
        with patch.dict('sys.modules', {'edge_tts_py': None}):
            params = AudioProcessingParams(use_edge_tts=True)

            with self.assertRaises(DependencyError) as cm:
                self.stage._generate_tts_audio(params, "测试文本", self.audio_folder)

            self.assertIn("Edge TTS模块未安装", str(cm.exception))

    @patch('utils.get_audio_duration')
    def test_process_existing_audio(self, mock_get_duration):
        """测试处理现有音频文件"""
        # 创建测试音频文件
        test_audio = os.path.join(self.audio_folder, "test.mp3")
        with open(test_audio, 'wb') as f:
            f.write(b"fake audio content")

        mock_get_duration.return_value = 15.0

        result_context = self.stage.process(self.context)

        # 验证上下文更新
        self.assertEqual(result_context.get_asset('audio_file'), test_audio)
        self.assertEqual(result_context.get_asset('audio_duration'), 15.0)
        self.assertIsNotNone(result_context.get_asset('text_content'))
        self.assertIsNotNone(result_context.get_asset('audio_info'))
        self.assertIsNotNone(result_context.get_asset('audio_params'))

        # 验证元数据
        audio_metadata = result_context.metadata['audio_processing']
        self.assertEqual(audio_metadata['method'], 'existing')
        self.assertEqual(audio_metadata['duration'], 15.0)

    def test_cleanup(self):
        """测试清理功能"""
        # cleanup当前是空实现，只测试不抛异常
        try:
            self.stage.cleanup(self.context)
        except Exception as e:
            self.fail(f"Cleanup raised exception: {e}")


class TestAudioProcessingStageIntegration(unittest.TestCase):
    """AudioProcessingStage集成测试"""

    def setUp(self):
        """测试前准备"""
        self.stage = AudioProcessingStage()
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """测试后清理"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_full_pipeline_execution(self):
        """测试完整的pipeline执行"""
        # 准备测试环境
        text_folder = os.path.join(self.temp_dir, "text")
        audio_folder = os.path.join(self.temp_dir, "audio")
        os.makedirs(text_folder)
        os.makedirs(audio_folder)

        # 创建测试文件
        with open(os.path.join(text_folder, "script.txt"), 'w', encoding='utf-8') as f:
            f.write("集成测试文本内容")

        with open(os.path.join(audio_folder, "audio.wav"), 'wb') as f:
            f.write(b"fake audio data for integration test")

        context = PipelineContext(
            project_config={
                'text_folder': text_folder,
                'audio_folder': audio_folder,
                'config': {
                    'use_edge_tts': False,
                    'audio_quality': 'standard'
                }
            },
            working_dir=self.temp_dir
        )

        # 执行stage
        with patch('utils.get_audio_duration', return_value=20.0):
            result_context = self.stage.execute(context)

        # 验证结果
        self.assertIsNotNone(result_context.get_asset('audio_file'))
        self.assertIsNotNone(result_context.get_asset('text_content'))
        self.assertEqual(result_context.get_asset('audio_duration'), 20.0)
        self.assertIn('audio_processing', result_context.metadata)


if __name__ == '__main__':
    unittest.main()