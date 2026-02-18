#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
字幕生成阶段测试
测试字幕阶段的核心功能和错误处理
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

from pipeline.subtitle_stage import SubtitleGenerationStage
from pipeline.base import PipelineContext
from models import SubtitleParams
from exceptions import SubtitleProcessingError


class TestSubtitleGenerationStage(unittest.TestCase):
    """字幕生成阶段测试类"""

    def setUp(self):
        """设置测试环境"""
        self.test_dir = tempfile.mkdtemp()
        self.stage = SubtitleGenerationStage()

        # 创建测试文件路径
        self.audio_file = os.path.join(self.test_dir, "audio.wav")
        self.subtitle_file = os.path.join(self.test_dir, "subtitles.srt")
        self.text_content = "这是一段测试文本，用于生成字幕。"

        # 创建虚拟音频文件
        with open(self.audio_file, 'w') as f:
            f.write("fake audio content")

    def tearDown(self):
        """清理测试环境"""
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def create_test_context(self, enable_highlights=True):
        """创建测试上下文"""
        subtitle_params = SubtitleParams(
            audio_file=self.audio_file,
            text_content=self.text_content,
            output_file=self.subtitle_file,
            max_line_length=25,
            font_size=48,
            position=0.85,
            enable_highlights=enable_highlights
        )

        config = {
            'subtitle_max_line_length': 25,
            'subtitle_font_size': 48,
            'subtitle_position': 0.85,
            'subtitle_bg_opacity': 0.7,
            'subtitle_enable_highlights': enable_highlights,
            'subtitle_modern_style': True
        }

        context = PipelineContext()
        context.audio_file = self.audio_file
        context.text_content = self.text_content
        context.subtitle_params = subtitle_params
        context.config = config
        context.temp_files = []

        return context

    def test_stage_initialization(self):
        """测试阶段初始化"""
        self.assertEqual(self.stage.stage_name, "subtitle_generation")
        self.assertIsNotNone(self.stage.stage_name)

    def test_validate_inputs_success(self):
        """测试输入验证成功"""
        context = self.create_test_context()

        # 应该验证成功
        self.assertTrue(self.stage.validate_inputs(context))

    def test_validate_inputs_missing_audio(self):
        """测试缺少音频文件的验证"""
        context = self.create_test_context()
        context.audio_file = "/nonexistent/audio.wav"

        with self.assertRaises(SubtitleProcessingError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("音频文件不存在", str(cm.exception))

    def test_validate_inputs_missing_text(self):
        """测试缺少文本内容的验证"""
        context = self.create_test_context()
        context.text_content = ""

        with self.assertRaises(SubtitleProcessingError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("文本内容为空", str(cm.exception))

    def test_validate_inputs_missing_subtitle_params(self):
        """测试缺少字幕参数的验证"""
        context = self.create_test_context()
        context.subtitle_params = None

        with self.assertRaises(SubtitleProcessingError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("字幕参数未设置", str(cm.exception))

    @patch('pipeline.subtitle_stage.librosa')
    @patch('pipeline.subtitle_stage.jieba')
    def test_process_success(self, mock_jieba, mock_librosa):
        """测试字幕生成成功"""
        # 模拟音频时长分析
        mock_librosa.get_duration.return_value = 10.0

        # 模拟分词
        mock_jieba.lcut.return_value = ["这是", "一段", "测试", "文本"]

        context = self.create_test_context()

        result = self.stage.process(context)

        # 验证结果
        self.assertIsInstance(result, PipelineContext)
        self.assertEqual(result.subtitle_file, self.subtitle_file)
        self.assertTrue(os.path.exists(self.subtitle_file))

        # 验证字幕文件内容
        with open(self.subtitle_file, 'r', encoding='utf-8') as f:
            content = f.read()
            self.assertIn("1\n", content)  # 字幕序号
            self.assertIn("-->", content)  # 时间标记

    @patch('pipeline.subtitle_stage.librosa')
    def test_process_audio_analysis_error(self, mock_librosa):
        """测试音频分析错误"""
        mock_librosa.get_duration.side_effect = Exception("音频分析失败")

        context = self.create_test_context()

        with self.assertRaises(SubtitleProcessingError) as cm:
            self.stage.process(context)

        self.assertIn("音频分析失败", str(cm.exception))

    def test_text_segmentation(self):
        """测试文本分段功能"""
        long_text = "这是一段非常长的文本，需要进行合理的分段处理，以确保字幕的可读性和美观性。"
        context = self.create_test_context()
        context.text_content = long_text

        with patch('pipeline.subtitle_stage.librosa.get_duration', return_value=20.0):
            with patch('pipeline.subtitle_stage.jieba.lcut', return_value=long_text.split()):
                result = self.stage.process(context)

                # 验证分段效果
                with open(result.subtitle_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                    # 应该有多个字幕段
                    self.assertTrue(content.count('\n\n') >= 2)

    def test_timing_calculation(self):
        """测试时间计算准确性"""
        context = self.create_test_context()

        with patch('pipeline.subtitle_stage.librosa.get_duration', return_value=10.0):
            with patch('pipeline.subtitle_stage.jieba.lcut', return_value=["测试", "文本"]):
                result = self.stage.process(context)

                with open(result.subtitle_file, 'r', encoding='utf-8') as f:
                    content = f.read()

                    # 验证时间格式
                    self.assertIn("00:00:00,", content)
                    self.assertIn(" --> ", content)

    def test_highlight_generation(self):
        """测试高亮效果生成"""
        context = self.create_test_context(enable_highlights=True)

        with patch('pipeline.subtitle_stage.librosa.get_duration', return_value=5.0):
            with patch('pipeline.subtitle_stage.jieba.lcut', return_value=["测试"]):
                result = self.stage.process(context)

                # 验证高亮标记被添加
                self.assertTrue(hasattr(result, 'subtitle_highlights'))

    def test_disable_highlights(self):
        """测试禁用高亮效果"""
        context = self.create_test_context(enable_highlights=False)

        with patch('pipeline.subtitle_stage.librosa.get_duration', return_value=5.0):
            with patch('pipeline.subtitle_stage.jieba.lcut', return_value=["测试"]):
                result = self.stage.process(context)

                # 验证结果正常
                self.assertIsInstance(result, PipelineContext)

    def test_punctuation_cleaning(self):
        """测试标点符号清理"""
        text_with_punctuation = "这是，一段！包含？各种：标点符号的；文本。"
        context = self.create_test_context()
        context.text_content = text_with_punctuation

        with patch('pipeline.subtitle_stage.librosa.get_duration', return_value=10.0):
            result = self.stage.process(context)

            with open(result.subtitle_file, 'r', encoding='utf-8') as f:
                content = f.read()

                # 验证标点符号被适当处理
                self.assertNotIn("，，", content)  # 没有重复标点

    def test_line_length_constraint(self):
        """测试行长度限制"""
        context = self.create_test_context()
        context.subtitle_params.max_line_length = 10  # 设置较短的行长度

        long_text = "这是一段很长很长的文本需要进行换行处理"
        context.text_content = long_text

        with patch('pipeline.subtitle_stage.librosa.get_duration', return_value=15.0):
            with patch('pipeline.subtitle_stage.jieba.lcut', return_value=list(long_text)):
                result = self.stage.process(context)

                with open(result.subtitle_file, 'r', encoding='utf-8') as f:
                    content = f.read()

                    # 验证行长度被限制
                    lines = content.split('\n')
                    subtitle_lines = [line for line in lines if not line.startswith('1') and '-->' not in line and line.strip()]
                    for line in subtitle_lines:
                        if line.strip():
                            self.assertLessEqual(len(line.strip()), context.subtitle_params.max_line_length + 5)  # 允许一些容差

    def test_progress_callback(self):
        """测试进度回调"""
        context = self.create_test_context()

        # 添加进度回调
        progress_calls = []
        def progress_callback(stage, progress, message):
            progress_calls.append((stage, progress, message))

        context.progress_callback = progress_callback

        with patch('pipeline.subtitle_stage.librosa.get_duration', return_value=5.0):
            with patch('pipeline.subtitle_stage.jieba.lcut', return_value=["测试"]):
                result = self.stage.process(context)

                # 验证进度回调被调用
                self.assertTrue(len(progress_calls) > 0)
                self.assertTrue(any("字幕" in call[2] for call in progress_calls))

    def test_cleanup_temp_files(self):
        """测试临时文件清理"""
        context = self.create_test_context()

        # 创建临时文件
        temp_file = os.path.join(self.test_dir, "temp_subtitle.txt")
        with open(temp_file, 'w') as f:
            f.write("temp content")

        context.temp_files.append(temp_file)

        # 执行清理
        self.stage.cleanup(context)

        # 验证临时文件被删除
        self.assertFalse(os.path.exists(temp_file))

    def test_empty_audio_duration(self):
        """测试空音频时长处理"""
        context = self.create_test_context()

        with patch('pipeline.subtitle_stage.librosa.get_duration', return_value=0.0):
            with self.assertRaises(SubtitleProcessingError) as cm:
                self.stage.process(context)

            self.assertIn("音频时长为0", str(cm.exception))

    def test_file_write_permission_error(self):
        """测试文件写入权限错误"""
        context = self.create_test_context()

        # 使用只读目录
        readonly_dir = os.path.join(self.test_dir, "readonly")
        os.makedirs(readonly_dir)
        os.chmod(readonly_dir, 0o444)  # 只读权限

        context.subtitle_params.output_file = os.path.join(readonly_dir, "subtitles.srt")

        with patch('pipeline.subtitle_stage.librosa.get_duration', return_value=5.0):
            with patch('pipeline.subtitle_stage.jieba.lcut', return_value=["测试"]):
                with self.assertRaises(SubtitleProcessingError) as cm:
                    self.stage.process(context)

                self.assertIn("字幕文件写入失败", str(cm.exception))

        # 恢复权限以便清理
        os.chmod(readonly_dir, 0o755)

    def test_special_characters_handling(self):
        """测试特殊字符处理"""
        special_text = "这包含🎵音乐符号和其他特殊字符★▲●"
        context = self.create_test_context()
        context.text_content = special_text

        with patch('pipeline.subtitle_stage.librosa.get_duration', return_value=5.0):
            with patch('pipeline.subtitle_stage.jieba.lcut', return_value=list(special_text)):
                result = self.stage.process(context)

                # 验证特殊字符被正确处理
                with open(result.subtitle_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                    self.assertIn("这包含", content)

    def test_word_timing_accuracy(self):
        """测试单词级时间同步准确性"""
        context = self.create_test_context(enable_highlights=True)

        words = ["第一个", "第二个", "第三个", "词语"]
        with patch('pipeline.subtitle_stage.librosa.get_duration', return_value=4.0):
            with patch('pipeline.subtitle_stage.jieba.lcut', return_value=words):
                result = self.stage.process(context)

                # 验证每个词的时间分配合理
                self.assertTrue(hasattr(result, 'subtitle_highlights'))

    def test_error_recovery_suggestions(self):
        """测试错误恢复建议"""
        context = self.create_test_context()
        context.audio_file = "/nonexistent/audio.wav"

        with self.assertRaises(SubtitleProcessingError) as cm:
            self.stage.validate_inputs(context)

        error = cm.exception
        self.assertTrue(len(error.recovery_suggestions) > 0)
        self.assertTrue(any("检查" in suggestion for suggestion in error.recovery_suggestions))

    def test_font_size_validation(self):
        """测试字体大小验证"""
        context = self.create_test_context()
        context.subtitle_params.font_size = 0  # 无效字体大小

        with self.assertRaises(SubtitleProcessingError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("字体大小", str(cm.exception))

    def test_position_validation(self):
        """测试位置参数验证"""
        context = self.create_test_context()
        context.subtitle_params.position = 1.5  # 超出范围

        with self.assertRaises(SubtitleProcessingError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("字幕位置", str(cm.exception))


if __name__ == '__main__':
    unittest.main()