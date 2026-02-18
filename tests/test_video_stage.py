#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
视频创建阶段测试
测试视频阶段的核心功能和错误处理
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

from pipeline.video_stage import VideoCreationStage
from pipeline.base import PipelineContext
from models import VideoCreationParams
from exceptions import VideoCreationError


class TestVideoCreationStage(unittest.TestCase):
    """视频创建阶段测试类"""

    def setUp(self):
        """设置测试环境"""
        self.test_dir = tempfile.mkdtemp()
        self.stage = VideoCreationStage()

        # 创建测试文件路径
        self.images_folder = os.path.join(self.test_dir, "images")
        self.audio_file = os.path.join(self.test_dir, "audio.wav")
        self.subtitle_file = os.path.join(self.test_dir, "subtitles.srt")
        self.output_path = os.path.join(self.test_dir, "output.mp4")

        # 创建测试目录和文件
        os.makedirs(self.images_folder)
        with open(self.audio_file, 'w') as f:
            f.write("fake audio content")
        with open(self.subtitle_file, 'w') as f:
            f.write("1\n00:00:00,000 --> 00:00:02,000\n测试字幕\n\n")

        # 创建测试图片
        for i in range(3):
            img_path = os.path.join(self.images_folder, f"image_{i}.jpg")
            with open(img_path, 'w') as f:
                f.write(f"fake image {i}")

    def tearDown(self):
        """清理测试环境"""
        shutil.rmtree(self.test_dir, ignore_errors=True)

    def create_test_context(self, enable_effects=True):
        """创建测试上下文"""
        video_params = VideoCreationParams(
            images_folder=self.images_folder,
            audio_file=self.audio_file,
            subtitle_file=self.subtitle_file,
            output_path=self.output_path,
            config={
                'video_width': 1080,
                'video_height': 1920,
                'fps': 24,
                'enable_effects': enable_effects,
                'enable_transitions': True,
                'quality_preset': 'standard'
            }
        )

        config = {
            'video_width': 1080,
            'video_height': 1920,
            'fps': 24,
            'enable_effects': enable_effects,
            'enable_transitions': True,
            'quality_preset': 'standard',
            'bitrate': '5000k'
        }

        context = PipelineContext()
        context.images_folder = self.images_folder
        context.audio_file = self.audio_file
        context.subtitle_file = self.subtitle_file
        context.video_params = video_params
        context.config = config
        context.temp_files = []

        return context

    def test_stage_initialization(self):
        """测试阶段初始化"""
        self.assertEqual(self.stage.stage_name, "video_creation")
        self.assertIsNotNone(self.stage.stage_name)

    def test_validate_inputs_success(self):
        """测试输入验证成功"""
        context = self.create_test_context()

        # 应该验证成功
        self.assertTrue(self.stage.validate_inputs(context))

    def test_validate_inputs_missing_images_folder(self):
        """测试缺少图片目录的验证"""
        context = self.create_test_context()
        context.images_folder = "/nonexistent/images"

        with self.assertRaises(VideoCreationError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("图片目录不存在", str(cm.exception))

    def test_validate_inputs_empty_images_folder(self):
        """测试空图片目录的验证"""
        context = self.create_test_context()

        # 清空图片目录
        for file in os.listdir(self.images_folder):
            os.remove(os.path.join(self.images_folder, file))

        with self.assertRaises(VideoCreationError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("图片目录为空", str(cm.exception))

    def test_validate_inputs_missing_audio(self):
        """测试缺少音频文件的验证"""
        context = self.create_test_context()
        context.audio_file = "/nonexistent/audio.wav"

        with self.assertRaises(VideoCreationError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("音频文件不存在", str(cm.exception))

    def test_validate_inputs_missing_video_params(self):
        """测试缺少视频参数的验证"""
        context = self.create_test_context()
        context.video_params = None

        with self.assertRaises(VideoCreationError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("视频参数未设置", str(cm.exception))

    @patch('pipeline.video_stage.VideoFileClip')
    @patch('pipeline.video_stage.ImageSequenceClip')
    @patch('pipeline.video_stage.AudioFileClip')
    @patch('pipeline.video_stage.CompositeVideoClip')
    def test_process_success(self, mock_composite, mock_audio, mock_image_seq, mock_video):
        """测试视频创建成功"""
        # 模拟音频文件
        mock_audio_clip = Mock()
        mock_audio_clip.duration = 10.0
        mock_audio.return_value = mock_audio_clip

        # 模拟图片序列
        mock_image_sequence = Mock()
        mock_image_sequence.duration = 10.0
        mock_image_seq.return_value = mock_image_sequence

        # 模拟最终视频
        mock_final_video = Mock()
        mock_composite.return_value = mock_final_video

        context = self.create_test_context()

        result = self.stage.process(context)

        # 验证结果
        self.assertIsInstance(result, PipelineContext)
        self.assertEqual(result.output_file, self.output_path)

        # 验证视频创建调用
        mock_audio.assert_called_once_with(self.audio_file)
        mock_image_seq.assert_called_once()
        mock_final_video.write_videofile.assert_called_once()

    @patch('pipeline.video_stage.AudioFileClip')
    def test_process_audio_loading_error(self, mock_audio):
        """测试音频加载错误"""
        mock_audio.side_effect = Exception("音频加载失败")

        context = self.create_test_context()

        with self.assertRaises(VideoCreationError) as cm:
            self.stage.process(context)

        self.assertIn("音频文件加载失败", str(cm.exception))

    @patch('pipeline.video_stage.AudioFileClip')
    @patch('pipeline.video_stage.ImageSequenceClip')
    def test_process_image_sequence_error(self, mock_image_seq, mock_audio):
        """测试图片序列创建错误"""
        # 模拟音频正常
        mock_audio_clip = Mock()
        mock_audio_clip.duration = 10.0
        mock_audio.return_value = mock_audio_clip

        # 模拟图片序列失败
        mock_image_seq.side_effect = Exception("图片序列创建失败")

        context = self.create_test_context()

        with self.assertRaises(VideoCreationError) as cm:
            self.stage.process(context)

        self.assertIn("图片序列创建失败", str(cm.exception))

    @patch('pipeline.video_stage.AudioFileClip')
    @patch('pipeline.video_stage.ImageSequenceClip')
    @patch('pipeline.video_stage.CompositeVideoClip')
    def test_process_video_composition_error(self, mock_composite, mock_image_seq, mock_audio):
        """测试视频合成错误"""
        # 模拟音频和图片序列正常
        mock_audio_clip = Mock()
        mock_audio_clip.duration = 10.0
        mock_audio.return_value = mock_audio_clip

        mock_image_sequence = Mock()
        mock_image_sequence.duration = 10.0
        mock_image_seq.return_value = mock_image_sequence

        # 模拟合成失败
        mock_composite.side_effect = Exception("视频合成失败")

        context = self.create_test_context()

        with self.assertRaises(VideoCreationError) as cm:
            self.stage.process(context)

        self.assertIn("视频合成失败", str(cm.exception))

    def test_process_with_effects(self):
        """测试启用特效的处理"""
        context = self.create_test_context(enable_effects=True)

        with patch('pipeline.video_stage.AudioFileClip') as mock_audio:
            with patch('pipeline.video_stage.ImageSequenceClip') as mock_image_seq:
                with patch('pipeline.video_stage.CompositeVideoClip') as mock_composite:
                    # 设置模拟返回值
                    mock_audio_clip = Mock()
                    mock_audio_clip.duration = 10.0
                    mock_audio.return_value = mock_audio_clip

                    mock_image_sequence = Mock()
                    mock_image_sequence.duration = 10.0
                    mock_image_seq.return_value = mock_image_sequence

                    mock_final_video = Mock()
                    mock_composite.return_value = mock_final_video

                    result = self.stage.process(context)

                    # 验证特效被应用
                    self.assertIsInstance(result, PipelineContext)

    def test_process_without_effects(self):
        """测试禁用特效的处理"""
        context = self.create_test_context(enable_effects=False)

        with patch('pipeline.video_stage.AudioFileClip') as mock_audio:
            with patch('pipeline.video_stage.ImageSequenceClip') as mock_image_seq:
                with patch('pipeline.video_stage.CompositeVideoClip') as mock_composite:
                    # 设置模拟返回值
                    mock_audio_clip = Mock()
                    mock_audio_clip.duration = 10.0
                    mock_audio.return_value = mock_audio_clip

                    mock_image_sequence = Mock()
                    mock_image_sequence.duration = 10.0
                    mock_image_seq.return_value = mock_image_sequence

                    mock_final_video = Mock()
                    mock_composite.return_value = mock_final_video

                    result = self.stage.process(context)

                    # 验证处理正常
                    self.assertIsInstance(result, PipelineContext)

    def test_process_with_subtitles(self):
        """测试包含字幕的处理"""
        context = self.create_test_context()

        with patch('pipeline.video_stage.AudioFileClip') as mock_audio:
            with patch('pipeline.video_stage.ImageSequenceClip') as mock_image_seq:
                with patch('pipeline.video_stage.CompositeVideoClip') as mock_composite:
                    with patch('pipeline.video_stage.SubtitlesClip') as mock_subtitles:
                        # 设置模拟返回值
                        mock_audio_clip = Mock()
                        mock_audio_clip.duration = 10.0
                        mock_audio.return_value = mock_audio_clip

                        mock_image_sequence = Mock()
                        mock_image_sequence.duration = 10.0
                        mock_image_seq.return_value = mock_image_sequence

                        mock_subtitle_clip = Mock()
                        mock_subtitles.return_value = mock_subtitle_clip

                        mock_final_video = Mock()
                        mock_composite.return_value = mock_final_video

                        result = self.stage.process(context)

                        # 验证字幕被添加
                        mock_subtitles.assert_called_once()

    def test_process_without_subtitles(self):
        """测试不包含字幕的处理"""
        context = self.create_test_context()
        context.subtitle_file = None

        with patch('pipeline.video_stage.AudioFileClip') as mock_audio:
            with patch('pipeline.video_stage.ImageSequenceClip') as mock_image_seq:
                with patch('pipeline.video_stage.CompositeVideoClip') as mock_composite:
                    # 设置模拟返回值
                    mock_audio_clip = Mock()
                    mock_audio_clip.duration = 10.0
                    mock_audio.return_value = mock_audio_clip

                    mock_image_sequence = Mock()
                    mock_image_sequence.duration = 10.0
                    mock_image_seq.return_value = mock_image_sequence

                    mock_final_video = Mock()
                    mock_composite.return_value = mock_final_video

                    result = self.stage.process(context)

                    # 验证处理正常
                    self.assertIsInstance(result, PipelineContext)

    def test_image_duration_calculation(self):
        """测试图片持续时间计算"""
        context = self.create_test_context()

        with patch('pipeline.video_stage.AudioFileClip') as mock_audio:
            # 设置音频时长
            mock_audio_clip = Mock()
            mock_audio_clip.duration = 12.0  # 12秒音频
            mock_audio.return_value = mock_audio_clip

            with patch('pipeline.video_stage.ImageSequenceClip') as mock_image_seq:
                with patch('pipeline.video_stage.CompositeVideoClip') as mock_composite:
                    mock_image_sequence = Mock()
                    mock_image_seq.return_value = mock_image_sequence

                    mock_final_video = Mock()
                    mock_composite.return_value = mock_final_video

                    result = self.stage.process(context)

                    # 验证图片序列被创建
                    mock_image_seq.assert_called_once()
                    call_args = mock_image_seq.call_args

                    # 验证FPS参数
                    self.assertIn('fps', call_args.kwargs)

    def test_progress_callback(self):
        """测试进度回调"""
        context = self.create_test_context()

        # 添加进度回调
        progress_calls = []
        def progress_callback(stage, progress, message):
            progress_calls.append((stage, progress, message))

        context.progress_callback = progress_callback

        with patch('pipeline.video_stage.AudioFileClip') as mock_audio:
            with patch('pipeline.video_stage.ImageSequenceClip') as mock_image_seq:
                with patch('pipeline.video_stage.CompositeVideoClip') as mock_composite:
                    # 设置模拟返回值
                    mock_audio_clip = Mock()
                    mock_audio_clip.duration = 10.0
                    mock_audio.return_value = mock_audio_clip

                    mock_image_sequence = Mock()
                    mock_image_sequence.duration = 10.0
                    mock_image_seq.return_value = mock_image_sequence

                    mock_final_video = Mock()
                    mock_composite.return_value = mock_final_video

                    result = self.stage.process(context)

                    # 验证进度回调被调用
                    self.assertTrue(len(progress_calls) > 0)
                    self.assertTrue(any("视频" in call[2] for call in progress_calls))

    def test_cleanup_temp_files(self):
        """测试临时文件清理"""
        context = self.create_test_context()

        # 创建临时文件
        temp_file = os.path.join(self.test_dir, "temp_video.mp4")
        with open(temp_file, 'w') as f:
            f.write("temp content")

        context.temp_files.append(temp_file)

        # 执行清理
        self.stage.cleanup(context)

        # 验证临时文件被删除
        self.assertFalse(os.path.exists(temp_file))

    def test_video_quality_settings(self):
        """测试视频质量设置"""
        context = self.create_test_context()
        context.config['quality_preset'] = 'high'

        with patch('pipeline.video_stage.AudioFileClip') as mock_audio:
            with patch('pipeline.video_stage.ImageSequenceClip') as mock_image_seq:
                with patch('pipeline.video_stage.CompositeVideoClip') as mock_composite:
                    # 设置模拟返回值
                    mock_audio_clip = Mock()
                    mock_audio_clip.duration = 10.0
                    mock_audio.return_value = mock_audio_clip

                    mock_image_sequence = Mock()
                    mock_image_sequence.duration = 10.0
                    mock_image_seq.return_value = mock_image_sequence

                    mock_final_video = Mock()
                    mock_composite.return_value = mock_final_video

                    result = self.stage.process(context)

                    # 验证高质量设置被应用
                    write_call = mock_final_video.write_videofile.call_args
                    if write_call:
                        # 检查是否使用了适当的编解码器设置
                        self.assertTrue('codec' in write_call.kwargs or len(write_call.args) > 1)

    def test_resolution_validation(self):
        """测试分辨率参数验证"""
        context = self.create_test_context()
        context.config['video_width'] = 0  # 无效宽度

        with self.assertRaises(VideoCreationError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("视频宽度", str(cm.exception))

    def test_fps_validation(self):
        """测试帧率参数验证"""
        context = self.create_test_context()
        context.config['fps'] = 0  # 无效帧率

        with self.assertRaises(VideoCreationError) as cm:
            self.stage.validate_inputs(context)

        self.assertIn("帧率", str(cm.exception))

    def test_output_directory_creation(self):
        """测试输出目录自动创建"""
        context = self.create_test_context()

        # 使用不存在的输出目录
        new_output_dir = os.path.join(self.test_dir, "new_output")
        context.video_params.output_path = os.path.join(new_output_dir, "video.mp4")

        with patch('pipeline.video_stage.AudioFileClip') as mock_audio:
            with patch('pipeline.video_stage.ImageSequenceClip') as mock_image_seq:
                with patch('pipeline.video_stage.CompositeVideoClip') as mock_composite:
                    # 设置模拟返回值
                    mock_audio_clip = Mock()
                    mock_audio_clip.duration = 10.0
                    mock_audio.return_value = mock_audio_clip

                    mock_image_sequence = Mock()
                    mock_image_sequence.duration = 10.0
                    mock_image_seq.return_value = mock_image_sequence

                    mock_final_video = Mock()
                    mock_composite.return_value = mock_final_video

                    result = self.stage.process(context)

                    # 验证输出目录被创建
                    self.assertTrue(os.path.exists(new_output_dir))

    def test_error_recovery_suggestions(self):
        """测试错误恢复建议"""
        context = self.create_test_context()
        context.images_folder = "/nonexistent/images"

        with self.assertRaises(VideoCreationError) as cm:
            self.stage.validate_inputs(context)

        error = cm.exception
        self.assertTrue(len(error.recovery_suggestions) > 0)
        self.assertTrue(any("检查" in suggestion for suggestion in error.recovery_suggestions))

    def test_large_image_handling(self):
        """测试大图片处理"""
        context = self.create_test_context()

        # 模拟大图片文件
        large_image = os.path.join(self.images_folder, "large_image.jpg")
        with open(large_image, 'w') as f:
            f.write("x" * 10000)  # 10KB 文件作为"大"文件的模拟

        with patch('pipeline.video_stage.os.path.getsize') as mock_getsize:
            mock_getsize.return_value = 50 * 1024 * 1024  # 模拟50MB

            with self.assertRaises(VideoCreationError) as cm:
                self.stage.validate_inputs(context)

            self.assertIn("图片文件过大", str(cm.exception))


if __name__ == '__main__':
    unittest.main()