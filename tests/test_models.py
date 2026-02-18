#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
数据模型单元测试
验证数据模型的功能和验证逻辑
"""

import unittest
import tempfile
import os
import shutil
from pathlib import Path
from unittest.mock import patch

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import (
    ProcessingStatus, VideoFormat, AudioFormat, SubtitleFormat,
    ProcessingResult, FileInfo, AudioProcessingParams, SubtitleProcessingParams,
    BGMProcessingParams, VideoCreationParams, ProjectConfig, ProgressInfo,
    create_video_params_from_legacy, create_project_config_from_dict
)


class TestEnums(unittest.TestCase):
    """枚举类型测试"""

    def test_processing_status(self):
        """测试处理状态枚举"""
        self.assertEqual(ProcessingStatus.PENDING.value, "pending")
        self.assertEqual(ProcessingStatus.IN_PROGRESS.value, "in_progress")
        self.assertEqual(ProcessingStatus.COMPLETED.value, "completed")
        self.assertEqual(ProcessingStatus.FAILED.value, "failed")
        self.assertEqual(ProcessingStatus.CANCELLED.value, "cancelled")

    def test_video_format(self):
        """测试视频格式枚举"""
        self.assertEqual(VideoFormat.MP4.value, "mp4")
        self.assertEqual(VideoFormat.AVI.value, "avi")
        self.assertEqual(VideoFormat.MOV.value, "mov")
        self.assertEqual(VideoFormat.MKV.value, "mkv")

    def test_audio_format(self):
        """测试音频格式枚举"""
        self.assertEqual(AudioFormat.MP3.value, "mp3")
        self.assertEqual(AudioFormat.WAV.value, "wav")
        self.assertEqual(AudioFormat.AAC.value, "aac")
        self.assertEqual(AudioFormat.OGG.value, "ogg")

    def test_subtitle_format(self):
        """测试字幕格式枚举"""
        self.assertEqual(SubtitleFormat.SRT.value, "srt")
        self.assertEqual(SubtitleFormat.ASS.value, "ass")
        self.assertEqual(SubtitleFormat.VTT.value, "vtt")


class TestProcessingResult(unittest.TestCase):
    """ProcessingResult测试"""

    def test_init_success(self):
        """测试成功结果初始化"""
        result = ProcessingResult(
            success=True,
            data="test_data",
            metadata={"key": "value"}
        )

        self.assertTrue(result.success)
        self.assertEqual(result.data, "test_data")
        self.assertIsNone(result.error_message)
        self.assertEqual(len(result.warnings), 0)
        self.assertEqual(result.metadata["key"], "value")

    def test_init_failure(self):
        """测试失败结果初始化"""
        result = ProcessingResult(
            success=False,
            error_message="Test error",
            warnings=["Warning 1"]
        )

        self.assertFalse(result.success)
        self.assertEqual(result.error_message, "Test error")
        self.assertEqual(len(result.warnings), 1)

    def test_add_warning(self):
        """测试添加警告"""
        result = ProcessingResult(success=True)
        result.add_warning("Warning 1")
        result.add_warning("Warning 2")

        self.assertEqual(len(result.warnings), 2)
        self.assertIn("Warning 1", result.warnings)

    def test_add_metadata(self):
        """测试添加元数据"""
        result = ProcessingResult(success=True)
        result.add_metadata("key1", "value1")
        result.add_metadata("key2", 42)

        self.assertEqual(result.metadata["key1"], "value1")
        self.assertEqual(result.metadata["key2"], 42)

    def test_is_success(self):
        """测试成功检查"""
        success_result = ProcessingResult(success=True)
        failure_result = ProcessingResult(success=False)

        self.assertTrue(success_result.is_success())
        self.assertFalse(failure_result.is_success())

    def test_has_warnings(self):
        """测试警告检查"""
        result_no_warnings = ProcessingResult(success=True)
        result_with_warnings = ProcessingResult(success=True, warnings=["Warning"])

        self.assertFalse(result_no_warnings.has_warnings())
        self.assertTrue(result_with_warnings.has_warnings())


class TestFileInfo(unittest.TestCase):
    """FileInfo测试"""

    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp()
        self.test_file = os.path.join(self.temp_dir, "test.txt")
        with open(self.test_file, 'w') as f:
            f.write("test content")

    def tearDown(self):
        """测试后清理"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_init_basic(self):
        """测试基本初始化"""
        file_info = FileInfo(path=self.test_file)

        self.assertEqual(file_info.path, self.test_file)
        self.assertIsNotNone(file_info.created_at)
        self.assertEqual(file_info.format, "txt")  # 从路径推断

    def test_init_with_all_params(self):
        """测试完整参数初始化"""
        file_info = FileInfo(
            path=self.test_file,
            size=1024,
            format="custom",
            duration=10.5,
            metadata={"custom": "data"}
        )

        self.assertEqual(file_info.size, 1024)
        self.assertEqual(file_info.format, "custom")
        self.assertEqual(file_info.duration, 10.5)
        self.assertEqual(file_info.metadata["custom"], "data")

    def test_filename_property(self):
        """测试文件名属性"""
        file_info = FileInfo(path=self.test_file)
        self.assertEqual(file_info.filename, "test.txt")

    def test_exists_property(self):
        """测试存在性检查"""
        existing_file = FileInfo(path=self.test_file)
        nonexistent_file = FileInfo(path="/nonexistent/path.txt")

        self.assertTrue(existing_file.exists)
        self.assertFalse(nonexistent_file.exists)


class TestAudioProcessingParams(unittest.TestCase):
    """AudioProcessingParams测试"""

    def test_init_defaults(self):
        """测试默认值初始化"""
        params = AudioProcessingParams()

        self.assertFalse(params.use_edge_tts)
        self.assertEqual(params.tts_voice, "zh-CN-YunjianNeural")
        self.assertEqual(params.tts_rate, "-5%")
        self.assertEqual(params.tts_volume, "+0%")
        self.assertEqual(params.tts_pitch, "+0Hz")
        self.assertFalse(params.use_pronunciation_fixes)
        self.assertEqual(params.target_format, AudioFormat.WAV)
        self.assertEqual(params.quality_preset, "standard")

    def test_init_custom(self):
        """测试自定义值初始化"""
        params = AudioProcessingParams(
            use_edge_tts=True,
            tts_voice="zh-CN-XiaoxiaoNeural",
            tts_rate="+10%",
            quality_preset="high"
        )

        self.assertTrue(params.use_edge_tts)
        self.assertEqual(params.tts_voice, "zh-CN-XiaoxiaoNeural")
        self.assertEqual(params.tts_rate, "+10%")
        self.assertEqual(params.quality_preset, "high")


class TestSubtitleProcessingParams(unittest.TestCase):
    """SubtitleProcessingParams测试"""

    def test_init_defaults(self):
        """测试默认值初始化"""
        params = SubtitleProcessingParams()

        self.assertEqual(params.max_line_length, 25)
        self.assertEqual(params.font_size, 48)
        self.assertEqual(params.font_family, "Arial")
        self.assertEqual(params.position, 0.85)
        self.assertEqual(params.background_opacity, 0.7)
        self.assertEqual(params.text_color, "white")
        self.assertEqual(params.stroke_color, "black")
        self.assertEqual(params.stroke_width, 1)
        self.assertEqual(params.subtitle_format, SubtitleFormat.SRT)
        self.assertTrue(params.enable_highlights)
        self.assertTrue(params.modern_style)


class TestBGMProcessingParams(unittest.TestCase):
    """BGMProcessingParams测试"""

    def test_init_defaults(self):
        """测试默认值初始化"""
        params = BGMProcessingParams()

        self.assertTrue(params.use_bgm)
        self.assertEqual(params.bgm_volume, 0.1)
        self.assertEqual(params.original_volume, 1.0)
        self.assertEqual(params.fade_duration, 3.0)
        self.assertTrue(params.loop_bgm)
        self.assertFalse(params.auto_select)
        self.assertIsNone(params.preferred_mood)

    def test_volume_validation(self):
        """测试音量范围验证"""
        # 超出范围的值应被自动调整
        params = BGMProcessingParams(
            bgm_volume=1.5,  # 超过1.0
            original_volume=-0.1  # 小于0.0
        )

        self.assertEqual(params.bgm_volume, 1.0)
        self.assertEqual(params.original_volume, 0.0)


class TestVideoCreationParams(unittest.TestCase):
    """VideoCreationParams测试"""

    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp()
        self.images_folder = os.path.join(self.temp_dir, "images")
        self.audio_file = os.path.join(self.temp_dir, "audio.wav")

        os.makedirs(self.images_folder)
        with open(self.audio_file, 'wb') as f:
            f.write(b"fake audio content")

        # 创建测试图片
        for i in range(3):
            img_file = os.path.join(self.images_folder, f"image{i}.jpg")
            with open(img_file, 'wb') as f:
                f.write(b"fake image content")

    def tearDown(self):
        """测试后清理"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_init_success(self):
        """测试成功初始化"""
        output_path = os.path.join(self.temp_dir, "output", "video.mp4")

        params = VideoCreationParams(
            config={"test": "config"},
            images_folder=self.images_folder,
            audio_file=self.audio_file,
            output_path=output_path
        )

        self.assertEqual(params.images_folder, self.images_folder)
        self.assertEqual(params.audio_file, self.audio_file)
        self.assertEqual(params.output_path, output_path)
        self.assertEqual(params.video_width, 1080)
        self.assertEqual(params.video_height, 1920)

    def test_init_missing_images_folder(self):
        """测试图片目录不存在"""
        output_path = os.path.join(self.temp_dir, "output", "video.mp4")

        with self.assertRaises(ValueError) as cm:
            VideoCreationParams(
                config={"test": "config"},
                images_folder="/nonexistent/path",
                audio_file=self.audio_file,
                output_path=output_path
            )

        self.assertIn("图片目录不存在", str(cm.exception))

    def test_init_missing_audio_file(self):
        """测试音频文件不存在"""
        output_path = os.path.join(self.temp_dir, "output", "video.mp4")

        with self.assertRaises(ValueError) as cm:
            VideoCreationParams(
                config={"test": "config"},
                images_folder=self.images_folder,
                audio_file="/nonexistent/audio.wav",
                output_path=output_path
            )

        self.assertIn("音频文件不存在", str(cm.exception))

    def test_get_input_files(self):
        """测试获取输入文件信息"""
        output_path = os.path.join(self.temp_dir, "output", "video.mp4")

        params = VideoCreationParams(
            config={"test": "config"},
            images_folder=self.images_folder,
            audio_file=self.audio_file,
            output_path=output_path
        )

        files = params.get_input_files()

        self.assertIn('audio', files)
        self.assertEqual(files['audio'].path, self.audio_file)
        self.assertIn('images', files)
        self.assertEqual(len(files['images']), 3)

    def test_validate_success(self):
        """测试验证成功"""
        output_path = os.path.join(self.temp_dir, "output", "video.mp4")

        params = VideoCreationParams(
            config={"test": "config"},
            images_folder=self.images_folder,
            audio_file=self.audio_file,
            output_path=output_path
        )

        errors = params.validate()
        self.assertEqual(len(errors), 0)

    def test_validate_failures(self):
        """测试验证失败"""
        output_path = os.path.join(self.temp_dir, "output", "video.mp4")

        params = VideoCreationParams(
            config={},  # 空配置
            images_folder="",  # 空路径
            audio_file="",  # 空路径
            output_path="",  # 空路径
            fps=0,  # 无效fps
            video_width=0  # 无效尺寸
        )

        errors = params.validate()
        self.assertGreater(len(errors), 0)
        self.assertTrue(any("config 不能为空" in error for error in errors))
        self.assertTrue(any("fps 必须大于0" in error for error in errors))


class TestProjectConfig(unittest.TestCase):
    """ProjectConfig测试"""

    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """测试后清理"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_init_defaults(self):
        """测试默认值初始化"""
        config = ProjectConfig(
            project_id="test_project",
            name="Test Project"
        )

        self.assertEqual(config.project_id, "test_project")
        self.assertEqual(config.name, "Test Project")
        self.assertEqual(config.domain, "tech")
        self.assertEqual(config.project_dir, ".")
        self.assertIsInstance(config.audio_params, AudioProcessingParams)
        self.assertIsInstance(config.subtitle_params, SubtitleProcessingParams)
        self.assertIsInstance(config.bgm_params, BGMProcessingParams)

    def test_get_absolute_paths(self):
        """测试获取绝对路径"""
        config = ProjectConfig(
            project_id="test_project",
            name="Test Project",
            project_dir=self.temp_dir
        )

        paths = config.get_absolute_paths()

        self.assertEqual(paths['project_dir'], str(Path(self.temp_dir).absolute()))
        self.assertTrue(paths['images_folder'].startswith(str(Path(self.temp_dir).absolute())))

    def test_ensure_directories(self):
        """测试目录创建"""
        config = ProjectConfig(
            project_id="test_project",
            name="Test Project",
            project_dir=self.temp_dir
        )

        config.ensure_directories()

        paths = config.get_absolute_paths()
        for folder_name, folder_path in paths.items():
            if folder_name != 'project_dir':
                self.assertTrue(os.path.exists(folder_path))

    def test_to_legacy_format(self):
        """测试转换为遗留格式"""
        audio_params = AudioProcessingParams(use_edge_tts=True, tts_voice="test_voice")
        config = ProjectConfig(
            project_id="test_project",
            name="Test Project",
            project_dir=self.temp_dir,
            audio_params=audio_params
        )

        legacy = config.to_legacy_format()

        self.assertEqual(legacy['project_id'], "test_project")
        self.assertEqual(legacy['name'], "Test Project")
        self.assertTrue(legacy['config']['use_edge_tts'])
        self.assertEqual(legacy['config']['tts_voice'], "test_voice")


class TestProgressInfo(unittest.TestCase):
    """ProgressInfo测试"""

    def test_init(self):
        """测试初始化"""
        progress = ProgressInfo(
            stage="test_stage",
            progress=50,
            message="Testing",
            details={"key": "value"}
        )

        self.assertEqual(progress.stage, "test_stage")
        self.assertEqual(progress.progress, 50)
        self.assertEqual(progress.message, "Testing")
        self.assertIsNotNone(progress.timestamp)
        self.assertEqual(progress.details["key"], "value")

    def test_to_dict(self):
        """测试转换为字典"""
        progress = ProgressInfo(
            stage="test_stage",
            progress=75,
            message="Almost done"
        )

        data = progress.to_dict()

        self.assertEqual(data['stage'], "test_stage")
        self.assertEqual(data['progress'], 75)
        self.assertEqual(data['message'], "Almost done")
        self.assertIn('timestamp', data)


class TestUtilityFunctions(unittest.TestCase):
    """工具函数测试"""

    def setUp(self):
        """测试前准备"""
        self.temp_dir = tempfile.mkdtemp()
        self.images_folder = os.path.join(self.temp_dir, "images")
        self.audio_file = os.path.join(self.temp_dir, "audio.wav")

        os.makedirs(self.images_folder)
        with open(self.audio_file, 'wb') as f:
            f.write(b"fake audio content")

    def tearDown(self):
        """测试后清理"""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_create_video_params_from_legacy(self):
        """测试从遗留格式创建视频参数"""
        output_path = os.path.join(self.temp_dir, "output.mp4")

        params = create_video_params_from_legacy(
            config={"test": "config"},
            images_folder=self.images_folder,
            audio_file=self.audio_file,
            output_path=output_path,
            video_width=1920,
            fps=30
        )

        self.assertIsInstance(params, VideoCreationParams)
        self.assertEqual(params.config["test"], "config")
        self.assertEqual(params.video_width, 1920)
        self.assertEqual(params.fps, 30)

    def test_create_project_config_from_dict(self):
        """测试从字典创建项目配置"""
        data = {
            'project_id': 'test_project',
            'name': 'Test Project',
            'domain': 'gaming',
            'project_dir': self.temp_dir,
            'config': {
                'use_edge_tts': True,
                'tts_voice': 'zh-CN-XiaoxiaoNeural',
                'use_bgm': False
            }
        }

        config = create_project_config_from_dict(data)

        self.assertIsInstance(config, ProjectConfig)
        self.assertEqual(config.project_id, 'test_project')
        self.assertEqual(config.domain, 'gaming')
        self.assertTrue(config.audio_params.use_edge_tts)
        self.assertEqual(config.audio_params.tts_voice, 'zh-CN-XiaoxiaoNeural')
        self.assertFalse(config.bgm_params.use_bgm)


if __name__ == '__main__':
    unittest.main()