#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
异常处理单元测试
验证异常层次结构和错误处理机制
"""

import unittest
import time
from unittest.mock import Mock, patch

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exceptions import (
    ErrorContext, VideoProcessingError, ConfigurationError, AudioProcessingError,
    SubtitleProcessingError, VideoCreationError, BGMProcessingError,
    FileProcessingError, DependencyError, ValidationError,
    handle_pipeline_error, create_error_recovery_guide, ErrorLogger
)


class TestErrorContext(unittest.TestCase):
    """ErrorContext测试"""

    def test_init_with_timestamp(self):
        """测试带时间戳初始化"""
        timestamp = time.time()
        context = ErrorContext(
            stage="test_stage",
            timestamp=timestamp,
            details={"key": "value"},
            recovery_suggestions=["suggestion1"]
        )

        self.assertEqual(context.stage, "test_stage")
        self.assertEqual(context.timestamp, timestamp)
        self.assertEqual(context.details["key"], "value")
        self.assertEqual(len(context.recovery_suggestions), 1)

    def test_init_auto_timestamp(self):
        """测试自动时间戳"""
        context = ErrorContext(
            stage="test_stage",
            timestamp=None,  # 应该自动设置
            details={},
            recovery_suggestions=[]
        )

        self.assertIsNotNone(context.timestamp)
        self.assertIsInstance(context.timestamp, float)


class TestVideoProcessingError(unittest.TestCase):
    """VideoProcessingError基类测试"""

    def test_init_basic(self):
        """测试基本初始化"""
        error = VideoProcessingError("Test error message")

        self.assertEqual(error.message, "Test error message")
        self.assertIsNone(error.stage)
        self.assertIsNone(error.original_error)
        self.assertIsNone(error.error_code)
        self.assertEqual(len(error.context), 0)
        self.assertEqual(len(error.recovery_suggestions), 0)
        self.assertIsNotNone(error.timestamp)

    def test_init_full(self):
        """测试完整参数初始化"""
        original_error = ValueError("Original error")
        context = {"file": "test.txt", "line": 10}
        suggestions = ["Try this", "Try that"]

        error = VideoProcessingError(
            message="Test error",
            stage="test_stage",
            original_error=original_error,
            error_code="TEST_001",
            context=context,
            recovery_suggestions=suggestions
        )

        self.assertEqual(error.stage, "test_stage")
        self.assertEqual(error.original_error, original_error)
        self.assertEqual(error.error_code, "TEST_001")
        self.assertEqual(error.context, context)
        self.assertEqual(error.recovery_suggestions, suggestions)
        self.assertIsNotNone(error.original_traceback)

    def test_get_error_context(self):
        """测试获取错误上下文"""
        error = VideoProcessingError(
            message="Test error",
            stage="test_stage",
            context={"key": "value"},
            recovery_suggestions=["suggestion"]
        )

        context = error.get_error_context()

        self.assertIsInstance(context, ErrorContext)
        self.assertEqual(context.stage, "test_stage")
        self.assertEqual(context.details["key"], "value")
        self.assertEqual(len(context.recovery_suggestions), 1)

    def test_get_full_error_info(self):
        """测试获取完整错误信息"""
        original_error = RuntimeError("Original")
        error = VideoProcessingError(
            message="Test error",
            stage="test_stage",
            original_error=original_error,
            error_code="TEST_001"
        )

        info = error.get_full_error_info()

        self.assertEqual(info['error_type'], 'VideoProcessingError')
        self.assertEqual(info['message'], 'Test error')
        self.assertEqual(info['stage'], 'test_stage')
        self.assertEqual(info['error_code'], 'TEST_001')
        self.assertIsNotNone(info['timestamp'])
        self.assertIsNotNone(info['original_error'])
        self.assertIsNotNone(info['original_traceback'])

    def test_str_representation(self):
        """测试字符串表示"""
        error = VideoProcessingError(
            message="Test error",
            stage="test_stage",
            error_code="TEST_001"
        )

        error_str = str(error)

        self.assertIn("Test error", error_str)
        self.assertIn("test_stage", error_str)
        self.assertIn("TEST_001", error_str)


class TestSpecificExceptions(unittest.TestCase):
    """特定异常类测试"""

    def test_configuration_error(self):
        """测试配置错误"""
        error = ConfigurationError(
            message="Config file invalid",
            config_file="/path/to/config.json"
        )

        self.assertEqual(error.message, "Config file invalid")
        self.assertEqual(error.stage, "configuration")
        self.assertEqual(error.config_file, "/path/to/config.json")
        self.assertGreater(len(error.recovery_suggestions), 0)

    def test_audio_processing_error(self):
        """测试音频处理错误"""
        error = AudioProcessingError(
            message="Audio processing failed",
            audio_file="/path/to/audio.wav"
        )

        self.assertEqual(error.stage, "audio_processing")
        self.assertEqual(error.audio_file, "/path/to/audio.wav")
        self.assertGreater(len(error.recovery_suggestions), 0)

    def test_subtitle_processing_error(self):
        """测试字幕处理错误"""
        error = SubtitleProcessingError(
            message="Subtitle generation failed",
            subtitle_file="/path/to/subtitle.srt"
        )

        self.assertEqual(error.stage, "subtitle_processing")
        self.assertEqual(error.subtitle_file, "/path/to/subtitle.srt")
        self.assertGreater(len(error.recovery_suggestions), 0)

    def test_video_creation_error(self):
        """测试视频创建错误"""
        error = VideoCreationError(
            message="Video creation failed",
            output_path="/path/to/output.mp4"
        )

        self.assertEqual(error.stage, "video_creation")
        self.assertEqual(error.output_path, "/path/to/output.mp4")
        self.assertGreater(len(error.recovery_suggestions), 0)

    def test_bgm_processing_error(self):
        """测试BGM处理错误"""
        error = BGMProcessingError(
            message="BGM processing failed",
            bgm_file="/path/to/bgm.mp3"
        )

        self.assertEqual(error.stage, "bgm_processing")
        self.assertEqual(error.bgm_file, "/path/to/bgm.mp3")
        self.assertGreater(len(error.recovery_suggestions), 0)

    def test_file_processing_error(self):
        """测试文件处理错误"""
        error = FileProcessingError(
            message="File operation failed",
            file_path="/path/to/file.txt",
            operation="read"
        )

        self.assertEqual(error.stage, "file_processing")
        self.assertEqual(error.file_path, "/path/to/file.txt")
        self.assertEqual(error.operation, "read")
        self.assertGreater(len(error.recovery_suggestions), 0)

    def test_dependency_error(self):
        """测试依赖错误"""
        error = DependencyError(
            message="Missing dependency",
            dependency="edge-tts"
        )

        self.assertEqual(error.stage, "dependency_check")
        self.assertEqual(error.dependency, "edge-tts")
        self.assertGreater(len(error.recovery_suggestions), 0)
        self.assertTrue(any("edge-tts" in suggestion for suggestion in error.recovery_suggestions))

    def test_validation_error(self):
        """测试验证错误"""
        error = ValidationError(
            message="Invalid parameter",
            field="video_width",
            value=-100
        )

        self.assertEqual(error.stage, "validation")
        self.assertEqual(error.field, "video_width")
        self.assertEqual(error.value, -100)
        self.assertGreater(len(error.recovery_suggestions), 0)


class TestErrorHandling(unittest.TestCase):
    """错误处理工具函数测试"""

    def test_handle_pipeline_error_already_pipeline_error(self):
        """测试处理已经是Pipeline错误的情况"""
        original_error = AudioProcessingError("Test audio error")
        result = handle_pipeline_error(original_error, "test_stage")

        self.assertEqual(result, original_error)

    def test_handle_pipeline_error_file_not_found(self):
        """测试处理文件未找到错误"""
        original_error = FileNotFoundError("File not found")
        result = handle_pipeline_error(original_error, "test_stage")

        self.assertIsInstance(result, FileProcessingError)
        self.assertEqual(result.stage, "test_stage")
        self.assertEqual(result.original_error, original_error)
        self.assertEqual(result.operation, "read")

    def test_handle_pipeline_error_permission_error(self):
        """测试处理权限错误"""
        original_error = PermissionError("Permission denied")
        result = handle_pipeline_error(original_error, "test_stage")

        self.assertIsInstance(result, FileProcessingError)
        self.assertEqual(result.stage, "test_stage")
        self.assertEqual(result.operation, "access")

    def test_handle_pipeline_error_import_error(self):
        """测试处理导入错误"""
        original_error = ImportError("Module not found")
        result = handle_pipeline_error(original_error, "test_stage")

        self.assertIsInstance(result, DependencyError)
        self.assertEqual(result.stage, "test_stage")

    def test_handle_pipeline_error_value_error(self):
        """测试处理值错误"""
        original_error = ValueError("Invalid value")
        result = handle_pipeline_error(original_error, "test_stage")

        self.assertIsInstance(result, ValidationError)
        self.assertEqual(result.stage, "test_stage")

    def test_handle_pipeline_error_unknown_error(self):
        """测试处理未知错误"""
        original_error = RuntimeError("Unknown error")
        result = handle_pipeline_error(original_error, "test_stage")

        self.assertIsInstance(result, VideoProcessingError)
        self.assertEqual(result.stage, "test_stage")
        self.assertIn("未知错误", result.message)

    def test_create_error_recovery_guide(self):
        """测试创建错误恢复指南"""
        error = AudioProcessingError(
            message="Audio processing failed",
            stage="audio_processing",
            context={"file": "test.wav", "size": 1024},
            recovery_suggestions=["Check file", "Verify format", "Test again", "Contact support"]
        )

        guide = create_error_recovery_guide(error)

        # 验证结构
        self.assertIn('error_summary', guide)
        self.assertIn('immediate_actions', guide)
        self.assertIn('detailed_suggestions', guide)
        self.assertIn('context_info', guide)
        self.assertIn('troubleshooting_steps', guide)
        self.assertIn('prevention_tips', guide)

        # 验证内容
        self.assertEqual(guide['error_summary']['type'], 'AudioProcessingError')
        self.assertEqual(guide['error_summary']['message'], 'Audio processing failed')
        self.assertEqual(len(guide['immediate_actions']), 3)  # 前3个建议
        self.assertEqual(len(guide['detailed_suggestions']), 4)  # 所有建议
        self.assertEqual(guide['context_info']['file'], 'test.wav')


class TestErrorLogger(unittest.TestCase):
    """ErrorLogger测试"""

    @patch('logger_config.get_logger')
    def test_init_with_custom_logger(self, mock_get_logger):
        """测试使用自定义logger初始化"""
        custom_logger = Mock()
        error_logger = ErrorLogger(custom_logger)

        self.assertEqual(error_logger.logger, custom_logger)
        mock_get_logger.assert_not_called()

    @patch('logger_config.get_logger')
    def test_init_without_logger(self, mock_get_logger):
        """测试不提供logger的初始化"""
        mock_logger = Mock()
        mock_get_logger.return_value = mock_logger

        error_logger = ErrorLogger()

        self.assertEqual(error_logger.logger, mock_logger)
        mock_get_logger.assert_called_once_with("error_handler")

    def test_log_error_basic(self):
        """测试基本错误记录"""
        mock_logger = Mock()
        error_logger = ErrorLogger(mock_logger)

        error = AudioProcessingError(
            message="Test error",
            recovery_suggestions=["Try this", "Try that"]
        )

        error_logger.log_error(error)

        # 验证logger调用
        mock_logger.error.assert_called()
        mock_logger.info.assert_called()  # 恢复建议应该被记录

    def test_log_error_with_additional_context(self):
        """测试带额外上下文的错误记录"""
        mock_logger = Mock()
        error_logger = ErrorLogger(mock_logger)

        error = AudioProcessingError("Test error")
        additional_context = {"extra": "context"}

        error_logger.log_error(error, additional_context)

        mock_logger.error.assert_called()

    def test_log_error_with_original_traceback(self):
        """测试带原始traceback的错误记录"""
        mock_logger = Mock()
        error_logger = ErrorLogger(mock_logger)

        original_error = ValueError("Original error")
        error = AudioProcessingError(
            message="Test error",
            original_error=original_error
        )

        error_logger.log_error(error)

        # 应该记录原始traceback
        mock_logger.debug.assert_called()
        debug_calls = [call.args[0] for call in mock_logger.debug.call_args_list]
        self.assertTrue(any("原始错误traceback" in call for call in debug_calls))


class TestErrorInheritance(unittest.TestCase):
    """错误继承关系测试"""

    def test_all_errors_inherit_from_base(self):
        """测试所有错误类都继承自基类"""
        error_classes = [
            ConfigurationError, AudioProcessingError, SubtitleProcessingError,
            VideoCreationError, BGMProcessingError, FileProcessingError,
            DependencyError, ValidationError
        ]

        for error_class in error_classes:
            error = error_class("Test message")
            self.assertIsInstance(error, VideoProcessingError)
            self.assertIsInstance(error, Exception)

    def test_error_specific_attributes(self):
        """测试错误特定属性"""
        # 测试每个错误类的特定属性
        config_error = ConfigurationError("Test", config_file="test.json")
        self.assertTrue(hasattr(config_error, 'config_file'))

        audio_error = AudioProcessingError("Test", audio_file="test.wav")
        self.assertTrue(hasattr(audio_error, 'audio_file'))

        file_error = FileProcessingError("Test", file_path="test.txt", operation="read")
        self.assertTrue(hasattr(file_error, 'file_path'))
        self.assertTrue(hasattr(file_error, 'operation'))

        dependency_error = DependencyError("Test", dependency="test-lib")
        self.assertTrue(hasattr(dependency_error, 'dependency'))

        validation_error = ValidationError("Test", field="test_field", value="test_value")
        self.assertTrue(hasattr(validation_error, 'field'))
        self.assertTrue(hasattr(validation_error, 'value'))


if __name__ == '__main__':
    unittest.main()