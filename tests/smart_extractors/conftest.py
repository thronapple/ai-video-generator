#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
智能提取器测试共享fixtures
"""

import pytest
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


@pytest.fixture
def mock_gpu_available(monkeypatch):
    """模拟GPU可用环境"""
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda x=0: 'NVIDIA GeForce RTX 4070 Laptop')

    # 模拟8GB显存
    class MockMemInfo:
        total = 8 * 1024 * 1024 * 1024  # 8GB
        free = 7 * 1024 * 1024 * 1024   # 7GB free
        used = 1 * 1024 * 1024 * 1024   # 1GB used

    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda x=0: (MockMemInfo.free, MockMemInfo.total))
    return MockMemInfo


@pytest.fixture
def mock_gpu_unavailable(monkeypatch):
    """模拟无GPU环境"""
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)


@pytest.fixture
def mock_low_vram(monkeypatch):
    """模拟低显存环境(4GB)"""
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)

    class MockMemInfo:
        total = 4 * 1024 * 1024 * 1024  # 4GB
        free = 3 * 1024 * 1024 * 1024   # 3GB free
        used = 1 * 1024 * 1024 * 1024   # 1GB used

    monkeypatch.setattr(torch.cuda, 'mem_get_info', lambda x=0: (MockMemInfo.free, MockMemInfo.total))
    return MockMemInfo


@pytest.fixture
def sample_config():
    """提供示例配置"""
    from smart_extractors.config import SmartExtractorConfig
    return SmartExtractorConfig()


@pytest.fixture
def temp_video_path(tmp_path):
    """创建临时视频文件路径"""
    video_file = tmp_path / "test_video.mp4"
    video_file.touch()  # 创建空文件
    return str(video_file)


@pytest.fixture
def temp_audio_path(tmp_path):
    """创建临时音频文件路径"""
    audio_file = tmp_path / "test_audio.wav"
    audio_file.touch()
    return str(audio_file)


@pytest.fixture(autouse=True)
def reset_singletons():
    """在每个测试后重置单例"""
    yield
    # 测试后重置单例
    from smart_extractors.models import vram_allocator, model_manager
    vram_allocator._allocator_instance = None
    model_manager._manager_instance = None
