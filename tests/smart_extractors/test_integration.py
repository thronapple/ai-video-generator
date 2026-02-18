#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
智能提取器集成测试

测试SmolVLM2、FunClip和结果融合的完整集成流程
"""

import pytest
import os
import sys
import tempfile
from unittest.mock import Mock, patch, MagicMock
from dataclasses import dataclass

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))


class TestSmartExtractorIntegration:
    """智能提取器集成测试"""

    @pytest.fixture
    def mock_video_path(self, tmp_path):
        """创建模拟视频路径"""
        video_path = tmp_path / "test_video.mp4"
        video_path.touch()
        return str(video_path)

    @pytest.fixture
    def mock_clip_extractor(self):
        """创建模拟的IntelligentClipExtractor"""
        with patch.dict(sys.modules, {'cv2': MagicMock(), 'numpy': MagicMock()}):
            # 模拟必要的依赖
            mock_cv2 = MagicMock()
            mock_np = MagicMock()

            with patch.object(sys, 'modules', {**sys.modules, 'cv2': mock_cv2, 'numpy': mock_np}):
                yield

    def test_smart_extractor_config_loading(self):
        """测试配置加载"""
        from smart_extractors.config import (
            SmolVLM2Config,
            FunClipConfig,
            FusionConfig,
            load_config,
            get_default_config
        )

        # 测试默认配置
        default_config = get_default_config()
        assert default_config is not None
        assert hasattr(default_config, 'smolvlm')
        assert hasattr(default_config, 'funclip')
        assert hasattr(default_config, 'fusion')

        # 测试SmolVLM2配置
        smolvlm_config = SmolVLM2Config()
        assert smolvlm_config.model_id == "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
        assert smolvlm_config.quantization in ["fp16", "int8", "int4"]

        # 测试FunClip配置
        funclip_config = FunClipConfig()
        assert funclip_config.llm_mode in ["api", "local"]

        # 测试融合配置
        fusion_config = FusionConfig()
        assert 0 <= fusion_config.smolvlm_weight <= 1
        assert 0 <= fusion_config.funclip_weight <= 1

    def test_vram_allocator(self):
        """测试VRAM分配器"""
        from smart_extractors.models import VRAMAllocator, get_vram_allocator

        allocator = get_vram_allocator()

        # 检查基本属性
        assert hasattr(allocator, 'total_vram_mb')
        assert hasattr(allocator, 'gpu_available')

        # 测试分配和释放
        if allocator.gpu_available:
            success = allocator.request_allocation("test_model", 1024)
            if success:
                allocator.release_allocation("test_model")
        else:
            # CPU模式
            assert allocator.total_vram_mb == 0

    def test_model_manager(self):
        """测试模型管理器"""
        from smart_extractors.models import ModelManager, get_model_manager
        from smart_extractors.models.model_manager import ModelConfig

        manager = get_model_manager()

        # 测试注册模型
        test_config = ModelConfig(
            name="test_model",
            vram_mb=1024,
            loader=lambda: "loaded",
            unloader=lambda x: None,
            priority=5
        )

        manager.register(test_config)
        assert "test_model" in manager.model_configs

        # 测试状态
        state = manager.get_state("test_model")
        assert state is not None

        # 清理
        manager.unload("test_model")

    def test_result_fusion(self):
        """测试结果融合器"""
        from smart_extractors import ResultFusion, HighlightResult, ExtractorType
        from smart_extractors.config import FusionConfig

        fusion = ResultFusion(FusionConfig())

        # 创建模拟结果
        smolvlm_results = [
            HighlightResult(
                start_time=0.0,
                end_time=5.0,
                confidence=0.8,
                label="精彩时刻1",
                source=ExtractorType.SMOLVLM
            ),
            HighlightResult(
                start_time=10.0,
                end_time=15.0,
                confidence=0.7,
                label="精彩时刻2",
                source=ExtractorType.SMOLVLM
            )
        ]

        funclip_results = [
            HighlightResult(
                start_time=2.0,
                end_time=7.0,
                confidence=0.75,
                label="语音高光1",
                source=ExtractorType.FUNCLIP
            ),
            HighlightResult(
                start_time=20.0,
                end_time=25.0,
                confidence=0.65,
                label="语音高光2",
                source=ExtractorType.FUNCLIP
            )
        ]

        # 执行融合
        fused = fusion.fuse(
            smolvlm_results=smolvlm_results,
            funclip_results=funclip_results,
            video_duration=30.0
        )

        # 验证结果
        assert len(fused) > 0
        assert all(hasattr(r, 'start_time') for r in fused)
        assert all(hasattr(r, 'confidence') for r in fused)

        # 检查统计
        stats = fusion.stats
        assert stats.total_input == 4
        assert stats.total_output > 0

    def test_extraction_request(self):
        """测试提取请求数据结构"""
        from smart_extractors import ExtractionRequest

        request = ExtractionRequest(
            video_path="/path/to/video.mp4",
            query="找出精彩时刻",
            min_duration=2.0,
            max_duration=15.0,
            min_confidence=0.5
        )

        assert request.video_path == "/path/to/video.mp4"
        assert request.query == "找出精彩时刻"
        assert request.min_duration == 2.0

    def test_highlight_result(self):
        """测试高光结果数据结构"""
        from smart_extractors import HighlightResult, ExtractorType

        result = HighlightResult(
            start_time=10.0,
            end_time=20.0,
            confidence=0.85,
            label="测试高光",
            source=ExtractorType.COMBINED
        )

        assert result.start_time == 10.0
        assert result.end_time == 20.0
        assert result.duration == 10.0
        assert result.confidence == 0.85
        assert result.source == ExtractorType.COMBINED


class TestPipelineIntegration:
    """Pipeline集成测试"""

    def test_clip_extraction_stage_creation(self):
        """测试片段提取阶段创建"""
        try:
            from pipeline import (
                ClipExtractionStage,
                SmartClipExtractionStage,
                create_clip_extraction_stage,
                create_smart_clip_extraction_stage
            )

            # 创建标准阶段
            stage = create_clip_extraction_stage()
            assert stage.name == "clip_extraction"

            # 创建智能阶段
            smart_stage = create_smart_clip_extraction_stage()
            assert smart_stage.name == "smart_clip_extraction"

        except ImportError as e:
            pytest.skip(f"Pipeline模块依赖不可用: {e}")

    def test_stage_status(self):
        """测试阶段状态获取"""
        try:
            from pipeline import ClipExtractionStage

            stage = ClipExtractionStage()
            status = stage.get_status()

            assert 'name' in status
            assert 'description' in status
            assert status['extractor_initialized'] == False  # 懒加载，初始未初始化

        except ImportError as e:
            pytest.skip(f"Pipeline模块依赖不可用: {e}")


class TestConfigIntegration:
    """配置集成测试"""

    def test_clip_extraction_config_structure(self):
        """测试clip_extraction_config.json结构"""
        import json

        config_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            'clip_extraction_config.json'
        )

        if not os.path.exists(config_path):
            pytest.skip("配置文件不存在")

        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)

        # 验证smart_extraction配置
        assert 'clip_extraction' in config
        clip_config = config['clip_extraction']

        if 'smart_extraction' in clip_config:
            smart = clip_config['smart_extraction']
            assert 'enabled' in smart
            assert 'smolvlm' in smart
            assert 'funclip' in smart
            assert 'fusion' in smart

            # 验证SmolVLM配置
            smolvlm = smart['smolvlm']
            assert 'model_id' in smolvlm
            assert 'quantization' in smolvlm

            # 验证FunClip配置
            funclip = smart['funclip']
            assert 'asr_model' in funclip
            assert 'llm_mode' in funclip

            # 验证融合配置
            fusion = smart['fusion']
            assert 'smolvlm_weight' in fusion
            assert 'funclip_weight' in fusion


class TestEndToEnd:
    """端到端测试"""

    @pytest.fixture
    def mock_dependencies(self):
        """模拟所有AI依赖"""
        mocks = {
            'torch': MagicMock(),
            'transformers': MagicMock(),
            'funasr': MagicMock(),
        }
        with patch.dict(sys.modules, mocks):
            yield mocks

    def test_full_extraction_flow_mock(self, mock_dependencies, tmp_path):
        """测试完整提取流程(模拟)"""
        from smart_extractors import (
            HighlightResult,
            ExtractorType,
            ResultFusion
        )
        from smart_extractors.config import FusionConfig

        # 模拟SmolVLM2结果
        smolvlm_results = [
            HighlightResult(0.0, 8.0, 0.9, "开场精彩", ExtractorType.SMOLVLM),
            HighlightResult(30.0, 40.0, 0.85, "高潮部分", ExtractorType.SMOLVLM),
        ]

        # 模拟FunClip结果
        funclip_results = [
            HighlightResult(5.0, 12.0, 0.8, "重要讲话", ExtractorType.FUNCLIP),
            HighlightResult(28.0, 38.0, 0.75, "关键内容", ExtractorType.FUNCLIP),
        ]

        # 执行融合
        fusion = ResultFusion(FusionConfig(
            smolvlm_weight=0.6,
            funclip_weight=0.4,
            overlap_threshold=0.3
        ))

        results = fusion.fuse(
            smolvlm_results=smolvlm_results,
            funclip_results=funclip_results,
            video_duration=60.0
        )

        # 验证
        assert len(results) > 0

        # 检查是否有多源验证的结果(重叠部分)
        has_multi_source = any(
            r.metadata.get('is_fused', False)
            for r in results
        )

        # 检查统计
        analysis = fusion.analyze_sources(results)
        assert analysis['total_count'] == len(results)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
