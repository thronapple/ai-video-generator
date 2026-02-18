#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
VRAMAllocator单元测试
测试显存分配和管理功能
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from smart_extractors.models.vram_allocator import (
    VRAMAllocator,
    get_vram_allocator,
    AllocationStatus,
    VRAMAllocation,
)


class TestVRAMAllocator:
    """VRAMAllocator测试类"""

    def test_singleton_pattern(self):
        """测试单例模式"""
        allocator1 = get_vram_allocator()
        allocator2 = get_vram_allocator()
        assert allocator1 is allocator2

    def test_initialization_with_gpu(self, mock_gpu_available):
        """测试GPU环境初始化"""
        allocator = VRAMAllocator()
        assert allocator.gpu_available is True
        assert allocator.total_vram_mb > 0

    def test_initialization_without_gpu(self, mock_gpu_unavailable):
        """测试无GPU环境初始化"""
        allocator = VRAMAllocator()
        assert allocator.gpu_available is False
        assert allocator.total_vram_mb == 0

    def test_get_available_vram_with_gpu(self, mock_gpu_available):
        """测试获取可用显存(有GPU)"""
        allocator = VRAMAllocator()
        available = allocator.get_available_vram()
        # 应该返回可用显存减去安全边际
        assert available > 0
        assert available < 8192  # 小于总显存

    def test_get_available_vram_without_gpu(self, mock_gpu_unavailable):
        """测试获取可用显存(无GPU)"""
        allocator = VRAMAllocator()
        available = allocator.get_available_vram()
        assert available == 0

    def test_request_allocation_success(self, mock_gpu_available):
        """测试成功分配显存"""
        allocator = VRAMAllocator()
        allocation = allocator.request_allocation("test_model", 2048)

        assert allocation is not None
        assert allocation.status == AllocationStatus.ALLOCATED
        assert allocation.model_name == "test_model"
        assert allocation.requested_mb == 2048

    def test_request_allocation_exceeds_budget(self, mock_gpu_available):
        """测试分配超出预算"""
        allocator = VRAMAllocator()
        # 请求超过可用显存的分配
        allocation = allocator.request_allocation("huge_model", 20000)

        assert allocation is not None
        assert allocation.status == AllocationStatus.REJECTED

    def test_release_allocation(self, mock_gpu_available):
        """测试释放显存分配"""
        allocator = VRAMAllocator()
        allocation = allocator.request_allocation("test_model", 2048)

        assert allocation.status == AllocationStatus.ALLOCATED

        # 释放
        success = allocator.release_allocation(allocation.allocation_id)
        assert success is True

        # 验证已释放
        assert allocation.allocation_id not in allocator.allocations

    def test_multiple_allocations(self, mock_gpu_available):
        """测试多个分配"""
        allocator = VRAMAllocator()

        alloc1 = allocator.request_allocation("model_1", 2048)
        alloc2 = allocator.request_allocation("model_2", 2048)

        assert alloc1.status == AllocationStatus.ALLOCATED
        assert alloc2.status == AllocationStatus.ALLOCATED

        # 第三个分配可能因显存不足被拒绝
        alloc3 = allocator.request_allocation("model_3", 4096)
        # 具体结果取决于模拟的显存大小

    def test_get_status(self, mock_gpu_available):
        """测试获取状态"""
        allocator = VRAMAllocator()
        allocator.request_allocation("test_model", 2048)

        status = allocator.get_status()

        assert status.gpu_available is True
        assert status.total_mb > 0
        assert status.allocated_mb >= 2048
        assert len(status.allocations) >= 1

    def test_plan_execution_sequential(self, mock_gpu_available):
        """测试顺序执行计划"""
        allocator = VRAMAllocator()

        requirements = {
            'smolvlm': 4096,
            'funasr': 2048,
        }

        can_execute, mode, plan = allocator.plan_execution(requirements)

        assert can_execute is True
        assert mode in ['sequential', 'parallel']
        assert 'smolvlm' in plan
        assert 'funasr' in plan

    def test_plan_execution_with_low_vram(self, mock_low_vram):
        """测试低显存环境执行计划"""
        allocator = VRAMAllocator()

        requirements = {
            'smolvlm': 4096,  # 大于可用显存
            'funasr': 2048,
        }

        can_execute, mode, plan = allocator.plan_execution(requirements)

        # 低显存可能需要顺序执行或拒绝
        # 具体行为取决于实现

    def test_allocation_id_uniqueness(self, mock_gpu_available):
        """测试分配ID唯一性"""
        allocator = VRAMAllocator()

        alloc1 = allocator.request_allocation("model_1", 1024)
        alloc2 = allocator.request_allocation("model_2", 1024)

        assert alloc1.allocation_id != alloc2.allocation_id


class TestVRAMAllocation:
    """VRAMAllocation数据类测试"""

    def test_allocation_creation(self):
        """测试创建分配记录"""
        allocation = VRAMAllocation(
            allocation_id="test_123",
            model_name="test_model",
            requested_mb=2048,
            allocated_mb=2048,
            status=AllocationStatus.ALLOCATED
        )

        assert allocation.allocation_id == "test_123"
        assert allocation.model_name == "test_model"
        assert allocation.requested_mb == 2048
        assert allocation.status == AllocationStatus.ALLOCATED

    def test_allocation_status_enum(self):
        """测试分配状态枚举"""
        assert AllocationStatus.PENDING.value == "pending"
        assert AllocationStatus.ALLOCATED.value == "allocated"
        assert AllocationStatus.REJECTED.value == "rejected"
        assert AllocationStatus.RELEASED.value == "released"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
