#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
显存分配器模块
智能管理RTX 4070 Laptop (8GB)等GPU的显存分配
"""

import gc
import threading
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum

# 尝试导入torch
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# 导入项目日志
try:
    from logger_config import get_logger
    logger = get_logger(__name__)
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


class AllocationStatus(Enum):
    """分配状态"""
    SUCCESS = "success"
    INSUFFICIENT_VRAM = "insufficient_vram"
    ALREADY_ALLOCATED = "already_allocated"
    NOT_FOUND = "not_found"
    ERROR = "error"


@dataclass
class VRAMAllocation:
    """显存分配记录"""
    model_name: str
    requested_mb: int
    allocated_mb: int = 0
    is_active: bool = True
    priority: int = 0  # 优先级，用于OOM时的释放顺序


@dataclass
class VRAMStatus:
    """显存状态"""
    total_mb: int = 0
    available_mb: int = 0
    allocated_mb: int = 0
    reserved_mb: int = 0
    gpu_name: str = ""
    cuda_available: bool = False


class VRAMAllocator:
    """
    显存分配器

    智能管理GPU显存分配，支持：
    - 显存检测和监控
    - 分配请求和释放
    - 执行计划生成
    - OOM预防和恢复
    """

    # 默认配置
    SYSTEM_RESERVED_MB = 512      # 系统保留显存
    SAFETY_MARGIN_MB = 256        # 安全边际
    DEFAULT_BUDGET_MB = 7500      # 默认可用预算（8GB GPU）

    def __init__(self, budget_mb: int = None):
        """
        初始化显存分配器

        Args:
            budget_mb: 显存预算（MB），None则自动检测
        """
        self._lock = threading.RLock()  # 使用可重入锁避免死锁
        self._allocations: Dict[str, VRAMAllocation] = {}

        # 检测显存
        self._status = self._detect_vram()

        # 设置预算
        if budget_mb is not None:
            self._budget_mb = min(budget_mb, self._status.available_mb)
        else:
            self._budget_mb = max(0, self._status.total_mb - self.SYSTEM_RESERVED_MB)

        logger.info(f"VRAMAllocator初始化: GPU={self._status.gpu_name}, "
                    f"总显存={self._status.total_mb}MB, 预算={self._budget_mb}MB")

    def _detect_vram(self) -> VRAMStatus:
        """检测GPU显存状态"""
        status = VRAMStatus()

        if not TORCH_AVAILABLE:
            logger.warning("PyTorch未安装，显存检测不可用")
            return status

        if not torch.cuda.is_available():
            logger.warning("CUDA不可用，将使用CPU模式")
            return status

        try:
            device = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(device)

            # 清理缓存以获取准确数值
            torch.cuda.empty_cache()

            total_memory = props.total_memory
            allocated_memory = torch.cuda.memory_allocated(device)
            reserved_memory = torch.cuda.memory_reserved(device)

            status.cuda_available = True
            status.gpu_name = props.name
            status.total_mb = total_memory // (1024 * 1024)
            status.allocated_mb = allocated_memory // (1024 * 1024)
            status.reserved_mb = reserved_memory // (1024 * 1024)
            status.available_mb = status.total_mb - status.allocated_mb

            logger.debug(f"GPU检测: {status.gpu_name}, "
                         f"总={status.total_mb}MB, 已用={status.allocated_mb}MB, "
                         f"可用={status.available_mb}MB")

        except Exception as e:
            logger.error(f"显存检测失败: {e}")

        return status

    @property
    def total_vram_mb(self) -> int:
        """总显存（MB）"""
        return self._status.total_mb

    @property
    def budget_mb(self) -> int:
        """显存预算（MB）"""
        return self._budget_mb

    @property
    def is_cuda_available(self) -> bool:
        """CUDA是否可用"""
        return self._status.cuda_available

    @property
    def gpu_available(self) -> bool:
        """GPU是否可用(is_cuda_available别名)"""
        return self._status.cuda_available

    @property
    def allocations(self) -> Dict[str, 'VRAMAllocation']:
        """当前分配记录"""
        return self._allocations.copy()

    def get_available_vram(self, refresh: bool = True) -> int:
        """
        获取当前可用显存

        Args:
            refresh: 是否刷新检测

        Returns:
            可用显存（MB）
        """
        if refresh:
            self._status = self._detect_vram()

        # 计算已分配的总量
        with self._lock:
            allocated_by_us = sum(a.allocated_mb for a in self._allocations.values() if a.is_active)

        available = self._budget_mb - allocated_by_us - self.SAFETY_MARGIN_MB
        return max(0, available)

    def request_allocation(self, model_name: str, requested_mb: int,
                           priority: int = 0) -> Tuple[AllocationStatus, int]:
        """
        请求显存分配

        Args:
            model_name: 模型名称（唯一标识）
            requested_mb: 请求的显存（MB）
            priority: 优先级（越高越不容易被释放）

        Returns:
            (状态, 实际分配量)
        """
        with self._lock:
            # 检查是否已分配
            if model_name in self._allocations and self._allocations[model_name].is_active:
                logger.warning(f"模型 {model_name} 已有活跃分配")
                return AllocationStatus.ALREADY_ALLOCATED, 0

            # 检查可用空间
            available = self.get_available_vram(refresh=True)

            if available < requested_mb:
                logger.warning(f"显存不足: 需要 {requested_mb}MB, 可用 {available}MB")
                return AllocationStatus.INSUFFICIENT_VRAM, 0

            # 创建分配记录
            allocation = VRAMAllocation(
                model_name=model_name,
                requested_mb=requested_mb,
                allocated_mb=requested_mb,
                is_active=True,
                priority=priority
            )
            self._allocations[model_name] = allocation

            logger.info(f"分配成功: {model_name} = {requested_mb}MB "
                        f"(剩余: {available - requested_mb}MB)")

            return AllocationStatus.SUCCESS, requested_mb

    def release_allocation(self, model_name: str, force_gc: bool = True) -> AllocationStatus:
        """
        释放显存分配

        Args:
            model_name: 模型名称
            force_gc: 是否强制垃圾回收

        Returns:
            操作状态
        """
        with self._lock:
            if model_name not in self._allocations:
                logger.warning(f"未找到分配记录: {model_name}")
                return AllocationStatus.NOT_FOUND

            allocation = self._allocations[model_name]
            released_mb = allocation.allocated_mb
            allocation.is_active = False
            allocation.allocated_mb = 0

            logger.info(f"释放分配: {model_name} = {released_mb}MB")

        # 清理显存
        if force_gc and TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
            logger.debug("已执行显存清理")

        return AllocationStatus.SUCCESS

    def release_all(self) -> int:
        """
        释放所有分配

        Returns:
            释放的总量（MB）
        """
        with self._lock:
            total_released = 0
            for allocation in self._allocations.values():
                if allocation.is_active:
                    total_released += allocation.allocated_mb
                    allocation.is_active = False
                    allocation.allocated_mb = 0

        # 清理
        if TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()

        logger.info(f"释放所有分配: 共 {total_released}MB")
        return total_released

    def plan_execution(self, models: List[Tuple[str, int]]) -> Dict:
        """
        规划模型执行顺序

        Args:
            models: [(模型名, 显存需求MB), ...]

        Returns:
            执行计划:
            {
                'mode': 'parallel' | 'sequential',
                'order': ['model1', 'model2', ...],
                'can_execute': bool,
                'total_required': int,
                'available': int
            }
        """
        available = self.get_available_vram()
        total_required = sum(m[1] for m in models)

        plan = {
            'models': models,
            'total_required': total_required,
            'available': available,
            'can_execute': False,
            'mode': 'sequential',
            'order': [],
            'unload_between': True
        }

        if not models:
            plan['can_execute'] = True
            return plan

        # 检查是否可以并行执行
        if total_required <= available:
            plan['mode'] = 'parallel'
            plan['order'] = [m[0] for m in models]
            plan['can_execute'] = True
            plan['unload_between'] = False
            logger.info(f"执行计划: 并行模式 ({total_required}MB <= {available}MB)")
            return plan

        # 检查最大单个模型是否可以运行
        max_required = max(m[1] for m in models)
        if max_required > available:
            logger.warning(f"显存不足以运行最大模型: 需要 {max_required}MB, 可用 {available}MB")
            plan['can_execute'] = False
            return plan

        # 顺序执行：按显存需求从大到小排序
        sorted_models = sorted(models, key=lambda x: x[1], reverse=True)
        plan['mode'] = 'sequential'
        plan['order'] = [m[0] for m in sorted_models]
        plan['can_execute'] = True
        plan['unload_between'] = True

        logger.info(f"执行计划: 顺序模式, 顺序={plan['order']}")
        return plan

    def get_allocation_summary(self) -> Dict[str, Any]:
        """获取分配摘要"""
        with self._lock:
            active_allocations = {
                name: alloc.allocated_mb
                for name, alloc in self._allocations.items()
                if alloc.is_active
            }

        return {
            'gpu_name': self._status.gpu_name,
            'cuda_available': self._status.cuda_available,
            'total_mb': self._status.total_mb,
            'budget_mb': self._budget_mb,
            'available_mb': self.get_available_vram(),
            'active_allocations': active_allocations,
            'total_allocated_mb': sum(active_allocations.values())
        }

    def __repr__(self) -> str:
        summary = self.get_allocation_summary()
        return (f"VRAMAllocator(gpu={summary['gpu_name']}, "
                f"budget={summary['budget_mb']}MB, "
                f"available={summary['available_mb']}MB)")


# 全局单例
_global_allocator: Optional[VRAMAllocator] = None
_allocator_lock = threading.Lock()


def get_vram_allocator(budget_mb: int = None) -> VRAMAllocator:
    """
    获取全局VRAMAllocator单例

    Args:
        budget_mb: 首次创建时的预算

    Returns:
        VRAMAllocator实例
    """
    global _global_allocator

    with _allocator_lock:
        if _global_allocator is None:
            _global_allocator = VRAMAllocator(budget_mb)
        return _global_allocator


def reset_vram_allocator() -> None:
    """重置全局分配器"""
    global _global_allocator

    with _allocator_lock:
        if _global_allocator is not None:
            _global_allocator.release_all()
            _global_allocator = None
