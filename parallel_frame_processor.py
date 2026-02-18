#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
并行帧处理模块 - Phase 2 批处理优化
实现并行帧处理提升整体效率，支持多进程/多线程/GPU批量推理
"""

import cv2
import numpy as np
import os
import time
import threading
import queue
import psutil
from typing import List, Dict, Tuple, Optional, Any, Callable, Union
from dataclasses import dataclass, field
from enum import Enum
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import multiprocessing as mp
from multiprocessing import Queue, Value, Array, shared_memory
import json
from logger_config import get_logger
import gc
import signal

# resource 模块在 Windows 上不可用，提供兼容性处理
try:
    import resource
    HAS_RESOURCE = True
except ImportError:
    HAS_RESOURCE = False
from contextlib import contextmanager
from functools import partial

logger = get_logger(__name__)

# 尝试导入GPU相关库
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False


class ProcessingMode(Enum):
    """处理模式枚举"""
    SINGLE_THREAD = "single_thread"      # 单线程
    MULTI_THREAD = "multi_thread"        # 多线程 (I/O密集型)
    MULTI_PROCESS = "multi_process"      # 多进程 (CPU密集型)
    GPU_BATCH = "gpu_batch"              # GPU批量处理
    HYBRID = "hybrid"                    # 混合模式


class TaskType(Enum):
    """任务类型枚举"""
    IO_INTENSIVE = "io_intensive"        # I/O密集型
    CPU_INTENSIVE = "cpu_intensive"      # CPU密集型
    GPU_INTENSIVE = "gpu_intensive"      # GPU密集型
    MIXED = "mixed"                      # 混合型


@dataclass
class ProcessingTask:
    """处理任务数据类"""
    task_id: str
    frame_data: Any
    frame_id: int
    timestamp: float
    priority: float = 1.0
    task_type: TaskType = TaskType.MIXED
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __lt__(self, other):
        return self.priority > other.priority  # 高优先级排在前面


@dataclass
class ProcessingResult:
    """处理结果数据类"""
    task_id: str
    frame_id: int
    timestamp: float
    result_data: Any
    processing_time: float
    worker_id: str
    success: bool = True
    error_message: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchConfig:
    """批处理配置"""
    mode: ProcessingMode = ProcessingMode.HYBRID
    max_workers: int = None                     # 最大工作线程/进程数
    batch_size: int = 16                       # 批大小
    max_batch_size: int = 64                   # 最大批大小
    queue_size: int = 1000                     # 队列大小
    timeout_seconds: float = 30.0              # 超时时间
    memory_limit_mb: int = 2048                # 内存限制
    gpu_memory_limit_mb: int = 4096            # GPU内存限制
    enable_shared_memory: bool = True          # 启用共享内存
    adaptive_batch_size: bool = True           # 自适应批大小
    load_balancing: bool = True                # 负载均衡
    error_retry_count: int = 3                 # 错误重试次数
    
    def __post_init__(self):
        if self.max_workers is None:
            self.max_workers = min(mp.cpu_count(), 8)


class ResourceMonitor:
    """资源监控器"""
    
    def __init__(self):
        self.cpu_usage_history = []
        self.memory_usage_history = []
        self.gpu_usage_history = []
        self.monitoring = False
        self.monitor_thread = None
        
    def start_monitoring(self, interval: float = 1.0):
        """开始资源监控"""
        self.monitoring = True
        self.monitor_thread = threading.Thread(
            target=self._monitor_loop, 
            args=(interval,), 
            daemon=True
        )
        self.monitor_thread.start()
        
    def stop_monitoring(self):
        """停止资源监控"""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
    
    def _monitor_loop(self, interval: float):
        """监控循环"""
        while self.monitoring:
            try:
                # CPU使用率
                cpu_percent = psutil.cpu_percent(interval=0.1)
                self.cpu_usage_history.append(cpu_percent)
                
                # 内存使用率
                memory = psutil.virtual_memory()
                self.memory_usage_history.append(memory.percent)
                
                # GPU使用率 (如果可用)
                if HAS_TORCH and torch.cuda.is_available():
                    gpu_memory = torch.cuda.memory_allocated() / torch.cuda.max_memory_allocated()
                    self.gpu_usage_history.append(gpu_memory * 100)
                
                # 保持历史记录在合理范围内
                for history in [self.cpu_usage_history, self.memory_usage_history, self.gpu_usage_history]:
                    if len(history) > 100:
                        history.pop(0)
                
                time.sleep(interval)
                
            except Exception as e:
                logger.error(f"资源监控错误: {e}")
    
    def get_current_usage(self) -> Dict[str, float]:
        """获取当前资源使用情况"""
        try:
            cpu_usage = psutil.cpu_percent(interval=0.1)
            memory_usage = psutil.virtual_memory().percent
            
            gpu_usage = 0.0
            if HAS_TORCH and torch.cuda.is_available():
                try:
                    gpu_memory_used = torch.cuda.memory_allocated()
                    gpu_memory_total = torch.cuda.max_memory_allocated()
                    if gpu_memory_total > 0:
                        gpu_usage = (gpu_memory_used / gpu_memory_total) * 100
                except:
                    pass
            
            return {
                'cpu_percent': cpu_usage,
                'memory_percent': memory_usage,
                'gpu_percent': gpu_usage
            }
            
        except Exception as e:
            logger.error(f"获取资源使用情况失败: {e}")
            return {'cpu_percent': 0, 'memory_percent': 0, 'gpu_percent': 0}
    
    def get_usage_statistics(self) -> Dict[str, Any]:
        """获取使用统计"""
        try:
            stats = {}
            
            if self.cpu_usage_history:
                stats['cpu'] = {
                    'avg': np.mean(self.cpu_usage_history),
                    'max': np.max(self.cpu_usage_history),
                    'min': np.min(self.cpu_usage_history)
                }
            
            if self.memory_usage_history:
                stats['memory'] = {
                    'avg': np.mean(self.memory_usage_history),
                    'max': np.max(self.memory_usage_history),
                    'min': np.min(self.memory_usage_history)
                }
            
            if self.gpu_usage_history:
                stats['gpu'] = {
                    'avg': np.mean(self.gpu_usage_history),
                    'max': np.max(self.gpu_usage_history),
                    'min': np.min(self.gpu_usage_history)
                }
            
            return stats
            
        except Exception as e:
            logger.error(f"统计计算失败: {e}")
            return {}


class WorkerPool:
    """工作池管理器"""
    
    def __init__(self, config: BatchConfig):
        self.config = config
        self.workers = []
        self.task_queue = queue.PriorityQueue(maxsize=config.queue_size)
        self.result_queue = queue.Queue()
        self.running = False
        self.resource_monitor = ResourceMonitor()
        
        # 统计信息
        self.tasks_completed = 0
        self.tasks_failed = 0
        self.total_processing_time = 0.0
        
    def start(self):
        """启动工作池"""
        self.running = True
        self.resource_monitor.start_monitoring()
        
        # 根据配置创建工作进程/线程
        if self.config.mode == ProcessingMode.MULTI_PROCESS:
            self._start_process_workers()
        elif self.config.mode == ProcessingMode.MULTI_THREAD:
            self._start_thread_workers()
        elif self.config.mode == ProcessingMode.GPU_BATCH:
            self._start_gpu_workers()
        elif self.config.mode == ProcessingMode.HYBRID:
            self._start_hybrid_workers()
        else:
            logger.info("使用单线程模式")
        
        logger.info(f"工作池启动 - 模式: {self.config.mode.value}, 工作器数量: {len(self.workers)}")
    
    def stop(self):
        """停止工作池"""
        self.running = False
        self.resource_monitor.stop_monitoring()
        
        # 等待所有工作器完成
        for worker in self.workers:
            if hasattr(worker, 'join'):
                worker.join()
        
        logger.info("工作池已停止")
    
    def _start_process_workers(self):
        """启动多进程工作器"""
        for i in range(self.config.max_workers):
            worker = mp.Process(
                target=self._process_worker,
                args=(i,),
                daemon=True
            )
            worker.start()
            self.workers.append(worker)
    
    def _start_thread_workers(self):
        """启动多线程工作器"""
        for i in range(self.config.max_workers):
            worker = threading.Thread(
                target=self._thread_worker,
                args=(i,),
                daemon=True
            )
            worker.start()
            self.workers.append(worker)
    
    def _start_gpu_workers(self):
        """启动GPU工作器"""
        if not HAS_TORCH:
            logger.warning("PyTorch不可用，回退到CPU模式")
            self._start_thread_workers()
            return
            
        # GPU工作器通常使用较少的工作线程
        gpu_workers = min(2, self.config.max_workers)
        for i in range(gpu_workers):
            worker = threading.Thread(
                target=self._gpu_worker,
                args=(i,),
                daemon=True
            )
            worker.start()
            self.workers.append(worker)
    
    def _start_hybrid_workers(self):
        """启动混合模式工作器"""
        # 根据任务类型分配工作器
        cpu_workers = self.config.max_workers // 2
        io_workers = self.config.max_workers - cpu_workers
        
        # CPU密集型工作器 (进程)
        for i in range(cpu_workers):
            worker = mp.Process(
                target=self._process_worker,
                args=(f"cpu_{i}",),
                daemon=True
            )
            worker.start()
            self.workers.append(worker)
        
        # I/O密集型工作器 (线程)
        for i in range(io_workers):
            worker = threading.Thread(
                target=self._thread_worker,
                args=(f"io_{i}",),
                daemon=True
            )
            worker.start()
            self.workers.append(worker)
    
    def _process_worker(self, worker_id: Union[int, str]):
        """进程工作器"""
        logger.info(f"进程工作器 {worker_id} 启动")
        
        while self.running:
            try:
                # 获取任务
                task = self.task_queue.get(timeout=1.0)
                
                # 处理任务
                start_time = time.time()
                result = self._process_task(task, f"proc_{worker_id}")
                processing_time = time.time() - start_time
                
                result.processing_time = processing_time
                
                # 提交结果
                self.result_queue.put(result)
                self.tasks_completed += 1
                self.total_processing_time += processing_time
                
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"进程工作器 {worker_id} 错误: {e}")
                self.tasks_failed += 1
    
    def _thread_worker(self, worker_id: Union[int, str]):
        """线程工作器"""
        logger.info(f"线程工作器 {worker_id} 启动")
        
        while self.running:
            try:
                # 获取任务
                task = self.task_queue.get(timeout=1.0)
                
                # 处理任务
                start_time = time.time()
                result = self._process_task(task, f"thread_{worker_id}")
                processing_time = time.time() - start_time
                
                result.processing_time = processing_time
                
                # 提交结果
                self.result_queue.put(result)
                self.tasks_completed += 1
                self.total_processing_time += processing_time
                
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"线程工作器 {worker_id} 错误: {e}")
                self.tasks_failed += 1
    
    def _gpu_worker(self, worker_id: Union[int, str]):
        """GPU工作器"""
        logger.info(f"GPU工作器 {worker_id} 启动")
        
        # 设置GPU设备
        if torch.cuda.is_available():
            device = torch.device(f'cuda:{worker_id % torch.cuda.device_count()}')
            torch.cuda.set_device(device)
        
        batch_tasks = []
        
        while self.running:
            try:
                # 收集批量任务
                while len(batch_tasks) < self.config.batch_size and self.running:
                    try:
                        task = self.task_queue.get(timeout=0.1)
                        batch_tasks.append(task)
                    except queue.Empty:
                        break
                
                if batch_tasks:
                    # 批量处理
                    start_time = time.time()
                    results = self._process_batch_gpu(batch_tasks, f"gpu_{worker_id}")
                    processing_time = time.time() - start_time
                    
                    # 提交结果
                    for result in results:
                        result.processing_time = processing_time / len(results)
                        self.result_queue.put(result)
                    
                    self.tasks_completed += len(batch_tasks)
                    self.total_processing_time += processing_time
                    
                    batch_tasks.clear()
                
            except Exception as e:
                logger.error(f"GPU工作器 {worker_id} 错误: {e}")
                self.tasks_failed += len(batch_tasks)
                batch_tasks.clear()
    
    def _process_task(self, task: ProcessingTask, worker_id: str) -> ProcessingResult:
        """处理单个任务"""
        try:
            # 这里应该调用实际的处理函数
            # 为了演示，这里只是简单的模拟处理
            result_data = self._dummy_process_frame(task.frame_data)
            
            return ProcessingResult(
                task_id=task.task_id,
                frame_id=task.frame_id,
                timestamp=task.timestamp,
                result_data=result_data,
                processing_time=0.0,  # 将在外部设置
                worker_id=worker_id,
                success=True
            )
            
        except Exception as e:
            return ProcessingResult(
                task_id=task.task_id,
                frame_id=task.frame_id,
                timestamp=task.timestamp,
                result_data=None,
                processing_time=0.0,
                worker_id=worker_id,
                success=False,
                error_message=str(e)
            )
    
    def _process_batch_gpu(self, tasks: List[ProcessingTask], 
                          worker_id: str) -> List[ProcessingResult]:
        """GPU批量处理"""
        results = []
        
        try:
            # 准备批量数据
            batch_data = [task.frame_data for task in tasks]
            
            # GPU批量推理
            batch_results = self._dummy_batch_process_gpu(batch_data)
            
            # 构建结果
            for task, result_data in zip(tasks, batch_results):
                result = ProcessingResult(
                    task_id=task.task_id,
                    frame_id=task.frame_id,
                    timestamp=task.timestamp,
                    result_data=result_data,
                    processing_time=0.0,  # 将在外部设置
                    worker_id=worker_id,
                    success=True
                )
                results.append(result)
            
        except Exception as e:
            # 如果批量处理失败，为所有任务创建失败结果
            for task in tasks:
                result = ProcessingResult(
                    task_id=task.task_id,
                    frame_id=task.frame_id,
                    timestamp=task.timestamp,
                    result_data=None,
                    processing_time=0.0,
                    worker_id=worker_id,
                    success=False,
                    error_message=str(e)
                )
                results.append(result)
        
        return results
    
    def _dummy_process_frame(self, frame_data: Any) -> Any:
        """模拟帧处理 (实际应用中替换为真实处理逻辑)"""
        # 模拟一些计算
        time.sleep(0.01)  # 模拟处理时间
        return {"processed": True, "data": frame_data}
    
    def _dummy_batch_process_gpu(self, batch_data: List[Any]) -> List[Any]:
        """模拟GPU批量处理"""
        time.sleep(0.05)  # 模拟GPU处理时间
        return [{"gpu_processed": True, "data": data} for data in batch_data]


class ParallelFrameProcessor:
    """并行帧处理器 - 主要接口类"""
    
    def __init__(self, config: BatchConfig = None):
        self.config = config or BatchConfig()
        self.worker_pool = None
        self.processing_function = None
        self.batch_processing_function = None
        
        # 统计信息
        self.total_tasks_submitted = 0
        self.total_results_received = 0
        self.start_time = None
        
        logger.info(f"并行帧处理器初始化完成")
        logger.info(f"配置: {self.config}")
    
    def set_processing_function(self, func: Callable[[Any], Any]):
        """设置单帧处理函数"""
        self.processing_function = func
        
    def set_batch_processing_function(self, func: Callable[[List[Any]], List[Any]]):
        """设置批量处理函数"""
        self.batch_processing_function = func
    
    def process_frames_parallel(self, frame_list: List[np.ndarray], 
                              timestamps: List[float] = None,
                              priorities: List[float] = None) -> List[ProcessingResult]:
        """
        并行处理帧序列
        
        Args:
            frame_list: 帧数据列表
            timestamps: 时间戳列表
            priorities: 优先级列表
            
        Returns:
            处理结果列表
        """
        try:
            self.start_time = time.time()
            
            # 创建并启动工作池
            self.worker_pool = WorkerPool(self.config)
            self.worker_pool.start()
            
            # 提交任务
            self._submit_tasks(frame_list, timestamps, priorities)
            
            # 收集结果
            results = self._collect_results(len(frame_list))
            
            # 停止工作池
            self.worker_pool.stop()
            
            # 按frame_id排序结果
            results.sort(key=lambda x: x.frame_id)
            
            processing_time = time.time() - self.start_time
            logger.info(f"并行处理完成:")
            logger.info(f"  处理帧数: {len(frame_list)}")
            logger.info(f"  总耗时: {processing_time:.2f}s")
            logger.info(f"  平均FPS: {len(frame_list)/processing_time:.1f}")
            logger.info(f"  成功率: {sum(1 for r in results if r.success)/len(results)*100:.1f}%")
            
            return results
            
        except Exception as e:
            logger.error(f"并行处理失败: {e}")
            if self.worker_pool:
                self.worker_pool.stop()
            return []
    
    def _submit_tasks(self, frame_list: List[np.ndarray], 
                     timestamps: List[float] = None,
                     priorities: List[float] = None):
        """提交处理任务"""
        try:
            if timestamps is None:
                timestamps = [i * (1.0/30) for i in range(len(frame_list))]  # 假设30fps
            if priorities is None:
                priorities = [1.0] * len(frame_list)
            
            for i, (frame, timestamp, priority) in enumerate(zip(frame_list, timestamps, priorities)):
                task = ProcessingTask(
                    task_id=f"frame_{i}",
                    frame_data=frame,
                    frame_id=i,
                    timestamp=timestamp,
                    priority=priority
                )
                
                # 提交到优先级队列
                self.worker_pool.task_queue.put((priority, task))
                self.total_tasks_submitted += 1
            
            logger.info(f"已提交 {self.total_tasks_submitted} 个处理任务")
            
        except Exception as e:
            logger.error(f"任务提交失败: {e}")
    
    def _collect_results(self, expected_count: int) -> List[ProcessingResult]:
        """收集处理结果"""
        results = []
        timeout_count = 0
        max_timeout_count = 5
        
        while len(results) < expected_count and timeout_count < max_timeout_count:
            try:
                result = self.worker_pool.result_queue.get(timeout=5.0)
                results.append(result)
                self.total_results_received += 1
                timeout_count = 0  # 重置超时计数
                
                # 进度日志
                if len(results) % 100 == 0:
                    progress = (len(results) / expected_count) * 100
                    logger.info(f"结果收集进度: {progress:.1f}% ({len(results)}/{expected_count})")
                
            except queue.Empty:
                timeout_count += 1
                logger.warning(f"结果收集超时 ({timeout_count}/{max_timeout_count})")
        
        if len(results) < expected_count:
            logger.warning(f"收集结果不完整: {len(results)}/{expected_count}")
        
        return results
    
    def get_processing_statistics(self) -> Dict[str, Any]:
        """获取处理统计信息"""
        stats = {
            'config': {
                'mode': self.config.mode.value,
                'max_workers': self.config.max_workers,
                'batch_size': self.config.batch_size
            },
            'tasks': {
                'submitted': self.total_tasks_submitted,
                'completed': self.total_results_received,
                'completion_rate': (self.total_results_received / self.total_tasks_submitted * 100) 
                                 if self.total_tasks_submitted > 0 else 0
            }
        }
        
        if self.worker_pool:
            worker_stats = {
                'tasks_completed': self.worker_pool.tasks_completed,
                'tasks_failed': self.worker_pool.tasks_failed,
                'total_processing_time': self.worker_pool.total_processing_time,
                'avg_processing_time': (self.worker_pool.total_processing_time / 
                                      self.worker_pool.tasks_completed) 
                                     if self.worker_pool.tasks_completed > 0 else 0
            }
            stats['worker_pool'] = worker_stats
            
            # 资源使用统计
            resource_stats = self.worker_pool.resource_monitor.get_usage_statistics()
            if resource_stats:
                stats['resource_usage'] = resource_stats
        
        return stats
    
    def optimize_config_for_system(self) -> BatchConfig:
        """根据系统资源优化配置"""
        try:
            # 获取系统信息
            cpu_count = psutil.cpu_count()
            memory_gb = psutil.virtual_memory().total / (1024**3)
            has_gpu = HAS_TORCH and torch.cuda.is_available()
            
            # 优化配置
            optimized_config = BatchConfig()
            
            if has_gpu and memory_gb >= 8:
                # 高性能GPU系统
                optimized_config.mode = ProcessingMode.GPU_BATCH
                optimized_config.max_workers = min(4, cpu_count)
                optimized_config.batch_size = 32
                optimized_config.max_batch_size = 64
                logger.info("检测到GPU - 使用GPU批量处理模式")
                
            elif cpu_count >= 8 and memory_gb >= 16:
                # 高性能CPU系统
                optimized_config.mode = ProcessingMode.HYBRID
                optimized_config.max_workers = min(cpu_count, 12)
                optimized_config.batch_size = 16
                logger.info("检测到高性能CPU - 使用混合处理模式")
                
            elif cpu_count >= 4:
                # 中等性能系统
                optimized_config.mode = ProcessingMode.MULTI_THREAD
                optimized_config.max_workers = min(cpu_count, 6)
                optimized_config.batch_size = 8
                logger.info("检测到中等性能CPU - 使用多线程模式")
                
            else:
                # 低性能系统
                optimized_config.mode = ProcessingMode.SINGLE_THREAD
                optimized_config.max_workers = 1
                optimized_config.batch_size = 4
                logger.info("检测到低性能系统 - 使用单线程模式")
            
            # 内存限制
            optimized_config.memory_limit_mb = int(memory_gb * 1024 * 0.6)  # 使用60%内存
            
            return optimized_config
            
        except Exception as e:
            logger.error(f"配置优化失败: {e}")
            return BatchConfig()  # 返回默认配置


# 便捷函数
def create_parallel_processor(processing_mode: str = "auto",
                            max_workers: int = None,
                            batch_size: int = 16) -> ParallelFrameProcessor:
    """创建并行处理器"""
    
    if processing_mode == "auto":
        # 自动优化配置
        processor = ParallelFrameProcessor()
        optimized_config = processor.optimize_config_for_system()
        processor.config = optimized_config
    else:
        # 手动配置
        config = BatchConfig(
            mode=ProcessingMode(processing_mode),
            max_workers=max_workers or mp.cpu_count(),
            batch_size=batch_size
        )
        processor = ParallelFrameProcessor(config)
    
    return processor


def batch_process_frames(frames: List[np.ndarray],
                        processing_func: Callable[[np.ndarray], Any],
                        mode: str = "auto",
                        max_workers: int = None) -> List[Any]:
    """批量处理帧的便捷函数"""
    
    processor = create_parallel_processor(mode, max_workers)
    processor.set_processing_function(processing_func)
    
    results = processor.process_frames_parallel(frames)
    
    # 提取处理结果数据
    processed_data = []
    for result in results:
        if result.success:
            processed_data.append(result.result_data)
        else:
            logger.warning(f"帧 {result.frame_id} 处理失败: {result.error_message}")
            processed_data.append(None)
    
    return processed_data


if __name__ == "__main__":
    # 测试代码
    def dummy_frame_processor(frame: np.ndarray) -> Dict[str, Any]:
        """测试用的帧处理函数"""
        # 模拟一些图像处理
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_count = np.count_nonzero(edges)
        
        return {
            'edge_count': edge_count,
            'mean_intensity': np.mean(gray),
            'frame_shape': frame.shape
        }
    
    # 创建测试帧
    test_frames = []
    for i in range(50):
        # 创建随机彩色图像
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        test_frames.append(frame)
    
    print("开始并行处理测试...")
    
    # 测试并行处理
    start_time = time.time()
    results = batch_process_frames(
        frames=test_frames,
        processing_func=dummy_frame_processor,
        mode="auto",
        max_workers=4
    )
    
    processing_time = time.time() - start_time
    
    print(f"并行处理完成:")
    print(f"  处理帧数: {len(test_frames)}")
    print(f"  成功结果: {sum(1 for r in results if r is not None)}")
    print(f"  总耗时: {processing_time:.2f}s")
    print(f"  平均FPS: {len(test_frames)/processing_time:.1f}")
    
    # 显示部分结果
    print(f"\n前5个结果示例:")
    for i, result in enumerate(results[:5]):
        if result:
            print(f"  帧 {i}: 边缘点数={result['edge_count']}, 平均亮度={result['mean_intensity']:.1f}")