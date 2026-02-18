#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
高级监控系统 - Phase 2 监控升级
扩展性能监控覆盖新的优化指标，全面跟踪帧采样、运动检测、并行处理等性能
"""

import os
import time
import threading
import json
import psutil
import gc
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass, field, asdict
from enum import Enum
from datetime import datetime, timedelta
from collections import defaultdict, deque
import queue
import logging
from logger_config import get_logger
import pickle
import numpy as np
from contextlib import contextmanager

# 尝试导入GPU监控
try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import GPUtil
    HAS_GPUTIL = True
except ImportError:
    HAS_GPUTIL = False

logger = get_logger(__name__)


class MetricType(Enum):
    """指标类型"""
    COUNTER = "counter"          # 计数器 (累计值)
    GAUGE = "gauge"             # 测量值 (瞬时值)
    HISTOGRAM = "histogram"      # 直方图 (分布)
    TIMER = "timer"             # 计时器
    RATE = "rate"               # 速率


class AlertLevel(Enum):
    """告警级别"""
    INFO = "info"
    WARNING = "warning" 
    ERROR = "error"
    CRITICAL = "critical"


@dataclass
class MetricPoint:
    """指标数据点"""
    name: str
    value: float
    timestamp: float
    tags: Dict[str, str] = field(default_factory=dict)
    metric_type: MetricType = MetricType.GAUGE


@dataclass
class Alert:
    """告警信息"""
    metric_name: str
    level: AlertLevel
    message: str
    value: float
    threshold: float
    timestamp: float
    resolved: bool = False
    resolution_timestamp: Optional[float] = None


@dataclass
class PerformanceSnapshot:
    """性能快照"""
    timestamp: float
    
    # 系统资源
    cpu_percent: float
    memory_percent: float
    memory_used_mb: float
    gpu_utilization: float
    gpu_memory_used_mb: float
    
    # Phase 2 优化指标
    frame_sampling_fps: float = 0.0
    motion_detection_fps: float = 0.0
    static_optimization_ratio: float = 0.0
    parallel_efficiency: float = 0.0
    
    # 质量指标
    information_retention_rate: float = 1.0
    visual_quality_score: float = 1.0
    error_rate: float = 0.0
    
    # 业务指标
    active_workers: int = 0
    queue_size: int = 0
    processing_latency_ms: float = 0.0


class MetricsCollector:
    """指标收集器"""
    
    def __init__(self, collection_interval: float = 1.0):
        self.collection_interval = collection_interval
        self.metrics_buffer = deque(maxlen=10000)  # 保留最近10000个数据点
        self.collecting = False
        self.collector_thread = None
        
        # 指标注册表
        self.registered_metrics = {}
        self.custom_collectors = {}
        
        # 性能快照
        self.snapshots = deque(maxlen=1000)  # 保留最近1000个快照
        
        logger.info("指标收集器初始化完成")
    
    def register_metric(self, name: str, metric_type: MetricType, 
                       description: str = "", unit: str = ""):
        """注册指标"""
        self.registered_metrics[name] = {
            'type': metric_type,
            'description': description,
            'unit': unit,
            'created_at': time.time()
        }
        logger.debug(f"注册指标: {name} ({metric_type.value})")
    
    def register_custom_collector(self, name: str, collector_func: Callable[[], float]):
        """注册自定义收集器"""
        self.custom_collectors[name] = collector_func
        logger.debug(f"注册自定义收集器: {name}")
    
    def collect_metric(self, name: str, value: float, tags: Dict[str, str] = None):
        """收集指标数据"""
        if tags is None:
            tags = {}
        
        metric_point = MetricPoint(
            name=name,
            value=value,
            timestamp=time.time(),
            tags=tags,
            metric_type=self.registered_metrics.get(name, {}).get('type', MetricType.GAUGE)
        )
        
        self.metrics_buffer.append(metric_point)
    
    def start_collection(self):
        """开始收集"""
        if self.collecting:
            return
        
        self.collecting = True
        self.collector_thread = threading.Thread(
            target=self._collection_loop,
            daemon=True
        )
        self.collector_thread.start()
        logger.info("指标收集已启动")
    
    def stop_collection(self):
        """停止收集"""
        self.collecting = False
        if self.collector_thread:
            self.collector_thread.join()
        logger.info("指标收集已停止")
    
    def _collection_loop(self):
        """收集循环"""
        while self.collecting:
            try:
                # 收集系统指标
                self._collect_system_metrics()
                
                # 收集自定义指标
                self._collect_custom_metrics()
                
                # 创建性能快照
                self._create_performance_snapshot()
                
                time.sleep(self.collection_interval)
                
            except Exception as e:
                logger.error(f"指标收集错误: {e}")
    
    def _collect_system_metrics(self):
        """收集系统指标"""
        try:
            # CPU使用率
            cpu_percent = psutil.cpu_percent(interval=None)
            self.collect_metric("system.cpu.percent", cpu_percent)
            
            # 内存使用
            memory = psutil.virtual_memory()
            self.collect_metric("system.memory.percent", memory.percent)
            self.collect_metric("system.memory.used_mb", memory.used / (1024**2))
            self.collect_metric("system.memory.available_mb", memory.available / (1024**2))
            
            # 磁盘I/O
            disk_io = psutil.disk_io_counters()
            if disk_io:
                self.collect_metric("system.disk.read_bytes", disk_io.read_bytes)
                self.collect_metric("system.disk.write_bytes", disk_io.write_bytes)
            
            # 网络I/O
            net_io = psutil.net_io_counters()
            if net_io:
                self.collect_metric("system.network.bytes_sent", net_io.bytes_sent)
                self.collect_metric("system.network.bytes_recv", net_io.bytes_recv)
            
            # GPU指标 (如果可用)
            if HAS_TORCH and torch.cuda.is_available():
                try:
                    gpu_memory_used = torch.cuda.memory_allocated() / (1024**2)  # MB
                    gpu_memory_total = torch.cuda.max_memory_allocated() / (1024**2)
                    gpu_utilization = (gpu_memory_used / gpu_memory_total * 100) if gpu_memory_total > 0 else 0
                    
                    self.collect_metric("system.gpu.memory_used_mb", gpu_memory_used)
                    self.collect_metric("system.gpu.memory_total_mb", gpu_memory_total)
                    self.collect_metric("system.gpu.utilization_percent", gpu_utilization)
                except Exception as e:
                    logger.debug(f"GPU指标收集失败: {e}")
            
        except Exception as e:
            logger.error(f"系统指标收集失败: {e}")
    
    def _collect_custom_metrics(self):
        """收集自定义指标"""
        for name, collector_func in self.custom_collectors.items():
            try:
                value = collector_func()
                self.collect_metric(name, value)
            except Exception as e:
                logger.error(f"自定义指标 {name} 收集失败: {e}")
    
    def _create_performance_snapshot(self):
        """创建性能快照"""
        try:
            # 获取最新指标值
            latest_metrics = self._get_latest_metrics()
            
            snapshot = PerformanceSnapshot(
                timestamp=time.time(),
                cpu_percent=latest_metrics.get("system.cpu.percent", 0.0),
                memory_percent=latest_metrics.get("system.memory.percent", 0.0),
                memory_used_mb=latest_metrics.get("system.memory.used_mb", 0.0),
                gpu_utilization=latest_metrics.get("system.gpu.utilization_percent", 0.0),
                gpu_memory_used_mb=latest_metrics.get("system.gpu.memory_used_mb", 0.0),
                
                # Phase 2 指标
                frame_sampling_fps=latest_metrics.get("phase2.frame_sampling.fps", 0.0),
                motion_detection_fps=latest_metrics.get("phase2.motion_detection.fps", 0.0),
                static_optimization_ratio=latest_metrics.get("phase2.static_optimization.ratio", 0.0),
                parallel_efficiency=latest_metrics.get("phase2.parallel.efficiency", 0.0),
                
                # 质量指标
                information_retention_rate=latest_metrics.get("quality.information_retention", 1.0),
                visual_quality_score=latest_metrics.get("quality.visual_score", 1.0),
                error_rate=latest_metrics.get("system.error_rate", 0.0),
                
                # 业务指标
                active_workers=int(latest_metrics.get("business.active_workers", 0)),
                queue_size=int(latest_metrics.get("business.queue_size", 0)),
                processing_latency_ms=latest_metrics.get("business.processing_latency_ms", 0.0)
            )
            
            self.snapshots.append(snapshot)
            
        except Exception as e:
            logger.error(f"性能快照创建失败: {e}")
    
    def _get_latest_metrics(self) -> Dict[str, float]:
        """获取最新指标值"""
        latest_metrics = {}
        
        # 从缓冲区中获取每个指标的最新值
        for metric in reversed(self.metrics_buffer):
            if metric.name not in latest_metrics:
                latest_metrics[metric.name] = metric.value
        
        return latest_metrics
    
    def get_metric_history(self, metric_name: str, duration_seconds: int = 300) -> List[MetricPoint]:
        """获取指标历史"""
        cutoff_time = time.time() - duration_seconds
        
        history = []
        for metric in self.metrics_buffer:
            if metric.name == metric_name and metric.timestamp >= cutoff_time:
                history.append(metric)
        
        return sorted(history, key=lambda x: x.timestamp)
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取收集统计"""
        return {
            'total_metrics_collected': len(self.metrics_buffer),
            'registered_metrics_count': len(self.registered_metrics),
            'custom_collectors_count': len(self.custom_collectors),
            'snapshots_count': len(self.snapshots),
            'collection_active': self.collecting,
            'buffer_utilization': len(self.metrics_buffer) / self.metrics_buffer.maxlen
        }


class AlertManager:
    """告警管理器"""
    
    def __init__(self):
        self.alert_rules = {}
        self.active_alerts = {}
        self.alert_history = deque(maxlen=1000)
        self.alert_handlers = {}
        
        logger.info("告警管理器初始化完成")
    
    def register_alert_rule(self, metric_name: str, condition: str, 
                          threshold: float, level: AlertLevel,
                          message_template: str = ""):
        """注册告警规则"""
        self.alert_rules[metric_name] = {
            'condition': condition,  # 'gt', 'lt', 'eq', 'gte', 'lte'
            'threshold': threshold,
            'level': level,
            'message_template': message_template or f"{metric_name} {condition} {threshold}",
            'created_at': time.time()
        }
        logger.info(f"注册告警规则: {metric_name} {condition} {threshold}")
    
    def register_alert_handler(self, level: AlertLevel, handler: Callable[[Alert], None]):
        """注册告警处理器"""
        if level not in self.alert_handlers:
            self.alert_handlers[level] = []
        self.alert_handlers[level].append(handler)
        logger.info(f"注册告警处理器: {level.value}")
    
    def check_alerts(self, metrics: List[MetricPoint]):
        """检查告警"""
        for metric in metrics:
            if metric.name in self.alert_rules:
                rule = self.alert_rules[metric.name]
                
                # 评估条件
                triggered = self._evaluate_condition(
                    metric.value, rule['condition'], rule['threshold']
                )
                
                alert_key = f"{metric.name}_{rule['condition']}_{rule['threshold']}"
                
                if triggered:
                    if alert_key not in self.active_alerts:
                        # 新告警
                        alert = Alert(
                            metric_name=metric.name,
                            level=rule['level'],
                            message=rule['message_template'].format(
                                metric_name=metric.name,
                                value=metric.value,
                                threshold=rule['threshold']
                            ),
                            value=metric.value,
                            threshold=rule['threshold'],
                            timestamp=metric.timestamp
                        )
                        
                        self.active_alerts[alert_key] = alert
                        self.alert_history.append(alert)
                        self._handle_alert(alert)
                        
                        logger.warning(f"触发告警: {alert.message}")
                
                else:
                    if alert_key in self.active_alerts:
                        # 告警恢复
                        alert = self.active_alerts[alert_key]
                        alert.resolved = True
                        alert.resolution_timestamp = metric.timestamp
                        
                        del self.active_alerts[alert_key]
                        logger.info(f"告警恢复: {alert.message}")
    
    def _evaluate_condition(self, value: float, condition: str, threshold: float) -> bool:
        """评估告警条件"""
        if condition == 'gt':
            return value > threshold
        elif condition == 'lt':
            return value < threshold
        elif condition == 'eq':
            return abs(value - threshold) < 1e-6
        elif condition == 'gte':
            return value >= threshold
        elif condition == 'lte':
            return value <= threshold
        else:
            logger.error(f"未知的告警条件: {condition}")
            return False
    
    def _handle_alert(self, alert: Alert):
        """处理告警"""
        handlers = self.alert_handlers.get(alert.level, [])
        for handler in handlers:
            try:
                handler(alert)
            except Exception as e:
                logger.error(f"告警处理器执行失败: {e}")
    
    def get_active_alerts(self) -> List[Alert]:
        """获取活跃告警"""
        return list(self.active_alerts.values())
    
    def get_alert_statistics(self) -> Dict[str, Any]:
        """获取告警统计"""
        level_counts = defaultdict(int)
        for alert in self.alert_history:
            level_counts[alert.level.value] += 1
        
        return {
            'active_alerts_count': len(self.active_alerts),
            'total_alerts_count': len(self.alert_history),
            'alerts_by_level': dict(level_counts),
            'alert_rules_count': len(self.alert_rules)
        }


class Phase2MonitoringDashboard:
    """Phase 2 监控仪表板"""
    
    def __init__(self, metrics_collector: MetricsCollector, alert_manager: AlertManager):
        self.metrics_collector = metrics_collector
        self.alert_manager = alert_manager
        self.dashboard_data = {}
        
    def generate_dashboard_data(self) -> Dict[str, Any]:
        """生成仪表板数据"""
        try:
            current_time = time.time()
            
            # 获取最新性能快照
            latest_snapshot = None
            if self.metrics_collector.snapshots:
                latest_snapshot = self.metrics_collector.snapshots[-1]
            
            # 获取关键指标的历史数据
            cpu_history = self.metrics_collector.get_metric_history("system.cpu.percent", 300)
            memory_history = self.metrics_collector.get_metric_history("system.memory.percent", 300)
            
            # Phase 2 优化指标历史
            frame_sampling_history = self.metrics_collector.get_metric_history(
                "phase2.frame_sampling.fps", 300
            )
            
            # 计算性能趋势
            performance_trend = self._calculate_performance_trend()
            
            # 活跃告警
            active_alerts = self.alert_manager.get_active_alerts()
            
            dashboard_data = {
                'timestamp': current_time,
                'system_overview': {
                    'cpu_percent': latest_snapshot.cpu_percent if latest_snapshot else 0,
                    'memory_percent': latest_snapshot.memory_percent if latest_snapshot else 0,
                    'gpu_utilization': latest_snapshot.gpu_utilization if latest_snapshot else 0,
                    'status': self._determine_system_status(latest_snapshot)
                },
                'phase2_optimizations': {
                    'frame_sampling_fps': latest_snapshot.frame_sampling_fps if latest_snapshot else 0,
                    'motion_detection_fps': latest_snapshot.motion_detection_fps if latest_snapshot else 0,
                    'static_optimization_ratio': latest_snapshot.static_optimization_ratio if latest_snapshot else 0,
                    'parallel_efficiency': latest_snapshot.parallel_efficiency if latest_snapshot else 0,
                    'optimization_status': self._determine_optimization_status(latest_snapshot)
                },
                'quality_metrics': {
                    'information_retention_rate': latest_snapshot.information_retention_rate if latest_snapshot else 1.0,
                    'visual_quality_score': latest_snapshot.visual_quality_score if latest_snapshot else 1.0,
                    'error_rate': latest_snapshot.error_rate if latest_snapshot else 0.0,
                    'quality_status': self._determine_quality_status(latest_snapshot)
                },
                'performance_trends': performance_trend,
                'alerts': {
                    'active_count': len(active_alerts),
                    'critical_count': sum(1 for alert in active_alerts if alert.level == AlertLevel.CRITICAL),
                    'recent_alerts': [asdict(alert) for alert in active_alerts[:5]]
                },
                'metrics_statistics': self.metrics_collector.get_statistics(),
                'alert_statistics': self.alert_manager.get_alert_statistics()
            }
            
            self.dashboard_data = dashboard_data
            return dashboard_data
            
        except Exception as e:
            logger.error(f"仪表板数据生成失败: {e}")
            return {}
    
    def _determine_system_status(self, snapshot: Optional[PerformanceSnapshot]) -> str:
        """确定系统状态"""
        if not snapshot:
            return "unknown"
        
        if snapshot.cpu_percent > 90 or snapshot.memory_percent > 95:
            return "critical"
        elif snapshot.cpu_percent > 70 or snapshot.memory_percent > 80:
            return "warning"
        else:
            return "healthy"
    
    def _determine_optimization_status(self, snapshot: Optional[PerformanceSnapshot]) -> str:
        """确定优化状态"""
        if not snapshot:
            return "unknown"
        
        # 评估Phase 2优化效果
        scores = []
        
        if snapshot.frame_sampling_fps > 0:
            scores.append(min(snapshot.frame_sampling_fps / 30.0, 1.0))  # 期望30fps
        
        if snapshot.parallel_efficiency > 0:
            scores.append(snapshot.parallel_efficiency)
        
        if snapshot.static_optimization_ratio > 0:
            scores.append(snapshot.static_optimization_ratio)
        
        if not scores:
            return "inactive"
        
        avg_score = sum(scores) / len(scores)
        
        if avg_score >= 0.8:
            return "excellent"
        elif avg_score >= 0.6:
            return "good"
        elif avg_score >= 0.4:
            return "fair"
        else:
            return "poor"
    
    def _determine_quality_status(self, snapshot: Optional[PerformanceSnapshot]) -> str:
        """确定质量状态"""
        if not snapshot:
            return "unknown"
        
        if (snapshot.information_retention_rate >= 0.98 and 
            snapshot.visual_quality_score >= 0.95 and 
            snapshot.error_rate <= 0.01):
            return "excellent"
        elif (snapshot.information_retention_rate >= 0.95 and 
              snapshot.visual_quality_score >= 0.90 and 
              snapshot.error_rate <= 0.05):
            return "good"
        else:
            return "needs_attention"
    
    def _calculate_performance_trend(self) -> Dict[str, str]:
        """计算性能趋势"""
        try:
            if len(self.metrics_collector.snapshots) < 10:
                return {"cpu": "stable", "memory": "stable", "optimization": "stable"}
            
            recent_snapshots = list(self.metrics_collector.snapshots)[-10:]
            
            # CPU趋势
            cpu_values = [s.cpu_percent for s in recent_snapshots]
            cpu_trend = self._calculate_trend(cpu_values)
            
            # 内存趋势
            memory_values = [s.memory_percent for s in recent_snapshots]
            memory_trend = self._calculate_trend(memory_values)
            
            # 优化效果趋势
            optimization_values = [s.parallel_efficiency for s in recent_snapshots]
            optimization_trend = self._calculate_trend(optimization_values)
            
            return {
                "cpu": cpu_trend,
                "memory": memory_trend,
                "optimization": optimization_trend
            }
            
        except Exception as e:
            logger.error(f"性能趋势计算失败: {e}")
            return {"cpu": "unknown", "memory": "unknown", "optimization": "unknown"}
    
    def _calculate_trend(self, values: List[float]) -> str:
        """计算趋势"""
        if len(values) < 2:
            return "stable"
        
        # 简单线性趋势计算
        first_half = values[:len(values)//2]
        second_half = values[len(values)//2:]
        
        first_avg = sum(first_half) / len(first_half)
        second_avg = sum(second_half) / len(second_half)
        
        diff_percent = ((second_avg - first_avg) / first_avg) * 100 if first_avg > 0 else 0
        
        if diff_percent > 10:
            return "increasing"
        elif diff_percent < -10:
            return "decreasing"
        else:
            return "stable"
    
    def export_dashboard_json(self, filepath: str):
        """导出仪表板数据为JSON"""
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(self.dashboard_data, f, indent=2, ensure_ascii=False)
            logger.info(f"仪表板数据已导出: {filepath}")
        except Exception as e:
            logger.error(f"仪表板数据导出失败: {e}")


class AdvancedMonitoringSystem:
    """高级监控系统 - 主控制器"""
    
    def __init__(self, collection_interval: float = 1.0):
        self.metrics_collector = MetricsCollector(collection_interval)
        self.alert_manager = AlertManager()
        self.dashboard = Phase2MonitoringDashboard(self.metrics_collector, self.alert_manager)
        
        # 监控状态
        self.monitoring_active = False
        self.monitor_thread = None
        
        # 注册默认指标和告警
        self._register_default_metrics()
        self._register_default_alerts()
        self._register_default_alert_handlers()
        
        logger.info("高级监控系统初始化完成")
    
    def _register_default_metrics(self):
        """注册默认指标"""
        # 系统指标
        self.metrics_collector.register_metric("system.cpu.percent", MetricType.GAUGE, "CPU使用率", "%")
        self.metrics_collector.register_metric("system.memory.percent", MetricType.GAUGE, "内存使用率", "%")
        self.metrics_collector.register_metric("system.gpu.utilization_percent", MetricType.GAUGE, "GPU使用率", "%")
        
        # Phase 2 优化指标
        self.metrics_collector.register_metric("phase2.frame_sampling.fps", MetricType.GAUGE, "帧采样FPS", "fps")
        self.metrics_collector.register_metric("phase2.motion_detection.fps", MetricType.GAUGE, "运动检测FPS", "fps")
        self.metrics_collector.register_metric("phase2.static_optimization.ratio", MetricType.GAUGE, "静态优化比例", "ratio")
        self.metrics_collector.register_metric("phase2.parallel.efficiency", MetricType.GAUGE, "并行效率", "ratio")
        
        # 质量指标
        self.metrics_collector.register_metric("quality.information_retention", MetricType.GAUGE, "信息保留率", "ratio")
        self.metrics_collector.register_metric("quality.visual_score", MetricType.GAUGE, "视觉质量评分", "score")
        self.metrics_collector.register_metric("system.error_rate", MetricType.GAUGE, "错误率", "ratio")
    
    def _register_default_alerts(self):
        """注册默认告警规则"""
        # 系统资源告警
        self.alert_manager.register_alert_rule(
            "system.cpu.percent", "gt", 85.0, AlertLevel.WARNING,
            "CPU使用率过高: {value:.1f}% > {threshold:.1f}%"
        )
        
        self.alert_manager.register_alert_rule(
            "system.memory.percent", "gt", 90.0, AlertLevel.CRITICAL,
            "内存使用率过高: {value:.1f}% > {threshold:.1f}%"
        )
        
        # Phase 2 性能告警
        self.alert_manager.register_alert_rule(
            "phase2.frame_sampling.fps", "lt", 10.0, AlertLevel.WARNING,
            "帧采样FPS过低: {value:.1f} < {threshold:.1f}"
        )
        
        self.alert_manager.register_alert_rule(
            "phase2.parallel.efficiency", "lt", 0.5, AlertLevel.WARNING,
            "并行效率过低: {value:.2f} < {threshold:.2f}"
        )
        
        # 质量告警
        self.alert_manager.register_alert_rule(
            "quality.information_retention", "lt", 0.95, AlertLevel.ERROR,
            "信息保留率过低: {value:.2f} < {threshold:.2f}"
        )
        
        self.alert_manager.register_alert_rule(
            "system.error_rate", "gt", 0.05, AlertLevel.ERROR,
            "错误率过高: {value:.2f} > {threshold:.2f}"
        )
    
    def _register_default_alert_handlers(self):
        """注册默认告警处理器"""
        def log_alert_handler(alert: Alert):
            level_map = {
                AlertLevel.INFO: logger.info,
                AlertLevel.WARNING: logger.warning,
                AlertLevel.ERROR: logger.error,
                AlertLevel.CRITICAL: logger.critical
            }
            log_func = level_map.get(alert.level, logger.info)
            log_func(f"告警: {alert.message}")
        
        # 为所有级别注册日志处理器
        for level in AlertLevel:
            self.alert_manager.register_alert_handler(level, log_alert_handler)
    
    def start_monitoring(self):
        """启动监控"""
        if self.monitoring_active:
            logger.warning("监控已经启动")
            return
        
        self.monitoring_active = True
        
        # 启动指标收集
        self.metrics_collector.start_collection()
        
        # 启动监控主循环
        self.monitor_thread = threading.Thread(
            target=self._monitoring_loop,
            daemon=True
        )
        self.monitor_thread.start()
        
        logger.info("高级监控系统已启动")
    
    def stop_monitoring(self):
        """停止监控"""
        self.monitoring_active = False
        
        # 停止指标收集
        self.metrics_collector.stop_collection()
        
        # 等待监控线程结束
        if self.monitor_thread:
            self.monitor_thread.join()
        
        logger.info("高级监控系统已停止")
    
    def _monitoring_loop(self):
        """监控主循环"""
        while self.monitoring_active:
            try:
                # 检查告警
                recent_metrics = list(self.metrics_collector.metrics_buffer)[-100:]  # 最近100个指标
                self.alert_manager.check_alerts(recent_metrics)
                
                # 更新仪表板
                self.dashboard.generate_dashboard_data()
                
                time.sleep(5.0)  # 每5秒检查一次
                
            except Exception as e:
                logger.error(f"监控循环错误: {e}")
    
    def record_phase2_metric(self, metric_name: str, value: float, tags: Dict[str, str] = None):
        """记录Phase 2优化指标"""
        full_metric_name = f"phase2.{metric_name}"
        self.metrics_collector.collect_metric(full_metric_name, value, tags)
    
    def record_quality_metric(self, metric_name: str, value: float, tags: Dict[str, str] = None):
        """记录质量指标"""
        full_metric_name = f"quality.{metric_name}"
        self.metrics_collector.collect_metric(full_metric_name, value, tags)
    
    @contextmanager
    def measure_performance(self, operation_name: str):
        """性能测量上下文管理器"""
        start_time = time.time()
        try:
            yield
        finally:
            duration = time.time() - start_time
            self.metrics_collector.collect_metric(
                f"performance.{operation_name}.duration_ms",
                duration * 1000,
                {"operation": operation_name}
            )
    
    def get_dashboard_data(self) -> Dict[str, Any]:
        """获取仪表板数据"""
        return self.dashboard.generate_dashboard_data()
    
    def export_monitoring_report(self, filepath: str):
        """导出监控报告"""
        try:
            dashboard_data = self.get_dashboard_data()
            
            report = {
                'report_metadata': {
                    'generated_at': datetime.now().isoformat(),
                    'monitoring_system': 'Phase 2 Advanced Monitoring',
                    'report_type': 'comprehensive'
                },
                'dashboard_data': dashboard_data,
                'metrics_statistics': self.metrics_collector.get_statistics(),
                'alert_statistics': self.alert_manager.get_alert_statistics(),
                'active_alerts': [asdict(alert) for alert in self.alert_manager.get_active_alerts()]
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)
            
            logger.info(f"监控报告已导出: {filepath}")
            
        except Exception as e:
            logger.error(f"监控报告导出失败: {e}")


# 全局监控系统实例
_global_monitoring_system = None

def get_monitoring_system() -> AdvancedMonitoringSystem:
    """获取全局监控系统实例"""
    global _global_monitoring_system
    if _global_monitoring_system is None:
        _global_monitoring_system = AdvancedMonitoringSystem()
    return _global_monitoring_system


def start_global_monitoring():
    """启动全局监控"""
    monitoring_system = get_monitoring_system()
    monitoring_system.start_monitoring()


def stop_global_monitoring():
    """停止全局监控"""
    monitoring_system = get_monitoring_system()
    monitoring_system.stop_monitoring()


# 便捷装饰器
def monitor_performance(operation_name: str):
    """性能监控装饰器"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            monitoring_system = get_monitoring_system()
            with monitoring_system.measure_performance(operation_name):
                return func(*args, **kwargs)
        return wrapper
    return decorator


if __name__ == "__main__":
    # 测试监控系统
    print("启动高级监控系统测试...")
    
    monitoring_system = AdvancedMonitoringSystem(collection_interval=0.5)
    monitoring_system.start_monitoring()
    
    try:
        # 模拟一些指标
        for i in range(20):
            monitoring_system.record_phase2_metric("frame_sampling.fps", 25.0 + i * 0.5)
            monitoring_system.record_phase2_metric("parallel.efficiency", 0.8 + i * 0.01)
            monitoring_system.record_quality_metric("information_retention", 0.98 - i * 0.001)
            
            time.sleep(1)
            
            if i % 5 == 0:
                dashboard_data = monitoring_system.get_dashboard_data()
                print(f"仪表板状态: {dashboard_data.get('system_overview', {}).get('status', 'unknown')}")
    
    finally:
        monitoring_system.stop_monitoring()
        
        # 导出报告
        report_path = "cache/monitoring_report_test.json"
        os.makedirs("cache", exist_ok=True)
        monitoring_system.export_monitoring_report(report_path)
        print(f"测试报告已导出: {report_path}")