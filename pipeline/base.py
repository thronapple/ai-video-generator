#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Pipeline基础架构模块
提供视频生成流程的可组合、可测试框架
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, List
from dataclasses import dataclass, field
import time
import traceback
from logger_config import get_logger

# 导入依赖注入相关
try:
    from container import get_container, auto_wire
    DI_AVAILABLE = True
except ImportError:
    DI_AVAILABLE = False

@dataclass
class PipelineContext:
    """Pipeline执行上下文

    封装Pipeline各阶段间传递的数据和状态
    """
    project_config: Dict[str, Any]
    working_dir: str
    assets: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def __post_init__(self):
        """初始化后处理"""
        if self.assets is None:
            self.assets = {}
        if self.metadata is None:
            self.metadata = {}

        # 记录创建时间
        self.metadata['created_at'] = time.time()
        self.metadata['stage_timings'] = {}

    def add_asset(self, key: str, value: Any) -> None:
        """添加资产"""
        self.assets[key] = value

    def get_asset(self, key: str, default: Any = None) -> Any:
        """获取资产"""
        return self.assets.get(key, default)

    def add_error(self, error: str) -> None:
        """添加错误"""
        self.errors.append(error)

    def add_warning(self, warning: str) -> None:
        """添加警告"""
        self.warnings.append(warning)

    def has_errors(self) -> bool:
        """检查是否有错误"""
        return len(self.errors) > 0

class PipelineStage(ABC):
    """Pipeline阶段基类

    定义Pipeline中每个处理阶段的接口和通用行为
    """

    def __init__(self, name: str, description: str = ""):
        self.name = name
        self.description = description
        self.logger = get_logger(f"pipeline.{name}")
        self._start_time = None
        self._end_time = None

    @abstractmethod
    def process(self, context: PipelineContext) -> PipelineContext:
        """处理当前阶段

        Args:
            context: Pipeline上下文

        Returns:
            更新后的Pipeline上下文

        Raises:
            VideoProcessingError: 处理失败时抛出
        """
        pass

    def validate_input(self, context: PipelineContext) -> bool:
        """验证输入参数

        Args:
            context: Pipeline上下文

        Returns:
            验证是否通过
        """
        return True

    def cleanup(self, context: PipelineContext) -> None:
        """清理资源

        Args:
            context: Pipeline上下文
        """
        pass

    def execute(self, context: PipelineContext) -> PipelineContext:
        """执行阶段，包含完整的生命周期管理

        Args:
            context: Pipeline上下文

        Returns:
            处理后的上下文
        """
        self._start_time = time.time()
        stage_name = self.name

        try:
            self.logger.info(f"开始执行阶段: {stage_name}")

            # 验证输入
            if not self.validate_input(context):
                raise ValueError(f"阶段 {stage_name} 输入验证失败")

            # 执行处理
            result_context = self.process(context)

            # 记录执行时间
            self._end_time = time.time()
            execution_time = self._end_time - self._start_time
            result_context.metadata['stage_timings'][stage_name] = execution_time

            self.logger.info(f"阶段 {stage_name} 执行完成，耗时: {execution_time:.2f}秒")
            return result_context

        except Exception as e:
            self._end_time = time.time()
            error_msg = f"阶段 {stage_name} 执行失败: {str(e)}"
            self.logger.error(error_msg)
            self.logger.debug(f"详细错误: {traceback.format_exc()}")

            context.add_error(error_msg)
            raise

        finally:
            # 清理资源
            try:
                self.cleanup(context)
            except Exception as cleanup_error:
                self.logger.warning(f"阶段 {stage_name} 清理失败: {cleanup_error}")

    @property
    def execution_time(self) -> Optional[float]:
        """获取执行时间"""
        if self._start_time and self._end_time:
            return self._end_time - self._start_time
        return None


class VideoGenerationPipeline:
    """视频生成Pipeline

    管理整个视频生成流程的执行和协调
    """

    def __init__(self, name: str = "video_generation"):
        self.name = name
        self.stages: List[PipelineStage] = []
        self.logger = get_logger(f"pipeline.{name}")
        self._execution_start = None
        self._execution_end = None

    def add_stage(self, stage: PipelineStage) -> None:
        """添加处理阶段

        Args:
            stage: Pipeline阶段实例
        """
        self.stages.append(stage)
        self.logger.debug(f"添加阶段: {stage.name}")

    def remove_stage(self, stage_name: str) -> bool:
        """移除处理阶段

        Args:
            stage_name: 阶段名称

        Returns:
            是否成功移除
        """
        for i, stage in enumerate(self.stages):
            if stage.name == stage_name:
                del self.stages[i]
                self.logger.debug(f"移除阶段: {stage_name}")
                return True
        return False

    def get_stage(self, stage_name: str) -> Optional[PipelineStage]:
        """获取指定阶段

        Args:
            stage_name: 阶段名称

        Returns:
            阶段实例或None
        """
        for stage in self.stages:
            if stage.name == stage_name:
                return stage
        return None

    def execute(self, project_config: Dict[str, Any], progress_callback=None) -> Dict[str, Any]:
        """执行Pipeline

        Args:
            project_config: 项目配置
            progress_callback: 进度回调函数

        Returns:
            执行结果
        """
        self._execution_start = time.time()

        # 创建上下文
        context = PipelineContext(
            project_config=project_config,
            working_dir=project_config.get('project_dir', '.')
        )

        try:
            self.logger.info(f"开始执行Pipeline: {self.name}")
            self.logger.info(f"总共 {len(self.stages)} 个阶段")

            # 执行各阶段
            for i, stage in enumerate(self.stages):
                try:
                    # 更新进度
                    if progress_callback:
                        progress = int((i / len(self.stages)) * 90)  # 保留10%给最终处理
                        progress_callback(stage.name, progress, f'执行阶段: {stage.name}')

                    # 执行阶段
                    context = stage.execute(context)

                except Exception as stage_error:
                    self.logger.error(f"Pipeline在阶段 {stage.name} 中断: {stage_error}")
                    return self._create_error_result(context, str(stage_error))

            # 执行完成
            self._execution_end = time.time()
            total_time = self._execution_end - self._execution_start

            if progress_callback:
                progress_callback('completed', 100, 'Pipeline执行完成!')

            return self._create_success_result(context, total_time)

        except Exception as e:
            self._execution_end = time.time()
            error_msg = f"Pipeline执行失败: {str(e)}"
            self.logger.error(error_msg)
            self.logger.debug(f"Pipeline详细错误: {traceback.format_exc()}")

            if progress_callback:
                progress_callback('error', 0, error_msg)

            return self._create_error_result(context, error_msg)

        finally:
            # 清理所有阶段资源
            self._cleanup_all_stages(context)

    def _create_success_result(self, context: PipelineContext, total_time: float) -> Dict[str, Any]:
        """创建成功结果"""
        return {
            'success': True,
            'context': context,
            'message': 'Pipeline执行完成',
            'total_time': total_time,
            'stage_timings': context.metadata.get('stage_timings', {}),
            'warnings': context.warnings,
            'assets': context.assets
        }

    def _create_error_result(self, context: PipelineContext, error_msg: str) -> Dict[str, Any]:
        """创建错误结果"""
        return {
            'success': False,
            'error': error_msg,
            'context': context,
            'errors': context.errors,
            'warnings': context.warnings,
            'partial_assets': context.assets
        }

    def _cleanup_all_stages(self, context: PipelineContext) -> None:
        """清理所有阶段资源"""
        for stage in self.stages:
            try:
                stage.cleanup(context)
            except Exception as cleanup_error:
                self.logger.warning(f"清理阶段 {stage.name} 失败: {cleanup_error}")

    @property
    def total_execution_time(self) -> Optional[float]:
        """获取总执行时间"""
        if self._execution_start and self._execution_end:
            return self._execution_end - self._execution_start
        return None

    def get_pipeline_info(self) -> Dict[str, Any]:
        """获取Pipeline信息"""
        return {
            'name': self.name,
            'stages': [
                {
                    'name': stage.name,
                    'description': stage.description,
                    'execution_time': stage.execution_time
                }
                for stage in self.stages
            ],
            'total_stages': len(self.stages),
            'total_execution_time': self.total_execution_time
        }


# 便利函数
def create_standard_pipeline() -> VideoGenerationPipeline:
    """创建标准视频生成Pipeline

    Returns:
        配置好的Pipeline实例
    """
    pipeline = VideoGenerationPipeline("standard_video_generation")

    # 注意: 具体的Stage将在其他模块中定义和添加
    # pipeline.add_stage(AudioProcessingStage())
    # pipeline.add_stage(SubtitleGenerationStage())
    # pipeline.add_stage(BGMIntegrationStage())
    # pipeline.add_stage(VideoCreationStage())

    return pipeline