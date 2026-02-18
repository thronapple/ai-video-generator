#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Web接口适配器
将Flask Web层与Pipeline架构完全解耦
"""

import os
import json
import uuid
import time
from typing import Dict, Any, Optional, Callable, List
from flask import Flask, jsonify, request, session
from flask_socketio import SocketIO, emit, join_room, leave_room

from pipeline.base import VideoGenerationPipeline, PipelineContext
from container import get_container
from logger_config import get_logger
from config import load_pipeline_config
from exceptions import VideoProcessingError, ConfigurationError

logger = get_logger(__name__)


class WebProgressAdapter:
    """Web进度适配器 - 将Pipeline进度转换为Web SocketIO事件"""

    def __init__(self, socketio: SocketIO, room: str):
        self.socketio = socketio
        self.room = room
        self.logger = get_logger(f"{__name__}.progress")

    def __call__(self, stage_name: str, progress: int, message: str):
        """进度回调函数，将Pipeline进度发送到Web客户端"""
        try:
            self.socketio.emit('progress_update', {
                'stage': stage_name,
                'progress': progress,
                'message': message,
                'timestamp': time.time()
            }, room=self.room)

            self.logger.debug(f"发送进度更新到房间 {self.room}: {stage_name} - {progress}% - {message}")

        except Exception as e:
            self.logger.error(f"发送进度更新失败: {e}")


class WebProjectManager:
    """Web项目管理器 - 处理项目CRUD操作"""

    def __init__(self, projects_dir: str = "projects"):
        self.projects_dir = projects_dir
        self.logger = get_logger(f"{__name__}.project")

        # 确保项目目录存在
        os.makedirs(projects_dir, exist_ok=True)

    def create_project(self, project_data: Dict[str, Any]) -> Dict[str, Any]:
        """创建新项目"""
        try:
            project_id = str(uuid.uuid4())
            project_dir = os.path.join(self.projects_dir, project_id)
            os.makedirs(project_dir, exist_ok=True)

            # 保存项目配置
            project_config = {
                'id': project_id,
                'name': project_data.get('name', f'项目_{project_id[:8]}'),
                'description': project_data.get('description', ''),
                'domain': project_data.get('domain', 'tech'),
                'created_at': time.time(),
                'status': 'created',
                'project_dir': project_dir
            }

            config_file = os.path.join(project_dir, 'project_config.json')
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(project_config, f, ensure_ascii=False, indent=2)

            self.logger.info(f"创建项目成功: {project_id}")
            return {'success': True, 'project_id': project_id, 'config': project_config}

        except Exception as e:
            self.logger.error(f"创建项目失败: {e}")
            return {'success': False, 'error': str(e)}

    def get_project(self, project_id: str) -> Optional[Dict[str, Any]]:
        """获取项目配置"""
        try:
            config_file = os.path.join(self.projects_dir, project_id, 'project_config.json')
            if not os.path.exists(config_file):
                return None

            with open(config_file, 'r', encoding='utf-8') as f:
                return json.load(f)

        except Exception as e:
            self.logger.error(f"获取项目配置失败 {project_id}: {e}")
            return None

    def update_project_status(self, project_id: str, status: str, additional_data: Optional[Dict] = None):
        """更新项目状态"""
        try:
            project_config = self.get_project(project_id)
            if not project_config:
                return False

            project_config['status'] = status
            project_config['updated_at'] = time.time()

            if additional_data:
                project_config.update(additional_data)

            config_file = os.path.join(self.projects_dir, project_id, 'project_config.json')
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(project_config, f, ensure_ascii=False, indent=2)

            return True

        except Exception as e:
            self.logger.error(f"更新项目状态失败 {project_id}: {e}")
            return False

    def list_projects(self) -> List[Dict[str, Any]]:
        """列出所有项目"""
        projects = []
        try:
            for project_id in os.listdir(self.projects_dir):
                project_path = os.path.join(self.projects_dir, project_id)
                if os.path.isdir(project_path):
                    project_config = self.get_project(project_id)
                    if project_config:
                        projects.append(project_config)
        except Exception as e:
            self.logger.error(f"列出项目失败: {e}")

        return sorted(projects, key=lambda x: x.get('created_at', 0), reverse=True)


class PipelineWebInterface:
    """Pipeline Web接口 - 将Web请求转换为Pipeline执行"""

    def __init__(self, socketio: SocketIO):
        self.socketio = socketio
        self.project_manager = WebProjectManager()
        self.logger = get_logger(f"{__name__}.interface")

        # 获取依赖注入容器
        self.container = get_container()

    def process_video_generation(self, project_id: str, generation_config: Dict[str, Any]) -> Dict[str, Any]:
        """处理视频生成请求"""
        try:
            # 获取项目配置
            project_config = self.project_manager.get_project(project_id)
            if not project_config:
                raise ConfigurationError(f"项目不存在: {project_id}")

            # 更新项目状态
            self.project_manager.update_project_status(project_id, 'processing')

            # 创建进度适配器
            progress_adapter = WebProgressAdapter(self.socketio, project_id)

            # 准备Pipeline配置
            pipeline_config = self._prepare_pipeline_config(project_config, generation_config)

            # 获取或创建Pipeline实例
            pipeline = self._get_pipeline()

            # 执行Pipeline
            result = pipeline.execute(pipeline_config, progress_adapter)

            # 更新项目状态
            if result['success']:
                self.project_manager.update_project_status(
                    project_id, 'completed',
                    {'output_file': result.get('output_file'), 'completion_time': result.get('total_time')}
                )
            else:
                self.project_manager.update_project_status(
                    project_id, 'failed',
                    {'error': result.get('error')}
                )

            return result

        except Exception as e:
            self.logger.error(f"处理视频生成失败 {project_id}: {e}")
            self.project_manager.update_project_status(project_id, 'failed', {'error': str(e)})

            return {
                'success': False,
                'error': str(e),
                'project_id': project_id
            }

    def _prepare_pipeline_config(self, project_config: Dict, generation_config: Dict) -> Dict[str, Any]:
        """准备Pipeline配置"""
        # 合并项目配置和生成配置
        pipeline_config = {
            'project_id': project_config['id'],
            'project_dir': project_config['project_dir'],
            'name': project_config['name'],
            'domain': project_config.get('domain', 'tech'),
            'config': generation_config
        }

        # 加载默认配置并合并
        try:
            default_config = load_pipeline_config()
            pipeline_config.setdefault('config', {}).update(default_config)
        except Exception as e:
            self.logger.warning(f"加载默认配置失败: {e}")

        return pipeline_config

    def _get_pipeline(self) -> VideoGenerationPipeline:
        """获取Pipeline实例（使用依赖注入）"""
        try:
            # 尝试从容器获取
            if self.container.contains('VideoGenerationPipeline'):
                return self.container.get('VideoGenerationPipeline')

            # 创建标准Pipeline
            from pipeline.base import create_standard_pipeline
            pipeline = create_standard_pipeline()

            # 注册到容器
            self.container.register_instance('VideoGenerationPipeline', pipeline)

            return pipeline

        except Exception as e:
            self.logger.error(f"获取Pipeline实例失败: {e}")
            raise VideoProcessingError(f"Pipeline初始化失败: {e}")

    def get_project_status(self, project_id: str) -> Dict[str, Any]:
        """获取项目状态"""
        project_config = self.project_manager.get_project(project_id)
        if not project_config:
            return {'success': False, 'error': '项目不存在'}

        return {
            'success': True,
            'project_id': project_id,
            'status': project_config.get('status', 'unknown'),
            'config': project_config
        }

    def list_projects(self) -> Dict[str, Any]:
        """列出所有项目"""
        try:
            projects = self.project_manager.list_projects()
            return {
                'success': True,
                'projects': projects,
                'total': len(projects)
            }
        except Exception as e:
            self.logger.error(f"列出项目失败: {e}")
            return {'success': False, 'error': str(e)}

    def create_project(self, project_data: Dict[str, Any]) -> Dict[str, Any]:
        """创建新项目"""
        return self.project_manager.create_project(project_data)


# Web接口工厂函数
def create_web_interface(socketio: SocketIO) -> PipelineWebInterface:
    """创建Web接口实例"""
    return PipelineWebInterface(socketio)


# Flask路由注册函数
def register_pipeline_routes(app: Flask, web_interface: PipelineWebInterface):
    """注册Pipeline相关的Flask路由"""

    @app.route('/api/projects', methods=['GET'])
    def list_projects():
        """列出所有项目"""
        return jsonify(web_interface.list_projects())

    @app.route('/api/projects', methods=['POST'])
    def create_project():
        """创建新项目"""
        try:
            project_data = request.get_json()
            result = web_interface.create_project(project_data)
            return jsonify(result)
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)}), 400

    @app.route('/api/projects/<project_id>', methods=['GET'])
    def get_project_status(project_id):
        """获取项目状态"""
        return jsonify(web_interface.get_project_status(project_id))

    @app.route('/api/projects/<project_id>/generate', methods=['POST'])
    def start_video_generation(project_id):
        """开始视频生成"""
        try:
            generation_config = request.get_json()

            # 异步执行生成任务
            from threading import Thread
            def generate_async():
                web_interface.process_video_generation(project_id, generation_config)

            thread = Thread(target=generate_async)
            thread.daemon = True
            thread.start()

            return jsonify({
                'success': True,
                'message': '视频生成已开始',
                'project_id': project_id
            })

        except Exception as e:
            return jsonify({'success': False, 'error': str(e)}), 400


# SocketIO事件注册函数
def register_socketio_events(socketio: SocketIO, web_interface: PipelineWebInterface):
    """注册SocketIO事件处理器"""

    @socketio.on('join_project')
    def on_join_project(data):
        """客户端加入项目房间"""
        project_id = data.get('project_id')
        if project_id:
            join_room(project_id)
            emit('joined', {'project_id': project_id})

    @socketio.on('leave_project')
    def on_leave_project(data):
        """客户端离开项目房间"""
        project_id = data.get('project_id')
        if project_id:
            leave_room(project_id)
            emit('left', {'project_id': project_id})

    @socketio.on('get_project_status')
    def on_get_project_status(data):
        """获取项目状态"""
        project_id = data.get('project_id')
        if project_id:
            status = web_interface.get_project_status(project_id)
            emit('project_status', status)