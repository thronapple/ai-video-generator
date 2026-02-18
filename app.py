#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
视频生成系统 Web UI 主应用
"""
import glob
import os
import json
import time
import threading
import traceback
import logging
from datetime import datetime
from typing import Dict, List, Any, Optional

# 导入统一日志配置
from logger_config import get_logger
logger = get_logger(__name__)

import psutil
from flask import Flask, render_template, request, jsonify, send_file, session, flash, redirect, url_for
from flask_socketio import SocketIO, emit
import torch
from werkzeug.utils import secure_filename
import uuid
import shutil
from pathlib import Path

# 导入核心模块
from enhanced_domain_adapter import EnhancedDomainAdapter, ContentDomain
from effects_composer import EffectsComposer, SmartComposer
from smart_audio_processor import SmartAudioProcessor
from clip_extractor import IntelligentClipExtractor, ExtractionCriteria
from ai_content_generator import AIContentGenerator
from material_collector import MaterialCollector, SearchCriteria
import asyncio

from intelligent_material_collector import IntelligentMaterialCollector
from video_processor import BatchEffectProcessor, PERFORMANCE_CONFIGS

# 导入热榜相关模块
from trending_topics_collector import TrendingTopicsCollector, trending_collector
from topic_recommendation_engine import TopicRecommendationEngine, recommendation_engine

# 导入Pipeline架构
from pipeline_main import create_video_with_pipeline, validate_project_config
from models import create_project_config_from_dict
from exceptions import VideoProcessingError, ConfigurationError

# 导入Web接口适配器
from web_interface import create_web_interface, register_pipeline_routes, register_socketio_events

# 初始化新组件
intelligent_collector = IntelligentMaterialCollector()
batch_effect_processor = BatchEffectProcessor()


app = Flask(__name__)
app.config['SECRET_KEY'] = 'video_generation_secret_key_2024'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size


projects_db = {}
processing_status = {}
# 新增：任务控制状态
task_control = {}

# 初始化SocketIO
socketio = SocketIO(app, cors_allowed_origins="*")

# 初始化Web接口适配器
web_interface = create_web_interface(socketio)

# 全局组件
domain_adapter = EnhancedDomainAdapter()
effects_composer = EffectsComposer()
smart_composer = SmartComposer(effects_composer)
audio_processor = SmartAudioProcessor()
clip_extractor = IntelligentClipExtractor()
ai_generator = AIContentGenerator()
material_collector = MaterialCollector()


# 确保上传目录存在
for folder in [app.config['UPLOAD_FOLDER'], app.config['OUTPUT_FOLDER']]:
    os.makedirs(folder, exist_ok=True)


class ProjectManager:
    """项目管理器"""

    def __init__(self):
        self.projects_file = 'projects.json'
        self.load_projects()

    def load_projects(self):
        """加载项目数据"""
        global projects_db
        try:
            if os.path.exists(self.projects_file):
                with open(self.projects_file, 'r', encoding='utf-8') as f:
                    projects_db = json.load(f)
        except Exception as e:
            logger.error(f"加载项目数据失败: {e}")
            projects_db = {}

    def save_projects(self):
        """保存项目数据"""
        try:
            with open(self.projects_file, 'w', encoding='utf-8') as f:
                json.dump(projects_db, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"保存项目数据失败: {e}")

    def create_project(self, project_data: Dict) -> str:
        """创建新项目"""
        project_id = str(uuid.uuid4())
        projects_db[project_id] = {
            'id': project_id,
            'name': project_data.get('name', f'项目_{len(projects_db) + 1}'),
            'domain': project_data.get('domain', 'tech'),
            'description': project_data.get('description', ''),
            'created_at': datetime.now().isoformat(),
            'updated_at': datetime.now().isoformat(),
            'status': 'created',
            'files': {
                'script': None,
                'images': [],
                'videos': [],
                'audio': [],
                'bgm': []
            },
            'config': project_data.get('config', {}),
            'outputs': []
        }
        self.save_projects()
        return project_id


project_manager = ProjectManager()


def cleanup_orphaned_tasks():
    """清理孤立的处理任务（服务重启后调用）"""
    try:
        orphaned_count = 0

        for project_id, project in projects_db.items():
            # 检查处于processing状态但没有对应线程的项目
            if project['status'] == 'processing':
                # 检查task_control中是否存在对应的任务
                if project_id not in task_control:
                    logger.warning(f"发现孤立任务: {project_id} ({project['name']})")

                    # 重置为错误状态
                    project['status'] = 'error'
                    project['updated_at'] = datetime.now().isoformat()

                    # 清理处理状态
                    if project_id in processing_status:
                        del processing_status[project_id]

                    orphaned_count += 1

                    logger.info(f"已重置项目 {project_id} 状态为 error")

        if orphaned_count > 0:
            project_manager.save_projects()
            logger.info(f"清理完成，共处理 {orphaned_count} 个孤立任务")
        else:
            logger.info("未发现孤立任务")

    except Exception as e:
        logger.error(f"清理孤立任务时出错: {e}")


def add_final_output_to_project(project_id, file_path, file_type):
    """将最终生成的文件添加到项目输出（不是素材）"""
    try:
        if project_id not in projects_db:
            return False

        project = projects_db[project_id]

        # 确保 outputs 列表存在
        if 'outputs' not in project:
            project['outputs'] = []

        # 检查是否已经存在同类型的输出文件
        existing_output = None
        for i, output in enumerate(project['outputs']):
            if output['type'] == file_type:
                existing_output = i
                break

        # 创建输出文件信息
        output_info = {
            'type': file_type,
            'filename': os.path.basename(file_path),
            'path': file_path,
            'created_at': datetime.now().isoformat(),
            'file_size': os.path.getsize(file_path) if os.path.exists(file_path) else 0,
            'is_final_output': True  # 标记为最终输出
        }

        if existing_output is not None:
            # 替换现有的输出文件
            project['outputs'][existing_output] = output_info
        else:
            # 添加新的输出文件
            project['outputs'].append(output_info)

        project['updated_at'] = datetime.now().isoformat()
        project_manager.save_projects()

        logger.info(f"已添加最终输出文件: {file_path}")
        return True

    except Exception as e:
        logger.error(f"添加输出文件失败: {e}")
        return False


def initialize_app():
    """初始化应用"""
    logger.info("正在初始化应用")

    # 清理孤立的任务
    cleanup_orphaned_tasks()

    logger.info("应用初始化完成")


# 在应用启动时调用
initialize_app()


def get_project_final_outputs(project_id):
    """获取项目的最终输出文件列表"""
    try:
        if project_id not in projects_db:
            return []

        project = projects_db[project_id]

        # 只返回真正的输出文件（不包括素材）
        final_outputs = []
        for output in project.get('outputs', []):
            # 检查文件是否真的存在
            if os.path.exists(output['path']):
                # 添加文件大小信息
                output['file_size'] = os.path.getsize(output['path'])
                final_outputs.append(output)

        return final_outputs

    except Exception as e:
        logger.error(f"获取项目输出文件失败: {e}")
        return []

def run_material_download(task_id, source_name, material_data, project_id=None):
    """运行素材下载任务"""
    try:
        # 更新任务状态
        processing_status[task_id] = {
            'stage': 'downloading',
            'progress': 0,
            'message': '正在下载素材...'
        }

        socketio.emit('material_download_progress', {
            'task_id': task_id,
            'status': processing_status[task_id]
        })

        # 重构MaterialItem对象
        from material_collector import MaterialItem
        material = MaterialItem(**material_data)

        # 运行异步下载
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        downloaded_path = loop.run_until_complete(
            material_collector.download_material(source_name, material)
        )

        loop.close()

        if downloaded_path:
            # 如果指定了项目ID，将素材添加到项目中
            if project_id and project_id in projects_db:
                add_material_to_project(project_id, downloaded_path, material)

            processing_status[task_id] = {
                'stage': 'completed',
                'progress': 100,
                'message': '下载完成',
                'downloaded_path': downloaded_path
            }

            socketio.emit('material_download_complete', {
                'task_id': task_id,
                'downloaded_path': downloaded_path,
                'material': material_data
            })
        else:
            raise Exception('下载失败')

    except Exception as e:
        processing_status[task_id] = {
            'stage': 'error',
            'progress': 0,
            'message': f'下载失败: {str(e)}',
            'error': True
        }

        socketio.emit('material_download_error', {
            'task_id': task_id,
            'error': str(e)
        })


def run_material_search(task_id, keywords, material_types, max_results, domain):
    """运行素材搜索任务"""
    try:
        # 更新任务状态
        processing_status[task_id] = {
            'stage': 'searching',
            'progress': 0,
            'message': '正在搜索素材...'
        }

        # 发送进度更新
        socketio.emit('material_search_progress', {
            'task_id': task_id,
            'status': processing_status[task_id]
        })

        # 运行异步搜索
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        results = loop.run_until_complete(
            material_collector.collect_materials(
                keywords=keywords,
                material_types=material_types,
                max_results=max_results,
                auto_download=False
            )
        )

        loop.close()

        # === 修复：转换MaterialItem对象为可序列化的字典 ===
        serializable_results = {}
        for source, materials in results.items():
            serializable_results[source] = []
            for material in materials:
                # 转换MaterialItem为字典
                material_dict = {
                    'id': material.id,
                    'title': material.title,
                    'description': material.description,
                    'url': material.url,
                    'download_url': material.download_url,
                    'thumbnail_url': material.thumbnail_url,
                    'material_type': material.material_type,
                    'source': material.source,
                    'tags': material.tags,
                    'license_info': material.license_info,
                    'metadata': material.metadata,
                    'quality_score': material.quality_score,
                    'relevance_score': material.relevance_score
                }
                serializable_results[source].append(material_dict)

        # 处理结果
        total_found = sum(len(materials) for materials in serializable_results.values())

        # 更新完成状态
        processing_status[task_id] = {
            'stage': 'completed',
            'progress': 100,
            'message': f'搜索完成，找到 {total_found} 个素材',
            'results': serializable_results,  # 使用序列化后的结果
            'total_found': total_found
        }

        # 发送完成通知
        socketio.emit('material_search_complete', {
            'task_id': task_id,
            'results': serializable_results,  # 使用序列化后的结果
            'total_found': total_found
        })

    except Exception as e:
        logger.error(f"素材搜索任务失败: {e}")
        import traceback
        traceback.print_exc()

        processing_status[task_id] = {
            'stage': 'error',
            'progress': 0,
            'message': f'搜索失败: {str(e)}',
            'error': True
        }

        socketio.emit('material_search_error', {
            'task_id': task_id,
            'error': str(e)
        })


def check_material_already_downloaded(material_item):
    """检查素材是否已经下载过"""
    try:
        # 从material_collector配置中获取下载目录
        from material_collector import MaterialCollector
        collector = MaterialCollector()
        download_dir = collector.download_dir
        
        # 检查是否存在以素材ID命名的文件
        material_type_dir = os.path.join(download_dir, material_item.material_type)
        if not os.path.exists(material_type_dir):
            return None
            
        # 查找已下载的文件
        for filename in os.listdir(material_type_dir):
            if filename.startswith(f"{material_item.source}_{material_item.id}_"):
                file_path = os.path.join(material_type_dir, filename)
                if os.path.exists(file_path):
                    # 检查对应的元数据文件
                    metadata_path = file_path + '.json'
                    if os.path.exists(metadata_path):
                        logger.debug(f"找到已下载的素材: {file_path}")
                        return file_path
                    else:
                        logger.warning(f"找到素材文件但缺少元数据: {file_path}")
                        return file_path
        
        # 也检查uploads目录中是否有相同ID的文件
        uploads_dir = 'uploads'
        if os.path.exists(uploads_dir):
            for filename in os.listdir(uploads_dir):
                if material_item.id in filename:
                    file_path = os.path.join(uploads_dir, filename)
                    if os.path.exists(file_path):
                        logger.debug(f"在uploads目录找到相同ID的素材: {file_path}")
                        return file_path
        
        return None
        
    except Exception as e:
        logger.error(f"检查已下载素材时出错: {e}")
        return None


def add_material_to_project(project_id, file_path, material):
    """将下载的素材添加到项目中（修复版 - 确保不污染输出列表）"""
    try:
        if project_id not in projects_db:
            return False

        project = projects_db[project_id]

        # 确定文件类型（兼容dict和对象）
        if hasattr(material, 'material_type'):
            material_type = material.material_type
        else:
            material_type = material.get('material_type', 'image')
            
        if material_type == 'image':
            file_list_key = 'images'
        elif material_type == 'video':
            file_list_key = 'videos'  # 注意：这是素材视频，不是最终输出视频
        elif material_type == 'audio':
            file_list_key = 'audio'
        else:
            logger.warning(f"未知素材类型: {material_type}")
            return False

        # 创建素材文件信息（兼容dict和对象）
        material_id = material.get('id') if isinstance(material, dict) else getattr(material, 'id', '')
        material_url = material.get('url') if isinstance(material, dict) else getattr(material, 'url', '')
        
        file_info = {
            'filename': os.path.basename(file_path),
            'safe_filename': os.path.basename(file_path),
            'file_path': file_path,
            'upload_time': datetime.now().isoformat(),
            'size': os.path.getsize(file_path) if os.path.exists(file_path) else 0,
            'source': 'material_collector',
            'material_id': material_id,
            'original_url': material_url,
            'is_material': True,  # 明确标记为素材文件
            'available_for_generation': True,  # 默认可用于视频生成
            'material_metadata': {
                'title': material.get('title', '') if isinstance(material, dict) else getattr(material, 'title', ''),
                'description': material.get('description', '') if isinstance(material, dict) else getattr(material, 'description', ''),
                'tags': material.get('tags', []) if isinstance(material, dict) else getattr(material, 'tags', []),
                'license_info': material.get('license_info', '') if isinstance(material, dict) else getattr(material, 'license_info', ''),
                'quality_score': material.get('quality_score', 0) if isinstance(material, dict) else getattr(material, 'quality_score', 0),
                'relevance_score': material.get('relevance_score', 0) if isinstance(material, dict) else getattr(material, 'relevance_score', 0)
            }
        }

        # 确保 files 结构存在
        if 'files' not in project:
            project['files'] = {}

        if file_list_key not in project['files']:
            project['files'][file_list_key] = []

        # 检查是否已存在相同文件
        existing_file = None
        for i, existing in enumerate(project['files'][file_list_key]):
            if existing.get('material_id') == material_id:
                existing_file = i
                break

        if existing_file is not None:
            # 更新现有文件信息
            project['files'][file_list_key][existing_file] = file_info
            logger.info(f"📝 更新素材文件: {file_info['filename']}")
        else:
            # 添加新文件
            project['files'][file_list_key].append(file_info)
            logger.info(f"➕ 添加素材文件: {file_info['filename']}")

        project['updated_at'] = datetime.now().isoformat()

        # 重要：素材文件绝对不要添加到 outputs 中
        # outputs 只用于最终生成的文件

        # 保存项目
        project_manager.save_projects()

        return True

    except Exception as e:
        logger.info(f"添加素材到项目失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def separate_materials_and_outputs(project_id):
    """分离项目中的素材和输出文件（数据修复工具）"""
    try:
        if project_id not in projects_db:
            return False

        project = projects_db[project_id]

        # 获取当前的 outputs
        current_outputs = project.get('outputs', [])

        # 分离真正的输出和错误添加的素材
        real_outputs = []
        misplaced_materials = []

        for output in current_outputs:
            file_path = output.get('path', '')

            # 判断是否为素材文件
            if is_material_file(file_path) or output.get('source') == 'material_collector':
                misplaced_materials.append(output)
                logger.info(f"🔄 发现错误放置的素材: {output.get('filename')}")
            else:
                real_outputs.append(output)

        # 更新 outputs 只包含真正的输出文件
        project['outputs'] = real_outputs

        # 将错误放置的素材移回到 files 中
        for material in misplaced_materials:
            # 根据文件类型确定存放位置
            file_ext = os.path.splitext(material['filename'])[1].lower()
            if file_ext in ['.jpg', '.jpeg', '.png', '.webp', '.bmp']:
                file_type = 'images'
            elif file_ext in ['.mp4', '.avi', '.mkv', '.mov']:
                file_type = 'videos'
            elif file_ext in ['.mp3', '.wav', '.aac', '.m4a']:
                file_type = 'audio'
            else:
                continue

            # 确保 files 结构存在
            if 'files' not in project:
                project['files'] = {}
            if file_type not in project['files']:
                project['files'][file_type] = []

            # 转换为素材文件格式
            material_info = {
                'filename': material['filename'],
                'safe_filename': material['filename'],
                'file_path': material['path'],
                'upload_time': material.get('created_at', datetime.now().isoformat()),
                'size': material.get('file_size', 0),
                'source': 'material_collector',
                'is_material': True,
                'restored_from_outputs': True
            }

            project['files'][file_type].append(material_info)

        project['updated_at'] = datetime.now().isoformat()
        project_manager.save_projects()

        logger.info(f"✅ 项目 {project_id} 文件分离完成:")
        logger.info(f"   真正输出: {len(real_outputs)} 个")
        logger.info(f"   修复素材: {len(misplaced_materials)} 个")

        return True

    except Exception as e:
        logger.info(f"分离素材和输出失败: {e}")
        return False


def run_intelligent_collection(task_id, requirements, project_id):
    """运行智能收集任务"""
    try:
        logger.info(f"🚀 开始智能素材收集任务: {task_id}")
        logger.info(f"📋 项目ID: {project_id}")
        logger.info(f"📄 需求数量: {len(requirements)}")
        
        processing_status[task_id] = {
            'stage': 'collecting',
            'progress': 0,
            'message': '开始智能收集素材...'
        }

        # 逐个处理需求
        all_results = {}
        total_requirements = len(requirements)

        for i, req_data in enumerate(requirements):
            progress = int((i / total_requirements) * 90)
            
            logger.info(f"处理需求 {i + 1}/{total_requirements}")
            logger.debug(f"需求数据: {req_data}")

            processing_status[task_id].update({
                'progress': progress,
                'message': f'收集素材 {i + 1}/{total_requirements}...'
            })

            socketio.emit('collection_progress', {
                'task_id': task_id,
                'status': processing_status[task_id]
            })

            # 搜索素材
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            # 使用概念搜索收集器
            try:
                logger.debug("尝试使用概念搜索收集器")
                from intelligent_material_collector import MaterialRequirement
                
                # 将req_data转换为MaterialRequirement对象
                requirement = MaterialRequirement(
                    content_segment=req_data.get('content_segment', ''),
                    primary_concept=req_data.get('primary_concept', ''),
                    secondary_concepts=req_data.get('secondary_concepts', []),
                    english_concepts=req_data.get('english_concepts', []),
                    keywords=req_data.get('keywords', []),
                    english_keywords=req_data.get('english_keywords', []),
                    material_type=req_data.get('material_type', 'image'),
                    visual_style=req_data.get('visual_style', ''),
                    emotional_tone=req_data.get('emotional_tone', ''),
                    priority=req_data.get('priority', 3),
                    quantity=req_data.get('quantity', 1),
                    specific_requirements=req_data.get('specific_requirements', [])
                )
                
                logger.debug("概念搜索参数:")
                logger.debug(f"主概念: {requirement.primary_concept}")
                logger.debug(f"次要概念: {requirement.secondary_concepts}")
                logger.debug(f"关键词: {requirement.keywords}")
                
                materials = loop.run_until_complete(
                    intelligent_collector.concept_collector.collect_materials_by_concept(requirement)
                )
                
                logger.info(f"概念搜索完成，找到 {len(materials) if materials else 0} 个来源")
                
            except Exception as e:
                logger.warning(f"概念搜索失败，使用基础收集器: {e}")
                # 备用方案：使用基础收集器
                materials = loop.run_until_complete(
                    intelligent_collector.concept_collector.base_collector.collect_materials(
                        keywords=req_data.get('keywords', []),
                        material_types=[req_data.get('material_type', 'image')],
                        max_results=req_data.get('quantity', 1) * 3,
                        auto_download=False
                    )
                )

            loop.close()

            # 转换为可序列化格式
            serializable_materials = {}
            
            if isinstance(materials, dict) and materials:
                for source, material_list in materials.items():
                    serializable_materials[source] = []
                    for material in material_list:
                        try:
                            # 处理不同的素材对象格式
                            if hasattr(material, 'id'):
                                # 标准素材对象
                                serializable_materials[source].append({
                                    'id': getattr(material, 'id', ''),
                                    'title': getattr(material, 'title', ''),
                                    'description': getattr(material, 'description', ''),
                                    'url': getattr(material, 'url', ''),
                                    'download_url': getattr(material, 'download_url', ''),
                                    'thumbnail_url': getattr(material, 'thumbnail_url', ''),
                                    'material_type': getattr(material, 'material_type', 'image'),
                                    'source': getattr(material, 'source', source),
                                    'quality_score': getattr(material, 'quality_score', 0.5),
                                    'relevance_score': getattr(material, 'relevance_score', 0.5),
                                    'tags': getattr(material, 'tags', []),
                                    'license_info': getattr(material, 'license_info', {}),
                                    'metadata': getattr(material, 'metadata', {})
                                })
                            elif isinstance(material, dict):
                                # 字典格式，确保包含分数字段
                                material_with_scores = {
                                    **material,
                                    'quality_score': material.get('quality_score', 0.5),
                                    'relevance_score': material.get('relevance_score', 0.5)
                                }
                                serializable_materials[source].append(material_with_scores)
                            else:
                                logger.info(f"⚠️ 未知的素材格式: {type(material)}")
                        except Exception as e:
                            logger.info(f"❌ 素材序列化失败: {e}")
                            continue
                
                # 按综合分数排序每个来源的素材
                if serializable_materials[source]:
                    serializable_materials[source].sort(
                        key=lambda x: (x.get('relevance_score', 0.5) * 0.4 + 
                                     x.get('quality_score', 0.5) * 0.2 + 
                                     x.get('clip_score', 0.5) * 0.4), 
                        reverse=True
                    )
                    logger.debug(f"已排序 {source} 来源的 {len(serializable_materials[source])} 个素材")
            else:
                logger.info(f"⚠️ 收集到的素材格式异常: {type(materials)}")
                serializable_materials = {}

            all_results[f'requirement_{i}'] = {
                'requirement': req_data,
                'materials': serializable_materials
            }

        # 保存收集结果到新的缓存系统
        cache_dir = f"cache/{project_id}"
        os.makedirs(cache_dir, exist_ok=True)
        
        new_cache_file = f"{cache_dir}/collection_results.json"
        with open(new_cache_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
            
        # 为了向后兼容，也保存到旧的缓存系统
        old_cache_file = f'cache/collected_{project_id}.json'
        with open(old_cache_file, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
            
        logger.info(f"收集结果已保存到新缓存系统: {new_cache_file}")
        logger.info(f"收集结果已保存到旧缓存系统(兼容): {old_cache_file}")

        processing_status[task_id] = {
            'stage': 'completed',
            'progress': 100,
            'message': '素材收集完成',
            'results': all_results
        }

        socketio.emit('collection_complete', {
            'task_id': task_id,
            'results': all_results,
            'project_id': project_id
        })

    except Exception as e:
        processing_status[task_id] = {
            'stage': 'error',
            'progress': 0,
            'message': f'收集失败: {str(e)}',
            'error': True
        }

        socketio.emit('collection_error', {
            'task_id': task_id,
            'error': str(e)
        })


def run_single_requirement_research(task_id, requirement_id, requirement, project_id, search_mode='append'):
    """运行单个需求的重新搜索任务"""
    try:
        logger.info(f"🔍 开始单个需求重新搜索: {task_id}")
        logger.info(f"📋 项目ID: {project_id}")
        logger.info(f"📄 需求ID: {requirement_id}")
        logger.info(f"📄 需求概念: {requirement.get('primary_concept', '未定义')}")
        
        processing_status[task_id] = {
            'stage': 'researching',
            'progress': 0,
            'message': f'正在为"{requirement.get("primary_concept", "需求")}"重新搜索素材...'
        }

        # 搜索素材
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        # 使用概念搜索收集器
        try:
            logger.debug("使用概念搜索收集器进行单个需求搜索")
            from intelligent_material_collector import MaterialRequirement
            
            # 将requirement转换为MaterialRequirement对象
            material_requirement = MaterialRequirement(
                content_segment=requirement.get('content_segment', ''),
                primary_concept=requirement.get('primary_concept', ''),
                secondary_concepts=requirement.get('secondary_concepts', []),
                english_concepts=requirement.get('english_concepts', []),
                keywords=requirement.get('keywords', []),
                english_keywords=requirement.get('english_keywords', []),
                material_type=requirement.get('material_type', 'image'),
                visual_style=requirement.get('visual_style', ''),
                emotional_tone=requirement.get('emotional_tone', ''),
                priority=requirement.get('priority', 3),
                quantity=requirement.get('quantity', 3),  # 重新搜索时获取更多素材
                specific_requirements=requirement.get('specific_requirements', [])
            )
            
            logger.debug("单个需求搜索参数:")
            logger.debug(f"主概念: {material_requirement.primary_concept}")
            logger.debug(f"关键词: {material_requirement.keywords}")
            
            materials = loop.run_until_complete(
                intelligent_collector.concept_collector.collect_materials_by_concept(material_requirement)
            )
            
            logger.info(f"单个需求搜索完成，找到 {len(materials) if materials else 0} 个来源")
            
        except Exception as e:
            logger.warning(f"概念搜索失败，使用基础收集器: {e}")
            # 备用方案：使用基础收集器
            materials = loop.run_until_complete(
                intelligent_collector.concept_collector.base_collector.collect_materials(
                    keywords=requirement.get('keywords', []),
                    material_types=[requirement.get('material_type', 'image')],
                    max_results=requirement.get('quantity', 3) * 3,
                    auto_download=False
                )
            )

        loop.close()

        # 转换为可序列化格式并排序
        serializable_materials = {}
        
        if isinstance(materials, dict) and materials:
            for source, material_list in materials.items():
                serializable_materials[source] = []
                for material in material_list:
                    try:
                        # 处理不同的素材对象格式
                        if hasattr(material, 'id'):
                            # 标准素材对象
                            material_dict = {
                                'id': getattr(material, 'id', ''),
                                'title': getattr(material, 'title', ''),
                                'description': getattr(material, 'description', ''),
                                'url': getattr(material, 'url', ''),
                                'download_url': getattr(material, 'download_url', ''),
                                'thumbnail_url': getattr(material, 'thumbnail_url', ''),
                                'source': source,
                                'type': getattr(material, 'type', 'image'),
                                'tags': getattr(material, 'tags', []),
                                'resolution': getattr(material, 'resolution', {}),
                                'file_size': getattr(material, 'file_size', 0),
                                'created_at': getattr(material, 'created_at', ''),
                                'author': getattr(material, 'author', ''),
                                'license': getattr(material, 'license', ''),
                                'downloads': getattr(material, 'downloads', 0),
                                'quality_score': getattr(material, 'quality_score', 0.75),
                                'relevance_score': getattr(material, 'relevance_score', 0.8)
                            }
                            serializable_materials[source].append(material_dict)
                        elif isinstance(material, dict):
                            # 字典格式的素材数据，确保包含分数字段
                            material_with_scores = {
                                **material,
                                'quality_score': material.get('quality_score', 0.75),
                                'relevance_score': material.get('relevance_score', 0.8)
                            }
                            serializable_materials[source].append(material_with_scores)
                    except Exception as e:
                        logger.warning(f"处理素材对象失败: {e}")
                        continue
                
                # 按综合分数排序每个来源的素材
                if serializable_materials[source]:
                    serializable_materials[source].sort(
                        key=lambda x: (x.get('relevance_score', 0.5) * 0.4 + 
                                     x.get('quality_score', 0.5) * 0.2 + 
                                     x.get('clip_score', 0.5) * 0.4), 
                        reverse=True
                    )
                    logger.debug(f"已排序 {source} 来源的 {len(serializable_materials[source])} 个素材")

        # 保存搜索结果到项目缓存
        cache_dir = f"cache/{project_id}"
        os.makedirs(cache_dir, exist_ok=True)
        
        # 更新收集结果缓存中的该需求数据
        try:
            collection_cache_file = f"{cache_dir}/collection_results.json"
            collection_results = {}
            
            if os.path.exists(collection_cache_file):
                with open(collection_cache_file, 'r', encoding='utf-8') as f:
                    collection_results = json.load(f)
            
            # 根据搜索模式处理素材数据
            if search_mode == 'replace' or requirement_id not in collection_results:
                # 替换模式或新需求，直接保存
                collection_results[requirement_id] = {
                    'requirement': requirement,
                    'materials': serializable_materials
                }
                if search_mode == 'replace':
                    logger.info(f"替换模式: 使用新素材 {count_materials(serializable_materials)} 个")
                else:
                    logger.info(f"新需求素材: {count_materials(serializable_materials)} 个")
            else:
                # 补充模式，合并素材
                existing_materials = collection_results[requirement_id].get('materials', {})
                merged_materials = merge_materials(existing_materials, serializable_materials)
                
                collection_results[requirement_id] = {
                    'requirement': requirement,
                    'materials': merged_materials
                }
                logger.info(f"补充模式: 原有 {count_materials(existing_materials)} 个，新增 {count_materials(serializable_materials)} 个，合并后 {count_materials(merged_materials)} 个")
            
            # 保存更新后的结果
            with open(collection_cache_file, 'w', encoding='utf-8') as f:
                json.dump(collection_results, f, ensure_ascii=False, indent=2)
            
            logger.info(f"单个需求搜索结果已保存到缓存")
            
        except Exception as e:
            logger.warning(f"保存单个需求搜索结果到缓存失败: {e}")

        processing_status[task_id] = {
            'stage': 'completed',
            'progress': 100,
            'message': f'"{requirement.get("primary_concept", "需求")}"重新搜索完成'
        }

        # 发送搜索完成事件
        socketio.emit('single_requirement_complete', {
            'task_id': task_id,
            'requirement_id': requirement_id,
            'materials': serializable_materials,
            'concept_name': requirement.get('primary_concept', '需求'),
            'project_id': project_id
        })

    except Exception as e:
        logger.error(f"单个需求重新搜索失败: {e}")
        processing_status[task_id] = {
            'stage': 'error',
            'progress': 0,
            'message': f'重新搜索失败: {str(e)}',
            'error': True
        }

        socketio.emit('single_requirement_error', {
            'task_id': task_id,
            'requirement_id': requirement_id,
            'error': str(e),
            'concept_name': requirement.get('primary_concept', '需求')
        })


def merge_materials(existing_materials: dict, new_materials: dict) -> dict:
    """
    合并新旧素材，去重并保持排序
    
    Args:
        existing_materials: 现有素材 {source: [materials]}
        new_materials: 新搜索的素材 {source: [materials]}
    
    Returns:
        合并后的素材字典
    """
    merged = {}
    
    # 获取所有来源
    all_sources = set(existing_materials.keys()) | set(new_materials.keys())
    
    for source in all_sources:
        existing_list = existing_materials.get(source, [])
        new_list = new_materials.get(source, [])
        
        # 创建素材ID到素材的映射，用于去重
        material_map = {}
        
        # 先添加现有素材
        for material in existing_list:
            material_id = material.get('id')
            if material_id:
                material_map[material_id] = material
        
        # 添加新素材，如果ID相同则替换（新的可能有更好的评分）
        for material in new_list:
            material_id = material.get('id')
            if material_id:
                if material_id in material_map:
                    # 比较评分，保留更高分的
                    existing_score = get_material_combined_score(material_map[material_id])
                    new_score = get_material_combined_score(material)
                    
                    if new_score > existing_score:
                        material_map[material_id] = material
                        logger.debug(f"替换素材 {material_id}: {existing_score:.2f} -> {new_score:.2f}")
                    else:
                        logger.debug(f"保留原素材 {material_id}: {existing_score:.2f} >= {new_score:.2f}")
                else:
                    material_map[material_id] = material
                    logger.debug(f"新增素材 {material_id}: {get_material_combined_score(material):.2f}")
        
        # 转换回列表并排序
        merged_list = list(material_map.values())
        merged_list.sort(
            key=lambda x: get_material_combined_score(x),
            reverse=True
        )
        
        merged[source] = merged_list
        
        logger.debug(f"来源 {source}: 原有 {len(existing_list)} + 新增 {len(new_list)} = 合并后 {len(merged_list)}")
    
    return merged


def get_material_combined_score(material: dict) -> float:
    """计算素材的综合评分"""
    relevance_score = material.get('relevance_score', 0.5)
    quality_score = material.get('quality_score', 0.5)
    clip_score = material.get('clip_score', 0.5)
    
    return relevance_score * 0.4 + quality_score * 0.2 + clip_score * 0.4


def count_materials(materials: dict) -> int:
    """统计素材总数"""
    return sum(len(material_list) for material_list in materials.values())


def determine_material_source(material_obj):
    """根据素材ID或URL确定来源"""
    material_id = material_obj.get('id', '')
    
    if 'pixabay' in material_id or 'pixabay' in material_obj.get('url', ''):
        return 'pixabay'
    elif 'unsplash' in material_id or 'unsplash' in material_obj.get('url', ''):
        return 'unsplash'
    elif 'freesound' in material_id or 'freesound' in material_obj.get('url', ''):
        return 'freesound'
    else:
        # 默认返回 pixabay（最常用的源）
        return 'pixabay'


def run_material_download_batch(task_id, selections, project_id):
    """批量下载选中的素材"""
    try:
        processing_status[task_id] = {
            'stage': 'downloading',
            'progress': 0,
            'message': '开始批量下载素材...'
        }

        # 获取缓存的收集结果，优先使用新缓存系统
        new_cache_file = f'cache/{project_id}/collection_results.json'
        old_cache_file = f'cache/collected_{project_id}.json'
        
        collection_results = None
        
        if os.path.exists(new_cache_file):
            logger.info(f"从新缓存系统读取收集结果: {new_cache_file}")
            with open(new_cache_file, 'r', encoding='utf-8') as f:
                collection_results = json.load(f)
        elif os.path.exists(old_cache_file):
            logger.info(f"从旧缓存系统读取收集结果: {old_cache_file}")
            with open(old_cache_file, 'r', encoding='utf-8') as f:
                collection_results = json.load(f)
        else:
            raise Exception('未找到收集结果缓存，请先完成素材收集')

        total_materials = sum(len(materials) for materials in selections.values())
        downloaded_count = 0

        # 初始化素材收集器
        from material_collector import MaterialCollector
        collector = MaterialCollector()
        
        # 检查和创建下载目录
        download_dir = collector.download_dir
        logger.debug(f"下载目录: {download_dir}")
        try:
            os.makedirs(download_dir, exist_ok=True)
            os.makedirs(os.path.join(download_dir, 'image'), exist_ok=True)
            os.makedirs(os.path.join(download_dir, 'video'), exist_ok=True)
            os.makedirs(os.path.join(download_dir, 'audio'), exist_ok=True)
            logger.debug("下载目录已准备好")
        except Exception as e:
            logger.error(f"创建下载目录失败: {e}")
            
        # 检查数据源是否可用
        logger.debug(f"可用数据源: {list(collector.sources.keys())}")
        for source_name, source in collector.sources.items():
            logger.debug(f"  - {source_name}: {type(source).__name__}")

        # 逐个下载素材
        for req_id, material_ids in selections.items():
            if req_id not in collection_results:
                logger.warning(f"需求 {req_id} 不在收集结果中")
                continue

            req_materials = collection_results[req_id]['materials']
            
            for material_id in material_ids:
                try:
                    # 查找对应的素材对象
                    material_obj = None
                    for source, materials in req_materials.items():
                        for material in materials:
                            if material['id'] == material_id:
                                material_obj = material
                                break
                        if material_obj:
                            break

                    if not material_obj:
                        logger.warning(f"未找到素材 {material_id}")
                        continue

                    # 更新进度
                    processing_status[task_id].update({
                        'progress': int((downloaded_count / total_materials) * 90),  # 90% 为下载完成
                        'message': f'正在下载: {material_obj["title"][:30]}...'
                    })

                    socketio.emit('download_progress', {
                        'task_id': task_id,
                        'status': processing_status[task_id]
                    })

                    # 执行下载 - 需要确定素材来源
                    source_name = determine_material_source(material_obj)
                    logger.info(f"素材 {material_id} 的来源: {source_name}")
                    logger.info(f"素材对象数据: {material_obj}")
                    
                    # 创建MaterialItem对象 - 兼容旧缓存数据
                    from material_collector import MaterialItem
                    
                    # 兼容处理：为旧缓存数据重新构建下载URL
                    url = material_obj.get('url', '')
                    download_url = material_obj.get('download_url', '')
                    
                    # 如果缺少下载URL，根据来源和ID重新构建
                    if not download_url and not url:
                        if source_name == 'pixabay':
                            # 从thumbnail_url重建高质量下载URL
                            thumbnail_url = material_obj.get('thumbnail_url', '')
                            if thumbnail_url:
                                # 从 https://cdn.pixabay.com/photo/2014/08/16/18/17/book-419589_150.jpg
                                # 转换为 https://cdn.pixabay.com/photo/2014/08/16/18/17/book-419589_1280.jpg
                                # 或者 webformatURL 版本
                                url = thumbnail_url.replace('_150.jpg', '_1280.jpg')
                                download_url = url
                                logger.info(f"为Pixabay素材重建下载URL: {download_url}")
                                
                                # 如果1280版本不存在，尝试640版本
                                if not url:
                                    url = thumbnail_url.replace('_150.jpg', '_640.jpg')
                                    download_url = url
                        elif source_name == 'unsplash':
                            # 从thumbnail_url重新构建下载URL
                            thumbnail_url = material_obj.get('thumbnail_url', '')
                            if thumbnail_url:
                                # 从thumbnail URL构建原图URL
                                url = thumbnail_url.replace('w=200', 'w=1920').replace('&q=80', '&q=95')
                                download_url = url
                                logger.info(f"为Unsplash素材重建下载URL: {download_url}")
                    
                    material_item = MaterialItem(
                        id=material_obj['id'],
                        title=material_obj['title'],
                        description=material_obj.get('description', ''),
                        url=url,
                        download_url=download_url,
                        thumbnail_url=material_obj.get('thumbnail_url', ''),
                        material_type=material_obj.get('material_type', 'image'),
                        tags=material_obj.get('tags', []),
                        license_info=material_obj.get('license_info', {}),
                        metadata=material_obj.get('metadata', {}),
                        source=source_name,
                        quality_score=material_obj.get('quality_score', 0.0),
                        relevance_score=material_obj.get('relevance_score', 0.0)
                    )
                    
                    logger.info(f"创建的MaterialItem: download_url={material_item.download_url}, source={material_item.source}")
                    
                    # 检查是否已经下载过
                    existing_path = check_material_already_downloaded(material_item)
                    if existing_path:
                        logger.info(f"⏭️ 素材已存在，跳过下载: {existing_path}")
                        
                        # 添加到项目（如果还没有添加的话）
                        add_material_to_project(project_id, existing_path, material_item)
                        downloaded_count += 1
                        continue
                    
                    # 执行异步下载
                    loop = asyncio.new_event_loop()
                    asyncio.set_event_loop(loop)
                    
                    try:
                        logger.info(f"开始下载素材 {material_id}...")
                        downloaded_path = loop.run_until_complete(
                            collector.download_material(source_name, material_item)
                        )
                        logger.info(f"下载结果: {downloaded_path}")
                        
                        # 如果Pixabay下载失败，尝试其他分辨率
                        if not downloaded_path and source_name == 'pixabay':
                            logger.info(f"尝试备用下载URL...")
                            thumbnail_url = material_obj.get('thumbnail_url', '')
                            backup_urls = [
                                thumbnail_url.replace('_150.jpg', '_640.jpg'),
                                thumbnail_url.replace('_150.jpg', '_960.jpg'),
                                thumbnail_url.replace('_150.jpg', '.jpg'),  # 原始尺寸
                                thumbnail_url  # 最后尝试缩略图
                            ]
                            
                            for backup_url in backup_urls:
                                if backup_url and backup_url != material_item.download_url:
                                    logger.info(f"尝试备用URL: {backup_url}")
                                    material_item.download_url = backup_url
                                    material_item.url = backup_url
                                    
                                    downloaded_path = loop.run_until_complete(
                                        collector.download_material(source_name, material_item)
                                    )
                                    
                                    if downloaded_path:
                                        logger.info(f"✅ 备用URL下载成功: {backup_url}")
                                        break
                                    else:
                                        logger.info(f"❌ 备用URL下载失败: {backup_url}")
                        
                    except Exception as e:
                        logger.info(f"下载异常: {e}")
                        downloaded_path = None
                    finally:
                        loop.close()
                    
                    if downloaded_path:
                        # 添加到项目
                        add_material_to_project(project_id, downloaded_path, material_obj)
                        downloaded_count += 1
                        logger.info(f"✅ 素材下载成功: {downloaded_path}")
                    else:
                        logger.info(f"❌ 素材下载失败: {material_id}")

                    # 更新进度
                    progress = int((downloaded_count / total_materials) * 90)
                    processing_status[task_id].update({
                        'progress': progress,
                        'message': f'已下载 {downloaded_count}/{total_materials} 个素材'
                    })

                    socketio.emit('download_progress', {
                        'task_id': task_id,
                        'status': processing_status[task_id]
                    })

                except Exception as e:
                    logger.info(f"下载素材 {material_id} 失败: {e}")
                    continue

        # 保存项目
        project_manager.save_projects()

        # 完成进度
        processing_status[task_id] = {
            'stage': 'completed',
            'progress': 100,
            'message': f'批量下载完成，成功下载 {downloaded_count} 个素材'
        }

        socketio.emit('download_complete', {
            'task_id': task_id,
            'downloaded_count': downloaded_count,
            'project_id': project_id
        })

    except Exception as e:
        processing_status[task_id] = {
            'stage': 'error',
            'progress': 0,
            'message': f'下载失败: {str(e)}',
            'error': True
        }

        socketio.emit('download_error', {
            'task_id': task_id,
            'error': str(e)
        })


def get_project_materials(project_id, material_type=None):
    """获取项目的素材文件列表"""
    try:
        if project_id not in projects_db:
            return []

        project = projects_db[project_id]
        materials = []

        files = project.get('files', {})

        if material_type:
            # 获取特定类型的素材
            type_key = material_type + 's' if not material_type.endswith('s') else material_type
            material_list = files.get(type_key, [])

            for file_info in material_list:
                if file_info.get('is_material', False):
                    materials.append(file_info)
        else:
            # 获取所有素材
            for type_key in ['images', 'videos', 'audio']:
                material_list = files.get(type_key, [])
                for file_info in material_list:
                    if file_info.get('is_material', False):
                        materials.append(file_info)

        return materials

    except Exception as e:
        logger.info(f"获取项目素材失败: {e}")
        return []


def generate_material_keywords(text_content, domain):
    """基于文本内容和领域生成关键词建议"""
    try:
        # 加载配置中的领域映射
        config = material_collector.config
        domain_config = config.get('domain_mapping', {}).get(domain, {})

        # 基础关键词
        base_keywords = domain_config.get('keywords', [])

        # 从文本中提取关键词（简单实现）
        import re
        text_keywords = []

        # 提取中文词汇
        chinese_words = re.findall(r'[\u4e00-\u9fff]{2,}', text_content)
        text_keywords.extend(chinese_words[:10])  # 最多10个

        # 提取英文词汇
        english_words = re.findall(r'\b[a-zA-Z]{3,}\b', text_content)
        text_keywords.extend(english_words[:10])

        # 合并和去重
        all_keywords = list(set(base_keywords + text_keywords))

        # 分类建议
        suggestions = {
            'primary_keywords': all_keywords[:5],
            'secondary_keywords': all_keywords[5:10],
            'domain_specific': base_keywords,
            'content_extracted': text_keywords[:5],
            'suggested_combinations': [
                {'keywords': all_keywords[:3], 'description': '主要主题'},
                {'keywords': base_keywords[:2] + text_keywords[:2], 'description': '领域+内容'},
                {'keywords': [domain] + text_keywords[:2], 'description': '通用搜索'}
            ]
        }

        return suggestions

    except Exception as e:
        logger.info(f"生成关键词建议失败: {e}")
        return {
            'primary_keywords': [domain],
            'secondary_keywords': [],
            'domain_specific': [],
            'content_extracted': [],
            'suggested_combinations': []
        }

def process_video_generation(project_id: str, config: Dict):
    """处理视频生成（集成真实逻辑）"""
    try:
        project = projects_db[project_id]

        # 初始化进度状态
        processing_status[project_id] = {
            'stage': 'preparing',
            'progress': 0,
            'message': '准备生成环境...',
            'start_time': time.time()
        }

        # 发送初始进度更新
        socketio.emit('progress_update', {
            'project_id': project_id,
            'status': processing_status[project_id]
        })

        # === 添加取消检查函数 ===
        def check_cancellation():
            """检查是否需要取消任务"""
            if project_id in task_control and task_control[project_id]['should_cancel']:
                raise TaskCancelledException(f"任务 {project_id} 已被用户取消")

        # === 步骤1：准备项目环境 ===
        check_cancellation()  # 添加取消检查

        project_result = prepare_project_for_generation(project_id, project, config)
        if not project_result['success']:
            raise Exception(project_result['error'])

        project_config = project_result['project_config']

        # === 步骤2：定义进度回调函数 ===
        def progress_callback(stage: str, progress: int, message: str):
            """进度回调函数，用于更新WebUI进度"""
            # 检查取消状态
            check_cancellation()

            processing_status[project_id].update({
                'stage': stage,
                'progress': progress,
                'message': message
            })

            # 发送实时进度更新
            socketio.emit('progress_update', {
                'project_id': project_id,
                'status': processing_status[project_id]
            })

            logger.info(f"[{project_id}] {stage}: {progress}% - {message}")

        # === 步骤3：调用核心视频生成逻辑 ===
        check_cancellation()  # 添加取消检查

        # 导入重构后的主函数
        from main import generate_video_from_project

        progress_callback('starting_generation', 5, '开始视频生成流程...')

        # 调用核心生成函数
        generation_result = generate_video_from_project(project_config, progress_callback)

        if not generation_result['success']:
            raise Exception(generation_result['error'])

        # === 步骤4：处理生成结果 ===
        video_file = generation_result['video_file']
        audio_file = generation_result.get('audio_file')
        subtitle_file = generation_result.get('subtitle_file')

        # 更新项目状态
        project['status'] = 'completed'
        project['updated_at'] = datetime.now().isoformat()

        # 添加输出文件信息
        outputs = []
        # 只添加真正的最终输出文件
        if video_file and os.path.exists(video_file):
            # 验证这是最终视频文件，不是素材
            if is_final_video_output(video_file, project_config):
                add_final_output_to_project(project_id, video_file, 'video')
                outputs.append({
                    'type': 'video',
                    'filename': os.path.basename(video_file),
                    'path': video_file,
                    'created_at': datetime.now().isoformat(),
                    'file_size': os.path.getsize(video_file),
                    'is_final_output': True
                })
                logger.info(f"✅ 最终视频已添加到输出: {video_file}")

        # 添加音频文件（如果是最终处理的）
        if audio_file and os.path.exists(audio_file) and audio_file != video_file:
            # 只有当音频是经过处理的最终版本时才添加
            if is_processed_audio_file(audio_file, project_config):
                add_final_output_to_project(project_id, audio_file, 'audio')
                outputs.append({
                    'type': 'audio',
                    'filename': os.path.basename(audio_file),
                    'path': audio_file,
                    'created_at': datetime.now().isoformat(),
                    'file_size': os.path.getsize(audio_file),
                    'is_final_output': True
                })

        # 添加字幕文件
        if subtitle_file and os.path.exists(subtitle_file):
            add_final_output_to_project(project_id, subtitle_file, 'subtitle')
            outputs.append({
                'type': 'subtitle',
                'filename': os.path.basename(subtitle_file),
                'path': subtitle_file,
                'created_at': datetime.now().isoformat(),
                'file_size': os.path.getsize(subtitle_file),
                'is_final_output': True
            })

        # 清理：移除可能错误添加的素材文件
        clean_project_outputs(project_id)

        # 保存项目（outputs 已经在 add_final_output_to_project 中处理）
        project_manager.save_projects()

        # 最终进度更新
        processing_status[project_id].update({
            'stage': 'completed',
            'progress': 100,
            'message': '视频生成完成！',
            'outputs': outputs
        })

        # 发送完成通知
        socketio.emit('generation_complete', {
            'project_id': project_id,
            'message': '视频生成完成！',
            'outputs': outputs,
            'video_file': os.path.basename(video_file) if video_file else None
        })

        logger.info(f"✅ 项目 {project_id} 视频生成成功: {video_file}")
        logger.info(f"📁 输出文件数量: {len(outputs)}")

    except TaskCancelledException as e:
        # 处理任务取消
        logger.info(f"任务 {project_id} 被取消: {str(e)}")

        processing_status[project_id] = {
            'stage': 'cancelled',
            'progress': 0,
            'message': '任务已被取消',
            'cancelled': True
        }

        project = projects_db.get(project_id)
        if project:
            project['status'] = 'cancelled'
            project['updated_at'] = datetime.now().isoformat()
            project_manager.save_projects()

        socketio.emit('generation_cancelled', {
            'project_id': project_id,
            'message': '任务已被取消'
        })

    except Exception as e:
        # 错误处理
        error_message = str(e)
        logger.info(f"项目 {project_id} 生成失败: {error_message}")
        traceback.print_exc()

        processing_status[project_id] = {
            'stage': 'error',
            'progress': 0,
            'message': f'生成失败: {error_message}',
            'error': True,
            'error_details': error_message
        }

        project = projects_db.get(project_id)
        if project:
            project['status'] = 'error'
            project['updated_at'] = datetime.now().isoformat()
            project_manager.save_projects()

        socketio.emit('generation_error', {
            'project_id': project_id,
            'error': error_message
        })

    finally:
        # 清理任务控制状态
        if project_id in task_control:
            del task_control[project_id]


def is_final_video_output(video_file, project_config):
    """判断是否为最终视频输出文件"""
    try:
        output_folder = project_config.get('output_folder', 'output')

        # 检查文件是否在输出目录中
        if not video_file.startswith(output_folder):
            return False

        # 检查文件名是否包含时间戳（最终输出的特征）
        filename = os.path.basename(video_file)
        if not any(char.isdigit() for char in filename):
            return False

        # 检查文件大小（最终视频应该有合理的大小）
        if os.path.getsize(video_file) < 1024 * 1024:  # 小于1MB可能是错误文件
            return False

        return True

    except Exception as e:
        logger.info(f"判断最终视频文件失败: {e}")
        return False


def is_processed_audio_file(audio_file, project_config):
    """判断是否为处理后的音频文件"""
    try:
        # 检查文件名是否包含处理标记
        filename = os.path.basename(audio_file)
        processed_markers = ['mixed', 'processed', 'final', 'tts']

        return any(marker in filename.lower() for marker in processed_markers)

    except Exception as e:
        logger.info(f"判断处理音频文件失败: {e}")
        return False


def clean_project_outputs(project_id):
    """清理项目输出中的错误文件"""
    try:
        if project_id not in projects_db:
            return

        project = projects_db[project_id]
        outputs = project.get('outputs', [])

        cleaned_outputs = []

        for output in outputs:
            file_path = output.get('path', '')

            # 跳过不存在的文件
            if not os.path.exists(file_path):
                logger.info(f"🗑️ 移除不存在的输出文件: {output['filename']}")
                continue

            # 跳过素材文件（通过路径判断）
            if is_material_file(file_path):
                logger.info(f"🗑️ 移除素材文件: {output['filename']}")
                continue

            # 保留真正的输出文件
            cleaned_outputs.append(output)

        project['outputs'] = cleaned_outputs
        logger.info(f"🧹 清理完成，保留 {len(cleaned_outputs)} 个有效输出文件")

    except Exception as e:
        logger.info(f"清理项目输出失败: {e}")


def is_material_file(file_path):
    """判断是否为素材文件"""
    try:
        # 检查文件路径是否包含素材目录标识
        material_indicators = [
            'materials', 'downloaded', 'uploads',
            'collected', 'pixabay', 'unsplash'
        ]

        file_path_lower = file_path.lower()
        return any(indicator in file_path_lower for indicator in material_indicators)

    except Exception as e:
        return False

def prepare_project_for_generation(project_id: str, project: Dict, config: Dict) -> Dict:
    """
    为视频生成准备项目环境

    参数:
        project_id: 项目ID
        project: 项目数据
        config: 生成配置

    返回:
        包含project_config的字典
    """
    try:
        # === 步骤1：创建项目工作目录 ===
        project_work_dir = os.path.join('projects', project_id)

        # 创建必要的子目录
        subdirs = {
            'images': 'images',
            'audio': 'audio',
            'text': 'text',
            'subtitles': 'subtitles',
            'output': 'output'
        }

        project_paths = {'project_dir': project_work_dir}

        for key, dirname in subdirs.items():
            dir_path = os.path.join(project_work_dir, dirname)
            os.makedirs(dir_path, exist_ok=True)
            project_paths[f'{key}_folder'] = dir_path

        # === 步骤2：复制上传的文件到项目目录 ===

        # 🔧 增强脚本文件复制逻辑，带变化检测
        if project['files']['script']:
            script_info = project['files']['script']
            source_path = script_info['file_path']
            dest_path = os.path.join(project_paths['text_folder'], 'script.txt')

            if os.path.exists(source_path):
                # 检查脚本内容是否发生变化
                script_changed = False
                if os.path.exists(dest_path):
                    import hashlib
                    try:
                        # 计算源文件和目标文件的哈希
                        with open(source_path, 'r', encoding='utf-8') as f:
                            source_hash = hashlib.md5(f.read().encode('utf-8')).hexdigest()
                        with open(dest_path, 'r', encoding='utf-8') as f:
                            dest_hash = hashlib.md5(f.read().encode('utf-8')).hexdigest()
                        
                        if source_hash != dest_hash:
                            script_changed = True
                            logger.info(f"🔍 [脚本复制] 检测到脚本内容变化:")
                            logger.info(f"  源文件哈希: {source_hash[:8]}...")
                            logger.info(f"  目标文件哈希: {dest_hash[:8]}...")
                        else:
                            logger.info(f"🔍 [脚本复制] 脚本内容未变化 (哈希: {source_hash[:8]}...)")
                    except Exception as e:
                        logger.info(f"⚠️ [脚本复制] 哈希比较失败: {e}")
                        script_changed = True  # 出错时默认认为有变化
                else:
                    script_changed = True  # 目标文件不存在，认为是新文件
                
                # 复制文件
                shutil.copy2(source_path, dest_path)
                logger.info(f"复制脚本文件: {source_path} -> {dest_path}")
                
                # 🔧 如果脚本发生变化，删除旧的映射文件以触发重新生成
                if script_changed:
                    mapping_file = os.path.join(project_paths['text_folder'], 'script_mapping.json')
                    if os.path.exists(mapping_file):
                        try:
                            os.remove(mapping_file)
                            logger.info(f"🔍 [脚本复制] 脚本内容已变化，删除旧映射文件: {mapping_file}")
                        except Exception as e:
                            logger.info(f"⚠️ [脚本复制] 删除旧映射文件失败: {e}")
                    else:
                        logger.info(f"🔍 [脚本复制] 脚本内容已变化，将在视频生成时创建新映射文件")
                else:
                    logger.info(f"🔍 [脚本复制] 脚本内容未变化，保持现有映射文件")
            else:
                return {'success': False, 'error': f'脚本文件不存在: {source_path}'}
        else:
            return {'success': False, 'error': '缺少脚本文件'}

        # 复制图片文件
        if not project['files']['images']:
            return {'success': False, 'error': '缺少图片文件'}

        # 🔧 修复图片缓存同步问题：清理旧的图片文件
        images_folder = project_paths['images_folder']
        if os.path.exists(images_folder):
            logger.info(f"🧹 [缓存清理] 清理旧图片缓存: {images_folder}")
            # 删除所有旧的图片文件
            for old_file in glob.glob(os.path.join(images_folder, 'image_*')):
                try:
                    os.remove(old_file)
                    logger.info(f"🗑️ [缓存清理] 删除旧文件: {os.path.basename(old_file)}")
                except Exception as e:
                    logger.info(f"⚠️ [缓存清理] 删除失败: {old_file} - {e}")

        logger.info(f"📋 [图片复制] 当前项目有 {len(project['files']['images'])} 张图片")
        
        for i, img_info in enumerate(project['files']['images']):
            source_path = img_info['file_path']
            if os.path.exists(source_path):
                # 保持原始文件扩展名
                file_ext = Path(img_info['filename']).suffix
                dest_filename = f'image_{i + 1:03d}{file_ext}'
                dest_path = os.path.join(project_paths['images_folder'], dest_filename)
                shutil.copy2(source_path, dest_path)
                logger.info(f"📋 [图片复制] {i+1}/{len(project['files']['images'])}: {os.path.basename(source_path)} -> {dest_filename}")
            else:
                logger.info(f"⚠️ [图片复制] 图片文件不存在: {source_path}")
        
        # 验证复制结果
        copied_images = glob.glob(os.path.join(images_folder, 'image_*'))
        logger.info(f"✅ [图片复制] 复制完成，实际文件数: {len(copied_images)}")

        # 🔧 修复音频缓存同步问题：清理并复制音频文件
        audio_folder = project_paths['audio_folder']
        if project['files']['audio'] and os.path.exists(audio_folder):
            logger.info(f"🧹 [音频清理] 清理旧音频缓存: {audio_folder}")
            for old_file in glob.glob(os.path.join(audio_folder, '*')):
                try:
                    if os.path.isfile(old_file):
                        os.remove(old_file)
                        logger.info(f"🗑️ [音频清理] 删除旧文件: {os.path.basename(old_file)}")
                except Exception as e:
                    logger.info(f"⚠️ [音频清理] 删除失败: {old_file} - {e}")

        # 复制音频文件（如果有）
        for audio_info in project['files']['audio']:
            source_path = audio_info['file_path']
            if os.path.exists(source_path):
                dest_path = os.path.join(project_paths['audio_folder'], audio_info['filename'])
                shutil.copy2(source_path, dest_path)
                logger.info(f"📋 [音频复制] {os.path.basename(source_path)} -> {audio_info['filename']}")

        # 🔧 修复BGM缓存同步问题：清理并复制BGM文件
        bgm_dir = os.path.join(project_work_dir, 'bgm')
        if project['files']['bgm']:
            if os.path.exists(bgm_dir):
                logger.info(f"🧹 [BGM清理] 清理旧BGM缓存: {bgm_dir}")
                for old_file in glob.glob(os.path.join(bgm_dir, '*')):
                    try:
                        if os.path.isfile(old_file):
                            os.remove(old_file)
                            logger.info(f"🗑️ [BGM清理] 删除旧文件: {os.path.basename(old_file)}")
                    except Exception as e:
                        logger.info(f"⚠️ [BGM清理] 删除失败: {old_file} - {e}")
            
            os.makedirs(bgm_dir, exist_ok=True)

        # 复制BGM文件（如果有）
        for bgm_info in project['files']['bgm']:
            source_path = bgm_info['file_path']
            if os.path.exists(source_path):
                dest_path = os.path.join(bgm_dir, bgm_info['filename'])
                shutil.copy2(source_path, dest_path)
                logger.info(f"📋 [BGM复制] {os.path.basename(source_path)} -> {bgm_info['filename']}")

        # === 步骤3：准备配置 ===

        # 从config.json加载基础配置
        from config import load_config
        base_config = load_config()

        # 合并项目配置
        project_config_data = project.get('config', {})
        merged_config = {**base_config, **project_config_data, **config}

        # 应用领域适配
        # 读取文本内容以检测领域
        text_file = os.path.join(project_paths['text_folder'], 'script.txt')
        try:
            with open(text_file, 'r', encoding='utf-8') as f:
                text_content = f.read()

            # 检测领域并适配配置
            from main import detect_content_domain
            from enhanced_domain_adapter import EnhancedDomainAdapter

            domain = detect_content_domain(text_content)
            domain_adapter = EnhancedDomainAdapter()
            adapted_config = domain_adapter.adapt_config(merged_config, domain)

            logger.info(f"检测到内容领域: {domain}")

        except Exception as e:
            logger.info(f"领域检测失败，使用默认配置: {e}")
            adapted_config = merged_config

        # === 步骤4：构建最终的项目配置 ===
        final_project_config = {
            **project_paths,
            'config': adapted_config,
            'project_info': {
                'id': project_id,
                'name': project['name'],
                'domain': project['domain'],
                'description': project['description']
            }
        }

        return {
            'success': True,
            'project_config': final_project_config
        }

    except Exception as e:
        return {
            'success': False,
            'error': f'项目环境准备失败: {str(e)}'
        }


def run_batch_generation(task_id, data):
    """运行批量生成任务"""
    try:
        # 更新任务状态
        processing_status[task_id] = {
            'stage': 'ai_generation',
            'progress': 0,
            'message': '开始AI内容生成...'
        }

        # 发送进度更新
        socketio.emit('ai_progress_update', {
            'task_id': task_id,
            'status': processing_status[task_id]
        })

        # 运行AI生成
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        result = loop.run_until_complete(
            ai_generator.batch_generate_content(data)
        )

        loop.close()

        # 更新完成状态
        processing_status[task_id] = {
            'stage': 'completed',
            'progress': 100,
            'message': 'AI内容生成完成',
            'result': result
        }

        # 发送完成通知
        socketio.emit('ai_generation_complete', {
            'task_id': task_id,
            'result': result
        })

    except Exception as e:
        processing_status[task_id] = {
            'stage': 'error',
            'progress': 0,
            'message': f'AI生成失败: {str(e)}',
            'error': True
        }

        socketio.emit('ai_generation_error', {
            'task_id': task_id,
            'error': str(e)
        })


def process_video_generation_optimized(project_id: str, config: Dict):
    """优化的视频生成处理"""
    try:
        # 使用优化的视频处理函数
        from video_processor import create_video_optimized_performance

        # 准备项目环境
        project_result = prepare_project_for_generation(project_id, projects_db[project_id], config)
        if not project_result['success']:
            raise Exception(project_result['error'])

        project_config = project_result['project_config']

        # 调用优化的视频创建函数
        video_file = create_video_optimized_performance(
            config=project_config['config'],
            images_folder=project_config['images_folder'],
            audio_file=project_config['audio_folder'] + '/tts_audio.mp3',  # 需要实际的音频文件
            subtitle_file=project_config['subtitles_folder'] + '/subtitles.srt',  # 需要实际的字幕文件
            output_file=project_config['output_folder'] + f'/optimized_video_{int(time.time())}.mp4'
        )

        if video_file:
            # 添加到项目输出
            add_final_output_to_project(project_id, video_file, 'video')

            # 更新项目状态
            projects_db[project_id]['status'] = 'completed'
            project_manager.save_projects()

            # 发送完成通知
            socketio.emit('optimized_generation_complete', {
                'project_id': project_id,
                'video_file': os.path.basename(video_file),
                'message': '优化视频生成完成！'
            })
        else:
            raise Exception("优化视频生成失败")

    except Exception as e:
        # 错误处理
        projects_db[project_id]['status'] = 'error'
        project_manager.save_projects()

        socketio.emit('optimized_generation_error', {
            'project_id': project_id,
            'error': str(e)
        })

    finally:
        # 清理任务控制状态
        if project_id in task_control:
            del task_control[project_id]


def process_video_generation_pipeline(project_id: str, config: Dict):
    """
    使用Pipeline架构的视频生成处理
    """
    try:
        logger.info(f"=== 开始Pipeline视频生成: {project_id} ===")

        # 准备项目环境
        project_result = prepare_project_for_generation(project_id, projects_db[project_id], config)
        if not project_result['success']:
            raise Exception(project_result['error'])

        project_config = project_result['project_config']

        # 发送开始通知
        socketio.emit('generation_progress', {
            'project_id': project_id,
            'stage': 'initializing',
            'progress': 0,
            'message': '初始化Pipeline架构...'
        })

        # 创建Pipeline项目配置
        pipeline_project_config = {
            'project_id': project_id,
            'name': projects_db[project_id]['name'],
            'domain': projects_db[project_id].get('domain', 'tech'),
            'project_dir': project_config.get('project_dir', '.'),
            'images_folder': project_config['images_folder'],
            'audio_folder': project_config['audio_folder'],
            'text_folder': project_config['text_folder'],
            'subtitles_folder': project_config['subtitles_folder'],
            'output_folder': project_config['output_folder'],
            'config': project_config['config']
        }

        # 验证配置
        validation_result = validate_project_config(pipeline_project_config)
        if not validation_result['valid']:
            error_msg = f"项目配置验证失败: {'; '.join(validation_result['errors'])}"
            logger.error(error_msg)
            raise Exception(error_msg)

        # 处理警告
        for warning in validation_result['warnings']:
            logger.warning(warning)
            socketio.emit('generation_progress', {
                'project_id': project_id,
                'stage': 'validation',
                'progress': 5,
                'message': f'配置警告: {warning}',
                'warning': True
            })

        # 定义进度回调函数
        def progress_callback(stage: str, progress: int, message: str):
            """Pipeline进度回调"""
            # 检查任务取消状态
            if project_id in task_control and task_control[project_id]['should_cancel']:
                raise TaskCancelledException(f"任务已被取消: {project_id}")

            # 发送进度更新
            socketio.emit('generation_progress', {
                'project_id': project_id,
                'stage': stage,
                'progress': progress,
                'message': message
            })

            logger.info(f"[{project_id}] {stage}: {progress}% - {message}")

        # 使用Pipeline架构生成视频
        result = create_video_with_pipeline(pipeline_project_config, progress_callback)

        if result['success']:
            logger.info(f"=== Pipeline视频生成成功: {project_id} ===")

            output_file = result['output_file']
            video_info = result['video_info']

            # 添加到项目输出
            add_final_output_to_project(project_id, output_file, 'video')

            # 更新项目状态
            projects_db[project_id]['status'] = 'completed'
            projects_db[project_id]['updated_at'] = datetime.now().isoformat()

            # 添加Pipeline执行信息
            projects_db[project_id]['pipeline_info'] = {
                'execution_time': result['execution_time'],
                'stage_timings': result['stage_timings'],
                'video_info': video_info,
                'warnings': result['warnings']
            }

            project_manager.save_projects()

            # 发送完成通知
            socketio.emit('generation_complete', {
                'project_id': project_id,
                'video_file': os.path.basename(output_file),
                'video_info': video_info,
                'execution_time': result['execution_time'],
                'stage_timings': result['stage_timings'],
                'warnings': result['warnings'],
                'message': 'Pipeline视频生成完成！'
            })

            logger.info(f"视频文件: {output_file}")
            logger.info(f"总耗时: {result['execution_time']:.2f}秒")

            # 记录阶段时间
            for stage, timing in result['stage_timings'].items():
                logger.info(f"  {stage}: {timing:.2f}秒")

        else:
            logger.error(f"=== Pipeline视频生成失败: {project_id} ===")
            logger.error(f"错误: {result['error']}")

            # 记录详细错误信息
            if 'errors' in result:
                for error in result['errors']:
                    logger.error(f"详细错误: {error}")

            raise Exception(f"Pipeline视频生成失败: {result['error']}")

    except TaskCancelledException as e:
        logger.warning(f"任务被取消: {e}")

        # 更新项目状态
        projects_db[project_id]['status'] = 'cancelled'
        projects_db[project_id]['updated_at'] = datetime.now().isoformat()
        project_manager.save_projects()

        # 发送取消通知
        socketio.emit('generation_cancelled', {
            'project_id': project_id,
            'message': '视频生成已取消'
        })

    except Exception as e:
        logger.error(f"Pipeline视频生成异常: {e}")
        logger.debug(f"详细错误: {traceback.format_exc()}")

        # 更新项目状态
        projects_db[project_id]['status'] = 'error'
        projects_db[project_id]['updated_at'] = datetime.now().isoformat()
        projects_db[project_id]['error_info'] = {
            'error': str(e),
            'error_type': type(e).__name__,
            'timestamp': datetime.now().isoformat()
        }
        project_manager.save_projects()

        # 发送错误通知
        socketio.emit('generation_error', {
            'project_id': project_id,
            'error': str(e),
            'error_type': type(e).__name__
        })

    finally:
        # 清理任务控制状态
        if project_id in task_control:
            del task_control[project_id]


class TaskCancelledException(Exception):
    """任务取消异常"""
    pass


@app.route('/')
def index():
    """主页"""
    return render_template('index.html')


@app.route('/dashboard')
def dashboard():
    """仪表盘"""
    stats = {
        'total_projects': len(projects_db),
        'processing_jobs': len([p for p in projects_db.values() if p['status'] == 'processing']),
        'completed_projects': len([p for p in projects_db.values() if p['status'] == 'completed']),
        'supported_domains': len(domain_adapter.list_supported_domains())
    }

    recent_projects = sorted(
        projects_db.values(),
        key=lambda x: x['updated_at'],
        reverse=True
    )[:5]

    return render_template('dashboard.html', stats=stats, recent_projects=recent_projects)


@app.route('/projects')
def projects():
    """项目列表"""
    project_list = sorted(
        projects_db.values(),
        key=lambda x: x['updated_at'],
        reverse=True
    )
    domains = domain_adapter.list_supported_domains()
    return render_template('projects.html', projects=project_list, domains=domains)


@app.route('/intelligent_materials')
def intelligent_materials_standalone():
    return render_template('intelligent_materials.html',
                         project={'name': '测试项目'},
                         project_id='test_project')


@app.route('/api/projects/<project_id>/fix_materials', methods=['POST'])
def fix_project_materials(project_id):
    """修复项目中错误放置的素材"""
    try:
        success = separate_materials_and_outputs(project_id)
        if success:
            return jsonify({'success': True, 'message': '素材已正确归类'})
        else:
            return jsonify({'error': '修复失败'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/projects/<project_id>/intelligent_materials')
def intelligent_materials_for_project(project_id):
    """项目的智能素材收集页面"""
    if project_id not in projects_db:
        flash('项目不存在', 'error')
        return redirect(url_for('projects'))

    project = projects_db[project_id]
    return render_template('intelligent_materials.html',
                           project=project,
                           project_id=project_id)


@app.route('/api/materials/search', methods=['POST'])
def search_materials():
    """搜索素材API"""
    try:
        data = request.json
        keywords = data.get('keywords', [])
        material_types = data.get('material_types', ['image', 'video', 'audio'])
        max_results = data.get('max_results', 20)
        domain = data.get('domain', 'general')

        if not keywords:
            return jsonify({'error': '请提供搜索关键词'}), 400

        # 启动后台搜索任务
        task_id = str(uuid.uuid4())

        # 启动后台任务
        threading.Thread(
            target=run_material_search,
            args=(task_id, keywords, material_types, max_results, domain)
        ).start()

        return jsonify({
            'success': True,
            'task_id': task_id,
            'message': '素材搜索已开始'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/materials/download', methods=['POST'])
def download_material():
    """下载素材API"""
    try:
        data = request.json
        source_name = data.get('source_name')
        material_data = data.get('material')
        project_id = data.get('project_id')

        if not source_name or not material_data:
            return jsonify({'error': '缺少必要参数'}), 400

        # 启动下载任务
        task_id = str(uuid.uuid4())

        threading.Thread(
            target=run_material_download,
            args=(task_id, source_name, material_data, project_id)
        ).start()

        return jsonify({
            'success': True,
            'task_id': task_id,
            'message': '开始下载素材'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/performance/configs')
def get_performance_configs():
    """获取性能配置选项"""
    return jsonify({
        'configs': PERFORMANCE_CONFIGS,
        'current_system': {
            'cpu_cores': os.cpu_count(),
            'has_gpu': torch.cuda.is_available() if 'torch' in globals() else False,
            'memory_gb': psutil.virtual_memory().total // (1024 ** 3),
            'recommended_config': 'balanced'
        }
    })


@app.route('/api/performance/estimate', methods=['POST'])
def estimate_processing_time():
    """估算处理时间"""
    try:
        data = request.json
        image_count = data.get('image_count', 0)
        audio_duration = data.get('audio_duration', 0)
        performance_config = data.get('performance_config', 'balanced')

        # 基于历史数据和配置估算
        base_time_per_image = {
            'fast': 2,  # 秒
            'balanced': 4,
            'quality': 8
        }.get(performance_config, 4)

        estimated_time = image_count * base_time_per_image + audio_duration * 0.5

        return jsonify({
            'estimated_seconds': int(estimated_time),
            'estimated_minutes': round(estimated_time / 60, 1),
            'breakdown': {
                'image_processing': image_count * base_time_per_image,
                'audio_processing': audio_duration * 0.5,
                'video_composition': 30,
                'export': 60
            }
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/projects/<project_id>/generate_optimized', methods=['POST'])
def generate_video_optimized(project_id):
    """性能优化的视频生成"""
    if project_id not in projects_db:
        return jsonify({'error': '项目不存在'}), 404

    project = projects_db[project_id]

    # 检查必要文件
    if not project['files']['script']:
        return jsonify({'error': '缺少脚本文件'}), 400

    if not project['files']['images']:
        return jsonify({'error': '缺少图片文件'}), 400

    # 检查是否已有任务在运行
    if project_id in task_control and not task_control[project_id]['should_cancel']:
        return jsonify({'error': '任务已在运行中'}), 400

    # 更新项目状态
    project['status'] = 'processing'
    project['updated_at'] = datetime.now().isoformat()
    project_manager.save_projects()

    # 获取性能配置
    generation_config = request.json.get('config', {})
    performance_config = request.json.get('performance_config', 'balanced')

    # 合并性能配置
    if performance_config in PERFORMANCE_CONFIGS:
        generation_config.update(PERFORMANCE_CONFIGS[performance_config])

    # 创建并启动任务线程
    task_thread = threading.Thread(
        target=process_video_generation_optimized,
        args=(project_id, generation_config)
    )

    # 初始化任务控制状态
    task_control[project_id] = {
        'should_cancel': False,
        'thread': task_thread
    }

    # 启动线程
    task_thread.start()

    return jsonify({
        'success': True,
        'message': '优化视频生成已开始',
        'project_id': project_id,
        'performance_config': performance_config
    })


@app.route('/api/projects/<project_id>/generate_pipeline', methods=['POST'])
def generate_video_pipeline(project_id):
    """Pipeline架构的视频生成API端点"""
    if project_id not in projects_db:
        return jsonify({'error': '项目不存在'}), 404

    project = projects_db[project_id]

    # 检查必要文件
    if not project['files']['script']:
        return jsonify({'error': '缺少脚本文件'}), 400

    if not project['files']['images']:
        return jsonify({'error': '缺少图片文件'}), 400

    # 检查是否已有任务在运行
    if project_id in task_control and not task_control[project_id]['should_cancel']:
        return jsonify({'error': '任务已在运行中'}), 400

    try:
        # 更新项目状态
        project['status'] = 'processing'
        project['updated_at'] = datetime.now().isoformat()
        project_manager.save_projects()

        # 获取生成配置
        generation_config = request.json.get('config', {})

        # 添加Pipeline特定配置
        generation_config.update({
            'pipeline_mode': True,
            'enable_progress_tracking': True,
            'enable_error_recovery': True
        })

        # 创建并启动任务线程
        task_thread = threading.Thread(
            target=process_video_generation_pipeline,
            args=(project_id, generation_config),
            name=f"Pipeline-{project_id}"
        )

        # 初始化任务控制状态
        task_control[project_id] = {
            'should_cancel': False,
            'thread': task_thread,
            'start_time': time.time(),
            'mode': 'pipeline'
        }

        # 启动线程
        task_thread.start()

        return jsonify({
            'success': True,
            'message': 'Pipeline视频生成已开始',
            'project_id': project_id,
            'mode': 'pipeline',
            'config': generation_config
        })

    except Exception as e:
        logger.error(f"启动Pipeline视频生成失败: {e}")
        return jsonify({'error': f'启动失败: {str(e)}'}), 500


@app.route('/api/projects/<project_id>/pipeline_status', methods=['GET'])
def get_pipeline_status(project_id):
    """获取Pipeline执行状态"""
    if project_id not in projects_db:
        return jsonify({'error': '项目不存在'}), 404

    project = projects_db[project_id]

    status_info = {
        'project_id': project_id,
        'status': project['status'],
        'updated_at': project['updated_at']
    }

    # 添加Pipeline特定信息
    if 'pipeline_info' in project:
        status_info['pipeline_info'] = project['pipeline_info']

    # 添加运行时信息
    if project_id in task_control:
        task_info = task_control[project_id]
        status_info['runtime_info'] = {
            'running': True,
            'start_time': task_info.get('start_time'),
            'mode': task_info.get('mode', 'unknown'),
            'thread_alive': task_info['thread'].is_alive() if task_info.get('thread') else False
        }
    else:
        status_info['runtime_info'] = {'running': False}

    # 添加错误信息
    if 'error_info' in project:
        status_info['error_info'] = project['error_info']

    return jsonify(status_info)


@app.route('/api/projects/validate_config', methods=['POST'])
def validate_project_config_api():
    """项目配置验证API端点"""
    try:
        data = request.json
        project_id = data.get('project_id')

        if not project_id or project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        project = projects_db[project_id]

        # 构造项目配置
        project_config = {
            'project_id': project_id,
            'name': project['name'],
            'domain': project.get('domain', 'tech'),
            'project_dir': data.get('project_dir', '.'),
            'config': data.get('config', {})
        }

        # 执行验证
        validation_result = validate_project_config(project_config)

        return jsonify({
            'success': True,
            'validation_result': validation_result
        })

    except Exception as e:
        logger.error(f"配置验证失败: {e}")
        return jsonify({'error': f'验证失败: {str(e)}'}), 500


@app.route('/api/materials/intelligent_analyze', methods=['POST'])
def intelligent_analyze_script():
    """智能分析脚本内容"""
    try:
        data = request.json
        project_id = data.get('project_id')
        domain = data.get('domain', 'general')
        force_reanalysis = data.get('force_reanalysis', False)  # 新增强制重新分析参数

        if not project_id or project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        project = projects_db[project_id]

        # 检查是否有脚本文件
        if not project['files']['script']:
            return jsonify({'error': '请先上传脚本文件'}), 400

        script_file_path = project['files']['script']['file_path']

        # 如果强制重新分析，清理缓存
        if force_reanalysis:
            # 清理项目级别的缓存文件
            cache_file = f'cache/requirements_{project_id}.json'
            if os.path.exists(cache_file):
                os.remove(cache_file)
                logger.info(f"清理项目缓存文件: {cache_file}")

        # 启动分析任务
        task_id = str(uuid.uuid4())

        threading.Thread(
            target=run_intelligent_analysis,
            args=(task_id, script_file_path, domain, project_id, force_reanalysis)
        ).start()

        message = '开始重新分析脚本内容...' if force_reanalysis else '开始智能分析脚本内容...'
        return jsonify({
            'success': True,
            'task_id': task_id,
            'message': message
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


def run_intelligent_analysis(task_id, script_file_path, domain, project_id, force_reanalysis=False):
    """运行智能分析任务"""
    try:
        message = '正在重新分析脚本内容...' if force_reanalysis else '正在分析脚本内容...'
        processing_status[task_id] = {
            'stage': 'analyzing',
            'progress': 10,
            'message': message
        }

        socketio.emit('analysis_progress', {
            'task_id': task_id,
            'status': processing_status[task_id]
        })

        # 运行异步分析
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        # 读取脚本内容
        with open(script_file_path, 'r', encoding='utf-8') as f:
            script_content = f.read()

        # 如果强制重新分析，需要清理智能收集器的内部缓存
        if force_reanalysis:
            # 清理LLM分析器的缓存（如果有的话）
            if hasattr(intelligent_collector.llm_analyzer, 'clear_cache'):
                intelligent_collector.llm_analyzer.clear_cache()
                logger.info("清理LLM分析器缓存")

        requirements = loop.run_until_complete(
            intelligent_collector.llm_analyzer.analyze_script_content(
                script_content,
                domain,
                force_reanalysis=force_reanalysis  # 传递强制重新分析参数
            )
        )

        loop.close()

        # 保存分析结果
        requirements_data = []
        for req in requirements:
            # 确保specific_requirements是数组
            specific_reqs = req.specific_requirements
            if not isinstance(specific_reqs, list):
                specific_reqs = [] if specific_reqs is None else [str(specific_reqs)]
            
            requirements_data.append({
                'content_segment': req.content_segment,
                # 新的概念搜索字段
                'primary_concept': getattr(req, 'primary_concept', ''),
                'secondary_concepts': getattr(req, 'secondary_concepts', []),
                'english_concepts': getattr(req, 'english_concepts', []),
                # 传统字段
                'keywords': req.keywords,
                'english_keywords': getattr(req, 'english_keywords', []),
                'material_type': req.material_type,
                'visual_style': req.visual_style,
                'emotional_tone': req.emotional_tone,
                'priority': req.priority,
                'quantity': req.quantity,
                'specific_requirements': specific_reqs
            })

        # 缓存结果
        os.makedirs('cache', exist_ok=True)
        with open(f'cache/requirements_{project_id}.json', 'w', encoding='utf-8') as f:
            json.dump(requirements_data, f, ensure_ascii=False, indent=2)

        processing_status[task_id] = {
            'stage': 'completed',
            'progress': 100,
            'message': f'分析完成，生成 {len(requirements)} 个素材需求',
            'requirements': requirements_data
        }

        socketio.emit('analysis_complete', {
            'task_id': task_id,
            'requirements': requirements_data,
            'project_id': project_id
        })

    except Exception as e:
        processing_status[task_id] = {
            'stage': 'error',
            'progress': 0,
            'message': f'分析失败: {str(e)}',
            'error': True
        }

        socketio.emit('analysis_error', {
            'task_id': task_id,
            'error': str(e)
        })


@app.route('/api/materials/intelligent_collect', methods=['POST'])
def intelligent_collect_materials():
    """基于分析结果智能收集素材"""
    try:
        data = request.json
        project_id = data.get('project_id')
        requirements = data.get('requirements', [])

        if not project_id or project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        if not requirements:
            return jsonify({'error': '没有素材需求'}), 400

        # 启动收集任务
        task_id = str(uuid.uuid4())

        threading.Thread(
            target=run_intelligent_collection,
            args=(task_id, requirements, project_id)
        ).start()

        return jsonify({
            'success': True,
            'task_id': task_id,
            'message': '开始智能收集素材...'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/materials/research_single_requirement', methods=['POST'])
def research_single_requirement():
    """针对单个需求重新搜索素材"""
    try:
        data = request.json
        project_id = data.get('project_id')
        requirement_id = data.get('requirement_id')
        requirement = data.get('requirement')
        search_mode = data.get('search_mode', 'append')  # 默认为补充模式

        if not project_id or project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        if not requirement_id or not requirement:
            return jsonify({'error': '缺少需求信息'}), 400

        # 启动单个需求的搜索任务
        task_id = str(uuid.uuid4())

        threading.Thread(
            target=run_single_requirement_research,
            args=(task_id, requirement_id, requirement, project_id, search_mode)
        ).start()

        return jsonify({
            'success': True,
            'task_id': task_id,
            'message': f'开始为需求"{requirement.get("primary_concept", "")}"重新搜索素材...'
        })

    except Exception as e:
        logger.error(f"启动单个需求重新搜索失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/materials/review', methods=['POST'])
def review_collected_materials():
    """审核收集的素材"""
    try:
        data = request.json
        project_id = data.get('project_id')
        material_selections = data.get('selections', {})  # {requirement_id: [material_ids]}

        if not project_id or project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        # 启动素材下载任务
        task_id = str(uuid.uuid4())

        threading.Thread(
            target=run_material_download_batch,
            args=(task_id, material_selections, project_id)
        ).start()

        return jsonify({
            'success': True,
            'task_id': task_id,
            'message': '开始下载选中的素材...'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/projects/<project_id>/materials/requirements')
def get_material_requirements(project_id):
    """获取项目的素材需求"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        # 从缓存或数据库获取需求
        requirements_file = f'cache/requirements_{project_id}.json'

        if os.path.exists(requirements_file):
            with open(requirements_file, 'r', encoding='utf-8') as f:
                requirements = json.load(f)

            return jsonify({
                'success': True,
                'requirements': requirements
            })
        else:
            return jsonify({
                'success': False,
                'message': '暂无分析结果'
            })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/projects/<project_id>/materials/collected')
def get_collected_materials(project_id):
    """获取项目已收集的素材"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        # 优先尝试从新的缓存系统获取结果
        new_cache_file = f'cache/{project_id}/collection_results.json'
        
        if os.path.exists(new_cache_file):
            logger.info(f"从新缓存系统加载收集结果: {new_cache_file}")
            with open(new_cache_file, 'r', encoding='utf-8') as f:
                results = json.load(f)

            return jsonify({
                'success': True,
                'results': results
            })
        
        # 回退到旧的缓存系统
        old_cache_file = f'cache/collected_{project_id}.json'
        
        if os.path.exists(old_cache_file):
            logger.info(f"从旧缓存系统加载收集结果: {old_cache_file}")
            with open(old_cache_file, 'r', encoding='utf-8') as f:
                results = json.load(f)

            return jsonify({
                'success': True,
                'results': results
            })
        else:
            return jsonify({
                'success': False,
                'message': '暂无收集结果'
            })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/projects/<project_id>/materials')
def get_project_materials_api(project_id):
    """获取项目所有素材文件 (供project_detail.html使用)"""
    try:
        logger.info(f"📋 获取项目素材: {project_id}")
        
        if project_id not in projects_db:
            logger.info(f"❌ 项目不存在: {project_id}")
            return jsonify({'error': '项目不存在'}), 404

        project = projects_db[project_id]
        materials = []

        # 遍历项目文件，找出所有素材
        files = project.get('files', {})
        logger.info(f"📁 项目文件结构: {list(files.keys())}")
        
        for file_type, file_list in files.items():
            logger.info(f"🔍 检查文件类型: {file_type}, 数据类型: {type(file_list)}")
            
            # 确保 file_list 是一个列表
            if not isinstance(file_list, list):
                logger.info(f"    ⚠️ 跳过非列表类型的文件数据: {file_list}")
                continue
                
            logger.info(f"    📊 文件数量: {len(file_list)}")
            
            for i, file_info in enumerate(file_list):
                try:
                    # 确保 file_info 是字典类型
                    if not isinstance(file_info, dict):
                        logger.info(f"  ⚠️ 跳过非字典类型的文件信息: {type(file_info)} - {file_info}")
                        continue
                        
                    logger.info(f"  📄 文件 {i}: {file_info.get('filename', 'N/A')}")
                    
                    if file_info.get('is_material', False) or file_info.get('source') == 'material_collector':
                        logger.info(f"    ✅ 识别为素材文件")
                        
                        materials.append({
                            'filename': file_info.get('filename', ''),
                            'size': file_info.get('size', 0),
                            'upload_time': file_info.get('upload_time', ''),
                            'material_id': file_info.get('material_id', ''),
                            'type': file_type.rstrip('s'),  # images -> image
                            'material_metadata': file_info.get('material_metadata', {}),
                            'available_for_generation': file_info.get('available_for_generation', True),
                            'source': file_info.get('source', ''),
                            'original_url': file_info.get('original_url', ''),
                            'file_path': file_info.get('file_path', '')
                        })
                    else:
                        logger.info(f"    ⏭️ 跳过非素材文件: is_material={file_info.get('is_material')}, source={file_info.get('source')}")
                except Exception as file_error:
                    logger.info(f"    ❌ 处理文件时出错: {file_error}")
                    logger.info(f"    📄 文件信息: {file_info}")

        logger.info(f"📊 找到素材总数: {len(materials)}")
        return jsonify(materials)

    except Exception as e:
        logger.info(f"❌ 获取项目素材失败: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/projects/<project_id>/materials/downloaded')
def get_project_downloaded_materials(project_id):
    """获取项目已下载的素材 (供intelligent_materials.html使用)"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        project = projects_db[project_id]
        downloaded_materials = []

        # 遍历项目文件，找出已下载的素材
        files = project.get('files', {})
        for file_type, file_data in files.items():
            # 处理不同的文件数据结构
            if isinstance(file_data, list):
                # 如果是列表格式
                for file_info in file_data:
                    if isinstance(file_info, dict) and file_info.get('is_material', False):
                        downloaded_materials.append(file_info)
            elif isinstance(file_data, dict):
                # 如果是字典格式（可能是单个文件）
                if file_data.get('is_material', False):
                    downloaded_materials.append(file_data)

        return jsonify({
            'success': True,
            'materials': downloaded_materials
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/projects/<project_id>/materials/add', methods=['POST'])
def add_material_to_project_api(project_id):
    """将素材添加到项目（用于project_detail.html）"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        data = request.json
        material_id = data.get('material_id')
        
        if not material_id:
            return jsonify({'error': '缺少素材ID'}), 400

        # 查找素材文件
        project = projects_db[project_id]
        material_found = False
        
        # 在项目文件中查找对应的素材
        files = project.get('files', {})
        for file_type, file_list in files.items():
            for file_info in file_list:
                if file_info.get('material_id') == material_id:
                    # 将素材标记为可用于视频生成
                    file_info['available_for_generation'] = True
                    material_found = True
                    break
            if material_found:
                break

        if not material_found:
            return jsonify({'error': '未找到指定素材'}), 404

        # 保存项目
        project_manager.save_projects()

        return jsonify({
            'success': True,
            'message': '素材已添加到项目'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/projects/<project_id>/materials/remove', methods=['POST'])
def remove_material_from_project_api(project_id):
    """从项目移除素材（用于project_detail.html）"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        data = request.json
        material_id = data.get('material_id')
        
        if not material_id:
            return jsonify({'error': '缺少素材ID'}), 400

        # 查找并移除素材
        project = projects_db[project_id]
        material_found = False
        
        # 在项目文件中查找对应的素材
        files = project.get('files', {})
        for file_type, file_list in files.items():
            for file_info in file_list:
                if file_info.get('material_id') == material_id:
                    # 将素材标记为不可用于视频生成（但不删除文件）
                    file_info['available_for_generation'] = False
                    material_found = True
                    break
            if material_found:
                break

        if not material_found:
            return jsonify({'error': '未找到指定素材'}), 404

        # 保存项目
        project_manager.save_projects()

        return jsonify({
            'success': True,
            'message': '素材已从项目移除'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/materials/check_downloaded', methods=['POST'])
def check_materials_downloaded():
    """检查素材列表中哪些已经下载过"""
    try:
        data = request.get_json()
        materials = data.get('materials', [])
        
        downloaded_status = {}
        
        for material in materials:
            # 创建临时MaterialItem对象进行检查
            from material_collector import MaterialItem
            
            material_item = MaterialItem(
                id=material['id'],
                title=material.get('title', ''),
                description=material.get('description', ''),
                url=material.get('url', ''),
                download_url=material.get('download_url', ''),
                thumbnail_url=material.get('thumbnail_url', ''),
                material_type=material.get('material_type', 'image'),
                source=material.get('source', ''),
                tags=material.get('tags', []),
                license_info=material.get('license_info', {}),
                metadata=material.get('metadata', {}),
                quality_score=material.get('quality_score', 0.0),
                relevance_score=material.get('relevance_score', 0.0)
            )
            
            existing_path = check_material_already_downloaded(material_item)
            downloaded_status[material['id']] = {
                'downloaded': existing_path is not None,
                'path': existing_path
            }
        
        return jsonify({
            'success': True,
            'downloaded_status': downloaded_status
        })
        
    except Exception as e:
        logger.info(f"检查下载状态失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/projects/<project_id>/materials/clear_cache', methods=['POST'])
def clear_material_cache(project_id):
    """清理项目素材缓存"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        # 清理相关缓存文件
        cache_files = [
            f'cache/requirements_{project_id}.json',
            f'cache/collected_{project_id}.json',  # 旧缓存系统
            f'cache/{project_id}/collection_results.json'  # 新缓存系统
        ]
        
        # 清理新缓存系统的目录
        new_cache_dir = f'cache/{project_id}'
        if os.path.exists(new_cache_dir):
            try:
                import shutil
                shutil.rmtree(new_cache_dir)
                logger.info(f"已删除新缓存目录: {new_cache_dir}")
            except Exception as e:
                logger.warning(f"删除新缓存目录失败: {e}")
        
        cleared_count = 0
        for cache_file in cache_files:
            if os.path.exists(cache_file):
                try:
                    os.remove(cache_file)
                    cleared_count += 1
                    logger.info(f"已删除缓存文件: {cache_file}")
                except Exception as e:
                    logger.info(f"删除缓存文件失败 {cache_file}: {e}")

        return jsonify({
            'success': True,
            'message': f'已清理 {cleared_count} 个缓存文件',
            'cleared_files': cleared_count
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/materials/stats')
def get_material_stats():
    """获取素材收集统计"""
    try:
        stats = material_collector.get_collection_stats()
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/materials/downloaded')
def get_global_downloaded_materials():
    """获取全局已下载的素材列表"""
    try:
        material_type = request.args.get('type')
        materials = material_collector.get_downloaded_materials(material_type)

        # 转换为API友好的格式
        result = []
        for file_path, metadata in materials:
            result.append({
                'file_path': file_path,
                'filename': os.path.basename(file_path),
                'size': os.path.getsize(file_path) if os.path.exists(file_path) else 0,
                'metadata': metadata
            })

        return jsonify({'materials': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/materials/config')
def get_material_config():
    """获取素材收集配置"""
    try:
        # 返回部分配置信息（不包含API密钥）
        config = material_collector.config.copy()

        # 移除敏感信息
        if 'sources' in config:
            for source_name, source_config in config['sources'].items():
                if 'api_key' in source_config:
                    source_config['api_key'] = '***' if source_config['api_key'] else ''

        return jsonify(config)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/materials/suggestions', methods=['POST'])
def get_material_suggestions():
    """基于项目内容获取素材建议"""
    try:
        data = request.json
        project_id = data.get('project_id')
        text_content = data.get('text_content', '')
        domain = data.get('domain', 'general')

        if not project_id or project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        # 基于文本内容和领域生成关键词建议
        suggestions = generate_material_keywords(text_content, domain)

        return jsonify({
            'success': True,
            'suggestions': suggestions
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500



@app.route('/api/projects/<project_id>/reset_status', methods=['POST'])
def reset_project_status(project_id):
    """重置项目状态（用于处理僵尸任务）"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        project = projects_db[project_id]
        old_status = project['status']

        # 只允许重置某些状态
        allowed_reset_statuses = ['processing', 'cancelling', 'error']
        if old_status not in allowed_reset_statuses:
            return jsonify({'error': f'状态 {old_status} 不允许重置'}), 400

        # 重置状态
        project['status'] = 'created'
        project['updated_at'] = datetime.now().isoformat()
        project_manager.save_projects()

        # 清理相关的运行时状态
        if project_id in task_control:
            del task_control[project_id]

        if project_id in processing_status:
            del processing_status[project_id]

        # 发送状态重置通知
        socketio.emit('status_reset', {
            'project_id': project_id,
            'old_status': old_status,
            'new_status': 'created',
            'message': '项目状态已重置'
        })

        return jsonify({
            'success': True,
            'message': f'项目状态已从 {old_status} 重置为 created',
            'old_status': old_status,
            'new_status': 'created'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/admin/fix_all_projects', methods=['POST'])
def fix_all_projects():
    """修复所有项目的文件管理问题"""
    try:
        fixed_count = 0
        error_count = 0

        for project_id in projects_db.keys():
            try:
                if separate_materials_and_outputs(project_id):
                    fixed_count += 1
                else:
                    error_count += 1
            except Exception as e:
                logger.info(f"修复项目 {project_id} 失败: {e}")
                error_count += 1

        return jsonify({
            'success': True,
            'message': f'修复完成：成功 {fixed_count} 个，失败 {error_count} 个',
            'fixed_count': fixed_count,
            'error_count': error_count
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/projects/<project_id>/health_check', methods=['GET'])
def check_task_health(project_id):
    """检查任务健康状态"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        project = projects_db[project_id]
        status = project['status']

        health_info = {
            'project_id': project_id,
            'database_status': status,
            'has_task_control': project_id in task_control,
            'has_processing_status': project_id in processing_status,
            'is_healthy': True,
            'issues': []
        }

        # 检查状态一致性
        if status == 'processing':
            if project_id not in task_control:
                health_info['is_healthy'] = False
                health_info['issues'].append('数据库显示处理中，但没有对应的任务控制')

            if project_id not in processing_status:
                health_info['is_healthy'] = False
                health_info['issues'].append('数据库显示处理中，但没有处理状态')
            else:
                # 检查任务是否真的在运行
                task_info = task_control.get(project_id, {})
                thread = task_info.get('thread')
                if thread and not thread.is_alive():
                    health_info['is_healthy'] = False
                    health_info['issues'].append('任务线程已死亡')

        return jsonify(health_info)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/projects/create', methods=['GET', 'POST'])
def create_project():
    """创建项目"""
    try:
        if request.method == 'POST':
            # 调试输出
            logger.info(f"📝 收到项目创建请求")
            logger.info(f"表单数据: {dict(request.form)}")
            
            # 验证必填字段
            if not request.form.get('name'):
                flash('项目名称不能为空', 'error')
                domains = domain_adapter.list_supported_domains()
                return render_template('create_project.html', domains=domains)
            
            if not request.form.get('domain'):
                flash('请选择内容领域', 'error') 
                domains = domain_adapter.list_supported_domains()
                return render_template('create_project.html', domains=domains)
            
            project_data = {
                'name': request.form['name'],
                'domain': request.form['domain'],
                'description': request.form.get('description', ''),
                'config': {
                    'video_width': int(request.form.get('video_width', 1920)),
                    'video_height': int(request.form.get('video_height', 1080)),
                    'fps': int(request.form.get('fps', 30)),
                    'use_effects': request.form.get('use_effects') == 'on',
                    'effect_intensity': request.form.get('effect_intensity', 'medium')
                }
            }

            logger.info(f"🔄 开始创建项目: {project_data['name']}")
            project_id = project_manager.create_project(project_data)
            logger.info(f"✅ 项目创建成功，ID: {project_id}")
            
            flash(f'项目 "{project_data["name"]}" 创建成功！', 'success')
            return redirect(url_for('project_detail', project_id=project_id))

        # GET请求
        domains = domain_adapter.list_supported_domains()
        logger.info(f"📋 加载创建页面，支持的领域: {domains}")
        return render_template('create_project.html', domains=domains)
        
    except Exception as e:
        logger.error(f"❌ 项目创建失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        flash(f'项目创建失败: {str(e)}', 'error')
        
        # 返回表单页面
        try:
            domains = domain_adapter.list_supported_domains()
            return render_template('create_project.html', domains=domains)
        except:
            return "系统错误，请联系管理员", 500


@app.route('/test_create')
def test_create():
    """测试创建页面"""
    return render_template('test_create.html')

@app.route('/debug_create')
def debug_create():
    """调试创建页面错误"""
    try:
        logger.info("🔍 开始调试创建页面")
        
        # 步骤1: 测试domain_adapter
        logger.info("步骤1: 获取domains")
        domains = domain_adapter.list_supported_domains()
        logger.info(f"✅ domains获取成功: {domains}")
        
        # 步骤2: 测试模板渲染
        logger.info("步骤2: 渲染模板")
        html = render_template('create_project.html', domains=domains)
        logger.info(f"✅ 模板渲染成功，长度: {len(html)}")
        
        return f"""
        <h3>调试结果</h3>
        <p><strong>Domains:</strong> {domains}</p>
        <p><strong>HTML长度:</strong> {len(html)}</p>
        <p><strong>状态:</strong> 所有步骤成功</p>
        <hr>
        <a href="/projects/create">测试原始创建页面</a><br>
        <a href="/test_create">测试简化创建页面</a>
        """
        
    except Exception as e:
        logger.error(f"❌ 调试时发生错误: {e}")
        import traceback
        error_detail = traceback.format_exc()
        logger.error(error_detail)
        
        return f"""
        <h3>调试错误</h3>
        <p><strong>错误信息:</strong> {str(e)}</p>
        <p><strong>详细堆栈:</strong></p>
        <pre>{error_detail}</pre>
        """

@app.route('/projects/<project_id>')
def project_detail(project_id):
    """项目详情"""
    if project_id not in projects_db:
        flash('项目不存在', 'error')
        return redirect(url_for('projects'))

    project = projects_db[project_id]
    domain_config = domain_adapter.get_domain_recommendations(project['domain'])
    templates = domain_adapter.get_trending_templates(project['domain'])

    return render_template(
        'project_detail.html',
        project=project,
        domain_config=domain_config,
        templates=templates
    )


@app.route('/api/upload', methods=['POST'])
def upload_file():
    """文件上传API"""
    if 'file' not in request.files:
        return jsonify({'error': '没有文件'}), 400

    file = request.files['file']
    project_id = request.form.get('project_id')
    file_type = request.form.get('file_type')  # script, image, video, audio, bgm

    if not file.filename:
        return jsonify({'error': '没有选择文件'}), 400

    if project_id not in projects_db:
        return jsonify({'error': '项目不存在'}), 404

    # 保存文件
    filename = secure_filename(file.filename)
    timestamp = str(int(time.time()))
    safe_filename = f"{timestamp}_{filename}"
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], safe_filename)
    file.save(file_path)

    # 更新项目数据
    project = projects_db[project_id]
    file_info = {
        'filename': filename,
        'safe_filename': safe_filename,
        'file_path': file_path,
        'upload_time': datetime.now().isoformat(),
        'size': os.path.getsize(file_path)
    }

    file_type_mapping = {
        'image': 'images',
        'video': 'videos',
        'audio': 'audio',
        'bgm': 'bgm'
    }

    if file_type == 'script':
        project['files']['script'] = file_info
    else:
        mapped_file_type = file_type_mapping.get(file_type, file_type)
        if mapped_file_type not in project['files']:
            # 如果键不存在，初始化为空列表
            project['files'][mapped_file_type] = []
        project['files'][mapped_file_type].append(file_info)

    project['updated_at'] = datetime.now().isoformat()
    project_manager.save_projects()

    return jsonify({
        'success': True,
        'file_info': file_info,
        'message': f'{file_type} 文件上传成功'
    })


@app.route('/api/domains')
def get_domains():
    """获取支持的领域列表"""
    domains = domain_adapter.list_supported_domains()
    return jsonify({'domains': domains})


@app.route('/api/domains/<domain>/config')
def get_domain_config(domain):
    """获取领域配置"""
    config = domain_adapter.get_domain_recommendations(domain)
    templates = domain_adapter.get_trending_templates(domain)

    return jsonify({
        'config': config,
        'templates': templates
    })


@app.route('/api/effects')
def get_effects():
    """获取特效列表"""
    templates = effects_composer.list_templates()
    viral_templates = effects_composer.get_viral_templates()

    return jsonify({
        'templates': templates,
        'viral_templates': [t.name for t in viral_templates]
    })


@app.route('/api/analyze_content', methods=['POST'])
def analyze_content():
    """分析内容并推荐配置"""
    data = request.json
    text = data.get('text', '')

    # 检测领域
    detected_domain = domain_adapter.detect_domain(text)

    # 分析趋势
    trends = domain_adapter.analyze_content_trends(text)

    # 获取推荐配置
    recommendations = domain_adapter.get_domain_recommendations(detected_domain)

    return jsonify({
        'detected_domain': detected_domain,
        'trends': trends,
        'recommendations': recommendations
    })


@app.route('/api/projects/<project_id>/generate', methods=['POST'])
def generate_video(project_id):
    """生成视频"""
    if project_id not in projects_db:
        return jsonify({'error': '项目不存在'}), 404

    project = projects_db[project_id]

    # 检查必要文件
    if not project['files']['script']:
        return jsonify({'error': '缺少脚本文件'}), 400

    if not project['files']['images']:
        return jsonify({'error': '缺少图片文件'}), 400

    # 检查是否已有任务在运行
    if project_id in task_control and not task_control[project_id]['should_cancel']:
        return jsonify({'error': '任务已在运行中'}), 400

    # 更新项目状态
    project['status'] = 'processing'
    project['updated_at'] = datetime.now().isoformat()
    project_manager.save_projects()

    # 创建并启动任务线程
    generation_config = request.json.get('config', {})
    task_thread = threading.Thread(
        target=process_video_generation,
        args=(project_id, generation_config)
    )

    # 初始化任务控制状态
    task_control[project_id] = {
        'should_cancel': False,
        'thread': task_thread
    }

    # 启动线程
    task_thread.start()

    return jsonify({
        'success': True,
        'message': '视频生成已开始',
        'project_id': project_id
    })



# 添加文件下载支持
@app.route('/api/projects/<project_id>/download/<file_type>/<filename>')
def download_project_file(project_id, file_type, filename):
    """下载项目生成的文件（修复版）"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        project = projects_db[project_id]
        target_file = None

        # 修复：明确区分输出文件和普通文件
        if file_type in ['video', 'audio', 'subtitle']:
            # 1. 优先从 outputs 中查找最终生成的文件
            for output in project.get('outputs', []):
                if output['filename'] == filename and output['type'] == file_type:
                    target_file = output['path']
                    logger.info(f"找到输出文件: {target_file}")
                    break

            # 2. 如果 outputs 中没有，检查是否是最新生成的文件
            if not target_file and file_type == 'video':
                # 查找最新的视频文件
                output_folder = project.get('project_paths', {}).get('output_folder', 'output')
                if os.path.exists(output_folder):
                    video_files = []
                    for ext in ['*.mp4', '*.avi', '*.mkv']:
                        video_files.extend(glob.glob(os.path.join(output_folder, ext)))

                    if video_files:
                        # 按修改时间排序，取最新的
                        video_files.sort(key=os.path.getmtime, reverse=True)
                        target_file = video_files[0]
                        logger.info(f"找到最新视频文件: {target_file}")

        else:
            # 3. 对于其他类型文件，从 files 中查找
            file_list = project.get('files', {}).get(file_type + 's', [])  # images, audios, etc.
            for file_info in file_list:
                if file_info['filename'] == filename:
                    target_file = file_info['file_path']
                    break

        if not target_file:
            logger.info(f"文件未找到: {filename}, 类型: {file_type}")
            logger.info(f"项目输出: {project.get('outputs', [])}")
            return jsonify({'error': '文件不存在'}), 404

        if not os.path.exists(target_file):
            logger.info(f"物理文件不存在: {target_file}")
            return jsonify({'error': '文件已被删除'}), 404

        logger.info(f"下载文件: {target_file}")
        return send_file(
            target_file,
            as_attachment=True,
            download_name=filename
        )

    except Exception as e:
        logger.info(f"下载文件出错: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

# 添加项目删除功能
@app.route('/api/projects/<project_id>', methods=['DELETE'])
def delete_project(project_id):
    """删除项目"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        # 删除项目工作目录
        project_work_dir = os.path.join('projects', project_id)
        if os.path.exists(project_work_dir):
            shutil.rmtree(project_work_dir)

        # 删除上传的文件
        project = projects_db[project_id]
        for file_list in project['files'].values():
            if isinstance(file_list, list):
                for file_info in file_list:
                    file_path = file_info.get('file_path')
                    if file_path and os.path.exists(file_path):
                        os.remove(file_path)
            elif isinstance(file_list, dict) and file_list:
                file_path = file_list.get('file_path')
                if file_path and os.path.exists(file_path):
                    os.remove(file_path)

        # 从数据库删除项目记录
        del projects_db[project_id]
        project_manager.save_projects()

        return jsonify({
            'success': True,
            'message': '项目删除成功'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# 添加获取项目日志的接口
@app.route('/api/projects/<project_id>/logs')
def get_project_logs(project_id):
    """获取项目处理日志"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        # 获取处理状态
        status = processing_status.get(project_id, {})

        # 获取项目信息
        project = projects_db[project_id]

        return jsonify({
            'project_id': project_id,
            'current_status': status,
            'project_info': {
                'name': project['name'],
                'status': project['status'],
                'created_at': project['created_at'],
                'updated_at': project['updated_at']
            },
            'outputs': project.get('outputs', [])
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/projects/<project_id>/status')
def get_project_status(project_id):
    """获取项目处理状态"""
    if project_id in processing_status:
        return jsonify(processing_status[project_id])

    if project_id in projects_db:
        return jsonify({
            'stage': projects_db[project_id]['status'],
            'progress': 100 if projects_db[project_id]['status'] == 'completed' else 0,
            'message': '就绪'
        })

    return jsonify({'error': '项目不存在'}), 404


@app.route('/settings')
def settings():
    """设置页面"""
    domains = domain_adapter.list_supported_domains()
    effects = effects_composer.list_templates()

    return render_template('settings.html', domains=domains, effects=effects)


@app.route('/api/settings/domains', methods=['POST'])
def create_custom_domain():
    """创建自定义领域"""
    data = request.json

    try:
        from enhanced_domain_adapter import DomainStyle

        domain_style = DomainStyle(
            name=data['name'],
            description=data['description'],
            color_scheme=data['color_scheme'],
            font_preferences=data['font_preferences'],
            bgm_preferences=data['bgm_preferences'],
            transition_styles=data['transition_styles'],
            effect_styles=data['effect_styles'],
            video_aspect_ratio=data['video_aspect_ratio'],
            typical_duration=tuple(data['typical_duration']),
            energy_level=data['energy_level'],
            visual_style=data['visual_style'],
            target_audience=data['target_audience'],
            trending_elements=data['trending_elements']
        )

        domain_adapter.save_custom_domain(data['name'], domain_style)

        return jsonify({
            'success': True,
            'message': f'自定义领域 "{data["name"]}" 创建成功'
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/api/ai/generate_script', methods=['POST'])
def generate_ai_script():
    """AI脚本生成接口"""
    try:
        data = request.json
        topic = data.get('topic', '')
        style = data.get('style', '书评')
        duration = data.get('duration', 180)
        provider = data.get('provider', 'openai')

        # 在新线程中运行异步函数
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        result = loop.run_until_complete(
            ai_generator.generate_script(topic, style, duration, provider=provider)
        )

        loop.close()

        if result.success:
            return jsonify({
                'success': True,
                'script': result.data,
                'metadata': result.metadata
            })
        else:
            return jsonify({
                'success': False,
                'error': result.error_message
            }), 400

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/ai/generate_images', methods=['POST'])
def generate_ai_images():
    """AI图片生成接口"""
    try:
        data = request.json
        prompts = data.get('prompts', [])
        style = data.get('style', 'artistic')

        if not prompts:
            return jsonify({
                'success': False,
                'error': '请提供图片描述'
            }), 400

        # 异步生成图片
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        results = loop.run_until_complete(
            ai_generator.generate_images(prompts, style)
        )

        loop.close()

        successful_images = [r for r in results if r.success]

        return jsonify({
            'success': True,
            'images': [
                {
                    'path': img.data,
                    'metadata': img.metadata
                } for img in successful_images
            ],
            'total': len(results),
            'successful': len(successful_images)
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/ai/batch_generate', methods=['POST'])
def batch_generate_content():
    """批量AI内容生成接口"""
    try:
        data = request.json

        # 在后台任务中运行
        task_id = str(uuid.uuid4())

        # 启动后台任务
        threading.Thread(
            target=run_batch_generation,
            args=(task_id, data)
        ).start()

        return jsonify({
            'success': True,
            'task_id': task_id,
            'message': '批量生成任务已启动'
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


# ===== 热榜功能 API 路由 =====

@app.route('/trending')
def trending_page():
    """热榜话题页面"""
    return render_template('trending_topics.html')


@app.route('/api/trending/collect', methods=['POST'])
def collect_trending_topics():
    """收集热榜话题"""
    try:
        task_id = str(uuid.uuid4())
        
        # 启动后台任务收集热榜数据
        threading.Thread(
            target=run_trending_collection,
            args=(task_id,)
        ).start()
        
        return jsonify({
            'success': True,
            'task_id': task_id,
            'message': '热榜收集任务已启动'
        })
        
    except Exception as e:
        logger.error(f"启动热榜收集失败: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/trending/topics')
def get_trending_topics():
    """获取热榜话题"""
    try:
        platform = request.args.get('platform', 'all')
        limit = int(request.args.get('limit', 20))
        
        # 获取最新热榜数据
        latest_data = trending_collector.get_latest_topics()
        
        # 计算数据最新的更新时间
        data_timestamp = None
        if latest_data:
            for platform_key, platform_data in latest_data.items():
                if isinstance(platform_data, dict) and 'update_time' in platform_data:
                    update_time = platform_data['update_time']
                    if data_timestamp is None or update_time > data_timestamp:
                        data_timestamp = update_time
        
        if platform == 'all':
            # 返回所有平台数据
            result = latest_data
        else:
            # 返回指定平台数据
            result = {platform: latest_data.get(platform, {})} if platform in latest_data else {}
        
        return jsonify({
            'success': True,
            'data': result,
            'timestamp': data_timestamp or datetime.now().isoformat(),  # 使用实际数据时间戳
            'api_time': datetime.now().isoformat()  # API调用时间
        })
        
    except Exception as e:
        logger.error(f"获取热榜话题失败: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/trending/recommendations')
def get_topic_recommendations():
    """获取主题推荐"""
    try:
        domain = request.args.get('domain')
        limit = int(request.args.get('limit', 10))
        min_score = float(request.args.get('min_score', 0.5))
        
        # 生成推荐结果
        result = recommendation_engine.get_recommendations(
            domain=domain,
            limit=limit,
            min_score=min_score
        )
        
        # 序列化结果
        serialized_result = {
            'recommended_topics': [
                {
                    'topic': {
                        'title': score.topic.title,
                        'platform': score.topic.platform,
                        'rank': score.topic.rank,
                        'hot_score': score.topic.hot_score,
                        'description': score.topic.description,
                        'category': score.topic.category,
                        'keywords': score.topic.keywords
                    },
                    'total_score': round(score.total_score, 3),
                    'sub_scores': {k: round(v, 3) for k, v in score.sub_scores.items()},
                    'recommendation_reason': score.recommendation_reason,
                    'video_potential': score.video_potential,
                    'suggested_angle': score.suggested_angle
                }
                for score in result.recommended_topics
            ],
            'trending_keywords': result.trending_keywords,
            'domain_insights': result.domain_insights,
            'analysis_summary': result.analysis_summary,
            'update_time': result.update_time
        }
        
        return jsonify({
            'success': True,
            'data': serialized_result
        })
        
    except Exception as e:
        logger.error(f"获取主题推荐失败: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/trending/create_project', methods=['POST'])
def create_project_from_trending():
    """基于热榜话题创建项目"""
    try:
        data = request.json
        topic_title = data.get('topic_title')
        suggested_angle = data.get('suggested_angle', '')
        platform = data.get('platform', '')
        
        if not topic_title:
            return jsonify({
                'success': False,
                'error': '话题标题不能为空'
            }), 400
        
        # 创建项目
        project_id = str(uuid.uuid4())
        project_name = f"热榜话题_{topic_title[:20]}"
        
        # 生成初始脚本内容
        script_content = f"""# {topic_title}

## 视频角度
{suggested_angle}

## 内容大纲
1. 话题背景介绍
2. 核心观点分析
3. 深度解读
4. 总结与思考

## 制作说明
- 来源平台: {platform}
- 建议时长: 3-5分钟
- 目标受众: {data.get('target_audience', '大众')}
"""
        
        # 创建项目目录
        project_dir = os.path.join('projects', project_id)
        os.makedirs(project_dir, exist_ok=True)
        
        # 保存脚本文件
        script_path = os.path.join(project_dir, 'script.txt')
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(script_content)
        
        # 创建项目记录
        project_data = {
            'id': project_id,
            'name': project_name,
            'domain': 'trending',  # 标记为热榜话题项目
            'description': f"基于热榜话题「{topic_title}」创建的视频项目",
            'created_at': datetime.now().isoformat(),
            'updated_at': datetime.now().isoformat(),
            'status': 'draft',
            'trending_source': {
                'topic_title': topic_title,
                'platform': platform,
                'suggested_angle': suggested_angle,
                'created_from_trending': True
            },
            'files': {
                'script': {
                    'file_path': script_path,
                    'filename': 'script.txt',
                    'upload_time': datetime.now().isoformat(),
                    'file_size': os.path.getsize(script_path)
                },
                'images': [],
                'audio': []
            },
            'outputs': [],
            'config': {}
        }
        
        projects_db[project_id] = project_data
        project_manager.save_projects()
        
        logger.info(f"基于热榜话题创建项目: {project_name} (ID: {project_id})")
        
        return jsonify({
            'success': True,
            'project_id': project_id,
            'project_name': project_name,
            'message': '项目创建成功'
        })
        
    except Exception as e:
        logger.error(f"基于热榜话题创建项目失败: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


def run_trending_collection(task_id):
    """运行热榜收集任务"""
    try:
        processing_status[task_id] = {
            'stage': 'collecting',
            'progress': 10,
            'message': '正在收集热榜数据...'
        }
        
        socketio.emit('trending_collection_progress', {
            'task_id': task_id,
            'status': processing_status[task_id]
        })
        
        # 执行异步收集
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        processing_status[task_id]['progress'] = 30
        processing_status[task_id]['message'] = '正在抓取各平台数据...'
        socketio.emit('trending_collection_progress', {
            'task_id': task_id,
            'status': processing_status[task_id]
        })
        
        results = loop.run_until_complete(trending_collector.collect_all_topics())
        loop.close()
        
        processing_status[task_id] = {
            'stage': 'completed',
            'progress': 100,
            'message': f'收集完成，获得 {len(results)} 个平台的数据',
            'results': results
        }
        
        socketio.emit('trending_collection_complete', {
            'task_id': task_id,
            'platforms_count': len(results),
            'total_topics': sum(data.total_count for data in results.values())
        })
        
    except Exception as e:
        logger.error(f"热榜收集任务失败: {e}")
        processing_status[task_id] = {
            'stage': 'failed',
            'progress': 0,
            'message': f'收集失败: {str(e)}'
        }
        
        socketio.emit('trending_collection_error', {
            'task_id': task_id,
            'error': str(e)
        })


@app.route('/api/projects/<project_id>/files/<file_type>/<file_id>', methods=['DELETE'])
def delete_project_file_by_id(project_id, file_type, file_id):
    """删除项目中的指定文件"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        project = projects_db[project_id]
        file_id = int(file_id)  # 转换为整数索引

        # 根据文件类型处理删除
        if file_type == 'script':
            if project['files']['script']:
                # 删除物理文件
                file_path = project['files']['script']['file_path']
                if os.path.exists(file_path):
                    os.remove(file_path)

                # 从项目中移除
                project['files']['script'] = None
                message = '脚本文件已删除'
            else:
                return jsonify({'error': '脚本文件不存在'}), 404

        elif file_type in ['images', 'audio', 'bgm', 'videos']:
            file_list = project['files'].get(file_type, [])
            if 0 <= file_id < len(file_list):
                # 删除物理文件
                file_path = file_list[file_id]['file_path']
                if os.path.exists(file_path):
                    os.remove(file_path)

                # 从列表中移除
                removed_file = file_list.pop(file_id)
                message = f'{removed_file["filename"]} 已删除'
            else:
                return jsonify({'error': '文件索引无效'}), 404
        else:
            return jsonify({'error': '不支持的文件类型'}), 400

        # 更新项目
        project['updated_at'] = datetime.now().isoformat()
        project_manager.save_projects()

        return jsonify({
            'success': True,
            'message': message
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/projects/<project_id>/files/script/view')
def view_script_content(project_id):
    """查看脚本文件内容"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        project = projects_db[project_id]

        if not project['files']['script']:
            return jsonify({'error': '脚本文件不存在'}), 404

        script_file = project['files']['script']
        file_path = script_file['file_path']

        if not os.path.exists(file_path):
            return jsonify({'error': '脚本文件已不存在'}), 404

        # 读取文件内容
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except UnicodeDecodeError:
            # 尝试其他编码
            with open(file_path, 'r', encoding='gbk') as f:
                content = f.read()

        return jsonify({
            'success': True,
            'filename': script_file['filename'],
            'content': content,
            'size': script_file.get('size', 0),
            'upload_time': script_file.get('upload_time', '')
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/projects/<project_id>/cancel', methods=['POST'])
def cancel_generation(project_id):
    """取消视频生成任务"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        # 检查任务是否正在运行
        if project_id not in task_control:
            return jsonify({'error': '没有正在运行的任务'}), 400

        project = projects_db[project_id]

        # 设置取消标志
        task_control[project_id]['should_cancel'] = True

        # 更新项目状态
        project['status'] = 'cancelling'
        project['updated_at'] = datetime.now().isoformat()
        project_manager.save_projects()

        # 更新处理状态
        processing_status[project_id] = {
            'stage': 'cancelling',
            'progress': 0,
            'message': '正在取消任务...',
            'cancelled': True
        }

        # 发送取消通知
        socketio.emit('generation_cancelled', {
            'project_id': project_id,
            'message': '任务取消中...'
        })

        return jsonify({
            'success': True,
            'message': '任务取消请求已发送'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# SocketIO事件处理
@socketio.on('connect')
def handle_connect():
    """客户端连接"""
    logger.info(f'客户端连接: {request.sid}')
    emit('connected', {'message': '连接成功'})


@socketio.on('disconnect')
def handle_disconnect():
    """客户端断开连接"""
    logger.info(f'客户端断开: {request.sid}')


@socketio.on('join_project')
def handle_join_project(data):
    """加入项目房间以接收实时更新"""
    project_id = data['project_id']
    session['project_id'] = project_id
    logger.info(f'客户端加入项目: {project_id}')


# 错误处理
@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404


@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500


@app.route('/api/projects/<project_id>/files/images/<int:file_index>/preview')
def preview_project_image(project_id, file_index):
    """预览项目图片"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        project = projects_db[project_id]
        images = project.get('files', {}).get('images', [])
        
        if file_index >= len(images):
            return jsonify({'error': '图片不存在'}), 404

        image_info = images[file_index]
        
        # 获取图片文件路径
        if 'file_path' in image_info:
            image_path = image_info['file_path']
        else:
            # 从上传目录构造路径
            filename = image_info.get('safe_filename', image_info.get('filename', ''))
            image_path = os.path.join('uploads', filename)
        
        if not os.path.exists(image_path):
            return jsonify({'error': '图片文件不存在'}), 404

        # 返回图片文件
        return send_file(image_path, as_attachment=False)
        
    except Exception as e:
        logger.info(f"预览图片失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/projects/<project_id>/files/images/debug', methods=['GET'])
def debug_project_images(project_id):
    """调试项目图片状态"""
    try:
        if project_id not in projects_db:
            return jsonify({'error': '项目不存在'}), 404

        project = projects_db[project_id]
        images = project.get('files', {}).get('images', [])
        
        # 检查物理文件是否存在
        image_status = []
        for i, img in enumerate(images):
            file_path = img.get('file_path', '')
            file_exists = os.path.exists(file_path) if file_path else False
            
            image_status.append({
                'index': i,
                'filename': img.get('filename', 'unknown'),
                'file_path': file_path,
                'file_exists': file_exists,
                'size': img.get('size', 0),
                'upload_time': img.get('upload_time', 'unknown')
            })
        
        return jsonify({
            'project_id': project_id,
            'total_images_in_db': len(images),
            'images_detail': image_status,
            'project_updated_at': project.get('updated_at', 'unknown')
        })

    except Exception as e:
        logger.info(f"调试项目图片失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/projects/<project_id>/files/images/batch_delete', methods=['POST'])
def batch_delete_project_images(project_id):
    """批量删除项目图片"""
    try:
        if project_id not in projects_db:
            logger.info(f"🔍 [批量删除调试] 项目不存在: {project_id}")
            return jsonify({'error': '项目不存在'}), 404

        data = request.get_json()
        image_indices = data.get('image_indices', [])
        
        logger.info(f"🔍 [批量删除调试] 项目ID: {project_id}")
        logger.info(f"🔍 [批量删除调试] 前端发送的索引数组: {image_indices}")
        logger.info(f"🔍 [批量删除调试] 前端选择的图片数量: {len(image_indices)}")
        
        if not image_indices:
            logger.info(f"🔍 [批量删除调试] 错误: 未选择要删除的图片")
            return jsonify({'error': '未选择要删除的图片'}), 400

        project = projects_db[project_id]
        images = project.get('files', {}).get('images', [])
        
        logger.info(f"🔍 [批量删除调试] 后端实际的图片数组长度: {len(images)}")
        logger.info(f"🔍 [批量删除调试] 后端图片文件名列表:")
        for i, img in enumerate(images):
            logger.info(f"    索引 {i}: {img.get('filename', 'unknown')}")
        
        # 验证索引有效性
        invalid_indices = [i for i in image_indices if i >= len(images) or i < 0]
        if invalid_indices:
            logger.info(f"🔍 [批量删除调试] 发现无效索引: {invalid_indices}")
            logger.info(f"🔍 [批量删除调试] 有效索引范围: 0 到 {len(images)-1}")
            return jsonify({'error': f'无效的图片索引: {invalid_indices}'}), 400

        # 按降序排序，从后往前删除，避免索引变化
        sorted_indices = sorted(image_indices, reverse=True)
        deleted_files = []
        
        logger.info(f"🔍 [批量删除调试] 排序后的删除索引: {sorted_indices}")
        
        for index in sorted_indices:
            image_info = images[index]
            filename = image_info.get('filename', '')
            
            logger.info(f"🔍 [批量删除调试] 正在删除索引 {index}: {filename}")
            
            # 删除物理文件
            if 'file_path' in image_info and os.path.exists(image_info['file_path']):
                try:
                    os.remove(image_info['file_path'])
                    logger.info(f"✅ 删除文件: {image_info['file_path']}")
                except Exception as e:
                    logger.info(f"⚠️ 删除文件失败: {e}")
            
            # 从项目中移除
            deleted_file = images.pop(index)
            deleted_files.append(deleted_file.get('filename', ''))

        logger.info(f"🔍 [批量删除调试] 实际删除的文件: {deleted_files}")
        logger.info(f"🔍 [批量删除调试] 删除后剩余图片数量: {len(images)}")

        # 更新项目状态
        project['updated_at'] = datetime.now().isoformat()
        
        # 保存项目
        project_manager.save_projects()
        
        return jsonify({
            'success': True,
            'message': f'成功删除 {len(deleted_files)} 张图片',
            'deleted_files': deleted_files,
            'remaining_count': len(images)
        })

    except Exception as e:
        logger.info(f"🔍 [批量删除调试] 异常: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


# 注册Pipeline Web接口路由
register_pipeline_routes(app, web_interface)
register_socketio_events(socketio, web_interface)

if __name__ == '__main__':
    logger.info("启动视频生成系统 Web UI...")
    logger.info("访问 http://localhost:5000 开始使用")
    logger.info("Pipeline Web接口已注册: /api/projects/*")

    # 开发模式
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)