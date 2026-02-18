#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
配置迁移工具
用于将现有项目配置迁移到新的Pipeline架构
"""

import os
import json
import shutil
import argparse
from typing import Dict, Any, List, Optional
from pathlib import Path
from datetime import datetime

from models import create_project_config_from_dict, ProjectConfig
from pipeline_main import validate_project_config
from logger_config import get_logger

logger = get_logger(__name__)


class ConfigMigrationTool:
    """配置迁移工具类"""

    def __init__(self):
        self.backup_suffix = f"_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    def migrate_legacy_config(self, config_file: str, output_file: Optional[str] = None) -> Dict[str, Any]:
        """
        迁移传统配置文件到Pipeline格式

        Args:
            config_file: 原始配置文件路径
            output_file: 输出文件路径，如果为None则覆盖原文件

        Returns:
            迁移结果字典
        """
        try:
            logger.info(f"开始迁移配置文件: {config_file}")

            # 读取原始配置
            if not os.path.exists(config_file):
                raise FileNotFoundError(f"配置文件不存在: {config_file}")

            with open(config_file, 'r', encoding='utf-8') as f:
                legacy_config = json.load(f)

            # 备份原始配置
            backup_file = config_file + self.backup_suffix + ".json"
            shutil.copy2(config_file, backup_file)
            logger.info(f"原始配置已备份到: {backup_file}")

            # 转换配置格式
            pipeline_config = self._convert_to_pipeline_format(legacy_config, config_file)

            # 验证新配置
            validation_result = validate_project_config(pipeline_config)

            # 保存新配置
            output_path = output_file or config_file
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(pipeline_config, f, indent=2, ensure_ascii=False)

            migration_result = {
                'success': True,
                'original_file': config_file,
                'output_file': output_path,
                'backup_file': backup_file,
                'validation': validation_result,
                'changes_made': self._get_migration_changes(legacy_config, pipeline_config)
            }

            if validation_result['valid']:
                logger.info("✅ 配置迁移成功")
            else:
                logger.warning("⚠️ 配置迁移完成，但存在验证警告")
                for error in validation_result['errors']:
                    logger.warning(f"  - {error}")

            return migration_result

        except Exception as e:
            logger.error(f"配置迁移失败: {e}")
            return {
                'success': False,
                'error': str(e),
                'original_file': config_file
            }

    def _convert_to_pipeline_format(self, legacy_config: Dict[str, Any], config_file: str) -> Dict[str, Any]:
        """将传统配置转换为Pipeline格式"""

        # 推断项目信息
        project_dir = os.path.dirname(os.path.abspath(config_file))
        project_name = legacy_config.get('project_name') or os.path.basename(project_dir)

        # 构造新的配置格式
        pipeline_config = {
            'project_id': legacy_config.get('project_id', f'migrated_{int(datetime.now().timestamp())}'),
            'name': project_name,
            'description': legacy_config.get('description', f'从 {config_file} 迁移的项目'),
            'domain': self._detect_domain(legacy_config),
            'project_dir': project_dir,

            # 目录配置
            'images_folder': legacy_config.get('images_folder', 'images'),
            'audio_folder': legacy_config.get('audio_folder', 'audio'),
            'text_folder': legacy_config.get('text_folder', 'text'),
            'subtitles_folder': legacy_config.get('subtitles_folder', 'subtitles'),
            'output_folder': legacy_config.get('output_folder', 'output'),

            # 处理配置
            'config': self._migrate_processing_config(legacy_config)
        }

        # 处理相对路径到绝对路径的转换
        for folder_key in ['images_folder', 'audio_folder', 'text_folder', 'subtitles_folder', 'output_folder']:
            folder_path = pipeline_config[folder_key]
            if not os.path.isabs(folder_path):
                pipeline_config[folder_key] = os.path.join(project_dir, folder_path)

        return pipeline_config

    def _detect_domain(self, legacy_config: Dict[str, Any]) -> str:
        """检测内容域类型"""
        # 尝试从配置中检测域类型
        if 'domain' in legacy_config:
            return legacy_config['domain']

        # 基于配置内容推断
        config_str = json.dumps(legacy_config, ensure_ascii=False).lower()

        domain_keywords = {
            'gaming': ['游戏', '电竞', 'gaming', 'game'],
            'tech': ['科技', '技术', 'tech', 'technology'],
            'book': ['书评', '读书', 'book', 'review'],
            'history': ['历史', 'history', '古代'],
            'science': ['科学', 'science', '研究']
        }

        for domain, keywords in domain_keywords.items():
            if any(keyword in config_str for keyword in keywords):
                return domain

        return 'tech'  # 默认域

    def _migrate_processing_config(self, legacy_config: Dict[str, Any]) -> Dict[str, Any]:
        """迁移处理配置"""
        processing_config = {}

        # 视频配置
        processing_config.update({
            'video_width': legacy_config.get('video_width', 1080),
            'video_height': legacy_config.get('video_height', 1920),
            'fps': legacy_config.get('fps', 24),
            'quality_preset': legacy_config.get('quality_preset', 'standard'),
            'bitrate': legacy_config.get('bitrate', '5000k')
        })

        # 音频配置
        processing_config.update({
            'use_edge_tts': legacy_config.get('use_edge_tts', False),
            'tts_voice': legacy_config.get('tts_voice', 'zh-CN-YunjianNeural'),
            'tts_rate': legacy_config.get('tts_rate', '-5%'),
            'tts_volume': legacy_config.get('tts_volume', '+0%'),
            'tts_pitch': legacy_config.get('tts_pitch', '+0Hz'),
            'use_pronunciation_fixes': legacy_config.get('use_pronunciation_fixes', False)
        })

        # 字幕配置
        processing_config.update({
            'subtitle_max_line_length': legacy_config.get('subtitle_max_line_length', 25),
            'subtitle_font_size': legacy_config.get('subtitle_font_size', 48),
            'subtitle_position': legacy_config.get('subtitle_position', 0.85),
            'subtitle_bg_opacity': legacy_config.get('subtitle_bg_opacity', 0.7),
            'subtitle_enable_highlights': legacy_config.get('subtitle_enable_highlights', True),
            'subtitle_modern_style': legacy_config.get('subtitle_modern_style', True)
        })

        # BGM配置
        processing_config.update({
            'use_bgm': legacy_config.get('use_bgm', True),
            'bgm_volume': legacy_config.get('bgm_volume', 0.1),
            'original_volume': legacy_config.get('original_volume', 1.0),
            'bgm_fade_duration': legacy_config.get('bgm_fade_duration', 3.0),
            'bgm_loop': legacy_config.get('bgm_loop', True)
        })

        # 特效配置
        processing_config.update({
            'enable_effects': legacy_config.get('enable_effects', True),
            'enable_transitions': legacy_config.get('enable_transitions', True),
            'effects_intensity': legacy_config.get('effects_intensity', 'medium')
        })

        # 性能配置
        processing_config.update({
            'parallel_processing': legacy_config.get('parallel_processing', True),
            'enable_gpu_acceleration': legacy_config.get('enable_gpu_acceleration', False)
        })

        # 保留其他未分类的配置
        for key, value in legacy_config.items():
            if key not in processing_config and not key.endswith('_folder') and key not in [
                'project_id', 'project_name', 'description', 'domain'
            ]:
                processing_config[key] = value

        return processing_config

    def _get_migration_changes(self, legacy_config: Dict[str, Any], pipeline_config: Dict[str, Any]) -> List[str]:
        """获取迁移过程中的变化"""
        changes = []

        # 结构变化
        changes.append("配置结构已重组为Pipeline格式")

        # 新增字段
        new_fields = ['project_id', 'domain', 'description']
        for field in new_fields:
            if field in pipeline_config and field not in legacy_config:
                changes.append(f"新增字段: {field}")

        # 配置整合
        if 'config' in pipeline_config:
            changes.append("处理配置已整合到config字段中")

        # 路径标准化
        changes.append("路径已标准化为绝对路径")

        return changes

    def migrate_projects_database(self, projects_file: str = 'projects.json') -> Dict[str, Any]:
        """迁移项目数据库"""
        try:
            logger.info(f"开始迁移项目数据库: {projects_file}")

            if not os.path.exists(projects_file):
                logger.warning(f"项目数据库文件不存在: {projects_file}")
                return {'success': True, 'message': '没有项目数据库需要迁移'}

            # 备份原始文件
            backup_file = projects_file + self.backup_suffix + ".json"
            shutil.copy2(projects_file, backup_file)
            logger.info(f"项目数据库已备份到: {backup_file}")

            # 读取项目数据
            with open(projects_file, 'r', encoding='utf-8') as f:
                projects_data = json.load(f)

            migrated_count = 0
            migration_errors = []

            # 迁移每个项目
            for project_id, project_data in projects_data.items():
                try:
                    # 为每个项目添加Pipeline兼容信息
                    if 'pipeline_compatible' not in project_data:
                        project_data['pipeline_compatible'] = True
                        project_data['migration_info'] = {
                            'migrated_at': datetime.now().isoformat(),
                            'migration_version': '2.0.0'
                        }
                        migrated_count += 1

                except Exception as e:
                    migration_errors.append(f"项目 {project_id}: {str(e)}")

            # 保存迁移后的数据
            with open(projects_file, 'w', encoding='utf-8') as f:
                json.dump(projects_data, f, indent=2, ensure_ascii=False)

            result = {
                'success': True,
                'migrated_projects': migrated_count,
                'total_projects': len(projects_data),
                'backup_file': backup_file,
                'errors': migration_errors
            }

            if migration_errors:
                logger.warning(f"迁移完成，但有 {len(migration_errors)} 个错误")
            else:
                logger.info(f"✅ 项目数据库迁移成功，共迁移 {migrated_count} 个项目")

            return result

        except Exception as e:
            logger.error(f"项目数据库迁移失败: {e}")
            return {
                'success': False,
                'error': str(e)
            }

    def create_migration_report(self, migration_results: List[Dict[str, Any]], output_file: str = 'migration_report.json'):
        """创建迁移报告"""
        try:
            report = {
                'migration_date': datetime.now().isoformat(),
                'total_migrations': len(migration_results),
                'successful_migrations': len([r for r in migration_results if r.get('success')]),
                'failed_migrations': len([r for r in migration_results if not r.get('success')]),
                'results': migration_results
            }

            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(report, f, indent=2, ensure_ascii=False)

            logger.info(f"迁移报告已保存到: {output_file}")
            return report

        except Exception as e:
            logger.error(f"创建迁移报告失败: {e}")
            return None


def main():
    """命令行工具主函数"""
    parser = argparse.ArgumentParser(description='配置迁移工具')
    parser.add_argument('action', choices=['config', 'projects', 'all'], help='迁移类型')
    parser.add_argument('--config-file', default='config.json', help='配置文件路径')
    parser.add_argument('--projects-file', default='projects.json', help='项目数据库文件路径')
    parser.add_argument('--output', help='输出文件路径')
    parser.add_argument('--report', default='migration_report.json', help='迁移报告文件路径')

    args = parser.parse_args()

    tool = ConfigMigrationTool()
    results = []

    print("🔧 配置迁移工具")
    print("=" * 50)

    if args.action in ['config', 'all']:
        print(f"📄 迁移配置文件: {args.config_file}")
        result = tool.migrate_legacy_config(args.config_file, args.output)
        results.append(result)

        if result['success']:
            print("✅ 配置文件迁移成功")
            if result['validation']['warnings']:
                print("⚠️ 验证警告:")
                for warning in result['validation']['warnings']:
                    print(f"  - {warning}")
        else:
            print(f"❌ 配置文件迁移失败: {result['error']}")

    if args.action in ['projects', 'all']:
        print(f"📊 迁移项目数据库: {args.projects_file}")
        result = tool.migrate_projects_database(args.projects_file)
        results.append(result)

        if result['success']:
            print(f"✅ 项目数据库迁移成功，共迁移 {result.get('migrated_projects', 0)} 个项目")
            if result.get('errors'):
                print("⚠️ 迁移错误:")
                for error in result['errors']:
                    print(f"  - {error}")
        else:
            print(f"❌ 项目数据库迁移失败: {result['error']}")

    # 创建迁移报告
    if results:
        report = tool.create_migration_report(results, args.report)
        if report:
            print(f"📋 迁移报告已保存到: {args.report}")

    print("\n🎉 迁移完成！")


if __name__ == "__main__":
    main()