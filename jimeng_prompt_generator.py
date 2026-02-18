#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
即梦AI Prompt生成器 - 确保视觉一致性的智能模板系统
基于jimeng_prompt_templates.json的高质量prompt模板库
"""

import json
import os
import sys
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from logger_config import get_logger

logger = get_logger(__name__)

@dataclass
class PromptResult:
    """Prompt生成结果"""
    prompt: str
    negative: str
    style_info: Dict[str, Any]
    template_type: str
    consistency_level: str

class JimengPromptGenerator:
    """即梦AI Prompt生成器"""
    
    def __init__(self, template_file: str = "jimeng_prompt_templates.json"):
        """
        初始化Prompt生成器
        
        Args:
            template_file: 模板文件路径
        """
        self.template_file = template_file
        self.templates = {}
        self.load_templates()
    
    def load_templates(self):
        """加载prompt模板"""
        try:
            if not os.path.exists(self.template_file):
                logger.error(f"模板文件不存在: {self.template_file}")
                return
            
            with open(self.template_file, 'r', encoding='utf-8') as f:
                self.templates = json.load(f)
            
            logger.info(f"✅ 成功加载即梦AI模板库: {self.template_file}")
            logger.info(f"📚 包含 {len(self.templates.get('base_templates', {}))} 个系列模板")
            
        except Exception as e:
            logger.error(f"❌ 加载模板文件失败: {e}")
            self.templates = {}
    
    def get_available_series(self) -> List[str]:
        """获取可用的系列模板"""
        return list(self.templates.get('base_templates', {}).keys())
    
    def get_series_templates(self, series_name: str) -> List[str]:
        """获取指定系列的模板类型"""
        series = self.templates.get('base_templates', {}).get(series_name, {})
        return list(series.get('templates', {}).keys())
    
    def generate_prompt(self, 
                       series_name: str,
                       template_type: str,
                       variables: Dict[str, str] = None,
                       custom_elements: List[str] = None) -> PromptResult:
        """
        生成一致性prompt
        
        Args:
            series_name: 系列名称 (如 'book_review_series')
            template_type: 模板类型 (如 'book_cover')
            variables: 变量替换字典 (如 {'book_title': '思考快与慢'})
            custom_elements: 自定义元素列表
            
        Returns:
            PromptResult对象
        """
        try:
            # 获取系列模板
            series = self.templates.get('base_templates', {}).get(series_name)
            if not series:
                raise ValueError(f"系列模板不存在: {series_name}")
            
            # 获取具体模板
            template = series.get('templates', {}).get(template_type)
            if not template:
                raise ValueError(f"模板类型不存在: {template_type}")
            
            # 基础prompt
            prompt = template['prompt']
            negative = template['negative']
            
            # 变量替换
            if variables:
                for key, value in variables.items():
                    placeholder = f"{{{key}}}"
                    prompt = prompt.replace(placeholder, value)
            
            # 添加自定义元素
            if custom_elements:
                custom_text = ", ".join(custom_elements)
                prompt += f", {custom_text}"
            
            # 风格信息
            style_info = {
                'series': series_name,
                'style_anchor': series.get('style_anchor', ''),
                'color_palette': series.get('color_palette', ''),
                'description': series.get('description', '')
            }
            
            return PromptResult(
                prompt=prompt,
                negative=negative,
                style_info=style_info,
                template_type=template_type,
                consistency_level='high'
            )
            
        except Exception as e:
            logger.error(f"❌ 生成prompt失败: {e}")
            return PromptResult(
                prompt="",
                negative="",
                style_info={},
                template_type="",
                consistency_level='low'
            )
    
    def generate_series_batch(self, 
                             series_name: str,
                             content_list: List[Dict[str, Any]]) -> List[PromptResult]:
        """
        批量生成同系列prompt，确保视觉一致性
        
        Args:
            series_name: 系列名称
            content_list: 内容列表，每项包含template_type和variables
            
        Returns:
            PromptResult列表
        """
        results = []
        
        for content in content_list:
            template_type = content.get('template_type')
            variables = content.get('variables', {})
            custom_elements = content.get('custom_elements', [])
            
            result = self.generate_prompt(
                series_name=series_name,
                template_type=template_type,
                variables=variables,
                custom_elements=custom_elements
            )
            results.append(result)
        
        logger.info(f"✅ 批量生成 {len(results)} 个一致性prompt")
        return results
    
    def create_custom_series(self,
                           series_name: str,
                           style_anchor: str,
                           color_palette: str,
                           template_configs: Dict[str, Dict[str, str]]) -> bool:
        """
        创建自定义系列模板
        
        Args:
            series_name: 新系列名称
            style_anchor: 风格锚点描述
            color_palette: 调色板描述
            template_configs: 模板配置字典
            
        Returns:
            创建成功返回True
        """
        try:
            # 创建新系列结构
            new_series = {
                'description': f'自定义系列 - {series_name}',
                'style_anchor': style_anchor,
                'color_palette': color_palette,
                'templates': template_configs
            }
            
            # 添加到模板库
            if 'base_templates' not in self.templates:
                self.templates['base_templates'] = {}
            
            self.templates['base_templates'][series_name] = new_series
            
            # 保存到文件
            self.save_templates()
            
            logger.info(f"✅ 成功创建自定义系列: {series_name}")
            return True
            
        except Exception as e:
            logger.error(f"❌ 创建自定义系列失败: {e}")
            return False
    
    def save_templates(self):
        """保存模板到文件"""
        try:
            with open(self.template_file, 'w', encoding='utf-8') as f:
                json.dump(self.templates, f, ensure_ascii=False, indent=2)
            logger.info(f"✅ 模板已保存到 {self.template_file}")
        except Exception as e:
            logger.error(f"❌ 保存模板失败: {e}")
    
    def get_consistency_guidelines(self) -> Dict[str, Any]:
        """获取一致性指南"""
        return self.templates.get('consistency_guidelines', {})
    
    def get_optimization_tips(self) -> Dict[str, Any]:
        """获取prompt优化技巧"""
        return self.templates.get('prompt_optimization', {})
    
    def validate_prompt_consistency(self, prompts: List[str]) -> Dict[str, Any]:
        """
        验证prompt一致性
        
        Args:
            prompts: prompt列表
            
        Returns:
            一致性分析结果
        """
        analysis = {
            'total_prompts': len(prompts),
            'consistency_score': 0,
            'issues': [],
            'suggestions': []
        }
        
        if len(prompts) < 2:
            analysis['consistency_score'] = 100
            return analysis
        
        # 检查风格一致性
        style_keywords = []
        for prompt in prompts:
            # 简单的风格关键词提取
            if '风格' in prompt:
                style_part = prompt.split('风格')[0].split(',')[-1].strip()
                style_keywords.append(style_part)
        
        # 计算一致性分数
        if style_keywords:
            unique_styles = set(style_keywords)
            if len(unique_styles) == 1:
                analysis['consistency_score'] += 40
            elif len(unique_styles) <= len(style_keywords) * 0.3:
                analysis['consistency_score'] += 20
            else:
                analysis['issues'].append('检测到多种不同的风格描述')
        
        # 检查质量要求一致性
        quality_keywords = ['8K', '4K', '高分辨率', '专业摄影', '高级质感']
        quality_consistency = 0
        for keyword in quality_keywords:
            prompt_has_keyword = [keyword in prompt for prompt in prompts]
            if all(prompt_has_keyword) or not any(prompt_has_keyword):
                quality_consistency += 1
        
        analysis['consistency_score'] += (quality_consistency / len(quality_keywords)) * 30
        
        # 检查色彩描述一致性
        color_keywords = ['蓝色', '金色', '黑色', '白色', '红色', '绿色']
        has_consistent_colors = False
        for keyword in color_keywords:
            prompt_has_color = [keyword in prompt for prompt in prompts]
            if sum(prompt_has_color) >= len(prompts) * 0.8:  # 80%以上包含同一颜色
                has_consistent_colors = True
                break
        
        if has_consistent_colors:
            analysis['consistency_score'] += 30
        else:
            analysis['issues'].append('色彩描述不够一致')
        
        # 提供建议
        if analysis['consistency_score'] < 70:
            analysis['suggestions'].extend([
                '建议使用统一的风格前缀',
                '统一质量要求描述',
                '固定色彩调色板',
                '使用模板生成器确保一致性'
            ])
        
        return analysis

def demo_usage():
    """示例用法"""
    print("🎨 即梦AI Prompt生成器 演示")
    print("=" * 50)
    
    # 初始化生成器
    generator = JimengPromptGenerator()
    
    # 查看可用系列
    series_list = generator.get_available_series()
    print(f"📚 可用系列: {series_list}")
    
    # 生成单个prompt
    result = generator.generate_prompt(
        series_name='book_review_series',
        template_type='book_cover',
        variables={'book_title': '思考，快与慢'},
        custom_elements=['诺贝尔奖标识']
    )
    
    print(f"\n📝 生成的Prompt:")
    print(f"正面: {result.prompt}")
    print(f"负面: {result.negative}")
    print(f"风格: {result.style_info['style_anchor']}")
    
    # 批量生成示例
    content_list = [
        {
            'template_type': 'book_cover',
            'variables': {'book_title': '思考，快与慢'},
            'custom_elements': ['诺贝尔奖标识']
        },
        {
            'template_type': 'author_portrait',
            'variables': {'author_name': '丹尼尔·卡内曼'},
            'custom_elements': ['心理学家']
        },
        {
            'template_type': 'concept_illustration',
            'variables': {'concept': '行为经济学'},
            'custom_elements': ['决策理论']
        }
    ]
    
    batch_results = generator.generate_series_batch('book_review_series', content_list)
    print(f"\n📦 批量生成 {len(batch_results)} 个一致性prompt")
    
    # 一致性验证
    prompts = [result.prompt for result in batch_results]
    consistency = generator.validate_prompt_consistency(prompts)
    print(f"\n📊 一致性分析:")
    print(f"一致性得分: {consistency['consistency_score']:.1f}/100")
    if consistency['issues']:
        print(f"发现问题: {consistency['issues']}")
    if consistency['suggestions']:
        print(f"改进建议: {consistency['suggestions']}")

if __name__ == "__main__":
    demo_usage()