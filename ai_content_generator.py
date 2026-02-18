#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
AI内容生成集成模块
集成多种AI工具进行自动化内容生成
"""

import os
import json
import time
import requests
import asyncio
import traceback
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod
import openai
from anthropic import Anthropic
import base64
from PIL import Image
import io
from logger_config import get_logger

logger = get_logger(__name__)

# 在现有导入后添加
try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False
    logger.warning("警告: google-generativeai未安装，Gemini功能将不可用")

try:
    from google.cloud import aiplatform
    from google.auth import default
    HAS_GOOGLE_CLOUD = True
except ImportError:
    HAS_GOOGLE_CLOUD = False
    logger.warning("警告: google-cloud-aiplatform未安装，Imagen4功能将不可用")

import hashlib
import hmac
import urllib.parse
from datetime import datetime


@dataclass
class ContentRequest:
    """内容生成请求"""
    content_type: str  # 'script', 'image', 'avatar', 'thumbnail'
    topic: str
    style: str
    requirements: Dict[str, Any]
    additional_params: Dict[str, Any] = None


@dataclass
class GeneratedContent:
    """生成的内容"""
    content_type: str
    data: Any  # 可能是文本、图片路径、视频路径等
    metadata: Dict[str, Any]
    success: bool
    error_message: Optional[str] = None


class BaseAIProvider(ABC):
    """AI服务提供商基类"""

    def __init__(self, api_key: str, config: Dict[str, Any] = None):
        self.api_key = api_key
        self.config = config or {}

    @abstractmethod
    async def generate_content(self, request: ContentRequest) -> GeneratedContent:
        """生成内容"""
        pass

class GeminiProvider(BaseAIProvider):
    """Google Gemini 服务提供商"""

    def __init__(self, api_key: str, config: Dict[str, Any] = None):
        super().__init__(api_key, config)
        logger.debug(f"🔧 [GeminiProvider] 初始化中...")
        logger.info(f"✅ [GeminiProvider] 使用REST API方式初始化成功")

    async def generate_content(self, request: ContentRequest) -> GeneratedContent:
        """使用Gemini REST API生成内容"""

        try:
            if request.content_type == 'script':
                return await self._generate_script_gemini(request)
            elif request.content_type == 'analysis':
                return await self._analyze_content_gemini(request)
            else:
                return GeneratedContent(
                    content_type=request.content_type,
                    data=None,
                    metadata={},
                    success=False,
                    error_message=f"不支持的内容类型: {request.content_type}"
                )
        except Exception as e:
            return GeneratedContent(
                content_type=request.content_type,
                data=None,
                metadata={},
                success=False,
                error_message=str(e)
            )

    async def _generate_script_gemini(self, request: ContentRequest) -> GeneratedContent:
        """使用Gemini生成脚本"""
        logger.info(f"🤖 [Gemini] 开始生成脚本 - 主题: {request.topic}, 风格: {request.style}")
        
        prompt = self._build_gemini_script_prompt(request)
        logger.debug(f"📝 [Gemini] 生成的提示词长度: {len(prompt)} 字符")
        logger.debug(f"📝 [Gemini] 提示词内容: {prompt[:200]}...")

        try:
            logger.info(f"🔄 [Gemini] 正在调用API...")
            
            # 构建REST API请求
            model_name = self.config.get('model', 'gemini-2.5-flash')
            api_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            
            headers = {
                'x-goog-api-key': self.api_key,
                'Content-Type': 'application/json'
            }
            
            # 构建请求数据
            request_data = {
                "contents": [
                    {
                        "parts": [
                            {
                                "text": prompt
                            }
                        ]
                    }
                ],
                "generationConfig": {
                    "temperature": self.config.get('temperature', 0.7),
                    "topP": 0.8,
                    "topK": 40,
                    "maxOutputTokens": self.config.get('max_tokens', 2000),
                    "thinkingConfig": {
                        "thinkingBudget": 0  # 禁用思维模式以避免安全过滤
                    }
                },
                "safetySettings": [
                    {
                        "category": "HARM_CATEGORY_HARASSMENT",
                        "threshold": "BLOCK_NONE"
                    },
                    {
                        "category": "HARM_CATEGORY_HATE_SPEECH",
                        "threshold": "BLOCK_NONE"
                    },
                    {
                        "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                        "threshold": "BLOCK_NONE"
                    },
                    {
                        "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                        "threshold": "BLOCK_NONE"
                    }
                ]
            }
            
            # 使用重试机制
            max_retries = 3
            retry_delay = 2
            response = None
            
            for attempt in range(max_retries):
                try:
                    logger.debug(f"🎯 [Gemini] 尝试第 {attempt + 1}/{max_retries} 次调用")
                    
                    # 使用 requests 进行同步调用
                    response = requests.post(
                        api_url,
                        headers=headers,
                        json=request_data,
                        timeout=30
                    )
                    
                    if response.status_code == 200:
                        logger.info(f"✅ [Gemini] REST API调用成功 (尝试 {attempt + 1})")
                        break
                    else:
                        raise Exception(f"API请求失败: {response.status_code} - {response.text}")
                    
                except Exception as retry_error:
                    logger.warning(f"⚠️  [Gemini] 第 {attempt + 1} 次尝试失败: {str(retry_error)}")
                    if attempt < max_retries - 1:
                        logger.info(f"🔄 [Gemini] {retry_delay} 秒后重试...")
                        await asyncio.sleep(retry_delay)
                        retry_delay *= 2  # 指数退避
                    else:
                        raise retry_error
            
            # 解析响应
            response_data = response.json()
            
            # 检查是否被安全过滤器阻止
            if 'candidates' not in response_data or not response_data['candidates']:
                error_msg = f"Gemini安全过滤器阻止了'{request.topic}'内容生成，建议切换到 OpenAI 提供商"
                logger.error(f"🔒 [Gemini] {error_msg}")
                return GeneratedContent(
                    content_type='script',
                    data=None,
                    metadata={'error': 'safety_filter', 'suggested_fallback': ['openai']},
                    success=False,
                    error_message=error_msg
                )
            
            candidate = response_data['candidates'][0]
            if candidate.get('finishReason') == 'SAFETY':
                error_msg = f"Gemini安全过滤器阻止了'{request.topic}'内容生成，建议切换到 OpenAI 提供商"
                logger.error(f"🔒 [Gemini] {error_msg}")
                return GeneratedContent(
                    content_type='script',
                    data=None,
                    metadata={'error': 'safety_filter', 'suggested_fallback': ['openai']},
                    success=False,
                    error_message=error_msg
                )
                
            script_content = candidate['content']['parts'][0]['text']
            logger.info(f"📄 [Gemini] 生成脚本长度: {len(script_content)} 字符")
            logger.debug(f"📄 [Gemini] 脚本内容预览: {script_content[:200]}...")

            parsed_script = self._parse_script_structure(script_content)
            logger.info(f"🎯 [Gemini] 脚本解析完成 - 包含 {len([k for k, v in parsed_script.items() if v and k != 'full_text'])} 个结构化部分")

            return GeneratedContent(
                content_type='script',
                data=parsed_script,
                metadata={
                    'original_text': script_content,
                    'word_count': len(script_content),
                    'estimated_duration': len(script_content) * 0.008
                },
                success=True
            )

        except Exception as e:
            logger.error(f"❌ [Gemini] 脚本生成失败: {str(e)}")
            logger.debug(f"❌ [Gemini] 详细错误信息: {e.__class__.__name__}: {str(e)}")
            return GeneratedContent(
                content_type='script',
                data=None,
                metadata={},
                success=False,
                error_message=f"Gemini脚本生成失败: {str(e)}"
            )

    async def _analyze_content_gemini(self, request: ContentRequest) -> GeneratedContent:
        """使用Gemini分析内容"""
        try:
            text = request.requirements.get('text', '')
            analysis_type = request.requirements.get('analysis_type', 'general')

            prompt = f"""
请分析以下内容并提供{analysis_type}分析：

内容：{text}

请提供：
1. 内容主题和关键词
2. 情感色彩分析
3. 适合的视觉风格建议
4. 推荐的配色方案
"""

            # 使用REST API调用
            model_name = self.config.get('model', 'gemini-2.5-flash')
            api_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            
            headers = {
                'x-goog-api-key': self.api_key,
                'Content-Type': 'application/json'
            }
            
            request_data = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": self.config.get('temperature', 0.7),
                    "thinkingConfig": {"thinkingBudget": 0}
                },
                "safetySettings": [
                    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"}
                ]
            }
            
            response = requests.post(api_url, headers=headers, json=request_data, timeout=30)
            
            if response.status_code != 200:
                raise Exception(f"API请求失败: {response.status_code} - {response.text}")
                
            response_data = response.json()
            
            # 检查是否被安全过滤器阻止
            if 'candidates' not in response_data or not response_data['candidates']:
                error_msg = "Gemini安全过滤器阻止了分析内容生成，请尝试修改分析内容"
                logger.error(f"🔒 [Gemini] {error_msg}")
                return GeneratedContent(
                    content_type='analysis',
                    data=None,
                    metadata={'error': 'safety_filter'},
                    success=False,
                    error_message=error_msg
                )
            
            candidate = response_data['candidates'][0]
            if candidate.get('finishReason') == 'SAFETY':
                error_msg = "Gemini安全过滤器阻止了分析内容生成，请尝试修改分析内容"
                logger.error(f"🔒 [Gemini] {error_msg}")
                return GeneratedContent(
                    content_type='analysis',
                    data=None,
                    metadata={'error': 'safety_filter'},
                    success=False,
                    error_message=error_msg
                )
                
            analysis_result = candidate['content']['parts'][0]['text']

            return GeneratedContent(
                content_type='analysis',
                data={'analysis': analysis_result},
                metadata={
                    'text_length': len(text),
                    'analysis_type': analysis_type
                },
                success=True
            )

        except Exception as e:
            return GeneratedContent(
                content_type='analysis',
                data=None,
                metadata={},
                success=False,
                error_message=f"Gemini内容分析失败: {str(e)}"
            )

    def _build_gemini_script_prompt(self, request: ContentRequest) -> str:
        """构建Gemini脚本生成的prompt"""
        topic = request.topic
        style = request.style
        duration = request.requirements.get('duration', 180)
        audience = request.requirements.get('audience', '年轻人')

        # 对医学相关主题使用更温和的表述
        topic_safe = topic.replace("临床医学", "医学科普").replace("医学", "健康知识")
        
        prompt = f"""
请为"{topic_safe}"创作一个{style}风格的科普教育视频脚本。这是用于教育和学习目的的正面健康科普内容。

要求：
- 视频时长: {duration}秒左右
- 目标观众: {audience}
- 风格: {style}
- 结构清晰，包含吸引人的开头、充实的内容和有力的结尾
- 内容专业准确，适合教育传播
- 重点在于健康科普和教育价值

请按以下格式输出：

[开头-吸引注意] (0-10秒)
具体开头内容...

[主体内容] (10-{duration - 20}秒)
核心内容介绍...

[结尾-行动号召] ({duration - 20}-{duration}秒)
结尾和引导内容...

脚本要求：
1. 语言生动有趣，适合{audience}
2. 节奏紧凑，信息密度适中
3. 包含适当的停顿和重点强调
4. 结尾要有订阅、关注等行动号召
"""
        return prompt

    def _parse_script_structure(self, script_content: str) -> Dict[str, Any]:
        """解析脚本结构"""
        sections = {
            'opening': '',
            'main_content': '',
            'closing': '',
            'full_text': script_content
        }

        lines = script_content.split('\n')
        current_section = 'main_content'

        for line in lines:
            line = line.strip()
            if '[开头' in line or '[hook' in line.lower():
                current_section = 'opening'
            elif '[主体' in line or '[main' in line.lower():
                current_section = 'main_content'
            elif '[结尾' in line or '[closing' in line.lower():
                current_section = 'closing'
            elif line and not line.startswith('['):
                sections[current_section] += line + '\n'

        return sections


class OpenAIProvider(BaseAIProvider):
    """OpenAI GPT 服务提供商"""

    def __init__(self, api_key: str, config: Dict[str, Any] = None):
        super().__init__(api_key, config)
        openai.api_key = api_key
        self.client = openai.OpenAI(api_key=api_key)

    async def generate_content(self, request: ContentRequest) -> GeneratedContent:
        """使用GPT生成内容"""
        try:
            if request.content_type == 'script':
                return await self._generate_script(request)
            elif request.content_type == 'image_prompt':
                return await self._generate_image_prompt(request)
            elif request.content_type == 'image':
                return await self._generate_image_dalle(request)
            else:
                return GeneratedContent(
                    content_type=request.content_type,
                    data=None,
                    metadata={},
                    success=False,
                    error_message=f"不支持的内容类型: {request.content_type}"
                )
        except Exception as e:
            return GeneratedContent(
                content_type=request.content_type,
                data=None,
                metadata={},
                success=False,
                error_message=str(e)
            )

    async def _generate_script(self, request: ContentRequest) -> GeneratedContent:
        """生成视频脚本"""
        # 构建prompt
        prompt = self._build_script_prompt(request)

        try:
            response = self.client.chat.completions.create(
                model=self.config.get('model', 'gpt-4'),
                messages=[
                    {"role": "system", "content": "你是一个专业的视频内容创作者，擅长创作吸引人的视频脚本。"},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=self.config.get('max_tokens', 2000),
                temperature=self.config.get('temperature', 0.7)
            )

            script_content = response.choices[0].message.content

            # 解析脚本结构
            parsed_script = self._parse_script_structure(script_content)

            return GeneratedContent(
                content_type='script',
                data=parsed_script,
                metadata={
                    'original_text': script_content,
                    'word_count': len(script_content),
                    'estimated_duration': len(script_content) * 0.008  # 约8秒/100字
                },
                success=True
            )

        except Exception as e:
            return GeneratedContent(
                content_type='script',
                data=None,
                metadata={},
                success=False,
                error_message=f"GPT脚本生成失败: {str(e)}"
            )

    async def _generate_image_dalle(self, request: ContentRequest) -> GeneratedContent:
        """使用DALL-E生成图片"""
        try:
            prompt = request.requirements.get('prompt', '')
            size = request.requirements.get('size', '1024x1024')
            quality = request.requirements.get('quality', 'standard')

            response = self.client.images.generate(
                model="dall-e-3",
                prompt=prompt,
                size=size,
                quality=quality,
                n=1
            )

            image_url = response.data[0].url

            # 下载图片
            image_path = await self._download_image(image_url, request.topic)

            return GeneratedContent(
                content_type='image',
                data=image_path,
                metadata={
                    'prompt': prompt,
                    'size': size,
                    'url': image_url
                },
                success=True
            )

        except Exception as e:
            return GeneratedContent(
                content_type='image',
                data=None,
                metadata={},
                success=False,
                error_message=f"DALL-E图片生成失败: {str(e)}"
            )

    def _build_script_prompt(self, request: ContentRequest) -> str:
        """构建脚本生成的prompt"""
        topic = request.topic
        style = request.style
        duration = request.requirements.get('duration', 180)  # 默认3分钟
        audience = request.requirements.get('audience', '年轻人')

        prompt = f"""
请为"{topic}"创作一个{style}风格的视频脚本。

要求：
- 视频时长: {duration}秒左右
- 目标观众: {audience}
- 风格: {style}
- 结构清晰，包含吸引人的开头、充实的内容和有力的结尾

请按以下格式输出：

[开头-吸引注意] (0-10秒)
具体开头内容...

[主体内容] (10-{duration - 20}秒)
核心内容介绍...

[结尾-行动号召] ({duration - 20}-{duration}秒)
结尾和引导内容...

脚本要求：
1. 语言生动有趣，适合{audience}
2. 节奏紧凑，信息密度适中
3. 包含适当的停顿和重点强调
4. 结尾要有订阅、关注等行动号召
"""
        return prompt

    def _parse_script_structure(self, script_content: str) -> Dict[str, Any]:
        """解析脚本结构"""
        sections = {
            'opening': '',
            'main_content': '',
            'closing': '',
            'full_text': script_content
        }

        # 简单的结构解析
        lines = script_content.split('\n')
        current_section = 'main_content'

        for line in lines:
            line = line.strip()
            if '[开头' in line or '[hook' in line.lower():
                current_section = 'opening'
            elif '[主体' in line or '[main' in line.lower():
                current_section = 'main_content'
            elif '[结尾' in line or '[closing' in line.lower():
                current_section = 'closing'
            elif line and not line.startswith('['):
                sections[current_section] += line + '\n'

        return sections


class AnthropicProvider(BaseAIProvider):
    """Anthropic Claude 服务提供商"""

    def __init__(self, api_key: str, config: Dict[str, Any] = None):
        super().__init__(api_key, config)
        self.client = Anthropic(api_key=api_key)

    async def generate_content(self, request: ContentRequest) -> GeneratedContent:
        """使用Claude生成内容"""
        try:
            if request.content_type == 'script':
                return await self._generate_script_claude(request)
            elif request.content_type == 'analysis':
                return await self._analyze_content(request)
            else:
                return GeneratedContent(
                    content_type=request.content_type,
                    data=None,
                    metadata={},
                    success=False,
                    error_message=f"不支持的内容类型: {request.content_type}"
                )
        except Exception as e:
            return GeneratedContent(
                content_type=request.content_type,
                data=None,
                metadata={},
                success=False,
                error_message=str(e)
            )

    async def _generate_script_claude(self, request: ContentRequest) -> GeneratedContent:
        """使用Claude生成脚本"""
        prompt = self._build_claude_script_prompt(request)

        try:
            message = self.client.messages.create(
                model=self.config.get('model', 'claude-3-sonnet-20240229'),
                max_tokens=self.config.get('max_tokens', 2000),
                temperature=self.config.get('temperature', 0.7),
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )

            script_content = message.content[0].text
            parsed_script = self._parse_script_structure(script_content)

            return GeneratedContent(
                content_type='script',
                data=parsed_script,
                metadata={
                    'original_text': script_content,
                    'word_count': len(script_content),
                    'estimated_duration': len(script_content) * 0.008
                },
                success=True
            )

        except Exception as e:
            return GeneratedContent(
                content_type='script',
                data=None,
                metadata={},
                success=False,
                error_message=f"Claude脚本生成失败: {str(e)}"
            )


class StableDiffusionProvider(BaseAIProvider):
    """Stable Diffusion 图片生成服务"""

    def __init__(self, api_key: str, config: Dict[str, Any] = None):
        super().__init__(api_key, config)
        self.base_url = config.get('base_url', 'https://api.stability.ai/v1/generation')

    async def generate_content(self, request: ContentRequest) -> GeneratedContent:
        """生成图片"""
        if request.content_type != 'image':
            return GeneratedContent(
                content_type=request.content_type,
                data=None,
                metadata={},
                success=False,
                error_message="仅支持图片生成"
            )

        return await self._generate_image_sd(request)

    async def _generate_image_sd(self, request: ContentRequest) -> GeneratedContent:
        """使用Stable Diffusion生成图片"""
        try:
            prompt = request.requirements.get('prompt', '')
            negative_prompt = request.requirements.get('negative_prompt', 'blurry, low quality')
            width = request.requirements.get('width', 1024)
            height = request.requirements.get('height', 1024)
            steps = request.requirements.get('steps', 30)

            headers = {
                'Authorization': f'Bearer {self.api_key}',
                'Content-Type': 'application/json'
            }

            data = {
                'text_prompts': [
                    {'text': prompt, 'weight': 1.0},
                    {'text': negative_prompt, 'weight': -1.0}
                ],
                'cfg_scale': 7,
                'width': width,
                'height': height,
                'steps': steps,
                'samples': 1
            }

            response = requests.post(
                f"{self.base_url}/stable-diffusion-xl-1024-v1-0/text-to-image",
                headers=headers,
                json=data
            )

            if response.status_code == 200:
                result = response.json()
                image_data = base64.b64decode(result['artifacts'][0]['base64'])

                # 保存图片
                image_path = await self._save_generated_image(image_data, request.topic)

                return GeneratedContent(
                    content_type='image',
                    data=image_path,
                    metadata={
                        'prompt': prompt,
                        'size': f"{width}x{height}",
                        'steps': steps
                    },
                    success=True
                )
            else:
                return GeneratedContent(
                    content_type='image',
                    data=None,
                    metadata={},
                    success=False,
                    error_message=f"SD生成失败: {response.text}"
                )

        except Exception as e:
            return GeneratedContent(
                content_type='image',
                data=None,
                metadata={},
                success=False,
                error_message=f"SD图片生成失败: {str(e)}"
            )


class Imagen4Provider(BaseAIProvider):
    """Google Imagen4 图像生成服务"""

    def __init__(self, api_key: str, config: Dict[str, Any] = None):
        super().__init__(api_key, config)
        self.project_id = config.get('project_id')
        self.region = config.get('region', 'us-central1')
        self.model = config.get('model', 'imagen-3.0-generate-001')
        
        if HAS_GOOGLE_CLOUD and self.project_id:
            try:
                aiplatform.init(project=self.project_id, location=self.region)
                logger.info("✅ Google Cloud AI Platform已初始化")
            except Exception as e:
                logger.error(f"❌ Google Cloud AI Platform初始化失败: {e}")

    async def generate_content(self, request: ContentRequest) -> GeneratedContent:
        """使用Imagen4生成图片"""
        if request.content_type != 'image':
            return GeneratedContent(
                content_type=request.content_type,
                data=None,
                metadata={},
                success=False,
                error_message="仅支持图像生成"
            )

        if not HAS_GOOGLE_CLOUD or not self.project_id:
            return GeneratedContent(
                content_type='image',
                data=None,
                metadata={},
                success=False,
                error_message="Google Cloud SDK不可用或项目ID未配置"
            )

        try:
            prompt = request.requirements.get('prompt', '')
            size = request.requirements.get('size', self.config.get('default_size', '1024x1024'))
            negative_prompt = request.requirements.get('negative_prompt', '')
            safety_filter = self.config.get('safety_filter', 'strict')

            # 构建请求参数
            generation_params = {
                'prompt': prompt,
                'output_mime_type': 'image/png',
                'aspect_ratio': self._convert_size_to_aspect_ratio(size),
                'safety_filter_level': safety_filter,
                'person_generation': 'allow_adult'
            }
            
            if negative_prompt:
                generation_params['negative_prompt'] = negative_prompt

            # 调用Imagen4 API
            endpoint_name = f"projects/{self.project_id}/locations/{self.region}/publishers/google/models/{self.model}"
            
            headers = {
                'Authorization': f'Bearer {self.api_key}',
                'Content-Type': 'application/json'
            }
            
            data = {
                'instances': [generation_params],
                'parameters': {}
            }

            response = requests.post(
                f"https://{self.region}-aiplatform.googleapis.com/v1/{endpoint_name}:predict",
                headers=headers,
                json=data,
                timeout=120
            )

            if response.status_code == 200:
                result = response.json()
                if 'predictions' in result and len(result['predictions']) > 0:
                    # 获取生成的图像数据
                    image_data = result['predictions'][0].get('bytesBase64Encoded', '')
                    if image_data:
                        # 保存图像
                        image_path = await self._save_image_from_base64(image_data, prompt)
                        
                        return GeneratedContent(
                            content_type='image',
                            data=image_path,
                            metadata={
                                'prompt': prompt,
                                'size': size,
                                'model': self.model,
                                'provider': 'imagen4',
                                'generation_time': time.time()
                            },
                            success=True
                        )
                else:
                    return GeneratedContent(
                        content_type='image',
                        data=None,
                        metadata={},
                        success=False,
                        error_message="Imagen4返回结果为空"
                    )
            else:
                error_msg = f"Imagen4 API调用失败: {response.status_code} - {response.text}"
                logger.error(error_msg)
                return GeneratedContent(
                    content_type='image',
                    data=None,
                    metadata={},
                    success=False,
                    error_message=error_msg
                )

        except Exception as e:
            error_msg = f"Imagen4图片生成失败: {str(e)}"
            logger.error(error_msg)
            return GeneratedContent(
                content_type='image',
                data=None,
                metadata={},
                success=False,
                error_message=error_msg
            )

    def _convert_size_to_aspect_ratio(self, size: str) -> str:
        """将尺寸转换为宽高比"""
        size_mapping = {
            '1024x1024': '1:1',
            '1024x1792': '9:16',
            '1792x1024': '16:9',
            '1152x896': '9:7',
            '896x1152': '7:9'
        }
        return size_mapping.get(size, '1:1')

    async def _save_image_from_base64(self, base64_data: str, prompt: str) -> str:
        """从base64数据保存图像"""
        try:
            # 解码base64数据
            image_data = base64.b64decode(base64_data)
            
            # 创建保存目录
            save_dir = "generated_content/images"
            os.makedirs(save_dir, exist_ok=True)
            
            # 生成文件名
            timestamp = int(time.time())
            safe_prompt = "".join(c for c in prompt[:30] if c.isalnum() or c in (' ', '-', '_')).rstrip()
            filename = f"imagen4_{timestamp}_{safe_prompt}.png"
            filepath = os.path.join(save_dir, filename)
            
            # 保存图像
            with open(filepath, 'wb') as f:
                f.write(image_data)
            
            logger.info(f"✅ Imagen4图像已保存: {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"❌ 保存Imagen4图像失败: {e}")
            raise


class JimengProvider(BaseAIProvider):
    """抖音即梦 图像生成服务"""

    def __init__(self, api_key: str, config: Dict[str, Any] = None):
        super().__init__(api_key, config)
        self.api_secret = config.get('api_secret')
        self.base_url = config.get('base_url', 'https://jimeng.jianying.com/v1')
        self.model = config.get('model', 'jimeng-v2')

    async def generate_content(self, request: ContentRequest) -> GeneratedContent:
        """使用即梦生成图片"""
        if request.content_type != 'image':
            return GeneratedContent(
                content_type=request.content_type,
                data=None,
                metadata={},
                success=False,
                error_message="仅支持图像生成"
            )

        if not self.api_secret:
            return GeneratedContent(
                content_type='image',
                data=None,
                metadata={},
                success=False,
                error_message="即梦API密钥或密钥未配置"
            )

        try:
            prompt = request.requirements.get('prompt', '')
            size = request.requirements.get('size', self.config.get('default_size', '1024x1024'))
            style = request.requirements.get('style', self.config.get('default_style', 'realistic'))
            
            # 构建请求参数
            timestamp = str(int(time.time()))
            params = {
                'app_id': self.api_key,
                'timestamp': timestamp,
                'prompt': prompt,
                'model': self.model,
                'size': size,
                'style': style,
                'num_images': 1
            }

            # 生成签名
            signature = self._generate_signature(params, self.api_secret)
            params['signature'] = signature

            # 发送请求
            response = requests.post(
                f"{self.base_url}/generate",
                json=params,
                timeout=120
            )

            if response.status_code == 200:
                result = response.json()
                if result.get('code') == 0 and 'data' in result:
                    # 处理返回结果
                    images = result['data'].get('images', [])
                    if images:
                        image_url = images[0].get('url', '')
                        if image_url:
                            # 下载并保存图像
                            image_path = await self._download_and_save_image(image_url, prompt)
                            
                            return GeneratedContent(
                                content_type='image',
                                data=image_path,
                                metadata={
                                    'prompt': prompt,
                                    'size': size,
                                    'style': style,
                                    'model': self.model,
                                    'provider': 'jimeng',
                                    'generation_time': time.time(),
                                    'task_id': result['data'].get('task_id', '')
                                },
                                success=True
                            )
                
                error_msg = f"即梦返回错误: {result.get('message', '未知错误')}"
                return GeneratedContent(
                    content_type='image',
                    data=None,
                    metadata={},
                    success=False,
                    error_message=error_msg
                )
            else:
                error_msg = f"即梦API调用失败: {response.status_code} - {response.text}"
                logger.error(error_msg)
                return GeneratedContent(
                    content_type='image',
                    data=None,
                    metadata={},
                    success=False,
                    error_message=error_msg
                )

        except Exception as e:
            error_msg = f"即梦图片生成失败: {str(e)}"
            logger.error(error_msg)
            return GeneratedContent(
                content_type='image',
                data=None,
                metadata={},
                success=False,
                error_message=error_msg
            )

    def _generate_signature(self, params: Dict[str, str], secret: str) -> str:
        """生成即梦API签名"""
        # 对参数按key排序
        sorted_params = sorted(params.items())
        
        # 构建签名字符串
        sign_str = '&'.join([f"{k}={v}" for k, v in sorted_params])
        sign_str += f"&key={secret}"
        
        # 生成MD5签名
        return hashlib.md5(sign_str.encode('utf-8')).hexdigest()

    async def _download_and_save_image(self, image_url: str, prompt: str) -> str:
        """下载并保存图像"""
        try:
            # 下载图像
            response = requests.get(image_url, timeout=60)
            response.raise_for_status()
            
            # 创建保存目录
            save_dir = "generated_content/images"
            os.makedirs(save_dir, exist_ok=True)
            
            # 生成文件名
            timestamp = int(time.time())
            safe_prompt = "".join(c for c in prompt[:30] if c.isalnum() or c in (' ', '-', '_')).rstrip()
            filename = f"jimeng_{timestamp}_{safe_prompt}.png"
            filepath = os.path.join(save_dir, filename)
            
            # 保存图像
            with open(filepath, 'wb') as f:
                f.write(response.content)
            
            logger.info(f"✅ 即梦图像已保存: {filepath}")
            return filepath
            
        except Exception as e:
            logger.error(f"❌ 下载即梦图像失败: {e}")
            raise


class DigitalAvatarProvider(BaseAIProvider):
    """数字人生成服务 (D-ID/HeyGen)"""

    def __init__(self, api_key: str, config: Dict[str, Any] = None):
        super().__init__(api_key, config)
        self.service_type = config.get('service', 'did')  # 'did' or 'heygen'

    async def generate_content(self, request: ContentRequest) -> GeneratedContent:
        """生成数字人视频"""
        if request.content_type != 'avatar':
            return GeneratedContent(
                content_type=request.content_type,
                data=None,
                metadata={},
                success=False,
                error_message="仅支持数字人生成"
            )

        if self.service_type == 'did':
            return await self._generate_did_avatar(request)
        elif self.service_type == 'heygen':
            return await self._generate_heygen_avatar(request)
        else:
            return GeneratedContent(
                content_type='avatar',
                data=None,
                metadata={},
                success=False,
                error_message=f"不支持的服务类型: {self.service_type}"
            )

    async def _generate_did_avatar(self, request: ContentRequest) -> GeneratedContent:
        """使用D-ID生成数字人视频"""
        try:
            script_text = request.requirements.get('script', '')
            avatar_image = request.requirements.get('avatar_image', '')
            voice_id = request.requirements.get('voice_id', 'zh-CN-XiaoxiaoNeural')

            headers = {
                'Authorization': f'Basic {self.api_key}',
                'Content-Type': 'application/json'
            }

            data = {
                'script': {
                    'type': 'text',
                    'input': script_text,
                    'provider': {
                        'type': 'microsoft',
                        'voice_id': voice_id
                    }
                },
                'source_url': avatar_image,
                'config': {
                    'fluent': True,
                    'pad_audio': 0.0
                }
            }

            # 创建数字人视频任务
            response = requests.post(
                'https://api.d-id.com/talks',
                headers=headers,
                json=data
            )

            if response.status_code == 201:
                talk_id = response.json()['id']

                # 等待生成完成
                video_url = await self._wait_for_did_completion(talk_id, headers)

                if video_url:
                    # 下载视频
                    video_path = await self._download_video(video_url, request.topic)

                    return GeneratedContent(
                        content_type='avatar',
                        data=video_path,
                        metadata={
                            'talk_id': talk_id,
                            'video_url': video_url,
                            'script_length': len(script_text)
                        },
                        success=True
                    )
                else:
                    return GeneratedContent(
                        content_type='avatar',
                        data=None,
                        metadata={},
                        success=False,
                        error_message="D-ID视频生成超时或失败"
                    )
            else:
                return GeneratedContent(
                    content_type='avatar',
                    data=None,
                    metadata={},
                    success=False,
                    error_message=f"D-ID请求失败: {response.text}"
                )

        except Exception as e:
            return GeneratedContent(
                content_type='avatar',
                data=None,
                metadata={},
                success=False,
                error_message=f"D-ID生成失败: {str(e)}"
            )

    async def _wait_for_did_completion(self, talk_id: str, headers: Dict, timeout: int = 300) -> Optional[str]:
        """等待D-ID视频生成完成"""
        start_time = time.time()

        while time.time() - start_time < timeout:
            try:
                response = requests.get(
                    f'https://api.d-id.com/talks/{talk_id}',
                    headers=headers
                )

                if response.status_code == 200:
                    status_data = response.json()
                    status = status_data.get('status')

                    if status == 'done':
                        return status_data.get('result_url')
                    elif status == 'error':
                        logger.error(f"D-ID生成错误: {status_data.get('error')}")
                        return None

                await asyncio.sleep(10)  # 等待10秒后重试

            except Exception as e:
                logger.error(f"检查D-ID状态时出错: {e}")
                await asyncio.sleep(5)

        return None


class ContentPlanner:
    """智能内容规划器"""

    def __init__(self, ai_generator):
        self.ai_generator = ai_generator

    async def plan_series_content(self, theme, episodes_count):
        """规划系列内容"""
        # 生成系列大纲
        outline_prompt = f"为'{theme}'创建{episodes_count}期系列视频大纲"

        outline_result = await self.ai_generator.generate_script(
            topic=outline_prompt,
            style="系列规划",
            duration=0  # 不限时长
        )

        if outline_result.success:
            # 解析各集主题
            episodes = self.parse_episode_themes(outline_result.data['full_text'])

            # 为每集生成详细内容
            detailed_plans = []
            for episode in episodes:
                plan = await self.generate_episode_plan(episode)
                detailed_plans.append(plan)

            return detailed_plans

        return []

    def parse_episode_themes(self, outline_text):
        """解析各集主题"""
        # 实现主题解析逻辑
        pass

    async def generate_episode_plan(self, episode_theme):
        """生成单集详细计划"""
        # 实现详细规划逻辑
        pass


class ContentQualityControl:
    """内容质量控制"""

    def __init__(self):
        self.quality_metrics = {
            'script_length': (100, 3000),
            'readability_score': 60,
            'keyword_density': 0.02
        }

    def check_script_quality(self, script_content):
        """检查脚本质量"""
        issues = []

        # 长度检查
        length = len(script_content)
        min_len, max_len = self.quality_metrics['script_length']
        if length < min_len:
            issues.append(f"脚本过短（{length}字，建议{min_len}字以上）")
        elif length > max_len:
            issues.append(f"脚本过长（{length}字，建议{max_len}字以内）")

        # 可读性检查
        readability = self.calculate_readability(script_content)
        if readability < self.quality_metrics['readability_score']:
            issues.append(f"可读性偏低（{readability}，建议{self.quality_metrics['readability_score']}以上）")

        return {
            'score': self.calculate_overall_score(script_content),
            'issues': issues,
            'recommendations': self.generate_recommendations(issues)
        }

    def calculate_readability(self, text):
        """计算可读性分数"""
        # 实现可读性评分算法
        pass

    def generate_recommendations(self, issues):
        """生成改进建议"""
        # 根据问题生成具体建议
        pass


class AIContentGenerator:
    """AI内容生成主类"""

    def __init__(self, config_file: str = "ai_config.json"):
        """
        初始化AI内容生成器

        Args:
            config_file: AI服务配置文件路径
        """
        self.config = self._load_config(config_file)
        self.providers = {}
        self._initialize_providers()

    def _load_config(self, config_file: str) -> Dict[str, Any]:
        """加载AI服务配置"""
        try:
            if os.path.exists(config_file):
                with open(config_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                # 创建默认配置
                default_config = {
                    "providers": {
                        "openai": {
                            "api_key": "",
                            "model": "gpt-4",
                            "max_tokens": 2000,
                            "temperature": 0.7
                        },
                        "anthropic": {
                            "api_key": "",
                            "model": "claude-3-sonnet-20240229",
                            "max_tokens": 2000,
                            "temperature": 0.7
                        },
                        "stable_diffusion": {
                            "api_key": "",
                            "base_url": "https://api.stability.ai/v1/generation"
                        },
                        "did": {
                            "api_key": "",
                            "service": "did"
                        }
                    },
                    "default_provider": {
                        "script": "openai",
                        "image": "stable_diffusion",
                        "avatar": "did"
                    }
                }

                with open(config_file, 'w', encoding='utf-8') as f:
                    json.dump(default_config, f, ensure_ascii=False, indent=2)

                logger.info(f"已创建默认配置文件: {config_file}")
                logger.info("请填入相应的API密钥后重新运行")

                return default_config

        except Exception as e:
            logger.error(f"加载配置文件失败: {e}")
            return {}

    def _initialize_providers(self):
        """初始化AI服务提供商"""
        provider_configs = self.config.get('providers', {})

        # 初始化OpenAI
        if 'openai' in provider_configs:
            openai_config = provider_configs['openai']
            if openai_config.get('api_key'):
                self.providers['openai'] = OpenAIProvider(
                    openai_config['api_key'],
                    openai_config
                )
                logger.info("✅ OpenAI服务已初始化")
            else:
                logger.warning("⚠️  OpenAI API密钥未配置")

        # 初始化Anthropic
        if 'anthropic' in provider_configs:
            anthropic_config = provider_configs['anthropic']
            if anthropic_config.get('api_key'):
                self.providers['anthropic'] = AnthropicProvider(
                    anthropic_config['api_key'],
                    anthropic_config
                )
                logger.info("✅ Anthropic服务已初始化")
            else:
                logger.warning("⚠️  Anthropic API密钥未配置")

        # 初始化Stable Diffusion
        if 'stable_diffusion' in provider_configs:
            sd_config = provider_configs['stable_diffusion']
            if sd_config.get('api_key'):
                self.providers['stable_diffusion'] = StableDiffusionProvider(
                    sd_config['api_key'],
                    sd_config
                )
                logger.info("✅ Stable Diffusion服务已初始化")
            else:
                logger.warning("⚠️  Stable Diffusion API密钥未配置")

        # 初始化D-ID
        if 'did' in provider_configs:
            did_config = provider_configs['did']
            if did_config.get('api_key'):
                self.providers['did'] = DigitalAvatarProvider(
                    did_config['api_key'],
                    did_config
                )
                logger.info("✅ D-ID服务已初始化")
            else:
                logger.warning("⚠️  D-ID API密钥未配置")

        # 添加Gemini初始化
        if 'gemini' in provider_configs:
            gemini_config = provider_configs['gemini']
            logger.debug(f"🔍 [Gemini配置] 检查Gemini配置...")
            
            if gemini_config.get('api_key') and gemini_config.get('api_key') != 'YOUR_GEMINI_API_KEY':
                logger.info(f"🔑 [Gemini] API密钥已配置: {gemini_config.get('api_key')[:10]}...")
                logger.info(f"🤖 [Gemini] 使用模型: {gemini_config.get('model', 'gemini-2.5-flash-preview-05-20')}")
                
                try:
                    self.providers['gemini'] = GeminiProvider(
                        gemini_config['api_key'],
                        gemini_config
                    )
                    logger.info("✅ [Gemini] 服务已初始化成功")
                except Exception as e:
                    logger.error(f"❌ [Gemini] 初始化失败: {e}")
            else:
                logger.warning("⚠️  [Gemini] API密钥未配置或使用默认值")
                logger.debug(f"🔍 [Gemini] 当前API密钥值: {gemini_config.get('api_key')}")

        # 初始化Imagen4
        if 'imagen4' in provider_configs:
            imagen4_config = provider_configs['imagen4']
            if imagen4_config.get('api_key') and imagen4_config.get('project_id'):
                self.providers['imagen4'] = Imagen4Provider(
                    imagen4_config['api_key'],
                    imagen4_config
                )
                logger.info("✅ Imagen4服务已初始化")
            else:
                logger.warning("⚠️  Imagen4 API密钥或项目ID未配置")

        # 初始化即梦
        if 'jimeng' in provider_configs:
            jimeng_config = provider_configs['jimeng']
            if jimeng_config.get('api_key') and jimeng_config.get('api_secret'):
                self.providers['jimeng'] = JimengProvider(
                    jimeng_config['api_key'],
                    jimeng_config
                )
                logger.info("✅ 即梦服务已初始化")
            else:
                logger.warning("⚠️  即梦API密钥或密钥未配置")

    async def generate_script(self, topic: str, style: str = "书评",
                              duration: int = 180, audience: str = "年轻人",
                              provider: str = None) -> GeneratedContent:
        """
        生成视频脚本

        Args:
            topic: 视频主题
            style: 视频风格 (书评、科技、游戏、历史等)
            duration: 视频时长(秒)
            audience: 目标观众
            provider: 指定AI服务商 (openai/anthropic/gemini)
        """
        logger.info(f"🚀 [AI内容生成] 开始生成脚本")
        logger.info(f"📋 [参数] 主题='{topic}', 风格='{style}', 时长={duration}秒, 观众='{audience}'")
        
        provider_name = provider or self.config.get('default_provider', {}).get('script', 'openai')
        logger.info(f"🤖 [服务商] 使用AI服务商: {provider_name}")

        if provider_name not in self.providers:
            logger.error(f"❌ [错误] 服务提供商 {provider_name} 未配置或不可用")
            logger.info(f"✅ [可用服务商] {list(self.providers.keys())}")
            return GeneratedContent(
                content_type='script',
                data=None,
                metadata={},
                success=False,
                error_message=f"服务提供商 {provider_name} 未配置或不可用"
            )

        request = ContentRequest(
            content_type='script',
            topic=topic,
            style=style,
            requirements={
                'duration': duration,
                'audience': audience
            }
        )

        provider_instance = self.providers[provider_name]
        logger.info(f"🔄 [开始调用] {provider_name}服务生成脚本...")
        
        result = await provider_instance.generate_content(request)
        
        if result.success:
            data_info = f"长度={len(result.data.get('full_text', '')) if result.data else 0}字符" if result.data else "无数据"
            logger.info(f"✅ [成功] 脚本生成成功: {data_info}")
            logger.debug(f"📊 [元数据] {result.metadata}")
        else:
            logger.error(f"❌ [失败] 脚本生成失败: {result.error_message}")
        
        return result

    async def generate_images(self, prompts: List[str], style: str = "realistic",
                              size: str = "1024x1024", provider: str = None) -> List[GeneratedContent]:
        """
        批量生成图片（支持多服务商fallback）

        Args:
            prompts: 图片描述列表
            style: 图片风格
            size: 图片尺寸
            provider: 指定服务商 (imagen4/jimeng/stable_diffusion/openai)
        """
        logger.info(f"开始批量生成图片: {len(prompts)}个描述, 风格='{style}', 尺寸='{size}'")
        
        # 确定使用的服务商和fallback列表
        provider_name = provider or self.config.get('default_provider', {}).get('image', 'imagen4')
        fallback_providers = self.config.get('default_provider', {}).get('image_fallback', ['jimeng', 'stable_diffusion'])
        
        # 构建完整的提供商尝试列表
        all_providers = [provider_name] + [p for p in fallback_providers if p != provider_name]
        logger.debug(f"图片服务商尝试顺序: {all_providers}")

        results = []

        for i, prompt in enumerate(prompts):
            logger.info(f"生成图片 {i + 1}/{len(prompts)}: {prompt[:50]}...")

            # 优化prompt
            enhanced_prompt = self._enhance_image_prompt(prompt, style)

            request = ContentRequest(
                content_type='image',
                topic=f"image_{i + 1}",
                style=style,
                requirements={
                    'prompt': enhanced_prompt,
                    'size': size,
                    'negative_prompt': 'blurry, low quality, distorted, ugly'
                }
            )

            # 尝试各个服务商
            result = None
            for attempt_provider in all_providers:
                if attempt_provider in self.providers:
                    logger.debug(f"尝试使用 {attempt_provider} 生成图片")
                    provider_instance = self.providers[attempt_provider]
                    
                    try:
                        result = await provider_instance.generate_content(request)
                        if result.success:
                            logger.info(f"✅ {attempt_provider} 图片生成成功")
                            break
                        else:
                            logger.warning(f"⚠️  {attempt_provider} 生成失败: {result.error_message}")
                    except Exception as e:
                        logger.warning(f"⚠️  {attempt_provider} 发生异常: {str(e)}")
                        continue
                else:
                    logger.debug(f"跳过未配置的服务商: {attempt_provider}")

            # 如果所有服务商都失败了
            if not result or not result.success:
                logger.error(f"❌ 所有图片服务商都失败了")
                result = GeneratedContent(
                    content_type='image',
                    data=None,
                    metadata={},
                    success=False,
                    error_message="所有图片生成服务商都不可用"
                )

            results.append(result)

            # 避免API限流
            await asyncio.sleep(1)

        success_count = sum(1 for r in results if r.success)
        logger.info(f"图片生成完成: {success_count}/{len(prompts)} 成功")
        return results

    async def generate_avatar_video(self, script: str, avatar_image: str = None,
                                    voice_id: str = "zh-CN-XiaoxiaoNeural",
                                    provider: str = None) -> GeneratedContent:
        """
        生成数字人视频

        Args:
            script: 视频脚本文本
            avatar_image: 数字人形象图片URL
            voice_id: 语音ID
            provider: 指定服务商 (did/heygen)
        """
        provider_name = provider or self.config.get('default_provider', {}).get('avatar', 'did')

        if provider_name not in self.providers:
            return GeneratedContent(
                content_type='avatar',
                data=None,
                metadata={},
                success=False,
                error_message=f"服务提供商 {provider_name} 未配置或不可用"
            )

        request = ContentRequest(
            content_type='avatar',
            topic='avatar_video',
            style='digital_human',
            requirements={
                'script': script,
                'avatar_image': avatar_image or self._get_default_avatar(),
                'voice_id': voice_id
            }
        )

        provider_instance = self.providers[provider_name]
        return await provider_instance.generate_content(request)

    async def batch_generate_content(self, content_plan: Dict[str, Any]) -> Dict[str, Any]:
        """
        批量生成内容

        Args:
            content_plan: 内容计划
            {
                'topic': '主题',
                'script_requirements': {...},
                'image_requirements': {...},
                'avatar_requirements': {...}
            }
        """
        results = {
            'topic': content_plan['topic'],
            'script': None,
            'images': [],
            'avatar': None,
            'success': True,
            'errors': []
        }

        try:
            # 1. 生成脚本
            if 'script_requirements' in content_plan:
                script_req = content_plan['script_requirements']
                script_result = await self.generate_script(
                    topic=content_plan['topic'],
                    style=script_req.get('style', '书评'),
                    duration=script_req.get('duration', 180),
                    audience=script_req.get('audience', '年轻人')
                )

                if script_result.success:
                    results['script'] = script_result
                    logger.info(f"✅ 脚本生成成功")
                else:
                    results['errors'].append(f"脚本生成失败: {script_result.error_message}")
                    results['success'] = False

            # 2. 生成图片
            if 'image_requirements' in content_plan:
                img_req = content_plan['image_requirements']
                prompts = img_req.get('prompts', [])

                if prompts:
                    image_results = await self.generate_images(
                        prompts=prompts,
                        style=img_req.get('style', 'realistic'),
                        size=img_req.get('size', '1024x1024')
                    )

                    successful_images = [r for r in image_results if r.success]
                    failed_images = [r for r in image_results if not r.success]

                    results['images'] = successful_images

                    if failed_images:
                        results['errors'].extend([f"图片生成失败: {r.error_message}" for r in failed_images])

                    logger.info(f"✅ 图片生成完成: {len(successful_images)}/{len(image_results)}")

            # 3. 生成数字人视频 (如果需要)
            if 'avatar_requirements' in content_plan and results['script']:
                avatar_req = content_plan['avatar_requirements']
                script_text = results['script'].data['full_text']

                avatar_result = await self.generate_avatar_video(
                    script=script_text,
                    avatar_image=avatar_req.get('avatar_image'),
                    voice_id=avatar_req.get('voice_id', 'zh-CN-XiaoxiaoNeural')
                )

                if avatar_result.success:
                    results['avatar'] = avatar_result
                    logger.info(f"✅ 数字人视频生成成功")
                else:
                    results['errors'].append(f"数字人生成失败: {avatar_result.error_message}")

        except Exception as e:
            results['success'] = False
            results['errors'].append(f"批量生成过程出错: {str(e)}")
            traceback.print_exc()

        return results

    def _enhance_image_prompt(self, prompt: str, style: str) -> str:
        """优化图片提示词"""
        style_templates = {
            'realistic': 'photorealistic, high quality, detailed, 8k resolution',
            'artistic': 'artistic, creative, beautiful composition, masterpiece',
            'cartoon': 'cartoon style, animated, colorful, cute',
            'vintage': 'vintage style, retro, classic, film photography',
            'modern': 'modern, clean, minimalist, contemporary'
        }

        style_suffix = style_templates.get(style, style_templates['realistic'])
        return f"{prompt}, {style_suffix}"

    def _get_default_avatar(self) -> str:
        """获取默认数字人形象"""
        # 这里可以返回一个默认的数字人形象URL
        return "https://create-images-results.d-id.com/DefaultPresenters/Noelle_f/image.jpeg"

    async def _download_image(self, image_url: str, topic: str) -> str:
        """下载生成的图片"""
        try:
            response = requests.get(image_url)
            if response.status_code == 200:
                # 创建保存目录
                save_dir = "generated_content/images"
                os.makedirs(save_dir, exist_ok=True)

                # 生成文件名
                timestamp = int(time.time())
                filename = f"{topic}_{timestamp}.png"
                filepath = os.path.join(save_dir, filename)

                # 保存图片
                with open(filepath, 'wb') as f:
                    f.write(response.content)

                return filepath
            else:
                raise Exception(f"下载失败，状态码: {response.status_code}")

        except Exception as e:
            raise Exception(f"下载图片失败: {str(e)}")

    async def _download_video(self, video_url: str, topic: str) -> str:
        """下载生成的视频"""
        try:
            response = requests.get(video_url)
            if response.status_code == 200:
                # 创建保存目录
                save_dir = "generated_content/videos"
                os.makedirs(save_dir, exist_ok=True)

                # 生成文件名
                timestamp = int(time.time())
                filename = f"{topic}_{timestamp}.mp4"
                filepath = os.path.join(save_dir, filename)

                # 保存视频
                with open(filepath, 'wb') as f:
                    f.write(response.content)

                return filepath
            else:
                raise Exception(f"下载失败，状态码: {response.status_code}")

        except Exception as e:
            raise Exception(f"下载视频失败: {str(e)}")

    async def _save_generated_image(self, image_data: bytes, topic: str) -> str:
        """保存生成的图片数据"""
        try:
            # 创建保存目录
            save_dir = "generated_content/images"
            os.makedirs(save_dir, exist_ok=True)

            # 生成文件名
            timestamp = int(time.time())
            filename = f"{topic}_{timestamp}.png"
            filepath = os.path.join(save_dir, filename)

            # 保存图片
            with open(filepath, 'wb') as f:
                f.write(image_data)

            return filepath

        except Exception as e:
            raise Exception(f"保存图片失败: {str(e)}")


# 使用示例
async def example_usage():
    """使用示例"""
    # 初始化AI内容生成器
    generator = AIContentGenerator()

    # 示例1: 生成脚本
    logger.info("=== 生成视频脚本 ===")
    script_result = await generator.generate_script(
        topic="《百年孤独》书评",
        style="文学书评",
        duration=300,
        audience="文学爱好者"
    )

    if script_result.success:
        logger.info("脚本生成成功!")
        logger.info(f"预估时长: {script_result.metadata['estimated_duration']:.1f}秒")
        logger.info("脚本内容:")
        logger.info(script_result.data['full_text'][:200] + "...")
    else:
        logger.warning(f"脚本生成失败: {script_result.error_message}")

    # 示例2: 生成图片
    logger.info("\n=== 生成配图 ===")
    image_prompts = [
        "《百年孤独》书籍封面，魔幻现实主义风格",
        "拉丁美洲小镇马孔多，神秘氛围",
        "家族族谱，复古纸张质感"
    ]

    image_results = await generator.generate_images(
        prompts=image_prompts,
        style="artistic",
        size="1024x1024"
    )

    successful_images = [r for r in image_results if r.success]
    logger.info(f"图片生成完成: {len(successful_images)}/{len(image_results)}")

    # 示例3: 批量生成内容
    logger.info("\n=== 批量生成完整内容 ===")
    content_plan = {
        'topic': '《三体》科幻小说解读',
        'script_requirements': {
            'style': '科幻书评',
            'duration': 240,
            'audience': '科幻迷'
        },
        'image_requirements': {
            'prompts': [
                '三体问题天体物理示意图',
                '外星文明飞船',
                '刘慈欣作者肖像',
                '宇宙星空背景'
            ],
            'style': 'realistic',
            'size': '1920x1080'
        }
    }

    batch_result = await generator.batch_generate_content(content_plan)

    if batch_result['success']:
        logger.info("批量生成成功!")
        logger.info(f"生成的内容包括:")
        logger.info(f"- 脚本: {'✅' if batch_result['script'] else '❌'}")
        logger.info(f"- 图片: {len(batch_result['images'])}张")
        logger.info(f"- 数字人: {'✅' if batch_result['avatar'] else '❌'}")
    else:
        logger.warning(f"批量生成遇到问题: {batch_result['errors']}")


if __name__ == "__main__":
    # 运行示例
    asyncio.run(example_usage())