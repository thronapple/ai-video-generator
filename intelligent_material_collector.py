#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
智能素材收集器
支持通过LLM分析脚本内容，自动生成素材需求并收集相关素材
现已支持 OpenAI、Anthropic、Google Gemini
"""
import hashlib
import os
import json
import asyncio
import re
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from datetime import datetime

# 配置日志
from logger_config import get_logger
logger = get_logger(__name__)

# AI/ML 相关导入
try:
    import openai
    from anthropic import Anthropic

    HAS_LLM = True
except ImportError:
    HAS_LLM = False
    logger.warning("LLM库未安装，将使用规则基础的关键词提取")

# 添加 Gemini 支持
try:
    import google.generativeai as genai

    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False
    logger.warning("google-generativeai未安装，Gemini功能将不可用")

try:
    import torch
    from transformers import CLIPProcessor, CLIPModel
    from PIL import Image

    HAS_CLIP = True
except ImportError:
    HAS_CLIP = False
    logger.warning("CLIP模型未安装，将使用基础相关性评分")


@dataclass
class MaterialRequirement:
    """素材需求描述"""
    content_segment: str  # 对应的文案段落
    # 🎯 核心改进：概念关键词
    primary_concept: str  # 主要概念 (单个核心概念)
    secondary_concepts: List[str]  # 次要概念 (2-3个补充概念)
    english_concepts: List[str]  # 英文概念关键词 (优化的英文概念)
    keywords: List[str]  # 关键词
    english_keywords: List[str]
    material_type: str  # 'image', 'video', 'audio'
    visual_style: str  # 视觉风格描述
    emotional_tone: str  # 情感色调
    priority: int  # 优先级 1-5
    quantity: int  # 需要数量
    specific_requirements: List[str]  # 具体要求


@dataclass
class MaterialScore:
    """素材评分结果"""
    material_id: str
    relevance_score: float  # 相关性评分 0-1
    quality_score: float  # 质量评分 0-1
    clip_score: float  # CLIP语义评分 0-1
    aesthetic_score: float  # 美学评分 0-1
    final_score: float  # 综合评分 0-1
    reasons: List[str]  # 评分理由


class LLMContentAnalyzer:
    """LLM内容分析器 - 现已支持 OpenAI、Anthropic、Google Gemini"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.llm_provider = config.get('llm_provider', 'openai')

        self.cache_folder = config.get('cache_folder', 'cache/llm_analysis')
        os.makedirs(self.cache_folder, exist_ok=True)

        self.cache_file = os.path.join(self.cache_folder, 'analysis_cache.json')
        self.analysis_cache = self._load_analysis_cache()

        self._initialize_llm_client()

    def _initialize_llm_client(self):
        """初始化LLM客户端"""
        try:
            if self.llm_provider == 'openai' and HAS_LLM:
                openai.api_key = self.config.get('openai_api_key')
                self.client = openai.AsyncOpenAI(api_key=openai.api_key)
                logger.info("OpenAI客户端已初始化")

            elif self.llm_provider == 'anthropic' and HAS_LLM:
                api_key = self.config.get('anthropic_api_key')
                self.client = Anthropic(api_key=api_key)
                logger.info("Anthropic客户端已初始化")

            elif self.llm_provider == 'gemini' and HAS_GEMINI:
                api_key = self.config.get('gemini_api_key')
                genai.configure(api_key=api_key)
                model_name = self.config.get('gemini_model', 'gemini-2.5-flash-preview-05-20')
                self.client = genai.GenerativeModel(model_name)
                logger.info(f"Gemini客户端已初始化: {model_name}")

            else:
                self.client = None
                logger.warning(f"无法初始化{self.llm_provider}客户端")

        except Exception as e:
            logger.error(f"LLM客户端初始化失败: {e}")
            self.client = None

    def _load_analysis_cache(self) -> Dict:
        """加载分析缓存"""
        try:
            if os.path.exists(self.cache_file):
                with open(self.cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            logger.error(f"加载分析缓存失败: {e}")
        return {}

    def _save_analysis_cache(self):
        """保存分析缓存"""
        try:
            with open(self.cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.analysis_cache, f, ensure_ascii=False, indent=2)
            logger.info("已保存分析缓存")
        except Exception as e:
            logger.error(f"保存分析缓存失败: {e}")

    def clear_cache(self):
        """清理所有缓存"""
        try:
            self.analysis_cache = {}
            if os.path.exists(self.cache_file):
                os.remove(self.cache_file)
            logger.info("LLM分析缓存已清理")
        except Exception as e:
            logger.error(f"清理LLM分析缓存失败: {e}")

    def _get_script_hash(self, script_text: str, domain: str) -> str:
        """获取脚本内容哈希值用于缓存"""
        normalized_text = re.sub(r'\s+', ' ', script_text.strip())
        hash_input = f"{normalized_text}_{domain}_{self.llm_provider}_concept"
        return hashlib.md5(hash_input.encode()).hexdigest()

    async def analyze_script_content(self, script_text: str, domain: str = 'general', force_reanalysis: bool = False) -> List[MaterialRequirement]:
        """🎯 分析脚本内容 - 概念搜索版本"""
        script_hash = self._get_script_hash(script_text, domain)

        # 检查缓存（如果不是强制重新分析）
        if not force_reanalysis and script_hash in self.analysis_cache:
            logger.info(f"使用缓存的概念分析结果 (hash: {script_hash[:8]}...)")
            cached_data = self.analysis_cache[script_hash]

            requirements = []
            for req_data in cached_data['requirements']:
                requirements.append(MaterialRequirement(
                    content_segment=req_data['content_segment'],
                    primary_concept=req_data.get('primary_concept', ''),
                    secondary_concepts=req_data.get('secondary_concepts', []),
                    english_concepts=req_data.get('english_concepts', []),
                    keywords=req_data['keywords'],
                    english_keywords=req_data.get('english_keywords', []),
                    material_type=req_data['material_type'],
                    visual_style=req_data['visual_style'],
                    emotional_tone=req_data['emotional_tone'],
                    priority=req_data['priority'],
                    quantity=req_data['quantity'],
                    specific_requirements=req_data['specific_requirements']
                ))

            logger.info(f"从缓存加载 {len(requirements)} 个概念搜索需求")
            return requirements

        if force_reanalysis:
            logger.info(f"强制重新分析脚本内容 (跳过缓存)")
        
        logger.info(f"开始LLM概念分析 (使用 {self.llm_provider})")

        if not HAS_LLM or (self.llm_provider == 'gemini' and not HAS_GEMINI):
            return self._fallback_analysis(script_text, domain)

        try:
            segments = self._split_script_into_segments(script_text)
            requirements = []

            for i, segment in enumerate(segments):
                logger.info(f"概念分析段落 {i + 1}/{len(segments)}")

                requirement = await self._analyze_segment(segment, domain, i)
                if requirement:
                    requirements.append(requirement)
                    logger.debug(f"主概念: {requirement.primary_concept}")
                    logger.debug(f"次要概念: {requirement.secondary_concepts}")

                await asyncio.sleep(1)  # 避免API限流

            # 保存到缓存
            cache_data = {
                'timestamp': datetime.now().isoformat(),
                'domain': domain,
                'llm_provider': self.llm_provider,
                'analysis_type': 'concept_search',  # 标记为概念搜索
                'script_length': len(script_text),
                'segments_count': len(segments),
                'requirements': []
            }

            for req in requirements:
                cache_data['requirements'].append({
                    'content_segment': req.content_segment,
                    'primary_concept': req.primary_concept,
                    'secondary_concepts': req.secondary_concepts,
                    'english_concepts': req.english_concepts,
                    'keywords': req.keywords,
                    'english_keywords': req.english_keywords,
                    'material_type': req.material_type,
                    'visual_style': req.visual_style,
                    'emotional_tone': req.emotional_tone,
                    'priority': req.priority,
                    'quantity': req.quantity,
                    'specific_requirements': req.specific_requirements
                })

            self.analysis_cache[script_hash] = cache_data
            self._save_analysis_cache()

            logger.info(f"概念分析完成，生成 {len(requirements)} 个素材需求")
            return requirements

        except Exception as e:
            logger.error(f"LLM概念分析失败: {e}")
            return self._fallback_analysis(script_text, domain)


    def _split_script_into_segments(self, script_text: str) -> List[str]:
        """将脚本分割为有意义的段落"""
        sentences = re.split(r'[.。！？!?]+', script_text)

        segments = []
        current_segment = ""

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            current_segment += sentence + "。"

            if len(current_segment) >= 50 or sentence == sentences[-1]:
                segments.append(current_segment.strip())
                current_segment = ""

        return [seg for seg in segments if len(seg) > 10]


    async def _analyze_segment(self, segment: str, domain: str, index: int) -> Optional[MaterialRequirement]:
        """分析单个段落 - 使用概念搜索方法"""
        try:
            if self.llm_provider == 'openai':
                return await self._analyze_segment_openai_concept(segment, domain, index)
            elif self.llm_provider == 'anthropic':
                return await self._analyze_segment_anthropic_concept(segment, domain, index)
            elif self.llm_provider == 'gemini':
                return await self._analyze_segment_gemini_concept(segment, domain, index)
            else:
                return None
        except Exception as e:
            logger.error(f"概念分析段落失败: {e}")
            return None

    async def _analyze_segment_gemini_concept(self, segment: str, domain: str, index: int) -> Optional[
        MaterialRequirement]:
        """🎯 Gemini概念搜索分析 - 修复版本"""
        prompt = f"""
    分析视频脚本片段，生成概念搜索的素材需求。

    脚本："{segment}"
    领域：{domain}

    ⚠️ **重要约束**：
    - **english_concepts字段必须100%是英文**，绝对不能包含任何中文字符
    - 英文概念要使用国际通用的关键词，适合Unsplash、Pixabay等网站搜索
    - 主概念和次要概念可以是中文（用于显示），但english_concepts必须是英文

    返回JSON格式，严格包含以下字段：
    {{
        "content_segment": "脚本片段",
        "primary_concept": "核心概念主题（中文可以）",
        "secondary_concepts": ["补充概念1", "补充概念2"]（中文可以），
        "english_concepts": ["必须是英文", "绝对不能有中文"],
        "material_type": "image",
        "visual_style": "视觉风格描述",
        "emotional_tone": "情感色调",
        "priority": 3,
        "quantity": 2,
        "specific_requirements": ["具体要求1", "具体要求2"]
    }}

    🎯 **英文概念生成规则**：
    1. **english_concepts必须是纯英文**，例如：
       - 书籍学习 → ["books reading", "education study"]
       - 商务工作 → ["business meeting", "office work"]
       - 科技创新 → ["technology innovation", "digital future"]
       - 健康运动 → ["fitness exercise", "healthy lifestyle"]
    2. 使用简单通用的英文词汇组合
    3. 每个概念2-3个英文单词
    4. 避免复杂的英文表达
    5. 优先使用搜索引擎热门关键词

    针对{domain}领域，生成最适合的英文搜索关键词。

    只返回JSON，无需其他解释。
    """

        try:
            response = self.client.generate_content(prompt)
            result_text = response.text.strip()

            # 提取JSON
            if '```json' in result_text:
                json_start = result_text.find('```json') + 7
                json_end = result_text.find('```', json_start)
                result_text = result_text[json_start:json_end].strip()
            elif '{' in result_text and '}' in result_text:
                json_start = result_text.find('{')
                json_end = result_text.rfind('}') + 1
                result_text = result_text[json_start:json_end]

            result = json.loads(result_text)

            # 🎯 验证英文概念字段
            english_concepts = result.get('english_concepts', [])
            validated_english_concepts = []

            for concept in english_concepts:
                # 检查是否包含中文字符
                if re.search(r'[\u4e00-\u9fff]', concept):
                    logger.warning(f"发现中文概念，跳过: {concept}")
                    continue
                # 只保留英文和空格
                clean_concept = re.sub(r'[^\w\s]', '', concept.strip()).lower()
                if clean_concept:
                    validated_english_concepts.append(clean_concept)

            # 如果没有有效的英文概念，生成默认的
            if not validated_english_concepts:
                logger.warning("没有有效英文概念，生成默认概念")
                domain_mapping = {
                    'book_review': ['books reading', 'literature review'],
                    'business': ['business meeting', 'office work'],
                    'education': ['education learning', 'study knowledge'],
                    'technology': ['technology digital', 'innovation future'],
                    'health': ['health fitness', 'wellness lifestyle'],
                    'travel': ['travel adventure', 'landscape nature'],
                    'food': ['food cooking', 'culinary delicious'],
                    'general': ['creative design', 'modern lifestyle']
                }
                validated_english_concepts = domain_mapping.get(domain, ['creative design', 'modern lifestyle'])

            # 向后兼容处理
            traditional_keywords = [result.get('primary_concept', '')] + result.get('secondary_concepts', [])
            traditional_keywords = [k for k in traditional_keywords if k]

            return MaterialRequirement(
                content_segment=result.get('content_segment', segment),
                primary_concept=result.get('primary_concept', ''),
                secondary_concepts=result.get('secondary_concepts', []),
                english_concepts=validated_english_concepts,  # 使用验证后的英文概念
                keywords=traditional_keywords,
                english_keywords=validated_english_concepts,
                material_type=result.get('material_type', 'image'),
                visual_style=result.get('visual_style', ''),
                emotional_tone=result.get('emotional_tone', ''),
                priority=result.get('priority', 3),
                quantity=min(result.get('quantity', 2), 2),  # 限制quantity最大为2
                specific_requirements=result.get('specific_requirements', [])
            )

        except json.JSONDecodeError as e:
            logger.error(f"Gemini返回的JSON格式错误: {e}")
            return None
        except Exception as e:
            logger.error(f"Gemini概念分析失败: {e}")
            return None

    async def _analyze_segment_openai_concept(self, segment: str, domain: str, index: int) -> Optional[
        MaterialRequirement]:
        """🎯 OpenAI概念搜索分析 - 修复版本"""
        prompt = f"""
    请分析以下视频脚本片段，并为其生成**概念搜索**的素材收集需求。

    脚本片段："{segment}"
    内容领域：{domain}

    ⚠️ **重要约束**：
    - **english_concepts字段必须100%是英文**，绝对不能包含任何中文字符
    - 英文概念要使用国际通用的关键词，适合Unsplash、Pixabay等网站搜索

    请以JSON格式返回分析结果：
    {{
        "content_segment": "原始文案片段",
        "primary_concept": "核心概念主题（中文可以）",
        "secondary_concepts": ["补充概念1", "补充概念2"]（中文可以），
        "english_concepts": ["必须是英文", "绝对不能有中文"],
        "material_type": "image",
        "visual_style": "视觉风格描述",
        "emotional_tone": "情感色调",
        "priority": 3,
        "quantity": 2,
        "specific_requirements": ["具体要求1", "具体要求2"]
    }}

    🎯 **英文概念生成规则**：
    1. **english_concepts必须是纯英文**，例如：
       - 书籍阅读 → ["books reading", "education literature"]
       - 商务会议 → ["business meeting", "office professional"]
       - 科技数码 → ["technology digital", "innovation modern"]
       - 健康生活 → ["health fitness", "wellness lifestyle"]
    2. 每个英文概念包含2-3个常用英文单词
    3. 使用搜索引擎热门的英文关键词组合
    4. 优先考虑国外素材网站的搜索习惯

    针对{domain}领域，生成最适合的英文搜索关键词。

    只返回JSON，无需其他解释。
    """

        try:
            response = await self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=500,
                temperature=0.7
            )

            result_text = response.choices[0].message.content.strip()
            result = json.loads(result_text)

            # 🎯 验证英文概念字段
            english_concepts = result.get('english_concepts', [])
            validated_english_concepts = []

            for concept in english_concepts:
                # 检查是否包含中文字符
                if re.search(r'[\u4e00-\u9fff]', concept):
                    logger.warning(f"发现中文概念，跳过: {concept}")
                    continue
                # 只保留英文和空格
                clean_concept = re.sub(r'[^\w\s]', '', concept.strip()).lower()
                if clean_concept:
                    validated_english_concepts.append(clean_concept)

            # 如果没有有效的英文概念，生成默认的
            if not validated_english_concepts:
                logger.warning("没有有效英文概念，生成默认概念")
                domain_mapping = {
                    'book_review': ['books reading', 'literature review'],
                    'business': ['business meeting', 'office work'],
                    'education': ['education learning', 'study knowledge'],
                    'technology': ['technology digital', 'innovation future'],
                    'health': ['health fitness', 'wellness lifestyle'],
                    'travel': ['travel adventure', 'landscape nature'],
                    'food': ['food cooking', 'culinary delicious'],
                    'general': ['creative design', 'modern lifestyle']
                }
                validated_english_concepts = domain_mapping.get(domain, ['creative design', 'modern lifestyle'])

            # 🎯 为了向后兼容，也生成传统keywords
            traditional_keywords = [result.get('primary_concept', '')] + result.get('secondary_concepts', [])
            traditional_keywords = [k for k in traditional_keywords if k]  # 过滤空值

            return MaterialRequirement(
                content_segment=result.get('content_segment', segment),
                # 新的概念字段
                primary_concept=result.get('primary_concept', ''),
                secondary_concepts=result.get('secondary_concepts', []),
                english_concepts=validated_english_concepts,  # 使用验证后的英文概念
                # 向后兼容的传统字段
                keywords=traditional_keywords,
                english_keywords=validated_english_concepts,
                # 其他字段
                material_type=result.get('material_type', 'image'),
                visual_style=result.get('visual_style', ''),
                emotional_tone=result.get('emotional_tone', ''),
                priority=result.get('priority', 3),
                quantity=min(result.get('quantity', 2), 2),  # 限制quantity最大为2
                specific_requirements=result.get('specific_requirements', [])
            )

        except Exception as e:
            logger.error(f"OpenAI概念分析失败: {e}")
            return None

    async def _analyze_segment_anthropic_concept(self, segment: str, domain: str, index: int) -> Optional[
        MaterialRequirement]:
        """🎯 Anthropic概念搜索分析"""
        prompt = f"""
 请分析以下视频脚本片段，并为其生成**概念搜索**的素材收集需求。

    脚本片段："{segment}"
    内容领域：{domain}

    ⚠️ **重要约束**：
    - **english_concepts字段必须100%是英文**，绝对不能包含任何中文字符
    - 英文概念要使用国际通用的关键词，适合Unsplash、Pixabay等网站搜索

    请以JSON格式返回分析结果：
    {{
        "content_segment": "原始文案片段",
        "primary_concept": "核心概念主题（中文可以）",
        "secondary_concepts": ["补充概念1", "补充概念2"]（中文可以），
        "english_concepts": ["必须是英文", "绝对不能有中文"],
        "material_type": "image",
        "visual_style": "视觉风格描述",
        "emotional_tone": "情感色调",
        "priority": 3,
        "quantity": 2,
        "specific_requirements": ["具体要求1", "具体要求2"]
    }}

    🎯 **英文概念生成规则**：
    1. **english_concepts必须是纯英文**，例如：
       - 书籍阅读 → ["books reading", "education literature"]
       - 商务会议 → ["business meeting", "office professional"]
       - 科技数码 → ["technology digital", "innovation modern"]
       - 健康生活 → ["health fitness", "wellness lifestyle"]
    2. 每个英文概念包含2-3个常用英文单词
    3. 使用搜索引擎热门的英文关键词组合
    4. 优先考虑国外素材网站的搜索习惯

    针对{domain}领域，生成最适合的英文搜索关键词。

    只返回JSON，无需其他解释。
"""

        try:
            response = await self.client.messages.create(
                model="claude-3-sonnet-20240229",
                max_tokens=500,
                messages=[{"role": "user", "content": prompt}]
            )

            result_text = response.content[0].text.strip()
            result = json.loads(result_text)

            # 向后兼容处理
            traditional_keywords = [result.get('primary_concept', '')] + result.get('secondary_concepts', [])
            traditional_keywords = [k for k in traditional_keywords if k]

            return MaterialRequirement(
                content_segment=result.get('content_segment', segment),
                primary_concept=result.get('primary_concept', ''),
                secondary_concepts=result.get('secondary_concepts', []),
                english_concepts=result.get('english_concepts', []),
                keywords=traditional_keywords,
                english_keywords=result.get('english_concepts', []),
                material_type=result.get('material_type', 'image'),
                visual_style=result.get('visual_style', ''),
                emotional_tone=result.get('emotional_tone', ''),
                priority=result.get('priority', 3),
                quantity=result.get('quantity', 1),
                specific_requirements=result.get('specific_requirements', [])
            )

        except Exception as e:
            logger.error(f"Anthropic概念分析失败: {e}")
            return None

    def _extract_primary_concept(self, text: str) -> str:
        """提取主要概念（规则方法）"""
        # 简单的概念提取逻辑
        words = re.findall(r'\w+', text.lower())
        if len(words) > 0:
            return words[0]  # 简化处理
        return "general"

    def _extract_secondary_concepts(self, text: str) -> List[str]:
        """提取次要概念（规则方法）"""
        words = re.findall(r'\w+', text.lower())
        return words[1:3] if len(words) > 1 else []

    def _fallback_analysis(self, script_text: str, domain: str) -> List[MaterialRequirement]:
        """备用分析方法"""
        logger.info("使用规则基础的概念分析")

        segments = self._split_script_into_segments(script_text)
        requirements = []

        for i, segment in enumerate(segments):
            # 简单的概念提取
            primary_concept = self._extract_primary_concept(segment)
            secondary_concepts = self._extract_secondary_concepts(segment)

            requirements.append(MaterialRequirement(
                content_segment=segment,
                primary_concept=primary_concept,
                secondary_concepts=secondary_concepts,
                english_concepts=[primary_concept],
                keywords=[primary_concept] + secondary_concepts,
                english_keywords=[primary_concept],
                material_type='image',
                visual_style='现代简约',
                emotional_tone='中性',
                priority=3,
                quantity=1,
                specific_requirements=[]
            ))

        return requirements

    def _extract_keywords_basic(self, text: str) -> List[str]:
        """基础关键词提取"""
        # 移除标点符号
        import string
        text = text.translate(str.maketrans('', '', string.punctuation))

        # 简单分词（中文按字符，英文按空格）
        words = []
        for word in text.split():
            if len(word) > 1:
                words.append(word)

        # 返回前5个词
        return words[:5] if words else ['通用']

    def _guess_visual_style(self, domain: str) -> str:
        """根据领域猜测视觉风格"""
        domain_styles = {
            'book_review': '文艺简约',
            'technology': '科技现代',
            'gaming': '动感炫酷',
            'history': '厚重古典',
            'food': '温馨美食',
            'travel': '自然风光'
        }
        return domain_styles.get(domain, '现代简约')


class ConceptSearchCollector:
    """🎯 概念搜索收集器 - 优化搜索和评分"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

        # 初始化基础收集器
        from material_collector import MaterialCollector
        self.base_collector = MaterialCollector()
        
        # 初始化CLIP匹配器
        self.clip_matcher = None
        if self.config.get('enable_clip_scoring', True):
            try:
                from clip_image_matcher import CLIPImageTextMatcher
                self.clip_matcher = CLIPImageTextMatcher()
                logger.info("✅ CLIP图片匹配器初始化成功")
            except Exception as e:
                logger.warning(f"⚠️ CLIP图片匹配器初始化失败: {e}")
                logger.info("将使用文本相似度作为替代方案")

    async def collect_materials_by_concept(self, requirement: MaterialRequirement) -> Dict[str, List]:
        """🎯 按概念搜索素材 - 数量限制修复版本"""
        all_materials = {}

        # 🎯 从配置获取数量限制，默认每个需求同种素材最多6个
        max_materials_per_requirement = min(self.config.get('max_materials_per_requirement', 6), 6)
        max_results_per_concept = min(self.config.get('max_results_per_concept', 4), 4)

        logger.info("开始概念搜索")
        logger.debug(f"主概念: {requirement.primary_concept}")
        logger.debug(f"次要概念: {requirement.secondary_concepts}")
        logger.debug(f"英文概念: {requirement.english_concepts}")
        logger.info(f"数量限制: 每个需求最多{max_materials_per_requirement}个，每个概念最多{max_results_per_concept}个")

        # 🎯 优先使用英文概念进行搜索
        search_concepts = []

        # 策略1：使用英文概念（优先级最高）
        if requirement.english_concepts:
            search_concepts.extend(requirement.english_concepts[:2])  # 最多使用前2个英文概念
            logger.info(f"使用英文概念: {requirement.english_concepts[:2]}")

        # 策略2：如果没有英文概念，使用主概念
        elif requirement.primary_concept:
            search_concepts.append(requirement.primary_concept)
            logger.info(f"使用主概念: {requirement.primary_concept}")

        # 策略3：如果都没有，使用传统关键词
        elif requirement.keywords:
            search_concepts.extend(requirement.keywords[:2])  # 最多取前2个
            logger.info(f"使用关键词: {requirement.keywords[:2]}")

        # 执行搜索
        total_collected = 0
        for i, concept in enumerate(search_concepts):
            if concept and total_collected < max_materials_per_requirement:
                remaining_slots = max_materials_per_requirement - total_collected
                current_limit = min(max_results_per_concept, remaining_slots)

                logger.info(f"搜索概念 {i + 1}: {concept} (限制: {current_limit}个)")

                concept_results = await self._search_single_concept_with_limit(
                    concept,
                    requirement.material_type,
                    current_limit  # 传递数量限制
                )

                if concept_results and isinstance(concept_results, dict):
                    # concept_results是 {source_name: [MaterialItem, ...]} 格式
                    # 需要合并到 all_materials 中
                    concept_total = 0
                    for source_name, material_list in concept_results.items():
                        if material_list and total_collected < max_materials_per_requirement:
                            if source_name not in all_materials:
                                all_materials[source_name] = []

                            # 计算当前来源可以添加的数量
                            remaining_for_requirement = max_materials_per_requirement - total_collected
                            materials_to_add = material_list[:remaining_for_requirement]

                            all_materials[source_name].extend(materials_to_add)
                            concept_total += len(materials_to_add)
                            total_collected += len(materials_to_add)

                    if concept_total > 0:
                        logger.info(f"概念 '{concept}' 找到 {concept_total} 个素材 (总计: {total_collected})")
                    else:
                        logger.warning(f"概念 '{concept}' 未找到素材")
                else:
                    logger.warning(f"概念 '{concept}' 未找到素材")

                # 如果已达到数量限制，停止搜索
                if total_collected >= max_materials_per_requirement:
                    logger.info(f"已达到数量限制 {max_materials_per_requirement}，停止搜索")
                    break

        # 🎯 如果结果不足且未达到限制，尝试组合概念搜索
        if total_collected < max_materials_per_requirement and total_collected < requirement.quantity * 2:
            logger.info(f"结果不足({total_collected})，尝试组合概念搜索")

            remaining_slots = max_materials_per_requirement - total_collected
            if remaining_slots > 0:
                # 组合最好的概念
                best_concepts = []
                if requirement.english_concepts:
                    best_concepts.extend(requirement.english_concepts[:2])
                elif requirement.primary_concept:
                    best_concepts.append(requirement.primary_concept)
                    if requirement.secondary_concepts:
                        best_concepts.extend(requirement.secondary_concepts[:1])

                if best_concepts:
                    combined_concept = " ".join(best_concepts)
                    combined_results = await self._search_single_concept_with_limit(
                        combined_concept,
                        requirement.material_type,
                        remaining_slots
                    )
                    if combined_results and isinstance(combined_results, dict):
                        combined_total = 0
                        for source_name, material_list in combined_results.items():
                            if material_list and total_collected < max_materials_per_requirement:
                                if source_name not in all_materials:
                                    all_materials[source_name] = []

                                # 避免重复，只添加新的素材
                                existing_ids = {getattr(m, 'id', '') for m in all_materials[source_name] if
                                                hasattr(m, 'id')}
                                new_materials = [m for m in material_list if getattr(m, 'id', '') not in existing_ids]

                                # 计算可以添加的数量
                                remaining_for_requirement = max_materials_per_requirement - total_collected
                                materials_to_add = new_materials[:remaining_for_requirement]

                                all_materials[source_name].extend(materials_to_add)
                                combined_total += len(materials_to_add)
                                total_collected += len(materials_to_add)

                        if combined_total > 0:
                            logger.info(f"组合搜索 '{combined_concept}' 找到 {combined_total} 个新素材")

        # 🎯 最终验证和截断
        final_total = 0
        for source_name, material_list in all_materials.items():
            if len(material_list) > max_materials_per_requirement:
                all_materials[source_name] = material_list[:max_materials_per_requirement]
            final_total += len(all_materials[source_name])

        logger.info(f"概念搜索完成，总共找到 {final_total} 个素材 (限制: {max_materials_per_requirement})")
        return all_materials

    async def _search_single_concept_with_limit(self, concept: str, material_type: str, max_results: int) -> Dict:
        """搜索单个概念 - 带数量限制"""
        try:
            logger.debug(f"开始搜索概念: '{concept}' (类型: {material_type}, 限制: {max_results})")

            # 预处理概念关键词
            processed_keywords = self._process_concept_keywords(concept)
            logger.debug(f"处理后的关键词: {processed_keywords}")

            # 确保material_type是有效的类型
            valid_types = {'image': 'image', 'video': 'video', 'audio': 'audio'}
            normalized_type = 'image'
            if material_type in valid_types:
                normalized_type = valid_types[material_type]
            elif 'image' in material_type.lower() or 'photo' in material_type.lower():
                normalized_type = 'image'
            elif 'video' in material_type.lower():
                normalized_type = 'video'
            elif 'audio' in material_type.lower():
                normalized_type = 'audio'

            logger.debug(f"素材类型标准化: '{material_type}' → '{normalized_type}'")

            # 🎯 使用MaterialCollector的通用collect_materials方法，传递数量限制
            results = await self.base_collector.collect_materials(
                keywords=processed_keywords,
                material_types=[normalized_type],
                max_results=max_results,  # 使用传入的数量限制
                auto_download=False
            )

            if results:
                # 🎯 确保每个来源的结果不超过限制
                limited_results = {}
                total_count = 0

                for source, materials in results.items():
                    if total_count >= max_results:
                        break

                    remaining_slots = max_results - total_count
                    limited_materials = materials[:remaining_slots]

                    if limited_materials:
                        limited_results[source] = limited_materials
                        total_count += len(limited_materials)

                logger.debug(f"概念 '{concept}' 找到 {total_count} 个素材 (限制后)")
                return limited_results
            else:
                logger.debug(f"概念 '{concept}' 未找到素材")
                return {}

        except Exception as e:
            logger.error(f"概念搜索失败 '{concept}': {e}")
            return {}

    async def _search_single_concept(self, concept: str, material_type: str) -> Dict:
        """搜索单个概念"""
        try:
            logger.debug(f"开始搜索概念: '{concept}' (类型: {material_type})")
            
            # 预处理概念关键词
            # 确保关键词是英文的，如果不是，进行简单处理
            processed_keywords = self._process_concept_keywords(concept)
            logger.debug(f"处理后的关键词: {processed_keywords}")
            
            # 确保material_type是有效的类型
            valid_types = {'image': 'image', 'video': 'video', 'audio': 'audio'}
            # 如果是无效类型，默认使用image
            normalized_type = 'image'
            if material_type in valid_types:
                normalized_type = valid_types[material_type]
            elif 'image' in material_type.lower() or 'photo' in material_type.lower():
                normalized_type = 'image'
            elif 'video' in material_type.lower():
                normalized_type = 'video'
            elif 'audio' in material_type.lower():
                normalized_type = 'audio'
            
            logger.debug(f"素材类型标准化: '{material_type}' → '{normalized_type}'")
            
            # 使用MaterialCollector的通用collect_materials方法
            results = await self.base_collector.collect_materials(
                keywords=processed_keywords,
                material_types=[normalized_type],  # 使用标准化的类型
                max_results=10,
                auto_download=False
            )
            
            logger.debug(f"搜索结果: {len(results)} 个来源")
            
            # results是一个字典，格式为 {source_name: [MaterialItem, ...]}
            # 直接返回这个字典，因为它已经按来源分组了
            return results

        except Exception as e:
            logger.error(f"单概念搜索失败: {e}")
            return {}

    def _process_concept_keywords(self, concept: str) -> List[str]:
        """🎯 处理概念关键词 - 保持短语完整性"""
        if not concept:
            return []

        # 移除特殊字符，保留英文字母、数字和空格
        clean_concept = re.sub(r'[^\w\s]', '', concept.strip()).lower()

        # 🎯 重要修复：保持有意义的短语完整
        # 如果是短语（2-4个单词且总长度合理），保持为完整短语
        words = clean_concept.split()
        
        # 检查是否包含中文字符
        has_chinese = re.search(r'[\u4e00-\u9fff]', clean_concept)
        
        # 如果是英文短语且长度合理，保持完整
        if not has_chinese and 2 <= len(words) <= 4 and len(clean_concept) <= 50:
            # 常见的需要保持完整的短语模式
            meaningful_phrases = [
                'ming dynasty', 'artificial intelligence', 'machine learning', 
                'deep learning', 'neural network', 'computer vision',
                'natural language', 'data science', 'big data',
                'cloud computing', 'virtual reality', 'augmented reality',
                'software engineering', 'web development', 'mobile app',
                'user experience', 'user interface', 'graphic design',
                'digital marketing', 'social media', 'e commerce',
                'business intelligence', 'project management', 'supply chain',
                'renewable energy', 'climate change', 'sustainable development'
            ]
            
            # 如果是已知的有意义短语，保持完整
            if clean_concept in meaningful_phrases:
                logger.debug(f"保持短语完整: '{clean_concept}'")
                return [clean_concept]
            
            # 对于其他2-3个词的短语，也倾向于保持完整
            if 2 <= len(words) <= 3:
                logger.debug(f"保持短语完整: '{clean_concept}' (2-3词短语)")
                return [clean_concept]

        # 对于较长的概念或包含中文的，进行单词过滤
        filtered_words = []
        for word in words:
            word = word.strip()
            # 跳过太短的词
            if len(word) < 2:
                continue
            # 跳过包含中文的词
            if re.search(r'[\u4e00-\u9fff]', word):
                continue
            filtered_words.append(word)

        # 如果过滤后没有有效词，返回原始概念（如果不包含中文）
        if not filtered_words:
            if not has_chinese and clean_concept:
                return [clean_concept]
            return []

        # 如果只有1-2个有效词，考虑组合为短语
        if len(filtered_words) <= 2:
            combined_phrase = " ".join(filtered_words)
            logger.debug(f"组合短语: '{combined_phrase}'")
            return [combined_phrase]

        return filtered_words

    def calculate_concept_relevance_score(self, material, requirement: MaterialRequirement) -> float:
        """🎯 概念相关性评分 - 核心改进"""
        try:
            # 获取素材文本信息
            if hasattr(material, 'title'):
                title = material.title or ''
                description = material.description or ''
                tags = getattr(material, 'tags', [])
            elif isinstance(material, dict):
                title = material.get('title', '')
                description = material.get('description', '')
                tags = material.get('tags', [])
            else:
                return 0.5

            # 合并素材文本
            if isinstance(tags, list):
                tags_text = ' '.join(tags)
            else:
                tags_text = str(tags)

            material_text = f"{title} {description} {tags_text}".lower()

            score = 0.0

            # 🎯 核心改进：概念匹配评分

            # 1. 主概念匹配 (权重 60%)
            if requirement.primary_concept:
                primary_words = requirement.primary_concept.lower().split()
                primary_match = 0
                for word in primary_words:
                    if word in material_text:
                        primary_match += 1

                if len(primary_words) > 0:
                    primary_score = (primary_match / len(primary_words)) * 0.6
                    score += primary_score

                    logger.debug(f"主概念匹配: {primary_match}/{len(primary_words)} = {primary_score:.2f}")

            # 2. 次要概念匹配 (权重 30%)
            if requirement.secondary_concepts:
                secondary_score = 0
                for concept in requirement.secondary_concepts:
                    concept_words = concept.lower().split()
                    concept_match = 0
                    for word in concept_words:
                        if word in material_text:
                            concept_match += 1

                    if len(concept_words) > 0:
                        secondary_score += (concept_match / len(concept_words))

                if len(requirement.secondary_concepts) > 0:
                    secondary_score = (secondary_score / len(requirement.secondary_concepts)) * 0.3
                    score += secondary_score

                    logger.debug(f"次要概念匹配: {secondary_score:.2f}")

            # 3. 视觉风格匹配 (权重 10%)
            if requirement.visual_style:
                style_words = requirement.visual_style.lower().split()
                style_match = 0
                for word in style_words:
                    if word in material_text:
                        style_match += 1

                if len(style_words) > 0:
                    style_score = (style_match / len(style_words)) * 0.1
                    score += style_score

                    logger.debug(f"风格匹配: {style_match}/{len(style_words)} = {style_score:.2f}")

            logger.debug(f"概念相关性总分: {score:.2f}")
            return min(score, 1.0)

        except Exception as e:
            logger.error(f"概念相关性评分失败: {e}")
            return 0.3

    def calculate_quality_score(self, material) -> float:
        """质量评分 (保持原有逻辑)"""
        try:
            if hasattr(material, 'metadata'):
                metadata = material.metadata
            elif isinstance(material, dict):
                metadata = material.get('metadata', {})
            else:
                return 0.5

            score = 0.3  # 基础分数

            # 基于下载量和点赞数
            downloads = metadata.get('downloads', 0)
            likes = metadata.get('likes', 0)

            if downloads > 1000:
                score += 0.3
            elif downloads > 100:
                score += 0.2
            elif downloads > 10:
                score += 0.1

            if likes > 50:
                score += 0.2
            elif likes > 10:
                score += 0.1

            # 基于分辨率
            width = metadata.get('width', 0)
            height = metadata.get('height', 0)

            if width >= 1920 and height >= 1080:
                score += 0.2
            elif width >= 1280 and height >= 720:
                score += 0.1

            return min(score, 1.0)

        except Exception as e:
            logger.error(f"质量评分失败: {e}")
            return 0.5


class CLIPScorer:
    """CLIP语义相似度评分器"""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        self.model_name = model_name
        self.model = None
        self.processor = None
        self.device = None

        if HAS_CLIP:
            self._initialize_model()

    def _initialize_model(self):
        """初始化CLIP模型"""
        try:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = CLIPModel.from_pretrained(self.model_name).to(self.device)
            self.processor = CLIPProcessor.from_pretrained(self.model_name)
            logger.info(f"CLIP模型已加载: {self.model_name} on {self.device}")
        except Exception as e:
            logger.error(f"CLIP模型加载失败: {e}")
            self.model = None

    def score_image_text_similarity(self, image_path: str, text_description: str) -> float:
        """计算图片与文本的相似度分数"""
        if not self.model or not os.path.exists(image_path):
            return 0.5

        try:
            # 加载图片
            image = Image.open(image_path).convert('RGB')

            # 预处理
            inputs = self.processor(text=[text_description], images=image, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # 计算相似度
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits_per_image = outputs.logits_per_image
                probs = logits_per_image.softmax(dim=1)

            return float(probs[0][0])

        except Exception as e:
            logger.error(f"CLIP评分失败: {e}")
            return 0.5


class IntelligentMaterialCollector:
    """🎯 智能素材收集器 - 概念搜索版本"""

    def __init__(self, config_path: str = 'intelligent_material_config.json'):
        self.config = self._load_config(config_path)
        self.llm_analyzer = LLMContentAnalyzer(self.config)

        # 🎯 使用概念搜索收集器
        self.concept_collector = ConceptSearchCollector(self.config)

        # 初始化CLIP评分器
        self.clip_scorer = CLIPScorer()

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """加载配置"""
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            default_config = {
                'llm_provider': 'gemini',
                'openai_api_key': '',
                'anthropic_api_key': '',
                'gemini_api_key': '',
                'gemini_model': 'gemini-2.5-flash-preview-05-20',
                'clip_model': 'openai/clip-vit-base-patch32',
                'quality_threshold': 0.6,
                'enable_clip_scoring': True,
                'max_materials_per_requirement': 5,
                # 🎯 概念搜索配置
                'concept_search_enabled': True,
                'primary_concept_weight': 0.6,
                'secondary_concept_weight': 0.3,
                'style_concept_weight': 0.1
            }

            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(default_config, f, ensure_ascii=False, indent=2)

            logger.info(f"已创建概念搜索配置文件: {config_path}")
            return default_config

    async def auto_collect_materials(self, script_file_path: str, domain: str = 'general') -> Dict[str, Any]:
        """🎯 智能收集素材 - 概念搜索版本"""
        try:
            # 1. 读取并分析脚本
            with open(script_file_path, 'r', encoding='utf-8') as f:
                script_text = f.read()

            logger.info(f"脚本长度: {len(script_text)} 字符")

            # 2. LLM概念分析生成素材需求
            requirements = await self.llm_analyzer.analyze_script_content(script_text, domain)

            if not requirements:
                raise ValueError("未能生成有效的概念搜索需求")

            logger.info(f"生成 {len(requirements)} 个概念搜索需求")

            # 3. 概念搜索收集素材
            collected_materials = {}
            total_collected = 0

            for i, requirement in enumerate(requirements):
                logger.info(f"收集需求 {i + 1}/{len(requirements)}")
                logger.debug(f"主概念: {requirement.primary_concept}")
                logger.debug(f"次要概念: {requirement.secondary_concepts}")

                # 按概念搜索
                materials = await self.concept_collector.collect_materials_by_concept(requirement)

                if materials:
                    # 概念评分和筛选
                    scored_materials = self._score_and_filter_materials_concept(materials, requirement)

                    collected_materials[f"requirement_{i + 1}"] = {
                        'requirement': requirement,
                        'materials': materials,
                        'scored_materials': scored_materials
                    }
                    total_collected += len(scored_materials)

                await asyncio.sleep(0.5)  # 避免请求过快

            # 4. 调试分析
            self.debug_concept_analysis(requirements, collected_materials)

            # 5. 生成收集报告
            report = self._generate_collection_report(requirements, collected_materials, total_collected)

            logger.info(f"概念搜索完成，共收集 {total_collected} 个素材")

            return {
                'success': True,
                'requirements': requirements,
                'collected_materials': collected_materials,
                'report': report,
                'total_collected': total_collected
            }

        except Exception as e:
            logger.error(f"概念搜索收集失败: {e}")
            return {
                'success': False,
                'error': str(e),
                'requirements': [],
                'collected_materials': {},
                'total_collected': 0
            }

    def _score_and_filter_materials_concept(self, materials: Dict[str, List], requirement: MaterialRequirement) -> List[
        Dict]:
        """🎯 概念搜索评分和筛选"""
        all_materials = []

        # 合并所有来源的素材
        for source, material_list in materials.items():
            for material in material_list:
                all_materials.append({
                    'source': source,
                    'material': material,
                    'scores': None
                })

        if not all_materials:
            return []

        logger.debug(f"对 {len(all_materials)} 个素材进行概念评分")

        scored_materials = []

        for item in all_materials:
            try:
                # 🎯 使用概念相关性评分
                relevance_score = self.concept_collector.calculate_concept_relevance_score(
                    item['material'], requirement
                )
                quality_score = self.concept_collector.calculate_quality_score(item['material'])

                # CLIP评分 (可选)
                clip_score = 0.5  # 默认值
                if self.config.get('enable_clip_scoring', True):
                    clip_score = self._calculate_clip_score(item['material'], requirement)

                # 🎯 概念搜索的综合评分
                # 调整权重：CLIP分数更重要，因为它直接评估图片与需求的匹配度
                final_score = (relevance_score * 0.4 + quality_score * 0.2 + clip_score * 0.4)

                logger.debug(f"概念评分 - 相关:{relevance_score:.2f} 质量:{quality_score:.2f} 综合:{final_score:.2f}")

                # 概念搜索的阈值可以更高，因为搜索更精确
                if final_score >= 0.3:
                    scored_materials.append({
                        'material': item['material'],
                        'source': item['source'],
                        'score': final_score,
                        'relevance_score': relevance_score,
                        'quality_score': quality_score,
                        'clip_score': clip_score
                    })

            except Exception as e:
                logger.error(f"概念评分失败: {e}")
                continue

        # 按分数排序并限制数量
        scored_materials.sort(key=lambda x: x['score'], reverse=True)
        max_materials = self.config.get('max_materials_per_requirement', 5)

        result = scored_materials[:max_materials]
        logger.debug(f"概念筛选出 {len(result)} 个素材")

        return result

    def _calculate_clip_score(self, material, requirement: MaterialRequirement) -> float:
        """
        使用CLIP模型计算图片与文本的相似度得分
        """
        try:
            # 检查是否有图片URL可用于CLIP评分
            image_url = None
            if hasattr(material, 'thumbnail_url') and material.thumbnail_url:
                image_url = material.thumbnail_url
            elif hasattr(material, 'url') and material.url:
                image_url = material.url
            elif isinstance(material, dict):
                image_url = material.get('thumbnail_url') or material.get('url')
            
            if not image_url:
                logger.debug("没有可用的图片URL，使用默认CLIP分数")
                return 0.5
            
            # 构建用于CLIP评分的文本描述
            text_for_clip = self._build_clip_text(requirement)
            
            # 使用CLIP图片匹配器进行评分
            if hasattr(self, 'clip_matcher') and self.clip_matcher:
                try:
                    # 下载图片并计算相似度
                    score = self.clip_matcher.calculate_similarity_from_url(image_url, text_for_clip)
                    logger.debug(f"CLIP评分: {score:.3f} for text: {text_for_clip[:50]}...")
                    return max(0.0, min(1.0, score))  # 确保分数在0-1范围内
                except Exception as e:
                    logger.warning(f"CLIP评分失败: {e}")
                    return 0.5
            else:
                # 如果CLIP匹配器不可用，使用文本相似度作为替代
                return self._fallback_text_similarity(material, requirement)
                
        except Exception as e:
            logger.error(f"CLIP评分计算失败: {e}")
            return 0.5

    def _build_clip_text(self, requirement: MaterialRequirement) -> str:
        """
        为CLIP评分构建文本描述
        """
        text_parts = []
        
        # 主概念
        if requirement.primary_concept:
            text_parts.append(requirement.primary_concept)
        
        # 次要概念
        if requirement.secondary_concepts:
            text_parts.extend(requirement.secondary_concepts[:2])  # 只取前2个
        
        # 英文概念
        if requirement.english_concepts:
            text_parts.extend(requirement.english_concepts[:2])  # 只取前2个
        
        # 关键词
        if requirement.keywords:
            text_parts.extend(requirement.keywords[:3])  # 只取前3个
        
        # 构建文本描述
        clip_text = " ".join(text_parts)
        
        # 限制长度
        if len(clip_text) > 100:
            clip_text = clip_text[:100]
        
        return clip_text or "image"

    def _fallback_text_similarity(self, material, requirement: MaterialRequirement) -> float:
        """
        当CLIP不可用时的文本相似度替代方案
        """
        try:
            # 获取素材的文本信息
            material_text = ""
            if hasattr(material, 'title'):
                material_text += material.title or ""
            if hasattr(material, 'description'):
                material_text += " " + (material.description or "")
            if hasattr(material, 'tags'):
                material_text += " " + " ".join(material.tags or [])
            elif isinstance(material, dict):
                material_text += material.get('title', '') + " "
                material_text += material.get('description', '') + " "
                material_text += " ".join(material.get('tags', []))
            
            if not material_text.strip():
                return 0.5
                
            # 获取需求的文本信息
            requirement_text = self._build_clip_text(requirement)
            
            # 简单的文本相似度计算
            material_words = set(material_text.lower().split())
            requirement_words = set(requirement_text.lower().split())
            
            if not requirement_words:
                return 0.5
                
            # 计算交集比例
            intersection = material_words.intersection(requirement_words)
            similarity = len(intersection) / len(requirement_words)
            
            return min(0.8, similarity * 1.5)  # 乘以1.5放大差异，最大0.8
            
        except Exception as e:
            logger.warning(f"文本相似度计算失败: {e}")
            return 0.5

    def debug_concept_analysis(self, requirements, collected_materials):
        """🎯 调试概念搜索分析结果"""
        logger.info("="*60)
        logger.info("概念搜索调试报告")
        logger.info("="*60)

        for req_id, data in collected_materials.items():
            requirement = data['requirement']
            materials = data['materials']
            scored_materials = data.get('scored_materials', [])

            logger.info(f"需求 {req_id}:")
            logger.info(f"  主概念: {requirement.primary_concept}")
            logger.info(f"  次要概念: {requirement.secondary_concepts}")
            logger.info(f"  素材类型: {requirement.material_type}")

            total_materials = 0
            for source, material_list in materials.items():
                count = len(material_list)
                total_materials += count
                logger.info(f"  {source}: {count} 个素材")

            logger.info(f"  评分后保留: {len(scored_materials)} 个素材")

            # 显示最高分素材
            if scored_materials:
                best_material = scored_materials[0]
                logger.info(f"  最佳素材得分: {best_material['score']:.2f}")

        logger.info("="*60)

    def _generate_collection_report(self, requirements: List[MaterialRequirement],
                                    collected_materials: Dict, total_collected: int) -> Dict[str, Any]:
        """生成概念搜索收集报告"""
        return {
            'timestamp': datetime.now().isoformat(),
            'total_requirements': len(requirements),
            'total_collected': total_collected,
            'avg_materials_per_requirement': total_collected / len(requirements) if requirements else 0,
            'high_priority_fulfilled': sum(1 for req in requirements if req.priority >= 4),
            'collection_strategy': 'concept_search_optimized',  # 🎯 标记为概念搜索
            'llm_provider_used': self.config.get('llm_provider', 'unknown'),
            'concept_search_enabled': self.config.get('concept_search_enabled', True),
            'summary': f"使用概念搜索策略，{self.config.get('llm_provider', 'LLM')}分析生成{len(requirements)}个需求，收集{total_collected}个候选素材"
        }


# 🎯 使用示例
async def main():
    """概念搜索使用示例"""
    collector = IntelligentMaterialCollector()

    # 自动收集素材
    result = await collector.auto_collect_materials(
        script_file_path='text/script.txt',
        domain='book_review'
    )

    if result['success']:
        logger.info(f"概念搜索成功: {result['total_collected']} 个素材")
        logger.info(f"生成概念需求: {len(result['requirements'])} 个")

        # 打印概念搜索详细报告
        logger.info("="*50)
        logger.info("概念搜索报告:")
        for key, value in result['report'].items():
            logger.info(f"  {key}: {value}")
    else:
        logger.error(f"概念搜索失败: {result['error']}")


if __name__ == "__main__":
    asyncio.run(main())