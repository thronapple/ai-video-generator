#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
智能素材自动收集系统
支持从多个数据源自动收集图片、视频、音频素材
"""

import os
import json
import time
import asyncio
import aiohttp
import hashlib
import requests
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from abc import ABC, abstractmethod
import traceback
from urllib.parse import urlparse, quote
import re
from logger_config import get_logger

logger = get_logger(__name__)

# 尝试导入可选依赖
try:
    from PIL import Image

    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    logger.warning("PIL库不可用 - 图片质量检测功能受限，请安装: pip install Pillow")

try:
    import cv2

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    logger.warning("OpenCV库不可用 - 视频分析功能受限，请安装: pip install opencv-python")


@dataclass
class MaterialItem:
    """素材项数据类"""
    id: str
    title: str
    description: str
    url: str
    download_url: str
    thumbnail_url: str
    material_type: str  # 'image', 'video', 'audio'
    source: str  # 数据源名称
    tags: List[str]
    license_info: Dict[str, Any]
    metadata: Dict[str, Any]
    quality_score: float = 0.0
    relevance_score: float = 0.0


@dataclass
class SearchCriteria:
    """搜索条件"""
    keywords: List[str]
    material_types: List[str] = None
    min_quality: float = 0.5
    max_results: int = 50
    language: str = 'zh'
    safe_search: bool = True
    commercial_use: bool = False

    def __post_init__(self):
        if self.material_types is None:
            self.material_types = ['image', 'video', 'audio']


class BaseMaterialSource(ABC):
    """素材源基类"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.api_key = config.get('api_key')
        self.base_url = config.get('base_url')
        self.rate_limit = config.get('rate_limit', 1.0)  # 秒
        self.last_request_time = 0

    async def _rate_limit_wait(self):
        """速率限制等待"""
        elapsed = time.time() - self.last_request_time
        if elapsed < self.rate_limit:
            await asyncio.sleep(self.rate_limit - elapsed)
        self.last_request_time = time.time()

    @abstractmethod
    async def search_materials(self, criteria: SearchCriteria) -> List[MaterialItem]:
        """搜索素材"""
        pass

    @abstractmethod
    async def download_material(self, item: MaterialItem, save_path: str) -> Optional[str]:
        """下载素材"""
        pass


class UnsplashSource(BaseMaterialSource):
    """Unsplash图片源"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.base_url = "https://api.unsplash.com"

    async def search_materials(self, criteria: SearchCriteria) -> List[MaterialItem]:
        """搜索Unsplash图片"""
        if 'image' not in criteria.material_types:
            return []

        materials = []

        try:
            await self._rate_limit_wait()

            # 构建搜索查询
            query = ' '.join(criteria.keywords)
            params = {
                'query': query,
                'per_page': min(criteria.max_results, 30),
                'orientation': 'landscape',
                'content_filter': 'high' if criteria.safe_search else 'low'
            }

            headers = {'Authorization': f'Client-ID {self.api_key}'} if self.api_key else {}

            async with aiohttp.ClientSession() as session:
                url = f"{self.base_url}/search/photos"
                async with session.get(url, params=params, headers=headers) as response:
                    if response.status == 200:
                        data = await response.json()

                        for photo in data.get('results', []):
                            item = MaterialItem(
                                id=f"unsplash_{photo['id']}",
                                title=photo.get('alt_description', '') or photo.get('description', ''),
                                description=photo.get('description', ''),
                                url=photo['links']['html'],
                                download_url=photo['urls']['regular'],
                                thumbnail_url=photo['urls']['thumb'],
                                material_type='image',
                                source='unsplash',
                                tags=self._extract_tags(photo),
                                license_info={
                                    'license': 'Unsplash License',
                                    'attribution_required': True,
                                    'commercial_use': True,
                                    'author': photo['user']['name'],
                                    'author_url': photo['user']['links']['html']
                                },
                                metadata={
                                    'width': photo['width'],
                                    'height': photo['height'],
                                    'color': photo.get('color'),
                                    'downloads': photo.get('downloads', 0),
                                    'likes': photo.get('likes', 0)
                                }
                            )

                            # 计算质量分数
                            item.quality_score = self._calculate_image_quality_score(item)
                            item.relevance_score = self._calculate_relevance_score(item, criteria.keywords)

                            if item.quality_score >= criteria.min_quality:
                                materials.append(item)

        except Exception as e:
            logger.warning(f"Unsplash素材搜索失败: {e}")

        return materials

    def _extract_tags(self, photo: Dict) -> List[str]:
        """提取标签"""
        tags = []
        if photo.get('tags'):
            tags.extend([tag['title'] for tag in photo['tags']])
        if photo.get('alt_description'):
            # 简单的关键词提取
            words = re.findall(r'\b\w+\b', photo['alt_description'].lower())
            tags.extend([w for w in words if len(w) > 3])
        return list(set(tags))[:10]  # 限制标签数量

    def _calculate_image_quality_score(self, item: MaterialItem) -> float:
        """计算图片质量分数"""
        score = 0.5  # 基础分数

        metadata = item.metadata

        # 分辨率加分
        if metadata.get('width', 0) >= 1920 and metadata.get('height', 0) >= 1080:
            score += 0.3
        elif metadata.get('width', 0) >= 1280:
            score += 0.2

        # 下载量和点赞数加分
        downloads = metadata.get('downloads', 0)
        likes = metadata.get('likes', 0)

        if downloads > 1000:
            score += 0.1
        if likes > 100:
            score += 0.1

        return min(score, 1.0)

    def _calculate_relevance_score(self, item: MaterialItem, keywords: List[str]) -> float:
        """计算相关性分数"""
        text = f"{item.title} {item.description} {' '.join(item.tags)}".lower()

        matches = 0
        for keyword in keywords:
            if keyword.lower() in text:
                matches += 1

        return matches / len(keywords) if keywords else 0.0

    async def download_material(self, item: MaterialItem, save_path: str) -> Optional[str]:
        """下载图片"""
        try:
            await self._rate_limit_wait()

            async with aiohttp.ClientSession() as session:
                async with session.get(item.download_url) as response:
                    logger.debug(f"HTTP响应: {response.status} - {item.download_url}")
                    if response.status == 200:
                        content = await response.read()
                        content_length = len(content)
                        logger.debug(f"下载数据大小: {content_length} bytes")

                        # 确保目录存在
                        os.makedirs(os.path.dirname(save_path), exist_ok=True)

                        with open(save_path, 'wb') as f:
                            f.write(content)

                        logger.debug(f"文件保存路径: {save_path}")
                        return save_path
                    else:
                        logger.warning(f"HTTP下载失败: {response.status} - {response.reason}")

        except Exception as e:
            logger.warning(f"Unsplash图片下载失败: {e}")

        return None


class PixabaySource(BaseMaterialSource):
    """Pixabay素材源（支持图片、视频）"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.base_url = "https://pixabay.com/api"

    async def search_materials(self, criteria: SearchCriteria) -> List[MaterialItem]:
        """搜索Pixabay素材"""
        materials = []

        # 搜索图片
        if 'image' in criteria.material_types:
            images = await self._search_images(criteria)
            materials.extend(images)

        # 搜索视频
        if 'video' in criteria.material_types:
            videos = await self._search_videos(criteria)
            materials.extend(videos)

        return materials

    async def _search_images(self, criteria: SearchCriteria) -> List[MaterialItem]:
        """搜索图片"""
        materials = []

        try:
            await self._rate_limit_wait()

            query = ' '.join(criteria.keywords)
            params = {
                'key': self.api_key,
                'q': query,
                'image_type': 'photo',
                'orientation': 'horizontal',
                'category': 'all',
                'min_width': 1920,
                'min_height': 1080,
                'safesearch': 'true' if criteria.safe_search else 'false',
                'per_page': min(criteria.max_results, 200)
            }

            async with aiohttp.ClientSession() as session:
                async with session.get(f"{self.base_url}/", params=params) as response:
                    if response.status == 200:
                        data = await response.json()

                        for hit in data.get('hits', []):
                            item = MaterialItem(
                                id=f"pixabay_img_{hit['id']}",
                                title=hit.get('tags', ''),
                                description=f"Pixabay image: {hit.get('tags', '')}",
                                url=hit['pageURL'],
                                download_url=hit['largeImageURL'],
                                thumbnail_url=hit['previewURL'],
                                material_type='image',
                                source='pixabay',
                                tags=hit.get('tags', '').split(', '),
                                license_info={
                                    'license': 'Pixabay License',
                                    'attribution_required': False,
                                    'commercial_use': True,
                                    'author': hit['user'],
                                    'author_url': f"https://pixabay.com/users/{hit['user']}-{hit['user_id']}/"
                                },
                                metadata={
                                    'width': hit['imageWidth'],
                                    'height': hit['imageHeight'],
                                    'size': hit['imageSize'],
                                    'downloads': hit['downloads'],
                                    'likes': hit['likes'],
                                    'views': hit['views']
                                }
                            )

                            item.quality_score = self._calculate_pixabay_quality_score(item)
                            item.relevance_score = self._calculate_relevance_score(item, criteria.keywords)

                            if item.quality_score >= criteria.min_quality:
                                materials.append(item)

        except Exception as e:
            logger.warning(f"Pixabay图片搜索失败: {e}")

        return materials

    async def _search_videos(self, criteria: SearchCriteria) -> List[MaterialItem]:
        """搜索视频"""
        materials = []

        try:
            await self._rate_limit_wait()

            query = ' '.join(criteria.keywords)
            params = {
                'key': self.api_key,
                'q': query,
                'video_type': 'film',
                'category': 'all',
                'min_width': 1920,
                'min_height': 1080,
                'safesearch': 'true' if criteria.safe_search else 'false',
                'per_page': min(criteria.max_results, 200)
            }

            async with aiohttp.ClientSession() as session:
                url = f"{self.base_url}/videos/"
                async with session.get(url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()

                        for hit in data.get('hits', []):
                            # 选择最高质量的视频格式
                            video_url = self._get_best_video_url(hit.get('videos', {}))

                            if video_url:
                                item = MaterialItem(
                                    id=f"pixabay_vid_{hit['id']}",
                                    title=hit.get('tags', ''),
                                    description=f"Pixabay video: {hit.get('tags', '')}",
                                    url=hit['pageURL'],
                                    download_url=video_url,
                                    thumbnail_url=hit['userImageURL'],
                                    material_type='video',
                                    source='pixabay',
                                    tags=hit.get('tags', '').split(', '),
                                    license_info={
                                        'license': 'Pixabay License',
                                        'attribution_required': False,
                                        'commercial_use': True,
                                        'author': hit['user'],
                                        'author_url': f"https://pixabay.com/users/{hit['user']}-{hit['user_id']}/"
                                    },
                                    metadata={
                                        'duration': hit['duration'],
                                        'downloads': hit['downloads'],
                                        'likes': hit['likes'],
                                        'views': hit['views']
                                    }
                                )

                                item.quality_score = self._calculate_video_quality_score(item)
                                item.relevance_score = self._calculate_relevance_score(item, criteria.keywords)

                                if item.quality_score >= criteria.min_quality:
                                    materials.append(item)

        except Exception as e:
            logger.warning(f"Pixabay视频搜索失败: {e}")

        return materials

    def _get_best_video_url(self, videos: Dict) -> Optional[str]:
        """获取最佳质量的视频URL"""
        # 优先级：large > medium > small
        for quality in ['large', 'medium', 'small']:
            if quality in videos:
                return videos[quality]['url']
        return None

    def _calculate_pixabay_quality_score(self, item: MaterialItem) -> float:
        """计算Pixabay素材质量分数"""
        score = 0.5

        metadata = item.metadata

        # 基于下载量、点赞数、浏览量
        downloads = metadata.get('downloads', 0)
        likes = metadata.get('likes', 0)
        views = metadata.get('views', 0)

        if downloads > 1000:
            score += 0.2
        elif downloads > 100:
            score += 0.1

        if likes > 50:
            score += 0.1
        if views > 5000:
            score += 0.1

        # 图片特定评分
        if item.material_type == 'image':
            width = metadata.get('width', 0)
            height = metadata.get('height', 0)
            if width >= 1920 and height >= 1080:
                score += 0.1

        return min(score, 1.0)

    def _calculate_video_quality_score(self, item: MaterialItem) -> float:
        """计算视频质量分数"""
        score = 0.6  # 视频基础分数稍高

        metadata = item.metadata
        duration = metadata.get('duration', 0)

        # 时长评分（5-30秒较好）
        if 5 <= duration <= 30:
            score += 0.2
        elif duration <= 60:
            score += 0.1

        return min(score, 1.0)

    def _calculate_relevance_score(self, item: MaterialItem, keywords: List[str]) -> float:
        """计算相关性分数"""
        text = f"{item.title} {' '.join(item.tags)}".lower()

        matches = 0
        for keyword in keywords:
            if keyword.lower() in text:
                matches += 1

        return matches / len(keywords) if keywords else 0.0

    async def download_material(self, item: MaterialItem, save_path: str) -> Optional[str]:
        """下载素材"""
        try:
            await self._rate_limit_wait()

            async with aiohttp.ClientSession() as session:
                async with session.get(item.download_url) as response:
                    if response.status == 200:
                        content = await response.read()

                        os.makedirs(os.path.dirname(save_path), exist_ok=True)

                        with open(save_path, 'wb') as f:
                            f.write(content)

                        return save_path

        except Exception as e:
            logger.warning(f"Pixabay素材下载失败: {e}")

        return None


class FreesoundSource(BaseMaterialSource):
    """Freesound音频源"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.base_url = "https://freesound.org/apiv2"

    async def search_materials(self, criteria: SearchCriteria) -> List[MaterialItem]:
        """搜索音频素材"""
        if 'audio' not in criteria.material_types:
            return []

        materials = []

        try:
            await self._rate_limit_wait()

            query = ' '.join(criteria.keywords)
            params = {
                'query': query,
                'page_size': min(criteria.max_results, 150),
                'fields': 'id,name,description,tags,license,username,download,previews,duration,filesize,type,channels,samplerate',
                'token': self.api_key
            }

            async with aiohttp.ClientSession() as session:
                url = f"{self.base_url}/search/text/"
                async with session.get(url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()

                        for sound in data.get('results', []):
                            # 只选择合适的音频格式
                            if self._is_suitable_audio(sound):
                                item = MaterialItem(
                                    id=f"freesound_{sound['id']}",
                                    title=sound['name'],
                                    description=sound.get('description', ''),
                                    url=f"https://freesound.org/people/{sound['username']}/sounds/{sound['id']}/",
                                    download_url=sound['download'],
                                    thumbnail_url=sound['previews']['preview-lq-mp3'],
                                    material_type='audio',
                                    source='freesound',
                                    tags=sound.get('tags', []),
                                    license_info={
                                        'license': sound['license'],
                                        'attribution_required': 'CC' in sound['license'],
                                        'commercial_use': self._check_commercial_license(sound['license']),
                                        'author': sound['username'],
                                        'author_url': f"https://freesound.org/people/{sound['username']}/"
                                    },
                                    metadata={
                                        'duration': sound['duration'],
                                        'filesize': sound['filesize'],
                                        'type': sound['type'],
                                        'channels': sound['channels'],
                                        'samplerate': sound['samplerate']
                                    }
                                )

                                item.quality_score = self._calculate_audio_quality_score(item)
                                item.relevance_score = self._calculate_relevance_score(item, criteria.keywords)

                                if item.quality_score >= criteria.min_quality:
                                    materials.append(item)

        except Exception as e:
            logger.warning(f"Freesound音频搜索失败: {e}")

        return materials

    def _is_suitable_audio(self, sound: Dict) -> bool:
        """判断音频是否适合"""
        duration = sound.get('duration', 0)
        file_type = sound.get('type', '').lower()

        # 时长在5秒到5分钟之间
        if not (5 <= duration <= 300):
            return False

        # 支持的音频格式
        if file_type not in ['wav', 'mp3', 'aiff', 'ogg']:
            return False

        return True

    def _check_commercial_license(self, license_name: str) -> bool:
        """检查是否允许商业使用"""
        commercial_licenses = [
            'Creative Commons 0',
            'Creative Commons Attribution',
            'Creative Commons Attribution Noncommercial'
        ]
        return any(cl in license_name for cl in commercial_licenses)

    def _calculate_audio_quality_score(self, item: MaterialItem) -> float:
        """计算音频质量分数"""
        score = 0.5

        metadata = item.metadata

        # 采样率评分
        samplerate = metadata.get('samplerate', 0)
        if samplerate >= 44100:
            score += 0.2
        elif samplerate >= 22050:
            score += 0.1

        # 声道数评分
        channels = metadata.get('channels', 1)
        if channels >= 2:  # 立体声
            score += 0.1

        # 文件大小评分（适中的大小通常质量较好）
        filesize = metadata.get('filesize', 0)
        duration = metadata.get('duration', 1)
        bitrate = (filesize * 8) / (duration * 1000)  # kbps

        if bitrate >= 128:
            score += 0.2
        elif bitrate >= 64:
            score += 0.1

        return min(score, 1.0)

    def _calculate_relevance_score(self, item: MaterialItem, keywords: List[str]) -> float:
        """计算相关性分数"""
        text = f"{item.title} {item.description} {' '.join(item.tags)}".lower()

        matches = 0
        for keyword in keywords:
            if keyword.lower() in text:
                matches += 1

        return matches / len(keywords) if keywords else 0.0

    async def download_material(self, item: MaterialItem, save_path: str) -> Optional[str]:
        """下载音频"""
        try:
            await self._rate_limit_wait()

            headers = {'Authorization': f'Token {self.api_key}'} if self.api_key else {}

            async with aiohttp.ClientSession() as session:
                async with session.get(item.download_url, headers=headers) as response:
                    if response.status == 200:
                        content = await response.read()

                        os.makedirs(os.path.dirname(save_path), exist_ok=True)

                        with open(save_path, 'wb') as f:
                            f.write(content)

                        return save_path

        except Exception as e:
            logger.warning(f"Freesound音频下载失败: {e}")

        return None


class MaterialCollector:
    """智能素材收集器主类"""

    def __init__(self, config_path: str = 'material_collector_config.json'):
        self.config = self._load_config(config_path)
        self.sources = self._initialize_sources()
        self.cache_dir = self.config.get('cache_dir', 'cache/materials')
        self.download_dir = self.config.get('download_dir', 'downloads/materials')
        self.keyword_translator = self._init_keyword_translator()

        # 确保目录存在
        os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(self.download_dir, exist_ok=True)

    def _init_keyword_translator(self) -> Dict[str, str]:
        """初始化关键词翻译词典"""
        return {
            # 历史相关
            '永乐大帝': 'emperor yongle ming dynasty',
            '明朝历史': 'ming dynasty history china',
            '历史书': 'history book ancient china',
            '书籍推荐': 'recommended books reading',
            '阅读体验': 'reading experience books',

            # 通用翻译
            '历史': 'history ancient',
            '书籍': 'books library',
            '阅读': 'reading study',
            '推荐': 'recommended featured',
            '中国': 'china chinese',
            '古代': 'ancient traditional',
            '文化': 'culture cultural',
            '学习': 'learning education',
            '知识': 'knowledge wisdom',

            # 视觉风格
            '传统': 'traditional classic',
            '古典': 'classical vintage',
            '文艺': 'artistic cultural',
            '学术': 'academic scholarly',
            '正式': 'formal professional'
        }

    def _translate_keywords(self, keywords: List[str]) -> List[str]:
        """将中文关键词翻译为英文 - 保持短语完整性"""
        translated = []

        for keyword in keywords:
            # 直接翻译
            if keyword in self.keyword_translator:
                translated_phrase = self.keyword_translator[keyword]
                # 🎯 修复：保持有意义的短语完整，而不是无条件分割
                if self._is_meaningful_phrase(translated_phrase):
                    translated.append(translated_phrase)
                else:
                    translated.extend(translated_phrase.split())
            else:
                # 保留原关键词，并尝试简单翻译
                translated.append(keyword)

                # 简单的组合翻译
                for cn_word, en_words in self.keyword_translator.items():
                    if cn_word in keyword:
                        if self._is_meaningful_phrase(en_words):
                            translated.append(en_words)
                        else:
                            translated.extend(en_words.split())
                        break

        # 去重并保留前8个最相关的关键词
        unique_keywords = list(dict.fromkeys(translated))
        return unique_keywords[:8]

    def _is_meaningful_phrase(self, phrase: str) -> bool:
        """判断是否为有意义的短语，应该保持完整"""
        if not phrase or not phrase.strip():
            return False
        
        words = phrase.strip().split()
        
        # 单个词不需要特殊处理
        if len(words) <= 1:
            return False
        
        # 超过4个词的较长短语，可以分割
        if len(words) > 4:
            return False
        
        # 常见的应该保持完整的短语模式
        meaningful_patterns = [
            'ming dynasty', 'qing dynasty', 'han dynasty', 'tang dynasty',
            'ancient china', 'traditional chinese', 'chinese culture',
            'chinese history', 'chinese art', 'chinese literature',
            'chinese medicine', 'chinese philosophy', 'chinese calligraphy',
            'artificial intelligence', 'machine learning', 'deep learning',
            'computer science', 'data science', 'web development',
            'mobile development', 'software engineering', 'digital marketing',
            'social media', 'user experience', 'user interface',
            'virtual reality', 'augmented reality', 'cloud computing',
            'business intelligence', 'project management', 'supply chain'
        ]
        
        phrase_lower = phrase.lower().strip()
        
        # 检查是否为已知的有意义短语
        if phrase_lower in meaningful_patterns:
            return True
        
        # 检查是否包含朝代、历史等关键词模式
        dynasty_patterns = ['dynasty', 'emperor', 'ancient', 'traditional', 'classical']
        tech_patterns = ['intelligence', 'learning', 'computing', 'development', 'engineering']
        
        for pattern in dynasty_patterns + tech_patterns:
            if pattern in phrase_lower:
                return True
        
        # 对于2-3个词的短语，倾向于保持完整
        if 2 <= len(words) <= 3:
            return True
        
        return False

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """加载配置"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.info(f"配置文件 {config_path} 不存在，将使用默认配置")
            return self._get_default_config()
        except Exception as e:
            logger.warning(f"素材收集器配置加载失败: {e}")
            return self._get_default_config()

    def _get_default_config(self) -> Dict[str, Any]:
        """获取默认配置"""
        return {
            'sources': {
                'unsplash': {
                    'enabled': True,
                    'api_key': '',
                    'rate_limit': 1.0
                },
                'pixabay': {
                    'enabled': True,
                    'api_key': '',
                    'rate_limit': 1.0
                },
                'freesound': {
                    'enabled': True,
                    'api_key': '',
                    'rate_limit': 1.0
                }
            },
            'cache_dir': 'cache/materials',
            'download_dir': 'downloads/materials',
            'auto_download': False,
            'quality_threshold': 0.6,
            'max_concurrent_downloads': 3
        }

    def _initialize_sources(self) -> Dict[str, BaseMaterialSource]:
        """初始化数据源"""
        sources = {}

        source_classes = {
            'unsplash': UnsplashSource,
            'pixabay': PixabaySource,
            'freesound': FreesoundSource
        }

        for source_name, source_class in source_classes.items():
            source_config = self.config.get('sources', {}).get(source_name, {})
            if source_config.get('enabled', False):
                try:
                    sources[source_name] = source_class(source_config)
                    logger.debug(f"素材源 {source_name} 初始化成功")
                except Exception as e:
                    logger.warning(f"素材源 {source_name} 初始化失败: {e}")

        return sources

    async def collect_materials(self,
                                keywords: List[str],
                                material_types: List[str] = None,
                                max_results: int = 50,
                                auto_download: bool = None) -> Dict[str, List[MaterialItem]]:
        """
        收集素材

        Args:
            keywords: 搜索关键词
            material_types: 素材类型列表 ['image', 'video', 'audio']
            max_results: 每个源的最大结果数
            auto_download: 是否自动下载

        Returns:
            按数据源分组的素材列表
        """
        logger.info(f"素材收集开始 - 关键词: {keywords}")
        translated_keywords = self._translate_keywords(keywords)
        logger.debug(f"关键词翻译结果: {translated_keywords}")

        logger.debug(f"目标素材类型: {material_types or ['image', 'video', 'audio']}")
        logger.debug(f"可用素材源: {list(self.sources.keys())}")

        if auto_download is None:
            auto_download = self.config.get('auto_download', False)

        # 创建搜索条件
        criteria = SearchCriteria(
            keywords=translated_keywords,
            material_types=material_types or ['image', 'video', 'audio'],
            max_results=max_results,
            min_quality=self.config.get('quality_threshold', 0.6)
        )

        # 并发搜索所有数据源
        search_tasks = []
        for source_name, source in self.sources.items():
            task = self._search_source(source_name, source, criteria)
            search_tasks.append(task)

        # 等待所有搜索完成
        search_results = await asyncio.gather(*search_tasks, return_exceptions=True)

        # 整理结果
        collected_materials = {}
        total_found = 0

        for i, (source_name, source) in enumerate(self.sources.items()):
            result = search_results[i]
            if isinstance(result, Exception):
                logger.warning(f"{source_name} 素材搜索失败: {result}")
                collected_materials[source_name] = []
            else:
                materials = result
                collected_materials[source_name] = materials
                total_found += len(materials)
                logger.info(f"{source_name} 搜索完成: 找到 {len(materials)} 个素材")

        logger.info(f"素材收集结果: 总计 {total_found} 个素材")

        # 自动下载高质量素材
        if auto_download and total_found > 0:
            await self._auto_download_materials(collected_materials)

        # 保存搜索结果到缓存
        self._save_search_cache(keywords, collected_materials)

        return collected_materials

    async def _search_source(self, source_name: str, source: BaseMaterialSource, criteria: SearchCriteria) -> List[
        MaterialItem]:
        """搜索单个数据源（优化版）"""
        try:
            # 根据素材类型筛选数据源
            source_type_mapping = {
                'pixabay': ['image', 'video'],
                'unsplash': ['image'],
                'freesound': ['audio'],
                'pexels': ['image', 'video']
            }

            supported_types = source_type_mapping.get(source_name, criteria.material_types)

            # 检查是否有匹配的素材类型
            if not any(mtype in supported_types for mtype in criteria.material_types):
                logger.warning(f"⏭️ {source_name} 不支持请求的素材类型 {criteria.material_types}")
                return []

            materials = await source.search_materials(criteria)
            materials.sort(key=lambda x: (x.quality_score + x.relevance_score) / 2, reverse=True)
            return materials

        except Exception as e:
            logger.warning(f"{source_name} 素材源搜索失败: {e}")
            return []

    def _enhance_history_keywords(self, keywords: List[str]) -> List[str]:
        """为历史类内容增强关键词"""
        enhanced = list(keywords)

        # 检测是否为历史内容
        history_indicators = ['历史', '古代', '朝代', '帝王', '传统', '文化']
        is_history_content = any(indicator in ' '.join(keywords) for indicator in history_indicators)

        if is_history_content:
            # 添加通用的历史相关英文关键词
            history_terms = [
                'ancient', 'historical', 'traditional', 'classical',
                'vintage', 'old', 'antique', 'heritage', 'cultural',
                'manuscript', 'scroll', 'archive', 'library', 'scholarly'
            ]
            enhanced.extend(history_terms[:5])  # 添加前5个

        return enhanced

    async def _auto_download_materials(self, collected_materials: Dict[str, List[MaterialItem]]):
        """自动下载高质量素材"""
        logger.info("自动下载高质量素材开始")

        # 收集所有高质量素材
        high_quality_materials = []
        for source_name, materials in collected_materials.items():
            # 选择质量分数最高的前几个
            top_materials = sorted(materials, key=lambda x: x.quality_score, reverse=True)[:5]
            for material in top_materials:
                if material.quality_score >= 0.7:  # 高质量阈值
                    high_quality_materials.append((source_name, material))

        if not high_quality_materials:
            logger.info("未发现符合条件的高质量素材")
            return

        logger.info(f"自动下载列表: {len(high_quality_materials)} 个高质量素材")

        # 限制并发下载数量
        max_concurrent = self.config.get('max_concurrent_downloads', 3)
        semaphore = asyncio.Semaphore(max_concurrent)

        async def download_with_semaphore(source_name: str, material: MaterialItem):
            async with semaphore:
                return await self.download_material(source_name, material)

        # 并发下载
        download_tasks = [
            download_with_semaphore(source_name, material)
            for source_name, material in high_quality_materials
        ]

        results = await asyncio.gather(*download_tasks, return_exceptions=True)

        # 统计下载结果
        success_count = 0
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.debug(f"素材下载失败: {result}")
            elif result:
                success_count += 1
                source_name, material = high_quality_materials[i]
                logger.debug(f"下载成功: {material.title} ({source_name})")

        logger.info(f"自动下载结果: {success_count}/{len(high_quality_materials)} 成功")

    async def download_material(self, source_name: str, material: MaterialItem) -> Optional[str]:
        """下载指定素材"""
        if source_name not in self.sources:
            logger.warning(f"素材源 {source_name} 不可用")
            return None

        # 生成文件路径
        timestamp = int(time.time())
        file_ext = self._get_file_extension(material.download_url)
        filename = f"{material.source}_{material.id}_{timestamp}{file_ext}"

        # 按类型分目录
        type_dir = os.path.join(self.download_dir, material.material_type)
        save_path = os.path.join(type_dir, filename)

        try:
            source = self.sources[source_name]
            downloaded_path = await source.download_material(material, save_path)

            if downloaded_path:
                # 保存素材元数据
                self._save_material_metadata(downloaded_path, material)
                return downloaded_path

        except Exception as e:
            logger.warning(f"Pixabay素材下载失败: {e}")

        return None

    def _get_file_extension(self, url: str) -> str:
        """从URL获取文件扩展名"""
        parsed = urlparse(url)
        path = parsed.path

        if '.' in path:
            return os.path.splitext(path)[1]

        # 默认扩展名
        return '.jpg'

    def _save_material_metadata(self, file_path: str, material: MaterialItem):
        """保存素材元数据"""
        metadata_path = file_path + '.json'

        try:
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(asdict(material), f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"素材元数据保存失败: {e}")

    def _save_search_cache(self, keywords: List[str], results: Dict[str, List[MaterialItem]]):
        """保存搜索结果缓存"""
        try:
            cache_key = hashlib.md5('_'.join(keywords).encode()).hexdigest()
            cache_file = os.path.join(self.cache_dir, f"search_{cache_key}.json")

            # 转换为可序列化格式
            serializable_results = {}
            for source, materials in results.items():
                serializable_results[source] = [asdict(m) for m in materials]

            cache_data = {
                'keywords': keywords,
                'timestamp': time.time(),
                'results': serializable_results
            }

            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache_data, f, ensure_ascii=False, indent=2)

        except Exception as e:
            logger.warning(f"搜索结果缓存保存失败: {e}")

    def get_downloaded_materials(self, material_type: str = None) -> List[Tuple[str, Dict]]:
        """获取已下载的素材列表"""
        downloaded = []

        search_dir = self.download_dir
        if material_type:
            search_dir = os.path.join(self.download_dir, material_type)

        if not os.path.exists(search_dir):
            return downloaded

        for root, dirs, files in os.walk(search_dir):
            for file in files:
                if file.endswith('.json'):
                    continue  # 跳过元数据文件

                file_path = os.path.join(root, file)
                metadata_path = file_path + '.json'

                metadata = {}
                if os.path.exists(metadata_path):
                    try:
                        with open(metadata_path, 'r', encoding='utf-8') as f:
                            metadata = json.load(f)
                    except:
                        pass

                downloaded.append((file_path, metadata))

        return downloaded

    def get_collection_stats(self) -> Dict[str, Any]:
        """获取收集统计信息"""
        stats = {
            'total_downloaded': 0,
            'by_type': {},
            'by_source': {},
            'total_size': 0
        }

        downloaded = self.get_downloaded_materials()

        for file_path, metadata in downloaded:
            stats['total_downloaded'] += 1

            # 按类型统计
            material_type = metadata.get('material_type', 'unknown')
            stats['by_type'][material_type] = stats['by_type'].get(material_type, 0) + 1

            # 按来源统计
            source = metadata.get('source', 'unknown')
            stats['by_source'][source] = stats['by_source'].get(source, 0) + 1

            # 文件大小
            try:
                stats['total_size'] += os.path.getsize(file_path)
            except:
                pass

        return stats


# 使用示例
async def main():
    """示例用法"""
    # 初始化收集器
    collector = MaterialCollector()

    # 收集素材
    keywords = ['technology', 'artificial intelligence', 'future']
    results = await collector.collect_materials(
        keywords=keywords,
        material_types=['image', 'video'],
        max_results=20,
        auto_download=True
    )

    # 打印结果
    for source, materials in results.items():
        logger.info(f"\n{source}:")
        for material in materials[:3]:  # 只显示前3个
            logger.info(f"  - {material.title} (质量: {material.quality_score:.2f})")

    # 获取统计信息
    stats = collector.get_collection_stats()
    logger.info(f"\n统计信息: {stats}")


if __name__ == "__main__":
    asyncio.run(main())