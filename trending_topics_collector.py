#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
热榜话题收集器 - 抓取各大平台热门话题
支持微博、知乎、抖音、百度指数等平台
"""

import json
import time
import asyncio
import requests
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from enum import Enum
import re
import hashlib
from pathlib import Path
import base64
from Crypto.Cipher import AES
from Crypto.Util.Padding import unpad

try:
    import jieba
    import jieba.posseg as pseg
    
    # 添加一些常见人名和词汇到jieba词典
    # 热门人名词典
    celebrity_names = [
        '朱一龙', '吴磊', '倪妮', '那英', '特朗普', '马斯克', '马云', '刘强东',
        '王思聪', '杨幂', '赵丽颖', '迪丽热巴', '杨洋', '易烊千玺', '王俊凯',
        '王源', '肖战', '王一博', '李现', '邓伦'
    ]
    
    # 热门地名词典
    place_names = [
        '东极岛', '洛杉矶', '加州', '韩国', '北京', '上海', '深圳', '杭州',
        '成都', '西安', '重庆', '天津', '南京', '武汉', '广州', '香港',
        '台湾', '新疆', '西藏', '内蒙古'
    ]
    
    # 热门机构/组织词典
    organization_names = [
        '海军陆战队', '歌迷会', '国务院', '外交部', '教育部', '工信部',
        '央视', '人民日报', '新华社', '微博', '抖音', '知乎', '百度',
        '腾讯', '阿里巴巴', '字节跳动'
    ]
    
    # 热门概念词典
    concept_words = [
        '博士毕业', '师弟师妹', '高铁', '人工智能', '区块链', '元宇宙',
        '新能源', '碳中和', '直播带货', '短视频', '网红经济', '在线教育'
    ]
    
    # 批量添加到jieba词典
    for name in celebrity_names:
        jieba.add_word(name, freq=1000, tag='nr')
    
    for place in place_names:
        jieba.add_word(place, freq=800, tag='ns')
        
    for org in organization_names:
        jieba.add_word(org, freq=600, tag='nt')
        
    for concept in concept_words:
        jieba.add_word(concept, freq=400, tag='n')
    
    JIEBA_AVAILABLE = True
except ImportError:
    JIEBA_AVAILABLE = False
    print("建议安装jieba提升关键词提取效果: pip install jieba")

from logger_config import get_logger

logger = get_logger(__name__)


class PlatformType(Enum):
    """支持的平台类型"""
    WEIBO = 1  # 微博
    DOUYIN = 2  # 抖音
    ZHIHU = 3  # 知乎
    TOUTIAO = 4  # 头条
    BAIDU = 5  # 百度


@dataclass
class TopicItem:
    """热榜话题项"""
    title: str
    platform: str
    rank: int
    hot_score: Optional[int] = None
    url: Optional[str] = None
    description: Optional[str] = None
    category: Optional[str] = None
    keywords: List[str] = None
    created_time: str = None
    duration_minutes: Optional[int] = None  # 在榜时长（分钟）
    
    def __post_init__(self):
        if self.created_time is None:
            self.created_time = datetime.now().isoformat()
        if self.keywords is None:
            self.keywords = []


@dataclass 
class TrendingData:
    """热榜数据集合"""
    platform: str
    update_time: str
    topics: List[TopicItem]
    total_count: int
    
    def __post_init__(self):
        if self.update_time is None:
            self.update_time = datetime.now().isoformat()


class HotEngineAPICrawler:
    """热榜引擎API爬虫类"""
    
    def __init__(self):
        self.api_url = "https://hotengineapi.zhaoyizhe.com/hotEngineApi/data/list"
        self.aes_key = "cce1d5a8d58249048623eb26b8b0ea53"
        self.headers = {
            'Accept': 'application/json, text/plain, */*',
            'Accept-Language': 'zh-CN,zh;q=0.9',
            'Connection': 'keep-alive',
            'Origin': 'https://zhihu.zhaoyizhe.com',
            'Referer': 'https://zhihu.zhaoyizhe.com/',
            'Sec-Fetch-Dest': 'empty',
            'Sec-Fetch-Mode': 'cors',
            'Sec-Fetch-Site': 'same-site',
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/137.0.0.0 Safari/537.36',
            'sec-ch-ua': '"Google Chrome";v="137", "Chromium";v="137", "Not/A)Brand";v="24"',
            'sec-ch-ua-mobile': '?0',
            'sec-ch-ua-platform': '"Windows"'
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
    
    def decrypt_aes_data(self, encrypted_base64_data: str) -> Optional[Dict[str, Any]]:
        """解密AES加密的数据"""
        try:
            # 解码Base64
            encrypted_data = base64.b64decode(encrypted_base64_data)
            
            # 创建AES解密器
            key = self.aes_key.encode('utf-8')
            cipher = AES.new(key, AES.MODE_ECB)
            
            # 解密数据
            decrypted_data = cipher.decrypt(encrypted_data)
            
            # 去除填充
            decrypted_data = unpad(decrypted_data, AES.block_size)
            
            # 转换为字符串并解析JSON
            decrypted_text = decrypted_data.decode('utf-8')
            return json.loads(decrypted_text)
            
        except Exception as e:
            logger.error(f"AES解密失败: {e}")
            return None
    
    async def fetch_trending_topics(self, platform_type: PlatformType, page_no: int = 1, page_size: int = 10) -> List[TopicItem]:
        """抓取热门话题"""
        try:
            params = {
                'startDate': None,
                'endDate': None,
                'type': platform_type.value,
                'pageNo': page_no,
                'pageSize': page_size,
                'keyword': None,
                'radioType': 1
            }
            
            logger.info(f"开始抓取平台 {platform_type.name} 的热门话题...")
            
            response = self.session.get(self.api_url, params=params)
            response.raise_for_status()
            
            # 解密响应数据
            encrypted_data = response.text.strip('"')  # 移除首尾引号
            decrypted_data = self.decrypt_aes_data(encrypted_data)
            
            if not decrypted_data:
                logger.error("解密数据失败")
                return []
            
            # 解析数据结构
            logger.info(f"API响应状态: code={decrypted_data.get('code')}, success={decrypted_data.get('success')}")
            
            if decrypted_data.get('code') != 1:
                logger.error(f"API返回错误代码: {decrypted_data.get('code')}, 消息: {decrypted_data.get('message')}")
                return []
            
            # 尝试不同的数据路径
            data_items = []
            data_section = decrypted_data.get('data', {})
            
            if isinstance(data_section, dict):
                # 尝试路径1: data.data.data
                if 'data' in data_section:
                    inner_data = data_section['data']
                    if isinstance(inner_data, dict) and 'data' in inner_data:
                        data_items = inner_data.get('data', [])
                    elif isinstance(inner_data, list):
                        data_items = inner_data
                else:
                    # 尝试直接从data获取
                    if 'topics' in data_section:
                        data_items = data_section['topics']
                    elif 'list' in data_section:
                        data_items = data_section['list']
            elif isinstance(data_section, list):
                data_items = data_section
            
            logger.info(f"解析到 {len(data_items)} 个数据项")
            
            topics = []
            for idx, item in enumerate(data_items, 1):
                # 根据平台类型适配字段名
                if platform_type == PlatformType.BAIDU:
                    # 百度平台字段映射
                    title = item.get('word', '') or item.get('query', '')
                    hot_score = int(item.get('hotScore', 0)) if item.get('hotScore') else 0
                    description = item.get('desc', '')
                    created_time = item.get('updateTime', '')
                else:
                    # 其他平台字段映射
                    title = item.get('topic', '')
                    hot_score = item.get('hotNumber', 0)
                    description = item.get('id', '')
                    created_time = item.get('date', '')
                
                topic = TopicItem(
                    title=title,
                    platform=platform_type.name.lower(),
                    rank=idx,
                    hot_score=hot_score,
                    description=description,
                    keywords=[],  # 先不提取关键词
                    created_time=created_time,
                    duration_minutes=item.get('durations', 0)  # 在榜时长（百度和其他平台相同）
                )
                topics.append(topic)
            
            # 动态更新jieba词典
            self.update_jieba_dictionary(topics)
            
            # 然后提取关键词
            for topic in topics:
                topic.keywords = self.extract_keywords(topic.title, topic.description)
            
            logger.info(f"平台 {platform_type.name} 抓取完成，获得 {len(topics)} 个话题")
            return topics
            
        except Exception as e:
            logger.error(f"抓取平台 {platform_type.name} 热门话题失败: {e}")
            return []
    
    def extract_keywords(self, title: str, description: str = "") -> List[str]:
        """提取关键词"""
        text = f"{title} {description}".strip()
        if not text:
            return []
        
        keywords = []
        
        if JIEBA_AVAILABLE:
            # 使用jieba分词和词性标注
            words = pseg.cut(text)
            
            # 定义词性优先级权重
            word_weights = {
                'nr': 10,  # 人名
                'ns': 9,   # 地名
                'nt': 8,   # 机构名
                'nz': 7,   # 其他专名
                'eng': 6,  # 英文
                'n': 5,    # 名词
                'v': 3,    # 动词
                'vn': 4,   # 动名词
                'a': 2,    # 形容词
                'ad': 1    # 副形词
            }
            
            word_list = []
            for word, flag in words:
                word = word.strip()
                if len(word) < 2:  # 过滤单字符
                    continue
                    
                # 保留有意义的词性
                if flag in word_weights:
                    # 过滤常见停用词
                    if not re.match(r'^[的了在是有和与或、，。！？说去看]', word):
                        weight = word_weights[flag]
                        word_list.append((word, weight))
            
            # 按权重排序，优先保留重要词汇
            word_list.sort(key=lambda x: x[1], reverse=True)
            keywords = [word for word, _ in word_list]
            
            # 补充英文词汇和数字
            english_words = re.findall(r'[A-Z]{2,}|[a-zA-Z]{3,}', text)
            keywords.extend(english_words)
            
            # 提取数字+单位
            numbers = re.findall(r'\d+(?:万|亿|千|百|倍|年|月|日|天|小时)', text)
            keywords.extend(numbers)
            
        else:
            # 降级到正则表达式方案
            # 提取人名（2-4个中文字符）
            names = re.findall(r'[赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜][a-zA-Z\u4e00-\u9fa5]{1,3}', text)
            keywords.extend(names)
            
            # 提取地名和机构名
            locations = re.findall(r'[\u4e00-\u9fa5]{2,4}(?:市|省|县|区|国|州|岛|山|江|河)', text)
            keywords.extend(locations)
            
            # 提取完整的中文词汇
            chinese_words = re.findall(r'[\u4e00-\u9fa5]{2,6}', text)
            meaningful_words = [w for w in chinese_words if len(w) >= 2 and not re.match(r'^[的了在是有和与或]', w)]
            keywords.extend(meaningful_words[:5])
            
            # 提取英文单词和缩写
            english_words = re.findall(r'[A-Z]{2,}|[a-zA-Z]{3,}', text)
            keywords.extend(english_words[:3])
            
            # 提取数字+单位
            numbers = re.findall(r'\d+(?:万|亿|千|百|倍|年|月|日|天|小时)', text)
            keywords.extend(numbers)
        
        # 去重并限制数量，保持顺序
        seen = set()
        unique_keywords = []
        for kw in keywords:
            if kw not in seen and len(kw) >= 2:
                seen.add(kw)
                unique_keywords.append(kw)
                if len(unique_keywords) >= 8:
                    break
        
        return unique_keywords
    
    def update_jieba_dictionary(self, topics: List[TopicItem]) -> None:
        """根据热榜话题动态更新jieba词典"""
        if not JIEBA_AVAILABLE or not topics:
            return
            
        try:
            # 收集所有话题文本
            all_text = " ".join([topic.title for topic in topics if topic.title])
            
            # 检测可能的新词（连续的中文字符，长度2-4）
            potential_words = re.findall(r'[\u4e00-\u9fa5]{2,4}', all_text)
            
            # 统计词频
            word_freq = {}
            for word in potential_words:
                word_freq[word] = word_freq.get(word, 0) + 1
            
            # 添加高频新词到jieba词典
            for word, freq in word_freq.items():
                if freq >= 2 and len(word) >= 2:  # 出现至少2次的词
                    # 判断词性
                    if word.endswith(('公司', '集团', '科技', '网络')):
                        jieba.add_word(word, freq=freq*100, tag='nt')
                    elif word.endswith(('市', '省', '县', '区', '岛', '山', '江', '河')):
                        jieba.add_word(word, freq=freq*100, tag='ns')
                    else:
                        jieba.add_word(word, freq=freq*50, tag='n')
                        
            logger.debug(f"动态更新jieba词典，添加了 {len([w for w, f in word_freq.items() if f >= 2])} 个新词")
            
        except Exception as e:
            logger.warning(f"更新jieba词典失败: {e}")


class BaseCrawler:
    """基础爬虫类"""
    
    def __init__(self, platform: PlatformType):
        self.platform = platform
        self.api_crawler = HotEngineAPICrawler()
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
    
    async def fetch_trending_topics(self) -> List[TopicItem]:
        """抓取热门话题 - 使用统一API"""
        return await self.api_crawler.fetch_trending_topics(self.platform)
    
    def clean_text(self, text: str) -> str:
        """清理文本"""
        if not text:
            return ""
        # 移除特殊字符和多余空格
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    


class WeiboCrawler(BaseCrawler):
    """微博热搜爬虫"""
    
    def __init__(self):
        super().__init__(PlatformType.WEIBO)


class ZhihuCrawler(BaseCrawler):
    """知乎热榜爬虫"""
    
    def __init__(self):
        super().__init__(PlatformType.ZHIHU)


class DouyinCrawler(BaseCrawler):
    """抖音热榜爬虫"""
    
    def __init__(self):
        super().__init__(PlatformType.DOUYIN)


class BaiduCrawler(BaseCrawler):
    """百度热榜爬虫"""
    
    def __init__(self):
        super().__init__(PlatformType.BAIDU)


class ToutiaoCrawler(BaseCrawler):
    """头条热榜爬虫"""
    
    def __init__(self):
        super().__init__(PlatformType.TOUTIAO)


class TrendingTopicsCollector:
    """热榜话题收集器主类"""
    
    def __init__(self, config_path: str = "trending_config.json"):
        self.config_path = config_path
        self.config = self._load_config()
        self.data_dir = Path("trending_data")
        self.data_dir.mkdir(exist_ok=True)
        
        # 初始化各平台爬虫
        self.crawlers = {
            PlatformType.WEIBO: WeiboCrawler(),
            PlatformType.ZHIHU: ZhihuCrawler(),
            PlatformType.DOUYIN: DouyinCrawler(),
            PlatformType.BAIDU: BaiduCrawler(),
            PlatformType.TOUTIAO: ToutiaoCrawler(),
        }
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置"""
        try:
            if Path(self.config_path).exists():
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"加载配置失败，使用默认配置: {e}")
        
        # 默认配置
        return {
            "enabled_platforms": [1, 2, 3, 4, 5],  # 对应平台类型的数值
            "update_interval": 3600,  # 1小时更新一次
            "max_topics_per_platform": 20,
            "data_retention_days": 7,
            "auto_cleanup": True,
            "topic_filtering": {
                "min_hot_score": 1000,
                "blocked_keywords": ["广告", "推广"],
                "preferred_categories": ["科技", "教育", "商业", "媒体"]
            }
        }
    
    async def collect_all_topics(self) -> Dict[str, TrendingData]:
        """收集所有平台的热门话题"""
        logger.info("开始收集所有平台热门话题...")
        
        results = {}
        enabled_platforms = self.config.get("enabled_platforms", [])
        
        for platform_id in enabled_platforms:
            try:
                platform = PlatformType(platform_id)
                if platform in self.crawlers:
                    crawler = self.crawlers[platform]
                    topics = await crawler.fetch_trending_topics()
                    
                    # 过滤话题
                    filtered_topics = self._filter_topics(topics)
                    
                    trending_data = TrendingData(
                        platform=platform.name.lower(),
                        update_time=datetime.now().isoformat(),
                        topics=filtered_topics,
                        total_count=len(filtered_topics)
                    )
                    
                    results[platform.name.lower()] = trending_data
                    
            except Exception as e:
                logger.error(f"收集平台 {platform_id} 话题失败: {e}")
        
        # 保存数据
        await self._save_trending_data(results)
        
        logger.info(f"热门话题收集完成，共收集 {len(results)} 个平台的数据")
        return results
    
    def _filter_topics(self, topics: List[TopicItem]) -> List[TopicItem]:
        """过滤话题"""
        if not topics:
            return []
        
        filtering_config = self.config.get("topic_filtering", {})
        min_hot_score = filtering_config.get("min_hot_score", 0)
        blocked_keywords = filtering_config.get("blocked_keywords", [])
        max_topics = self.config.get("max_topics_per_platform", 20)
        
        filtered = []
        for topic in topics:
            # 检查热度分数
            if topic.hot_score and topic.hot_score < min_hot_score:
                continue
            
            # 检查屏蔽关键词
            if any(keyword in topic.title for keyword in blocked_keywords):
                continue
            
            filtered.append(topic)
        
        # 限制数量
        return filtered[:max_topics]
    
    async def _save_trending_data(self, data: Dict[str, TrendingData]):
        """保存热榜数据"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = self.data_dir / f"trending_{timestamp}.json"
            
            # 转换为可序列化的字典
            serializable_data = {}
            for platform, trending_data in data.items():
                serializable_data[platform] = {
                    "platform": trending_data.platform,
                    "update_time": trending_data.update_time,
                    "total_count": trending_data.total_count,
                    "topics": [asdict(topic) for topic in trending_data.topics]
                }
            
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(serializable_data, f, ensure_ascii=False, indent=2)
            
            # 同时保存最新数据
            latest_file = self.data_dir / "latest.json"
            with open(latest_file, 'w', encoding='utf-8') as f:
                json.dump(serializable_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"热榜数据已保存: {filename}")
            
        except Exception as e:
            logger.error(f"保存热榜数据失败: {e}")
    
    def get_latest_topics(self) -> Dict[str, Any]:
        """获取最新的热门话题"""
        try:
            latest_file = self.data_dir / "latest.json"
            if latest_file.exists():
                with open(latest_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            logger.error(f"读取最新热榜数据失败: {e}")
        
        return {}
    
    def get_recommended_topics(self, domain: str = None, limit: int = 10) -> List[Dict[str, Any]]:
        """获取推荐话题"""
        try:
            latest_data = self.get_latest_topics()
            if not latest_data:
                return []
            
            all_topics = []
            for platform_data in latest_data.values():
                topics = platform_data.get("topics", [])
                all_topics.extend(topics)
            
            # 按热度排序
            all_topics.sort(key=lambda x: x.get("hot_score", 0), reverse=True)
            
            # 如果指定了领域，进行过滤
            if domain:
                filtered_topics = []
                for topic in all_topics:
                    if topic.get("category") == domain or domain in topic.get("keywords", []):
                        filtered_topics.append(topic)
                all_topics = filtered_topics
            
            return all_topics[:limit]
            
        except Exception as e:
            logger.error(f"获取推荐话题失败: {e}")
            return []
    
    async def cleanup_old_data(self):
        """清理旧数据"""
        try:
            if not self.config.get("auto_cleanup", True):
                return
            
            retention_days = self.config.get("data_retention_days", 7)
            cutoff_date = datetime.now() - timedelta(days=retention_days)
            
            for file_path in self.data_dir.glob("trending_*.json"):
                try:
                    # 从文件名提取时间戳
                    timestamp_str = file_path.stem.split("_", 1)[1]
                    file_date = datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                    
                    if file_date < cutoff_date:
                        file_path.unlink()
                        logger.info(f"已删除过期数据文件: {file_path}")
                        
                except Exception as e:
                    logger.warning(f"处理文件 {file_path} 时出错: {e}")
                    
        except Exception as e:
            logger.error(f"清理旧数据失败: {e}")


# 全局实例
trending_collector = TrendingTopicsCollector()


async def main():
    """测试函数"""
    collector = TrendingTopicsCollector()
    
    # 收集热门话题
    results = await collector.collect_all_topics()
    
    # 获取推荐话题
    recommended = collector.get_recommended_topics(limit=5)
    print("推荐话题:")
    for i, topic in enumerate(recommended, 1):
        print(f"{i}. {topic['title']} (平台: {topic['platform']}, 热度: {topic.get('hot_score', 'N/A')})")


if __name__ == "__main__":
    asyncio.run(main())