#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
主题推荐引擎 - 基于热榜数据智能推荐视频制作主题
"""

import json
import math
import re
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter, defaultdict

from logger_config import get_logger
from trending_topics_collector import TrendingTopicsCollector, TopicItem

logger = get_logger(__name__)


@dataclass
class TopicScore:
    """话题评分"""
    topic: TopicItem
    total_score: float
    sub_scores: Dict[str, float]
    recommendation_reason: str
    video_potential: str
    suggested_angle: str


@dataclass
class RecommendationResult:
    """推荐结果"""
    recommended_topics: List[TopicScore]
    trending_keywords: List[str]
    domain_insights: Dict[str, Any]
    update_time: str
    analysis_summary: str


class TopicAnalyzer:
    """话题分析器"""
    
    def __init__(self):
        self.video_keywords = {
            "高潜力": ["教程", "解析", "分析", "评测", "对比", "揭秘", "深度", "专业"],
            "热门": ["热门", "火爆", "爆红", "刷屏", "现象级", "病毒式"],
            "知识型": ["科普", "知识", "学习", "技能", "方法", "策略", "原理"],
            "争议型": ["争议", "讨论", "辩论", "观点", "看法", "态度"],
            "故事型": ["故事", "案例", "经历", "体验", "历程", "背后"]
        }
        
        self.domain_keywords = {
            "科技": ["AI", "人工智能", "技术", "互联网", "数码", "软件", "算法", "编程"],
            "商业": ["创业", "商业", "投资", "财经", "市场", "经济", "公司", "CEO"],
            "教育": ["教育", "学习", "课程", "培训", "技能", "知识", "书籍", "考试"],
            "娱乐": ["电影", "音乐", "游戏", "明星", "综艺", "剧集", "娱乐", "文化"],
            "生活": ["生活", "健康", "美食", "旅游", "时尚", "家居", "情感", "社交"],
            "时事": ["新闻", "政策", "社会", "国际", "热点", "事件", "现象", "趋势"]
        }
    
    def analyze_video_potential(self, topic: TopicItem) -> Tuple[float, str]:
        """分析话题的视频制作潜力"""
        score = 0.0
        reasons = []
        
        title = topic.title.lower()
        description = (topic.description or "").lower()
        combined_text = f"{title} {description}"
        
        # 1. 关键词匹配分析
        for category, keywords in self.video_keywords.items():
            matches = sum(1 for keyword in keywords if keyword in combined_text)
            if matches > 0:
                category_score = min(matches * 0.2, 1.0)
                score += category_score
                reasons.append(f"{category}内容({matches}个匹配)")
        
        # 2. 内容长度和深度分析
        content_length = len(combined_text)
        if content_length > 50:
            score += 0.3
            reasons.append("内容丰富")
        
        # 3. 话题热度分析
        if topic.hot_score:
            # 热度分数归一化到0-1
            heat_score = min(topic.hot_score / 1000000, 1.0)
            score += heat_score * 0.5
            reasons.append(f"热度高({topic.hot_score})")
        
        # 4. 平台特征分析
        platform_bonus = {
            "zhihu": 0.3,  # 知乎偏向深度内容
            "weibo": 0.2,  # 微博偏向热点
            "douyin": 0.4, # 抖音偏向视频
            "baidu_index": 0.1  # 百度指数偏向搜索
        }
        score += platform_bonus.get(topic.platform, 0)
        
        # 5. 争议性和讨论性分析
        discussion_keywords = ["如何看待", "怎么样", "值得", "应该", "为什么"]
        if any(keyword in combined_text for keyword in discussion_keywords):
            score += 0.3
            reasons.append("具有讨论性")
        
        # 限制分数范围
        score = min(score, 1.0)
        
        return score, "; ".join(reasons) if reasons else "常规内容"
    
    def detect_domain(self, topic: TopicItem) -> str:
        """检测话题所属领域"""
        combined_text = f"{topic.title} {topic.description or ''} {' '.join(topic.keywords or [])}"
        
        domain_scores = {}
        for domain, keywords in self.domain_keywords.items():
            score = sum(1 for keyword in keywords if keyword in combined_text)
            if score > 0:
                domain_scores[domain] = score
        
        if not domain_scores:
            return "通用"
        
        return max(domain_scores.items(), key=lambda x: x[1])[0]
    
    def suggest_video_angle(self, topic: TopicItem) -> str:
        """建议视频角度"""
        title = topic.title.lower()
        description = (topic.description or "").lower()
        domain = self.detect_domain(topic)
        
        # 根据内容特征推荐角度
        if "如何" in title or "怎么" in title:
            return "教程解析型 - 分步骤详细讲解"
        elif "分析" in title or "解读" in title:
            return "深度分析型 - 多角度专业解读"
        elif "对比" in title or "PK" in title:
            return "对比评测型 - 横向对比分析"
        elif "揭秘" in title or "真相" in title:
            return "探秘揭露型 - 深挖背后故事"
        elif "趋势" in title or "未来" in title:
            return "趋势预测型 - 前瞻性分析"
        elif domain == "科技":
            return "科技解读型 - 技术原理+应用前景"
        elif domain == "商业":
            return "商业案例型 - 成功经验+失败教训"
        elif domain == "教育":
            return "知识科普型 - 通俗易懂+实用指导"
        else:
            return "热点解读型 - 事件背景+多维分析"


class TopicRecommendationEngine:
    """主题推荐引擎"""
    
    def __init__(self, config_path: str = "trending_config.json"):
        self.config_path = config_path
        self.config = self._load_config()
        self.analyzer = TopicAnalyzer()
        self.trending_collector = TrendingTopicsCollector(config_path)
        
        # 评分权重
        self.scoring_weights = self.config.get("topic_recommendation", {}).get("scoring_weights", {
            "hot_score": 0.3,
            "video_potential": 0.4,
            "trend_growth": 0.1,
            "domain_relevance": 0.2
        })
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置"""
        try:
            if Path(self.config_path).exists():
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"加载配置失败: {e}")
        return {}
    
    def calculate_topic_score(self, topic: TopicItem, domain_context: str = None) -> TopicScore:
        """计算话题综合评分"""
        sub_scores = {}
        
        # 1. 热度分数 (0-1)
        if topic.hot_score:
            heat_score = min(topic.hot_score / 2000000, 1.0)  # 200万为满分
        else:
            heat_score = 0.3  # 默认分数
        sub_scores["热度分数"] = heat_score
        
        # 2. 视频制作潜力分数 (0-1)
        video_potential_score, video_reason = self.analyzer.analyze_video_potential(topic)
        sub_scores["视频潜力"] = video_potential_score
        
        # 3. 趋势增长分数 (暂时使用热度排名反向计算)
        if topic.rank <= 5:
            trend_score = 1.0
        elif topic.rank <= 10:
            trend_score = 0.8
        elif topic.rank <= 20:
            trend_score = 0.6
        else:
            trend_score = 0.3
        sub_scores["趋势增长"] = trend_score
        
        # 4. 领域相关性分数
        detected_domain = self.analyzer.detect_domain(topic)
        if domain_context and detected_domain == domain_context:
            domain_score = 1.0
        elif detected_domain in ["科技", "教育", "商业"]:  # 适合做视频的高价值领域
            domain_score = 0.8
        else:
            domain_score = 0.5
        sub_scores["领域相关性"] = domain_score
        
        # 计算加权总分
        total_score = (
            sub_scores["热度分数"] * self.scoring_weights["hot_score"] +
            sub_scores["视频潜力"] * self.scoring_weights["video_potential"] +
            sub_scores["趋势增长"] * self.scoring_weights["trend_growth"] +
            sub_scores["领域相关性"] * self.scoring_weights["domain_relevance"]
        )
        
        # 生成推荐理由
        reason_parts = []
        if sub_scores["热度分数"] > 0.7:
            reason_parts.append("热度极高")
        if sub_scores["视频潜力"] > 0.6:
            reason_parts.append("适合视频化")
        if sub_scores["趋势增长"] > 0.8:
            reason_parts.append("趋势上升")
        if sub_scores["领域相关性"] > 0.7:
            reason_parts.append("领域匹配")
        
        recommendation_reason = "; ".join(reason_parts) if reason_parts else "综合表现良好"
        
        # 建议视频角度
        suggested_angle = self.analyzer.suggest_video_angle(topic)
        
        return TopicScore(
            topic=topic,
            total_score=total_score,
            sub_scores=sub_scores,
            recommendation_reason=recommendation_reason,
            video_potential=video_reason,
            suggested_angle=suggested_angle
        )
    
    def get_recommendations(self, 
                          domain: str = None, 
                          limit: int = 10,
                          min_score: float = 0.5) -> RecommendationResult:
        """获取主题推荐"""
        try:
            logger.info(f"开始生成主题推荐 (领域: {domain}, 限制: {limit})")
            
            # 获取最新热榜数据
            latest_topics_data = self.trending_collector.get_latest_topics()
            if not latest_topics_data:
                logger.warning("没有找到热榜数据")
                return self._empty_result()
            
            # 收集所有话题
            all_topics = []
            for platform, platform_data in latest_topics_data.items():
                topics_data = platform_data.get("topics", [])
                for topic_data in topics_data:
                    # 重构TopicItem对象
                    topic = TopicItem(
                        title=topic_data["title"],
                        platform=topic_data["platform"],
                        rank=topic_data["rank"],
                        hot_score=topic_data.get("hot_score"),
                        url=topic_data.get("url"),
                        description=topic_data.get("description"),
                        category=topic_data.get("category"),
                        keywords=topic_data.get("keywords", []),
                        created_time=topic_data.get("created_time")
                    )
                    all_topics.append(topic)
            
            logger.info(f"收集到 {len(all_topics)} 个话题")
            
            # 计算每个话题的评分
            scored_topics = []
            for topic in all_topics:
                try:
                    topic_score = self.calculate_topic_score(topic, domain)
                    if topic_score.total_score >= min_score:
                        scored_topics.append(topic_score)
                except Exception as e:
                    logger.warning(f"计算话题评分失败: {topic.title} - {e}")
                    continue
            
            # 按总分排序
            scored_topics.sort(key=lambda x: x.total_score, reverse=True)
            recommended_topics = scored_topics[:limit]
            
            # 分析热门关键词
            trending_keywords = self._extract_trending_keywords(all_topics)
            
            # 生成领域洞察
            domain_insights = self._generate_domain_insights(all_topics)
            
            # 生成分析摘要
            analysis_summary = self._generate_analysis_summary(recommended_topics, domain_insights)
            
            result = RecommendationResult(
                recommended_topics=recommended_topics,
                trending_keywords=trending_keywords,
                domain_insights=domain_insights,
                update_time=datetime.now().isoformat(),
                analysis_summary=analysis_summary
            )
            
            logger.info(f"主题推荐生成完成，推荐 {len(recommended_topics)} 个话题")
            return result
            
        except Exception as e:
            logger.error(f"生成主题推荐失败: {e}")
            return self._empty_result()
    
    def _extract_trending_keywords(self, topics: List[TopicItem], limit: int = 20) -> List[str]:
        """提取热门关键词"""
        try:
            all_keywords = []
            for topic in topics:
                # 从标题提取关键词
                title_keywords = re.findall(r'[\u4e00-\u9fa5]{2,4}', topic.title)
                all_keywords.extend(title_keywords)
                
                # 从已有关键词中提取
                if topic.keywords:
                    all_keywords.extend(topic.keywords)
            
            # 统计词频
            keyword_counts = Counter(all_keywords)
            
            # 过滤停用词
            stop_words = {"的", "是", "在", "了", "和", "有", "为", "也", "都", "不", "这", "那", "就", "要", "可以"}
            filtered_keywords = [(kw, count) for kw, count in keyword_counts.items() 
                               if kw not in stop_words and len(kw) >= 2]
            
            # 按频次排序并返回
            filtered_keywords.sort(key=lambda x: x[1], reverse=True)
            return [kw for kw, _ in filtered_keywords[:limit]]
            
        except Exception as e:
            logger.error(f"提取热门关键词失败: {e}")
            return []
    
    def _generate_domain_insights(self, topics: List[TopicItem]) -> Dict[str, Any]:
        """生成领域洞察"""
        try:
            domain_stats = defaultdict(list)
            platform_stats = defaultdict(int)
            
            for topic in topics:
                domain = self.analyzer.detect_domain(topic)
                domain_stats[domain].append(topic)
                platform_stats[topic.platform] += 1
            
            insights = {
                "domain_distribution": {
                    domain: len(topics_list) for domain, topics_list in domain_stats.items()
                },
                "platform_activity": dict(platform_stats),
                "hot_domains": sorted(domain_stats.keys(), 
                                    key=lambda x: len(domain_stats[x]), reverse=True)[:5],
                "domain_recommendations": {}
            }
            
            # 为每个热门领域生成建议
            for domain in insights["hot_domains"]:
                domain_topics = domain_stats[domain]
                avg_score = sum(topic.hot_score or 0 for topic in domain_topics) / len(domain_topics)
                insights["domain_recommendations"][domain] = {
                    "topic_count": len(domain_topics),
                    "avg_hot_score": int(avg_score),
                    "recommendation": f"{domain}领域话题丰富，平均热度{int(avg_score)}，适合深度挖掘"
                }
            
            return insights
            
        except Exception as e:
            logger.error(f"生成领域洞察失败: {e}")
            return {}
    
    def _generate_analysis_summary(self, recommended_topics: List[TopicScore], 
                                 domain_insights: Dict[str, Any]) -> str:
        """生成分析摘要"""
        try:
            if not recommended_topics:
                return "暂无推荐话题"
            
            # 基本统计
            total_topics = len(recommended_topics)
            avg_score = sum(topic.total_score for topic in recommended_topics) / total_topics
            
            # 最高分话题
            top_topic = recommended_topics[0]
            
            # 平台分布
            platform_dist = Counter(topic.topic.platform for topic in recommended_topics)
            top_platform = platform_dist.most_common(1)[0][0] if platform_dist else "未知"
            
            # 领域分布
            hot_domains = domain_insights.get("hot_domains", [])[:3]
            
            summary = f"""本次分析共推荐 {total_topics} 个优质话题，平均评分 {avg_score:.2f}。
推荐榜首：《{top_topic.topic.title}》(评分: {top_topic.total_score:.2f})
主要来源：{top_platform} 平台
热门领域：{', '.join(hot_domains) if hot_domains else '多领域均衡'}
推荐理由：{top_topic.recommendation_reason}"""
            
            return summary
            
        except Exception as e:
            logger.error(f"生成分析摘要失败: {e}")
            return "分析摘要生成失败"
    
    def _empty_result(self) -> RecommendationResult:
        """返回空结果"""
        return RecommendationResult(
            recommended_topics=[],
            trending_keywords=[],
            domain_insights={},
            update_time=datetime.now().isoformat(),
            analysis_summary="暂无推荐数据"
        )
    
    def save_recommendations(self, result: RecommendationResult, filename: str = None):
        """保存推荐结果"""
        try:
            if not filename:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"recommendations_{timestamp}.json"
            
            # 创建输出目录
            output_dir = Path("trending_data")
            output_dir.mkdir(exist_ok=True)
            
            filepath = output_dir / filename
            
            # 序列化结果
            serializable_result = {
                "recommended_topics": [
                    {
                        "topic": asdict(score.topic),
                        "total_score": score.total_score,
                        "sub_scores": score.sub_scores,
                        "recommendation_reason": score.recommendation_reason,
                        "video_potential": score.video_potential,
                        "suggested_angle": score.suggested_angle
                    }
                    for score in result.recommended_topics
                ],
                "trending_keywords": result.trending_keywords,
                "domain_insights": result.domain_insights,
                "update_time": result.update_time,
                "analysis_summary": result.analysis_summary
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(serializable_result, f, ensure_ascii=False, indent=2)
            
            logger.info(f"推荐结果已保存: {filepath}")
            
        except Exception as e:
            logger.error(f"保存推荐结果失败: {e}")


# 全局实例
recommendation_engine = TopicRecommendationEngine()


async def main():
    """测试函数"""
    engine = TopicRecommendationEngine()
    
    # 生成推荐
    result = engine.get_recommendations(domain="科技", limit=5)
    
    print(f"=== 主题推荐结果 ===")
    print(f"分析摘要: {result.analysis_summary}")
    print(f"\n=== 推荐话题 ===")
    
    for i, topic_score in enumerate(result.recommended_topics, 1):
        print(f"\n{i}. {topic_score.topic.title}")
        print(f"   平台: {topic_score.topic.platform} | 排名: {topic_score.topic.rank} | 评分: {topic_score.total_score:.3f}")
        print(f"   推荐理由: {topic_score.recommendation_reason}")
        print(f"   视频角度: {topic_score.suggested_angle}")
        print(f"   详细评分: {topic_score.sub_scores}")
    
    print(f"\n=== 热门关键词 ===")
    print(", ".join(result.trending_keywords[:10]))
    
    # 保存结果
    engine.save_recommendations(result)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())