#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
增强版素材搜索器
实现Top N多数据源搜索策略，提供详细的搜索分析和优化的评分机制
"""

import asyncio
import json
import os
import time
import hashlib
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
from logger_config import get_logger

logger = get_logger(__name__)

# 导入现有的素材收集器
from material_collector import MaterialCollector, MaterialItem, SearchCriteria
from intelligent_material_collector import IntelligentMaterialCollector, MaterialRequirement


@dataclass
class SearchAnalytics:
    """搜索分析数据"""
    search_id: str
    start_time: float
    end_time: float
    duration: float
    keywords: List[str]
    total_sources: int
    successful_sources: int
    failed_sources: List[str]
    source_results: Dict[str, Dict[str, Any]]  # 每个数据源的详细结果
    final_results: List[Dict[str, Any]]  # 最终合并结果
    top_n_per_source: int
    final_top_n: int
    scoring_strategy: str
    quality_threshold: float


@dataclass
class SourceSearchResult:
    """单个数据源搜索结果"""
    source_name: str
    materials: List[MaterialItem]
    search_time: float
    success: bool
    error_message: Optional[str] = None
    returned_count: int = 0
    top_scored_count: int = 0


class EnhancedMaterialSearcher:
    """增强版素材搜索器"""
    
    def __init__(self, config_path: str = 'enhanced_search_config.json'):
        self.config = self._load_config(config_path)
        self.analytics_dir = self.config.get('analytics_dir', 'cache/search_analytics')
        os.makedirs(self.analytics_dir, exist_ok=True)
        
        # 初始化基础收集器
        self.material_collector = MaterialCollector()
        self.intelligent_collector = IntelligentMaterialCollector()
        
        # 搜索策略配置
        self.top_n_per_source = self.config.get('top_n_per_source', 5)
        self.final_top_n = self.config.get('final_top_n', 5)
        self.quality_threshold = self.config.get('quality_threshold', 0.6)
        self.scoring_weights = self.config.get('scoring_weights', {
            'relevance': 0.4,
            'quality': 0.3,
            'source_reliability': 0.2,
            'diversity': 0.1
        })
        
        logger.info(f"增强搜索器已初始化 - 每源Top{self.top_n_per_source}，最终Top{self.final_top_n}")

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """加载配置"""
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            default_config = {
                'top_n_per_source': 5,
                'final_top_n': 5,
                'quality_threshold': 0.6,
                'enable_detailed_logging': True,
                'scoring_weights': {
                    'relevance': 0.4,
                    'quality': 0.3,
                    'source_reliability': 0.2,
                    'diversity': 0.1
                },
                'source_reliability_scores': {
                    'unsplash': 0.9,
                    'pixabay': 0.8,
                    'pexels': 0.85,
                    'freesound': 0.8
                },
                'analytics_dir': 'cache/search_analytics',
                'enable_clip_scoring': True,
                'parallel_search_timeout': 30.0
            }
            
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(default_config, f, ensure_ascii=False, indent=2)
            
            logger.info(f"已创建增强搜索配置文件: {config_path}")
            return default_config

    async def enhanced_search_materials(
        self, 
        keywords: List[str], 
        material_types: List[str] = None,
        top_n_per_source: int = None,
        final_top_n: int = None
    ) -> Tuple[Dict[str, List[MaterialItem]], SearchAnalytics]:
        """
        增强版素材搜索 - Top N多数据源策略
        
        Args:
            keywords: 搜索关键词
            material_types: 素材类型列表
            top_n_per_source: 每个数据源返回的Top N数量
            final_top_n: 最终合并后的Top N数量
        
        Returns:
            (最终素材结果, 搜索分析数据)
        """
        search_id = hashlib.md5(f"{'-'.join(keywords)}_{time.time()}".encode()).hexdigest()[:8]
        start_time = time.time()
        
        # 使用配置或传入的参数
        top_n_per_source = top_n_per_source or self.top_n_per_source
        final_top_n = final_top_n or self.final_top_n
        material_types = material_types or ['image', 'video', 'audio']
        
        logger.info(f"🔍 启动增强搜索 [ID:{search_id}]")
        logger.info(f"   关键词: {keywords}")
        logger.info(f"   素材类型: {material_types}")
        logger.info(f"   策略: 每源Top{top_n_per_source} → 最终Top{final_top_n}")
        
        # 1. 并发搜索所有数据源
        source_results = await self._search_all_sources_parallel(
            keywords, material_types, top_n_per_source
        )
        
        # 2. 分析各数据源结果
        self._analyze_source_results(source_results)
        
        # 3. 合并和重新评分
        merged_results = self._merge_and_rescore_results(source_results, keywords)
        
        # 4. 选择最终Top N
        final_results = self._select_final_top_n(merged_results, final_top_n)
        
        # 5. 生成搜索分析
        end_time = time.time()
        analytics = self._generate_search_analytics(
            search_id, start_time, end_time, keywords, material_types,
            source_results, final_results, top_n_per_source, final_top_n
        )
        
        # 6. 保存分析数据
        self._save_search_analytics(analytics)
        
        # 7. 输出最终结果
        final_materials = {'final_results': final_results}
        
        logger.info(f"✅ 搜索完成 [ID:{search_id}] - 耗时{analytics.duration:.2f}秒")
        logger.info(f"   成功数据源: {analytics.successful_sources}/{analytics.total_sources}")
        logger.info(f"   最终结果: {len(final_results)} 个高质量素材")
        
        return final_materials, analytics

    async def _search_all_sources_parallel(
        self, 
        keywords: List[str], 
        material_types: List[str], 
        top_n_per_source: int
    ) -> Dict[str, SourceSearchResult]:
        """并发搜索所有数据源"""
        logger.info(f"🔄 并发搜索所有数据源 (每源Top{top_n_per_source})")
        
        # 创建搜索条件
        criteria = SearchCriteria(
            keywords=keywords,
            material_types=material_types,
            max_results=top_n_per_source * 2,  # 多取一些，后面筛选Top N
            min_quality=self.quality_threshold
        )
        
        # 获取可用数据源
        available_sources = self.material_collector.sources
        
        # 并发搜索任务
        search_tasks = {}
        for source_name, source in available_sources.items():
            task = self._search_single_source_with_analytics(
                source_name, source, criteria, top_n_per_source
            )
            search_tasks[source_name] = task
        
        # 等待所有搜索完成（带超时）
        timeout = self.config.get('parallel_search_timeout', 30.0)
        try:
            results = await asyncio.wait_for(
                asyncio.gather(*search_tasks.values(), return_exceptions=True),
                timeout=timeout
            )
        except asyncio.TimeoutError:
            logger.warning(f"并发搜索超时 ({timeout}秒)")
            results = [Exception("搜索超时")] * len(search_tasks)
        
        # 整理结果
        source_results = {}
        for i, (source_name, task) in enumerate(search_tasks.items()):
            result = results[i]
            if isinstance(result, Exception):
                source_results[source_name] = SourceSearchResult(
                    source_name=source_name,
                    materials=[],
                    search_time=0,
                    success=False,
                    error_message=str(result)
                )
            else:
                source_results[source_name] = result
        
        return source_results

    async def _search_single_source_with_analytics(
        self, 
        source_name: str, 
        source, 
        criteria: SearchCriteria, 
        top_n: int
    ) -> SourceSearchResult:
        """搜索单个数据源并记录分析数据"""
        start_time = time.time()
        
        try:
            logger.debug(f"   🔍 搜索 {source_name}...")
            
            # 执行搜索
            materials = await source.search_materials(criteria)
            
            # 按综合分数排序并取Top N
            scored_materials = []
            for material in materials:
                enhanced_score = self._calculate_enhanced_score(material, criteria.keywords, source_name)
                material.relevance_score = enhanced_score  # 更新评分
                scored_materials.append(material)
            
            # 排序并取Top N
            scored_materials.sort(key=lambda x: x.relevance_score, reverse=True)
            top_materials = scored_materials[:top_n]
            
            search_time = time.time() - start_time
            
            logger.info(f"   ✅ {source_name}: {len(materials)}个结果 → Top{len(top_materials)} (耗时{search_time:.2f}s)")
            
            return SourceSearchResult(
                source_name=source_name,
                materials=top_materials,
                search_time=search_time,
                success=True,
                returned_count=len(materials),
                top_scored_count=len(top_materials)
            )
            
        except Exception as e:
            search_time = time.time() - start_time
            logger.warning(f"   ❌ {source_name}: 搜索失败 - {e}")
            
            return SourceSearchResult(
                source_name=source_name,
                materials=[],
                search_time=search_time,
                success=False,
                error_message=str(e)
            )

    def _calculate_enhanced_score(self, material: MaterialItem, keywords: List[str], source_name: str) -> float:
        """计算增强评分"""
        weights = self.scoring_weights
        
        # 1. 相关性评分 (已有)
        relevance_score = material.relevance_score or 0.5
        
        # 2. 质量评分 (已有)  
        quality_score = material.quality_score or 0.5
        
        # 3. 数据源可靠性评分
        source_reliability = self.config.get('source_reliability_scores', {}).get(source_name, 0.7)
        
        # 4. 多样性评分 (基于标签数量和独特性)
        diversity_score = min(len(material.tags) / 10.0, 1.0) if material.tags else 0.3
        
        # 综合评分
        final_score = (
            relevance_score * weights['relevance'] +
            quality_score * weights['quality'] +
            source_reliability * weights['source_reliability'] +
            diversity_score * weights['diversity']
        )
        
        return min(final_score, 1.0)

    def _analyze_source_results(self, source_results: Dict[str, SourceSearchResult]):
        """分析各数据源的搜索结果"""
        logger.info("📊 数据源结果分析:")
        
        total_materials = 0
        successful_sources = 0
        
        for source_name, result in source_results.items():
            if result.success:
                successful_sources += 1
                total_materials += len(result.materials)
                
                avg_score = sum(m.relevance_score for m in result.materials) / len(result.materials) if result.materials else 0
                
                logger.info(f"   📈 {source_name}: {len(result.materials)}个 (平均分:{avg_score:.2f})")
                
                # 显示Top 3素材的详细信息
                for i, material in enumerate(result.materials[:3]):
                    logger.debug(f"      {i+1}. {material.title[:50]}... (分:{material.relevance_score:.2f})")
            else:
                logger.warning(f"   ❌ {source_name}: 失败 - {result.error_message}")
        
        logger.info(f"📋 汇总: {successful_sources}/{len(source_results)}个数据源成功，共{total_materials}个素材")

    def _merge_and_rescore_results(
        self, 
        source_results: Dict[str, SourceSearchResult], 
        keywords: List[str]
    ) -> List[Dict[str, Any]]:
        """合并所有数据源结果并重新评分"""
        logger.info("🔄 合并结果并重新评分...")
        
        all_materials = []
        
        # 收集所有素材
        for source_name, result in source_results.items():
            if result.success:
                for material in result.materials:
                    all_materials.append({
                        'source': source_name,
                        'material': material,
                        'original_score': material.relevance_score,
                        'enhanced_score': 0,
                        'score_details': {}
                    })
        
        # 重新计算增强评分
        for item in all_materials:
            material = item['material']
            source = item['source']
            
            # 计算各项评分
            relevance = self._calculate_relevance_score(material, keywords)
            quality = material.quality_score or 0.5
            source_reliability = self.config.get('source_reliability_scores', {}).get(source, 0.7)
            uniqueness = self._calculate_uniqueness_score(material, all_materials)
            
            # 综合评分
            weights = self.scoring_weights
            enhanced_score = (
                relevance * weights['relevance'] +
                quality * weights['quality'] +
                source_reliability * weights['source_reliability'] +
                uniqueness * weights['diversity']
            )
            
            item['enhanced_score'] = enhanced_score
            item['score_details'] = {
                'relevance': relevance,
                'quality': quality,
                'source_reliability': source_reliability,
                'uniqueness': uniqueness
            }
        
        # 按增强评分排序
        all_materials.sort(key=lambda x: x['enhanced_score'], reverse=True)
        
        logger.info(f"🔀 合并完成: {len(all_materials)}个素材重新评分")
        return all_materials

    def _calculate_relevance_score(self, material: MaterialItem, keywords: List[str]) -> float:
        """计算相关性评分"""
        if not keywords:
            return 0.5
        
        text = f"{material.title} {material.description} {' '.join(material.tags)}".lower()
        
        # 关键词匹配
        matches = 0
        for keyword in keywords:
            if keyword.lower() in text:
                matches += 1
        
        basic_score = matches / len(keywords)
        
        # 考虑标题权重更高
        title_matches = sum(1 for kw in keywords if kw.lower() in material.title.lower())
        title_bonus = (title_matches / len(keywords)) * 0.3
        
        return min(basic_score + title_bonus, 1.0)

    def _calculate_uniqueness_score(self, material: MaterialItem, all_materials: List[Dict]) -> float:
        """计算独特性评分（避免重复内容）"""
        current_title = material.title.lower()
        current_tags = set(tag.lower() for tag in material.tags)
        
        similarity_count = 0
        total_compared = 0
        
        for item in all_materials:
            other_material = item['material']
            if other_material.id == material.id:
                continue
                
            total_compared += 1
            
            # 标题相似性
            other_title = other_material.title.lower()
            if self._calculate_text_similarity(current_title, other_title) > 0.7:
                similarity_count += 1
            
            # 标签相似性  
            other_tags = set(tag.lower() for tag in other_material.tags)
            if current_tags and other_tags:
                tag_similarity = len(current_tags & other_tags) / len(current_tags | other_tags)
                if tag_similarity > 0.6:
                    similarity_count += 0.5
        
        if total_compared == 0:
            return 1.0
        
        uniqueness = 1.0 - (similarity_count / total_compared)
        return max(uniqueness, 0.1)  # 最小保留0.1分

    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """计算文本相似性"""
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1 & words2
        union = words1 | words2
        
        return len(intersection) / len(union)

    def _select_final_top_n(self, merged_results: List[Dict], final_top_n: int) -> List[MaterialItem]:
        """选择最终的Top N结果"""
        logger.info(f"🎯 选择最终Top{final_top_n}结果...")
        
        # 取Top N
        final_items = merged_results[:final_top_n]
        
        # 记录详细的选择信息
        logger.info("📋 最终Top素材:")
        for i, item in enumerate(final_items):
            material = item['material']
            score = item['enhanced_score']
            source = item['source']
            details = item['score_details']
            
            logger.info(f"   {i+1}. [{source}] {material.title[:40]}... (分:{score:.3f})")
            logger.debug(f"       评分详情: R:{details['relevance']:.2f} Q:{details['quality']:.2f} "
                        f"S:{details['source_reliability']:.2f} U:{details['uniqueness']:.2f}")
        
        return [item['material'] for item in final_items]

    def _generate_search_analytics(
        self, search_id: str, start_time: float, end_time: float,
        keywords: List[str], material_types: List[str],
        source_results: Dict[str, SourceSearchResult],
        final_results: List[MaterialItem],
        top_n_per_source: int, final_top_n: int
    ) -> SearchAnalytics:
        """生成搜索分析数据"""
        successful_sources = sum(1 for r in source_results.values() if r.success)
        failed_sources = [name for name, r in source_results.items() if not r.success]
        
        # 详细的数据源结果
        source_analytics = {}
        for name, result in source_results.items():
            source_analytics[name] = {
                'success': result.success,
                'search_time': result.search_time,
                'returned_count': result.returned_count,
                'top_scored_count': result.top_scored_count,
                'error_message': result.error_message,
                'materials': [asdict(m) for m in result.materials] if result.success else []
            }
        
        return SearchAnalytics(
            search_id=search_id,
            start_time=start_time,
            end_time=end_time,
            duration=end_time - start_time,
            keywords=keywords,
            total_sources=len(source_results),
            successful_sources=successful_sources,
            failed_sources=failed_sources,
            source_results=source_analytics,
            final_results=[asdict(m) for m in final_results],
            top_n_per_source=top_n_per_source,
            final_top_n=final_top_n,
            scoring_strategy="enhanced_multi_factor",
            quality_threshold=self.quality_threshold
        )

    def _save_search_analytics(self, analytics: SearchAnalytics):
        """保存搜索分析数据"""
        if not self.config.get('enable_detailed_logging', True):
            return
            
        try:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"search_{analytics.search_id}_{timestamp}.json"
            filepath = os.path.join(self.analytics_dir, filename)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(asdict(analytics), f, ensure_ascii=False, indent=2)
            
            logger.debug(f"搜索分析已保存: {filepath}")
            
        except Exception as e:
            logger.warning(f"搜索分析保存失败: {e}")

    def get_recent_analytics(self, limit: int = 10) -> List[SearchAnalytics]:
        """获取最近的搜索分析"""
        analytics_files = []
        
        if os.path.exists(self.analytics_dir):
            for filename in os.listdir(self.analytics_dir):
                if filename.startswith('search_') and filename.endswith('.json'):
                    filepath = os.path.join(self.analytics_dir, filename)
                    analytics_files.append((filepath, os.path.getmtime(filepath)))
        
        # 按时间排序
        analytics_files.sort(key=lambda x: x[1], reverse=True)
        
        # 加载最近的分析数据
        recent_analytics = []
        for filepath, _ in analytics_files[:limit]:
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    recent_analytics.append(SearchAnalytics(**data))
            except Exception as e:
                logger.warning(f"加载分析文件失败 {filepath}: {e}")
        
        return recent_analytics

    def generate_performance_report(self) -> Dict[str, Any]:
        """生成性能报告"""
        recent_analytics = self.get_recent_analytics(50)  # 最近50次搜索
        
        if not recent_analytics:
            return {'message': '暂无搜索数据'}
        
        # 计算统计数据
        total_searches = len(recent_analytics)
        avg_duration = sum(a.duration for a in recent_analytics) / total_searches
        avg_success_rate = sum(a.successful_sources / a.total_sources for a in recent_analytics) / total_searches
        
        # 数据源性能统计
        source_stats = {}
        for analytics in recent_analytics:
            for source_name, source_data in analytics.source_results.items():
                if source_name not in source_stats:
                    source_stats[source_name] = {
                        'total_searches': 0,
                        'successful_searches': 0,
                        'total_time': 0,
                        'total_materials': 0
                    }
                
                stats = source_stats[source_name]
                stats['total_searches'] += 1
                if source_data['success']:
                    stats['successful_searches'] += 1
                    stats['total_time'] += source_data['search_time']
                    stats['total_materials'] += source_data['returned_count']
        
        # 计算数据源性能指标
        source_performance = {}
        for source_name, stats in source_stats.items():
            if stats['total_searches'] > 0:
                success_rate = stats['successful_searches'] / stats['total_searches']
                avg_time = stats['total_time'] / max(stats['successful_searches'], 1)
                avg_materials = stats['total_materials'] / max(stats['successful_searches'], 1)
                
                source_performance[source_name] = {
                    'success_rate': success_rate,
                    'avg_search_time': avg_time,
                    'avg_materials_per_search': avg_materials,
                    'total_searches': stats['total_searches']
                }
        
        return {
            'summary': {
                'total_searches': total_searches,
                'avg_duration': avg_duration,
                'avg_success_rate': avg_success_rate,
                'analysis_period': f"最近{total_searches}次搜索"
            },
            'source_performance': source_performance,
            'recommendations': self._generate_optimization_recommendations(source_performance)
        }

    def _generate_optimization_recommendations(self, source_performance: Dict) -> List[str]:
        """生成优化建议"""
        recommendations = []
        
        for source_name, perf in source_performance.items():
            if perf['success_rate'] < 0.8:
                recommendations.append(f"{source_name}数据源成功率较低({perf['success_rate']:.1%})，建议检查API配置")
            
            if perf['avg_search_time'] > 5.0:
                recommendations.append(f"{source_name}数据源响应较慢({perf['avg_search_time']:.1f}秒)，建议优化网络或增加超时设置")
            
            if perf['avg_materials_per_search'] < 3:
                recommendations.append(f"{source_name}数据源返回素材较少，建议调整搜索策略或关键词")
        
        if not recommendations:
            recommendations.append("所有数据源性能良好，继续保持当前配置")
        
        return recommendations


# 使用示例
async def main():
    """使用示例"""
    searcher = EnhancedMaterialSearcher()
    
    # 执行增强搜索
    keywords = ['technology', 'artificial intelligence', 'future']
    results, analytics = await searcher.enhanced_search_materials(
        keywords=keywords,
        material_types=['image'],
        top_n_per_source=5,
        final_top_n=5
    )
    
    print(f"\n搜索完成 - ID: {analytics.search_id}")
    print(f"耗时: {analytics.duration:.2f}秒")
    print(f"成功数据源: {analytics.successful_sources}/{analytics.total_sources}")
    print(f"最终结果: {len(results['final_results'])}个素材")
    
    # 生成性能报告
    report = searcher.generate_performance_report()
    print(f"\n性能报告: {report['summary']}")


if __name__ == '__main__':
    asyncio.run(main())