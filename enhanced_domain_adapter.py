#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
增强版多领域适配器模块
支持体育、美食、旅游等更多领域
"""

import json
import os
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from enum import Enum
from logger_config import get_logger

logger = get_logger(__name__)


class ContentDomain(Enum):
    """内容领域枚举"""
    HISTORY = "history"
    GAMING = "gaming"
    TECH = "tech"
    BOOK_REVIEW = "book_review"
    EDUCATION = "education"
    # === 新增领域 ===
    SPORTS = "sports"
    FOOD = "food"
    TRAVEL = "travel"
    FITNESS = "fitness"
    MUSIC = "music"
    FASHION = "fashion"
    LIFESTYLE = "lifestyle"
    BUSINESS = "business"
    SCIENCE = "science"
    ART = "art"


@dataclass
class DomainStyle:
    """领域样式配置"""
    name: str
    description: str
    color_scheme: List[str]
    font_preferences: List[str]
    bgm_preferences: List[str]
    transition_styles: List[str]
    effect_styles: List[str]
    video_aspect_ratio: str
    typical_duration: tuple  # (min, max) seconds
    energy_level: str  # low, medium, high
    visual_style: str  # minimalist, dynamic, elegant, etc.
    target_audience: List[str]
    trending_elements: List[str]


class EnhancedDomainAdapter:
    """增强版领域适配器"""

    def __init__(self, config_path: str = "domain_configs.json"):
        self.config_path = config_path
        self.domain_configs = self._load_domain_configs()
        self.trend_keywords = self._load_trend_keywords()

    def _load_domain_configs(self) -> Dict[str, DomainStyle]:
        """加载领域配置"""

        # === 基础领域配置（保持兼容性） ===
        base_configs = {
            'history': DomainStyle(
                name='history',
                description='历史文化内容',
                color_scheme=['#8B4513', '#D2691E', '#FFD700', '#F4E4BC'],
                font_preferences=['STXINGKA.TTF', 'KaiTi', 'Times New Roman'],
                bgm_preferences=['epic', 'orchestral', 'chinese_traditional', 'dramatic'],
                transition_styles=['fade', 'dissolve', 'cross_dissolve'],
                effect_styles=['vignette', 'sepia', 'film_grain', 'vintage'],
                video_aspect_ratio='16:9',
                typical_duration=(180, 600),  # 3-10分钟
                energy_level='medium',
                visual_style='elegant',
                target_audience=['history_enthusiasts', 'students', 'general_public'],
                trending_elements=['timeline_graphics', 'map_overlays', 'document_effects']
            ),

            'gaming': DomainStyle(
                name='gaming',
                description='游戏娱乐内容',
                color_scheme=['#00FFFF', '#FF00FF', '#00FF00', '#FFFF00'],
                font_preferences=['Impact', 'Arial Black', 'Orbitron'],
                bgm_preferences=['electronic', 'dubstep', 'rock', 'energetic'],
                transition_styles=['glitch', 'zoom', 'slide', 'matrix'],
                effect_styles=['chromatic_aberration', 'bloom', 'motion_blur', 'neon_glow'],
                video_aspect_ratio='16:9',
                typical_duration=(60, 300),  # 1-5分钟
                energy_level='high',
                visual_style='dynamic',
                target_audience=['gamers', 'esports_fans', 'tech_enthusiasts'],
                trending_elements=['kill_highlights', 'combo_effects', 'score_displays']
            ),

            'tech': DomainStyle(
                name='tech',
                description='科技数码内容',
                color_scheme=['#0a0a0a', '#1a1a2e', '#16213e', '#0f3460'],
                font_preferences=['Arial', 'Roboto', 'Source Code Pro'],
                bgm_preferences=['upbeat', 'electronic', 'ambient', 'modern'],
                transition_styles=['slide', 'matrix', 'digital_wipe'],
                effect_styles=['hologram', 'scan_lines', 'data_stream', 'tech_grid'],
                video_aspect_ratio='16:9',
                typical_duration=(120, 480),  # 2-8分钟
                energy_level='medium',
                visual_style='minimalist',
                target_audience=['tech_professionals', 'developers', 'early_adopters'],
                trending_elements=['code_overlays', 'circuit_graphics', 'ai_animations']
            ),

            'book_review': DomainStyle(
                name='book_review',
                description='书评、读书分享内容',
                color_scheme=['#F5DEB3', '#D2B48C', '#A0522D', '#5F4B32'],
                font_preferences=['STXINGKA.TTF', 'KaiTi', 'SongTi', 'Georgia'],
                bgm_preferences=['calm', 'piano', 'acoustic', 'ambient', 'relaxing'],
                transition_styles=['fade', 'dissolve', 'book_page_turn', 'soft_wipe'],
                effect_styles=['vignette', 'soft_focus', 'paper_texture', 'light_leaks'],
                video_aspect_ratio='9:16',
                typical_duration=(60, 300),
                energy_level='low',
                visual_style='intellectual',
                target_audience=['readers', 'students', 'book_lovers', 'knowledge_seekers'],
                trending_elements=['quote_overlays', 'author_info', 'book_cover_reveal', 'mind_map_graphics']
            ),

            # === 新增领域配置 ===
            'sports': DomainStyle(
                name='sports',
                description='体育运动内容',
                color_scheme=['#FF4500', '#32CD32', '#1E90FF', '#FFD700'],
                font_preferences=['Impact', 'Arial Black', 'Bebas Neue'],
                bgm_preferences=['energetic', 'pump_up', 'rock', 'electronic'],
                transition_styles=['impact', 'zoom', 'swipe', 'speed_lines'],
                effect_styles=['speed_lines', 'lens_flare', 'motion_blur', 'particle_burst'],
                video_aspect_ratio='16:9',
                typical_duration=(30, 180),  # 30秒-3分钟
                energy_level='high',
                visual_style='dynamic',
                target_audience=['sports_fans', 'athletes', 'fitness_enthusiasts'],
                trending_elements=['score_graphics', 'performance_stats', 'slow_motion', 'action_replays']
            ),

            'food': DomainStyle(
                name='food',
                description='美食烹饪内容',
                color_scheme=['#FF6B35', '#F7931E', '#FFE066', '#06D6A0'],
                font_preferences=['Playfair Display', 'Georgia', 'Cormorant Garamond'],
                bgm_preferences=['upbeat', 'acoustic', 'jazzy', 'ambient'],
                transition_styles=['fade', 'slide', 'ingredient_drop', 'cooking_steam'],
                effect_styles=['warm_filter', 'food_glow', 'steam_effect', 'sizzle_particles'],
                video_aspect_ratio='9:16',  # 适合TikTok/Instagram
                typical_duration=(15, 90),  # 15秒-1.5分钟
                energy_level='medium',
                visual_style='appetizing',
                target_audience=['food_lovers', 'home_cooks', 'social_media_users'],
                trending_elements=['recipe_overlays', 'ingredient_animations', 'cooking_timers', 'taste_reactions']
            ),

            'travel': DomainStyle(
                name='travel',
                description='旅游探索内容',
                color_scheme=['#4ECDC4', '#44A08D', '#093637', '#F38BA8'],
                font_preferences=['Montserrat', 'Open Sans', 'Lato'],
                bgm_preferences=['uplifting', 'world_music', 'ambient', 'adventure'],
                transition_styles=['panoramic_sweep', 'map_zoom', 'journey_path'],
                effect_styles=['lens_flare', 'golden_hour', 'wanderlust_filter', 'location_pins'],
                video_aspect_ratio='16:9',
                typical_duration=(60, 300),  # 1-5分钟
                energy_level='medium',
                visual_style='scenic',
                target_audience=['travelers', 'adventure_seekers', 'culture_enthusiasts'],
                trending_elements=['location_tags', 'weather_info', 'cultural_insights', 'travel_tips']
            ),

            'fitness': DomainStyle(
                name='fitness',
                description='健身运动内容',
                color_scheme=['#FF0844', '#FFB199', '#4B8BBE', '#306998'],
                font_preferences=['Roboto', 'Arial Black', 'Oswald'],
                bgm_preferences=['energetic', 'workout', 'electronic', 'motivational'],
                transition_styles=['power_zoom', 'muscle_flex', 'heartbeat_pulse'],
                effect_styles=['sweat_drops', 'energy_burst', 'muscle_highlight', 'rep_counter'],
                video_aspect_ratio='9:16',
                typical_duration=(30, 120),  # 30秒-2分钟
                energy_level='high',
                visual_style='motivational',
                target_audience=['fitness_enthusiasts', 'beginners', 'athletes'],
                trending_elements=['workout_timers', 'form_guides', 'progress_bars', 'calorie_counters']
            ),

            'music': DomainStyle(
                name='music',
                description='音乐娱乐内容',
                color_scheme=['#8E44AD', '#E74C3C', '#F39C12', '#2ECC71'],
                font_preferences=['Helvetica', 'Futura', 'Avenir'],
                bgm_preferences=['original_track', 'instrumental', 'remix', 'acoustic'],
                transition_styles=['beat_sync', 'vinyl_scratch', 'sound_wave'],
                effect_styles=['audio_visualizer', 'rhythm_pulse', 'concert_lights', 'vinyl_effect'],
                video_aspect_ratio='16:9',
                typical_duration=(60, 240),  # 1-4分钟
                energy_level='varies',
                visual_style='artistic',
                target_audience=['music_lovers', 'musicians', 'concert_goers'],
                trending_elements=['lyrics_sync', 'beat_visualization', 'artist_spotlight', 'genre_tags']
            ),

            'fashion': DomainStyle(
                name='fashion',
                description='时尚潮流内容',
                color_scheme=['#000000', '#FFFFFF', '#C0392B', '#F1C40F'],
                font_preferences=['Didot', 'Futura', 'Helvetica Neue'],
                bgm_preferences=['trendy', 'electronic', 'pop', 'ambient'],
                transition_styles=['runway_walk', 'magazine_flip', 'mirror_reflection'],
                effect_styles=['fashion_glow', 'spotlight', 'color_pop', 'style_frame'],
                video_aspect_ratio='9:16',
                typical_duration=(15, 60),  # 15秒-1分钟
                energy_level='medium',
                visual_style='stylish',
                target_audience=['fashion_enthusiasts', 'influencers', 'shoppers'],
                trending_elements=['outfit_transitions', 'style_tips', 'brand_tags', 'trend_alerts']
            ),

            'business': DomainStyle(
                name='business',
                description='商业财经内容',
                color_scheme=['#2C3E50', '#34495E', '#3498DB', '#E74C3C'],
                font_preferences=['Arial', 'Helvetica', 'Times New Roman'],
                bgm_preferences=['corporate', 'uplifting', 'ambient', 'modern'],
                transition_styles=['slide', 'corporate_wipe', 'data_transition'],
                effect_styles=['chart_animations', 'data_visualization', 'corporate_glow'],
                video_aspect_ratio='16:9',
                typical_duration=(120, 600),  # 2-10分钟
                energy_level='medium',
                visual_style='professional',
                target_audience=['professionals', 'entrepreneurs', 'investors'],
                trending_elements=['infographics', 'market_data', 'success_metrics', 'growth_charts']
            )
        }

        # 尝试从配置文件加载自定义配置
        if os.path.exists(self.config_path):
            try:
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    custom_configs = json.load(f)
                    # 合并自定义配置
                    for domain, config_data in custom_configs.items():
                        if domain not in base_configs:
                            base_configs[domain] = DomainStyle(**config_data)
            except Exception as e:
                logger.warning(f"[领域配置] 加载自定义配置失败: {e}")

        return base_configs

    def _load_trend_keywords(self) -> Dict[str, List[str]]:
        """加载趋势关键词映射"""
        return {
            # === 新增趋势关键词 ===
            'book_review': [
                '书评', 'book review', '阅读', 'reading', '作者', 'author',
                '书籍', 'book', '小说', 'novel', '文学', 'literature',
                '推荐', 'recommendation', '感悟', 'thoughts', '经典', 'classic'
            ],
            'sports': [
                # 体育项目
                '足球', 'football', '篮球', 'basketball', '网球', 'tennis',
                '游泳', 'swimming', '跑步', 'running', '健身', 'fitness',
                '瑜伽', 'yoga', '羽毛球', 'badminton', '乒乓球', 'table_tennis',
                # 体育术语
                '比赛', 'match', '训练', 'training', '锻炼', 'workout',
                '冠军', 'champion', '记录', 'record', '技巧', 'technique',
                # 2024体育趋势
                'wearable_tech', 'sports_analytics', 'virtual_training',
                'esports', 'sports_streaming', 'fan_engagement'
            ],

            'food': [
                # 基础美食词汇
                '美食', 'food', '烹饪', 'cooking', '食谱', 'recipe',
                '餐厅', 'restaurant', '厨师', 'chef', '食材', 'ingredients',
                # 2024美食趋势
                'plant_based', '植物性', 'sustainable', '可持续',
                'fusion_cuisine', '融合料理', 'diy_cooking', 'meal_prep',
                'food_styling', 'instagram_food', 'viral_recipes',
                'healthy_eating', '健康饮食', 'artisan', '手工制作',
                # TikTok热门
                'hwachae', 'chamoy_pickle', 'sleepy_girl_mocktail',
                'girl_dinner', 'buldak_carbonara', 'cereal_milk_latte'
            ],

            'travel': [
                # 基础旅游词汇
                '旅游', 'travel', '旅行', 'trip', '度假', 'vacation',
                '探索', 'explore', '冒险', 'adventure', '文化', 'culture',
                # 2024旅游趋势
                'wellness_travel', '康养旅游', 'solo_travel', '独自旅行',
                'sustainable_tourism', '可持续旅游', 'digital_nomad',
                'staycation', '宅度假', 'micro_adventures', '微冒险',
                'set_jetting', '影视取景地', 'concert_tourism', '音乐会旅游',
                # 心理健康相关
                'mental_health_travel', 'mindful_travel', 'retreat',
                'self_care_travel', 'healing_destinations'
            ],

            'fitness': [
                # 基础健身词汇
                '健身', 'fitness', '锻炼', 'exercise', '训练', 'training',
                '肌肉', 'muscle', '力量', 'strength', '有氧', 'cardio',
                # 2024健身趋势
                'home_workouts', '居家健身', 'virtual_training', '虚拟训练',
                'wearable_fitness', '可穿戴设备', 'mindful_movement',
                'functional_fitness', '功能性健身', 'recovery_focus',
                'hiit', 'pilates', 'barre', 'crossfit'
            ],

            'music': [
                # 基础音乐词汇
                '音乐', 'music', '歌曲', 'song', '演唱', 'singing',
                '乐器', 'instrument', '节拍', 'beat', '旋律', 'melody',
                # 2024音乐趋势
                'ai_music', 'AI音乐', 'collaborative_playlists',
                'live_streaming_concerts', 'virtual_concerts',
                'music_discovery', 'genre_fusion', '类型融合',
                'bedroom_pop', 'lo_fi', 'hyperpop'
            ],

            'fashion': [
                # 基础时尚词汇
                '时尚', 'fashion', '穿搭', 'outfit', '风格', 'style',
                '潮流', 'trend', '搭配', 'coordination', '美妆', 'makeup',
                # 2024时尚趋势
                'sustainable_fashion', '可持续时尚', 'vintage_revival',
                'gender_neutral', '性别中性', 'minimalist_fashion',
                'tech_fashion', '科技时尚', 'upcycling', '升级再造',
                'thrift_finds', '二手好物', 'capsule_wardrobe'
            ]
        }

    def detect_domain(self, text: str, context: Dict = None) -> str:
        """智能检测内容领域"""
        text_lower = text.lower()
        domain_scores = {}

        # 基于关键词计算各领域得分
        for domain, keywords in self.trend_keywords.items():
            score = 0
            for keyword in keywords:
                if keyword.lower() in text_lower:
                    # 根据关键词重要性给不同权重
                    if keyword in ['sports', 'food', 'travel', 'fitness', 'music', 'fashion']:
                        score += 10  # 核心领域词权重高
                    else:
                        score += 1

            domain_scores[domain] = score

        # 如果没有明显的新领域关键词，回退到原有逻辑
        if max(domain_scores.values()) == 0:
            # 原有的简单检测逻辑
            if any(word in text_lower for word in ['讲述', '阅读', '传记', '推荐', '书籍']):
                return 'book_review'
            elif any(word in text_lower for word in ['历史', '朝代', '皇帝', '战争', '古代']):
                return 'history'
            elif any(word in text_lower for word in ['游戏', '英雄联盟', '王者荣耀', '技能', '装备']):
                return 'gaming'
            elif any(word in text_lower for word in ['科技', '人工智能', 'AI', '技术', '算法']):
                return 'tech'
            else:
                return 'tech'  # 默认

        # 返回得分最高的领域
        best_domain = max(domain_scores, key=domain_scores.get)
        confidence = domain_scores[best_domain]

        logger.debug(f"[领域检测] 检测结果: {best_domain} (置信度: {confidence})")
        return best_domain

    def adapt_config(self, base_config: Dict, domain: str) -> Dict:
        """适配配置到特定领域"""
        if domain not in self.domain_configs:
            logger.warning(f"[领域适配] 未知领域 '{domain}', 使用默认tech配置")
            domain = 'tech'

        domain_style = self.domain_configs[domain]
        adapted_config = base_config.copy()

        # 统一所有领域都走新的、更详细的适配逻辑

        # 1. 字体配置
        if domain_style.font_preferences:
            # 优先使用列表中的第一个字体作为主字体
            font_to_use = domain_style.font_preferences[0]

            # 如果是文件名，尝试构建为 Windows 系统字体路径（保持与您配置兼容）
            if not os.path.sep in font_to_use and not '/' in font_to_use:
                adapted_config['font'] = f'C:/Windows/Fonts/{font_to_use}'
            else:  # 否则认为是相对或绝对路径
                adapted_config['font'] = font_to_use

        # 2. 颜色配置
        if len(domain_style.color_scheme) >= 2:
            adapted_config['text_color'] = domain_style.color_scheme[-1]
            adapted_config['stroke_color'] = domain_style.color_scheme[0]

        # 3. 字体大小（基于能量级别调整）
        base_font_size = 45
        if domain_style.energy_level == 'high':
            adapted_config['font_size'] = base_font_size + 15
        elif domain_style.energy_level == 'low':
            adapted_config['font_size'] = base_font_size - 5
        else:
            adapted_config['font_size'] = base_font_size

        # 4. BGM音量（基于领域特性调整）
        bgm_volume_map = {
            'history': 0.2, 'gaming': 0.3, 'tech': 0.15, 'book_review': 0.15,
            'sports': 0.25, 'food': 0.15, 'travel': 0.2, 'fitness': 0.3,
            'music': 0.35, 'fashion': 0.18, 'business': 0.12
        }
        adapted_config['bgm_volume'] = bgm_volume_map.get(domain, 0.15)

        # 5. 转场类型
        if domain_style.transition_styles:
            adapted_config['transition_type'] = domain_style.transition_styles[0]

        # 6. 章节样式
        chapter_style_map = {
            'history': 'classical', 'gaming': 'modern', 'tech': 'tech',
            'book_review': 'elegant', 'sports': 'dynamic', 'food': 'warm',
            'travel': 'scenic', 'fitness': 'energetic', 'music': 'artistic',
            'fashion': 'elegant', 'business': 'professional'
        }
        adapted_config['chapter_style'] = chapter_style_map.get(domain, 'modern')

        # === 通用增强配置 ===
        # 添加领域信息到配置中
        adapted_config['domain'] = domain
        adapted_config['domain_style'] = domain_style
        adapted_config['energy_level'] = domain_style.energy_level
        adapted_config['visual_style'] = domain_style.visual_style
        adapted_config['recommended_aspect_ratio'] = domain_style.video_aspect_ratio
        adapted_config['typical_duration_range'] = domain_style.typical_duration
        adapted_config['trending_elements'] = domain_style.trending_elements

        return adapted_config

    def get_domain_recommendations(self, domain: str) -> Dict[str, List[str]]:
        """获取领域推荐配置"""
        if domain not in self.domain_configs:
            return {}

        domain_style = self.domain_configs[domain]

        return {
            'bgm_genres': domain_style.bgm_preferences,
            'visual_effects': domain_style.effect_styles,
            'transitions': domain_style.transition_styles,
            'trending_elements': domain_style.trending_elements,
            'color_palette': domain_style.color_scheme,
            'target_audience': domain_style.target_audience
        }

    def get_trending_templates(self, domain: str) -> List[Dict]:
        """获取领域热门模板"""
        templates = {
            'sports': [
                {
                    'name': 'sports_highlight',
                    'description': '体育精彩集锦模板',
                    'structure': ['hook', 'action_montage', 'slow_motion', 'celebration'],
                    'effects': ['speed_lines', 'impact_zoom', 'scoreboard'],
                    'duration': (30, 120)
                },
                {
                    'name': 'training_tutorial',
                    'description': '训练教程模板',
                    'structure': ['intro', 'demonstration', 'tips', 'practice'],
                    'effects': ['form_guide', 'rep_counter', 'progress_bar'],
                    'duration': (60, 180)
                }
            ],

            'food': [
                {
                    'name': 'recipe_quickie',
                    'description': '快手食谱模板',
                    'structure': ['ingredients', 'preparation', 'cooking', 'final_result'],
                    'effects': ['ingredient_animation', 'cooking_timer', 'sizzle_effect'],
                    'duration': (15, 60)
                },
                {
                    'name': 'food_review',
                    'description': '美食评测模板',
                    'structure': ['first_look', 'taste_test', 'reaction', 'verdict'],
                    'effects': ['taste_reaction', 'rating_stars', 'food_glow'],
                    'duration': (30, 90)
                }
            ],

            'travel': [
                {
                    'name': 'destination_guide',
                    'description': '目的地指南模板',
                    'structure': ['arrival', 'highlights', 'culture', 'recommendations'],
                    'effects': ['map_animation', 'weather_overlay', 'cultural_info'],
                    'duration': (120, 300)
                },
                {
                    'name': 'travel_vlog',
                    'description': '旅行日记模板',
                    'structure': ['day_intro', 'activities', 'food', 'reflection'],
                    'effects': ['day_counter', 'location_tags', 'mood_filter'],
                    'duration': (180, 600)
                }
            ]
        }

        return templates.get(domain, [])

    def save_custom_domain(self, domain_name: str, domain_style: DomainStyle):
        """保存自定义领域配置"""
        try:
            # 加载现有配置
            existing_configs = {}
            if os.path.exists(self.config_path):
                with open(self.config_path, 'r', encoding='utf-8') as f:
                    existing_configs = json.load(f)

            # 添加新的领域配置
            existing_configs[domain_name] = {
                'name': domain_style.name,
                'description': domain_style.description,
                'color_scheme': domain_style.color_scheme,
                'font_preferences': domain_style.font_preferences,
                'bgm_preferences': domain_style.bgm_preferences,
                'transition_styles': domain_style.transition_styles,
                'effect_styles': domain_style.effect_styles,
                'video_aspect_ratio': domain_style.video_aspect_ratio,
                'typical_duration': domain_style.typical_duration,
                'energy_level': domain_style.energy_level,
                'visual_style': domain_style.visual_style,
                'target_audience': domain_style.target_audience,
                'trending_elements': domain_style.trending_elements
            }

            # 保存到文件
            with open(self.config_path, 'w', encoding='utf-8') as f:
                json.dump(existing_configs, f, ensure_ascii=False, indent=2)

            # 更新内存中的配置
            self.domain_configs[domain_name] = domain_style

            logger.info(f"[领域配置] 自定义领域 '{domain_name}' 配置已保存")

        except Exception as e:
            logger.error(f"[领域配置] 保存自定义领域配置失败: {e}")

    def list_supported_domains(self) -> Dict[str, str]:
        """列出支持的所有领域"""
        return {
            name: style.description
            for name, style in self.domain_configs.items()
        }

    def analyze_content_trends(self, text: str) -> Dict[str, Any]:
        """分析内容趋势特征"""
        text_lower = text.lower()

        # 2024趋势分析
        trend_indicators = {
            'ai_related': any(word in text_lower for word in ['ai', '人工智能', 'chatgpt', '机器学习']),
            'sustainability': any(word in text_lower for word in ['可持续', 'sustainable', '环保', '绿色']),
            'wellness': any(word in text_lower for word in ['健康', 'wellness', '心理健康', '冥想']),
            'virtual_experience': any(word in text_lower for word in ['虚拟', 'vr', 'ar', '元宇宙']),
            'diy_culture': any(word in text_lower for word in ['diy', '自制', '手工', '教程']),
            'cultural_fusion': any(word in text_lower for word in ['融合', 'fusion', '跨文化', '国际'])
        }

        detected_trends = [trend for trend, present in trend_indicators.items() if present]

        return {
            'detected_trends': detected_trends,
            'trend_score': len(detected_trends),
            'recommendations': self._get_trend_recommendations(detected_trends)
        }

    def _get_trend_recommendations(self, trends: List[str]) -> List[str]:
        """基于趋势获取推荐"""
        recommendations = []

        if 'ai_related' in trends:
            recommendations.extend(['使用科技感视觉效果', '添加数据可视化元素', '使用未来主义配色'])

        if 'sustainability' in trends:
            recommendations.extend(['使用自然色调', '添加环保主题图标', '选择有机过渡效果'])

        if 'wellness' in trends:
            recommendations.extend(['使用柔和配色', '添加放松音乐', '使用平静的转场效果'])

        if 'diy_culture' in trends:
            recommendations.extend(['添加步骤指示器', '使用手工风格字体', '增加教程式布局'])

        return recommendations


# 使用示例
if __name__ == "__main__":
    adapter = EnhancedDomainAdapter()

    # 测试新领域检测
    test_texts = [
        "今天分享一个超级好吃的意大利面做法，只需要10分钟就能完成",
        "马拉松训练的5个关键要点，让你提升跑步成绩",
        "巴厘岛旅行攻略：最美的海滩和文化体验分享",
        "30分钟全身燃脂训练，在家就能练出好身材"
    ]

    for text in test_texts:
        domain = adapter.detect_domain(text)
        recommendations = adapter.get_domain_recommendations(domain)
        trends = adapter.analyze_content_trends(text)

        logger.debug(f"[测试] 文本: {text[:30]}...")
        logger.debug(f"[测试] 检测领域: {domain}")
        logger.debug(f"[测试] 推荐配色: {recommendations.get('color_palette', [])[:3]}")
        logger.debug(f"[测试] 检测趋势: {trends['detected_trends']}")