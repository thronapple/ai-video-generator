# !/usr/bin/env python
# -*- coding: utf-8 -*-

"""
特效组合系统 - 支持多特效串联、并行和复杂组合
"""

import time
import copy
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Union, Callable
from enum import Enum
import numpy as np
from moviepy import VideoClip, CompositeVideoClip
from effects_manager import TrendingEffectsManager, EffectResult, Effect
from logger_config import get_logger

logger = get_logger(__name__)

class CompositionMode(Enum):
    """组合模式"""
    SEQUENTIAL = "sequential"  # 串行：特效依次应用
    PARALLEL = "parallel"  # 并行：特效同时应用
    CONDITIONAL = "conditional"  # 条件：根据条件选择特效
    LAYERED = "layered"  # 分层：不同层级的特效


class TimingMode(Enum):
    """时间模式"""
    FULL_DURATION = "full_duration"  # 整个时长
    TIME_SLICE = "time_slice"  # 时间切片
    OVERLAP = "overlap"  # 重叠
    SEQUENCE = "sequence"  # 顺序


@dataclass
class EffectInstruction:
    """特效指令 - 定义单个特效的应用方式"""
    effect_name: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    start_time: float = 0.0  # 开始时间（相对于片段）
    duration: Optional[float] = None  # 持续时间（None表示到结束）
    layer: int = 0  # 层级（用于分层组合）
    blend_mode: str = "normal"  # 混合模式
    enabled: bool = True  # 是否启用
    condition: Optional[Callable] = None  # 应用条件


@dataclass
class CompositionTemplate:
    """组合模板 - 预定义的特效组合"""
    name: str
    description: str
    effects: List[EffectInstruction]
    mode: CompositionMode
    timing: TimingMode
    category: str = "general"
    popularity: str = "medium"
    best_for: List[str] = field(default_factory=list)


@dataclass
class CompositionResult:
    """组合结果"""
    success: bool
    processed_clip: Optional[VideoClip] = None
    applied_effects: List[str] = field(default_factory=list)
    failed_effects: List[str] = field(default_factory=list)
    processing_time: float = 0.0
    error_message: Optional[str] = None
    performance_stats: Dict[str, Any] = field(default_factory=dict)


class EffectsComposer:
    """特效组合器 - 核心组合引擎"""

    def __init__(self, effects_manager: TrendingEffectsManager = None):
        self.effects_manager = effects_manager or TrendingEffectsManager()
        self.templates = {}
        self.composition_cache = {}
        self.performance_stats = {}

        # 初始化预设模板
        self._initialize_templates()

    def _initialize_templates(self):
        """初始化预设组合模板"""

        # === 社交媒体热门组合 ===

        # TikTok风格组合
        self.register_template(CompositionTemplate(
            name="tiktok_viral",
            description="TikTok病毒式传播组合：快速变焦+眩光+动感模糊",
            effects=[
                EffectInstruction("dolly_zoom", {"zoom_type": "crash_zoom", "zoom_factor": 2.5}, 0.0, 0.8),
                EffectInstruction("glare", {"sweep_speed": 1.5, "intensity": 1.8}, 0.3, 0.5),
                EffectInstruction("motion_blur", {"blur_direction": "horizontal", "blur_amount": 15}, 0.6, 0.4)
            ],
            mode=CompositionMode.SEQUENTIAL,
            timing=TimingMode.OVERLAP,
            category="social_media",
            popularity="viral",
            best_for=["tiktok", "instagram", "youtube_shorts"]
        ))

        # Instagram Reels组合
        self.register_template(CompositionTemplate(
            name="instagram_aesthetic",
            description="Instagram美学组合：光漏+霓虹发光+柔和转场",
            effects=[
                EffectInstruction("light_leaks", {"color_temperature": "warm", "opacity": 0.6}, 0.0, None),
                EffectInstruction("neon_glow", {"glow_intensity": 1.3}, 0.0, None, layer=1),
                EffectInstruction("cross_dissolve", {"dissolve_type": "soft"}, -0.5, 1.0, layer=2)
            ],
            mode=CompositionMode.LAYERED,
            timing=TimingMode.FULL_DURATION,
            category="social_media",
            popularity="viral",
            best_for=["instagram", "aesthetic", "lifestyle"]
        ))

        # === 专业影视组合 ===

        # 电影级转场组合
        self.register_template(CompositionTemplate(
            name="cinematic_transition",
            description="电影级转场：匹配剪辑+燃烧效果+音效同步",
            effects=[
                EffectInstruction("match_cut", {"match_region": "center", "transition_speed": 0.8}, 0.0, 0.4),
                EffectInstruction("burn", {"flame_color": "orange_red", "burn_speed": 1.2}, 0.2, 0.6),
                EffectInstruction("cross_dissolve", {"dissolve_type": "film"}, 0.6, 0.8)
            ],
            mode=CompositionMode.SEQUENTIAL,
            timing=TimingMode.OVERLAP,
            category="cinematic",
            popularity="high",
            best_for=["movie", "trailer", "professional"]
        ))

        # === 游戏风格组合 ===

        # 电竞风格组合
        self.register_template(CompositionTemplate(
            name="gaming_impact",
            description="电竞冲击组合：故障效果+赛博朋克+粒子爆发",
            effects=[
                EffectInstruction("glitch_2024", {"intensity": 0.8, "frequency": 12}, 0.0, 0.3),
                EffectInstruction("cyberpunk_2024", {"blue_boost": 1.6, "neon_glow": True}, 0.0, None, layer=1),
                EffectInstruction("particle_burst", {"particle_count": 150, "burst_radius": 250}, 0.5, 2.0, layer=2)
            ],
            mode=CompositionMode.LAYERED,
            timing=TimingMode.FULL_DURATION,
            category="gaming",
            popularity="viral",
            best_for=["esports", "gaming", "action"]
        ))

        # 沙雕/梗图风组合（喜剧向短视频）
        self.register_template(CompositionTemplate(
            name="comedy_meme",
            description="沙雕/梗图风：夸张拉近+轻微故障+反转翻转+高饱和发光",
            effects=[
                # 入场夸张拉近，制造搞笑冲击感
                EffectInstruction("pull_zoom", {"zoom_factor": 2.0, "ease_type": "smooth"}, 0.0, 0.8),
                # 轻微glitch增加“出戏”感
                EffectInstruction("glitch_2024", {"intensity": 0.35, "frequency": 6, "color_shift": True}, 0.2, 0.35, layer=1),
                # 水平反转（瞬间），常见“反转梗”效果
                EffectInstruction("flip_horizontal", {}, 0.45, 0.15, layer=2),
                # 适度霓虹发光，提升搞怪色彩
                EffectInstruction("neon_glow", {"glow_intensity": 1.2, "color_saturation": 1.3}, 0.0, None, layer=3),
                # 末尾轻微动感模糊，衔接下一段
                EffectInstruction("motion_blur", {"blur_direction": "horizontal", "blur_amount": 10}, 0.7, 0.4, layer=4)
            ],
            mode=CompositionMode.LAYERED,
            timing=TimingMode.OVERLAP,
            category="social_media",
            popularity="viral",
            best_for=["meme", "comedy", "funny", "shorts"]
        ))

        # === 创意艺术组合 ===

        # 液体艺术组合
        self.register_template(CompositionTemplate(
            name="liquid_art",
            description="液体艺术组合：液滴+旋转+光效",
            effects=[
                EffectInstruction("liquid_drop", {"drop_count": 12, "viscosity": 0.8}, 0.0, 1.5),
                EffectInstruction("spin", {"rotation_angle": 180, "blur_edges": True}, 0.5, 1.0),
                EffectInstruction("light_leaks", {"leak_intensity": 0.8}, 1.0, 1.0, layer=1)
            ],
            mode=CompositionMode.SEQUENTIAL,
            timing=TimingMode.SEQUENCE,
            category="artistic",
            popularity="high",
            best_for=["creative", "artistic", "experimental"]
        ))

        # 书评专用模板
        self.register_template(CompositionTemplate(
            name="book_review_gentle",
            description="书评视频温和特效组合：柔和融解+轻微发光",
            effects=[
                EffectInstruction("cross_dissolve", {
                    "dissolve_type": "standard",  # 标准，不要soft（太明显）
                    "overlap_duration": 0.5,  # 0.5秒，快速简洁
                    "bias": 0.5,  # 均匀，不偏向任何一方
                    "color_correction": True  # 保持色彩一致性
                }, 0.0, None)
            ],
            mode=CompositionMode.LAYERED,
            timing=TimingMode.FULL_DURATION,
            category="book_review",
            popularity="high",
            best_for=["book_review", "educational", "gentle", "reading"]
        ))

        # 书评简洁模板（备选）
        self.register_template(CompositionTemplate(
            name="book_review_simple",
            description="书评视频简洁模板：仅淡入淡出",
            effects=[
                EffectInstruction("cross_dissolve", {
                    "dissolve_type": "standard",
                    "overlap_duration": 0.8
                }, 0.0, None)
            ],
            mode=CompositionMode.SEQUENTIAL,
            timing=TimingMode.FULL_DURATION,
            category="book_review",
            popularity="medium",
            best_for=["book_review", "simple", "clean"]
        ))

        logger.debug(f"特效组合模板初始化完成: {len(self.templates)} 个")

    def register_template(self, template: CompositionTemplate):
        """注册组合模板"""
        self.templates[template.name] = template
        logger.debug(f"组合模板注册: {template.name}")

    def apply_composition(self, clip: VideoClip,
                          effects: Union[List[EffectInstruction], str],
                          mode: CompositionMode = CompositionMode.SEQUENTIAL,
                          timing: TimingMode = TimingMode.FULL_DURATION,
                          **kwargs) -> CompositionResult:
        """应用特效组合"""

        start_time = time.time()

        try:
            # 如果传入的是模板名称
            if isinstance(effects, str):
                if effects not in self.templates:
                    return CompositionResult(
                        success=False,
                        error_message=f"模板 '{effects}' 不存在"
                    )

                template = self.templates[effects]
                effects = template.effects
                mode = template.mode
                timing = template.timing

            # 验证特效指令
            validated_effects = self._validate_effects(effects)
            if not validated_effects:
                return CompositionResult(
                    success=False,
                    error_message="没有有效的特效指令"
                )

            # 根据组合模式应用特效
            if mode == CompositionMode.SEQUENTIAL:
                result_clip = self._apply_sequential(clip, validated_effects, timing)
            elif mode == CompositionMode.PARALLEL:
                result_clip = self._apply_parallel(clip, validated_effects, timing)
            elif mode == CompositionMode.LAYERED:
                result_clip = self._apply_layered(clip, validated_effects, timing)
            elif mode == CompositionMode.CONDITIONAL:
                result_clip = self._apply_conditional(clip, validated_effects, timing)
            else:
                raise ValueError(f"不支持的组合模式: {mode}")

            applied_effects = getattr(self, '_applied_effects_tracking', [])
            failed_effects = getattr(self, '_failed_effects_tracking', [])

            return CompositionResult(
                success=True,
                processed_clip=result_clip,
                applied_effects=applied_effects,
                failed_effects=failed_effects,
                processing_time=time.time() - start_time,
                performance_stats=self._get_performance_stats(applied_effects)
            )

        except Exception as e:
            return CompositionResult(
                success=False,
                error_message=str(e),
                processing_time=time.time() - start_time
            )

    def _validate_effects(self, effects: List[EffectInstruction]) -> List[EffectInstruction]:
        """验证特效指令"""
        validated = []

        for effect in effects:
            # 检查特效是否存在
            if effect.effect_name not in self.effects_manager.effects_registry:
                logger.warning(f"特效 '{effect.effect_name}' 不存在，将跳过")
                continue

            # 检查是否启用
            if not effect.enabled:
                continue

            # 检查条件
            if effect.condition and not effect.condition():
                continue

            validated.append(effect)

        return validated

    def _apply_sequential(self, clip: VideoClip,
                          effects: List[EffectInstruction],
                          timing: TimingMode) -> VideoClip:
        """串行应用特效（性能优化版）"""

        current_clip = clip
        # 修复：准确跟踪成功应用的特效
        self._applied_effects_tracking = []
        self._failed_effects_tracking = []

        # 性能优化：预检查特效兼容性
        validated_effects = self._optimize_effect_sequence(effects)

        for i, effect in enumerate(validated_effects):
            logger.debug(f"应用串行特效 [{i + 1}/{len(validated_effects)}]: {effect.effect_name}")

            # 性能优化：检查是否需要跳过重复的特效
            if self._should_skip_effect(effect, current_clip):
                logger.debug(f"  跳过重复特效: {effect.effect_name}")
                continue

            # 应用特效
            result = self.effects_manager.apply_trending_effect(
                current_clip, effect.effect_name, **effect.parameters
            )

            if result.success:
                current_clip = result.processed_clip
                # 修复：只有成功时才添加到applied_effects
                self._applied_effects_tracking.append(effect.effect_name)
            else:
                logger.warning(f"特效应用失败 {effect.effect_name}: {result.error_message}")
                # 修复：添加到失败列表
                self._failed_effects_tracking.append(effect.effect_name)

        return current_clip

    def _apply_parallel(self, clip: VideoClip,
                        effects: List[EffectInstruction],
                        timing: TimingMode) -> VideoClip:
        """并行应用特效（多重混合）"""

        processed_clips = []

        # 为每个特效创建独立的处理结果
        for effect in effects:
            logger.debug(f"并行处理特效: {effect.effect_name}")

            result = self.effects_manager.apply_trending_effect(
                clip, effect.effect_name, **effect.parameters
            )

            if result.success:
                processed_clips.append({
                    'clip': result.processed_clip,
                    'blend_mode': effect.blend_mode,
                    'layer': effect.layer
                })

        if not processed_clips:
            return clip

        # 混合所有处理结果
        return self._blend_clips(processed_clips, clip.size if hasattr(clip, 'size') else (1920, 1080))

    def _optimize_effect_sequence(self, effects: List[EffectInstruction]) -> List[EffectInstruction]:
        """优化特效序列以提高性能"""
        # 移除冲突的特效组合
        # 重新排序以减少计算量
        return effects

    def _should_skip_effect(self, effect: EffectInstruction, clip: VideoClip) -> bool:
        """判断是否应该跳过某个特效"""
        # 如果片段太短，跳过某些复杂特效
        if clip.duration < 0.5 and effect.effect_name in ['spin', 'liquid_drop']:
            return True
        return False

    def _apply_layered(self, clip: VideoClip,
                       effects: List[EffectInstruction],
                       timing: TimingMode) -> VideoClip:
        """分层应用特效"""

        # 初始化跟踪变量
        self._applied_effects_tracking = []
        self._failed_effects_tracking = []

        # 按层级分组
        layers = {}
        for effect in effects:
            layer = effect.layer
            if layer not in layers:
                layers[layer] = []
            layers[layer].append(effect)

        current_clip = clip

        # 按层级顺序处理
        for layer_id in sorted(layers.keys()):
            layer_effects = layers[layer_id]
            logger.debug(f"处理第 {layer_id} 层: {len(layer_effects)} 个特效")

            # 在当前层应用所有特效
            for effect in layer_effects:
                result = self.effects_manager.apply_trending_effect(
                    current_clip, effect.effect_name, **effect.parameters
                )

                if result.success:
                    current_clip = result.processed_clip
                    self._applied_effects_tracking.append(effect.effect_name)  # 添加跟踪
                    logger.debug(f"  ✅ 层{layer_id}特效 {effect.effect_name} 应用成功")
                else:
                    self._failed_effects_tracking.append(effect.effect_name)  # 添加失败跟踪
                    logger.warning(f"  ❌ 层{layer_id}特效 {effect.effect_name} 应用失败: {result.error_message}")

        return current_clip

    def _apply_conditional(self, clip: VideoClip,
                           effects: List[EffectInstruction],
                           timing: TimingMode) -> VideoClip:
        """条件应用特效"""

        current_clip = clip

        for effect in effects:
            # 检查条件
            should_apply = True
            if effect.condition:
                should_apply = effect.condition()

            if should_apply:
                logger.debug(f"条件满足，应用特效: {effect.effect_name}")
                result = self.effects_manager.apply_trending_effect(
                    current_clip, effect.effect_name, **effect.parameters
                )

                if result.success:
                    current_clip = result.processed_clip
            else:
                logger.debug(f"条件不满足，跳过特效: {effect.effect_name}")

        return current_clip

    def _blend_clips(self, processed_clips: List[Dict], size: tuple) -> VideoClip:
        """混合多个处理后的片段"""

        # 按层级排序
        processed_clips.sort(key=lambda x: x['layer'])

        if len(processed_clips) == 1:
            return processed_clips[0]['clip']

        # 创建复合视频
        clips_for_composite = []

        for clip_data in processed_clips:
            clip = clip_data['clip']
            blend_mode = clip_data['blend_mode']

            # 这里可以根据 blend_mode 应用不同的混合算法
            # 目前使用简单的叠加
            clips_for_composite.append(clip)

        return CompositeVideoClip(clips_for_composite, size=size)

    def _concatenate_clips(self, clips: List[VideoClip]) -> VideoClip:
        """连接多个片段"""
        from moviepy import concatenate_videoclips
        return concatenate_videoclips(clips)

    def _get_performance_stats(self, applied_effects: List[str]) -> Dict[str, Any]:
        """获取性能统计"""
        return {
            'effects_count': len(applied_effects),
            'effects_applied': applied_effects,
            'estimated_complexity': self._calculate_complexity(applied_effects)
        }

    def _calculate_complexity(self, effects: List[str]) -> str:
        """计算组合复杂度"""
        if len(effects) <= 2:
            return "简单"
        elif len(effects) <= 4:
            return "中等"
        else:
            return "复杂"

    # === 便捷方法 ===

    def apply_template(self, clip: VideoClip, template_name: str, **override_params) -> CompositionResult:
        """应用预设模板"""
        if template_name not in self.templates:
            return CompositionResult(
                success=False,
                error_message=f"模板 '{template_name}' 不存在"
            )

        template = copy.deepcopy(self.templates[template_name])

        # 覆盖参数
        if override_params:
            for effect in template.effects:
                for param_name, param_value in override_params.items():
                    if param_name in effect.parameters:
                        effect.parameters[param_name] = param_value

        return self.apply_composition(clip, template.effects, template.mode, template.timing)

    def create_custom_sequence(self, clip: VideoClip, effect_names: List[str], **common_params) -> CompositionResult:
        """创建自定义序列"""
        effects = []

        for effect_name in effect_names:
            effects.append(EffectInstruction(
                effect_name=effect_name,
                parameters=common_params.copy()
            ))

        return self.apply_composition(clip, effects, CompositionMode.SEQUENTIAL)

    def get_templates_by_category(self, category: str) -> List[CompositionTemplate]:
        """按类别获取模板"""
        return [template for template in self.templates.values() if template.category == category]

    def get_viral_templates(self) -> List[CompositionTemplate]:
        """获取病毒式传播模板"""
        return [template for template in self.templates.values() if template.popularity == "viral"]

    def get_template_info(self, template_name: str) -> Optional[CompositionTemplate]:
        """获取模板信息"""
        return self.templates.get(template_name)

    def list_templates(self) -> Dict[str, str]:
        """列出所有模板"""
        return {name: template.description for name, template in self.templates.items()}


class SmartComposer:
    """智能组合器 - 基于内容自动推荐特效组合"""

    def __init__(self, effects_composer: EffectsComposer = None):
        self.composer = effects_composer or EffectsComposer()
        self.content_analyzer = ContentAnalyzer()

    def auto_compose(self, clip: VideoClip,
                     content_type: str = "auto",
                     style: str = "viral",
                     intensity: str = "medium") -> CompositionResult:
        """自动组合特效"""

        # 分析内容（如果是auto）
        if content_type == "auto":
            content_type = self._analyze_content(clip)

        # 根据内容类型、风格和强度推荐模板
        template_name = self._recommend_template(content_type, style, intensity)

        if template_name:
            return self.composer.apply_template(clip, template_name)
        else:
            # 如果没有合适的模板，创建自定义组合
            return self._create_smart_composition(clip, content_type, style, intensity)

    def _analyze_content(self, clip: VideoClip) -> str:
        """分析视频内容类型"""
        # 这里可以实现更复杂的内容分析逻辑
        # 目前返回默认类型
        return "general"

    def _recommend_template(self, content_type: str, style: str, intensity: str) -> Optional[str]:
        """推荐模板"""

        # 简单的推荐逻辑
        # 明确支持喜剧/梗图风映射
        comedy_alias = {"comedy", "meme", "comedy_meme", "funny"}
        if style in comedy_alias:
            return "comedy_meme" if "comedy_meme" in self.composer.templates else None

        if style == "viral":
            viral_templates = self.composer.get_viral_templates()
            if viral_templates:
                return viral_templates[0].name

        # 按类别推荐
        category_templates = self.composer.get_templates_by_category(content_type)
        if category_templates:
            return category_templates[0].name

        return None

    def _create_smart_composition(self, clip: VideoClip,
                                  content_type: str,
                                  style: str,
                                  intensity: str) -> CompositionResult:
        """创建智能组合"""

        # 根据参数选择合适的特效
        effects = []

        if style == "viral":
            effects.extend(["dolly_zoom", "glare", "motion_blur"])
        elif style == "cinematic":
            effects.extend(["cross_dissolve", "burn", "match_cut"])
        elif style == "artistic":
            effects.extend(["liquid_drop", "light_leaks", "spin"])
        else:
            effects.extend(["cross_dissolve", "neon_glow"])

        return self.composer.create_custom_sequence(clip, effects)


# === 内容分析器（简化版） ===

class ContentAnalyzer:
    """内容分析器"""

    def analyze_video_content(self, clip: VideoClip) -> Dict[str, Any]:
        """分析视频内容"""
        return {
            'content_type': 'general',
            'motion_level': 'medium',
            'color_palette': 'normal',
            'recommended_style': 'viral'
        }
