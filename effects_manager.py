#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
特效管理器模块 - 兼容 MoviePy 2.x 版本
基于最新API重构，使用 transform() 和 image_transform() 替代已移除的 fl() 方法
"""

import json
import os
import time
import numpy as np
from typing import Dict, List, Any, Callable, Optional, Union
from moviepy import VideoClip, TextClip, vfx, CompositeVideoClip
from enum import Enum
from dataclasses import dataclass, field
import traceback
from logger_config import get_logger

logger = get_logger(__name__)

@dataclass
class EffectParameter:
    """特效参数定义"""
    name: str
    type: type  # int, float, str, bool, tuple等
    default_value: Any
    min_value: Optional[Union[int, float]] = None
    max_value: Optional[Union[int, float]] = None
    description: str = ""
    choices: Optional[List[Any]] = None  # 用于枚举类型参数

@dataclass
class Effect:
    """标准化的特效定义"""
    name: str
    category: 'EffectCategory'
    function: Callable
    description: str = ""
    popularity: str = "medium"  # viral, high, medium, low
    best_for: List[str] = field(default_factory=list)
    parameters: Dict[str, EffectParameter] = field(default_factory=dict)
    enabled: bool = True
    version: str = "1.0"
    author: str = "system"

@dataclass
class EffectResult:
    """特效应用结果"""
    success: bool
    effect_name: str
    processed_clip: Optional[VideoClip] = None
    error_message: Optional[str] = None
    processing_time: float = 0.0
    applied_parameters: Dict[str, Any] = field(default_factory=dict)

class ParameterValidationError(Exception):
    """参数验证错误"""
    pass

class EffectNotFoundError(Exception):
    """特效未找到错误"""
    pass


class ParameterValidator:
    """特效参数验证器"""

    @staticmethod
    def validate_parameter(param_def: EffectParameter, value: Any) -> Any:
        """验证单个参数"""
        # 类型检查
        if not isinstance(value, param_def.type):
            # 尝试类型转换
            try:
                if param_def.type == float and isinstance(value, (int, str)):
                    value = float(value)
                elif param_def.type == int and isinstance(value, (float, str)):
                    value = int(value)
                elif param_def.type == str:
                    value = str(value)
                elif param_def.type == bool:
                    if isinstance(value, str):
                        value = value.lower() in ('true', '1', 'yes', 'on')
                    else:
                        value = bool(value)
                else:
                    raise ParameterValidationError(
                        f"参数 '{param_def.name}' 类型错误：期望 {param_def.type.__name__}，得到 {type(value).__name__}"
                    )
            except (ValueError, TypeError):
                raise ParameterValidationError(
                    f"参数 '{param_def.name}' 无法转换为 {param_def.type.__name__}：{value}"
                )

        # 范围检查
        if param_def.min_value is not None and isinstance(value, (int, float)):
            if value < param_def.min_value:
                raise ParameterValidationError(
                    f"参数 '{param_def.name}' 值 {value} 小于最小值 {param_def.min_value}"
                )

        if param_def.max_value is not None and isinstance(value, (int, float)):
            if value > param_def.max_value:
                raise ParameterValidationError(
                    f"参数 '{param_def.name}' 值 {value} 大于最大值 {param_def.max_value}"
                )

        # 选择项检查
        if param_def.choices is not None:
            if value not in param_def.choices:
                raise ParameterValidationError(
                    f"参数 '{param_def.name}' 值 '{value}' 不在允许的选择中：{param_def.choices}"
                )

        return value

    @staticmethod
    def validate_parameters(effect: Effect, params: Dict[str, Any]) -> Dict[str, Any]:
        """验证特效的所有参数"""
        validated_params = {}

        # 验证提供的参数
        for param_name, param_value in params.items():
            if param_name in effect.parameters:
                param_def = effect.parameters[param_name]
                validated_params[param_name] = ParameterValidator.validate_parameter(
                    param_def, param_value
                )
            else:
                # 允许未定义的参数通过，保持向后兼容
                validated_params[param_name] = param_value

        # 添加缺失参数的默认值
        for param_name, param_def in effect.parameters.items():
            if param_name not in validated_params:
                validated_params[param_name] = param_def.default_value

        return validated_params


class EffectCategory(Enum):
    TRANSITION = "transition"
    FILTER = "filter"
    TEXT_ANIMATION = "text_animation"
    MODERN_EFFECTS = "modern_effects"
    CINEMATIC = "cinematic"


class TrendingEffectsManager:
    """2024-2025流行特效管理器 - MoviePy 2.x 兼容版"""

    def __init__(self, effects_config_path="effects/configs/trending_effects.json"):
        self.effects_config_path = effects_config_path

        self.effects_registry: Dict[str, Effect] = {}  # 修改：现在存储Effect对象
        self.effects_config = {}
        self.parameter_validator = ParameterValidator()

        self._load_config()
        self._register_trending_effects()

    def _register_effect_with_params(self, name: str, category: EffectCategory,
                                     func: Callable, description: str = "",
                                     popularity: str = "medium", best_for: List[str] = None,
                                     parameters: Dict[str, EffectParameter] = None):
        """注册特效（带参数定义）"""
        if best_for is None:
            best_for = []
        if parameters is None:
            parameters = {}

        effect = Effect(
            name=name,
            category=category,
            function=func,
            description=description,
            popularity=popularity,
            best_for=best_for,
            parameters=parameters,
            enabled=True
        )

        self.effects_registry[name] = effect
        logger.debug(f"特效注册: {name} ({category.value}) - {len(parameters)}个参数")

    def _load_config(self):
        """加载特效配置"""
        try:
            if os.path.exists(self.effects_config_path):
                with open(self.effects_config_path, 'r', encoding='utf-8') as f:
                    self.effects_config = json.load(f)
            else:
                self.effects_config = self._create_trending_config()
                self._save_config()
        except Exception as e:
            logger.warning(f"特效配置加载失败，将使用默认配置: {e}")
            self.effects_config = self._create_trending_config()

    def _register_trending_effects(self):
        """注册2024-2025流行特效（修复版本）"""

        # === 转场特效 ===

        # glitch_2024
        self._register_effect_with_params(
            name="glitch_2024",
            category=EffectCategory.TRANSITION,
            func=self._glitch_2024,
            description="2024年最流行的故障风格转场",
            popularity="viral",
            best_for=["gaming", "tech", "music"],
            parameters={
                "intensity": EffectParameter(
                    name="intensity",
                    type=float,
                    default_value=0.7,
                    min_value=0.0,
                    max_value=1.0,
                    description="故障强度"
                ),
                "frequency": EffectParameter(
                    name="frequency",
                    type=int,
                    default_value=8,
                    min_value=1,
                    max_value=20,
                    description="故障频率"
                ),
                "color_shift": EffectParameter(
                    name="color_shift",
                    type=bool,
                    default_value=True,
                    description="是否启用颜色偏移"
                )
            }
        )

        # dissolve
        self._register_effect_with_params(
            name="dissolve",
            category=EffectCategory.TRANSITION,
            func=self._dissolve,
            description="融解转场，经典专业效果",
            popularity="high",
            best_for=["cinematic", "documentary", "professional"],
            parameters={
                "dissolve_duration": EffectParameter(
                    name="dissolve_duration",
                    type=float,
                    default_value=1.0,
                    min_value=0.1,
                    max_value=5.0,
                    description="融解持续时间（秒）"
                ),
                "opacity_curve": EffectParameter(
                    name="opacity_curve",
                    type=str,
                    default_value="smooth",
                    choices=["smooth", "linear"],
                    description="透明度变化曲线"
                )
            }
        )

        # wipe_left
        self._register_effect_with_params(
            name="wipe_left",
            category=EffectCategory.TRANSITION,
            func=self._wipe_left,
            description="左擦除转场",
            popularity="high",
            best_for=["presentation", "educational", "clean"],
            parameters={
                "direction": EffectParameter(
                    name="direction",
                    type=str,
                    default_value="left",
                    choices=["left"],
                    description="擦除方向"
                ),
                "edge_softness": EffectParameter(
                    name="edge_softness",
                    type=float,
                    default_value=0.1,
                    min_value=0.0,
                    max_value=0.5,
                    description="边缘软化程度"
                )
            }
        )

        # wipe_right
        self._register_effect_with_params(
            name="wipe_right",
            category=EffectCategory.TRANSITION,
            func=self._wipe_right,
            description="右擦除转场",
            popularity="high",
            best_for=["presentation", "educational", "clean"],
            parameters={
                "direction": EffectParameter(
                    name="direction",
                    type=str,
                    default_value="right",
                    choices=["right"],
                    description="擦除方向"
                ),
                "edge_softness": EffectParameter(
                    name="edge_softness",
                    type=float,
                    default_value=0.1,
                    min_value=0.0,
                    max_value=0.5,
                    description="边缘软化程度"
                )
            }
        )

        # flip_horizontal
        self._register_effect_with_params(
            name="flip_horizontal",
            category=EffectCategory.TRANSITION,
            func=self._flip_horizontal,
            description="水平翻转转场",
            popularity="medium",
            best_for=["creative", "artistic", "dynamic"],
            parameters={
                "flip_axis": EffectParameter(
                    name="flip_axis",
                    type=str,
                    default_value="horizontal",
                    choices=["horizontal", "vertical"],
                    description="翻转轴"
                ),
                "perspective": EffectParameter(
                    name="perspective",
                    type=float,
                    default_value=0.8,
                    min_value=0.1,
                    max_value=1.0,
                    description="透视强度"
                )
            }
        )

        # push_left
        self._register_effect_with_params(
            name="push_left",
            category=EffectCategory.TRANSITION,
            func=self._push_left,
            description="左推转场",
            popularity="medium",
            best_for=["slideshow", "presentation", "smooth"],
            parameters={
                "direction": EffectParameter(
                    name="direction",
                    type=str,
                    default_value="left",
                    choices=["left", "right", "up", "down"],
                    description="推动方向"
                ),
                "ease_curve": EffectParameter(
                    name="ease_curve",
                    type=str,
                    default_value="smooth",
                    choices=["smooth", "linear"],
                    description="缓动曲线"
                )
            }
        )

        # iris_in
        self._register_effect_with_params(
            name="iris_in",
            category=EffectCategory.TRANSITION,
            func=self._iris_in,
            description="光圈收缩转场",
            popularity="medium",
            best_for=["dramatic", "focus", "artistic"],
            parameters={
                "center_point": EffectParameter(
                    name="center_point",
                    type=tuple,
                    default_value=(0.5, 0.5),
                    description="光圈中心点 (x, y)"
                ),
                "iris_shape": EffectParameter(
                    name="iris_shape",
                    type=str,
                    default_value="circle",
                    choices=["circle", "square"],
                    description="光圈形状"
                )
            }
        )

        # === 其他特效注册（转换为标准化版本） ===

        # speed_ramp
        self._register_effect_with_params(
            name="speed_ramp",
            category=EffectCategory.TRANSITION,
            func=self._speed_ramp,
            description="变速转场，社交媒体爆款",
            popularity="viral",
            best_for=["sports", "action", "lifestyle"],
            parameters={
                "acceleration": EffectParameter(
                    name="acceleration",
                    type=float,
                    default_value=2.5,
                    min_value=0.1,
                    max_value=10.0,
                    description="加速倍数"
                ),
                "smooth_curve": EffectParameter(
                    name="smooth_curve",
                    type=bool,
                    default_value=True,
                    description="是否使用平滑曲线"
                )
            }
        )

        # pull_zoom
        self._register_effect_with_params(
            name="pull_zoom",
            category=EffectCategory.TRANSITION,
            func=self._pull_zoom,
            description="拉近拉远效果，TikTok热门",
            popularity="viral",
            best_for=["social_media", "product", "reveal"],
            parameters={
                "zoom_factor": EffectParameter(
                    name="zoom_factor",
                    type=float,
                    default_value=1.5,
                    min_value=0.5,
                    max_value=5.0,
                    description="缩放倍数"
                ),
                "ease_type": EffectParameter(
                    name="ease_type",
                    type=str,
                    default_value="smooth",
                    choices=["smooth", "linear"],
                    description="缓动类型"
                )
            }
        )

        # cyberpunk_2024
        self._register_effect_with_params(
            name="cyberpunk_2024",
            category=EffectCategory.FILTER,
            func=self._cyberpunk_2024,
            description="2024升级版赛博朋克风格",
            popularity="viral",
            best_for=["gaming", "tech", "futuristic"],
            parameters={
                "blue_boost": EffectParameter(
                    name="blue_boost",
                    type=float,
                    default_value=1.4,
                    min_value=0.5,
                    max_value=3.0,
                    description="蓝色增强"
                ),
                "contrast": EffectParameter(
                    name="contrast",
                    type=float,
                    default_value=1.3,
                    min_value=0.5,
                    max_value=3.0,
                    description="对比度"
                ),
                "neon_glow": EffectParameter(
                    name="neon_glow",
                    type=bool,
                    default_value=True,
                    description="霓虹发光"
                ),
                "scan_lines": EffectParameter(
                    name="scan_lines",
                    type=bool,
                    default_value=True,
                    description="扫描线"
                )
            }
        )

        # neon_glow
        self._register_effect_with_params(
            name="neon_glow",
            category=EffectCategory.FILTER,
            func=self._neon_glow,
            description="霓虹发光效果",
            popularity="viral",
            best_for=["night", "urban", "electronic"],
            parameters={
                "glow_intensity": EffectParameter(
                    name="glow_intensity",
                    type=float,
                    default_value=1.6,
                    min_value=0.1,
                    max_value=5.0,
                    description="发光强度"
                ),
                "color_saturation": EffectParameter(
                    name="color_saturation",
                    type=float,
                    default_value=1.4,
                    min_value=0.1,
                    max_value=3.0,
                    description="颜色饱和度"
                ),
                "bloom_radius": EffectParameter(
                    name="bloom_radius",
                    type=int,
                    default_value=20,
                    min_value=5,
                    max_value=50,
                    description="光晕半径"
                )
            }
        )

        # kinetic_2024
        self._register_effect_with_params(
            name="kinetic_2024",
            category=EffectCategory.TEXT_ANIMATION,
            func=self._kinetic_typography_2024,
            description="2024年动态字体趋势 - 增强版",
            popularity="viral",
            best_for=["marketing", "social", "explainer"],
            parameters={
                "animation_style": EffectParameter(
                    name="animation_style",
                    type=str,
                    default_value="elastic",
                    choices=["elastic", "bounce_in", "fade_in"],
                    description="动画风格"
                ),
                "stagger_delay": EffectParameter(
                    name="stagger_delay",
                    type=float,
                    default_value=0.1,
                    min_value=0.0,
                    max_value=1.0,
                    description="错开延迟"
                ),
                "bounce_factor": EffectParameter(
                    name="bounce_factor",
                    type=float,
                    default_value=1.2,
                    min_value=0.1,
                    max_value=3.0,
                    description="弹跳因子"
                )
            }
        )

        # light_leaks
        self._register_effect_with_params(
            name="light_leaks",
            category=EffectCategory.MODERN_EFFECTS,
            func=self._light_leaks,
            description="光漏效果，梦幻质感",
            popularity="viral",
            best_for=["dreamy", "romantic", "artistic"],
            parameters={
                "leak_intensity": EffectParameter(
                    name="leak_intensity",
                    type=float,
                    default_value=0.6,
                    min_value=0.1,
                    max_value=2.0,
                    description="光漏强度"
                ),
                "color_temperature": EffectParameter(
                    name="color_temperature",
                    type=str,
                    default_value="warm",
                    choices=["warm", "cool", "neutral"],
                    description="色温"
                ),
                "opacity": EffectParameter(
                    name="opacity",
                    type=float,
                    default_value=0.4,
                    min_value=0.1,
                    max_value=1.0,
                    description="透明度"
                )
            }
        )

        # particle_burst
        self._register_effect_with_params(
            name="particle_burst",
            category=EffectCategory.MODERN_EFFECTS,
            func=self._particle_burst,
            description="粒子爆发效果 - MoviePy 2.x 兼容版",
            popularity="high",
            best_for=["celebration", "reveal", "impact"],
            parameters={
                "particle_count": EffectParameter(
                    name="particle_count",
                    type=int,
                    default_value=100,
                    min_value=10,
                    max_value=500,
                    description="粒子数量"
                ),
                "burst_radius": EffectParameter(
                    name="burst_radius",
                    type=int,
                    default_value=200,
                    min_value=50,
                    max_value=1000,
                    description="爆发半径"
                ),
                "fade_duration": EffectParameter(
                    name="fade_duration",
                    type=float,
                    default_value=2.0,
                    min_value=0.5,
                    max_value=10.0,
                    description="淡出时长"
                ),
                "particle_color": EffectParameter(
                    name="particle_color",
                    type=tuple,
                    default_value=(255, 255, 255),
                    description="粒子颜色 RGB"
                ),
                "gravity": EffectParameter(
                    name="gravity",
                    type=float,
                    default_value=0.5,
                    min_value=0.0,
                    max_value=2.0,
                    description="重力强度"
                )
            }
        )

        self._register_effect_with_params(
            name="whip_pan",
            category=EffectCategory.TRANSITION,
            func=self._whip_pan,
            description="快速摇镜转场，隐藏剪辑点的热门效果",
            popularity="viral",
            best_for=["social_media", "youtube", "tiktok", "dynamic"],
            parameters={
                "direction": EffectParameter(
                    name="direction",
                    type=str,
                    default_value="right",
                    choices=["left", "right", "up", "down"],
                    description="摇镜方向"
                ),
                "speed": EffectParameter(
                    name="speed",
                    type=float,
                    default_value=3.0,
                    min_value=1.0,
                    max_value=10.0,
                    description="摇镜速度倍数"
                ),
                "blur_intensity": EffectParameter(
                    name="blur_intensity",
                    type=float,
                    default_value=15.0,
                    min_value=5.0,
                    max_value=50.0,
                    description="运动模糊强度"
                ),
                "whip_duration": EffectParameter(
                    name="whip_duration",
                    type=float,
                    default_value=0.3,
                    min_value=0.1,
                    max_value=1.0,
                    description="摇镜持续时间（秒）"
                )
            }
        )

        # glare - TikTok/Instagram热门眩光转场
        self._register_effect_with_params(
            name="glare",
            category=EffectCategory.TRANSITION,
            func=self._glare,
            description="眩光转场，TikTok和Instagram上的爆款效果",
            popularity="viral",
            best_for=["social_media", "tiktok", "instagram", "trendy"],
            parameters={
                "glare_angle": EffectParameter(
                    name="glare_angle",
                    type=float,
                    default_value=45.0,
                    min_value=0.0,
                    max_value=360.0,
                    description="眩光角度（度）"
                ),
                "glare_width": EffectParameter(
                    name="glare_width",
                    type=float,
                    default_value=0.3,
                    min_value=0.1,
                    max_value=1.0,
                    description="眩光宽度比例"
                ),
                "intensity": EffectParameter(
                    name="intensity",
                    type=float,
                    default_value=1.5,
                    min_value=0.5,
                    max_value=3.0,
                    description="眩光强度"
                ),
                "color_tint": EffectParameter(
                    name="color_tint",
                    type=str,
                    default_value="white",
                    choices=["white", "golden", "blue", "rainbow"],
                    description="眩光颜色"
                ),
                "sweep_speed": EffectParameter(
                    name="sweep_speed",
                    type=float,
                    default_value=1.0,
                    min_value=0.3,
                    max_value=3.0,
                    description="眩光扫过速度"
                )
            }
        )

        # motion_blur - 运动模糊转场
        self._register_effect_with_params(
            name="motion_blur",
            category=EffectCategory.TRANSITION,
            func=self._motion_blur,
            description="运动模糊转场，增加动感和冲击力",
            popularity="viral",
            best_for=["action", "sports", "dynamic", "energetic"],
            parameters={
                "blur_direction": EffectParameter(
                    name="blur_direction",
                    type=str,
                    default_value="horizontal",
                    choices=["horizontal", "vertical", "radial", "zoom"],
                    description="模糊方向"
                ),
                "blur_amount": EffectParameter(
                    name="blur_amount",
                    type=float,
                    default_value=20.0,
                    min_value=5.0,
                    max_value=100.0,
                    description="模糊强度"
                ),
                "motion_curve": EffectParameter(
                    name="motion_curve",
                    type=str,
                    default_value="ease_out",
                    choices=["linear", "ease_in", "ease_out", "ease_in_out"],
                    description="运动曲线"
                ),
                "trail_length": EffectParameter(
                    name="trail_length",
                    type=float,
                    default_value=0.5,
                    min_value=0.1,
                    max_value=2.0,
                    description="拖尾长度"
                )
            }
        )
        self._register_effect_with_params(
            name="match_cut",
            category=EffectCategory.TRANSITION,
            func=self._match_cut,
            description="匹配剪辑转场，保持主体位置一致的无缝效果",
            popularity="viral",
            best_for=["social_media", "storytelling", "seamless", "professional"],
            parameters={
                "match_region": EffectParameter(
                    name="match_region",
                    type=str,
                    default_value="center",
                    choices=["center", "top", "bottom", "left", "right", "auto"],
                    description="匹配区域位置"
                ),
                "match_threshold": EffectParameter(
                    name="match_threshold",
                    type=float,
                    default_value=0.8,
                    min_value=0.1,
                    max_value=1.0,
                    description="匹配相似度阈值"
                ),
                "transition_speed": EffectParameter(
                    name="transition_speed",
                    type=float,
                    default_value=1.0,
                    min_value=0.3,
                    max_value=3.0,
                    description="转场速度"
                ),
                "blend_duration": EffectParameter(
                    name="blend_duration",
                    type=float,
                    default_value=0.2,
                    min_value=0.05,
                    max_value=1.0,
                    description="混合持续时间"
                )
            }
        )

        # dolly_zoom - 推拉变焦，TikTok爆款
        self._register_effect_with_params(
            name="dolly_zoom",
            category=EffectCategory.TRANSITION,
            func=self._dolly_zoom,
            description="推拉变焦效果，社交媒体超火的视觉冲击",
            popularity="viral",
            best_for=["social_media", "dramatic", "reveal", "impact"],
            parameters={
                "zoom_type": EffectParameter(
                    name="zoom_type",
                    type=str,
                    default_value="zoom_in",
                    choices=["zoom_in", "zoom_out", "zoom_in_out", "crash_zoom"],
                    description="变焦类型"
                ),
                "zoom_factor": EffectParameter(
                    name="zoom_factor",
                    type=float,
                    default_value=2.0,
                    min_value=1.1,
                    max_value=5.0,
                    description="变焦倍数"
                ),
                "focus_point": EffectParameter(
                    name="focus_point",
                    type=tuple,
                    default_value=(0.5, 0.5),
                    description="变焦焦点 (x, y)"
                ),
                "speed_curve": EffectParameter(
                    name="speed_curve",
                    type=str,
                    default_value="ease_in_out",
                    choices=["linear", "ease_in", "ease_out", "ease_in_out", "dramatic"],
                    description="变焦速度曲线"
                ),
                "shake_intensity": EffectParameter(
                    name="shake_intensity",
                    type=float,
                    default_value=0.0,
                    min_value=0.0,
                    max_value=1.0,
                    description="震动强度（模拟手持效果）"
                )
            }
        )

        # === 第二优先级：经典专业转场 ===

        # cross_dissolve - 交叉融解
        self._register_effect_with_params(
            name="cross_dissolve",
            category=EffectCategory.TRANSITION,
            func=self._cross_dissolve,
            description="交叉融解转场，表示时间流逝或位置变化",
            popularity="high",
            best_for=["cinematic", "professional", "documentary", "narrative"],
            parameters={
                "dissolve_type": EffectParameter(
                    name="dissolve_type",
                    type=str,
                    default_value="standard",
                    choices=["standard", "film", "soft", "hard"],
                    description="融解类型"
                ),
                "overlap_duration": EffectParameter(
                    name="overlap_duration",
                    type=float,
                    default_value=1.0,
                    min_value=0.2,
                    max_value=3.0,
                    description="重叠持续时间"
                ),
                "bias": EffectParameter(
                    name="bias",
                    type=float,
                    default_value=0.5,
                    min_value=0.0,
                    max_value=1.0,
                    description="融解偏向（0=偏向第一个片段，1=偏向第二个）"
                ),
                "color_correction": EffectParameter(
                    name="color_correction",
                    type=bool,
                    default_value=True,
                    description="是否进行颜色校正"
                )
            }
        )

        # spin - 旋转转场
        self._register_effect_with_params(
            name="spin",
            category=EffectCategory.TRANSITION,
            func=self._spin,
            description="180度快速旋转转场，创意动感效果",
            popularity="high",
            best_for=["creative", "energetic", "music", "action"],
            parameters={
                "rotation_angle": EffectParameter(
                    name="rotation_angle",
                    type=float,
                    default_value=180.0,
                    min_value=90.0,
                    max_value=720.0,
                    description="旋转角度（度）"
                ),
                "rotation_direction": EffectParameter(
                    name="rotation_direction",
                    type=str,
                    default_value="clockwise",
                    choices=["clockwise", "counterclockwise", "auto"],
                    description="旋转方向"
                ),
                "spin_center": EffectParameter(
                    name="spin_center",
                    type=tuple,
                    default_value=(0.5, 0.5),
                    description="旋转中心点 (x, y)"
                ),
                "zoom_during_spin": EffectParameter(
                    name="zoom_during_spin",
                    type=bool,
                    default_value=False,
                    description="旋转时是否缩放"
                ),
                "blur_edges": EffectParameter(
                    name="blur_edges",
                    type=bool,
                    default_value=True,
                    description="是否模糊边缘"
                )
            }
        )

        # burn - 燃烧转场
        self._register_effect_with_params(
            name="burn",
            category=EffectCategory.TRANSITION,
            func=self._burn,
            description="燃烧转场，橙红色火焰效果",
            popularity="high",
            best_for=["dramatic", "action", "intense", "cinematic"],
            parameters={
                "burn_direction": EffectParameter(
                    name="burn_direction",
                    type=str,
                    default_value="bottom_up",
                    choices=["bottom_up", "top_down", "left_right", "right_left", "center_out"],
                    description="燃烧方向"
                ),
                "flame_intensity": EffectParameter(
                    name="flame_intensity",
                    type=float,
                    default_value=1.5,
                    min_value=0.5,
                    max_value=3.0,
                    description="火焰强度"
                ),
                "flame_color": EffectParameter(
                    name="flame_color",
                    type=str,
                    default_value="orange_red",
                    choices=["orange_red", "blue_flame", "white_hot", "purple_magic"],
                    description="火焰颜色"
                ),
                "burn_speed": EffectParameter(
                    name="burn_speed",
                    type=float,
                    default_value=1.0,
                    min_value=0.3,
                    max_value=3.0,
                    description="燃烧速度"
                ),
                "ember_effect": EffectParameter(
                    name="ember_effect",
                    type=bool,
                    default_value=True,
                    description="是否添加余烬效果"
                )
            }
        )
        self._register_effect_with_params(
            name="wipe_up",
            category=EffectCategory.TRANSITION,
            func=self._wipe_up,
            description="上擦除转场",
            popularity="high",
            best_for=["presentation", "educational", "clean", "reveal"],
            parameters={
                "edge_softness": EffectParameter(
                    name="edge_softness",
                    type=float,
                    default_value=0.1,
                    min_value=0.0,
                    max_value=0.5,
                    description="边缘软化程度"
                ),
                "wipe_speed": EffectParameter(
                    name="wipe_speed",
                    type=float,
                    default_value=1.0,
                    min_value=0.3,
                    max_value=3.0,
                    description="擦除速度"
                )
            }
        )

        # wipe_down - 下擦除转场
        self._register_effect_with_params(
            name="wipe_down",
            category=EffectCategory.TRANSITION,
            func=self._wipe_down,
            description="下擦除转场",
            popularity="high",
            best_for=["presentation", "educational", "clean", "reveal"],
            parameters={
                "edge_softness": EffectParameter(
                    name="edge_softness",
                    type=float,
                    default_value=0.1,
                    min_value=0.0,
                    max_value=0.5,
                    description="边缘软化程度"
                ),
                "wipe_speed": EffectParameter(
                    name="wipe_speed",
                    type=float,
                    default_value=1.0,
                    min_value=0.3,
                    max_value=3.0,
                    description="擦除速度"
                )
            }
        )

        # push_right - 右推转场
        self._register_effect_with_params(
            name="push_right",
            category=EffectCategory.TRANSITION,
            func=self._push_right,
            description="右推转场",
            popularity="medium",
            best_for=["slideshow", "presentation", "smooth", "directional"],
            parameters={
                "ease_curve": EffectParameter(
                    name="ease_curve",
                    type=str,
                    default_value="smooth",
                    choices=["smooth", "linear", "bounce"],
                    description="缓动曲线"
                ),
                "push_strength": EffectParameter(
                    name="push_strength",
                    type=float,
                    default_value=1.0,
                    min_value=0.5,
                    max_value=2.0,
                    description="推动强度"
                )
            }
        )

        # push_up - 上推转场
        self._register_effect_with_params(
            name="push_up",
            category=EffectCategory.TRANSITION,
            func=self._push_up,
            description="上推转场",
            popularity="medium",
            best_for=["slideshow", "presentation", "smooth", "vertical"],
            parameters={
                "ease_curve": EffectParameter(
                    name="ease_curve",
                    type=str,
                    default_value="smooth",
                    choices=["smooth", "linear", "bounce"],
                    description="缓动曲线"
                ),
                "push_strength": EffectParameter(
                    name="push_strength",
                    type=float,
                    default_value=1.0,
                    min_value=0.5,
                    max_value=2.0,
                    description="推动强度"
                )
            }
        )

        # push_down - 下推转场
        self._register_effect_with_params(
            name="push_down",
            category=EffectCategory.TRANSITION,
            func=self._push_down,
            description="下推转场",
            popularity="medium",
            best_for=["slideshow", "presentation", "smooth", "vertical"],
            parameters={
                "ease_curve": EffectParameter(
                    name="ease_curve",
                    type=str,
                    default_value="smooth",
                    choices=["smooth", "linear", "bounce"],
                    description="缓动曲线"
                ),
                "push_strength": EffectParameter(
                    name="push_strength",
                    type=float,
                    default_value=1.0,
                    min_value=0.5,
                    max_value=2.0,
                    description="推动强度"
                )
            }
        )

        # === 新增：现代创意转场 ===

        # liquid_drop - 液体滴落转场
        self._register_effect_with_params(
            name="liquid_drop",
            category=EffectCategory.MODERN_EFFECTS,
            func=self._liquid_drop,
            description="液体滴落效果，专业质感转场",
            popularity="high",
            best_for=["creative", "organic", "smooth", "professional"],
            parameters={
                "drop_count": EffectParameter(
                    name="drop_count",
                    type=int,
                    default_value=8,
                    min_value=3,
                    max_value=20,
                    description="液滴数量"
                ),
                "viscosity": EffectParameter(
                    name="viscosity",
                    type=float,
                    default_value=0.7,
                    min_value=0.1,
                    max_value=2.0,
                    description="粘稠度（影响流动速度）"
                ),
                "drop_color": EffectParameter(
                    name="drop_color",
                    type=str,
                    default_value="transparent",
                    choices=["transparent", "black", "white", "blue", "silver"],
                    description="液滴颜色"
                ),
                "surface_tension": EffectParameter(
                    name="surface_tension",
                    type=float,
                    default_value=0.5,
                    min_value=0.1,
                    max_value=1.0,
                    description="表面张力效果"
                )
            }
        )

        # horizontal_banding - 水平条带转场
        self._register_effect_with_params(
            name="horizontal_banding",
            category=EffectCategory.MODERN_EFFECTS,
            func=self._horizontal_banding,
            description="水平条带，复古电子美学",
            popularity="medium",
            best_for=["retro", "electronic", "gaming", "tech"],
            parameters={
                "band_count": EffectParameter(
                    name="band_count",
                    type=int,
                    default_value=20,
                    min_value=5,
                    max_value=50,
                    description="条带数量"
                ),
                "scan_speed": EffectParameter(
                    name="scan_speed",
                    type=float,
                    default_value=1.5,
                    min_value=0.5,
                    max_value=5.0,
                    description="扫描速度"
                ),
                "flicker_intensity": EffectParameter(
                    name="flicker_intensity",
                    type=float,
                    default_value=0.3,
                    min_value=0.0,
                    max_value=1.0,
                    description="闪烁强度"
                ),
                "retro_color": EffectParameter(
                    name="retro_color",
                    type=bool,
                    default_value=True,
                    description="是否使用复古色彩"
                )
            }
        )

    def _register_effect(self, name: str, category: EffectCategory, func: Callable):
        """注册特效（兼容方法，用于尚未标准化的特效）"""
        config = self._get_effect_config(name, category)

        effect = Effect(
            name=name,
            category=category,
            function=func,
            description=config.get("description", ""),
            popularity=config.get("popularity", "medium"),
            best_for=config.get("best_for", []),
            parameters={},  # 暂时为空，后续可以逐步标准化
            enabled=config.get("enabled", True)
        )

        self.effects_registry[name] = effect

    def _create_trending_config(self):
        """创建2024-2025流行特效配置"""
        return {
            "trending_transitions": {
                "glitch_2024": {
                    "enabled": True,
                    "popularity": "viral",
                    "description": "2024年最流行的故障风格转场",
                    "best_for": ["gaming", "tech", "music"],
                    "parameters": {
                        "intensity": 0.7,
                        "frequency": 8,
                        "color_shift": True
                    }
                },
                "speed_ramp": {
                    "enabled": True,
                    "popularity": "viral",
                    "description": "变速转场，社交媒体爆款",
                    "best_for": ["sports", "action", "lifestyle"],
                    "parameters": {
                        "acceleration": 2.5,
                        "smooth_curve": True
                    }
                },
                "pull_zoom": {
                    "enabled": True,
                    "popularity": "viral",
                    "description": "拉近拉远效果，TikTok热门",
                    "best_for": ["social_media", "product", "reveal"],
                    "parameters": {
                        "zoom_factor": 1.5,
                        "ease_type": "smooth"
                    }
                },
                # === 新增转场特效配置 ===
                "dissolve": {
                    "enabled": True,
                    "popularity": "high",
                    "description": "融解转场，经典专业效果",
                    "best_for": ["cinematic", "documentary", "professional"],
                    "parameters": {
                        "dissolve_duration": 1.0,
                        "opacity_curve": "smooth"
                    }
                },
                "wipe_left": {
                    "enabled": True,
                    "popularity": "high",
                    "description": "左擦除转场",
                    "best_for": ["presentation", "educational", "clean"],
                    "parameters": {
                        "direction": "left",
                        "edge_softness": 0.1
                    }
                },
                "wipe_right": {
                    "enabled": True,
                    "popularity": "high",
                    "description": "右擦除转场",
                    "best_for": ["presentation", "educational", "clean"],
                    "parameters": {
                        "direction": "right",
                        "edge_softness": 0.1
                    }
                },
                "flip_horizontal": {
                    "enabled": True,
                    "popularity": "medium",
                    "description": "水平翻转转场",
                    "best_for": ["creative", "artistic", "dynamic"],
                    "parameters": {
                        "flip_axis": "horizontal",
                        "perspective": 0.8
                    }
                },
                "push_left": {
                    "enabled": True,
                    "popularity": "medium",
                    "description": "左推转场",
                    "best_for": ["slideshow", "presentation", "smooth"],
                    "parameters": {
                        "direction": "left",
                        "ease_curve": "smooth"
                    }
                },
                "iris_in": {
                    "enabled": True,
                    "popularity": "medium",
                    "description": "光圈收缩转场",
                    "best_for": ["dramatic", "focus", "artistic"],
                    "parameters": {
                        "center_point": (0.5, 0.5),
                        "iris_shape": "circle"
                    }
                }
            },
            "trending_filters": {
                "cyberpunk_2024": {
                    "enabled": True,
                    "popularity": "viral",
                    "description": "2024升级版赛博朋克风格",
                    "best_for": ["gaming", "tech", "futuristic"],
                    "parameters": {
                        "blue_boost": 1.4,
                        "contrast": 1.3,
                        "neon_glow": True,
                        "scan_lines": True
                    }
                },
                "neon_glow": {
                    "enabled": True,
                    "popularity": "viral",
                    "description": "霓虹发光效果",
                    "best_for": ["night", "urban", "electronic"],
                    "parameters": {
                        "glow_intensity": 1.6,
                        "color_saturation": 1.4,
                        "bloom_radius": 20
                    }
                }
            },
            "text_animations": {
                "kinetic_2024": {
                    "enabled": True,
                    "popularity": "viral",
                    "description": "2024年动态字体趋势 - 增强版",
                    "best_for": ["marketing", "social", "explainer"],
                    "parameters": {
                        "animation_style": "elastic",
                        "stagger_delay": 0.1,
                        "bounce_factor": 1.2
                    }
                }
            },
            "modern_effects": {
                "light_leaks": {
                    "enabled": True,
                    "popularity": "viral",
                    "description": "光漏效果，梦幻质感",
                    "best_for": ["dreamy", "romantic", "artistic"],
                    "parameters": {
                        "leak_intensity": 0.6,
                        "color_temperature": "warm",
                        "opacity": 0.4
                    }
                },
                "particle_burst": {
                    "enabled": True,
                    "popularity": "high",
                    "description": "粒子爆发效果 - MoviePy 2.x 兼容版",
                    "best_for": ["celebration", "reveal", "impact"],
                    "parameters": {
                        "particle_count": 100,
                        "burst_radius": 200,
                        "fade_duration": 2.0,
                        "particle_color": [255, 255, 255],
                        "gravity": 0.5
                    }
                }
            }
        }

    def _dissolve(self, clip, dissolve_duration=1.0, opacity_curve="smooth", **kwargs):
        """融解转场效果 - MoviePy 2.x 兼容版"""

        def dissolve_transform(get_frame, t):
            """融解变换函数"""
            frame = get_frame(t)

            # 计算透明度
            progress = t / clip.duration
            if opacity_curve == "smooth":
                alpha = 1.0 - (1.0 - np.cos(progress * np.pi)) / 2
            else:
                alpha = 1.0 - progress

            # 应用透明度
            if alpha < 1.0:
                frame = (frame * alpha).astype(np.uint8)

            return frame

        return clip.transform(dissolve_transform)

    def _wipe_left(self, clip, direction="left", edge_softness=0.1, **kwargs):
        """左擦除转场效果 - MoviePy 2.x 兼容版"""

        def wipe_transform(get_frame, t):
            """擦除变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算擦除进度
            progress = t / clip.duration
            wipe_position = int(width * progress)

            # 创建mask
            mask = np.ones((height, width), dtype=np.float32)

            if direction == "left":
                # 从左向右擦除
                mask[:, :wipe_position] = 0

                # 添加边缘软化
                if edge_softness > 0 and wipe_position < width:
                    soft_edge_width = int(width * edge_softness)
                    for i in range(soft_edge_width):
                        if wipe_position + i < width:
                            alpha = i / soft_edge_width
                            mask[:, wipe_position + i] = alpha

            # 应用mask
            for c in range(3):
                frame[:, :, c] = (frame[:, :, c] * mask).astype(np.uint8)

            return frame

        return clip.transform(wipe_transform)

    def _wipe_right(self, clip, direction="right", edge_softness=0.1, **kwargs):
        """右擦除转场效果 - MoviePy 2.x 兼容版"""

        def wipe_transform(get_frame, t):
            """擦除变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算擦除进度
            progress = t / clip.duration
            wipe_position = int(width * (1 - progress))

            # 创建mask
            mask = np.ones((height, width), dtype=np.float32)

            # 从右向左擦除
            mask[:, wipe_position:] = 0

            # 添加边缘软化
            if edge_softness > 0 and wipe_position > 0:
                soft_edge_width = int(width * edge_softness)
                for i in range(soft_edge_width):
                    if wipe_position - i >= 0:
                        alpha = i / soft_edge_width
                        mask[:, wipe_position - i] = alpha

            # 应用mask
            for c in range(3):
                frame[:, :, c] = (frame[:, :, c] * mask).astype(np.uint8)

            return frame

        return clip.transform(wipe_transform)

    def _flip_horizontal(self, clip, flip_axis="horizontal", perspective=0.8, **kwargs):
        """水平翻转转场效果 - MoviePy 2.x 兼容版"""

        def flip_transform(get_frame, t):
            """翻转变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算翻转进度
            progress = t / clip.duration

            if progress < 0.5:
                # 前半段：原图缩小并翻转
                scale_x = 1.0 - progress * 2
                if scale_x > 0:
                    new_width = int(width * scale_x)
                    if new_width > 0:
                        resized = np.zeros_like(frame)
                        start_x = (width - new_width) // 2
                        # 使用 numpy 实现简单的缩放，避免 cv2 依赖
                        if new_width > 0:
                            # 简单的水平缩放
                            step = max(1, width // new_width)
                            resized[:, start_x:start_x + new_width] = frame[:, ::step][:, :new_width]
                        return resized
            else:
                # 后半段：翻转后的图放大
                scale_x = (progress - 0.5) * 2
                new_width = int(width * scale_x)
                if new_width > 0:
                    # 简单的水平翻转
                    flipped = np.fliplr(frame)
                    resized = np.zeros_like(frame)
                    start_x = (width - new_width) // 2
                    if new_width <= width:
                        resized[:, start_x:start_x + new_width] = flipped[:, start_x:start_x + new_width]
                    return resized

            return frame

        return clip.transform(flip_transform)

    def _push_left(self, clip, direction="left", ease_curve="smooth", **kwargs):
        """左推转场效果 - MoviePy 2.x 兼容版"""

        def push_transform(get_frame, t):
            """推拉变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算推拉进度
            progress = t / clip.duration
            if ease_curve == "smooth":
                progress = (1 - np.cos(progress * np.pi)) / 2

            # 计算偏移
            offset = int(width * progress)

            # 创建推拉效果
            result = np.zeros_like(frame)

            if direction == "left":
                # 向左推出
                if offset < width:
                    result[:, :-offset] = frame[:, offset:]

            return result

        return clip.transform(push_transform)

    def _iris_in(self, clip, center_point=(0.5, 0.5), iris_shape="circle", **kwargs):
        """光圈收缩转场效果 - MoviePy 2.x 兼容版"""

        def iris_transform(get_frame, t):
            """光圈变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算光圈进度
            progress = 1.0 - (t / clip.duration)  # 从1到0，收缩效果

            # 光圈中心
            center_x = int(width * center_point[0])
            center_y = int(height * center_point[1])

            # 最大半径
            max_radius = np.sqrt((max(center_x, width - center_x) ** 2) +
                                 (max(center_y, height - center_y) ** 2))

            # 当前半径
            current_radius = max_radius * progress

            # 创建mask
            mask = np.zeros((height, width), dtype=np.float32)

            if iris_shape == "circle":
                # 圆形光圈
                y, x = np.ogrid[:height, :width]
                distance = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
                mask[distance <= current_radius] = 1.0

                # 添加边缘软化
                edge_width = 10
                edge_mask = (distance > current_radius) & (distance <= current_radius + edge_width)
                edge_alpha = 1.0 - (distance[edge_mask] - current_radius) / edge_width
                mask[edge_mask] = edge_alpha

            # 应用mask
            for c in range(3):
                frame[:, :, c] = (frame[:, :, c] * mask).astype(np.uint8)

            return frame

        return clip.transform(iris_transform)

    def _register_effect(self, name: str, category: EffectCategory, func: Callable):
        """注册特效"""
        self.effects_registry[name] = {
            "category": category,
            "function": func,
            "config": self._get_effect_config(name, category)
        }

    def _get_effect_config(self, name: str, category: EffectCategory):
        """获取特效配置"""
        category_map = {
            EffectCategory.TRANSITION: "trending_transitions",
            EffectCategory.FILTER: "trending_filters",
            EffectCategory.TEXT_ANIMATION: "text_animations",
            EffectCategory.MODERN_EFFECTS: "modern_effects",
            EffectCategory.CINEMATIC: "trending_filters"
        }
        category_key = category_map.get(category, "trending_transitions")
        return self.effects_config.get(category_key, {}).get(name, {})

    # === MoviePy 2.x 兼容的特效实现 ===

    def _glitch_2024(self, clip, intensity=0.7, frequency=8, color_shift=True, **kwargs):
        """2024升级版故障效果 - MoviePy 2.x 兼容版"""

        def glitch_transform(image):
            """图像变换函数"""
            # 随机故障触发
            if np.random.random() < frequency / 100:
                # RGB通道分离
                shift_amount = int(intensity * 15)

                if color_shift and shift_amount > 0 and shift_amount < image.shape[1]:
                    # 红色通道右移
                    image[:-shift_amount, :, 0] = image[shift_amount:, :, 0]
                    # 蓝色通道左移
                    image[shift_amount:, :, 2] = image[:-shift_amount, :, 2]

                    # 添加扫描线效果
                    for i in range(0, image.shape[0], 4):
                        image[i, :] = image[i, :] * 0.8

                # 数字噪点
                noise = np.random.randint(0, 50, image.shape, dtype=np.uint8)
                image = np.clip(image.astype(int) + noise, 0, 255).astype(np.uint8)

            return image

        # 使用 MoviePy 2.x 的 image_transform 方法
        return clip.image_transform(glitch_transform)

    def _cyberpunk_2024(self, clip, blue_boost=1.4, contrast=1.3, neon_glow=True, scan_lines=True, **kwargs):
        """2024升级版赛博朋克风格 - MoviePy 2.x 兼容版"""

        def cyberpunk_transform(image):
            """赛博朋克图像变换"""
            # 增强蓝色和青色
            image[:, :, 2] = np.clip(image[:, :, 2] * blue_boost, 0, 255)
            image[:, :, 1] = np.clip(image[:, :, 1] * 1.1, 0, 255)

            # 提高对比度
            image = np.clip((image - 128) * contrast + 128, 0, 255)

            # 添加扫描线
            if scan_lines:
                for i in range(0, image.shape[0], 3):
                    image[i, :] = image[i, :] * 0.9

            # 霓虹发光效果
            if neon_glow:
                bright_mask = np.max(image, axis=2) > 200
                image[bright_mask] = np.clip(image[bright_mask] * 1.2, 0, 255)

            return image.astype(np.uint8)

        return clip.image_transform(cyberpunk_transform)

    def _neon_glow(self, clip, glow_intensity=1.6, color_saturation=1.4, **kwargs):
        """霓虹发光效果 - MoviePy 2.x 兼容版"""

        def neon_transform(image):
            """霓虹发光变换"""
            # 增强饱和度
            image = np.clip(image * color_saturation, 0, 255)

            # 发光效果：增强高亮区域
            brightness = np.mean(image, axis=2)
            glow_mask = brightness > 150

            # 为高亮区域添加发光
            image[glow_mask] = np.clip(image[glow_mask] * glow_intensity, 0, 255)

            return image.astype(np.uint8)

        return clip.image_transform(neon_transform)

    def _kinetic_typography_2024(self, text_clip, animation_style="elastic", stagger_delay=0.1, bounce_factor=1.2,
                                 **kwargs):
        """2024年动态字体效果 - MoviePy 2.x 兼容版"""

        # 修改1: 更准确的文字剪辑检查
        if not isinstance(text_clip, TextClip):
            logger.warning(f"Kinetic特效参数类型不匹配 - 期望TextClip，得到: {type(text_clip)}")
            return text_clip

        duration = text_clip.duration if text_clip.duration else 3.0
        logger.debug(f"Kinetic特效应用: 动画风格={animation_style} 时长={duration}s")

        if animation_style == "elastic":
            # 修改2: 简化并修正弹性缩放动画逻辑
            def elastic_resize(t):
                progress = min(t / duration, 1.0)  # 确保不超过1.0

                if progress < 0.3:
                    # 0-30%: 从0.3倍缩放到1.0倍 (快速放大)
                    scale = 0.3 + 0.7 * (progress / 0.3)
                elif progress < 0.7:
                    # 30-70%: 弹性震荡效果
                    bounce_progress = (progress - 0.3) / 0.4
                    oscillation = np.sin(bounce_progress * np.pi * 6) * 0.15 * (1 - bounce_progress)
                    scale = 1.0 + oscillation
                else:
                    # 70-100%: 稳定在1.0倍
                    scale = 1.0

                # 修改3: 确保缩放值在合理范围内
                scale = max(0.1, min(scale, 2.0))
                # 性能优化: 移除动画帧日志以避免性能影响
                logger.debug(f"Animation frame: t={t:.2f}, progress={progress:.2f}, scale={scale:.2f}")
                return scale
            # 使用 MoviePy 2.x 的方法
            return text_clip.with_effects([
                vfx.FadeIn(0.3),
                vfx.Resize(elastic_resize)
            ])
        elif animation_style == "bounce_in":
            # 修改4: 简化弹跳入场效果
            def bounce_resize(t):
                progress = min(t / duration, 1.0)
                if progress < 0.6:
                    # 弹跳阶段
                    bounce_t = progress / 0.6
                    bounce = abs(np.sin(bounce_t * np.pi * 4)) * 0.3 * (1 - bounce_t)
                    scale = 0.7 + bounce_t * 0.3 + bounce
                else:
                    # 稳定阶段
                    scale = 1.0

                scale = max(0.1, min(scale, 2.0))
                return scale

            return text_clip.with_effects([
                vfx.FadeIn(0.2),
                vfx.Resize(bounce_resize)
            ])

        else:
            # 默认效果：简单淡入
            logger.debug("使用默认淡入效果")
            return text_clip.with_effects([vfx.FadeIn(0.5)])

    def _light_leaks(self, clip, leak_intensity=0.6, color_temperature="warm", opacity=0.4, **kwargs):
        """光漏效果 - MoviePy 2.x 兼容版"""

        def light_leak_transform(image):
            """光漏图像变换"""
            # 随机生成光漏
            if np.random.random() < 0.2:  # 20%概率
                leak_color = [255, 200, 150] if color_temperature == "warm" else [150, 200, 255]

                height, width = image.shape[:2]
                side = np.random.choice(['top', 'bottom', 'left', 'right'])

                if side == 'top':
                    leak_area = image[:int(height * 0.3), :]
                elif side == 'bottom':
                    leak_area = image[int(height * 0.7):, :]
                elif side == 'left':
                    leak_area = image[:, :int(width * 0.3)]
                else:  # right
                    leak_area = image[:, int(width * 0.7):]

                # 添加光漏效果
                for i, color in enumerate(leak_color):
                    leak_area[:, :, i] = np.clip(
                        leak_area[:, :, i] + color * leak_intensity * opacity,
                        0, 255
                    )

            return image

        return clip.image_transform(light_leak_transform)

    def _particle_burst(self, clip, particle_count=100, burst_radius=200, fade_duration=2.0,
                        particle_color=(255, 255, 255), gravity=0.5, **kwargs):
        """粒子爆发效果 - MoviePy 2.x 兼容版，使用 transform() 方法"""

        # 粒子系统状态
        particles_state = {'particles': None, 'initialized': False}

        def particle_transform(get_frame, t):
            """粒子变换函数"""
            frame = get_frame(t).copy()
            height, width = frame.shape[:2]

            # 粒子爆发的时间点
            burst_time = clip.duration / 2
            time_since_burst = t - burst_time

            # 只在爆发时间窗口内显示粒子
            if 0 <= time_since_burst <= fade_duration:
                # 初始化粒子（只在爆发开始时执行一次）
                if not particles_state['initialized']:
                    particles_state['particles'] = []
                    center_x, center_y = width // 2, height // 2

                    # 创建粒子
                    for _ in range(particle_count):
                        angle = np.random.uniform(0, 2 * np.pi)
                        speed = np.random.uniform(50, burst_radius)

                        vx = np.cos(angle) * speed
                        vy = np.sin(angle) * speed

                        start_x = center_x + np.random.uniform(-20, 20)
                        start_y = center_y + np.random.uniform(-20, 20)

                        life = np.random.uniform(fade_duration * 0.5, fade_duration)
                        size = np.random.uniform(1, 3)

                        particle = {
                            'x': start_x, 'y': start_y,
                            'vx': vx, 'vy': vy,
                            'life': life, 'max_life': life,
                            'size': size, 'color': particle_color
                        }
                        particles_state['particles'].append(particle)

                    particles_state['initialized'] = True

                # 更新和绘制粒子
                dt = 1.0 / 30  # 假设30fps
                active_particles = []

                for particle in particles_state['particles']:
                    # 更新粒子位置
                    particle['x'] += particle['vx'] * dt
                    particle['y'] += particle['vy'] * dt
                    particle['vy'] += gravity * dt * 30  # 重力
                    particle['life'] -= dt

                    # 检查粒子是否还活着且在屏幕内
                    if (particle['life'] > 0 and
                            0 <= particle['x'] < width and
                            0 <= particle['y'] < height):

                        active_particles.append(particle)

                        # 绘制粒子
                        alpha = particle['life'] / particle['max_life']
                        px, py = int(particle['x']), int(particle['y'])
                        size = max(1, int(particle['size'] * alpha))

                        # 确保坐标在有效范围内
                        x1 = max(0, px - size)
                        x2 = min(width, px + size + 1)
                        y1 = max(0, py - size)
                        y2 = min(height, py + size + 1)

                        if x2 > x1 and y2 > y1:
                            # 绘制粒子点
                            for dy in range(y1, y2):
                                for dx in range(x1, x2):
                                    distance = np.sqrt((dx - px) ** 2 + (dy - py) ** 2)
                                    if distance <= size:
                                        intensity = alpha * (1 - distance / (size + 1))

                                        # 混合颜色
                                        for c in range(3):
                                            original = frame[dy, dx, c]
                                            particle_val = particle_color[c] if len(particle_color) > c else 255
                                            frame[dy, dx, c] = min(255,
                                                                   original + intensity * particle_val * 0.8)

                particles_state['particles'] = active_particles

            # 清理粒子列表（在效果结束后）
            elif time_since_burst > fade_duration:
                particles_state['particles'] = []
                particles_state['initialized'] = False

            return frame

        # 使用 MoviePy 2.x 的 transform 方法
        return clip.transform(particle_transform)

    def _speed_ramp(self, clip, acceleration=2.5, smooth_curve=True, **kwargs):
        """变速转场效果 - MoviePy 2.x 兼容版"""

        def speed_transform(t):
            """时间变换函数"""
            if smooth_curve:
                normalized_t = t / clip.duration
                if normalized_t < 0.3:
                    return t * acceleration
                elif normalized_t > 0.7:
                    return t / acceleration
                else:
                    return t
            else:
                return t * acceleration if t < clip.duration / 2 else t

        # 使用 MoviePy 2.x 的 time_transform 方法
        return clip.time_transform(speed_transform)

    def _pull_zoom(self, clip, zoom_factor=1.5, ease_type="smooth", **kwargs):
        """拉近拉远效果 - MoviePy 2.x 兼容版"""

        def zoom_transform(t):
            """缩放变换函数"""
            progress = t / clip.duration

            if ease_type == "smooth":
                zoom = 1 + (zoom_factor - 1) * (1 - np.cos(progress * np.pi)) / 2
            else:
                zoom = 1 + (zoom_factor - 1) * progress

            return zoom

        # 使用 MoviePy 2.x 的 with_effects 方法
        return clip.with_effects([vfx.Resize(zoom_transform)])

    # === 工具方法 ===

    def apply_trending_effect(self, clip, effect_name: str, **kwargs) -> EffectResult:
        """应用流行特效（标准化版本）"""
        start_time = time.time()

        try:
            # 检查特效是否存在
            if effect_name not in self.effects_registry:
                raise EffectNotFoundError(f"特效 '{effect_name}' 未找到")

            effect = self.effects_registry[effect_name]

            # 检查特效是否启用
            if not effect.enabled:
                raise EffectNotFoundError(f"特效 '{effect_name}' 已禁用")

            # 参数验证
            try:
                validated_params = self.parameter_validator.validate_parameters(effect, kwargs)
            except ParameterValidationError as e:
                return EffectResult(
                    success=False,
                    effect_name=effect_name,
                    error_message=f"参数验证失败: {str(e)}",
                    processing_time=time.time() - start_time
                )

            # 应用特效
            processed_clip = effect.function(clip, **validated_params)

            if processed_clip is None:
                return EffectResult(
                    success=False,
                    effect_name=effect_name,
                    error_message="特效函数返回 None",
                    processing_time=time.time() - start_time
                )

            return EffectResult(
                success=True,
                effect_name=effect_name,
                processed_clip=processed_clip,
                processing_time=time.time() - start_time,
                applied_parameters=validated_params
            )

        except Exception as e:
            logger.error(f"特效应用失败 '{effect_name}': {e}")
            logger.debug(f"特效应用详细错误: {traceback.format_exc()}")
            return EffectResult(
                success=False,
                effect_name=effect_name,
                error_message=str(e),
                processing_time=time.time() - start_time
            )

    # 添加兼容方法，保持向后兼容
    def apply_trending_effect_legacy(self, clip, effect_name: str, **kwargs):
        """向后兼容的特效应用方法"""
        result = self.apply_trending_effect(clip, effect_name, **kwargs)
        if result.success:
            return result.processed_clip
        else:
            logger.warning(f"特效应用失败 '{effect_name}': {result.error_message}")
            return clip

    def get_trending_effects_by_domain(self, domain: str) -> List[str]:
        """根据领域获取推荐的流行特效"""
        recommended = []

        for effect_name, effect in self.effects_registry.items():
            # 修复：直接访问Effect对象的属性
            best_for = effect.best_for if hasattr(effect, 'best_for') else []

            if domain in best_for or any(keyword in domain for keyword in best_for):
                recommended.append(effect_name)

        return recommended

    def get_viral_effects(self) -> List[str]:
        """获取病毒式传播的特效"""
        viral_effects = []

        for effect_name, effect in self.effects_registry.items():
            # 修复：直接访问Effect对象的属性
            if hasattr(effect, 'popularity') and effect.popularity == "viral":
                viral_effects.append(effect_name)

        return viral_effects

    def _save_config(self):
        """保存配置"""
        try:
            os.makedirs(os.path.dirname(self.effects_config_path), exist_ok=True)
            with open(self.effects_config_path, 'w', encoding='utf-8') as f:
                json.dump(self.effects_config, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"特效配置保存失败: {e}")

    def get_effect_info(self, effect_name: str) -> Optional[Effect]:
        """获取特效详细信息"""
        return self.effects_registry.get(effect_name)

    def list_effects_by_category(self, category: EffectCategory) -> List[Effect]:
        """按类别列出特效"""
        return [effect for effect in self.effects_registry.values()
                if effect.category == category]

    def get_effect_parameters(self, effect_name: str) -> Dict[str, EffectParameter]:
        """获取特效参数定义"""
        effect = self.effects_registry.get(effect_name)
        return effect.parameters if effect else {}

    def validate_effect_params(self, effect_name: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """验证特效参数（不应用特效）"""
        if effect_name not in self.effects_registry:
            raise EffectNotFoundError(f"特效 '{effect_name}' 未找到")

        effect = self.effects_registry[effect_name]
        return self.parameter_validator.validate_parameters(effect, params)

    def _whip_pan(self, clip, direction="right", speed=3.0, blur_intensity=15.0, whip_duration=0.3, **kwargs):
        """快速摇镜转场 - MoviePy 2.x 兼容版"""

        def whip_transform(get_frame, t):
            """摇镜变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算摇镜进度
            whip_progress = min(t / whip_duration, 1.0)

            # 在摇镜时间内应用效果
            if t < whip_duration:
                # 计算偏移量
                if direction == "right":
                    offset_x = int(width * whip_progress * speed)
                    offset_y = 0
                elif direction == "left":
                    offset_x = -int(width * whip_progress * speed)
                    offset_y = 0
                elif direction == "up":
                    offset_x = 0
                    offset_y = -int(height * whip_progress * speed)
                elif direction == "down":
                    offset_x = 0
                    offset_y = int(height * whip_progress * speed)

                # 创建运动模糊效果
                result_frame = np.zeros_like(frame)

                # 多重采样创建运动模糊
                blur_samples = int(blur_intensity / 3)
                for i in range(max(1, blur_samples)):
                    sample_progress = i / max(1, blur_samples - 1) if blur_samples > 1 else 0

                    # 计算当前采样的偏移
                    sample_offset_x = int(offset_x * sample_progress)
                    sample_offset_y = int(offset_y * sample_progress)

                    # 创建偏移后的帧
                    shifted_frame = np.zeros_like(frame)

                    # 应用偏移
                    if direction in ["right", "left"]:
                        if offset_x > 0:  # 右移
                            if sample_offset_x < width:
                                shifted_frame[:, sample_offset_x:] = frame[:, :width - sample_offset_x]
                        else:  # 左移
                            if abs(sample_offset_x) < width:
                                shifted_frame[:, :width + sample_offset_x] = frame[:, abs(sample_offset_x):]
                    else:  # 上下移动
                        if offset_y > 0:  # 下移
                            if sample_offset_y < height:
                                shifted_frame[sample_offset_y:, :] = frame[:height - sample_offset_y, :]
                        else:  # 上移
                            if abs(sample_offset_y) < height:
                                shifted_frame[:height + sample_offset_y, :] = frame[abs(sample_offset_y):, :]

                    # 累加到结果帧（平均混合）
                    result_frame = result_frame + shifted_frame / blur_samples

                # 确保数值在有效范围内
                result_frame = np.clip(result_frame, 0, 255).astype(np.uint8)
                return result_frame
            else:
                # 摇镜结束后返回正常帧
                return frame

        return clip.transform(whip_transform)

    # ===== 2. 特效实现方法（在 TrendingEffectsManager 类中添加） =====

    def _match_cut(self, clip, match_region="center", match_threshold=0.8,
                   transition_speed=1.0, blend_duration=0.2, **kwargs):
        """匹配剪辑转场 - MoviePy 2.x 兼容版"""

        def match_cut_transform(get_frame, t):
            """匹配剪辑变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算转场进度
            progress = min(t / clip.duration, 1.0)

            # 定义匹配区域
            if match_region == "center":
                region_x1, region_y1 = width // 4, height // 4
                region_x2, region_y2 = 3 * width // 4, 3 * height // 4
            elif match_region == "top":
                region_x1, region_y1 = 0, 0
                region_x2, region_y2 = width, height // 3
            elif match_region == "bottom":
                region_x1, region_y1 = 0, 2 * height // 3
                region_x2, region_y2 = width, height
            elif match_region == "left":
                region_x1, region_y1 = 0, 0
                region_x2, region_y2 = width // 3, height
            elif match_region == "right":
                region_x1, region_y1 = 2 * width // 3, 0
                region_x2, region_y2 = width, height
            else:  # auto
                region_x1, region_y1 = width // 3, height // 3
                region_x2, region_y2 = 2 * width // 3, 2 * height // 3

            # 在转场时间内应用匹配效果
            transition_point = clip.duration * (1 - blend_duration)

            if t >= transition_point:
                # 计算混合进度
                blend_progress = (t - transition_point) / blend_duration
                blend_progress = min(blend_progress, 1.0)

                # 应用速度曲线
                eased_progress = blend_progress ** (1.0 / transition_speed)

                # 创建匹配区域高亮效果
                result_frame = frame.copy()

                # 在匹配区域添加微妙的高亮
                highlight_intensity = 0.3 * (1 - eased_progress)
                if highlight_intensity > 0:
                    highlight_region = result_frame[region_y1:region_y2, region_x1:region_x2]
                    highlighted = np.clip(highlight_region + highlight_intensity * 50, 0, 255)
                    result_frame[region_y1:region_y2, region_x1:region_x2] = highlighted

                # 添加淡出效果
                fade_alpha = 1.0 - eased_progress
                result_frame = (result_frame * fade_alpha).astype(np.uint8)

                return result_frame
            else:
                return frame

        return clip.transform(match_cut_transform)

    def _dolly_zoom(self, clip, zoom_type="zoom_in", zoom_factor=2.0, focus_point=(0.5, 0.5),
                    speed_curve="ease_in_out", shake_intensity=0.0, **kwargs):
        """推拉变焦转场 - MoviePy 2.x 兼容版（性能优化）"""

        def dolly_zoom_transform(get_frame, t):
            """推拉变焦变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算变焦进度
            progress = t / clip.duration

            # 应用速度曲线
            if speed_curve == "ease_in":
                eased_progress = progress ** 2
            elif speed_curve == "ease_out":
                eased_progress = 1 - (1 - progress) ** 2
            elif speed_curve == "ease_in_out":
                if progress < 0.5:
                    eased_progress = 2 * progress ** 2
                else:
                    eased_progress = 1 - 2 * (1 - progress) ** 2
            elif speed_curve == "dramatic":
                eased_progress = 0.5 * (1 - np.cos(progress * np.pi))
            else:  # linear
                eased_progress = progress

            # 计算当前缩放因子
            if zoom_type == "zoom_in":
                current_zoom = 1.0 + (zoom_factor - 1.0) * eased_progress
            elif zoom_type == "zoom_out":
                current_zoom = zoom_factor - (zoom_factor - 1.0) * eased_progress
            elif zoom_type == "zoom_in_out":
                if progress < 0.5:
                    mid_progress = progress * 2
                    current_zoom = 1.0 + (zoom_factor - 1.0) * mid_progress
                else:
                    mid_progress = (progress - 0.5) * 2
                    current_zoom = zoom_factor - (zoom_factor - 1.0) * mid_progress
            else:  # crash_zoom
                current_zoom = 1.0 + (zoom_factor - 1.0) * (eased_progress ** 0.3)

            # 添加震动效果
            shake_x = shake_y = 0
            if shake_intensity > 0:
                shake_amount = int(shake_intensity * 10 * eased_progress)
                shake_x = np.random.randint(-shake_amount, shake_amount + 1)
                shake_y = np.random.randint(-shake_amount, shake_amount + 1)

            # 计算焦点位置
            focus_x = int(width * focus_point[0]) + shake_x
            focus_y = int(height * focus_point[1]) + shake_y

            # 性能优化：使用向量化操作替代双重循环
            if abs(current_zoom - 1.0) > 0.01:
                # 计算新的尺寸
                new_width = int(width / current_zoom)
                new_height = int(height / current_zoom)

                if new_width > 0 and new_height > 0:
                    # 计算裁剪区域
                    crop_x1 = max(0, focus_x - new_width // 2)
                    crop_y1 = max(0, focus_y - new_height // 2)
                    crop_x2 = min(width, crop_x1 + new_width)
                    crop_y2 = min(height, crop_y1 + new_height)

                    # 调整裁剪区域确保尺寸正确
                    if crop_x2 - crop_x1 != new_width:
                        crop_x1 = max(0, crop_x2 - new_width)
                    if crop_y2 - crop_y1 != new_height:
                        crop_y1 = max(0, crop_y2 - new_height)

                    # 裁剪并缩放 - 使用OpenCV进行高效缩放
                    try:
                        import cv2
                        cropped = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                        if cropped.size > 0:
                            result_frame = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)
                            return result_frame
                    except ImportError:
                        # 回退到numpy实现，但使用更高效的算法
                        cropped = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                        if cropped.size > 0:
                            # 使用numpy的简化缩放
                            from scipy import ndimage
                            zoom_factors = (height / cropped.shape[0], width / cropped.shape[1], 1)
                            result_frame = ndimage.zoom(cropped, zoom_factors, order=1)
                            return result_frame.astype(np.uint8)

            return frame

        return clip.transform(dolly_zoom_transform)

    def _cross_dissolve(self, clip, dissolve_type="standard", overlap_duration=1.0,
                        bias=0.5, color_correction=True, **kwargs):
        """交叉融解转场 - 修复版本，真正的交叉融解效果"""

        # 重要说明：真正的 cross_dissolve 需要两个片段
        # 这个实现是在特效组合器级别处理的
        # 这里提供一个改进的单片段过渡效果

        def improved_dissolve_transform(get_frame, t):
            """改进的融解变换函数"""
            frame = get_frame(t)

            if clip.duration <= 0:
                return frame

            # 计算在片段中的相对位置
            progress = t / clip.duration

            # 在片段开始时淡入，结束时淡出
            if progress < 0.1:
                # 前10%时间淡入
                fade_in_progress = progress / 0.1
                if dissolve_type == "soft":
                    alpha = (1.0 - np.cos(fade_in_progress * np.pi)) / 2
                else:
                    alpha = fade_in_progress
                frame = (frame * alpha).astype(np.uint8)

            elif progress > 0.9:
                # 后10%时间淡出
                fade_out_progress = (progress - 0.9) / 0.1
                if dissolve_type == "soft":
                    alpha = 1.0 - (1.0 - np.cos(fade_out_progress * np.pi)) / 2
                else:
                    alpha = 1.0 - fade_out_progress
                frame = (frame * alpha).astype(np.uint8)

            return frame

        return clip.transform(improved_dissolve_transform)

    def apply_cross_dissolve_between_clips(self, clip1, clip2, overlap_duration=1.0,
                                           dissolve_type="standard", bias=0.5):
        """在两个片段之间应用真正的交叉融解

        Args:
            clip1: 第一个片段
            clip2: 第二个片段
            overlap_duration: 重叠时间（秒）
            dissolve_type: 融解类型
            bias: 偏向性 (0.0=偏向clip1, 1.0=偏向clip2)

        Returns:
            融合后的片段
        """

        # 确保重叠时间不超过任一片段的长度
        max_overlap = min(clip1.duration, clip2.duration, overlap_duration)

        # 计算融解区域
        clip1_fade_start = clip1.duration - max_overlap

        def clip1_fade_out(get_frame, t):
            """第一个片段的淡出函数"""
            frame = get_frame(t)

            if t >= clip1_fade_start:
                # 在淡出区域
                fade_progress = (t - clip1_fade_start) / max_overlap

                # 应用偏向调整
                if bias != 0.5:
                    if bias < 0.5:
                        # 偏向保留更多第一个片段
                        fade_progress = fade_progress ** (1.0 / (bias * 2))
                    else:
                        # 偏向更快消失
                        fade_progress = fade_progress ** (bias * 2)

                # 根据融解类型计算alpha
                if dissolve_type == "soft":
                    alpha = 1.0 - (1.0 - np.cos(fade_progress * np.pi)) / 2
                elif dissolve_type == "hard":
                    alpha = 1.0 - fade_progress ** 3
                else:  # standard
                    alpha = 1.0 - fade_progress

                frame = (frame * alpha).astype(np.uint8)

            return frame

        def clip2_fade_in(get_frame, t):
            """第二个片段的淡入函数"""
            frame = get_frame(t)

            if t <= max_overlap:
                # 在淡入区域
                fade_progress = t / max_overlap

                # 应用偏向调整（与clip1相反）
                if bias != 0.5:
                    if bias < 0.5:
                        fade_progress = fade_progress ** (bias * 2)
                    else:
                        fade_progress = fade_progress ** (1.0 / (bias * 2))

                # 根据融解类型计算alpha
                if dissolve_type == "soft":
                    alpha = (1.0 - np.cos(fade_progress * np.pi)) / 2
                elif dissolve_type == "hard":
                    alpha = fade_progress ** 3
                else:  # standard
                    alpha = fade_progress

                frame = (frame * alpha).astype(np.uint8)

            return frame

        # 创建淡出的第一个片段
        clip1_faded = clip1.transform(clip1_fade_out)

        # 创建淡入的第二个片段，并设置开始时间
        clip2_faded = clip2.transform(clip2_fade_in).with_start(clip1_fade_start)

        # 合成两个片段
        final_duration = clip1.duration + clip2.duration - max_overlap
        result = CompositeVideoClip([clip1_faded, clip2_faded],
                                    size=clip1.size if hasattr(clip1, 'size') else (1920, 1080))
        result = result.with_duration(final_duration)

        return result

    def apply_cross_dissolve_template(self, clips, overlap_duration=0.5, dissolve_type="standard"):
        """应用交叉融解到多个片段

        Args:
            clips: 片段列表
            overlap_duration: 重叠时间
            dissolve_type: 融解类型

        Returns:
            CompositionResult: 组合结果
        """
        if len(clips) < 2:
            return CompositionResult(
                success=False,
                error_message="交叉融解至少需要2个片段"
            )

        try:
            # 依次处理每对相邻片段
            result_clip = clips[0]

            for i in range(1, len(clips)):
                result_clip = self.apply_cross_dissolve_between_clips(
                    result_clip, clips[i], overlap_duration, dissolve_type
                )

            return CompositionResult(
                success=True,
                processed_clip=result_clip,
                applied_effects=["cross_dissolve"],
                processing_time=0.0  # 实际应该计算时间
            )

        except Exception as e:
            return CompositionResult(
                success=False,
                error_message=f"交叉融解失败: {str(e)}"
            )

    def _spin(self, clip, rotation_angle=180.0, rotation_direction="clockwise",
              spin_center=(0.5, 0.5), zoom_during_spin=False, blur_edges=True, **kwargs):
        """旋转转场 - MoviePy 2.x 兼容版"""

        def spin_transform(get_frame, t):
            """旋转变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算旋转进度
            progress = t / clip.duration

            # 计算当前旋转角度
            if rotation_direction == "counterclockwise":
                current_angle = -rotation_angle * progress
            else:  # clockwise or auto
                current_angle = rotation_angle * progress

            # 转换为弧度
            angle_rad = np.radians(current_angle)

            # 旋转中心
            center_x = int(width * spin_center[0])
            center_y = int(height * spin_center[1])

            # 创建旋转后的帧
            result_frame = np.zeros_like(frame)

            # 简化的旋转实现
            cos_angle = np.cos(angle_rad)
            sin_angle = np.sin(angle_rad)

            # 可选的缩放效果
            scale = 1.0
            if zoom_during_spin:
                scale = 1.0 + 0.5 * np.sin(progress * np.pi)  # 在旋转过程中缩放

            for y in range(height):
                for x in range(width):
                    # 平移到中心
                    tx = x - center_x
                    ty = y - center_y

                    # 应用旋转和缩放
                    rotated_x = int((tx * cos_angle - ty * sin_angle) / scale + center_x)
                    rotated_y = int((tx * sin_angle + ty * cos_angle) / scale + center_y)

                    # 检查边界
                    if 0 <= rotated_x < width and 0 <= rotated_y < height:
                        result_frame[y, x] = frame[rotated_y, rotated_x]

            # 边缘模糊
            if blur_edges and progress > 0.1:
                # 简单的边缘淡化
                fade_width = int(min(width, height) * 0.1)

                # 创建淡化mask
                for y in range(height):
                    for x in range(width):
                        edge_dist = min(x, y, width - x - 1, height - y - 1)
                        if edge_dist < fade_width:
                            fade_factor = edge_dist / fade_width
                            result_frame[y, x] = (result_frame[y, x] * fade_factor).astype(np.uint8)

            return result_frame

        return clip.transform(spin_transform)

    def _burn(self, clip, burn_direction="bottom_up", flame_intensity=1.5,
              flame_color="orange_red", burn_speed=1.0, ember_effect=True, **kwargs):
        """燃烧转场 - MoviePy 2.x 兼容版"""

        # 定义火焰颜色
        flame_colors = {
            "orange_red": [(255, 100, 0), (255, 200, 50), (255, 255, 100)],
            "blue_flame": [(0, 100, 255), (50, 150, 255), (100, 200, 255)],
            "white_hot": [(255, 255, 255), (255, 255, 200), (255, 200, 100)],
            "purple_magic": [(150, 0, 255), (200, 50, 255), (255, 100, 200)]
        }

        def burn_transform(get_frame, t):
            """燃烧变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算燃烧进度
            progress = min(t * burn_speed / clip.duration, 1.0)

            # 创建燃烧效果
            result_frame = frame.copy()
            colors = flame_colors[flame_color]

            # 根据燃烧方向计算燃烧区域
            if burn_direction == "bottom_up":
                burn_line = int(height * (1 - progress))
                burn_region = slice(burn_line, height)
                coord_func = lambda i: (burn_line + i, slice(None))
            elif burn_direction == "top_down":
                burn_line = int(height * progress)
                burn_region = slice(0, burn_line)
                coord_func = lambda i: (burn_line - i - 1, slice(None))
            elif burn_direction == "left_right":
                burn_line = int(width * progress)
                burn_region = slice(0, burn_line)
                coord_func = lambda i: (slice(None), burn_line - i - 1)
            elif burn_direction == "right_left":
                burn_line = int(width * (1 - progress))
                burn_region = slice(burn_line, width)
                coord_func = lambda i: (slice(None), burn_line + i)
            else:  # center_out
                center_x, center_y = width // 2, height // 2
                burn_radius = int(min(width, height) * progress / 2)

                # 圆形燃烧效果
                y, x = np.ogrid[:height, :width]
                distance = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
                burn_mask = distance <= burn_radius

                # 应用燃烧效果到圆形区域
                flame_effect = np.zeros_like(frame)
                for i, color in enumerate(colors):
                    flame_ring = (distance <= burn_radius + i * 3) & (distance > burn_radius + (i - 1) * 3)
                    flame_effect[flame_ring] = color

                # 混合火焰效果
                flame_alpha = 0.7 * flame_intensity
                result_frame[burn_mask] = (
                        result_frame[burn_mask] * (1 - flame_alpha) +
                        flame_effect[burn_mask] * flame_alpha
                ).astype(np.uint8)

                # 添加余烬效果
                if ember_effect and burn_radius > 10:
                    ember_count = int(burn_radius / 5)
                    for _ in range(ember_count):
                        ember_x = center_x + np.random.randint(-burn_radius, burn_radius)
                        ember_y = center_y + np.random.randint(-burn_radius, burn_radius)

                        if 0 <= ember_x < width and 0 <= ember_y < height:
                            ember_size = np.random.randint(1, 4)
                            ember_color = colors[np.random.randint(len(colors))]

                            for dy in range(-ember_size, ember_size + 1):
                                for dx in range(-ember_size, ember_size + 1):
                                    ex, ey = ember_x + dx, ember_y + dy
                                    if 0 <= ex < width and 0 <= ey < height:
                                        result_frame[ey, ex] = ember_color

                return result_frame

            # 线性燃烧效果（非center_out方向）
            flame_height = int(height * 0.1)  # 火焰高度

            for i in range(flame_height):
                flame_intensity_at_level = flame_intensity * (1 - i / flame_height)

                if flame_intensity_at_level > 0:
                    try:
                        coords = coord_func(i)
                        if isinstance(coords[0], slice) or isinstance(coords[1], slice):
                            # 应用火焰颜色
                            color_index = min(i // 3, len(colors) - 1)
                            flame_color_rgb = colors[color_index]

                            # 混合原始颜色和火焰颜色
                            alpha = min(flame_intensity_at_level * 0.6, 1.0)

                            if coords[0] != slice(None):  # 水平燃烧
                                if coords[0] < height:
                                    original = result_frame[coords[0], coords[1]]
                                    result_frame[coords[0], coords[1]] = (
                                            original * (1 - alpha) +
                                            np.array(flame_color_rgb) * alpha
                                    ).astype(np.uint8)
                            else:  # 垂直燃烧
                                if coords[1] < width:
                                    original = result_frame[coords[0], coords[1]]
                                    result_frame[coords[0], coords[1]] = (
                                            original * (1 - alpha) +
                                            np.array(flame_color_rgb) * alpha
                                    ).astype(np.uint8)
                    except:
                        continue

            return result_frame

        return clip.transform(burn_transform)

    def _glare(self, clip, glare_angle=45.0, glare_width=0.3, intensity=1.5,
               color_tint="white", sweep_speed=1.0, **kwargs):
        """眩光转场效果 - MoviePy 2.x 兼容版"""

        # 定义颜色映射
        color_map = {
            "white": (255, 255, 255),
            "golden": (255, 223, 0),
            "blue": (100, 200, 255),
            "rainbow": None  # 特殊处理
        }

        def glare_transform(get_frame, t):
            """眩光变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算眩光位置（从左到右扫过）
            sweep_progress = (t * sweep_speed) % (clip.duration * 2)  # 循环扫过
            normalized_progress = sweep_progress / clip.duration

            # 眩光中心位置
            glare_center_x = int(width * normalized_progress)

            # 转换角度为弧度
            angle_rad = np.radians(glare_angle)

            # 创建眩光效果
            result_frame = frame.copy()

            # 计算眩光宽度（像素）
            glare_width_px = int(width * glare_width)

            # 为每一行创建眩光
            for y in range(height):
                # 计算这一行的眩光范围
                y_offset = (y - height // 2) * np.tan(angle_rad)
                line_center_x = glare_center_x + int(y_offset)

                # 眩光起始和结束位置
                glare_start = max(0, line_center_x - glare_width_px // 2)
                glare_end = min(width, line_center_x + glare_width_px // 2)

                if glare_start < glare_end:
                    # 计算眩光强度分布（中心最亮，边缘渐弱）
                    for x in range(glare_start, glare_end):
                        distance_from_center = abs(x - line_center_x)
                        max_distance = glare_width_px // 2

                        if max_distance > 0:
                            # 使用高斯分布创建平滑的眩光
                            glare_intensity = intensity * np.exp(
                                -(distance_from_center ** 2) / (2 * (max_distance / 3) ** 2))

                            # 应用颜色
                            if color_tint == "rainbow":
                                # 彩虹效果
                                hue = (distance_from_center / max_distance) * 360
                                r = int(255 * (1 + np.sin(np.radians(hue))) / 2)
                                g = int(255 * (1 + np.sin(np.radians(hue + 120))) / 2)
                                b = int(255 * (1 + np.sin(np.radians(hue + 240))) / 2)
                            else:
                                r, g, b = color_map[color_tint]

                            # 应用眩光到像素
                            # 修复数值溢出：使用更安全的数值计算
                            r_val = min(255, max(0, int(r * glare_intensity)))
                            g_val = min(255, max(0, int(g * glare_intensity)))
                            b_val = min(255, max(0, int(b * glare_intensity)))

                            result_frame[y, x, 0] = np.clip(result_frame[y, x, 0].astype(np.int32) + r_val, 0,
                                                            255).astype(np.uint8)
                            result_frame[y, x, 1] = np.clip(result_frame[y, x, 1].astype(np.int32) + g_val, 0,
                                                            255).astype(np.uint8)
                            result_frame[y, x, 2] = np.clip(result_frame[y, x, 2].astype(np.int32) + b_val, 0,
                                                            255).astype(np.uint8)

            return result_frame

        return clip.transform(glare_transform)

    def _motion_blur(self, clip, blur_direction="horizontal", blur_amount=20.0,
                     motion_curve="ease_out", trail_length=0.5, **kwargs):
        """运动模糊转场效果 - MoviePy 2.x 兼容版"""

        def motion_blur_transform(get_frame, t):
            """运动模糊变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算运动进度
            progress = t / clip.duration

            # 应用运动曲线
            if motion_curve == "ease_in":
                eased_progress = progress ** 2
            elif motion_curve == "ease_out":
                eased_progress = 1 - (1 - progress) ** 2
            elif motion_curve == "ease_in_out":
                if progress < 0.5:
                    eased_progress = 2 * progress ** 2
                else:
                    eased_progress = 1 - 2 * (1 - progress) ** 2
            else:  # linear
                eased_progress = progress

            # 计算当前的模糊强度
            current_blur = blur_amount * eased_progress

            if current_blur < 1:
                return frame

            # 创建运动模糊效果
            result_frame = np.zeros_like(frame, dtype=np.float32)

            # 计算模糊采样数量
            blur_samples = int(current_blur / 2) + 1
            blur_samples = min(blur_samples, 20)  # 限制最大采样数避免性能问题

            for i in range(blur_samples):
                sample_progress = i / max(1, blur_samples - 1) if blur_samples > 1 else 0

                # 计算当前采样的偏移
                if blur_direction == "horizontal":
                    offset_x = int(current_blur * (sample_progress - 0.5) * trail_length)
                    offset_y = 0
                elif blur_direction == "vertical":
                    offset_x = 0
                    offset_y = int(current_blur * (sample_progress - 0.5) * trail_length)
                elif blur_direction == "radial":
                    # 径向模糊（从中心向外）
                    center_x, center_y = width // 2, height // 2
                    offset_x = int(current_blur * (sample_progress - 0.5) * trail_length * 0.7)
                    offset_y = int(current_blur * (sample_progress - 0.5) * trail_length * 0.7)
                else:  # zoom
                    # 缩放模糊
                    scale_factor = 1 + (sample_progress - 0.5) * current_blur * 0.01
                    offset_x = offset_y = 0  # 缩放模糊不使用偏移

                # 创建偏移后的帧
                if blur_direction == "zoom":
                    # 缩放模糊的特殊处理
                    try:
                        # 简单的缩放实现
                        if scale_factor != 1.0:
                            new_width = int(width * scale_factor)
                            new_height = int(height * scale_factor)

                            if new_width > 0 and new_height > 0:
                                # 使用numpy实现简单缩放
                                # 这里使用最近邻插值简化实现
                                scaled_frame = np.zeros_like(frame)

                                if scale_factor > 1:  # 放大
                                    start_x = (new_width - width) // 2
                                    start_y = (new_height - height) // 2
                                    step_x = new_width / width
                                    step_y = new_height / height

                                    for y in range(height):
                                        for x in range(width):
                                            src_y = int(y * step_y) if int(y * step_y) < height else height - 1
                                            src_x = int(x * step_x) if int(x * step_x) < width else width - 1
                                            scaled_frame[y, x] = frame[src_y, src_x]
                                else:  # 缩小
                                    step_x = width / new_width if new_width > 0 else 1
                                    step_y = height / new_height if new_height > 0 else 1

                                    for y in range(min(new_height, height)):
                                        for x in range(min(new_width, width)):
                                            src_y = int(y * step_y)
                                            src_x = int(x * step_x)
                                            if src_y < height and src_x < width:
                                                scaled_frame[y, x] = frame[src_y, src_x]

                                shifted_frame = scaled_frame
                            else:
                                shifted_frame = frame
                        else:
                            shifted_frame = frame
                    except:
                        shifted_frame = frame
                else:
                    # 位移模糊
                    shifted_frame = np.zeros_like(frame)

                    # 计算有效的复制区域
                    src_start_x = max(0, -offset_x)
                    src_end_x = min(width, width - offset_x)
                    src_start_y = max(0, -offset_y)
                    src_end_y = min(height, height - offset_y)

                    dst_start_x = max(0, offset_x)
                    dst_end_x = min(width, width + offset_x)
                    dst_start_y = max(0, offset_y)
                    dst_end_y = min(height, height + offset_y)

                    # 确保源和目标区域大小一致
                    copy_width = min(src_end_x - src_start_x, dst_end_x - dst_start_x)
                    copy_height = min(src_end_y - src_start_y, dst_end_y - dst_start_y)

                    if copy_width > 0 and copy_height > 0:
                        shifted_frame[dst_start_y:dst_start_y + copy_height,
                        dst_start_x:dst_start_x + copy_width] = \
                            frame[src_start_y:src_start_y + copy_height,
                            src_start_x:src_start_x + copy_width]

                # 累加到结果（加权平均）
                weight = 1.0 / blur_samples
                result_frame += shifted_frame.astype(np.float32) * weight

            # 转换回uint8并确保在有效范围内
            result_frame = np.clip(result_frame, 0, 255).astype(np.uint8)
            return result_frame

        return clip.transform(motion_blur_transform)

    def _wipe_up(self, clip, edge_softness=0.1, wipe_speed=1.0, **kwargs):
        """上擦除转场 - MoviePy 2.x 兼容版（修复版）"""

        def wipe_up_transform(get_frame, t):
            """上擦除变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算擦除进度（考虑速度）
            progress = min((t * wipe_speed) / clip.duration, 1.0)
            wipe_position = int(height * (1 - progress))

            # 创建mask
            mask = np.ones((height, width), dtype=np.float32)

            # 从下向上擦除
            if wipe_position < height:  # 添加边界检查
                mask[wipe_position:] = 0

            # 添加边缘软化
            if edge_softness > 0 and wipe_position > 0:
                soft_edge_width = int(height * edge_softness)
                for i in range(soft_edge_width):
                    edge_pos = wipe_position - i - 1  # 修复：减1避免越界，使用edge_pos变量
                    if edge_pos >= 0:  # 添加边界检查
                        alpha = i / soft_edge_width
                        mask[edge_pos] = alpha
                    else:
                        break  # 如果超出边界，停止处理

            # 应用mask
            for c in range(3):
                frame[:, :, c] = (frame[:, :, c] * mask).astype(np.uint8)

            return frame

        return clip.transform(wipe_up_transform)

    def _wipe_down(self, clip, edge_softness=0.1, wipe_speed=1.0, **kwargs):
        """下擦除转场 - MoviePy 2.x 兼容版（修复版）"""

        def wipe_down_transform(get_frame, t):
            """下擦除变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算擦除进度（考虑速度）
            progress = min((t * wipe_speed) / clip.duration, 1.0)
            wipe_position = int(height * progress)

            # 创建mask
            mask = np.ones((height, width), dtype=np.float32)

            # 从上向下擦除
            if wipe_position > 0:  # 添加边界检查
                mask[:wipe_position] = 0

            # 添加边缘软化
            if edge_softness > 0 and wipe_position < height:
                soft_edge_width = int(height * edge_softness)
                for i in range(soft_edge_width):
                    edge_pos = wipe_position + i  # 向下的边缘位置
                    if edge_pos < height:  # 添加边界检查
                        alpha = 1.0 - (i / soft_edge_width)
                        mask[edge_pos] = alpha
                    else:
                        break  # 如果超出边界，停止处理

            # 应用mask
            for c in range(3):
                frame[:, :, c] = (frame[:, :, c] * mask).astype(np.uint8)

            return frame

        return clip.transform(wipe_down_transform)

    def _push_right(self, clip, ease_curve="smooth", push_strength=1.0, **kwargs):
        """右推转场 - MoviePy 2.x 兼容版（修复版）"""

        def push_right_transform(get_frame, t):
            """右推变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算推拉进度
            progress = t / clip.duration

            # 应用缓动曲线
            if ease_curve == "smooth":
                eased_progress = (1 - np.cos(progress * np.pi)) / 2
            elif ease_curve == "bounce":
                if progress < 0.8:
                    eased_progress = progress / 0.8
                else:
                    bounce_factor = (progress - 0.8) / 0.2
                    eased_progress = 1.0 + 0.1 * np.sin(bounce_factor * np.pi * 4) * (1 - bounce_factor)
            else:  # linear
                eased_progress = progress

            # 计算偏移
            offset = int(width * eased_progress * push_strength)

            # 创建推拉效果
            result = np.zeros_like(frame)

            # 向右推出 - 添加边界检查
            if offset < width:  # 确保offset不会等于或超过width
                result[:, offset:] = frame[:, :width - offset]
            # 如果offset >= width，result保持全黑

            return result

        return clip.transform(push_right_transform)

    def _push_up(self, clip, ease_curve="smooth", push_strength=1.0, **kwargs):
        """上推转场 - MoviePy 2.x 兼容版（修复版）"""

        def push_up_transform(get_frame, t):
            """上推变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算推拉进度
            progress = t / clip.duration

            # 应用缓动曲线
            if ease_curve == "smooth":
                eased_progress = (1 - np.cos(progress * np.pi)) / 2
            elif ease_curve == "bounce":
                if progress < 0.8:
                    eased_progress = progress / 0.8
                else:
                    bounce_factor = (progress - 0.8) / 0.2
                    eased_progress = 1.0 + 0.1 * np.sin(bounce_factor * np.pi * 4) * (1 - bounce_factor)
            else:  # linear
                eased_progress = progress

            # 计算偏移
            offset = int(height * eased_progress * push_strength)

            # 创建推拉效果
            result = np.zeros_like(frame)

            # 向上推出 - 修复边界检查和offset=0的情况
            if offset > 0 and offset <= height:  # 确保offset > 0 且不超过height
                result[:height - offset, :] = frame[offset:, :]
            elif offset == 0:  # 当offset为0时，直接返回原始帧
                result[:, :] = frame[:, :]
            # 如果offset > height，result保持全黑（已被np.zeros_like初始化）

            return result

        return clip.transform(push_up_transform)

    def _push_down(self, clip, ease_curve="smooth", push_strength=1.0, **kwargs):
        """下推转场 - MoviePy 2.x 兼容版（修复版）"""

        def push_down_transform(get_frame, t):
            """下推变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算推拉进度
            progress = t / clip.duration

            # 应用缓动曲线
            if ease_curve == "smooth":
                eased_progress = (1 - np.cos(progress * np.pi)) / 2
            elif ease_curve == "bounce":
                if progress < 0.8:
                    eased_progress = progress / 0.8
                else:
                    bounce_factor = (progress - 0.8) / 0.2
                    eased_progress = 1.0 + 0.1 * np.sin(bounce_factor * np.pi * 4) * (1 - bounce_factor)
            else:  # linear
                eased_progress = progress

            # 计算偏移
            offset = int(height * eased_progress * push_strength)

            # 创建推拉效果
            result = np.zeros_like(frame)

            # 向下推出 - 添加边界检查
            if offset < height:  # 确保offset不会等于或超过height
                result[offset:, :] = frame[:height - offset, :]
            # 如果offset >= height，result保持全黑

            return result

        return clip.transform(push_down_transform)

    def _liquid_drop(self, clip, drop_count=8, viscosity=0.7, drop_color="transparent",
                     surface_tension=0.5, **kwargs):
        """液体滴落转场 - MoviePy 2.x 兼容版"""

        def liquid_drop_transform(get_frame, t):
            """液体滴落变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算滴落进度
            progress = t / clip.duration

            # 创建液滴效果
            result_frame = frame.copy()

            # 定义液滴颜色
            drop_colors = {
                "transparent": None,
                "black": (0, 0, 0),
                "white": (255, 255, 255),
                "blue": (0, 100, 255),
                "silver": (192, 192, 192)
            }

            # 生成液滴
            for drop_id in range(drop_count):
                # 每个液滴的起始位置和参数
                drop_x = int(width * (drop_id + 0.5) / drop_count)
                drop_start_time = (drop_id / drop_count) * 0.3  # 错开开始时间

                if progress > drop_start_time:
                    # 计算液滴当前位置
                    drop_progress = (progress - drop_start_time) / (1 - drop_start_time)
                    drop_progress = min(drop_progress, 1.0)

                    # 考虑粘稠度影响下降速度
                    adjusted_progress = drop_progress ** (1.0 / viscosity)

                    # 液滴的垂直位置
                    drop_y = int(height * adjusted_progress)

                    # 计算液滴大小（受表面张力影响）
                    base_size = int(width * 0.02)  # 基础大小
                    drop_size = int(base_size * (1 + surface_tension))

                    # 创建液滴形状（椭圆形，底部更圆）
                    for dy in range(-drop_size, drop_size * 2):
                        for dx in range(-drop_size, drop_size):
                            x = drop_x + dx
                            y = drop_y + dy

                            if 0 <= x < width and 0 <= y < height:
                                # 计算到液滴中心的距离
                                ellipse_factor = 1.5 if dy > 0 else 1.0  # 底部更长
                                distance = np.sqrt((dx / drop_size) ** 2 + (dy / (drop_size * ellipse_factor)) ** 2)

                                if distance <= 1.0:
                                    # 液滴内部
                                    if drop_color == "transparent":
                                        # 透明效果：创建扭曲
                                        distortion = int(distance * 3)
                                        src_x = max(0, min(width - 1, x + distortion))
                                        src_y = max(0, min(height - 1, y - distortion))
                                        result_frame[y, x] = frame[src_y, src_x]
                                    else:
                                        # 有色液滴
                                        color = drop_colors[drop_color]
                                        alpha = 0.7 * (1 - distance)  # 边缘更透明

                                        result_frame[y, x] = (
                                                result_frame[y, x] * (1 - alpha) +
                                                np.array(color) * alpha
                                        ).astype(np.uint8)

                    # 添加液滴轨迹
                    trail_length = int(drop_size * viscosity)
                    for trail_y in range(max(0, drop_y - trail_length), drop_y):
                        trail_x = drop_x + np.random.randint(-2, 3)  # 轻微摆动

                        if 0 <= trail_x < width and 0 <= trail_y < height:
                            trail_alpha = 0.3 * (1 - (drop_y - trail_y) / trail_length)

                            if drop_color != "transparent":
                                color = drop_colors[drop_color]
                                result_frame[trail_y, trail_x] = (
                                        result_frame[trail_y, trail_x] * (1 - trail_alpha) +
                                        np.array(color) * trail_alpha
                                ).astype(np.uint8)

            return result_frame

        return clip.transform(liquid_drop_transform)

    def _horizontal_banding(self, clip, band_count=20, scan_speed=1.5,
                            flicker_intensity=0.3, retro_color=True, **kwargs):
        """水平条带转场 - MoviePy 2.x 兼容版"""

        def horizontal_banding_transform(get_frame, t):
            """水平条带变换函数"""
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 计算扫描进度
            progress = min((t * scan_speed) / clip.duration, 1.0)

            # 创建条带效果
            result_frame = frame.copy()
            band_height = height // band_count

            for band_id in range(band_count):
                band_start = band_id * band_height
                band_end = min((band_id + 1) * band_height, height)

                # 每个条带的延迟扫描效果
                band_delay = (band_id / band_count) * 0.3
                band_progress = max(0, progress - band_delay) / (1 - band_delay) if band_delay < 1 else 0
                band_progress = min(band_progress, 1.0)

                if band_progress > 0:
                    # 扫描线位置
                    scan_position = int(width * band_progress)

                    # 在扫描线后的区域应用效果
                    if scan_position < width:
                        # 创建条带效果
                        band_region = result_frame[band_start:band_end, scan_position:]

                        # 闪烁效果
                        if flicker_intensity > 0:
                            flicker = 1.0 + flicker_intensity * np.sin(t * 20 + band_id * 0.5)
                            band_region = np.clip(band_region * flicker, 0, 255)

                        # 复古色彩效果
                        if retro_color:
                            # 增强绿色通道，减少其他通道（模拟老式监视器）
                            band_region[:, :, 0] = band_region[:, :, 0] * 0.6  # 减少红色
                            band_region[:, :, 1] = np.clip(band_region[:, :, 1] * 1.3, 0, 255)  # 增强绿色
                            band_region[:, :, 2] = band_region[:, :, 2] * 0.7  # 减少蓝色

                        result_frame[band_start:band_end, scan_position:] = band_region.astype(np.uint8)

                    # 扫描线本身
                    if scan_position > 0:
                        scan_line_width = 2
                        scan_start = max(0, scan_position - scan_line_width)
                        scan_end = min(width, scan_position + scan_line_width)

                        # 亮白色扫描线
                        result_frame[band_start:band_end, scan_start:scan_end] = [255, 255, 255]

            return result_frame

        return clip.transform(horizontal_banding_transform)