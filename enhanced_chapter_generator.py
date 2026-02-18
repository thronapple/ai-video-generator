#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
增强版章节过渡生成器模块
支持多种动画模板、自定义样式、3D效果等
"""

import os
import json
import numpy as np
import traceback
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
from moviepy import ImageClip, TextClip, CompositeVideoClip, ColorClip
from moviepy import vfx
import math
import random
from logger_config import get_logger

logger = get_logger(__name__)


@dataclass
class ChapterStyle:
    """章节样式配置"""
    name: str
    background_type: str  # 'gradient', 'particle', 'geometric', 'texture', 'video'
    color_scheme: List[str]
    font_family: str
    title_font_size: int
    number_font_size: int
    animation_type: str  # 'fade', 'slide', 'zoom', 'rotate', 'glitch', 'typewriter'
    decoration_elements: List[str]
    duration: float
    transition_in: str
    transition_out: str


class AnimationEffects:
    """动画效果库"""

    @staticmethod
    def create_typewriter_effect(text_clip, duration=2.0):
        """打字机效果"""

        def make_frame(t):
            progress = min(t / duration, 1.0)
            # 计算应该显示的字符数
            text = text_clip.txt
            chars_to_show = int(len(text) * progress)
            if chars_to_show == 0:
                return np.zeros((text_clip.h, text_clip.w, 3), dtype=np.uint8)

            # 创建部分文本的剪辑
            partial_text = text[:chars_to_show]
            partial_clip = TextClip(
                partial_text,
                font=text_clip.font,
                fontsize=text_clip.fontsize,
                color=text_clip.color,
                stroke_color=text_clip.stroke_color,
                stroke_width=text_clip.stroke_width
            )

            return partial_clip.get_frame(0)

        return text_clip.fl(make_frame, apply_to=['mask'])

    @staticmethod
    def create_glitch_effect(clip, intensity=0.5):
        """故障效果"""

        def glitch_frame(get_frame, t):
            frame = get_frame(t)

            # 随机故障触发
            if random.random() < intensity * 0.1:
                # RGB通道分离
                shift = int(intensity * 10)
                if shift > 0:
                    # 红色通道右移
                    if shift < frame.shape[1]:
                        frame[:-shift, :, 0] = frame[shift:, :, 0]
                    # 蓝色通道左移
                    if shift < frame.shape[1]:
                        frame[shift:, :, 2] = frame[:-shift, :, 2]

                # 添加扫描线
                for i in range(0, frame.shape[0], 4):
                    frame[i, :] = frame[i, :] * 0.8

            return frame

        return clip.fl(glitch_frame)

    @staticmethod
    def create_particle_effect(size, duration, particle_count=50):
        """粒子效果背景"""

        def make_frame(t):
            progress = t / duration
            canvas = np.zeros((size[1], size[0], 3), dtype=np.uint8)

            # 创建粒子
            for i in range(particle_count):
                # 粒子位置（基于时间和索引）
                x = int((size[0] * (i / particle_count) + progress * size[0] * 0.5) % size[0])
                y = int((size[1] * ((i * 7) % 17) / 17 + np.sin(progress * 6.28 + i) * 50) % size[1])

                # 粒子大小和透明度
                particle_size = max(1, int(3 * np.sin(progress * 3.14 + i)))
                alpha = 0.3 + 0.4 * np.sin(progress * 6.28 + i * 2)

                # 绘制粒子
                if 0 <= x < size[0] and 0 <= y < size[1]:
                    for dy in range(-particle_size, particle_size + 1):
                        for dx in range(-particle_size, particle_size + 1):
                            px, py = x + dx, y + dy
                            if 0 <= px < size[0] and 0 <= py < size[1]:
                                canvas[py, px] = [int(255 * alpha), int(200 * alpha), int(100 * alpha)]

            return canvas

        return make_frame

    @staticmethod
    def create_wave_effect(clip, amplitude=20, frequency=2):
        """波浪效果"""

        def wave_transform(get_frame, t):
            frame = get_frame(t)
            height, width = frame.shape[:2]

            # 创建波浪位移
            result = np.zeros_like(frame)
            for y in range(height):
                offset = int(amplitude * np.sin(2 * np.pi * frequency * t + y * 0.1))
                for x in range(width):
                    src_x = (x + offset) % width
                    result[y, x] = frame[y, src_x]

            return result

        return clip.fl(wave_transform)


class BackgroundGenerator:
    """背景生成器"""

    def __init__(self, width=1920, height=1080):
        self.width = width
        self.height = height

    def create_gradient_background(self, colors, direction='vertical'):
        """创建渐变背景"""
        img = Image.new('RGB', (self.width, self.height))
        draw = ImageDraw.Draw(img)

        if direction == 'vertical':
            for y in range(self.height):
                progress = y / self.height
                color = self._interpolate_colors(colors, progress)
                draw.line([(0, y), (self.width, y)], fill=color)
        elif direction == 'horizontal':
            for x in range(self.width):
                progress = x / self.width
                color = self._interpolate_colors(colors, progress)
                draw.line([(x, 0), (x, self.height)], fill=color)
        elif direction == 'radial':
            center_x, center_y = self.width // 2, self.height // 2
            max_distance = math.sqrt(center_x ** 2 + center_y ** 2)

            for y in range(self.height):
                for x in range(self.width):
                    distance = math.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
                    progress = distance / max_distance
                    color = self._interpolate_colors(colors, progress)
                    draw.point((x, y), fill=color)

        return img

    def create_geometric_background(self, style='triangles', colors=None):
        """创建几何图形背景"""
        if colors is None:
            colors = ['#1a1a2e', '#16213e', '#0f3460']

        img = Image.new('RGB', (self.width, self.height), color=colors[0])
        draw = ImageDraw.Draw(img)

        if style == 'triangles':
            for _ in range(20):
                # 随机三角形
                points = [
                    (random.randint(0, self.width), random.randint(0, self.height)),
                    (random.randint(0, self.width), random.randint(0, self.height)),
                    (random.randint(0, self.width), random.randint(0, self.height))
                ]
                color = random.choice(colors[1:])
                draw.polygon(points, fill=color, outline=None)

        elif style == 'circles':
            for _ in range(15):
                # 随机圆形
                x = random.randint(0, self.width)
                y = random.randint(0, self.height)
                radius = random.randint(50, 200)
                color = random.choice(colors[1:])
                draw.ellipse([x - radius, y - radius, x + radius, y + radius],
                             fill=color, outline=None)

        elif style == 'hexagons':
            hex_size = 100
            for row in range(-2, self.height // hex_size + 2):
                for col in range(-2, self.width // hex_size + 2):
                    x = col * hex_size * 1.5
                    y = row * hex_size * math.sqrt(3) / 2
                    if row % 2:
                        x += hex_size * 0.75

                    points = self._hexagon_points(x, y, hex_size)
                    color = random.choice(colors)
                    draw.polygon(points, fill=color, outline=colors[-1])

        return img

    def create_particle_background(self, particle_count=100, colors=None):
        """创建粒子背景"""
        if colors is None:
            colors = ['#000011', '#001122', '#002244']

        img = Image.new('RGB', (self.width, self.height), color=colors[0])
        draw = ImageDraw.Draw(img)

        for _ in range(particle_count):
            x = random.randint(0, self.width)
            y = random.randint(0, self.height)
            size = random.randint(2, 8)
            color = random.choice(colors[1:])

            # 绘制圆形粒子
            draw.ellipse([x - size, y - size, x + size, y + size], fill=color)

            # 添加光晕效果
            glow_size = size * 2
            glow_color = tuple(int(c * 0.3) for c in self._hex_to_rgb(color))
            draw.ellipse([x - glow_size, y - glow_size, x + glow_size, y + glow_size],
                         fill=glow_color)

        return img

    def create_tech_background(self, colors=None):
        """创建科技风格背景"""
        if colors is None:
            colors = ['#0a0a0a', '#1a1a2e', '#16213e', '#0f3460']

        img = Image.new('RGB', (self.width, self.height), color=colors[0])
        draw = ImageDraw.Draw(img)

        # 网格线
        grid_size = 50
        for x in range(0, self.width, grid_size):
            draw.line([(x, 0), (x, self.height)], fill=colors[1], width=1)
        for y in range(0, self.height, grid_size):
            draw.line([(0, y), (self.width, y)], fill=colors[1], width=1)

        # 科技线条
        for _ in range(10):
            start_x = random.randint(0, self.width)
            start_y = random.randint(0, self.height)
            end_x = start_x + random.randint(-200, 200)
            end_y = start_y + random.randint(-200, 200)

            draw.line([(start_x, start_y), (end_x, end_y)],
                      fill=colors[2], width=random.randint(2, 4))

        # 发光节点
        for _ in range(20):
            x = random.randint(50, self.width - 50)
            y = random.randint(50, self.height - 50)
            size = random.randint(5, 15)

            # 核心
            draw.ellipse([x - size, y - size, x + size, y + size], fill=colors[3])
            # 外围光晕
            for i in range(3):
                glow_size = size + i * 5
                alpha = 0.3 - i * 0.1
                glow_color = tuple(int(c * alpha) for c in self._hex_to_rgb(colors[3]))
                draw.ellipse([x - glow_size, y - glow_size, x + glow_size, y + glow_size],
                             fill=glow_color)

        return img

    def _interpolate_colors(self, colors, progress):
        """颜色插值"""
        if len(colors) < 2:
            return self._hex_to_rgb(colors[0])

        # 确定在哪两个颜色之间插值
        segment = progress * (len(colors) - 1)
        index = int(segment)
        local_progress = segment - index

        if index >= len(colors) - 1:
            return self._hex_to_rgb(colors[-1])

        color1 = self._hex_to_rgb(colors[index])
        color2 = self._hex_to_rgb(colors[index + 1])

        # 线性插值
        r = int(color1[0] + (color2[0] - color1[0]) * local_progress)
        g = int(color1[1] + (color2[1] - color1[1]) * local_progress)
        b = int(color1[2] + (color2[2] - color1[2]) * local_progress)

        return (r, g, b)

    def _hex_to_rgb(self, hex_color):
        """十六进制颜色转RGB"""
        hex_color = hex_color.lstrip('#')
        return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))

    def _hexagon_points(self, center_x, center_y, size):
        """计算六边形顶点"""
        points = []
        for i in range(6):
            angle = i * math.pi / 3
            x = center_x + size * math.cos(angle)
            y = center_y + size * math.sin(angle)
            points.append((x, y))
        return points


class EnhancedChapterGenerator:
    """增强版章节过渡生成器"""

    def __init__(self, config=None):
        self.config = config or {}
        self.video_width = self.config.get("video_width", 1920)
        self.video_height = self.config.get("video_height", 1080)

        # 初始化组件
        self.bg_generator = BackgroundGenerator(self.video_width, self.video_height)
        self.animation_effects = AnimationEffects()

        # 加载章节样式
        self.styles = self._load_chapter_styles()

        # 字体缓存
        self.font_cache = {}

    def _load_chapter_styles(self):
        """加载章节样式配置"""
        default_styles = {
            'modern': ChapterStyle(
                name='modern',
                background_type='gradient',
                color_scheme=['#1a1a2e', '#16213e', '#0f3460'],
                font_family='Arial',
                title_font_size=60,
                number_font_size=80,
                animation_type='slide',
                decoration_elements=['particles'],
                duration=3.0,
                transition_in='fade',
                transition_out='fade'
            ),
            'gaming': ChapterStyle(
                name='gaming',
                background_type='tech',
                color_scheme=['#000000', '#00ffff', '#ff00ff', '#ffff00'],
                font_family='Impact',
                title_font_size=70,
                number_font_size=100,
                animation_type='glitch',
                decoration_elements=['particles', 'glow'],
                duration=2.5,
                transition_in='zoom',
                transition_out='glitch'
            ),
            'cinematic': ChapterStyle(
                name='cinematic',
                background_type='gradient',
                color_scheme=['#1a1a1a', '#2d2d2d', '#404040'],
                font_family='Times New Roman',
                title_font_size=55,
                number_font_size=90,
                animation_type='fade',
                decoration_elements=['lines'],
                duration=4.0,
                transition_in='fade',
                transition_out='fade'
            ),
            'tech': ChapterStyle(
                name='tech',
                background_type='tech',
                color_scheme=['#0a0a0a', '#1a1a2e', '#16213e', '#0f3460'],
                font_family='Arial',
                title_font_size=50,
                number_font_size=75,
                animation_type='typewriter',
                decoration_elements=['grid', 'nodes'],
                duration=3.5,
                transition_in='slide',
                transition_out='slide'
            ),
            'elegant': ChapterStyle(
                name='elegant',
                background_type='gradient',
                color_scheme=['#2c1810', '#3d2914', '#8b4513', '#deb887'],
                font_family='Times New Roman',
                title_font_size=50,
                number_font_size=70,
                animation_type='fade',
                decoration_elements=['ornaments'],
                duration=4.5,
                transition_in='fade',
                transition_out='fade'
            ),
            'minimalist': ChapterStyle(
                name='minimalist',
                background_type='solid',
                color_scheme=['#ffffff', '#f0f0f0', '#333333'],
                font_family='Arial',
                title_font_size=45,
                number_font_size=60,
                animation_type='typewriter',
                decoration_elements=[],
                duration=3.0,
                transition_in='fade',
                transition_out='fade'
            ),
            'retro': ChapterStyle(
                name='retro',
                background_type='geometric',
                color_scheme=['#2a0845', '#7209b7', '#f72585', '#ffd60a'],
                font_family='Impact',
                title_font_size=65,
                number_font_size=95,
                animation_type='wave',
                decoration_elements=['triangles', 'glow'],
                duration=3.0,
                transition_in='zoom',
                transition_out='spin'
            ),
            'nature': ChapterStyle(
                name='nature',
                background_type='gradient',
                color_scheme=['#1b4332', '#2d5016', '#52b788', '#95d5b2'],
                font_family='Arial',
                title_font_size=55,
                number_font_size=75,
                animation_type='fade',
                decoration_elements=['organic'],
                duration=4.0,
                transition_in='fade',
                transition_out='fade'
            )
        }

        # 尝试从配置文件加载自定义样式
        styles_file = self.config.get('chapter_styles_file', 'chapter_styles.json')
        if os.path.exists(styles_file):
            try:
                with open(styles_file, 'r', encoding='utf-8') as f:
                    custom_styles = json.load(f)
                    # 合并自定义样式
                    for name, style_data in custom_styles.items():
                        default_styles[name] = ChapterStyle(**style_data)
            except Exception as e:
                logger.warning(f"[章节样式] 加载自定义样式失败: {e}")

        return default_styles

    def create_chapter_transition(self, chapter_num: int, title: str,
                                  subtitle: str = None, style: str = 'modern') -> CompositeVideoClip:
        """创建章节过渡动画"""
        try:
            logger.debug(f"[章节过渡] 开始创建章节 {chapter_num}: {title[:20]}... (样式: {style})")

            # 获取样式配置
            style_config = self.styles.get(style, self.styles['modern'])

            # 创建背景
            background_clip = self._create_background_clip(style_config)

            # 创建文字元素
            text_clips = self._create_text_elements(
                chapter_num, title, subtitle, style_config
            )

            # 创建装饰元素
            decoration_clips = self._create_decoration_elements(style_config)

            # 组合所有元素
            all_clips = [background_clip] + decoration_clips + text_clips

            # 创建复合视频
            final_clip = CompositeVideoClip(
                all_clips,
                size=(self.video_width, self.video_height)
            ).with_duration(style_config.duration)

            # 应用入场和出场动画
            final_clip = self._apply_transitions(final_clip, style_config)

            logger.info(f"[章节过渡] 章节 {chapter_num} 动画创建成功 (时长: {style_config.duration}s)")
            return final_clip

        except Exception as e:
            logger.error(f"[章节过渡] 章节 {chapter_num} 动画创建失败: {e}")
            traceback.print_exc()
            return self._create_fallback_transition(chapter_num, title)

    def _create_background_clip(self, style_config: ChapterStyle) -> ImageClip:
        """创建背景剪辑"""
        if style_config.background_type == 'gradient':
            bg_img = self.bg_generator.create_gradient_background(
                style_config.color_scheme, 'radial'
            )
        elif style_config.background_type == 'tech':
            bg_img = self.bg_generator.create_tech_background(style_config.color_scheme)
        elif style_config.background_type == 'geometric':
            bg_img = self.bg_generator.create_geometric_background(
                'triangles', style_config.color_scheme
            )
        elif style_config.background_type == 'particle':
            bg_img = self.bg_generator.create_particle_background(
                100, style_config.color_scheme
            )
        else:  # solid
            bg_img = Image.new('RGB', (self.video_width, self.video_height),
                               color=style_config.color_scheme[0])

        # 转换为视频剪辑
        bg_clip = ImageClip(np.array(bg_img)).with_duration(style_config.duration)

        # 添加动态效果（如果需要）
        if 'particle' in style_config.decoration_elements:
            # 为粒子背景添加动画
            particle_func = self.animation_effects.create_particle_effect(
                (self.video_width, self.video_height),
                style_config.duration
            )
            particle_clip = ImageClip(particle_func, duration=style_config.duration)
            bg_clip = CompositeVideoClip([bg_clip, particle_clip.with_opacity(0.3)])

        return bg_clip

    def _create_text_elements(self, chapter_num: int, title: str, subtitle: str,
                              style_config: ChapterStyle) -> List[TextClip]:
        """创建文字元素"""
        text_clips = []

        # 章节号
        number_text = f"第 {chapter_num} 章"
        number_clip = TextClip(
            number_text,
            fontsize=style_config.number_font_size,
            color=style_config.color_scheme[-1],  # 使用最亮的颜色
            font=style_config.font_family,
            stroke_color=style_config.color_scheme[0],  # 使用最暗的颜色作为描边
            stroke_width=3
        ).with_position(('center', self.video_height * 0.3)).with_duration(style_config.duration)

        # 标题
        title_clip = TextClip(
            title,
            fontsize=style_config.title_font_size,
            color=style_config.color_scheme[-2] if len(style_config.color_scheme) > 1 else style_config.color_scheme[
                -1],
            font=style_config.font_family,
            stroke_color=style_config.color_scheme[0],
            stroke_width=2
        ).with_position(('center', self.video_height * 0.55)).with_duration(style_config.duration)

        # 副标题（如果有）
        if subtitle:
            subtitle_clip = TextClip(
                subtitle,
                fontsize=style_config.title_font_size - 15,
                color=style_config.color_scheme[-2] if len(style_config.color_scheme) > 2 else
                style_config.color_scheme[-1],
                font=style_config.font_family,
                stroke_color=style_config.color_scheme[0],
                stroke_width=1
            ).with_position(('center', self.video_height * 0.7)).with_duration(style_config.duration)
            text_clips.append(subtitle_clip)

        # 应用文字动画
        if style_config.animation_type == 'typewriter':
            number_clip = self.animation_effects.create_typewriter_effect(number_clip, 1.0)
            title_clip = self.animation_effects.create_typewriter_effect(title_clip, 1.5)
        elif style_config.animation_type == 'glitch':
            number_clip = self.animation_effects.create_glitch_effect(number_clip, 0.3)
            title_clip = self.animation_effects.create_glitch_effect(title_clip, 0.2)
        elif style_config.animation_type == 'wave':
            number_clip = self.animation_effects.create_wave_effect(number_clip, 10, 1)
            title_clip = self.animation_effects.create_wave_effect(title_clip, 8, 1.2)
        elif style_config.animation_type == 'slide':
            # 滑入效果
            number_clip = number_clip.with_effects([vfx.SlideIn(1.0, 'left')])
            title_clip = title_clip.with_effects([vfx.SlideIn(1.2, 'right')])
        elif style_config.animation_type == 'zoom':
            # 缩放效果
            number_clip = number_clip.with_effects([vfx.Resize(lambda t: 0.5 + 0.5 * min(t, 1.0))])
            title_clip = title_clip.with_effects([vfx.Resize(lambda t: 0.3 + 0.7 * min(t - 0.3, 1.0))])
        else:  # fade
            number_clip = number_clip.with_effects([vfx.FadeIn(0.8)])
            title_clip = title_clip.with_effects([vfx.FadeIn(1.0)])

        text_clips.extend([number_clip, title_clip])
        return text_clips

    def _create_decoration_elements(self, style_config: ChapterStyle) -> List[ImageClip]:
        """创建装饰元素"""
        decoration_clips = []

        for element in style_config.decoration_elements:
            if element == 'lines':
                # 装饰线条
                line_clip = self._create_decorative_lines(style_config)
                decoration_clips.append(line_clip)
            elif element == 'glow':
                # 发光效果
                glow_clip = self._create_glow_effect(style_config)
                decoration_clips.append(glow_clip)
            elif element == 'ornaments':
                # 装饰花纹
                ornament_clip = self._create_ornaments(style_config)
                decoration_clips.append(ornament_clip)
            elif element == 'grid':
                # 网格效果
                grid_clip = self._create_grid_effect(style_config)
                decoration_clips.append(grid_clip)
            elif element == 'nodes':
                # 节点效果
                nodes_clip = self._create_nodes_effect(style_config)
                decoration_clips.append(nodes_clip)
            elif element == 'triangles':
                # 三角形装饰
                triangles_clip = self._create_triangles_effect(style_config)
                decoration_clips.append(triangles_clip)

        return decoration_clips

    def _create_decorative_lines(self, style_config: ChapterStyle) -> ImageClip:
        """创建装饰线条"""
        img = Image.new('RGBA', (self.video_width, self.video_height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        # 水平装饰线
        line_color = style_config.color_scheme[-1]
        y1 = self.video_height * 0.45
        y2 = self.video_height * 0.75

        # 上线
        draw.rectangle([self.video_width * 0.3, y1 - 2, self.video_width * 0.7, y1 + 2],
                       fill=line_color)
        # 下线
        draw.rectangle([self.video_width * 0.3, y2 - 2, self.video_width * 0.7, y2 + 2],
                       fill=line_color)

        return ImageClip(np.array(img)).with_duration(style_config.duration).with_opacity(0.8)

    def _create_glow_effect(self, style_config: ChapterStyle) -> ImageClip:
        """创建发光效果"""

        def make_glow_frame(t):
            img = Image.new('RGBA', (self.video_width, self.video_height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)

            # 脉冲发光
            pulse = 0.5 + 0.5 * np.sin(t * 3.14)
            alpha = int(100 * pulse)

            # 中心发光点
            center_x, center_y = self.video_width // 2, self.video_height // 2
            glow_radius = int(200 * pulse)

            glow_color = self.bg_generator._hex_to_rgb(style_config.color_scheme[-1])
            glow_color_alpha = (*glow_color, alpha)

            draw.ellipse([center_x - glow_radius, center_y - glow_radius,
                          center_x + glow_radius, center_y + glow_radius],
                         fill=glow_color_alpha)

            return np.array(img)

        return ImageClip(make_glow_frame, duration=style_config.duration).with_opacity(0.3)

    def _create_ornaments(self, style_config: ChapterStyle) -> ImageClip:
        """创建装饰花纹"""
        img = Image.new('RGBA', (self.video_width, self.video_height), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        # 简单的装饰花纹
        color = style_config.color_scheme[-1]

        # 角落装饰
        for corner in [(0.1, 0.1), (0.9, 0.1), (0.1, 0.9), (0.9, 0.9)]:
            x = int(self.video_width * corner[0])
            y = int(self.video_height * corner[1])

            # 绘制小方形
            size = 20
            draw.rectangle([x - size, y - size, x + size, y + size], outline=color, width=3)

        return ImageClip(np.array(img)).with_duration(style_config.duration).with_opacity(0.6)

    def _create_grid_effect(self, style_config: ChapterStyle) -> ImageClip:
        """创建网格效果"""

        def make_grid_frame(t):
            img = Image.new('RGBA', (self.video_width, self.video_height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)

            # 动态网格
            grid_size = 50
            offset = int(t * 20) % grid_size
            alpha = int(30 + 20 * np.sin(t * 2))

            color = self.bg_generator._hex_to_rgb(style_config.color_scheme[1])
            grid_color = (*color, alpha)

            # 垂直线
            for x in range(-offset, self.video_width + grid_size, grid_size):
                draw.line([(x, 0), (x, self.video_height)], fill=grid_color, width=1)

            # 水平线
            for y in range(-offset, self.video_height + grid_size, grid_size):
                draw.line([(0, y), (self.video_width, y)], fill=grid_color, width=1)

            return np.array(img)

        return ImageClip(make_grid_frame, duration=style_config.duration).with_opacity(0.4)

    def _create_nodes_effect(self, style_config: ChapterStyle) -> ImageClip:
        """创建节点效果"""

        def make_nodes_frame(t):
            img = Image.new('RGBA', (self.video_width, self.video_height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)

            # 动态节点
            node_positions = [
                (0.2, 0.3), (0.8, 0.3), (0.2, 0.7), (0.8, 0.7), (0.5, 0.5)
            ]

            pulse = 0.5 + 0.5 * np.sin(t * 4)

            for i, (nx, ny) in enumerate(node_positions):
                x = int(self.video_width * nx)
                y = int(self.video_height * ny)

                # 节点大小随时间变化
                size = int(8 + 12 * np.sin(t * 3 + i))
                alpha = int(150 * pulse)

                color = self.bg_generator._hex_to_rgb(style_config.color_scheme[-1])
                node_color = (*color, alpha)

                draw.ellipse([x - size, y - size, x + size, y + size], fill=node_color)

                # 连接线
                if i < len(node_positions) - 1:
                    next_pos = node_positions[i + 1]
                    next_x = int(self.video_width * next_pos[0])
                    next_y = int(self.video_height * next_pos[1])

                    line_alpha = int(80 * pulse)
                    line_color = (*color, line_alpha)
                    draw.line([(x, y), (next_x, next_y)], fill=line_color, width=2)

            return np.array(img)

        return ImageClip(make_nodes_frame, duration=style_config.duration).with_opacity(0.7)

    def _create_triangles_effect(self, style_config: ChapterStyle) -> ImageClip:
        """创建三角形效果"""

        def make_triangles_frame(t):
            img = Image.new('RGBA', (self.video_width, self.video_height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(img)

            # 动态三角形
            rotation = t * 30  # 旋转角度

            for i in range(5):
                # 三角形位置
                angle = i * 72 + rotation  # 五个三角形均匀分布
                radius = 150

                center_x = self.video_width // 2 + int(radius * np.cos(np.radians(angle)))
                center_y = self.video_height // 2 + int(radius * np.sin(np.radians(angle)))

                # 三角形大小
                size = 30 + 20 * np.sin(t * 2 + i)

                # 三角形顶点
                points = []
                for j in range(3):
                    vertex_angle = angle + j * 120
                    px = center_x + int(size * np.cos(np.radians(vertex_angle)))
                    py = center_y + int(size * np.sin(np.radians(vertex_angle)))
                    points.append((px, py))

                # 颜色
                color_index = i % len(style_config.color_scheme)
                color = self.bg_generator._hex_to_rgb(style_config.color_scheme[color_index])
                alpha = int(100 + 100 * np.sin(t + i))
                triangle_color = (*color, alpha)

                draw.polygon(points, fill=triangle_color)

            return np.array(img)

        return ImageClip(make_triangles_frame, duration=style_config.duration).with_opacity(0.5)

    def _apply_transitions(self, clip: CompositeVideoClip, style_config: ChapterStyle) -> CompositeVideoClip:
        """应用转场效果"""
        effects = []

        # 入场效果
        if style_config.transition_in == 'fade':
            effects.append(vfx.FadeIn(0.5))
        elif style_config.transition_in == 'zoom':
            effects.append(vfx.Resize(lambda t: 0.1 + 0.9 * min(t * 2, 1.0)))
        elif style_config.transition_in == 'slide':
            # 使用位置变换实现滑入
            def slide_in_pos(t):
                progress = min(t * 2, 1.0)
                x_offset = self.video_width * (1 - progress)
                return (x_offset, 'center')

            clip = clip.with_position(slide_in_pos)

        # 出场效果
        if style_config.transition_out == 'fade':
            effects.append(vfx.FadeOut(0.5))
        elif style_config.transition_out == 'zoom':
            def zoom_out_resize(t):
                remaining = style_config.duration - t
                if remaining <= 0.5:
                    return 0.1 + 0.9 * (remaining / 0.5)
                return 1.0

            effects.append(vfx.Resize(zoom_out_resize))
        elif style_config.transition_out == 'glitch':
            clip = self.animation_effects.create_glitch_effect(clip, 0.4)
        elif style_config.transition_out == 'spin':
            def spin_rotate(t):
                remaining = style_config.duration - t
                if remaining <= 1.0:
                    return 360 * (1.0 - remaining)
                return 0

            effects.append(vfx.Rotate(spin_rotate))

        # 应用所有效果
        if effects:
            clip = clip.with_effects(effects)

        return clip

    def _create_fallback_transition(self, chapter_num: int, title: str) -> CompositeVideoClip:
        """创建后备的简单过渡动画"""
        try:
            # 简单的黑色背景
            bg = ColorClip(size=(self.video_width, self.video_height),
                           color=(20, 20, 20), duration=3.0)

            # 简单的白色文字
            number_clip = TextClip(
                f"第 {chapter_num} 章",
                fontsize=60,
                color='white',
                font='Arial'
            ).with_position(('center', self.video_height * 0.3)).with_duration(3.0)

            title_clip = TextClip(
                title,
                fontsize=40,
                color='white',
                font='Arial'
            ).with_position(('center', self.video_height * 0.6)).with_duration(3.0)

            # 简单的淡入淡出
            number_clip = number_clip.with_effects([vfx.FadeIn(0.5), vfx.FadeOut(0.5)])
            title_clip = title_clip.with_effects([vfx.FadeIn(0.8), vfx.FadeOut(0.5)])

            return CompositeVideoClip([bg, number_clip, title_clip])

        except Exception as e:
            logger.error(f"[章节过渡] 后备动画创建失败: {e}")
            # 最简单的颜色块
            return ColorClip(size=(self.video_width, self.video_height),
                             color=(50, 50, 50), duration=3.0)

    def create_custom_transition(self, config: Dict[str, Any]) -> CompositeVideoClip:
        """创建自定义过渡动画"""
        try:
            chapter_num = config.get('chapter_num', 1)
            title = config.get('title', '章节标题')
            subtitle = config.get('subtitle', '')

            # 创建自定义样式
            custom_style = ChapterStyle(
                name='custom',
                background_type=config.get('background_type', 'gradient'),
                color_scheme=config.get('color_scheme', ['#1a1a2e', '#16213e', '#0f3460']),
                font_family=config.get('font_family', 'Arial'),
                title_font_size=config.get('title_font_size', 60),
                number_font_size=config.get('number_font_size', 80),
                animation_type=config.get('animation_type', 'fade'),
                decoration_elements=config.get('decoration_elements', []),
                duration=config.get('duration', 3.0),
                transition_in=config.get('transition_in', 'fade'),
                transition_out=config.get('transition_out', 'fade')
            )

            return self.create_chapter_transition(chapter_num, title, subtitle, 'custom')

        except Exception as e:
            logger.error(f"[章节过渡] 自定义过渡动画创建失败: {e}")
            return self._create_fallback_transition(
                config.get('chapter_num', 1),
                config.get('title', '章节标题')
            )

    def save_style_template(self, style_name: str, style_config: ChapterStyle):
        """保存样式模板"""
        try:
            styles_file = self.config.get('chapter_styles_file', 'chapter_styles.json')

            # 加载现有样式
            existing_styles = {}
            if os.path.exists(styles_file):
                with open(styles_file, 'r', encoding='utf-8') as f:
                    existing_styles = json.load(f)

            # 添加新样式
            existing_styles[style_name] = {
                'name': style_config.name,
                'background_type': style_config.background_type,
                'color_scheme': style_config.color_scheme,
                'font_family': style_config.font_family,
                'title_font_size': style_config.title_font_size,
                'number_font_size': style_config.number_font_size,
                'animation_type': style_config.animation_type,
                'decoration_elements': style_config.decoration_elements,
                'duration': style_config.duration,
                'transition_in': style_config.transition_in,
                'transition_out': style_config.transition_out
            }

            # 保存到文件
            with open(styles_file, 'w', encoding='utf-8') as f:
                json.dump(existing_styles, f, ensure_ascii=False, indent=2)

            # 更新内存中的样式
            self.styles[style_name] = style_config

            logger.info(f"[章节样式] 样式模板 '{style_name}' 已保存")

        except Exception as e:
            logger.error(f"[章节样式] 保存样式模板失败: {e}")

    def list_available_styles(self) -> Dict[str, str]:
        """列出可用的样式"""
        return {name: style.name for name, style in self.styles.items()}


# 使用示例
if __name__ == "__main__":
    # 配置
    config = {
        'video_width': 1920,
        'video_height': 1080,
        'chapter_styles_file': 'chapter_styles.json'
    }

    # 创建生成器
    generator = EnhancedChapterGenerator(config)

    # 创建不同风格的章节过渡
    styles_to_test = ['modern', 'gaming', 'cinematic', 'tech', 'elegant']

    for i, style in enumerate(styles_to_test):
        logger.debug(f"[测试] 创建 {style} 风格的章节过渡...")

        chapter_clip = generator.create_chapter_transition(
            chapter_num=i + 1,
            title=f"{style.capitalize()} 章节标题",
            subtitle="这是一个副标题",
            style=style
        )

        if chapter_clip:
            output_path = f"output/chapter_{style}_{i + 1}.mp4"
            os.makedirs('output', exist_ok=True)

            try:
                chapter_clip.write_videofile(
                    output_path,
                    fps=30,
                    codec='libx264',
                    audio=False,
                    logger='bar'
                )
                logger.info(f"[测试] 章节过渡视频已保存: {output_path}")
            except Exception as e:
                logger.error(f"[测试] 保存视频失败: {e}")

        # 清理资源
        if chapter_clip:
            chapter_clip.close()

    logger.info("[测试] 所有样式测试完成！")