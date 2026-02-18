#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
图片-字幕映射处理模块
"""
import os
import json
import re
import time
from typing import List, Dict, Any, Optional, Tuple
import pysubs2
from utils import get_audio_duration
from logger_config import get_logger

logger = get_logger(__name__)

try:
    from clip_semantic_matcher import CLIPSemanticMatcher, create_clip_matcher
    CLIP_MATCHER_AVAILABLE = True
except ImportError:
    logger.warning("[CLIP匹配] CLIP语义匹配器未安装，将使用传统匹配方法")
    CLIP_MATCHER_AVAILABLE = False


def create_clip_enhanced_mapping(image_files: List[str],
                                 subtitles: List[Dict],
                                 text_content: str,
                                 config: Dict[str, Any] = None) -> Optional[List[Dict[str, Any]]]:
    """
    使用CLIP模型创建增强的图片-字幕映射

    Args:
        image_files: 图片文件列表
        subtitles: 字幕列表
        text_content: 完整文本内容
        config: 配置参数

    Returns:
        增强的映射列表或None
    """
    try:
        logger.debug("[CLIP匹配] 开始CLIP增强的语义映射")

        if not CLIP_MATCHER_AVAILABLE:
            logger.warning("[CLIP匹配] CLIP匹配器不可用，回退到传统方法")
            return None

        # 初始化CLIP匹配器
        clip_config = config.get('intelligent_mapping', {}).get('clip_semantic_matching', {})
        if not clip_config.get('enabled', True):
            logger.warning("[CLIP匹配] CLIP语义匹配已禁用")
            return None

        matcher = create_clip_matcher(clip_config)

        if not matcher.is_available():
            logger.warning("[CLIP匹配] CLIP模型加载失败，回退到传统方法")
            return None

        logger.info(f"[CLIP匹配] 初始化成功，处理 {len(image_files)} 张图片和 {len(subtitles)} 个字幕段落")

        # 准备文本段落
        text_segments = []
        subtitle_timing = []

        for subtitle in subtitles:
            if isinstance(subtitle, dict):
                text = subtitle.get('text', '')
                start_time = subtitle.get('start_time', 0)
                end_time = subtitle.get('end_time', 0)
            else:
                # pysubs2 对象
                text = subtitle.text.strip()
                start_time = subtitle.start / 1000.0
                end_time = subtitle.end / 1000.0

            if text and len(text.strip()) > 2:  # 过滤过短的文本
                text_segments.append(text.strip())
                subtitle_timing.append({
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration': end_time - start_time
                })

        if not text_segments:
            logger.warning("[CLIP匹配] 没有有效的文本段落")
            return None

        logger.debug(f"[CLIP匹配] 准备语义匹配: {len(image_files)} 张图片 × {len(text_segments)} 个文本段落")

        # 使用CLIP进行批量语义匹配
        start_time = time.time()
        best_matches = matcher.find_best_matches(image_files, text_segments)
        matching_time = time.time() - start_time

        logger.info(f"[CLIP匹配] 语义匹配完成，耗时 {matching_time:.2f} 秒，找到 {len(best_matches)} 个匹配")

        if not best_matches:
            logger.warning("[CLIP匹配] 未找到任何有效的语义匹配")
            return None

        # 转换为标准映射格式
        enhanced_mappings = []
        for match in best_matches:
            text_idx = match['text_index']
            timing = subtitle_timing[text_idx] if text_idx < len(subtitle_timing) else {'start_time': 0, 'end_time': 5,
                                                                                        'duration': 5}

            mapping = {
                'image': match['image_path'],
                'start_time': timing['start_time'],
                'end_time': timing['end_time'],
                'duration': timing['duration'],
                'index': match['image_index'],
                'text_segment': match['text_segment'],
                'similarity_score': match['similarity_score'],
                'confidence': match['confidence_level'],
                'method': 'clip_enhanced_semantic',
                'processing_time': match['processing_time']
            }
            enhanced_mappings.append(mapping)

        # 按时间排序
        enhanced_mappings.sort(key=lambda x: x['start_time'])

        # 填补时间间隙和处理重叠
        enhanced_mappings = _post_process_clip_mappings(enhanced_mappings, subtitles, image_files)

        logger.info(f"[CLIP匹配] 增强映射创建成功，生成 {len(enhanced_mappings)} 个映射段落")

        # 输出匹配质量统计
        _print_mapping_quality_stats(enhanced_mappings)

        return enhanced_mappings

    except Exception as e:
        logger.error(f"[CLIP匹配] CLIP增强映射创建失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def _print_mapping_quality_stats(mappings: List[Dict[str, Any]]):
    """打印映射质量统计"""
    if not mappings:
        return

    logger.debug("[CLIP匹配] 映射质量统计")
    logger.debug(f"[CLIP匹配] 总映射数量: {len(mappings)}")

    # 按置信度分组
    confidence_groups = {'high': 0, 'medium': 0, 'low': 0, 'very_low': 0}
    similarity_scores = []

    for mapping in mappings:
        confidence = mapping.get('confidence', 'unknown')
        if confidence in confidence_groups:
            confidence_groups[confidence] += 1

        score = mapping.get('similarity_score', 0)
        similarity_scores.append(score)

    for confidence, count in confidence_groups.items():
        if count > 0:
            percentage = (count / len(mappings)) * 100
            logger.debug(f"[CLIP匹配] {confidence.upper()} 置信度: {count} 个 ({percentage:.1f}%)")

    if similarity_scores:
        avg_score = sum(similarity_scores) / len(similarity_scores)
        max_score = max(similarity_scores)
        min_score = min(similarity_scores)
        logger.debug(f"[CLIP匹配] 相似度分数 - 平均: {avg_score:.3f}, 最高: {max_score:.3f}, 最低: {min_score:.3f}")

    # 时间覆盖统计
    total_duration = mappings[-1]['end_time'] - mappings[0]['start_time'] if mappings else 0
    logger.debug(f"[CLIP匹配] 时间覆盖: {total_duration:.1f} 秒")


def get_optimal_mapping_for_project_enhanced(project_config: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """
    增强版：为项目获取最优的图片-时间映射（集成CLIP语义匹配）

    这是原有函数的增强版本，新增了CLIP语义匹配功能
    """
    try:
        # 获取必要信息（保持原有逻辑）
        images_folder = project_config.get('images_folder')
        text_folder = project_config.get('text_folder')
        audio_folder = project_config.get('audio_folder')
        subtitles_folder = project_config.get('subtitles_folder')
        config = project_config.get('config', {})

        # 获取文件列表
        import glob
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.webp', '*.bmp']:
            image_files.extend(glob.glob(os.path.join(images_folder, ext)))
        image_files = sorted(image_files)

        text_files = glob.glob(os.path.join(text_folder, "*.txt"))
        if not text_files:
            return None
        text_file = text_files[0]

        # 读取文本内容
        with open(text_file, 'r', encoding='utf-8') as f:
            text_content = f.read()

        # 获取音频时长
        audio_duration = None
        if audio_folder:
            audio_files = []
            for ext in ["*.mp3", "*.wav", "*.m4a", "*.aac", "*.ogg", "*.flac"]:
                audio_files.extend(glob.glob(os.path.join(audio_folder, ext)))
            if audio_files:
                try:
                    audio_duration = get_audio_duration(audio_files[0])
                except:
                    pass

        # 获取字幕文件
        subtitle_file = None
        if subtitles_folder:
            subtitle_files = []
            for ext in ["*.srt", "*.ass"]:
                subtitle_files.extend(glob.glob(os.path.join(subtitles_folder, ext)))
            if subtitle_files:
                subtitle_file = subtitle_files[0]

        logger.info(
            f"项目信息: {len(image_files)}张图片, 音频{audio_duration or '未知'}秒, 字幕{'有' if subtitle_file else '无'}")

        # === 新增：尝试CLIP增强的语义映射 ===
        mappings = None

        # 检查是否启用了智能映射
        intelligent_mapping = config.get('intelligent_mapping', {})
        if intelligent_mapping.get('enabled', True):
            logger.info("✅ 智能映射已启用，尝试CLIP语义匹配...")

            if subtitle_file:
                # 读取字幕
                try:
                    if subtitle_file.endswith('.srt'):
                        subs = pysubs2.load(subtitle_file, encoding='utf-8')
                        subtitles = []
                        for sub in subs:
                            subtitles.append({
                                'text': sub.text.strip(),
                                'start_time': sub.start / 1000.0,
                                'end_time': sub.end / 1000.0
                            })
                    else:
                        # 简化的ASS处理
                        subtitles = []

                    if subtitles:
                        # 尝试混合语义映射
                        mappings = create_hybrid_semantic_mapping(
                            image_files, subtitles, text_content, config
                        )

                        if mappings:
                            logger.info(f"✅ CLIP增强映射成功: {len(mappings)} 个映射")
                            return mappings

                except Exception as e:
                    logger.error(f"⚠️ CLIP映射处理失败: {e}")

        # === 保持原有的回退逻辑 ===
        logger.debug("[映射获取] 回退到传统映射方法...")

        # 方法1: 检查外部映射文件（保持原有逻辑）
        mapping_file = os.path.splitext(text_file)[0] + "_mapping.json"
        if os.path.exists(mapping_file):
            logger.debug("[映射获取] 发现外部映射文件...")
            from image_subtitle_mapping import load_image_text_mapping
            mappings = load_image_text_mapping(mapping_file, text_file, image_files, audio_duration, subtitle_file)
            if mappings:
                return mappings

        # 方法2: 检查文本标记（保持原有逻辑）
        if not mappings:
            logger.debug("[映射获取] 尝试从文本标记创建映射...")
            from image_subtitle_mapping import process_marked_review
            mappings = process_marked_review(text_file, image_files)

        # 方法3: 基于字幕文件（保持原有逻辑）
        if not mappings and subtitle_file:
            logger.debug("[映射获取] 尝试基于字幕创建映射...")
            try:
                from image_subtitle_mapping import create_subtitle_based_mapping
                mappings = create_subtitle_based_mapping(image_files, subtitle_file, audio_duration)
            except Exception as e:
                logger.error(f"基于字幕创建映射失败: {e}")

        # 方法4: 默认时间分配（保持原有逻辑）
        if not mappings:
            logger.debug("[映射获取] 使用默认时间分配...")
            from image_subtitle_mapping import create_default_image_mapping
            mappings = create_default_image_mapping(image_files, audio_duration)

        return mappings

    except Exception as e:
        logger.error(f"增强映射获取失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def _post_process_clip_mappings(mappings: List[Dict[str, Any]],
                                subtitles: List[Dict],
                                image_files: List[str]) -> List[Dict[str, Any]]:
    """后处理CLIP映射结果，填补间隙和处理重叠"""

    if not mappings:
        return mappings

    # 1. 排序
    mappings.sort(key=lambda x: x['start_time'])

    # 2. 处理重叠
    for i in range(len(mappings) - 1):
        current = mappings[i]
        next_mapping = mappings[i + 1]

        if current['end_time'] > next_mapping['start_time']:
            # 有重叠，取中点分割
            mid_point = (current['end_time'] + next_mapping['start_time']) / 2
            current['end_time'] = mid_point
            current['duration'] = mid_point - current['start_time']
            next_mapping['start_time'] = mid_point
            next_mapping['duration'] = next_mapping['end_time'] - mid_point

    # 3. 填补间隙（用相似度较高的映射扩展时间）
    for i in range(len(mappings) - 1):
        current = mappings[i]
        next_mapping = mappings[i + 1]

        gap = next_mapping['start_time'] - current['end_time']
        if gap > 0.5:  # 如果间隙大于0.5秒
            # 根据相似度分配间隙
            current_score = current.get('similarity_score', 0)
            next_score = next_mapping.get('similarity_score', 0)

            if current_score > next_score:
                # 当前映射相似度更高，扩展其时间
                current['end_time'] = next_mapping['start_time']
                current['duration'] = current['end_time'] - current['start_time']
            else:
                # 下一个映射相似度更高，提前其开始时间
                next_mapping['start_time'] = current['end_time']
                next_mapping['duration'] = next_mapping['end_time'] - next_mapping['start_time']

    # 4. 确保覆盖完整时间（如果有字幕信息）
    if subtitles:
        def get_subtitle_end_time(s):
            """获取字幕结束时间的安全方法"""
            if isinstance(s, dict):
                # 对于字典，优先使用end_time，然后使用end，都没有则使用0
                return s.get('end_time', s.get('end', 0))
            else:
                # 对于对象，使用.end属性并转换为秒
                return getattr(s, 'end', 0) / 1000.0

        try:
            total_duration = max(get_subtitle_end_time(s) for s in subtitles) if subtitles else 0

            if mappings:
                if mappings[0]['start_time'] > 0:
                    mappings[0]['start_time'] = 0
                    mappings[0]['duration'] = mappings[0]['end_time']

                if mappings[-1]['end_time'] < total_duration:
                    mappings[-1]['end_time'] = total_duration
                    mappings[-1]['duration'] = total_duration - mappings[-1]['start_time']
        except Exception as e:
            logger.warning(f"⚠️ [后处理] 计算总时长失败: {e}")

    return mappings


def create_hybrid_semantic_mapping(image_files: List[str],
                                   subtitles: List[Dict],
                                   text_content: str,
                                   config: Dict[str, Any] = None) -> Optional[List[Dict[str, Any]]]:
    """
    创建混合语义映射（CLIP + 传统方法）

    这个函数结合CLIP语义匹配和传统关键词匹配，提供更可靠的映射结果
    """
    try:
        logger.debug("[混合映射] 开始混合语义映射")

        # 1. 尝试CLIP语义匹配
        clip_mappings = create_clip_enhanced_mapping(image_files, subtitles, text_content, config)

        # 2. 创建传统关键词映射作为备选
        keyword_mappings = _create_enhanced_keyword_mapping(image_files, subtitles, text_content)

        # 3. 混合两种方法的结果
        if clip_mappings and len(clip_mappings) > 0:
            logger.info(f"[混合映射] 主要使用CLIP映射结果: {len(clip_mappings)} 个段落")

            # 如果CLIP映射覆盖率不足，用关键词映射补充
            coverage_rate = len(clip_mappings) / len(image_files)
            min_coverage = config.get('intelligent_mapping', {}).get('min_coverage_rate', 0.6)

            if coverage_rate < min_coverage:
                logger.warning(f"[混合映射] CLIP映射覆盖率 {coverage_rate:.1%} 低于最低要求 {min_coverage:.1%}")
                logger.debug("[混合映射] 尝试用关键词映射补充...")

                # 补充未覆盖的图片
                used_images = set(m['image'] for m in clip_mappings)
                unused_images = [img for img in image_files if img not in used_images]

                if unused_images and keyword_mappings:
                    supplement_mappings = [m for m in keyword_mappings if m['image'] in unused_images]
                    clip_mappings.extend(supplement_mappings)
                    clip_mappings.sort(key=lambda x: x['start_time'])
                    logger.info(f"[混合映射] 补充了 {len(supplement_mappings)} 个关键词映射")

            return clip_mappings

        elif keyword_mappings and len(keyword_mappings) > 0:
            logger.warning(f"[混合映射] CLIP映射失败，使用增强关键词映射: {len(keyword_mappings)} 个段落")
            return keyword_mappings

        else:
            logger.warning("[混合映射] 所有语义映射方法都失败")
            return None

    except Exception as e:
        logger.error(f"[混合映射] 混合语义映射失败: {e}")
        return None


def _create_enhanced_keyword_mapping(image_files: List[str],
                                     subtitles: List[Dict],
                                     text_content: str) -> List[Dict[str, Any]]:
    """创建增强的关键词映射（作为CLIP的补充方法）"""
    try:
        logger.debug("[关键词匹配] 创建增强关键词映射...")

        mappings = []

        # 从文本中提取关键概念
        concepts = _extract_text_concepts(text_content)
        logger.debug(f"[关键词匹配] 提取到 {len(concepts)} 个关键概念")

        # 为每个字幕段落计算最佳图片匹配
        for i, subtitle in enumerate(subtitles):
            if isinstance(subtitle, dict):
                text = subtitle.get('text', '')
                start_time = subtitle.get('start_time', 0)
                end_time = subtitle.get('end_time', 0)
            else:
                text = subtitle.text.strip()
                start_time = subtitle.start / 1000.0
                end_time = subtitle.end / 1000.0

            if not text or len(text.strip()) <= 2:
                continue

            # 计算与各图片的匹配分数
            best_image = None
            best_score = 0

            for img_idx, image_path in enumerate(image_files):
                score = _calculate_enhanced_keyword_score(text, image_path, concepts)
                if score > best_score:
                    best_score = score
                    best_image = (img_idx, image_path)

            if best_image and best_score > 0.1:  # 最低阈值
                mapping = {
                    'image': best_image[1],
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration': end_time - start_time,
                    'index': best_image[0],
                    'text_segment': text,
                    'similarity_score': best_score,
                    'confidence': 'medium' if best_score > 0.3 else 'low',
                    'method': 'enhanced_keyword'
                }
                mappings.append(mapping)

        logger.debug(f"[关键词匹配] 增强关键词映射完成: {len(mappings)} 个映射")
        return mappings

    except Exception as e:
        logger.error(f"[关键词匹配] 增强关键词映射失败: {e}")
        return []


def _calculate_enhanced_keyword_score(text: str, image_path: str, concepts: Dict[str, List[str]]) -> float:
    """计算增强的关键词匹配分数"""
    score = 0.0
    image_filename = os.path.basename(image_path).lower()
    text_lower = text.lower()

    # 1. 文件名数字匹配
    text_numbers = re.findall(r'\d+', text)
    filename_numbers = re.findall(r'\d+', image_filename)
    if text_numbers and filename_numbers:
        common_numbers = set(text_numbers) & set(filename_numbers)
        if common_numbers:
            score += 0.3

    # 2. 概念匹配
    for concept_type, concept_list in concepts.items():
        for concept in concept_list:
            if concept.lower() in text_lower:
                # 基于概念重要性给分
                type_weights = {
                    'characters': 0.25,
                    'places': 0.2,
                    'objects': 0.15,
                    'actions': 0.1,
                    'emotions': 0.1
                }
                score += type_weights.get(concept_type, 0.05)

    # 3. 直接关键词匹配
    import jieba
    try:
        text_words = list(jieba.cut(text))
        matched_words = 0
        for word in text_words:
            if len(word) > 1 and word.lower() in image_filename:
                matched_words += 1

        if matched_words > 0:
            score += min(matched_words * 0.05, 0.2)
    except:
        # 如果jieba不可用，使用简单的字符匹配
        chinese_words = re.findall(r'[\u4e00-\u9fff]{2,}', text)
        for word in chinese_words[:5]:
            if word.lower() in image_filename:
                score += 0.05

    return min(score, 1.0)


def _extract_text_concepts(text_content: str) -> Dict[str, List[str]]:
    """从文本中提取关键概念和实体"""
    concepts = {
        'characters': [],  # 人物
        'places': [],  # 地点
        'objects': [],  # 物品
        'actions': [],  # 动作
        'emotions': []  # 情感
    }

    # 人物关键词
    character_patterns = [
        r'皇帝|王|朱棣|建文帝|燕王|藩王',
        r'使者|百姓|官员|大臣',
        r'人|他|她|自己'
    ]

    # 地点关键词
    place_patterns = [
        r'北平|京城|宫殿|街头|大街',
        r'朝廷|江山|天下|国家'
    ]

    # 物品关键词
    object_patterns = [
        r'书|文献|秽物|衣服|装备',
        r'旗号|兵器|文书'
    ]

    # 动作关键词
    action_patterns = [
        r'杀|废|起兵|战斗|反抗|吃|走|跑',
        r'削藩|疯了|调兵遣将|清君侧'
    ]

    # 情感关键词
    emotion_patterns = [
        r'激动|愤怒|恐惧|平静|疯狂',
        r'智慧|狡猾|勇敢|绝望'
    ]

    pattern_map = {
        'characters': character_patterns,
        'places': place_patterns,
        'objects': object_patterns,
        'actions': action_patterns,
        'emotions': emotion_patterns
    }

    for concept_type, patterns in pattern_map.items():
        for pattern in patterns:
            matches = re.findall(pattern, text_content)
            concepts[concept_type].extend(matches)

    # 去重并保留常见概念
    for concept_type in concepts:
        concepts[concept_type] = list(set(concepts[concept_type]))

    return concepts


def load_image_text_mapping(mapping_file: str,
                            text_file: str,
                            image_files: List[str],
                            audio_duration: float = None,
                            subtitle_file: str = None) -> Optional[List[Dict[str, Any]]]:
    """
    加载图片-文本映射文件，支持多种格式，带脚本变化检测

    支持格式1 (推荐): 基于索引和文本段落
    {
        "image_index": 4,
        "text_segment": "这个被史书抹黑的皇帝...",
        "keywords": ["正德皇帝", "孤独", "深思"]
    }

    支持格式2: 直接时间戳 (兼容)
    {
        "image": "image4.jpg",
        "start_time": 10.5,
        "end_time": 25.0
    }
    """
    try:
        # 🔧 新增：检查脚本是否发生变化
        script_changed = check_script_changes(mapping_file, text_file)
        
        if script_changed:
            logger.warning("[映射加载] 检测到脚本变化或映射文件过期，需要重新生成映射")
            return None  # 返回None以触发重新生成
        
        # 🔧 修改：使用增强格式加载器
        mapping_data = load_mapping_from_enhanced_format(mapping_file)
        
        if not mapping_data:
            logger.warning("[映射加载] 映射文件为空或格式错误")
            return None

        # 检测映射格式
        if mapping_data and 'image_index' in mapping_data[0]:
            logger.debug("[映射加载] 检测到基于索引的映射格式，开始计算时间戳...")
            return process_index_based_mapping(mapping_data, text_file, image_files, audio_duration, subtitle_file)
        elif mapping_data and 'start_time' in mapping_data[0]:
            logger.debug("[映射加载] 检测到基于时间戳的映射格式")
            return process_timestamp_based_mapping(mapping_data, image_files, image_files)
        else:
            logger.warning("[映射加载] 未识别的映射格式")
            return None

    except Exception as e:
        logger.error(f"[映射加载] 加载映射文件失败: {e}")
        return None


def find_text_in_subtitles(target_text: str, subtitles: List[Dict]) -> Tuple[Optional[float], Optional[float]]:
    """在字幕中查找目标文本的时间范围"""

    # 清理目标文本
    target_clean = clean_text_for_matching(target_text)
    target_words = target_clean.split()

    if not target_words:
        return None, None

    best_match = None
    best_score = 0

    # 尝试在连续的字幕段落中查找
    for i in range(len(subtitles)):
        for j in range(i, min(i + 5, len(subtitles))):  # 最多检查5个连续段落
            # 合并连续段落的文本
            combined_text = ' '.join([sub['text'] for sub in subtitles[i:j + 1]])
            combined_clean = clean_text_for_matching(combined_text)

            # 计算匹配度
            score = calculate_text_similarity(target_clean, combined_clean)

            if score > best_score and score > 0.3:  # 至少30%匹配度
                best_score = score
                best_match = (subtitles[i]['start_time'], subtitles[j]['end_time'])

    if best_match:
        logger.debug(f"[文本匹配] 文本匹配度: {best_score:.2f}")
        return best_match

    # 如果没有找到好的匹配，尝试关键词匹配
    for mapping_item in subtitles:
        subtitle_clean = clean_text_for_matching(mapping_item['text'])
        for word in target_words[:3]:  # 检查前3个关键词
            if word in subtitle_clean:
                return mapping_item['start_time'], mapping_item['end_time']

    return None, None


def clean_text_for_matching(text: str) -> str:
    """清理文本用于匹配"""
    # 移除标点符号，转换为小写
    cleaned = re.sub(r'[^\w\s]', '', text.lower())
    # 移除多余空格
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned


def calculate_text_similarity(text1: str, text2: str) -> float:
    """计算两个文本的相似度"""
    words1 = set(text1.split())
    words2 = set(text2.split())

    if not words1 or not words2:
        return 0.0

    # 计算交集比例
    intersection = len(words1.intersection(words2))
    union = len(words1.union(words2))

    return intersection / union if union > 0 else 0.0


def calculate_timing_from_text_position(mapping_data: List[Dict],
                                        full_text: str,
                                        image_files: List[str],
                                        audio_duration: float) -> List[Dict[str, Any]]:
    """基于文本位置估算时间戳"""
    try:
        mappings = []

        for mapping in mapping_data:
            image_index = mapping.get('image_index', 0)
            text_segment = mapping.get('text_segment', '')

            if image_index >= len(image_files):
                continue

            image_file = image_files[image_index]

            if text_segment:
                # 在完整文本中查找文本段落的位置
                position = full_text.find(text_segment)

                if position != -1:
                    # 基于文本位置计算时间
                    relative_position = position / len(full_text)
                    start_time = relative_position * audio_duration

                    # 估算段落时长（基于文本长度）
                    segment_duration = min(len(text_segment) / 10.0, audio_duration * 0.2)  # 每10字符1秒，最多20%总时长
                    end_time = min(start_time + segment_duration, audio_duration)

                    result_mapping = {
                        'image': image_file,
                        'start_time': start_time,
                        'end_time': end_time,
                        'duration': end_time - start_time,
                        'method': 'text_position_estimate',
                        'text_segment': text_segment,
                        'keywords': mapping.get('keywords', [])
                    }
                    mappings.append(result_mapping)
                    logger.info(f"✅ 文本位置估算: {text_segment[:30]}... -> {start_time:.1f}s-{end_time:.1f}s")
                else:
                    logger.warning(f"❌ 在文本中未找到: {text_segment[:30]}...")
            else:
                # 没有text_segment，按索引平均分配
                segment_duration = audio_duration / len(image_files)
                start_time = image_index * segment_duration
                end_time = min((image_index + 1) * segment_duration, audio_duration)

                result_mapping = {
                    'image': image_file,
                    'start_time': start_time,
                    'end_time': end_time,
                    'duration': end_time - start_time,
                    'method': 'index_based_estimate',
                    'keywords': mapping.get('keywords', [])
                }
                mappings.append(result_mapping)

        return mappings

    except Exception as e:
        logger.error(f"基于文本位置计算时间失败: {e}")
        raise


def calculate_timing_from_index(mapping_data: List[Dict],
                                image_files: List[str],
                                default_duration: float) -> List[Dict[str, Any]]:
    """基于索引平均分配时间"""
    mappings = []

    for mapping in mapping_data:
        image_index = mapping.get('image_index', 0)

        if image_index >= len(image_files):
            continue

        image_file = image_files[image_index]

        # 平均分配时间
        segment_duration = default_duration / len(image_files)
        start_time = image_index * segment_duration
        end_time = (image_index + 1) * segment_duration

        result_mapping = {
            'image': image_file,
            'start_time': start_time,
            'end_time': end_time,
            'duration': segment_duration,
            'method': 'index_average',
            'text_segment': mapping.get('text_segment', ''),
            'keywords': mapping.get('keywords', [])
        }
        mappings.append(result_mapping)

    return mappings


def process_timestamp_based_mapping(mapping_data: List[Dict], image_files: List[str], all_image_files: List[str] = None) -> List[Dict[str, Any]]:
    """处理基于时间戳的映射格式（兼容原有格式）"""
    mappings = []

    for mapping in mapping_data:
        # 验证必要字段
        if not all(key in mapping for key in ['start_time', 'end_time']):
            continue

        # 获取图片文件
        image_file = None
        if 'image' in mapping:
            image_path = mapping['image']
            if not os.path.isabs(image_path):
                # 相对路径，查找匹配的文件
                image_filename = os.path.basename(image_path)
                matching_files = [f for f in image_files if os.path.basename(f) == image_filename]
                if matching_files:
                    image_file = matching_files[0]
        elif 'image_index' in mapping:
            # 支持image_index字段
            image_index = mapping['image_index']
            if 0 <= image_index < len(image_files):
                image_file = image_files[image_index]

        if not image_file:
            continue

        result_mapping = {
            'image': image_file,
            'start_time': float(mapping['start_time']),
            'end_time': float(mapping['end_time']),
            'duration': float(mapping['end_time']) - float(mapping['start_time']),
            'method': 'timestamp_based',
            'description': mapping.get('description', ''),
            'keywords': mapping.get('keywords', [])
        }
        mappings.append(result_mapping)

    # 🔧 验证并补充缺失的图片映射
    if all_image_files:
        audio_duration = max((m['end_time'] for m in mappings), default=180.0)
        mappings = validate_mapping(mappings, audio_duration, all_image_files)

    return mappings


def process_index_based_mapping(mapping_data: List[Dict],
                                text_file: str,
                                image_files: List[str],
                                audio_duration: float = None,
                                subtitle_file: str = None) -> List[Dict[str, Any]]:
    """
    处理基于索引的映射格式，自动计算时间戳
    """
    try:
        # 读取完整文本内容
        with open(text_file, 'r', encoding='utf-8') as f:
            full_text = f.read()

        # 如果有字幕文件，基于字幕计算时间
        if subtitle_file and os.path.exists(subtitle_file):
            return calculate_timing_from_subtitles(mapping_data, full_text, image_files, subtitle_file)

        # 如果有音频时长，基于文本位置估算时间
        elif audio_duration:
            return calculate_timing_from_text_position(mapping_data, full_text, image_files, audio_duration)

        # 最后回退到平均分配
        else:
            return calculate_timing_from_index(mapping_data, image_files, 180.0)  # 默认3分钟

    except Exception as e:
        logger.error(f"处理基于索引的映射失败: {e}")
        return None


def calculate_timing_from_subtitles(mapping_data: List[Dict],
                                    full_text: str,
                                    image_files: List[str],
                                    subtitle_file: str) -> List[Dict[str, Any]]:
    """基于字幕文件计算精确时间戳"""
    try:
        # 读取字幕文件
        if subtitle_file.endswith('.srt'):
            subtitles = read_srt_file(subtitle_file)
        elif subtitle_file.endswith('.ass'):
            subtitles = read_ass_file(subtitle_file)
        else:
            raise ValueError(f"不支持的字幕格式: {subtitle_file}")

        if not subtitles:
            raise ValueError("字幕文件为空")

        mappings = []

        for i, mapping in enumerate(mapping_data):
            logger.info(f"处理映射 {i}: '{mapping.get('text_segment', '')[:50]}...'")
            image_index = mapping.get('image_index', i)
            text_segment = mapping.get('text_segment', '')

            logger.info(f"处理映射 {i + 1} (图片索引{image_index}): '{text_segment[:50]}...'")

            # === 修复：正确处理图片文件路径 ===
            if 'image' in mapping:
                # 如果mapping中直接有image路径
                image_path = mapping['image']
                if os.path.isabs(image_path):
                    image_file = image_path
                else:
                    # 相对路径，需要找到对应的文件
                    image_filename = os.path.basename(image_path)
                    matching_files = [f for f in image_files if os.path.basename(f) == image_filename]
                    if matching_files:
                        image_file = matching_files[0]
                    else:
                        logger.warning(f"警告: 找不到图片文件 {image_filename}")
                        continue
            elif isinstance(image_index, int) and 0 <= image_index < len(image_files):
                image_file = image_files[image_index]
            else:
                logger.warning(f"警告: 图片索引 {image_index} 无效，范围应为 0-{len(image_files)-1}")
                continue

            if text_segment:
                # 在字幕中查找匹配的文本段落
                start_time, end_time = find_text_in_subtitles(text_segment, subtitles)

                if start_time is not None and end_time is not None:
                    result_mapping = {
                        'image': image_file,
                        'start_time': start_time,
                        'end_time': end_time,
                        'duration': end_time - start_time,
                        'method': 'manual_mapping_with_subtitle_timing',
                        'text_segment': text_segment,
                        'keywords': mapping.get('keywords', []),
                        'description': mapping.get('description', ''),
                        'mapping_index': i  # 添加映射索引用于调试
                    }
                    mappings.append(result_mapping)
                    logger.info(f"  ✅ 文本匹配成功: {start_time:.2f}s-{end_time:.2f}s")
                    logger.info(f"  ✅ 创建映射: 图片{i+1}({os.path.basename(image_file)}) = {start_time:.2f}s-{end_time:.2f}s")
                else:
                    logger.warning(f"  ❌ 未在字幕中找到文本: {text_segment[:30]}...")
                    # === 修复：使用基于索引的均匀分配作为fallback ===
                    audio_duration = subtitles[-1]['end_time'] if subtitles else 60.0
                    segment_duration = audio_duration / len(mapping_data)
                    start_time = i * segment_duration
                    end_time = (i + 1) * segment_duration

                    result_mapping = {
                        'image': image_file,
                        'start_time': start_time,
                        'end_time': end_time,
                        'duration': end_time - start_time,
                        'method': 'manual_mapping_fallback_timing',
                        'text_segment': text_segment,
                        'keywords': mapping.get('keywords', []),
                        'description': mapping.get('description', ''),
                        'mapping_index': i
                    }
                    mappings.append(result_mapping)
                    logger.warning(f"  ⚠️ 使用fallback时间: {start_time:.2f}s-{end_time:.2f}s")
            else:
                logger.warning(f"警告: 映射 {i} 缺少text_segment")

        return mappings

    except Exception as e:
        logger.error(f"基于字幕计算时间失败: {e}")
        raise

def process_marked_review(text_file: str, image_files: List[str]) -> Optional[List[Dict[str, Any]]]:
    """
    处理带标记的文本文件，提取图片插入位置

    支持的标记格式:
    - [IMAGE:filename.jpg]
    - [图片:filename.jpg]
    - ![](filename.jpg)

    Args:
        text_file: 文本文件路径
        image_files: 图片文件列表

    Returns:
        映射列表或None
    """
    try:
        with open(text_file, 'r', encoding='utf-8') as f:
            text_content = f.read()

        # 查找图片标记
        patterns = [
            r'\[IMAGE:([^\]]+)\]',
            r'\[图片:([^\]]+)\]',
            r'!\[\]\(([^)]+)\)'
        ]

        marked_images = []
        for pattern in patterns:
            matches = re.finditer(pattern, text_content)
            for match in matches:
                filename = match.group(1).strip()
                position = match.start()
                marked_images.append((position, filename))

        if not marked_images:
            logger.warning("[文本标记] 文本中未找到图片标记")
            return None

        # 按位置排序
        marked_images.sort(key=lambda x: x[0])

        # 计算每个标记在文本中的相对位置
        text_length = len(text_content)
        mappings = []

        # 假设音频时长（如果没有音频文件，使用估算）
        estimated_duration = len(text_content) / 10.0  # 假设每10个字符1秒

        for i, (position, filename) in enumerate(marked_images):
            # 查找匹配的图片文件
            matching_files = [f for f in image_files if os.path.basename(f) == filename]
            if not matching_files:
                logger.warning(f"[文本标记] 找不到标记的图片文件 {filename}")
                continue

            # 计算时间位置
            relative_position = position / text_length
            start_time = relative_position * estimated_duration

            # 计算持续时间
            if i < len(marked_images) - 1:
                next_position = marked_images[i + 1][0]
                next_relative_position = next_position / text_length
                end_time = next_relative_position * estimated_duration
            else:
                end_time = estimated_duration

            mapping = {
                'image': matching_files[0],
                'start_time': start_time,
                'end_time': end_time,
                'duration': end_time - start_time,
                'method': 'text_marked',
                'marked_filename': filename,
                'text_position': position
            }
            mappings.append(mapping)

        logger.info(f"[文本标记] 从文本标记创建了 {len(mappings)} 个映射")
        return mappings

    except Exception as e:
        logger.error(f"[文本标记] 处理标记文本失败: {e}")
        return None


def save_mapping_to_file(mappings: List[Dict[str, Any]], output_file: str, script_file: str = None):
    """保存映射到文件，包含脚本文件哈希以便检测变化"""
    try:
        # 创建可序列化的数据
        serializable_mappings = []
        for mapping in mappings:
            serializable_mapping = {
                'image': os.path.basename(mapping['image']),  # 只保存文件名
                'start_time': mapping['start_time'],
                'end_time': mapping['end_time'],
                'duration': mapping['duration'],
                'method': mapping.get('method', 'unknown'),
                'description': mapping.get('description', ''),
                'tags': mapping.get('tags', [])
            }
            serializable_mappings.append(serializable_mapping)

        # 🔧 新增：计算脚本文件哈希用于变化检测
        script_hash = None
        if script_file and os.path.exists(script_file):
            import hashlib
            try:
                with open(script_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                script_hash = hashlib.md5(content.encode('utf-8')).hexdigest()
                logger.debug(f"[映射保存] 脚本文件哈希: {script_hash[:8]}...")
            except Exception as e:
                logger.warning(f"[映射保存] 计算脚本哈希失败: {e}")

        # 🔧 新增：在映射文件中包含元数据
        mapping_data = {
            'metadata': {
                'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                'script_file': os.path.basename(script_file) if script_file else None,
                'script_hash': script_hash,
                'total_mappings': len(serializable_mappings),
                'version': '1.0'
            },
            'mappings': serializable_mappings
        }

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(mapping_data, f, ensure_ascii=False, indent=2)

        logger.info(f"[映射保存] 映射已保存到: {output_file} (包含{len(serializable_mappings)}个映射)")
        if script_hash:
            logger.debug(f"[映射保存] 已记录脚本哈希: {script_hash[:8]}...")

    except Exception as e:
        logger.error(f"[映射保存] 保存映射文件失败: {e}")


def check_script_changes(mapping_file: str, script_file: str) -> bool:
    """检查脚本文件是否发生变化"""
    if not os.path.exists(mapping_file) or not os.path.exists(script_file):
        return True
    
    try:
        # 读取映射文件中的脚本哈希
        with open(mapping_file, 'r', encoding='utf-8') as f:
            mapping_data = json.load(f)
        
        # 兼容旧格式映射文件
        if isinstance(mapping_data, list):
            logger.warning("[变化检测] 发现旧格式映射文件，需要重新生成")
            return True
        
        stored_hash = mapping_data.get('metadata', {}).get('script_hash')
        if not stored_hash:
            logger.warning("[变化检测] 映射文件缺少脚本哈希，需要重新生成")
            return True
        
        # 计算当前脚本哈希
        import hashlib
        with open(script_file, 'r', encoding='utf-8') as f:
            content = f.read()
        current_hash = hashlib.md5(content.encode('utf-8')).hexdigest()
        
        if stored_hash != current_hash:
            logger.info(f"[变化检测] 脚本内容已变化:")
            logger.debug(f"[变化检测] 旧哈希: {stored_hash[:8]}...")
            logger.debug(f"[变化检测] 新哈希: {current_hash[:8]}...")
            return True
        else:
            logger.debug(f"[变化检测] 脚本内容未变化 (哈希: {current_hash[:8]}...)")
            return False
            
    except Exception as e:
        logger.warning(f"[变化检测] 检查脚本变化失败: {e}")
        return True  # 出错时默认需要重新生成


def load_mapping_from_enhanced_format(mapping_file: str) -> List[Dict[str, Any]]:
    """从增强格式的映射文件中加载映射数据"""
    try:
        with open(mapping_file, 'r', encoding='utf-8') as f:
            mapping_data = json.load(f)
        
        # 兼容旧格式
        if isinstance(mapping_data, list):
            return mapping_data
        
        # 新格式
        if 'mappings' in mapping_data:
            mappings = mapping_data['mappings']
            metadata = mapping_data.get('metadata', {})
            logger.debug(f"[映射加载] 加载映射文件 (版本: {metadata.get('version', 'unknown')})")
            logger.debug(f"[映射加载] 创建时间: {metadata.get('created_at', 'unknown')}")
            logger.debug(f"[映射加载] 映射数量: {metadata.get('total_mappings', len(mappings))}")
            return mappings
        
        return []
        
    except Exception as e:
        logger.error(f"[映射加载] 加载增强格式映射文件失败: {e}")
        return []


def validate_mapping(mappings: List[Dict[str, Any]],
                     audio_duration: float,
                     all_image_files: List[str] = None) -> List[Dict[str, Any]]:
    """验证和修正映射数据"""
    if not mappings:
        return mappings

    logger.info(f"🔍 [映射验证] 开始验证 {len(mappings)} 个映射")
    for i, mapping in enumerate(mappings):
        image_name = os.path.basename(mapping.get('image', 'unknown'))
        logger.info(f"🔍 [映射验证] 映射 {i+1}: {image_name}")

    validated_mappings = []

    for i, mapping in enumerate(mappings):
        image_name = os.path.basename(mapping.get('image', 'unknown'))
        logger.info(f"🔍 [映射验证] 处理映射 {i+1}/{len(mappings)}: {image_name}")
        
        # 验证必要字段
        if not all(key in mapping for key in ['image', 'start_time', 'end_time']):
            logger.warning(f"🚫 [映射验证] 缺少必要字段: {mapping}")
            continue

        # 修正时间范围
        start_time = max(0, mapping['start_time'])
        end_time = min(audio_duration, mapping['end_time'])

        if end_time <= start_time:
            logger.warning(f"🚫 [映射验证] 无效时间范围: {image_name} ({start_time} -> {end_time})")
            continue

        # 🔍 验证图片文件存在（增强调试）
        image_path = mapping['image']
        if not os.path.exists(image_path):
            logger.info(f"🚫 [映射验证] 图片文件不存在: {image_path}")
            logger.info(f"🔍 [映射验证] 当前工作目录: {os.getcwd()}")
            logger.info(f"🔍 [映射验证] 绝对路径: {os.path.abspath(image_path)}")
            # 尝试相对路径搜索
            basename = os.path.basename(image_path)
            possible_paths = []
            for root, dirs, files in os.walk('.'):
                if basename in files:
                    possible_paths.append(os.path.join(root, basename))
            if possible_paths:
                logger.info(f"🔍 [映射验证] 可能的路径: {possible_paths}")
            continue

        validated_mapping = mapping.copy()
        validated_mapping['start_time'] = start_time
        validated_mapping['end_time'] = end_time
        validated_mapping['duration'] = end_time - start_time

        validated_mappings.append(validated_mapping)
        logger.info(f"✅ [映射验证] 验证成功: {image_name} ({start_time:.1f}s -> {end_time:.1f}s)")

    # 按时间排序
    validated_mappings.sort(key=lambda x: x['start_time'])

    # 检查重叠
    for i in range(len(validated_mappings) - 1):
        current = validated_mappings[i]
        next_mapping = validated_mappings[i + 1]

        if current['end_time'] > next_mapping['start_time']:
            # 有重叠，调整当前映射的结束时间
            current['end_time'] = next_mapping['start_time']
            current['duration'] = current['end_time'] - current['start_time']
            logger.info(f"修正重叠映射: {os.path.basename(current['image'])}")

    # 🔧 自动补充缺失的图片映射
    if all_image_files and len(validated_mappings) < len(all_image_files):
        logger.info(f"🔍 [自动补充] 发现 {len(all_image_files)} 张图片，但只有 {len(validated_mappings)} 个映射")
        
        # 获取已映射的图片
        mapped_images = {os.path.basename(m['image']) for m in validated_mappings}
        all_image_basenames = {os.path.basename(f) for f in all_image_files}
        
        # 找出缺失的图片
        missing_images = all_image_basenames - mapped_images
        
        if missing_images:
            logger.info(f"🔍 [自动补充] 缺失映射的图片: {list(missing_images)}")
            
            # 计算最后一个映射的结束时间
            last_end_time = max((m['end_time'] for m in validated_mappings), default=0)
            remaining_time = audio_duration - last_end_time
            
            if remaining_time > 1.0:  # 至少有1秒剩余时间
                # 为缺失的图片创建映射
                missing_count = len(missing_images)
                time_per_image = remaining_time / missing_count
                
                current_time = last_end_time
                
                for missing_img in sorted(missing_images):
                    # 找到对应的完整文件路径
                    full_path = next((f for f in all_image_files if os.path.basename(f) == missing_img), None)
                    if full_path:
                        start_time = current_time
                        end_time = min(current_time + time_per_image, audio_duration)
                        
                        auto_mapping = {
                            'image': full_path,
                            'start_time': start_time,
                            'end_time': end_time,
                            'duration': end_time - start_time,
                            'method': 'auto_补充',
                            'description': f'自动为 {missing_img} 创建的映射'
                        }
                        
                        validated_mappings.append(auto_mapping)
                        current_time = end_time
                        
                        logger.info(f"➕ [自动补充] 为 {missing_img} 创建映射: {start_time:.1f}s -> {end_time:.1f}s")
                
                # 重新排序
                validated_mappings.sort(key=lambda x: x['start_time'])
                logger.info(f"✅ [自动补充] 补充完成，总计 {len(validated_mappings)} 个映射")
            else:
                logger.warning(f"⚠️ [自动补充] 剩余时间不足 ({remaining_time:.1f}s)，无法为缺失图片创建映射")

    logger.info(f"✅ 验证完成: {len(validated_mappings)}/{len(mappings)} 个映射有效")
    return validated_mappings


def get_optimal_mapping_for_project(project_config: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """
    为项目获取最优的图片-时间映射

    Args:
        project_config: 项目配置，包含文件路径等信息

    Returns:
        最优映射列表或None
    """
    try:
        # 获取必要信息
        images_folder = project_config.get('images_folder')
        text_folder = project_config.get('text_folder')
        audio_folder = project_config.get('audio_folder')
        subtitles_folder = project_config.get('subtitles_folder')

        # 获取文件列表
        import glob
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.webp', '*.bmp']:
            image_files.extend(glob.glob(os.path.join(images_folder, ext)))
        image_files = sorted(image_files)

        text_files = glob.glob(os.path.join(text_folder, "*.txt"))
        if not text_files:
            return None
        text_file = text_files[0]

        # 获取音频时长
        audio_duration = None
        if audio_folder:
            audio_files = []
            for ext in ["*.mp3", "*.wav", "*.m4a", "*.aac", "*.ogg", "*.flac"]:
                audio_files.extend(glob.glob(os.path.join(audio_folder, ext)))
            if audio_files:
                try:
                    from utils import get_audio_duration
                    audio_duration = get_audio_duration(audio_files[0])
                except:
                    pass

        # 获取字幕文件
        subtitle_file = None
        if subtitles_folder:
            subtitle_files = []
            for ext in ["*.srt", "*.ass"]:
                subtitle_files.extend(glob.glob(os.path.join(subtitles_folder, ext)))
            if subtitle_files:
                subtitle_file = subtitle_files[0]

        logger.info(
            f"项目信息: {len(image_files)}张图片, 音频{audio_duration or '未知'}秒, 字幕{'有' if subtitle_file else '无'}")

        # 尝试多种映射方法
        mappings = None

        # 方法1: 检查外部映射文件
        mapping_file = os.path.splitext(text_file)[0] + "_mapping.json"
        if os.path.exists(mapping_file):
            logger.info("✅ 发现外部映射文件...")
            mappings = load_image_text_mapping(mapping_file, text_file, image_files, audio_duration, subtitle_file)
            if mappings:
                return validate_mapping(mappings, audio_duration or 180.0)

        # 方法2: 检查文本标记
        if not mappings:
            logger.info("尝试从文本标记创建映射...")
            mappings = process_marked_review(text_file, image_files)

        # 方法3: 基于字幕文件（如果存在）
        if not mappings:
            logger.info("尝试基于字幕创建映射...")
            subtitles_folder = project_config.get('subtitles_folder')
            if subtitles_folder:
                subtitle_files = []
                for ext in ["*.srt", "*.ass"]:
                    subtitle_files.extend(glob.glob(os.path.join(subtitles_folder, ext)))

                if subtitle_files:
                    try:
                        mappings = create_subtitle_based_mapping(image_files, subtitle_files[0], audio_duration)
                    except Exception as e:
                        logger.error(f"基于字幕创建映射失败: {e}")

        # 方法4: 默认时间分配
        if not mappings:
            logger.info("使用默认时间分配...")
            mappings = create_default_image_mapping(image_files, audio_duration)

        # 验证和修正映射
        if mappings:
            mappings = validate_mapping(mappings, audio_duration, image_files)

            # 🔧 修改：总是检查是否需要保存新的映射文件
            if mappings:
                # 检查映射文件是否需要更新
                should_save = False
                
                if not os.path.exists(mapping_file):
                    logger.warning("🔍 [映射保存] 映射文件不存在，需要创建")
                    should_save = True
                elif check_script_changes(mapping_file, text_file):
                    logger.info("🔍 [映射保存] 检测到脚本变化，需要更新映射文件")
                    should_save = True
                else:
                    logger.info("🔍 [映射保存] 映射文件已是最新，无需更新")
                
                if should_save:
                    save_mapping_to_file(mappings, mapping_file, text_file)
                    logger.info(f"✅ [映射保存] 映射文件已更新: {os.path.basename(mapping_file)}")

        return mappings

    except Exception as e:
        logger.error(f"获取最优映射失败: {e}")
        import traceback
        traceback.print_exc()
        return None


def apply_image_text_mapping(subs, image_text_mapping, audio_duration):
    """
    根据图片-文本映射确定图片展示时间段

    参数:
        subs: 字幕对象 (pysubs2.SSAFile)
        image_text_mapping: 图片-文本映射关系
        audio_duration: 音频总时长(秒)

    返回:
        图片展示时间段列表
    """
    if not subs or not image_text_mapping:
        return None

    # 为每个映射项查找对应的字幕时间范围
    image_segments = []

    for mapping in image_text_mapping:
        text_segment = mapping["text"]
        best_matches = []

        # 将文本段分解成句子
        sentences = re.split(r'[。！？!?.]', text_segment)
        sentences = [s.strip() for s in sentences if s.strip()]

        # 在字幕中查找匹配的内容
        for sub in subs:
            # 检查字幕是否包含任何句子
            for sentence in sentences:
                if sentence and sentence in sub.text:
                    best_matches.append((sub.start / 1000.0, sub.end / 1000.0))
                    break

        if best_matches:
            # 合并相邻时间段
            best_matches.sort()  # 按开始时间排序
            merged_ranges = []
            current_range = best_matches[0]

            for start, end in best_matches[1:]:
                prev_start, prev_end = current_range

                # 如果当前时间段与前一个相邻或重叠
                if start <= prev_end + 1.0:
                    current_range = (prev_start, max(prev_end, end))
                else:
                    merged_ranges.append(current_range)
                    current_range = (start, end)

            merged_ranges.append(current_range)

            # 取最长的匹配段
            if merged_ranges:
                longest_match = max(merged_ranges, key=lambda x: x[1] - x[0])

                image_segments.append({
                    "image": mapping["image"],
                    "start_time": longest_match[0],
                    "end_time": longest_match[1],
                    "duration": longest_match[1] - longest_match[0],
                    "index": mapping["index"]
                })

    # 排序并处理缺口与重叠
    if image_segments:
        image_segments.sort(key=lambda x: x["start_time"])

        # 处理第一个段落之前的时间
        if image_segments[0]["start_time"] > 0:
            image_segments.insert(0, {
                "image": image_segments[0]["image"],
                "start_time": 0,
                "end_time": image_segments[0]["start_time"],
                "duration": image_segments[0]["start_time"],
                "index": 0
            })

        # 处理段落之间的缺口和重叠
        for i in range(len(image_segments) - 1):
            current_end = image_segments[i]["end_time"]
            next_start = image_segments[i + 1]["start_time"]

            if next_start > current_end:
                # 有缺口，扩展当前段落
                image_segments[i]["end_time"] = next_start
                image_segments[i]["duration"] = next_start - image_segments[i]["start_time"]
            elif next_start < current_end:
                # 有重叠，取中点
                mid_point = (next_start + current_end) / 2
                image_segments[i]["end_time"] = mid_point
                image_segments[i]["duration"] = mid_point - image_segments[i]["start_time"]
                image_segments[i + 1]["start_time"] = mid_point
                image_segments[i + 1]["duration"] = image_segments[i + 1]["end_time"] - mid_point

        # 处理最后一个段落之后的时间
        if image_segments[-1]["end_time"] < audio_duration:
            image_segments.append({
                "image": image_segments[-1]["image"],
                "start_time": image_segments[-1]["end_time"],
                "end_time": audio_duration,
                "duration": audio_duration - image_segments[-1]["end_time"],
                "index": image_segments[-1]["index"]
            })

    return image_segments


def create_default_image_mapping(image_files: List[str],
                                 audio_duration: float,
                                 subtitle_file: str = None) -> List[Dict[str, Any]]:
    """
    创建默认的图片-时间映射

    Args:
        image_files: 图片文件列表
        audio_duration: 音频总时长
        subtitle_file: 字幕文件路径（可选）

    Returns:
        图片映射列表
    """
    mappings = []

    if not image_files:
        return mappings

    # 如果有字幕文件，基于字幕段落分配图片
    if subtitle_file and os.path.exists(subtitle_file):
        try:
            mappings = create_subtitle_based_mapping(image_files, subtitle_file, audio_duration)
            if mappings:
                logger.info(f"✅ 基于字幕创建了 {len(mappings)} 个图片映射")
                return mappings
        except Exception as e:
            logger.error(f"基于字幕创建映射失败: {e}")

    # 回退到平均时间分配
    segment_duration = audio_duration / len(image_files)

    for i, image_file in enumerate(image_files):
        start_time = i * segment_duration
        end_time = min((i + 1) * segment_duration, audio_duration)

        mapping = {
            'image': image_file,
            'start_time': start_time,
            'end_time': end_time,
            'duration': end_time - start_time,
            'index': i,
            'method': 'default_timing'
        }
        mappings.append(mapping)

    logger.info(f"✅ 创建了 {len(mappings)} 个默认时间映射")
    return mappings


def create_subtitle_based_mapping(image_files: List[str],
                                  subtitle_file: str,
                                  audio_duration: float) -> List[Dict[str, Any]]:
    """
    基于字幕文件创建图片映射

    Args:
        image_files: 图片文件列表
        subtitle_file: 字幕文件路径
        audio_duration: 音频总时长

    Returns:
        图片映射列表
    """
    mappings = []

    try:
        # 读取字幕文件
        if subtitle_file.endswith('.srt'):
            subtitles = read_srt_file(subtitle_file)
        elif subtitle_file.endswith('.ass'):
            subtitles = read_ass_file(subtitle_file)
        else:
            raise ValueError(f"不支持的字幕格式: {subtitle_file}")

        if not subtitles:
            raise ValueError("字幕文件为空")

        # 合并短字幕段落
        merged_subtitles = merge_short_subtitles(subtitles, min_duration=2.0)

        # 将图片分配给字幕段落
        if len(image_files) <= len(merged_subtitles):
            # 图片数量少于或等于字幕段落，每个图片对应一个或多个段落
            mappings = assign_images_to_subtitles(image_files, merged_subtitles)
        else:
            # 图片数量多于字幕段落，需要插值
            mappings = interpolate_images_for_subtitles(image_files, merged_subtitles, audio_duration)

    except Exception as e:
        logger.error(f"基于字幕创建映射失败: {e}")
        raise

    return mappings


def read_srt_file(srt_file: str) -> List[Dict[str, Any]]:
    """读取SRT字幕文件"""
    subtitles = []

    try:
        subs = pysubs2.load(srt_file, encoding='utf-8')

        for line in subs:
            subtitle = {
                'start_time': line.start / 1000.0,  # 转换为秒
                'end_time': line.end / 1000.0,
                'text': line.text.replace('\\N', ' ').strip(),
                'duration': (line.end - line.start) / 1000.0
            }

            if subtitle['text']:  # 跳过空字幕
                subtitles.append(subtitle)

    except Exception as e:
        logger.error(f"读取SRT文件失败: {e}")
        raise

    return subtitles


def read_ass_file(ass_file: str) -> List[Dict[str, Any]]:
    """读取ASS字幕文件"""
    subtitles = []

    try:
        subs = pysubs2.load(ass_file, encoding='utf-8')

        for line in subs:
            # 清理ASS格式标记
            clean_text = clean_ass_tags(line.text)

            if clean_text.strip():
                subtitle = {
                    'start_time': line.start / 1000.0,
                    'end_time': line.end / 1000.0,
                    'text': clean_text,
                    'duration': (line.end - line.start) / 1000.0
                }
                subtitles.append(subtitle)

    except Exception as e:
        logger.error(f"读取ASS文件失败: {e}")
        raise

    return subtitles

def clean_ass_tags(text: str) -> str:
    """清理ASS字幕标记"""
    # 移除ASS样式标记
    text = re.sub(r'\{[^}]*\}', '', text)
    # 移除换行符
    text = text.replace('\\N', ' ').replace('\\n', ' ')
    # 清理多余空格
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def merge_short_subtitles(subtitles: List[Dict[str, Any]], min_duration: float = 2.0) -> List[Dict[str, Any]]:
    """合并过短的字幕段落"""
    if not subtitles:
        return []

    merged = []
    current_group = []

    for subtitle in subtitles:
        current_group.append(subtitle)

        # 计算当前组的总时长
        group_start = current_group[0]['start_time']
        group_end = current_group[-1]['end_time']
        group_duration = group_end - group_start

        # 如果达到最小时长要求或者是最后一个字幕
        if group_duration >= min_duration or subtitle == subtitles[-1]:
            # 合并当前组
            merged_subtitle = {
                'start_time': group_start,
                'end_time': group_end,
                'duration': group_duration,
                'text': ' '.join([s['text'] for s in current_group if s['text'].strip()])
            }
            merged.append(merged_subtitle)
            current_group = []

    logger.info(f"字幕合并: {len(subtitles)} -> {len(merged)} 个段落")
    return merged


def assign_images_to_subtitles(image_files: List[str],
                               subtitles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """将图片分配给字幕段落（图片数 <= 字幕段落数）"""
    mappings = []

    # 计算每个图片应该覆盖多少个字幕段落
    segments_per_image = len(subtitles) // len(image_files)
    remaining_segments = len(subtitles) % len(image_files)

    segment_index = 0

    for i, image_file in enumerate(image_files):
        # 计算当前图片应该覆盖的段落数
        current_segments = segments_per_image
        if i < remaining_segments:
            current_segments += 1

        # 确定时间范围
        start_time = subtitles[segment_index]['start_time']
        end_segment_index = min(segment_index + current_segments - 1, len(subtitles) - 1)
        end_time = subtitles[end_segment_index]['end_time']

        mapping = {
            'image': image_file,
            'start_time': start_time,
            'end_time': end_time,
            'duration': end_time - start_time,
            'index': i,
            'method': 'subtitle_based',
            'covered_segments': current_segments
        }
        mappings.append(mapping)

        segment_index += current_segments

        # 防止越界
        if segment_index >= len(subtitles):
            break

    return mappings


def interpolate_images_for_subtitles(image_files: List[str],
                                     subtitles: List[Dict[str, Any]],
                                     audio_duration: float) -> List[Dict[str, Any]]:
    """为字幕段落插值分配图片（图片数 > 字幕段落数）"""
    mappings = []

    if not subtitles:
        # 如果没有字幕，平均分配时间
        return create_default_image_mapping(image_files, audio_duration)

    # 在字幕段落之间插值
    total_subtitle_duration = subtitles[-1]['end_time'] - subtitles[0]['start_time']
    images_per_subtitle = len(image_files) / len(subtitles)

    for i, image_file in enumerate(image_files):
        # 计算在整个时间轴上的相对位置
        relative_position = i / len(image_files)

        # 映射到字幕时间轴
        start_time = subtitles[0]['start_time'] + relative_position * total_subtitle_duration

        # 计算持续时间
        if i < len(image_files) - 1:
            next_relative_position = (i + 1) / len(image_files)
            end_time = subtitles[0]['start_time'] + next_relative_position * total_subtitle_duration
        else:
            end_time = min(subtitles[-1]['end_time'], audio_duration)

        mapping = {
            'image': image_file,
            'start_time': start_time,
            'end_time': end_time,
            'duration': end_time - start_time,
            'index': i,
            'method': 'interpolated'
        }
        mappings.append(mapping)

    return mappings


if __name__ == "__main__":
    # 测试代码
    project_config = {
        'images_folder': 'images',
        'text_folder': 'text',
        'audio_folder': 'audio',
        'subtitles_folder': 'subtitles'
    }

    mappings = get_optimal_mapping_for_project(project_config)
    if mappings:
        logger.info(f"获取到 {len(mappings)} 个映射关系")
        for i, mapping in enumerate(mappings[:3]):
            logger.info(
                f"  {i + 1}: {os.path.basename(mapping['image'])} -> {mapping['start_time']:.1f}s-{mapping['end_time']:.1f}s")


__all__ = [
    'create_clip_enhanced_mapping',
    'create_hybrid_semantic_mapping',
    'get_optimal_mapping_for_project_enhanced',
    'CLIPSemanticMatcher'
]

