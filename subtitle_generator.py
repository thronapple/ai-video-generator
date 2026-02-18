#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
字幕生成模块
"""
import os
import pysubs2
import traceback
import re
from utils import get_audio_duration, format_time
from logger_config import get_logger

logger = get_logger(__name__)


def clean_punctuation_for_modern_style(text: str) -> str:
    """
    统一的现代短视频风格标点符号清理函数
    
    Args:
        text: 需要清理的文本
        
    Returns:
        清理后的文本
    """
    # 一次性清理所有不需要的标点符号
    # 引号类（包含中文特殊引号）
    text = re.sub(r'[""''`『』〈〉〔〕]', '', text)
    
    # 括号类（包含各种括号）
    text = re.sub(r'[（）\(\)【】\[\]《》<>]', '', text)
    
    # 特殊符号（包含省略号、破折号等）
    text = re.sub(r'[…——·～±×÷℃℉‰]', '', text)
    
    # 现代短视频风格：完全移除句子结束符
    text = re.sub(r'[。！？.!?]+', '', text)
    
    # 现代短视频风格：完全移除句内停顿符
    text = re.sub(r'[，、；：,;:]+', ' ', text)
    
    # 清理多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def clean_display_text_for_modern_style(text: str) -> str:
    """
    清理显示文本中的标点符号（用于最终显示）
    
    Args:
        text: 需要清理的显示文本
        
    Returns:
        清理后的显示文本
    """
    # 确保单行显示：移除所有换行符（包括ASS格式的\N）
    text = text.replace('\\N', ' ').replace('\\n', ' ').replace('\n', ' ').replace('\r', ' ')
    
    # 移除所有中英文标点符号（现代短视频风格要求无标点）
    text = re.sub(r'[。！？.!?，；：,;:、]+', ' ', text)
    
    # 移除其他可能的标点符号
    text = re.sub(r'[""''`『』〈〉〔〕（）\(\)【】\[\]《》<>…——·～±×÷℃℉‰%]+', ' ', text)
    
    # 清理多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def create_subtitles(text_file, output_srt, audio_duration=None, max_line_length=70):
    """将文本文件转换为SRT字幕文件（单行模式）"""
    import time
    start_time = time.time()
    logger.info(f"📏 开始生成字幕: {os.path.basename(text_file)} -> {os.path.basename(output_srt)}")
    
    try:
        # 读取文本
        logger.debug(f"读取文本文件: {text_file}")
        with open(text_file, 'r', encoding='utf-8') as f:
            text = f.read()
        logger.debug(f"文本长度: {len(text)} 字符")
    except FileNotFoundError:
        logger.error(f"❌ 文本文件未找到: {text_file}")
        raise
    except Exception as e:
        logger.error(f"❌ 读取文本文件失败: {text_file}, {e}")
        logger.debug(f"📋 异常详情: {traceback.format_exc()}")
        raise

    # 按句子分割文本 (改进分割逻辑，处理中英文标点)
    logger.debug("开始分割文本为句子")
    sentences = re.split(r'(?<=[。！？.!?])\s*', text)
    # 移除分割后可能产生的空字符串，并去除首尾空格
    sentences = [s.strip() for s in sentences if s.strip()]
    logger.debug(f"分割得到 {len(sentences)} 个原始句子")

    # 单行显示处理
    logger.debug("开始处理句子长度和分割")
    processed_sentences = []
    for i, sentence in enumerate(sentences):
        if not sentence: continue  # 跳过空句子
        logger.debug(f"处理句子 {i+1}/{len(sentences)}: {sentence[:50]}...")

        # 如果句子太长，优化分割处理
        if len(sentence) > max_line_length:
            # 首先尝试在标点符号处自然分割
            cutoff = max_line_length
            for i in range(max_line_length, max_line_length // 2, -1):
                if i < len(sentence) and sentence[i] in "，；。！？,;.!?":
                    cutoff = i + 1
                    break
            
            # 如果找到了合适的标点位置，分割为两部分
            if cutoff < len(sentence) and sentence[cutoff-1] in "，；。！？,;.!?":
                # 第一部分（到标点符号）
                first_part = sentence[:cutoff].rstrip()
                processed_sentences.append(first_part)
                
                # 第二部分（剩余内容），递归处理
                remaining_part = sentence[cutoff:].strip()
                if remaining_part:
                    # 递归处理剩余部分
                    if len(remaining_part) > max_line_length:
                        # 继续分割
                        for i in range(min(max_line_length, len(remaining_part)), len(remaining_part)//2, -1):
                            if i < len(remaining_part) and remaining_part[i] in "，；。！？,;.!?":
                                processed_sentences.append(remaining_part[:i+1].strip())
                                if i+1 < len(remaining_part):
                                    processed_sentences.append(remaining_part[i+1:].strip())
                                break
                        else:
                            # 如果没找到标点，直接添加
                            processed_sentences.append(remaining_part)
                    else:
                        processed_sentences.append(remaining_part)
                continue  # 跳过后面的添加
            else:
                # 没找到合适的分割点，保持原句但不添加省略号
                pass

        processed_sentences.append(sentence)

    if not processed_sentences:
        logger.error("❌ 未从文本文件中提取到任何有效句子")
        return None
    
    logger.info(f"处理完成，共 {len(processed_sentences)} 个字幕段落")

    # 创建字幕对象
    subs = pysubs2.SSAFile()

    # 计算每个字幕的时长
    logger.debug("开始计算字幕时长分配")
    total_processed_sentences = len(processed_sentences)
    time_per_char = 0
    avg_duration = 4.0  # 默认平均时长

    if audio_duration and audio_duration > 0:
        # 考虑句子长度，稍微动态调整时长
        total_chars = sum(len(s) for s in processed_sentences)
        if total_chars > 0:
            time_per_char = audio_duration / total_chars
            logger.info(f"平均每字分配时长: {time_per_char:.3f} 秒")
        elif total_processed_sentences > 0:  # 避免除零错误
            # 如果没有字符（例如都是空行被处理了），则平均分配
            avg_duration = audio_duration / total_processed_sentences
            logger.warning(f"文本无有效字符，按句子平均分配时长: {avg_duration:.2f} 秒")
        else:
            logger.warning("警告：无法计算字幕时长，文本中无有效句子。")
    else:
        # 如果没有音频时长，按平均每句4秒估算或根据字数估算
        logger.warning("警告: 未提供有效的音频时长或时长为0，将根据字数估算字幕时间 (约 0.2 秒/字)。")
        time_per_char = 0.2  # 每字约0.2秒

    # 生成字幕条目
    current_time_ms = 0  # 使用毫秒进行计算以提高精度
    for i, sentence in enumerate(processed_sentences):
        sentence_len = len(sentence)
        duration_ms = 0

        if audio_duration and audio_duration > 0:
            if time_per_char > 0:
                # 根据字符数分配时间
                duration_ms = int(sentence_len * time_per_char * 1000)
            elif avg_duration > 0:  # 无字符时平均分配
                duration_ms = int(avg_duration * 1000)
            # 应用最小/最大时长限制 (毫秒)
            # 确保时长至少为 100ms，单行模式下可以更长一些
            duration_ms = max(500, min(duration_ms, 10000))  # 最短0.5秒，最长10秒
        else:  # 无音频时长，按字数估算
            duration_ms = int(sentence_len * time_per_char * 1000)
            duration_ms = max(1500, min(duration_ms, 8000))  # 最短1.5秒，最长8秒

        start_time_ms = current_time_ms
        end_time_ms = start_time_ms + duration_ms

        # 添加字幕条目 (确保文本不为空)
        if sentence:
            sub = pysubs2.SSAEvent(start=start_time_ms, end=end_time_ms, text=sentence)
            subs.append(sub)
        else:
            # 理论上前面已过滤空句子，这里是额外的保险
            logger.debug(f"⚠️ 跳过空的字幕条目，原索引 {i}")

        current_time_ms = end_time_ms  # 更新当前时间戳

    # 调整最后一个字幕的结束时间以匹配音频时长（如果提供了）
    if audio_duration and audio_duration > 0 and subs:
        last_sub = subs[-1]
        target_end_time_ms = int(audio_duration * 1000)
        # 确保最后一个字幕的结束时间不超过（或等于）音频总长
        last_sub.end = min(last_sub.end, target_end_time_ms)
        # 确保开始时间不晚于结束时间，且至少有很短的时长（例如100ms）
        if last_sub.start >= last_sub.end:
            last_sub.start = max(0, last_sub.end - 100)  # 保证至少100ms时长
        logger.info(f"已将最后一个字幕的结束时间调整为不超过 {audio_duration:.2f} 秒。")

    # 保存SRT文件
    try:
        logger.debug(f"保存字幕文件到: {output_srt}")
        subs.save(output_srt, format_='srt', encoding='utf-8')  # 明确指定UTF-8编码
        
        elapsed_time = time.time() - start_time
        logger.info(f"✅ 字幕生成完成: {output_srt} (共 {len(subs)} 条，耗时: {elapsed_time:.2f}秒)")
    except Exception as e:
        logger.error(f"❌ 保存SRT文件失败: {output_srt}, {e}")
        logger.debug(f"📋 异常详情: {traceback.format_exc()}")
        raise

    return output_srt


def create_subtitles_improved(text_file, output_srt, audio_duration=None, max_line_length=25, modern_style=True):
    """将文本文件转换为SRT字幕文件（优化字幕拆分版本）"""
    import time
    start_time = time.time()
    logger.info(f"🎆 开始生成改进版字幕: {os.path.basename(text_file)}")
    logger.debug(f"参数 - 最大行长度: {max_line_length}, 现代风格: {modern_style}")
    
    try:
        # 读取文本
        logger.debug(f"读取文本文件: {text_file}")
        with open(text_file, 'r', encoding='utf-8') as f:
            text = f.read()
        logger.debug(f"文本长度: {len(text)} 字符")
            
    except FileNotFoundError:
        logger.error(f"❌ 文本文件未找到: {text_file}")
        raise
    except Exception as e:
        logger.error(f"❌ 读取文本文件失败: {text_file}, {e}")
        logger.debug(f"📋 异常详情: {traceback.format_exc()}")
        raise

    # 使用更精确的句子分割方式
    logger.debug("开始精确句子分割处理")
    # 先按主要终止符号分割
    primary_units = re.split(r'([。！？!?]+)', text)
    semantic_units = []
    logger.debug(f"主要分割得到 {len(primary_units)} 个单元")

    # 重组句子 - 现代风格不重新添加标点符号
    i = 0
    while i < len(primary_units):
        if i + 1 < len(primary_units) and re.match(r'[。！？!?]+', primary_units[i + 1]):
            # 现代短视频风格：不重新添加标点符号
            if modern_style:
                semantic_units.append(primary_units[i])  # 只添加文本部分，不添加标点
            else:
                semantic_units.append(primary_units[i] + primary_units[i + 1])  # 传统模式保留标点
            i += 2
        else:
            if primary_units[i].strip():  # 只添加非空单元
                semantic_units.append(primary_units[i])
            i += 1

    # 进一步处理语义单元，拆分过长的句子
    logger.debug(f"语义单元处理完成，得到 {len(semantic_units)} 个单元")
    refined_units = []

    for unit in semantic_units:
        unit = unit.strip()
        if not unit:
            continue

        # 如果语义单元较短，直接添加
        if len(unit) <= max_line_length:
            refined_units.append(unit)
            continue

        # 处理长句 - 按照次级标点拆分
        secondary_parts = re.split(r'([，、；：,;:])', unit)
        current_part = ""

        # 重组片段 - 现代风格不重新添加标点符号
        i = 0
        while i < len(secondary_parts):
            part = secondary_parts[i]

            # 如果下一个是标点，现代风格不重新添加
            if i + 1 < len(secondary_parts) and re.match(r'[，、；：,;:]', secondary_parts[i + 1]):
                if not modern_style:
                    part += secondary_parts[i + 1]  # 传统模式保留标点
                # 现代风格只使用文本部分，不添加标点
                i += 2
            else:
                i += 1

            if len(current_part + part) <= max_line_length:
                current_part += part
            else:
                # 当前行已经足够长，添加到结果并开始新行
                if current_part:
                    refined_units.append(current_part)
                current_part = part

        # 添加最后一个处理中的部分
        if current_part:
            refined_units.append(current_part)

    # 最终处理：确保每个单元有合适的视觉呈现
    logger.debug(f"细化处理完成，得到 {len(refined_units)} 个细化单元")
    processed_lines = []
    for unit in refined_units:
        unit = unit.strip()
        if not unit:
            continue

        # 优化处理：智能分割长句，避免强制换行
        if len(unit) > max_line_length:
            # 尝试在自然断句点分割
            best_split_points = []
            
            # 优先在句号、感叹号、问号处分割
            for i, char in enumerate(unit):
                if char in "。！？.!?":
                    best_split_points.append(i + 1)
            
            # 如果没有句号等，寻找逗号、分号等
            if not best_split_points:
                for i, char in enumerate(unit):
                    if char in "，；、,;":
                        best_split_points.append(i + 1)
            
            # 如果找到分割点，进行分割
            if best_split_points:
                last_pos = 0
                for split_pos in best_split_points:
                    if split_pos <= len(unit):
                        segment = unit[last_pos:split_pos].strip()
                        if segment and len(segment) <= max_line_length * 1.2:  # 允许稍微超长
                            processed_lines.append(segment)
                            last_pos = split_pos
                
                # 添加剩余部分
                if last_pos < len(unit):
                    remaining = unit[last_pos:].strip()
                    if remaining:
                        processed_lines.append(remaining)
            else:
                # 没找到合适分割点，但句子过长，尝试在适当位置分割
                mid_point = len(unit) // 2
                # 寻找中间附近的空格或标点
                break_point = -1
                for i in range(mid_point - 5, mid_point + 5):
                    if 0 <= i < len(unit) and unit[i] in " ，、；：,;:":
                        break_point = i + 1
                        break
                
                if break_point > 0:
                    processed_lines.append(unit[:break_point].strip())
                    remaining = unit[break_point:].strip()
                    if remaining:
                        processed_lines.append(remaining)
                else:
                    # 实在没办法，保持原句
                    processed_lines.append(unit)
        else:
            # 短句直接添加
            processed_lines.append(unit)

    if not processed_lines:
        logger.error("❌ 未从文本文件中提取到任何有效行")
        return None
    
    logger.info(f"文本处理完成，共生成 {len(processed_lines)} 行字幕内容")
    
    # 现代短视频风格：确保单行显示，按语义分割
    if modern_style:
        # 短视频字幕特点：单行显示，每次只显示一个完整的语义单元
        logger.info(f"现代短视频字幕处理：{len(processed_lines)} 个单行字幕段落")

    # 创建字幕对象
    subs = pysubs2.SSAFile()

    # 计算每个字幕的时长
    if audio_duration and audio_duration > 0:
        # 根据文本长度、复杂度和重要性动态分配时间
        total_chars = sum(len(line.replace("\n", "")) for line in processed_lines)

        if total_chars > 0:
            # 基础时间分配
            base_time_per_char = audio_duration / total_chars

            current_time_ms = 0
            for line in processed_lines:
                # 移除换行符计算实际字符数
                char_count = len(line.replace("\n", ""))

                # 基础持续时间计算
                duration_ms = char_count * base_time_per_char * 1000

                # 根据句子特性调整时长
                if any(line.endswith(p) for p in "。.！!？?"):
                    duration_ms *= 1.3  # 句末增加30%的显示时间
                elif any(line.endswith(p) for p in "，,；;：:"):
                    duration_ms *= 1.15  # 中间停顿增加15%的显示时间

                # 确保最短和最长时间限制
                duration_ms = max(1500, min(duration_ms, 8000))  # 最短1.5秒，最长8秒

                # 为复杂句子添加额外时间（包含换行符的句子）
                if "\n" in line:
                    duration_ms *= 1.1  # 再增加10%的时间

                # 创建字幕条目
                start_time_ms = int(current_time_ms)
                end_time_ms = int(start_time_ms + duration_ms)

                # 现代短视频字幕风格：去除最终显示的标点符号
                display_text = line
                
                sub = pysubs2.SSAEvent(start=start_time_ms, end=end_time_ms, text=display_text)
                subs.append(sub)

                # 添加句子间的小停顿(200ms)
                current_time_ms = end_time_ms + 200
        else:
            logger.warning("⚠️ 文本中无有效字符，使用平均分配时长")
            avg_duration = audio_duration / len(processed_lines)
            current_time_ms = 0

            for line in processed_lines:
                duration_ms = avg_duration * 1000
                # 现代短视频字幕风格：去除最终显示的标点符号
                display_text = line
                if modern_style:
                    # 确保单行显示：移除所有换行符
                    display_text = display_text.replace('\n', ' ').replace('\r', ' ')
                    # 去除句末标点符号
                    display_text = re.sub(r'[。！？.!?，；：,;:]+$', '', display_text)
                    # 去除句中多余标点，替换为空格
                    display_text = re.sub(r'[，；：,;:]+', ' ', display_text)
                    # 清理多余空格
                    display_text = re.sub(r'\s+', ' ', display_text).strip()
                
                sub = pysubs2.SSAEvent(
                    start=int(current_time_ms),
                    end=int(current_time_ms + duration_ms),
                    text=display_text
                )
                subs.append(sub)
                current_time_ms += duration_ms + 200  # 添加200ms间隔
    else:
        # 无音频时长情况的处理...
        # 为每个字幕分配估计时长
        current_time_ms = 0
        time_per_char = 0.2

        for line in processed_lines:
            char_count = len(line.replace("\n", ""))
            duration_ms = int(char_count * time_per_char * 1000)

            # 确保最短时长
            duration_ms = max(1500, min(duration_ms, 8000))  # 最短1.5秒，最长8秒

            # 对于有终止性标点的行，延长显示时间
            if line and any(line.endswith(p) for p in "。.！!？?"):
                duration_ms = int(duration_ms * 1.2)

            if "\n" in line:
                duration_ms *= 1.1  # 多行字幕额外增加时间

            start_time_ms = current_time_ms
            end_time_ms = start_time_ms + duration_ms

            # 现代短视频字幕风格：去除最终显示的标点符号
            display_text = line
            
            sub = pysubs2.SSAEvent(start=int(start_time_ms), end=int(end_time_ms), text=display_text)
            subs.append(sub)

            current_time_ms = end_time_ms + 200  # 添加200ms间隔

    # 调整最后一个字幕的结束时间以匹配音频时长
    if audio_duration and audio_duration > 0 and subs:
        last_sub = subs[-1]
        target_end_time_ms = int(audio_duration * 1000)

        if last_sub.end > target_end_time_ms:
            last_sub.end = target_end_time_ms

        # 确保开始时间合理
        if last_sub.start >= last_sub.end:
            last_sub.start = max(0, last_sub.end - 1000)  # 至少1秒时长

    # 保存SRT文件
    try:
        logger.debug(f"保存改进版字幕文件到: {output_srt}")
        subs.save(output_srt, format_='srt', encoding='utf-8')
        
        elapsed_time = time.time() - start_time
        logger.info(f"✅ 改进版字幕生成完成: {output_srt}")
        logger.info(f"🎉 生成了 {len(subs)} 条字幕 (耗时: {elapsed_time:.2f}秒)")
    except Exception as e:
        logger.error(f"❌ 保存SRT文件失败: {output_srt}, {e}")
        logger.debug(f"📋 异常详情: {traceback.format_exc()}")
        raise

    return output_srt


def merge_word_level_subtitles_to_sentence(word_level_srt, sentence_level_srt):
    """
    将词级别的SRT字幕文件合并为句级别的SRT文件

    参数:
        word_level_srt: 词级别SRT文件路径（Edge TTS生成的）
        sentence_level_srt: 输出的句级别SRT文件路径

    返回:
        成功时返回输出的SRT文件路径
    """
    import time
    start_time = time.time()
    
    try:
        logger.info(f"开始将词级字幕合并为句级字幕...")
        logger.debug(f"输入文件: {os.path.basename(word_level_srt)}")
        logger.debug(f"输出文件: {os.path.basename(sentence_level_srt)}")
        # 读取词级字幕
        subs = pysubs2.load(word_level_srt, encoding="utf-8")
        if not subs:
            logger.warning(f"⚠️ 字幕文件 {word_level_srt} 为空")
            return None

        # 定义句子结束标志
        sentence_end_markers = ['.', '。', '!', '！', '?', '？', ';', '；']

        # 保存句子信息的临时变量
        current_sentence = ""
        sentence_start_time = None
        merged_subs = pysubs2.SSAFile()

        for sub in subs:
            text = sub.text.strip()
            if not text:
                continue

            # 如果是句子的开始
            if not current_sentence:
                current_sentence = text
                sentence_start_time = sub.start
            else:
                current_sentence += text

            # 检查是否句子结束
            is_end = False
            for marker in sentence_end_markers:
                if text.endswith(marker):
                    is_end = True
                    break

            # 手动处理不含结束标点的长句
            if len(current_sentence) > 50:  # 超过50字符的视为一个句子
                is_end = True

            # 如果是句子的结束或最后一个字幕
            if is_end or sub == subs[-1]:
                if current_sentence:
                    # 创建句级字幕
                    new_sub = pysubs2.SSAEvent(
                        start=sentence_start_time,
                        end=sub.end,
                        text=current_sentence
                    )
                    merged_subs.append(new_sub)

                    # 重置句子信息
                    current_sentence = ""
                    sentence_start_time = None

        # 保存合并后的字幕
        logger.debug(f"保存合并后的字幕到: {sentence_level_srt}")
        merged_subs.save(sentence_level_srt, format_='srt', encoding='utf-8')
        
        elapsed_time = time.time() - start_time
        logger.info(f"✅ 成功将词级字幕合并为句级字幕: {sentence_level_srt}")
        logger.info(f"🎉 合并完成: {len(merged_subs)} 条句级字幕 (耗时: {elapsed_time:.2f}秒)")
        return sentence_level_srt

    except Exception as e:
        logger.error(f"❌ 合并词级字幕为句级字幕时出错: {e}")
        logger.debug(f"📋 异常详情: {traceback.format_exc()}")
        return None


def create_highlighted_ass_subtitles(word_level_srt, output_ass, font="楷体", time_offset=0, duration_factor=1.0):
    """
    将词级别的SRT字幕转换为带有语音同步高亮效果的ASS字幕，
    按照句子逻辑分割，提升阅读体验

    参数:
        word_level_srt: 词级别SRT文件路径
        output_ass: 输出的ASS字幕文件路径
        font: 字幕字体 (默认为楷体)
        time_offset: 时间偏移量(毫秒)，正值使字幕延后，负值使字幕提前
        duration_factor: 持续时间调整因子，>1使高亮速度变慢，<1使高亮速度变快

    返回:
        成功时返回输出的ASS文件路径
    """
    import time
    start_time = time.time()
    
    try:
        logger.info(f"🎤 开始创建带卡拉OK高亮效果的ASS字幕 (使用{font}字体)")
        logger.debug(f"输入文件: {os.path.basename(word_level_srt)}")
        logger.debug(f"输出文件: {os.path.basename(output_ass)}")
        logger.debug(f"时间偏移量: {time_offset}ms, 持续时间因子: {duration_factor}")

        # 确保输出目录存在
        os.makedirs(os.path.dirname(os.path.abspath(output_ass)), exist_ok=True)

        # 读取词级字幕
        word_subs = pysubs2.load(word_level_srt, encoding="utf-8")
        if not word_subs:
            logger.warning(f"警告: 词级字幕文件 {word_level_srt} 为空。")
            return None

        # 创建ASS文件
        with open(output_ass, 'w', encoding='utf-8') as f:
            # 写入ASS头部
            f.write("[Script Info]\n")
            f.write("ScriptType: v4.00+\n")
            f.write("PlayResX: 1080\n")
            f.write("PlayResY: 1920\n")
            f.write("ScaledBorderAndShadow: yes\n")
            f.write("YCbCr Matrix: None\n\n")

            # 写入样式
            f.write("[V4+ Styles]\n")
            f.write(
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n")
            f.write(
                f"Style: Default,{font},42,&H00FFFFFF,&H00AAAAEE,&H00000000,&H80000000,-1,0,0,0,100,100,5,0,1,2,1,2,60,60,200,1\n\n")

            # 写入事件
            f.write("[Events]\n")
            f.write("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")

            # 1. 首先收集所有词及其时间信息
            all_words = []
            for sub in word_subs:
                word = sub.text.strip()
                if not word:
                    continue

                # 应用时间偏移
                adjusted_start = max(0, sub.start + time_offset)
                adjusted_end = max(adjusted_start + 10, sub.end + time_offset)

                all_words.append({
                    "word": word,
                    "start": adjusted_start,
                    "end": adjusted_end,
                    "duration": (adjusted_end - adjusted_start) * duration_factor
                })

            # 2. 基于语义分割点将词组合成句子
            sentences = []
            current_sentence = []

            # 定义句子结束标点和短暂停顿标点
            end_markers = ["。", ".", "!", "?", "！", "？"]
            pause_markers = ["，", ",", "；", ";", "：", ":", "、"]

            for word_info in all_words:
                word = word_info["word"]
                current_sentence.append(word_info)

                # 判断是否需要结束当前句子
                is_end = False

                # 检查句子结束标点
                for marker in end_markers:
                    if word.endswith(marker):
                        is_end = True
                        break

                # 如果当前段落已经很长，并且遇到了停顿标点，也考虑分割
                current_text = "".join(item["word"] for item in current_sentence)
                if not is_end and len(current_text) >= 15:  # 适当调整这个阈值
                    for marker in pause_markers:
                        if word.endswith(marker):
                            is_end = True
                            break

                # 强制长度限制，避免一行太长
                if not is_end and len(current_text) >= 30:  # 最大行长度限制
                    is_end = True

                # 如果是最后一个词
                if word_info == all_words[-1]:
                    is_end = True

                if is_end and current_sentence:
                    # 添加完整句子，包含开始和结束时间
                    sentences.append({
                        "text": "".join(item["word"] for item in current_sentence),
                        "words": current_sentence,
                        "start": current_sentence[0]["start"],
                        "end": current_sentence[-1]["end"]
                    })
                    current_sentence = []

            # 3. 为每个句子生成对应的ASS字幕行
            for sentence in sentences:
                # 处理ASS时间格式
                start_time = format_time(sentence["start"])
                end_time = format_time(sentence["end"])

                # 构建卡拉OK效果文本
                karaoke_text = ""
                for word_info in sentence["words"]:
                    # 转换为厘秒（centiseconds）
                    duration_cs = round(word_info["duration"] / 10)
                    duration_cs = max(1, duration_cs)  # 确保最小持续时间

                    karaoke_text += "{\\kf" + str(duration_cs) + "}" + word_info["word"]

                # 写入字幕行
                f.write(f"Dialogue: 0,{start_time},{end_time},Default,,0,0,0,,{karaoke_text}\n")

        elapsed_time = time.time() - start_time
        logger.info(f"成功创建带卡拉OK高亮效果的ASS字幕: {output_ass}")
        logger.info(f"共生成 {len(sentences)} 个句子字幕行 (耗时: {elapsed_time:.2f}秒)")
        return output_ass

    except Exception as e:
        logger.error(f"创建卡拉OK高亮ASS字幕时出错: {e}")
        traceback.print_exc()
        return None


def create_highlighted_ass_subtitles_with_text(word_level_srt, original_text, output_ass, font="楷体", time_offset=0,
                                               duration_factor=1.0):
    """
    结合词级别SRT字幕和原始文本，创建按句子分割的高亮ASS字幕
    优化版本：平衡字幕长度与语义完整性，确保字幕易读且不丢失词语

    参数:
        word_level_srt: 词级别SRT文件路径
        original_text: 原始文本字符串（带标点符号）
        output_ass: 输出的ASS字幕文件路径
        font: 字体
        time_offset: 时间偏移量(毫秒)
        duration_factor: 持续时间调整因子
    """
    import time
    start_time = time.time()
    
    try:
        logger.info(f"🎤 开始创建带卡拉OK高亮效果的ASS字幕 (使用{font}字体)")
        logger.debug(f"输入文件: {os.path.basename(word_level_srt)}")
        logger.debug(f"原始文本长度: {len(original_text)} 字符")
        logger.debug(f"输出文件: {os.path.basename(output_ass)}")

        # 1. 读取词级别字幕
        word_subs = pysubs2.load(word_level_srt, encoding="utf-8")
        if not word_subs:
            logger.warning(f"警告: 词级字幕文件 {word_level_srt} 为空。")
            return None

        logger.info(f"加载了 {len(word_subs)} 个词级字幕")

        # 2. 收集所有词及其时间信息
        all_words = []
        combined_text = ""

        for sub in word_subs:
            word = sub.text.strip()
            if not word:
                continue

            # 记录每个词的起始位置
            word_start_pos = len(combined_text)
            combined_text += word
            word_end_pos = len(combined_text)

            all_words.append({
                "word": word,
                "start": sub.start + time_offset,
                "end": sub.end + time_offset,
                "start_pos": word_start_pos,
                "end_pos": word_end_pos,
                "matched": False  # 跟踪每个词是否被匹配
            })

        logger.info(f"合并后的文本长度: {len(combined_text)} 字符")

        # 3. 主要使用时间轴信息划分段落，同时强制最大字幕长度
        # 首先，按时间顺序获取所有词
        time_ordered_words = sorted(all_words, key=lambda x: x["start"])

        # 3.1 标识所有潜在的段落分割点
        potential_breaks = []

        # 添加开始点
        potential_breaks.append({
            "index": 0,
            "time": time_ordered_words[0]["start"],
            "type": "start",
            "strength": 1.0  # 段落开始点强度最高
        })

        # 检测词之间的自然停顿
        for i in range(1, len(time_ordered_words)):
            current_word = time_ordered_words[i]
            prev_word = time_ordered_words[i - 1]

            # 计算相邻词之间的时间间隔
            time_gap = current_word["start"] - prev_word["end"]

            # 根据间隔大小分配强度
            if time_gap > 1000:  # 较长停顿
                strength = 0.8
            elif time_gap > 700:  # 中等停顿
                strength = 0.6
            elif time_gap > 400:  # 短停顿
                strength = 0.4
            elif time_gap > 100:  # 微小停顿
                strength = 0.3
            else:
                strength = 0.1  # 几乎没有停顿

            potential_breaks.append({
                "index": i,
                "time": prev_word["end"],
                "gap": time_gap,
                "type": "pause",
                "strength": strength
            })

        # 添加结束点
        potential_breaks.append({
            "index": len(time_ordered_words),
            "time": time_ordered_words[-1]["end"],
            "type": "end",
            "strength": 1.0  # 段落结束点强度最高
        })

        # 3.2 在原始文本中寻找句子终止符，增强相应的分割点强度
        end_markers = r'([。！？!?.])'
        pause_markers = r'([，,；;：:])'

        # 在原始合并文本中查找标点符号
        for i, word in enumerate(time_ordered_words):
            word_text = word["word"]

            # 判断词是否以语义终止符结尾
            if re.search(end_markers, word_text):
                # 在终止符后的位置增加一个强分割点
                potential_breaks.append({
                    "index": i + 1,
                    "time": word["end"],
                    "type": "end_marker",
                    "strength": 0.85  # 句号等终止符的强度很高
                })

            # 判断词是否以语义停顿符结尾
            elif re.search(pause_markers, word_text):
                # 在停顿符后的位置增加一个中等分割点
                potential_breaks.append({
                    "index": i + 1,
                    "time": word["end"],
                    "type": "pause_marker",
                    "strength": 0.65  # 逗号等停顿符的强度中等
                })

        # 3.3 强制控制最大段落长度
        max_words_per_subtitle = 18  # 每个字幕最多允许的词数

        # 沿着时间轴每隔一定数量的词添加一个弱分割点
        for i in range(max_words_per_subtitle, len(time_ordered_words), max_words_per_subtitle):
            if i < len(time_ordered_words):
                potential_breaks.append({
                    "index": i,
                    "time": time_ordered_words[i - 1]["end"],
                    "type": "length_control",
                    "strength": 0.4  # 长度控制点的强度较弱
                })

        # 按时间排序、去重并保留强度最高的分割点
        potential_breaks.sort(key=lambda x: x["time"])

        # 去除过近的分割点，保留强度最高的
        filtered_breaks = []
        min_gap_time = 800  # 毫秒

        i = 0
        while i < len(potential_breaks):
            current_break = potential_breaks[i]

            # 找出在最小间隔内的所有分割点
            close_breaks = [current_break]
            j = i + 1
            while j < len(potential_breaks) and potential_breaks[j]["time"] - current_break["time"] < min_gap_time:
                close_breaks.append(potential_breaks[j])
                j += 1

            # 保留强度最高的分割点
            best_break = max(close_breaks, key=lambda x: x["strength"])
            filtered_breaks.append(best_break)

            # 移动到超出最小间隔的下一个点
            i = j

        # 确保开始和结束点被保留
        if filtered_breaks[0]["type"] != "start":
            filtered_breaks.insert(0, potential_breaks[0])  # 添加开始点
        if filtered_breaks[-1]["type"] != "end":
            filtered_breaks.append(potential_breaks[-1])  # 添加结束点

        # 3.4 构建句子
        sentences = []

        for i in range(len(filtered_breaks) - 1):
            start_break = filtered_breaks[i]
            end_break = filtered_breaks[i + 1]

            # 获取这个范围内的所有词
            start_idx = start_break["index"]
            end_idx = end_break["index"]

            # 确保索引有效
            if start_idx >= len(time_ordered_words) or start_idx >= end_idx:
                continue

            # 获取句子词列表
            sentence_words = time_ordered_words[start_idx:end_idx]

            # 只处理有效的句子（至少包含一个词）
            if not sentence_words:
                continue

            # 获取句子文本、时间范围
            sentence_text = "".join(word["word"] for word in sentence_words)
            sentence_start_time = sentence_words[0]["start"]
            sentence_end_time = sentence_words[-1]["end"]

            # 记录句子信息
            sentences.append({
                "text": sentence_text,
                "words": sentence_words,
                "start_time": sentence_start_time,
                "end_time": sentence_end_time
            })

            # 标记这些词已被匹配
            for word in sentence_words:
                word["matched"] = True

        # 3.5 处理未匹配的词
        unmatched_words = [word for word in all_words if not word["matched"]]

        # 如果有未匹配的词，尝试将它们分配到最近的句子中
        if unmatched_words:
            logger.info(f"发现 {len(unmatched_words)} 个未匹配的词，尝试重新分配...")

            # 对未匹配的词按时间排序
            unmatched_words.sort(key=lambda x: x["start"])

            for word in unmatched_words:
                # 寻找最接近的句子
                closest_sentence_idx = -1
                min_time_distance = float('inf')

                for i, sentence in enumerate(sentences):
                    # 如果词在句子时间范围内或非常接近
                    if word["start"] >= sentence["start_time"] and word["end"] <= sentence["end_time"]:
                        closest_sentence_idx = i
                        break

                    # 计算与句子开始和结束的距离
                    start_distance = abs(word["start"] - sentence["start_time"])
                    end_distance = abs(word["end"] - sentence["end_time"])
                    min_distance = min(start_distance, end_distance)

                    if min_distance < min_time_distance:
                        min_time_distance = min_distance
                        closest_sentence_idx = i

                if closest_sentence_idx != -1:
                    # 添加到最接近的句子
                    sentence = sentences[closest_sentence_idx]

                    # 根据时间顺序插入词
                    insert_pos = 0
                    while insert_pos < len(sentence["words"]) and sentence["words"][insert_pos]["start"] < word[
                        "start"]:
                        insert_pos += 1

                    sentence["words"].insert(insert_pos, word)

                    # 更新句子文本和时间范围
                    sentence["text"] = "".join(w["word"] for w in sentence["words"])
                    sentence["start_time"] = min(sentence["start_time"], word["start"])
                    sentence["end_time"] = max(sentence["end_time"], word["end"])

                    word["matched"] = True
                else:
                    # 如果没有找到接近的句子，创建新句子
                    sentences.append({
                        "text": word["word"],
                        "words": [word],
                        "start_time": word["start"],
                        "end_time": word["end"]
                    })
                    word["matched"] = True

        # 4. 确保所有句子按时间排序
        sentences.sort(key=lambda x: x["start_time"])

        # 5. 处理句子重叠问题
        for i in range(1, len(sentences)):
            current = sentences[i]
            previous = sentences[i - 1]

            # 如果当前句子开始时间早于前一句子结束时间
            if current["start_time"] < previous["end_time"]:
                # 找到两个句子之间的最佳分界点
                overlap_start = current["start_time"]
                overlap_end = previous["end_time"]

                # 在重叠区域内寻找最佳分界点
                boundary_time = (overlap_start + overlap_end) // 2

                # 寻找最接近这个时间点的词边界
                best_word_boundary = None
                min_distance = float('inf')

                # 检查前一句子的词
                for word in previous["words"]:
                    distance = abs(word["end"] - boundary_time)
                    if distance < min_distance:
                        min_distance = distance
                        best_word_boundary = word["end"]

                # 检查当前句子的词
                for word in current["words"]:
                    distance = abs(word["start"] - boundary_time)
                    if distance < min_distance:
                        min_distance = distance
                        best_word_boundary = word["start"]

                if best_word_boundary:
                    # 使用找到的词边界作为分界点
                    previous["end_time"] = best_word_boundary
                    current["start_time"] = best_word_boundary

                    # 重新分配词
                    all_words_combined = previous["words"] + current["words"]
                    previous_words = [w for w in all_words_combined if w["end"] <= best_word_boundary]
                    current_words = [w for w in all_words_combined if w["start"] >= best_word_boundary]

                    previous["words"] = sorted(previous_words, key=lambda x: x["start"])
                    current["words"] = sorted(current_words, key=lambda x: x["start"])

                    # 更新文本
                    previous["text"] = "".join(word["word"] for word in previous["words"])
                    current["text"] = "".join(word["word"] for word in current["words"])
                else:
                    # 如果找不到合适的词边界，使用中间点
                    boundary_time = (previous["end_time"] + current["start_time"]) // 2
                    previous["end_time"] = boundary_time
                    current["start_time"] = boundary_time

        # 6. 优化很短的句子 - 但不要创建过长的句子
        i = 0
        max_sentence_length = 25  # 字符数
        min_sentence_duration = 700  # 毫秒

        while i < len(sentences) - 1:
            current = sentences[i]
            next_sentence = sentences[i + 1]

            # 如果当前句子太短，考虑与下一句合并，但要确保合并后不会太长
            if (current["end_time"] - current["start_time"] < min_sentence_duration or
                len(current["text"]) < 4) and len(current["text"]) + len(next_sentence["text"]) <= max_sentence_length:

                # 检查两句之间的时间间隔
                time_gap = next_sentence["start_time"] - current["end_time"]

                if time_gap < 500:  # 如果间隔小于500毫秒
                    # 合并两个句子
                    merged_words = current["words"] + next_sentence["words"]
                    merged_words.sort(key=lambda x: x["start"])  # 确保按时间排序

                    merged_sentence = {
                        "text": "".join(word["word"] for word in merged_words),
                        "words": merged_words,
                        "start_time": min(current["start_time"], next_sentence["start_time"]),
                        "end_time": max(current["end_time"], next_sentence["end_time"])
                    }

                    # 用合并后的句子替换这两个句子
                    sentences[i] = merged_sentence
                    sentences.pop(i + 1)
                    continue

            i += 1

        # 7. 为长句添加换行符
        def add_line_breaks(text, max_line_len=20):
            """为长文本添加换行符，保持语义单位的完整性"""
            if len(text) <= max_line_len:
                return text

            # 尝试在自然停顿处分行
            pause_chars = ['，', ',', '、', '；', ';', '：', ':', '。', '.', '！', '!', '？', '?']

            # 从最大行长度位置向前搜索合适的分割点
            for i in range(min(max_line_len, len(text) - 1), max(max_line_len // 2, 0), -1):
                if i < len(text) and text[i] in pause_chars:
                    return text[:i + 1] + "\\N" + add_line_breaks(text[i + 1:], max_line_len)

            # 如果找不到合适的分割点，在适当位置分行
            mid_point = min(max_line_len, len(text) // 2 + 3)
            return text[:mid_point] + "\\N" + text[mid_point:]

        # 8. 创建ASS文件
        os.makedirs(os.path.dirname(os.path.abspath(output_ass)), exist_ok=True)

        # 如果传入的是文件路径而不是字体名称，提取字体名称
        if font.endswith('.ttf') or font.endswith('.TTF') or '/' in font or '\\' in font:
            # 这是一个路径，提取字体名称
            font = os.path.splitext(os.path.basename(font))[0]
            # 映射常见字体文件名到正式字体名称
            font_mapping = {
                "STXINGKA": "华文行楷",
                "SIMKAI": "楷体",
                "SIMHEI": "黑体",
                "SIMSUN": "宋体",
                # 可以添加更多映射
            }
            if font in font_mapping:
                font = font_mapping[font]

        with open(output_ass, 'w', encoding='utf-8') as f:
            # 写入ASS头部
            f.write("[Script Info]\n")
            f.write("ScriptType: v4.00+\n")
            f.write("PlayResX: 1080\n")
            f.write("PlayResY: 1920\n")
            f.write("ScaledBorderAndShadow: yes\n")
            f.write("YCbCr Matrix: None\n\n")

            # 写入样式
            f.write("[V4+ Styles]\n")
            f.write(
                "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n")
            f.write(
                f"Style: Default,{font},80,&H00FFFFFF,&H00AAAAEE,&H00000000,&H80000000,-1,0,0,0,100,100,5,0,1,2,1,2,60,60,200,1\n\n")

            # 写入事件
            f.write("[Events]\n")
            f.write("Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")

            # 9. 生成最终字幕
            for sentence in sentences:
                # 获取句子文本和词列表
                sentence_text = sentence["text"]
                sentence_words = sentence["words"]

                if not sentence_words:
                    continue

                # 格式化时间
                start_time = format_time(int(sentence["start_time"]))
                end_time = format_time(int(sentence["end_time"]))

                # 为长句添加换行符
                if len(sentence_text) > 20:
                    display_text = add_line_breaks(sentence_text)
                else:
                    display_text = sentence_text

                # 计算卡拉OK高亮效果
                total_duration = sentence["end_time"] - sentence["start_time"]
                word_durations = [word["end"] - word["start"] for word in sentence_words]
                total_word_duration = sum(word_durations)

                # 防止除零错误
                if total_word_duration <= 0:
                    total_word_duration = 1

                # 计算时间比例，确保词的总高亮时间与句子显示时间相匹配
                time_ratio = total_duration / total_word_duration

                # 构建卡拉OK文本
                karaoke_text = ""
                for word in sentence_words:
                    # 计算调整后的词持续时间（厘秒）
                    word_duration = (word["end"] - word["start"]) * time_ratio
                    duration_cs = int(round(word_duration * duration_factor / 10))
                    # 确保最小持续时间
                    duration_cs = max(1, duration_cs)

                    karaoke_text += "{\\kf" + str(duration_cs) + "}" + word["word"]

                # 写入字幕行
                f.write(f"Dialogue: 0,{start_time},{end_time},Default,,0,0,0,,{karaoke_text}\n")

            elapsed_time = time.time() - start_time
            logger.info(f"成功创建高亮字幕文件: {output_ass}")
            logger.info(f"高亮字幕生成完成: {len(sentences)} 个句子 (耗时: {elapsed_time:.2f}秒)")

        return output_ass

    except Exception as e:
        logger.error(f"创建卡拉OK高亮ASS字幕时出错: {e}")
        traceback.print_exc()
        return None