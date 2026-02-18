import asyncio
import traceback
import edge_tts
import json
import os

# 配置日志器
from logger_config import get_logger
logger = get_logger(__name__)


async def generate_speech_with_emotions_and_pauses():
    # 原始文本
    plain_text = r'''
        "在湖畔一间不足十平方米的小木屋里，梭罗用两年时间做了一场关于'自由'的实验——他发现，越少占有，越能拥有。"
1845-1847 年，梭罗搬到朋友爱默生的林地，自建木屋，自耕自食，每天记录湖光山色与内心波澜；1854 年，这段经历化作 18 篇散文集《瓦尔登湖》。
梭罗用第一人称把自己写进四季轮回的画面：春融冰裂、夏蛙鼓鸣、秋叶飘金、冬雪如诗——清新、细腻，句句都有光。
在被消息、KPI 和购物车塞满的时代，梭罗提醒：关掉推送，留一点真空给心跳和风声。环保与极简都不是潮流，而是一种更省心的活法。
离开社会很酷，但不是人人都能"隐居"；真正的挑战，是在城市里也敢减法——少一点没必要的消费，多一点与自我的对话。
初读可挑《经济学》《孤独》《春天》三章；慢慢体会，再翻全书，你会听见水面下那句反问："你到底需要多少，才能好好地活？"
"梭罗走进森林，是为了找回生活的本味；我们重读《瓦尔登湖》，是为了在喧嚣中给灵魂留条小径。"
    '''

    voice = "zh-CN-YunjianNeural"  # 可以尝试切换不同的语音模型，如zh-CN-YunxiNeural等
    output_audio = "output.wav"
    output_subtitle = "output.srt"

    # 从文件加载发音修正字典
    pronunciation_fixes = load_pronunciation_fixes()

    logger.info("\n当前发音纠正字典:")
    for word, pinyin in pronunciation_fixes.items():
        logger.info(f"  {word} -> {pinyin}")

    # 根据词语长度排序发音纠正字典的键，优先处理较长的词组
    sorted_words = sorted(pronunciation_fixes.keys(), key=len, reverse=True)

    # 为每个需要修正的词创建占位符
    placeholder_map = {}

    # 查找"可挑"在原文中的位置，用于调试
    test_word = "可挑"
    test_word_index = plain_text.find(test_word)
    if test_word_index != -1:
        logger.info(f"找到'{test_word}'在原文中的位置: {test_word_index}")
        logger.info(f"上下文: '{plain_text[test_word_index - 10:test_word_index + 10]}'")
    else:
        logger.warning(f"原文中没有找到'{test_word}'")

    # 使用直接字符串替换而不是正则表达式
    corrected_text = plain_text

    for i, original in enumerate(sorted_words):
        pinyin = pronunciation_fixes[original]
        # 创建独特的占位符，例如 __PLACEHOLDER_1__, __PLACEHOLDER_2__ 等
        placeholder = f"__PLACEHOLDER_{i}__"
        placeholder_map[placeholder] = {
            "original": original,
            "pinyin": pinyin
        }

        # 查找当前词在文本中的位置
        word_positions = []
        start_pos = 0

        while True:
            pos = corrected_text.find(original, start_pos)
            if pos == -1:
                break
            word_positions.append(pos)
            start_pos = pos + len(original)

        if word_positions:
            logger.info(f"找到'{original}'在以下位置: {word_positions}")
            # 从后向前替换，避免索引变化
            for pos in reversed(word_positions):
                before = corrected_text[max(0, pos - 10):pos]
                after = corrected_text[pos + len(original):min(len(corrected_text), pos + len(original) + 10)]
                logger.info(f"  位置 {pos}: 上下文 '{before}[{original}]{after}'")

                # 直接替换
                corrected_text = corrected_text[:pos] + placeholder + corrected_text[pos + len(original):]
        else:
            logger.warning(f"没有找到'{original}'")

    # 将占位符替换为拼音（用于音频生成）
    for placeholder, value in placeholder_map.items():
        corrected_text = corrected_text.replace(placeholder, value["pinyin"])

    # 打印修正后的文本
    logger.info("\n原始文本:")
    logger.info(plain_text)
    logger.info("\n修正后文本:")
    logger.info(corrected_text)

    logger.info("\n正在使用修正后的文本生成音频...")

    # 使用修正后的文本生成音频
    communicate = edge_tts.Communicate(
        corrected_text,
        voice,
        rate="-5%",  # 略微减慢速度，提高清晰度
        volume="+0%",
        pitch="+0Hz"
    )

    # 创建字幕生成器
    submaker = edge_tts.SubMaker()

    # 打开文件准备写入
    with open(output_audio, "wb") as audio_file:
        logger.info("开始生成音频...")
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                # 写入音频数据
                audio_file.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                # 同时喂给字幕生成器
                submaker.feed(chunk)

    # 修正字幕文本，将拼音转换回原始文字
    srt_content = submaker.get_srt()

    # 将字幕中的拼音替换回原始文本
    for placeholder, value in placeholder_map.items():
        srt_content = srt_content.replace(value["pinyin"], value["original"])

    # 保存修正后的字幕文件
    with open(output_subtitle, "w", encoding="utf-8") as subtitle_file:
        subtitle_file.write(srt_content)

    logger.info(f"音频已保存至: {output_audio}")
    logger.info(f"字幕已保存至: {output_subtitle}")


def load_pronunciation_fixes():
    """从文件加载发音修正字典，如果不存在则创建一个示例"""
    pronunciation_file = "pronunciation_fixes.json"
    default_fixes = {
        # 多音字示例 - 按词组长度排序
        "挑战": "tiǎo zhàn",  # 挑(第三声)
        "挑选": "tiāo xuǎn",  # 挑(第一声)
        "可挑": "kě tiāo",  # 特别添加"可挑"词组，挑(第一声)
        "挑": "tiāo",  # 单独的挑(第一声)
    }

    if os.path.exists(pronunciation_file):
        try:
            with open(pronunciation_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError) as e:
            logger.warning(f"无法读取 {pronunciation_file} ({e})，将使用并保存默认修正字典。")
            save_pronunciation_fixes(default_fixes)
            return default_fixes
    else:
        # 创建示例字典
        logger.warning(f"未找到 {pronunciation_file}，将创建并使用默认修正字典。")
        save_pronunciation_fixes(default_fixes)
        return default_fixes


def create_example_dict():
    """创建一个包含多音字例子的示例字典"""
    return {
        # 多音字示例 - 按词组长度排序
        "挑战": "tiǎo zhàn",  # 挑(第三声)
        "挑选": "tiāo xuǎn",  # 挑(第一声)
        "可挑": "kě tiāo",  # 特别添加"可挑"词组，挑(第一声)
        "挑": "tiāo",  # 单独的挑(第一声)

        # 其他可能的多音字示例
        "还是": "hái shì",  # 还(第二声) - 表示转折
        "还有": "hái yǒu",  # 还(第二声) - 表示存在
        "还钱": "huán qián",  # 还(第二声) - 表示归还

        # 其他纠正示例
        "梭罗": "suō luó",  # 名字发音
        "KPI": "K P I"  # 缩写发音
    }


def save_pronunciation_fixes(pronunciation_fixes):
    """保存发音修正字典到文件"""
    try:
        with open("pronunciation_fixes.json", "w", encoding="utf-8") as f:
            json.dump(pronunciation_fixes, f, ensure_ascii=False, indent=2)
        logger.info("发音修正字典已保存到 pronunciation_fixes.json")
    except Exception as e:
        logger.error(f"保存发音修正字典失败: {e}")


if __name__ == "__main__":
    asyncio.run(generate_speech_with_emotions_and_pauses())


def generate_speech_for_book_review(
        text_content: str,
        output_audio_path: str,
        output_subtitle_path: str,
        voice: str = "zh-CN-YunjianNeural",
        rate: str = "-5%",
        volume: str = "+0%",
        pitch: str = "+0Hz",
        use_pronunciation_fixes: bool = True
):
    """
    为书评文本生成语音和SRT字幕文件。

    参数:
        text_content: 要转换为语音的原始文本内容。
        output_audio_path: 生成的音频文件的保存路径。
        output_subtitle_path: 生成的SRT字幕文件的保存路径。
        voice: Edge TTS 使用的语音名称。
        rate: 语速调整。
        volume: 音量调整。
        pitch: 音调调整。
        use_pronunciation_fixes: 是否应用发音修正规则。

    返回:
        一个元组 (generated_audio_path, generated_subtitle_path)。
        如果成功，则为生成的文件的路径；如果失败，则为 (None, None)。
    """

    async def wrapper():
        # 保存原始文本和准备用于TTS的文本
        original_text = text_content
        text_for_tts = text_content

        # 用于记录发音修正关系的字典
        pronunciation_mapping = {}  # 原始词 -> 拼音
        pinyin_to_original = {}  # 拼音 -> 原始词
        pinyin_parts = {}  # 拼音部分 -> (原始词, 完整拼音)

        # 用于检测连续拼音部分的状态跟踪
        class PinyinTracker:
            def __init__(self):
                self.current_word = None  # 当前处理的原始词
                self.expected_parts = []  # 预期的拼音部分序列
                self.current_part_index = 0  # 当前处理到的部分索引
                self.collected_parts = []  # 已收集的拼音部分

            def start_tracking(self, original_word, pinyin):
                """开始跟踪一个新的拼音序列"""
                self.current_word = original_word
                self.expected_parts = pinyin.split()
                self.current_part_index = 0
                self.collected_parts = []

            def check_part(self, part):
                """检查拼音部分是否是预期序列的下一部分"""
                if not self.current_word or not self.expected_parts:
                    return False

                if self.current_part_index < len(self.expected_parts) and part == self.expected_parts[
                    self.current_part_index]:
                    self.collected_parts.append(part)
                    self.current_part_index += 1
                    return True
                return False

            def is_complete(self):
                """检查是否已收集完整个拼音序列"""
                return self.current_word and self.current_part_index == len(self.expected_parts)

            def get_result(self):
                """获取完整的替换结果"""
                return self.current_word if self.is_complete() else None

            def reset(self):
                """重置跟踪状态"""
                self.current_word = None
                self.expected_parts = []
                self.current_part_index = 0
                self.collected_parts = []

        # 创建拼音跟踪器
        pinyin_tracker = PinyinTracker()

        if use_pronunciation_fixes:
            pronunciation_fixes = load_pronunciation_fixes()
            if pronunciation_fixes:
                logger.info("📝 应用发音修正规则:")
                # 按词长倒序排序，优先匹配长词
                sorted_originals = sorted(pronunciation_fixes.keys(), key=len, reverse=True)

                temp_text = text_content
                for original_word in sorted_originals:
                    pinyin = pronunciation_fixes[original_word]
                    logger.debug(f"  - 替换 '{original_word}' -> '{pinyin}'")

                    # 记录映射关系
                    pronunciation_mapping[original_word] = pinyin
                    pinyin_to_original[pinyin] = original_word

                    # 记录拼音部分映射
                    parts = pinyin.split()
                    for part in parts:
                        if part not in pinyin_parts:
                            pinyin_parts[part] = []
                        pinyin_parts[part].append((original_word, pinyin))

                    # 替换原文中的词为拼音
                    temp_text = temp_text.replace(original_word, pinyin)

                text_for_tts = temp_text

                logger.debug("📝 拼音部分映射表:")
                for part, mappings in pinyin_parts.items():
                    logger.debug(f"  - '{part}' 可能属于:")
                    for orig, full_pinyin in mappings:
                        logger.debug(f"    * '{orig}' (完整拼音: '{full_pinyin}')")

                logger.debug("📝 用于TTS的文本预览:")
                logger.debug(text_for_tts[:200] + "..." if len(text_for_tts) > 200 else text_for_tts)
            else:
                logger.warning("⚠️ 发音修正字典为空或加载失败，不进行修正")
        else:
            logger.info("💫 配置为不使用发音修正功能")

        communicate = edge_tts.Communicate(
            text_for_tts,  # 这是包含拼音的文本，用于TTS引擎
            voice,
            rate=rate,
            volume=volume,
            pitch=pitch
        )

        submaker = edge_tts.SubMaker()
        try:
            os.makedirs(os.path.dirname(output_audio_path), exist_ok=True)
            os.makedirs(os.path.dirname(output_subtitle_path), exist_ok=True)

            # 收集所有词边界数据，以便后续处理
            word_boundaries = []

            with open(output_audio_path, "wb") as audio_file_handle:
                logger.info(f"🎤 开始生成音频到: {output_audio_path}")
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        audio_file_handle.write(chunk["data"])
                    elif chunk["type"] == "WordBoundary":
                        # 存储原始词边界数据
                        word_boundaries.append(chunk)

                        # 检查当前词是否是拼音部分
                        current_text = chunk["text"]

                        # 处理直接匹配整个拼音的情况
                        if current_text in pinyin_to_original:
                            chunk["text"] = pinyin_to_original[current_text]
                            pinyin_tracker.reset()  # 重置跟踪器
                        # 处理拼音部分的情况
                        elif current_text in pinyin_parts:
                            # 如果跟踪器处于活动状态，检查这个部分是否是预期的下一部分
                            if pinyin_tracker.check_part(current_text):
                                # 如果是预期部分，检查是否完成了一个完整的拼音序列
                                if pinyin_tracker.is_complete():
                                    # 只替换最后一个部分为完整原词
                                    chunk["text"] = pinyin_tracker.get_result()
                                    pinyin_tracker.reset()
                                else:
                                    # 如果还未完成，暂时将文本设为空，等待完整序列
                                    chunk["text"] = ""
                            else:
                                # 如果不是当前跟踪的序列的一部分，可能是一个新序列的开始
                                # 检查所有可能的映射
                                potential_matches = pinyin_parts[current_text]

                                # 尝试开始一个新的跟踪
                                pinyin_tracker.reset()
                                # 使用第一个可能的映射（通常按原词长度排序）
                                if potential_matches:
                                    orig, pinyin = potential_matches[0]
                                    pinyin_tracker.start_tracking(orig, pinyin)
                                    pinyin_tracker.check_part(current_text)

                                    # 如果只有一个部分，直接替换
                                    if pinyin_tracker.is_complete():
                                        chunk["text"] = pinyin_tracker.get_result()
                                        pinyin_tracker.reset()
                                    else:
                                        # 否则暂时将文本设为空
                                        chunk["text"] = ""

                        # 喂入字幕生成器
                        submaker.feed(chunk)

            logger.info(f"✅ 音频已成功保存至: {output_audio_path}")

            # 获取SRT内容
            srt_content = submaker.get_srt()

            # 后处理SRT内容，确保所有拼音都被替换回原始文字
            # 先替换完整拼音
            for pinyin, original in pinyin_to_original.items():
                srt_content = srt_content.replace(pinyin, original)

            # 再检查是否有单独的拼音部分遗漏
            for original, pinyin in pronunciation_mapping.items():
                parts = pinyin.split()
                # 如果是多部分拼音，检查各部分
                if len(parts) > 1:
                    # 创建正则表达式匹配可能的拼音部分组合
                    import re
                    # 构建一个模式，可以匹配到各个拼音部分，即使它们之间可能有其他文本
                    for part in parts:
                        part_pattern = re.escape(part)
                        # 匹配独立的拼音部分，确保它不是更大拼音的一部分
                        pattern = r'(?<![a-zA-Zāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ])' + part_pattern + r'(?![a-zA-Zāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ])'
                        srt_content = re.sub(pattern, original, srt_content)

            # 处理可能出现的重复问题（比如"挑战挑战"）
            for original, _ in pronunciation_mapping.items():
                # 替换重复出现的词
                srt_content = srt_content.replace(original + original, original)

            with open(output_subtitle_path, "w", encoding="utf-8") as subtitle_file_handle:
                subtitle_file_handle.write(srt_content)
            logger.info(f"✅ 字幕已成功保存至: {output_subtitle_path}")

            return output_audio_path, output_subtitle_path

        except Exception as e:
            logger.error(f"❌ 在 edge_tts_py 的 wrapper 函数中发生错误: {e}")
            logger.debug(f"📋 异常详情: {traceback.format_exc()}")
            return None, None

    return asyncio.run(wrapper())


if __name__ == "__main__":
    # 示例用法 (用于独立测试此脚本)
    sample_text = """
    "大家好，欢迎来到本期的科学探索！今天我们要聊的是一个改变人类历史的发现——青霉素的发现。看着我的眼睛，告诉我为什么青霉素能够拯救世界！（'回答我，look in my eyes, tell me why'）你问我怎么回事？别急，我们来细聊！
在青霉素出现之前，一个小小的细菌感染就可能夺走人们的生命。想象一下，划伤手指后发炎，可能就是死亡通知单；小手术后感染，几乎是必死无疑。二战前，细菌感染是全球第一杀手，夺走了无数人的生命。
1928年，科学家亚历山大·弗莱明在伦敦的一个普通实验室里，意外地发现了青霉素。这位苏格兰科学家脾气古怪，实验室凌乱不堪，但他有着敏锐的观察力。你以为这是巧合？我告诉你，这简直是'科学界的王炸'！别眨眼，接下来要更精彩！"
"青霉素的发现简直就像'水灵灵'一样闪亮！但这背后其实有个特别有趣的故事。1928年夏天，弗莱明教授去度假前，习惯性地把细菌培养皿堆在了实验台上。他可不是个爱整理的人，同事们都说他的实验室像'台风过境'。但正是这个'邋遢'的习惯，给了青霉菌可乘之机！
当弗莱明度假回来，发现有个培养皿被一种奇怪的霉菌污染了。一般人可能直接扔掉，但弗莱明'火眼金睛'，注意到这个霉菌周围的葡萄球菌全都消失了！这个小家伙就像是细菌世界的'灭霸'，直接把周围细菌玩弄得团团转！
你们看，这不就是'细菌界的豆角梗'嘛——太快了，完全跟不上节奏！细菌们一秒钟还在'水灵灵地生长'，下一秒就被青霉素'秒杀'，根本没有反应时间。这种青霉菌是从哪来的呢？原来是从楼下实验室飘上来的孢子，就是这么巧！弗莱明一眼发现了它的'逆天'能力，立刻开始研究这种他称为'青霉素'的物质。"
"青霉素的作用机制非常巧妙：它通过破坏细菌的细胞壁合成，让细菌无法建造保护层。这就像是把细菌'家里的墙壁'拆了，没有细胞壁保护，细菌内部的高渗透压会导致其破裂死亡。简单粗暴，但效果杠杠的！有趣的是，这种机制只对正在生长的细菌有效，对人体细胞没有伤害，因为人体细胞没有细胞壁结构。弗莱明发表了论文，但当时没人重视，直到10年后..."
"1939年，二战爆发，战场伤口感染成为军医们的噩梦。牛津大学的霍华德·弗洛里和恩斯特·钱恩想起了弗莱明的发现，决定深入研究。提取青霉素可不容易，他们用了各种容器培养青霉菌，连实验室的浴缸都用上了！这些科学家简直就是'拼命三郎'，为了提取一点点青霉素，榨干了无数青霉菌。
1941年，经过弗洛里和钱恩的进一步研究和提纯，青霉素终于'上线'，这可不是普通的药物，它简直是'哈基米'一样的存在，搞得细菌一点反应都没有！第一个接受青霉素治疗的警察阿尔伯特·亚历山大，脸上被玫瑰刺划伤后严重感染，眼看就不行了。注射青霉素后，他奇迹般地康复了！你以为这只是'小清新'药物？不，青霉素直接开挂，用它治疗了多名濒临死亡的患者，简直是'医学界的哈基米'，一出场就引爆全网！"
"早期的青霉素极其珍贵，产量极低。科学家们甚至从病人的尿液中回收未代谢的青霉素再利用！弗洛里和钱恩不仅仅是给弗莱明的发现'加个速'，他们还改进了青霉素的提取方法，带着青霉菌孢子来到美国，在那里获得了更大规模的生产支持。青霉素一推出，就像是'给生命注入了希望'。这种药物对抗细菌感染的能力简直'不讲武德'，让病人们能在短短几天内恢复健康，成为了抗生素时代的开启者。"
"青霉素的影响就像是'浓人'与'淡人'的对比！它不仅改变了医学史，更是全球公共健康的大杀器。如果青霉素是'浓人'，那其他抗生素就是'淡人'——做了不少贡献，但始终比不上青霉素的霸气！二战后期，每一位美军士兵口袋里都有青霉素，伤口感染死亡率从70%降到不到5%！青霉素简直就是战场上的'神级装备'，直接改写了战争医学历史。
不过，青霉素也面临挑战。细菌界可不是'省油的灯'，它们开始进化出耐药性。1944年，科学家们就发现了第一株耐青霉素的细菌，这些'不听话'的细菌学会了产生β-内酰胺酶，能够破坏青霉素分子。科学家们被迫开发新型青霉素，形成了庞大的青霉素'家族'。今天，许多抗生素的研究都是建立在青霉素的基础上，没它，可能就没有我们现在的'抗菌江湖'。"
"青霉素的发现彻底改变了人类与细菌的关系。在此之前，人类几乎是无力抵抗细菌感染的。有了青霉素，以前100%致命的感染变成了可以在几天内治愈的普通疾病。青霉素的发现开启了抗生素时代，至今依然是许多抗生素的'基础模块'。没有青霉素，很多细菌感染性疾病的治疗可能会回到'草药'时代，这也是为什么它被誉为'医学界的超级英雄'。但我们也应该警惕抗生素滥用导致的耐药性问题，这是当代医学面临的重大挑战。"
"由于这一杰出的贡献，弗莱明、弗洛里和钱恩获得了1945年的诺贝尔生理学或医学奖！你说这不就是'班味'吗？虽然我们每天都在'摸鱼'和'班会'，但弗莱明的'科学班'可不是那么轻松的，直接拿奖！领奖时，弗莱明谦虚地说这一切都是'运气'，但我们知道，发现靠运气，发展靠实力！没有他敏锐的观察力和坚持不懈的研究，这个'意外'可能就被丢进了垃圾桶。
有趣的是，弗莱明在晚年经常警告人们不要滥用抗生素。他说，'不负责任地使用青霉素就像把手枪给小孩玩一样危险'。这位科学家的远见卓识简直'开了天眼'！今天，细菌耐药性已经成为全球健康威胁，我们更应该珍惜这些'医学武器'。青霉素不仅是弗莱明的个人成就，它简直是全人类的财富，让我们从'细菌战斗'走向了抗生素的新时代。"
"青霉素的发现提醒我们，科学突破有时来自意外，但认出这些意外的价值需要准备好的头脑。正如'浓人'对'淡人'的影响一样，青霉素彻底改变了我们对抗细菌的方式，开创了医学的新纪元。它的故事告诉我们，保持好奇心、敢于质疑、勇于合作，或许就能像弗莱明一样，在普通的日常中发现改变世界的力量。今天，当你因为小伤口感染而轻松服用抗生素痊愈时，别忘了，这一切都源自一位科学家度假回来后的一次'偶然发现'。"
    """
    audio_out = "./test_output.wav"
    srt_out = "./test_output.srt"

    # 创建一个临时的发音修正文件用于测试
    test_fixes = {
        "挑战": "tiǎo zhàn",  # 第三声
        "可挑选": "kě tiāo xuǎn"  # 第一声
    }
    save_pronunciation_fixes(test_fixes)

    logger.info(f"正在使用示例文本测试 TTS 生成:\n'{sample_text}'")

    generated_audio, generated_srt = generate_speech_for_book_review(
        sample_text,
        audio_out,
        srt_out,
        use_pronunciation_fixes=True
    )

    if generated_audio and generated_srt:
        logger.info(f"\n测试成功! 音频: {generated_audio}, 字幕: {generated_srt}")
        # 可以检查 srt_out 的内容，确保 "挑战" 和 "可挑选" 被正确地还原为汉字。
        if os.path.exists(srt_out):
            with open(srt_out, "r", encoding="utf-8") as f:
                logger.info("\n生成的SRT内容预览:")
                logger.info(f.read())
    else:
        logger.warning("\n测试失败。")
