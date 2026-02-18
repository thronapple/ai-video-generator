#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
文本转音频工具 - 使用Edge TTS将文本文件转换为音频

使用示例:
    # 基础用法
    python text_to_audio.py input.txt

    # 指定输出路径
    python text_to_audio.py input.txt -o output.mp3

    # 选择不同的语音
    python text_to_audio.py input.txt -v zh-CN-XiaoxiaoNeural

    # 使用情感风格
    python text_to_audio.py input.txt --emotion cheerful
    python text_to_audio.py input.txt --emotion sad --emotion-degree 2.0

    # 调整语速和音量
    python text_to_audio.py input.txt --rate +10% --volume +20%

    # 列出可用语音和情感
    python text_to_audio.py --list-voices
    python text_to_audio.py --list-emotions
"""

import os
import sys
import argparse
import asyncio
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from logger_config import get_logger
logger = get_logger(__name__)

try:
    import edge_tts
except ImportError:
    logger.error("未安装edge-tts库，请运行: pip install edge-tts")
    sys.exit(1)


# 常用中文语音列表
POPULAR_VOICES = {
    'zh-CN-XiaoxiaoNeural': '晓晓 - 女声，温柔亲切（推荐，支持20+种情感）',
    'zh-CN-YunxiNeural': '云希 - 男声，沉稳自然（支持12种情感）',
    'zh-CN-YunjianNeural': '云健 - 男声，成熟稳重（支持6种情感）',
    'zh-CN-XiaoyiNeural': '晓伊 - 女声，清新活泼（支持6种情感）',
    'zh-CN-YunyangNeural': '云扬 - 男声，新闻播报',
    'zh-CN-XiaochenNeural': '晓辰 - 女声，温暖治愈',
    'zh-CN-XiaohanNeural': '晓涵 - 女声，严肃正式（支持10种情感）',
    'zh-CN-XiaomengNeural': '晓梦 - 女声，可爱甜美',
    'zh-CN-XiaomoNeural': '晓墨 - 女声，故事讲述（支持12种情感）',
    'zh-CN-XiaoqiuNeural': '晓秋 - 女声，成熟知性',
    'zh-CN-XiaoruiNeural': '晓睿 - 女声，清晰标准',
    'zh-CN-XiaoshuangNeural': '晓双 - 女声，儿童故事',
    'zh-CN-XiaoxuanNeural': '晓萱 - 女声，温柔细腻（支持10种情感）',
    'zh-CN-XiaoyanNeural': '晓颜 - 女声，新闻播报',
    'zh-CN-XiaoyouNeural': '晓悠 - 女声，儿童声音',
    'zh-CN-XiaozhenNeural': '晓甄 - 女声，温暖亲切',
}

# 语音支持的情感风格映射
VOICE_EMOTIONS = {
    'zh-CN-XiaoxiaoNeural': {
        'affectionate': '亲切 - 温暖的关怀语气',
        'angry': '愤怒 - 生气、不满的语气',
        'assistant': '助手 - 数字助理的专业语气',
        'calm': '平静 - 沉着冷静的语气',
        'chat': '聊天 - 轻松随意的聊天语气',
        'cheerful': '开心 - 积极愉快的语气',
        'customerservice': '客服 - 友好的客户服务语气',
        'disgruntled': '不满 - 抱怨不满的语气',
        'fearful': '恐惧 - 害怕紧张的语气',
        'gentle': '温柔 - 柔和温和的语气',
        'lyrical': '抒情 - 优美感性的语气',
        'newscast': '新闻 - 正式的新闻播报语气',
        'poetry-reading': '诗歌 - 诗歌朗诵的语气',
        'sad': '悲伤 - 伤心难过的语气',
        'serious': '严肃 - 认真严肃的语气',
        'sorry': '抱歉 - 歉意的语气',
        'whisper': '耳语 - 轻声细语的语气',
    },
    'zh-CN-YunxiNeural': {
        'angry': '愤怒',
        'assistant': '助手',
        'chat': '聊天',
        'cheerful': '开心',
        'depressed': '沮丧 - 低落消沉的语气',
        'disgruntled': '不满',
        'embarrassed': '尴尬 - 不好意思的语气',
        'fearful': '恐惧',
        'narration-relaxed': '叙述(轻松) - 轻松舒适的叙述语气',
        'newscast': '新闻',
        'sad': '悲伤',
        'serious': '严肃',
    },
    'zh-CN-YunjianNeural': {
        'angry': '愤怒',
        'cheerful': '开心',
        'depressed': '沮丧',
        'disgruntled': '不满',
        'narration-relaxed': '叙述(轻松)',
        'serious': '严肃',
    },
    'zh-CN-XiaomoNeural': {
        'affectionate': '亲切',
        'angry': '愤怒',
        'calm': '平静',
        'cheerful': '开心',
        'depressed': '沮丧',
        'disgruntled': '不满',
        'embarrassed': '尴尬',
        'envious': '羡慕 - 嫉妒羡慕的语气',
        'fearful': '恐惧',
        'gentle': '温柔',
        'sad': '悲伤',
        'serious': '严肃',
    },
    'zh-CN-XiaohanNeural': {
        'affectionate': '亲切',
        'angry': '愤怒',
        'calm': '平静',
        'cheerful': '开心',
        'disgruntled': '不满',
        'embarrassed': '尴尬',
        'fearful': '恐惧',
        'gentle': '温柔',
        'sad': '悲伤',
        'serious': '严肃',
    },
    'zh-CN-XiaoxuanNeural': {
        'angry': '愤怒',
        'calm': '平静',
        'cheerful': '开心',
        'depressed': '沮丧',
        'disgruntled': '不满',
        'embarrassed': '尴尬',
        'fearful': '恐惧',
        'gentle': '温柔',
        'sad': '悲伤',
        'serious': '严肃',
    },
    'zh-CN-XiaoyiNeural': {
        'affectionate': '亲切',
        'angry': '愤怒',
        'cheerful': '开心',
        'disgruntled': '不满',
        'embarrassed': '尴尬',
        'fearful': '恐惧',
        'gentle': '温柔',
        'sad': '悲伤',
        'serious': '严肃',
    },
}

# 情感预设（快捷方式）- 自动选择最佳 语音+情感 组合
EMOTION_PRESETS = {
    'happy': {'voice': 'zh-CN-XiaoxiaoNeural', 'style': 'cheerful', 'degree': 1.5,
              'desc': '开心快乐 - 积极阳光的语气'},
    'sad': {'voice': 'zh-CN-XiaoxiaoNeural', 'style': 'sad', 'degree': 1.5,
            'desc': '伤心难过 - 低沉忧伤的语气'},
    'angry': {'voice': 'zh-CN-YunxiNeural', 'style': 'angry', 'degree': 1.5,
              'desc': '愤怒生气 - 激动不满的语气'},
    'gentle': {'voice': 'zh-CN-XiaoxiaoNeural', 'style': 'gentle', 'degree': 1.2,
               'desc': '温柔 - 柔和亲切的语气'},
    'serious': {'voice': 'zh-CN-YunjianNeural', 'style': 'serious', 'degree': 1.3,
                'desc': '严肃 - 正式认真的语气'},
    'story': {'voice': 'zh-CN-XiaomoNeural', 'style': 'calm', 'degree': 1.0,
              'desc': '讲故事 - 娓娓道来的叙述语气'},
    'news': {'voice': 'zh-CN-XiaoxiaoNeural', 'style': 'newscast', 'degree': 1.0,
             'desc': '新闻播报 - 专业播报语气'},
    'whisper': {'voice': 'zh-CN-XiaoxiaoNeural', 'style': 'whisper', 'degree': 1.0,
                'desc': '耳语 - 轻声细语'},
    'poetry': {'voice': 'zh-CN-XiaoxiaoNeural', 'style': 'poetry-reading', 'degree': 1.2,
               'desc': '诗歌朗诵 - 抒情朗诵'},
    'chat': {'voice': 'zh-CN-YunxiNeural', 'style': 'chat', 'degree': 1.0,
             'desc': '日常聊天 - 轻松随意'},
    'calm': {'voice': 'zh-CN-XiaoxiaoNeural', 'style': 'calm', 'degree': 1.0,
             'desc': '平静 - 沉着冷静'},
    'lyrical': {'voice': 'zh-CN-XiaoxiaoNeural', 'style': 'lyrical', 'degree': 1.3,
                'desc': '抒情 - 优美感性'},
}


def read_text_file(file_path: str) -> str:
    """读取文本文件"""
    try:
        # 尝试不同的编码
        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-16']

        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    content = f.read().strip()
                    if content:
                        logger.info(f"成功读取文件 (编码: {encoding}): {file_path}")
                        return content
            except (UnicodeDecodeError, UnicodeError):
                continue

        logger.error(f"无法使用常见编码读取文件: {file_path}")
        return None

    except FileNotFoundError:
        logger.error(f"文件不存在: {file_path}")
        return None
    except Exception as e:
        logger.error(f"读取文件失败: {e}")
        return None


def validate_emotion(voice: str, emotion: str) -> bool:
    """验证语音是否支持指定的情感风格"""
    if voice not in VOICE_EMOTIONS:
        return False
    return emotion in VOICE_EMOTIONS[voice]


def get_supported_emotions(voice: str) -> dict:
    """获取语音支持的情感列表"""
    return VOICE_EMOTIONS.get(voice, {})


async def generate_audio(
    text: str,
    output_audio: str,
    output_subtitle: str = None,
    voice: str = "zh-CN-XiaoxiaoNeural",
    rate: str = "+0%",
    volume: str = "+0%",
    pitch: str = "+0Hz",
    emotion: str = None,
    emotion_degree: float = 1.0,
):
    """生成音频和字幕

    Args:
        text: 要转换的文本
        output_audio: 输出音频路径
        output_subtitle: 输出字幕路径
        voice: 语音名称
        rate: 语速 (如 +10%, -20%)
        volume: 音量 (如 +10%, -20%)
        pitch: 音调 (如 +50Hz, -50Hz)
        emotion: 情感风格名称 (如 cheerful, sad, angry)
        emotion_degree: 情感强度 (0.01-2.0, 默认1.0, 越高越强烈)
    """
    try:
        logger.info(f"开始生成音频...")
        logger.info(f"  语音: {voice}")
        logger.info(f"  语速: {rate}")
        logger.info(f"  音量: {volume}")
        logger.info(f"  音调: {pitch}")
        if emotion:
            logger.info(f"  情感: {emotion} (强度: {emotion_degree})")

        # 创建输出目录
        os.makedirs(os.path.dirname(output_audio) or '.', exist_ok=True)

        # 根据是否有情感选择不同的生成方式
        if emotion:
            # 使用带情感的 SSML 生成
            success = await _generate_with_emotion(
                text, output_audio, output_subtitle,
                voice, rate, volume, pitch, emotion, emotion_degree
            )
        else:
            # 使用标准方式生成
            success = await _generate_standard(
                text, output_audio, output_subtitle,
                voice, rate, volume, pitch
            )

        return success

    except Exception as e:
        logger.error(f"生成音频失败: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        return False


async def _generate_standard(text, output_audio, output_subtitle,
                             voice, rate, volume, pitch):
    """标准模式生成（无情感）"""
    communicate = edge_tts.Communicate(
        text, voice, rate=rate, volume=volume, pitch=pitch
    )

    submaker = edge_tts.SubMaker()

    with open(output_audio, "wb") as audio_file:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_file.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                submaker.feed(chunk)

    logger.info(f"音频生成成功: {output_audio}")

    if output_subtitle:
        srt_content = submaker.get_srt()
        with open(output_subtitle, "w", encoding="utf-8") as subtitle_file:
            subtitle_file.write(srt_content)
        logger.info(f"字幕生成成功: {output_subtitle}")

    return True


async def _generate_with_emotion(text, output_audio, output_subtitle,
                                 voice, rate, volume, pitch,
                                 emotion, emotion_degree):
    """带情感的语音生成

    Edge TTS 免费端点不支持 SSML mstts:express-as 标签，
    因此通过调整 rate/pitch/volume 参数来模拟不同情感效果。
    """
    # 限制 emotion_degree 范围
    emotion_degree = max(0.01, min(2.0, emotion_degree))

    return await _generate_with_prosody_emotion(
        text, output_audio, output_subtitle,
        voice, rate, volume, pitch, emotion, emotion_degree
    )


# 情感 -> rate/pitch/volume 模拟参数映射
EMOTION_PROSODY_MAP = {
    'cheerful':     {'rate': '+8%',  'pitch': '+15Hz', 'volume': '+5%'},
    'calm':         {'rate': '-10%', 'pitch': '-5Hz',  'volume': '-5%'},
    'sad':          {'rate': '-15%', 'pitch': '-20Hz', 'volume': '-10%'},
    'angry':        {'rate': '+12%', 'pitch': '+10Hz', 'volume': '+15%'},
    'gentle':       {'rate': '-8%',  'pitch': '+5Hz',  'volume': '-8%'},
    'serious':      {'rate': '-5%',  'pitch': '-10Hz', 'volume': '+0%'},
    'fearful':      {'rate': '+5%',  'pitch': '+20Hz', 'volume': '-15%'},
    'newscast':     {'rate': '+3%',  'pitch': '-5Hz',  'volume': '+5%'},
    'whisper':      {'rate': '-12%', 'pitch': '-10Hz', 'volume': '-20%'},
    'lyrical':      {'rate': '-10%', 'pitch': '+10Hz', 'volume': '-3%'},
    'affectionate': {'rate': '-8%',  'pitch': '+8Hz',  'volume': '-5%'},
    'depressed':    {'rate': '-18%', 'pitch': '-25Hz', 'volume': '-15%'},
    'embarrassed':  {'rate': '-5%',  'pitch': '+5Hz',  'volume': '-10%'},
    'envious':      {'rate': '+3%',  'pitch': '+5Hz',  'volume': '+0%'},
    'disgruntled':  {'rate': '+5%',  'pitch': '-8Hz',  'volume': '+8%'},
    'chat':         {'rate': '+5%',  'pitch': '+5Hz',  'volume': '+0%'},
    'poetry-reading': {'rate': '-15%', 'pitch': '+8Hz', 'volume': '+0%'},
    'narration-relaxed': {'rate': '-8%', 'pitch': '-3Hz', 'volume': '-3%'},
    'sorry':        {'rate': '-10%', 'pitch': '-8Hz',  'volume': '-8%'},
    'assistant':    {'rate': '+0%',  'pitch': '+3Hz',  'volume': '+0%'},
    'customerservice': {'rate': '+0%', 'pitch': '+5Hz', 'volume': '+0%'},
}


def _apply_prosody_offset(base: str, offset: str) -> str:
    """合并 prosody 参数（如 base='+10%', offset='-5%' -> '+5%'）"""
    import re
    # 解析 base
    m_base = re.match(r'^([+-]?)(\d+)(%|Hz)$', base)
    m_off = re.match(r'^([+-]?)(\d+)(%|Hz)$', offset)
    if not m_base or not m_off:
        return base

    unit = m_base.group(3)
    val_base = int(m_base.group(2)) * (1 if m_base.group(1) != '-' else -1)
    val_off = int(m_off.group(2)) * (1 if m_off.group(1) != '-' else -1)
    total = val_base + val_off
    sign = '+' if total >= 0 else '-'
    return f"{sign}{abs(total)}{unit}"


async def _generate_with_prosody_emotion(text, output_audio, output_subtitle,
                                         voice, rate, volume, pitch,
                                         emotion, emotion_degree):
    """通过调整 rate/pitch/volume 模拟情感效果（回退方案）"""
    prosody = EMOTION_PROSODY_MAP.get(emotion, {})
    if not prosody:
        logger.warning(f"无 '{emotion}' 的语调模拟参数，使用默认值")
        return await _generate_standard(
            text, output_audio, output_subtitle, voice, rate, volume, pitch
        )

    # 根据 emotion_degree 缩放偏移量
    import re
    def scale_param(param_str, degree):
        m = re.match(r'^([+-]?)(\d+)(%|Hz)$', param_str)
        if not m:
            return param_str
        val = int(m.group(2)) * (1 if m.group(1) != '-' else -1)
        scaled = int(val * degree)
        sign = '+' if scaled >= 0 else '-'
        return f"{sign}{abs(scaled)}{m.group(3)}"

    emo_rate = scale_param(prosody['rate'], emotion_degree)
    emo_pitch = scale_param(prosody['pitch'], emotion_degree)
    emo_volume = scale_param(prosody['volume'], emotion_degree)

    # 合并用户设置和情感模拟
    final_rate = _apply_prosody_offset(rate, emo_rate)
    final_pitch = _apply_prosody_offset(pitch, emo_pitch)
    final_volume = _apply_prosody_offset(volume, emo_volume)

    logger.info(
        f"语调模拟模式: rate={final_rate}, pitch={final_pitch}, volume={final_volume}"
    )

    return await _generate_standard(
        text, output_audio, output_subtitle,
        voice, final_rate, final_volume, final_pitch
    )


def list_emotions():
    """列出所有可用的情感风格"""
    print("\n" + "="*80)
    print("情感预设 (快捷方式，自动选择最佳语音):")
    print("="*80)
    for preset_name, preset_info in EMOTION_PRESETS.items():
        print(f"  --emotion {preset_name:<12}  {preset_info['desc']}")
        print(f"  {'':>24}  (语音: {preset_info['voice']}, "
              f"风格: {preset_info['style']}, 强度: {preset_info['degree']})")

    print("\n" + "="*80)
    print("各语音支持的原生情感风格 (SSML):")
    print("="*80)
    for voice, emotions in VOICE_EMOTIONS.items():
        voice_desc = POPULAR_VOICES.get(voice, voice)
        print(f"\n  {voice}")
        print(f"  {voice_desc}")
        print(f"  支持的情感:")
        for emo_name, emo_desc in emotions.items():
            print(f"    --emotion {emo_name:<20}  {emo_desc}")

    print("\n" + "="*80)
    print("情感强度 (--emotion-degree):")
    print("="*80)
    print("  0.01 - 0.5   轻微   适合含蓄的情感表达")
    print("  0.5  - 1.0   适中   自然的情感表达（默认 1.0）")
    print("  1.0  - 1.5   强烈   明显的情感表达")
    print("  1.5  - 2.0   非常强 夸张的情感表达")

    print("\n" + "="*80)
    print("使用示例:")
    print("="*80)
    print("  # 使用预设")
    print("  python text_to_audio.py input.txt --emotion happy")
    print("  python text_to_audio.py input.txt --emotion story")
    print("")
    print("  # 指定语音 + 情感")
    print("  python text_to_audio.py input.txt -v zh-CN-XiaoxiaoNeural --emotion cheerful")
    print("")
    print("  # 调整情感强度")
    print("  python text_to_audio.py input.txt --emotion sad --emotion-degree 2.0")
    print("="*80 + "\n")


async def list_all_voices():
    """列出所有可用语音"""
    try:
        logger.info("正在获取语音列表...")
        voices = await edge_tts.list_voices()

        # 按语言分组
        chinese_voices = [v for v in voices if v['Locale'].startswith('zh')]

        print("\n" + "="*80)
        print("常用中文语音 (* 表示支持情感风格):")
        print("="*80)
        for voice_id, desc in POPULAR_VOICES.items():
            emotion_mark = " *" if voice_id in VOICE_EMOTIONS else "  "
            print(f" {emotion_mark} {voice_id:<30} - {desc}")

        print("\n" + "="*80)
        print(f"所有中文语音 (共 {len(chinese_voices)} 个):")
        print("="*80)
        for voice in chinese_voices:
            locale = voice['Locale']
            name = voice['ShortName']
            gender = voice.get('Gender', 'Unknown')
            friendly_name = voice.get('FriendlyName', name)
            emotion_mark = " *" if name in VOICE_EMOTIONS else "  "
            print(f" {emotion_mark} {name:<35} [{locale}] {gender:6} - {friendly_name}")

        print("\n" + "="*80)
        print(f"提示: * 标记的语音支持 --emotion 参数")
        print(f"提示: 使用 -v 参数指定语音，例如: -v {list(POPULAR_VOICES.keys())[0]}")
        print(f"提示: 使用 --list-emotions 查看所有可用情感")
        print("="*80 + "\n")

    except Exception as e:
        logger.error(f"获取语音列表失败: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='文本转音频工具 - 使用Edge TTS将文本文件转换为音频（支持情感风格）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s input.txt                              # 基础用法
  %(prog)s input.txt -o output.mp3                # 指定输出文件
  %(prog)s input.txt -v zh-CN-YunxiNeural         # 使用男声
  %(prog)s input.txt --emotion happy              # 开心情感（自动选择语音）
  %(prog)s input.txt --emotion cheerful           # 直接使用SSML情感风格
  %(prog)s input.txt --emotion sad --emotion-degree 2.0  # 强烈悲伤
  %(prog)s input.txt --rate +20%% --volume +10%%  # 加快语速并提高音量
  %(prog)s --list-voices                          # 列出所有可用语音
  %(prog)s --list-emotions                        # 列出所有可用情感
        """
    )

    parser.add_argument(
        'input_file',
        nargs='?',
        help='输入文本文件路径 (支持 .txt, .md 等文本格式)'
    )

    parser.add_argument(
        '-o', '--output',
        help='输出音频文件路径 (默认: 输入文件名.mp3)'
    )

    parser.add_argument(
        '-s', '--subtitle',
        help='输出字幕文件路径 (默认: 输入文件名.srt)'
    )

    parser.add_argument(
        '-v', '--voice',
        default=None,
        help='语音名称 (默认: zh-CN-XiaoxiaoNeural，使用情感预设时自动选择)'
    )

    parser.add_argument(
        '-e', '--emotion',
        help=('情感风格。可使用预设(happy/sad/angry/gentle/serious/story/news/'
              'whisper/poetry/chat/calm/lyrical)或SSML风格(cheerful/sad/angry'
              '/calm/gentle等)。使用 --list-emotions 查看全部')
    )

    parser.add_argument(
        '--emotion-degree',
        type=float,
        default=None,
        help='情感强度 (0.01-2.0，默认1.0。越高情感越强烈)'
    )

    parser.add_argument(
        '--rate',
        default='+0%',
        help='语速调整 (如: +20%% 加快, -20%% 减慢, 默认: +0%%)'
    )

    parser.add_argument(
        '--volume',
        default='+0%',
        help='音量调整 (如: +20%% 提高, -20%% 降低, 默认: +0%%)'
    )

    parser.add_argument(
        '--pitch',
        default='+0Hz',
        help='音调调整 (如: +50Hz 提高, -50Hz 降低, 默认: +0Hz)'
    )

    parser.add_argument(
        '--list-voices',
        action='store_true',
        help='列出所有可用的语音'
    )

    parser.add_argument(
        '--list-emotions',
        action='store_true',
        help='列出所有可用的情感风格'
    )

    parser.add_argument(
        '--no-subtitle',
        action='store_true',
        help='不生成字幕文件'
    )

    args = parser.parse_args()

    # 列出语音
    if args.list_voices:
        asyncio.run(list_all_voices())
        return

    # 列出情感
    if args.list_emotions:
        list_emotions()
        return

    # 检查输入文件
    if not args.input_file:
        parser.print_help()
        print("\n错误: 请指定输入文件")
        sys.exit(1)

    if not os.path.exists(args.input_file):
        logger.error(f"输入文件不存在: {args.input_file}")
        sys.exit(1)

    # 读取文本
    text = read_text_file(args.input_file)
    if not text:
        logger.error("文本内容为空或读取失败")
        sys.exit(1)

    logger.info(f"文本长度: {len(text)} 字符")
    logger.info(f"文本预览: {text[:100]}...")

    # 处理情感设置
    voice = args.voice
    emotion = args.emotion
    emotion_degree = args.emotion_degree

    if emotion and emotion in EMOTION_PRESETS:
        # 使用情感预设
        preset = EMOTION_PRESETS[emotion]
        if not voice:
            voice = preset['voice']
        emotion = preset['style']  # 转换为实际 SSML style
        if emotion_degree is None:
            emotion_degree = preset['degree']
        logger.info(f"使用情感预设: {args.emotion} -> "
                     f"语音={voice}, 风格={emotion}, 强度={emotion_degree}")

    # 默认值
    if not voice:
        voice = 'zh-CN-XiaoxiaoNeural'
    if emotion_degree is None:
        emotion_degree = 1.0

    # 生成输出路径
    input_path = Path(args.input_file)

    if args.output:
        output_audio = args.output
    else:
        output_audio = str(input_path.with_suffix('.mp3'))

    if args.no_subtitle:
        output_subtitle = None
    elif args.subtitle:
        output_subtitle = args.subtitle
    else:
        output_subtitle = str(input_path.with_suffix('.srt'))

    # 生成音频
    success = asyncio.run(
        generate_audio(
            text=text,
            output_audio=output_audio,
            output_subtitle=output_subtitle,
            voice=voice,
            rate=args.rate,
            volume=args.volume,
            pitch=args.pitch,
            emotion=emotion,
            emotion_degree=emotion_degree,
        )
    )

    if success:
        print("\n" + "="*80)
        print("转换成功!")
        print("="*80)
        print(f"音频文件: {output_audio}")
        if output_subtitle:
            print(f"字幕文件: {output_subtitle}")
        if args.emotion:
            print(f"情感风格: {args.emotion} (强度: {emotion_degree})")

        # 获取文件大小
        audio_size = os.path.getsize(output_audio) / 1024 / 1024
        print(f"文件大小: {audio_size:.2f} MB")
        print("="*80)
        sys.exit(0)
    else:
        logger.error("转换失败")
        sys.exit(1)


if __name__ == '__main__':
    main()
