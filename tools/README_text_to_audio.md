# 文本转音频工具使用指南

这是一个基于 Edge TTS 的文本转音频命令行工具，可以将文本文件快速转换为高质量的语音音频。

## 功能特点

- ✅ **高质量语音** - 使用微软 Edge TTS 引擎，支持多种自然真实的中文语音
- ✅ **自动生成字幕** - 同时生成带时间轴的 SRT 字幕文件
- ✅ **灵活调整** - 支持调整语速、音量、音调
- ✅ **多种语音** - 支持 15+ 种常用中文语音，男声女声任选
- ✅ **简单易用** - 命令行操作，一行命令搞定

## 安装依赖

```bash
# 确保安装了 edge-tts
pip install edge-tts
```

## 基础用法

### 1. 最简单的用法

```bash
python text_to_audio.py sample_text.txt
```

这将生成:
- `sample_text.mp3` - 音频文件
- `sample_text.srt` - 字幕文件

### 2. 指定输出路径

```bash
python text_to_audio.py input.txt -o output/my_audio.mp3
```

### 3. 只生成音频，不生成字幕

```bash
python text_to_audio.py input.txt --no-subtitle
```

## 进阶用法

### 选择不同的语音

```bash
# 使用男声
python text_to_audio.py input.txt -v zh-CN-YunxiNeural

# 使用成熟男声
python text_to_audio.py input.txt -v zh-CN-YunjianNeural

# 使用活泼女声
python text_to_audio.py input.txt -v zh-CN-XiaoyiNeural
```

### 调整语速

```bash
# 加快 20%
python text_to_audio.py input.txt --rate +20%

# 减慢 20%
python text_to_audio.py input.txt --rate -20%

# 正常速度
python text_to_audio.py input.txt --rate +0%
```

### 调整音量

```bash
# 提高音量 20%
python text_to_audio.py input.txt --volume +20%

# 降低音量 20%
python text_to_audio.py input.txt --volume -20%
```

### 调整音调

```bash
# 提高音调
python text_to_audio.py input.txt --pitch +50Hz

# 降低音调
python text_to_audio.py input.txt --pitch -50Hz
```

### 组合使用

```bash
# 使用男声，加快语速，提高音量
python text_to_audio.py input.txt \
    -v zh-CN-YunxiNeural \
    --rate +15% \
    --volume +10%
```

## 常用语音列表

| 语音名称 | 性别 | 特点 | 适用场景 |
|---------|------|------|---------|
| zh-CN-XiaoxiaoNeural | 女 | 温柔亲切（推荐） | 通用、有声书 |
| zh-CN-YunxiNeural | 男 | 沉稳自然 | 播客、讲解 |
| zh-CN-YunjianNeural | 男 | 成熟稳重 | 新闻、纪录片 |
| zh-CN-XiaoyiNeural | 女 | 清新活泼 | 故事、轻松内容 |
| zh-CN-YunyangNeural | 男 | 新闻播报 | 正式播报 |
| zh-CN-XiaomengNeural | 女 | 可爱甜美 | 儿童内容 |
| zh-CN-XiaomoNeural | 女 | 故事讲述 | 有声书、故事 |

查看完整语音列表:

```bash
python text_to_audio.py --list-voices
```

## 支持的文本格式

- `.txt` - 纯文本文件
- `.md` - Markdown 文件
- 其他文本格式

工具会自动检测文件编码（UTF-8, GBK, GB2312, UTF-16）。

## 实用示例

### 示例 1: 制作有声书

```bash
# 使用温柔女声，略微减慢语速
python text_to_audio.py book_chapter1.txt \
    -v zh-CN-XiaoxiaoNeural \
    --rate -5% \
    -o audiobook/chapter1.mp3
```

### 示例 2: 制作播客

```bash
# 使用男声，正常语速
python text_to_audio.py podcast_script.txt \
    -v zh-CN-YunxiNeural \
    --rate +0% \
    -o podcast/episode01.mp3
```

### 示例 3: 制作新闻播报

```bash
# 使用新闻播报语音
python text_to_audio.py news.txt \
    -v zh-CN-YunyangNeural \
    --rate +5% \
    -o news/daily_news.mp3
```

### 示例 4: 批量转换

创建批处理脚本 `batch_convert.sh`:

```bash
#!/bin/bash

# 批量转换 texts 目录下的所有文本文件
for file in texts/*.txt; do
    echo "Converting $file..."
    python text_to_audio.py "$file" \
        -v zh-CN-XiaoxiaoNeural \
        -o "output/$(basename "$file" .txt).mp3"
done
```

## 故障排除

### 问题 1: 没有声音或音频损坏

**解决方案:** 检查网络连接，Edge TTS 需要联网使用。

### 问题 2: 编码错误

**解决方案:** 确保文本文件使用 UTF-8 编码保存。

### 问题 3: 生成速度慢

**原因:** Edge TTS 需要实时联网生成，速度取决于网络状况。

### 问题 4: 某些文字发音不准

**解决方案:** 可以使用项目中的 `pronunciation_fixes.json` 功能来修正多音字。

## 高级功能

如果需要更高级的功能（如发音修正、情感控制等），可以直接使用项目中的 `edge_tts_py.py` 模块：

```python
from edge_tts_py import generate_speech_for_book_review

audio_path, subtitle_path = generate_speech_for_book_review(
    text_content="你的文本内容",
    output_audio_path="output.mp3",
    output_subtitle_path="output.srt",
    voice="zh-CN-XiaoxiaoNeural",
    use_pronunciation_fixes=True  # 启用发音修正
)
```

## 性能说明

- 生成速度: 约为 1-2x 实时速度（即 1 分钟音频需要 30-60 秒生成）
- 音频质量: 192kbps MP3
- 文件大小: 约 1.5MB / 分钟

## 相关文档

- Edge TTS 官方文档: https://github.com/rany2/edge-tts
- 项目主 README: ../README.md
- API 文档: ../API_DOCUMENTATION.md

## 技术支持

如有问题，请查看项目主文档或提交 Issue。
