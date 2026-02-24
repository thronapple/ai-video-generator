# AI Video Generator

**中文** | [English](README_EN.md)

书评短视频自动化生成工具 — 基于 Pipeline 架构的 AI 驱动视频生成系统。

输入文本脚本、图片素材和音频，自动合成带字幕、背景音乐、转场特效的短视频。支持多种 AI 服务商进行内容生成与智能素材提取。

## 功能特性

- **Pipeline 架构**：模块化阶段处理（音频 → 字幕 → BGM → 视频合成），可灵活组合与扩展
- **多 AI 服务商**：集成 OpenAI、Anthropic Claude、Google Gemini、Imagen、即梦等，用于脚本生成与图片创作
- **智能字幕**：支持逐字高亮（卡拉OK效果）、现代短视频风格、多种生成器（estimate / aeneas / whisper）
- **智能 BGM**：节拍检测、自动音量调节、按内容领域推荐背景音乐
- **AI 片段提取**：基于视觉语言模型（SmolVLM2）和语音识别（FunClip）的智能高光片段检测
- **领域适配**：自动识别内容领域（科技 / 游戏 / 历史 / 教育 / 娱乐 / 书评），应用对应视觉风格和特效
- **视觉特效系统**：转场动画、域级特效（vintage / cyberpunk / neon / glitch）、章节检测
- **Web 管理界面**：基于 Flask + SocketIO 的项目管理、实时进度推送、素材上传与预览

## 系统要求

- Python 3.8+
- [FFmpeg](https://ffmpeg.org/download.html)（必须安装并加入 PATH）
- GPU（可选，用于 AI 片段提取的智能提取器）

## 快速开始

### 1. 安装依赖

```bash
pip install moviepy numpy Pillow pydub edge-tts pysubs2 flask flask-socketio psutil chardet fuzzywuzzy
```

AI 功能（按需安装）：

```bash
pip install openai anthropic google-generativeai
```

智能提取器（需要 GPU）：

```bash
pip install torch librosa
```

### 2. 配置

复制并编辑配置文件：

```bash
cp .env.example .env          # 填写 API Key
cp ai_config.example.json ai_config.json  # 配置 AI 服务商
```

主要配置项在 `config.json`：

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `video_width` / `video_height` | 视频分辨率 | 1920 × 1080 |
| `fps` | 帧率 | 30 |
| `use_edge_tts` | 启用 Edge TTS 语音合成 | false |
| `tts_voice` | TTS 语音模型 | zh-CN-XiaoxiaoNeural |
| `subtitle_generator` | 字幕生成器 | hybrid |
| `use_karaoke_subtitle` | 卡拉OK逐字高亮 | true |
| `use_bgm` | 启用背景音乐 | true |
| `bgm_volume` | BGM 音量 | 0.20 |
| `use_transitions` | 启用转场效果 | true |
| `use_ai_generation` | 启用 AI 内容生成 | false |

### 3. 运行

**Web 界面**（推荐）：

```bash
python app.py
# 访问 http://localhost:5000
```

**命令行**：

```bash
python main.py
```

**Python API**：

```python
from main import generate_video_from_project

result = generate_video_from_project(project_config, progress_callback)
```

## 项目结构

```
├── main.py                  # CLI 入口
├── app.py                   # Web 服务器（Flask + SocketIO）
├── pipeline_main.py         # Pipeline 编排
├── pipeline/                # Pipeline 核心
│   ├── base.py              #   PipelineStage / PipelineContext 基类
│   ├── audio_stage.py       #   音频处理阶段
│   ├── subtitle_stage.py    #   字幕生成阶段
│   ├── bgm_stage.py         #   BGM 集成阶段
│   ├── video_stage.py       #   视频合成阶段
│   └── clip_extraction_stage.py  # 片段提取阶段
├── smart_extractors/        # AI 片段提取器
│   ├── base.py              #   AIClipExtractor 抽象基类
│   ├── smolvlm_extractor.py #   视觉语言模型提取
│   ├── funclip_extractor.py #   语音识别提取
│   └── result_fusion.py     #   多提取器结果融合
├── container.py             # 依赖注入容器
├── models.py                # 数据模型定义
├── config.py                # 配置管理
├── exceptions.py            # 异常体系
├── video_processor.py       # 视频合成引擎（MoviePy）
├── effects_manager.py       # 特效与转场系统
├── effects_composer.py      # 特效组合器
├── ai_content_generator.py  # 多 AI 服务商内容生成
├── subtitle_generator.py    # 字幕生成与样式
├── audio_processor.py       # 音频处理
├── smart_audio_processor.py # 智能 BGM 处理
├── clip_extractor.py        # 视频高光检测
├── enhanced_domain_adapter.py  # 领域检测与适配
├── web_interface.py         # Web 适配层
├── tools/                   # 独立工具集
│   ├── text_to_audio.py     #   文本转语音
│   ├── video_downloader.py  #   视频下载
│   ├── burn_subtitle.py     #   字幕烧录
│   ├── extract_bgm.py       #   BGM 提取
│   └── video_to_subtitle.py #   视频转字幕
├── tests/                   # 测试套件
├── config.json              # 主配置文件
├── ai_config.example.json   # AI 配置模板
└── clip_extraction_config.json  # 片段提取配置
```

## 工作流程

```
输入素材 (文本 + 图片 + 音频)
        │
        ▼
  ┌─────────────┐
  │  配置验证    │
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │  音频处理    │  Edge TTS 语音合成 / 加载已有音频
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │  字幕生成    │  音频对齐、卡拉OK高亮、现代样式
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │  BGM 集成    │  智能选曲、节拍分析、音量混合
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │  视频合成    │  图片拼接、转场特效、字幕烧录、最终导出
  └──────┬──────┘
         ▼
   输出视频 (.mp4)
```

## 测试

```bash
# 运行全部测试
python -m pytest tests/ -v

# 按类别运行
python -m pytest tests/unit/
python -m pytest tests/integration/
python -m pytest tests/smart_extractors/

# 运行单个测试
python -m pytest tests/test_container.py -v

# 快速功能验证
python main.py
```

## 配置文件说明

| 文件 | 用途 |
|------|------|
| `config.json` | 主配置：视频参数、音频设置、字幕样式、特效开关 |
| `ai_config.json` | AI 服务商密钥与模型配置（gitignored） |
| `clip_extraction_config.json` | 智能提取器设置、VRAM 预算、质量预设 |
| `effects/configs/effects_config.json` | 特效定义与领域映射 |
| `.env` | 环境变量：API Key（gitignored） |

## License

MIT
