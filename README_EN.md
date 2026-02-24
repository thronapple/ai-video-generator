# AI Video Generator

[中文](README.md) | **English**

An automated book review short video generation tool — an AI-driven video production system built on a Pipeline architecture.

Input text scripts, image assets, and audio to automatically compose short videos with subtitles, background music, transitions, and visual effects. Supports multiple AI providers for content generation and intelligent material extraction.

## Features

- **Pipeline Architecture**: Modular stage processing (Audio → Subtitle → BGM → Video Composition) with flexible combination and extension
- **Multi AI Providers**: Integrated with OpenAI, Anthropic Claude, Google Gemini, Imagen, Jimeng, etc. for script generation and image creation
- **Smart Subtitles**: Word-by-word highlighting (karaoke effect), modern short video styles, multiple generators (estimate / aeneas / whisper)
- **Smart BGM**: Beat detection, automatic volume adjustment, domain-based background music recommendation
- **AI Clip Extraction**: Intelligent highlight detection based on Vision-Language Models (SmolVLM2) and speech recognition (FunClip)
- **Domain Adaptation**: Auto-detects content domains (tech / gaming / history / education / entertainment / book review) and applies corresponding visual styles and effects
- **Visual Effects System**: Transition animations, domain-level effects (vintage / cyberpunk / neon / glitch), chapter detection
- **Web Management Interface**: Project management via Flask + SocketIO with real-time progress updates, material upload, and preview

## System Requirements

- Python 3.8+
- [FFmpeg](https://ffmpeg.org/download.html) (must be installed and added to PATH)
- GPU (optional, for AI-powered smart extractors)

## Quick Start

### 1. Install Dependencies

```bash
pip install moviepy numpy Pillow pydub edge-tts pysubs2 flask flask-socketio psutil chardet fuzzywuzzy
```

AI features (install as needed):

```bash
pip install openai anthropic google-generativeai
```

Smart extractors (requires GPU):

```bash
pip install torch librosa
```

### 2. Configuration

Copy and edit the configuration files:

```bash
cp .env.example .env          # Fill in API keys
cp ai_config.example.json ai_config.json  # Configure AI providers
```

Main settings are in `config.json`:

| Setting | Description | Default |
|---------|-------------|---------|
| `video_width` / `video_height` | Video resolution | 1920 × 1080 |
| `fps` | Frame rate | 30 |
| `use_edge_tts` | Enable Edge TTS speech synthesis | false |
| `tts_voice` | TTS voice model | zh-CN-XiaoxiaoNeural |
| `subtitle_generator` | Subtitle generator | hybrid |
| `use_karaoke_subtitle` | Karaoke word-by-word highlighting | true |
| `use_bgm` | Enable background music | true |
| `bgm_volume` | BGM volume | 0.20 |
| `use_transitions` | Enable transition effects | true |
| `use_ai_generation` | Enable AI content generation | false |

### 3. Run

**Web Interface** (recommended):

```bash
python app.py
# Visit http://localhost:5000
```

**Command Line**:

```bash
python main.py
```

**Python API**:

```python
from main import generate_video_from_project

result = generate_video_from_project(project_config, progress_callback)
```

## Project Structure

```
├── main.py                  # CLI entry point
├── app.py                   # Web server (Flask + SocketIO)
├── pipeline_main.py         # Pipeline orchestration
├── pipeline/                # Pipeline core
│   ├── base.py              #   PipelineStage / PipelineContext base classes
│   ├── audio_stage.py       #   Audio processing stage
│   ├── subtitle_stage.py    #   Subtitle generation stage
│   ├── bgm_stage.py         #   BGM integration stage
│   ├── video_stage.py       #   Video composition stage
│   └── clip_extraction_stage.py  # Clip extraction stage
├── smart_extractors/        # AI clip extractors
│   ├── base.py              #   AIClipExtractor abstract base class
│   ├── smolvlm_extractor.py #   Vision-Language Model extraction
│   ├── funclip_extractor.py #   Speech recognition extraction
│   └── result_fusion.py     #   Multi-extractor result fusion
├── container.py             # Dependency injection container
├── models.py                # Data model definitions
├── config.py                # Configuration management
├── exceptions.py            # Exception hierarchy
├── video_processor.py       # Video composition engine (MoviePy)
├── effects_manager.py       # Effects and transitions system
├── effects_composer.py      # Effects composer
├── ai_content_generator.py  # Multi-provider AI content generation
├── subtitle_generator.py    # Subtitle generation and styling
├── audio_processor.py       # Audio processing
├── smart_audio_processor.py # Smart BGM processing
├── clip_extractor.py        # Video highlight detection
├── enhanced_domain_adapter.py  # Domain detection and adaptation
├── web_interface.py         # Web adapter layer
├── tools/                   # Standalone utilities
│   ├── text_to_audio.py     #   Text-to-speech
│   ├── video_downloader.py  #   Video downloader
│   ├── burn_subtitle.py     #   Subtitle burning
│   ├── extract_bgm.py       #   BGM extraction
│   └── video_to_subtitle.py #   Video-to-subtitle
├── tests/                   # Test suite
├── config.json              # Main configuration file
├── ai_config.example.json   # AI configuration template
└── clip_extraction_config.json  # Clip extraction configuration
```

## Workflow

```
Input Materials (Text + Images + Audio)
        │
        ▼
  ┌─────────────┐
  │  Config      │
  │  Validation  │
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │  Audio       │  Edge TTS synthesis / load existing audio
  │  Processing  │
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │  Subtitle    │  Audio alignment, karaoke highlighting, modern styling
  │  Generation  │
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │  BGM         │  Smart track selection, beat analysis, volume mixing
  │  Integration │
  └──────┬──────┘
         ▼
  ┌─────────────┐
  │  Video       │  Image stitching, transition effects, subtitle burning,
  │  Composition │  final export
  └──────┬──────┘
         ▼
   Output Video (.mp4)
```

## Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run by category
python -m pytest tests/unit/
python -m pytest tests/integration/
python -m pytest tests/smart_extractors/

# Run a single test
python -m pytest tests/test_container.py -v

# Quick functional verification
python main.py
```

## Configuration Files

| File | Purpose |
|------|---------|
| `config.json` | Main config: video parameters, audio settings, subtitle styles, effect toggles |
| `ai_config.json` | AI provider keys and model configuration (gitignored) |
| `clip_extraction_config.json` | Smart extractor settings, VRAM budgets, quality presets |
| `effects/configs/effects_config.json` | Effect definitions and domain mappings |
| `.env` | Environment variables: API keys (gitignored) |

## License

MIT
