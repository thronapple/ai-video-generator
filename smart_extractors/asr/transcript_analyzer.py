#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
转录分析器模块
使用LLM分析转录文本，识别精彩时刻
支持API模式和本地模式
"""

import re
import json
import time
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from enum import Enum

# 导入HTTP客户端
try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

# 导入日志
try:
    from logger_config import get_logger
    logger = get_logger(__name__)
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


class LLMMode(Enum):
    """LLM模式"""
    API = "api"
    LOCAL = "local"


@dataclass
class AnalysisHighlight:
    """分析出的高光"""
    start_time: float
    end_time: float
    description: str
    category: str = "general"
    confidence: float = 0.8
    keywords: List[str] = None


@dataclass
class AnalysisResult:
    """分析结果"""
    highlights: List[AnalysisHighlight]
    summary: str
    topics: List[str]
    sentiment: str
    analysis_time: float
    metadata: Dict[str, Any] = None


class TranscriptAnalyzer:
    """
    转录分析器

    使用LLM分析转录文本，识别精彩时刻和关键内容
    支持API模式（Ollama/OpenAI兼容）和本地模式
    """

    # 默认配置
    DEFAULT_API_URL = "http://localhost:11434/api/generate"
    DEFAULT_API_MODEL = "qwen2.5:7b"
    DEFAULT_LOCAL_MODEL = "qwen2.5:3b"

    # 分析提示词模板
    ANALYSIS_PROMPT = """你是一个专业的视频内容分析师。请分析以下视频转录文本，找出其中的精彩时刻、重要内容和关键转折点。

转录文本（带时间戳）:
{transcript}

请以JSON格式返回分析结果，包含以下字段：
{{
    "highlights": [
        {{
            "start_time": 开始时间(秒),
            "end_time": 结束时间(秒),
            "description": "片段描述",
            "category": "类别(如: 精彩时刻/重要信息/转折点/搞笑/高潮)",
            "confidence": 置信度(0-1)
        }}
    ],
    "summary": "整体内容摘要",
    "topics": ["主题1", "主题2"],
    "sentiment": "整体情感基调(积极/中性/消极)"
}}

注意：
1. 时间必须精确到转录文本中的时间戳范围
2. 每个高光片段应该是独立的、有意义的内容
3. 置信度反映该片段作为精彩时刻的可能性
4. 只返回JSON，不要有其他文字"""

    def __init__(
        self,
        mode: LLMMode = LLMMode.API,
        api_url: str = None,
        api_model: str = None,
        local_model: str = None,
        timeout: int = 120
    ):
        """
        初始化转录分析器

        Args:
            mode: LLM模式
            api_url: API地址
            api_model: API模型名
            local_model: 本地模型名
            timeout: 请求超时(秒)
        """
        self.mode = mode
        self.api_url = api_url or self.DEFAULT_API_URL
        self.api_model = api_model or self.DEFAULT_API_MODEL
        self.local_model = local_model or self.DEFAULT_LOCAL_MODEL
        self.timeout = timeout

        # 本地模型实例
        self._local_llm = None

        logger.info(f"TranscriptAnalyzer初始化: mode={mode.value}, "
                    f"model={api_model if mode == LLMMode.API else local_model}")

    def analyze(
        self,
        transcript_text: str,
        segments: List[Dict] = None,
        custom_prompt: str = None
    ) -> AnalysisResult:
        """
        分析转录文本

        Args:
            transcript_text: 转录文本
            segments: 带时间戳的片段列表
            custom_prompt: 自定义提示词

        Returns:
            分析结果
        """
        start_time = time.time()

        # 准备带时间戳的转录文本
        if segments:
            formatted_transcript = self._format_segments(segments)
        else:
            formatted_transcript = transcript_text

        # 构建提示词
        prompt = custom_prompt or self.ANALYSIS_PROMPT
        full_prompt = prompt.format(transcript=formatted_transcript)

        # 调用LLM
        if self.mode == LLMMode.API:
            response = self._call_api(full_prompt)
        else:
            response = self._call_local(full_prompt)

        # 解析响应
        result = self._parse_response(response)

        result.analysis_time = time.time() - start_time
        result.metadata = {
            "mode": self.mode.value,
            "model": self.api_model if self.mode == LLMMode.API else self.local_model,
            "transcript_length": len(transcript_text)
        }

        logger.info(f"分析完成: {len(result.highlights)}个高光, "
                    f"耗时{result.analysis_time:.1f}s")

        return result

    def _format_segments(self, segments: List[Dict]) -> str:
        """格式化带时间戳的片段"""
        lines = []
        for seg in segments:
            start = seg.get('start_time', seg.get('start', 0))
            end = seg.get('end_time', seg.get('end', 0))
            text = seg.get('text', '')
            lines.append(f"[{start:.1f}s - {end:.1f}s]: {text}")
        return "\n".join(lines)

    def _call_api(self, prompt: str) -> str:
        """调用API"""
        if not REQUESTS_AVAILABLE:
            raise ImportError("requests未安装")

        try:
            # 检测API类型
            if "ollama" in self.api_url or "/api/generate" in self.api_url:
                return self._call_ollama_api(prompt)
            elif "openai" in self.api_url or "/v1/" in self.api_url:
                return self._call_openai_api(prompt)
            else:
                # 默认尝试Ollama格式
                return self._call_ollama_api(prompt)

        except Exception as e:
            logger.error(f"API调用失败: {e}")
            raise

    def _call_ollama_api(self, prompt: str) -> str:
        """调用Ollama API"""
        payload = {
            "model": self.api_model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 2048
            }
        }

        response = requests.post(
            self.api_url,
            json=payload,
            timeout=self.timeout
        )
        response.raise_for_status()

        result = response.json()
        return result.get("response", "")

    def _call_openai_api(self, prompt: str) -> str:
        """调用OpenAI兼容API"""
        headers = {
            "Content-Type": "application/json"
        }

        payload = {
            "model": self.api_model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.3,
            "max_tokens": 2048
        }

        response = requests.post(
            self.api_url,
            json=payload,
            headers=headers,
            timeout=self.timeout
        )
        response.raise_for_status()

        result = response.json()
        return result["choices"][0]["message"]["content"]

    def _call_local(self, prompt: str) -> str:
        """调用本地LLM"""
        try:
            # 尝试使用Ollama Python客户端
            try:
                import ollama
                response = ollama.generate(
                    model=self.local_model,
                    prompt=prompt,
                    options={"temperature": 0.3}
                )
                return response.get("response", "")
            except ImportError:
                pass

            # 回退到API调用
            logger.warning("ollama包未安装，回退到API模式")
            self.mode = LLMMode.API
            return self._call_api(prompt)

        except Exception as e:
            logger.error(f"本地LLM调用失败: {e}")
            raise

    def _parse_response(self, response: str) -> AnalysisResult:
        """解析LLM响应"""
        highlights = []
        summary = ""
        topics = []
        sentiment = "中性"

        try:
            # 尝试提取JSON
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                json_str = json_match.group()
                data = json.loads(json_str)

                # 解析高光
                for h in data.get("highlights", []):
                    try:
                        highlights.append(AnalysisHighlight(
                            start_time=float(h.get("start_time", 0)),
                            end_time=float(h.get("end_time", 0)),
                            description=str(h.get("description", "")),
                            category=str(h.get("category", "general")),
                            confidence=float(h.get("confidence", 0.8)),
                            keywords=h.get("keywords", [])
                        ))
                    except (ValueError, TypeError) as e:
                        logger.warning(f"解析高光失败: {e}")
                        continue

                summary = data.get("summary", "")
                topics = data.get("topics", [])
                sentiment = data.get("sentiment", "中性")

        except json.JSONDecodeError as e:
            logger.warning(f"JSON解析失败: {e}")
            # 尝试文本解析
            highlights = self._parse_text_response(response)

        return AnalysisResult(
            highlights=highlights,
            summary=summary,
            topics=topics,
            sentiment=sentiment,
            analysis_time=0
        )

    def _parse_text_response(self, response: str) -> List[AnalysisHighlight]:
        """从文本响应中解析高光"""
        highlights = []

        # 尝试解析时间范围模式
        pattern = r'(\d+\.?\d*)\s*[s秒]?\s*[-~到至]\s*(\d+\.?\d*)\s*[s秒]?[：:]\s*(.+?)(?=\n\d|\n*$)'
        matches = re.findall(pattern, response, re.DOTALL)

        for match in matches:
            try:
                highlights.append(AnalysisHighlight(
                    start_time=float(match[0]),
                    end_time=float(match[1]),
                    description=match[2].strip()[:200],
                    confidence=0.7
                ))
            except ValueError:
                continue

        return highlights

    def check_api_available(self) -> bool:
        """检查API是否可用"""
        if not REQUESTS_AVAILABLE:
            return False

        try:
            # Ollama健康检查
            if "ollama" in self.api_url:
                health_url = self.api_url.replace("/api/generate", "/api/tags")
                response = requests.get(health_url, timeout=5)
                return response.status_code == 200
            return True
        except Exception:
            return False

    def get_status(self) -> Dict[str, Any]:
        """获取分析器状态"""
        return {
            "mode": self.mode.value,
            "api_url": self.api_url if self.mode == LLMMode.API else None,
            "model": self.api_model if self.mode == LLMMode.API else self.local_model,
            "api_available": self.check_api_available() if self.mode == LLMMode.API else None
        }
