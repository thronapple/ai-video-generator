#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
SmolVLM2引擎模块
封装SmolVLM2-2.2B-Instruct模型的加载和推理
"""

import time
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass
from enum import Enum
import numpy as np

# 尝试导入依赖
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from transformers import AutoProcessor, AutoModelForVision2Seq
    from PIL import Image
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

# 导入项目日志
try:
    from logger_config import get_logger
    logger = get_logger(__name__)
except ImportError:
    import logging
    logger = logging.getLogger(__name__)


class QuantizationMode(Enum):
    """量化模式"""
    NONE = "none"       # 无量化 (FP32)
    FP16 = "fp16"       # 半精度
    INT8 = "int8"       # 8位整数量化
    INT4 = "int4"       # 4位整数量化
    AUTO = "auto"       # 自动选择


@dataclass
class GenerationConfig:
    """生成配置"""
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    do_sample: bool = True
    num_beams: int = 1
    repetition_penalty: float = 1.1


@dataclass
class VLMResponse:
    """VLM响应"""
    text: str
    input_tokens: int
    output_tokens: int
    inference_time: float
    metadata: Dict[str, Any] = None


class SmolVLM2Engine:
    """
    SmolVLM2引擎

    封装SmolVLM2-2.2B-Instruct视觉语言模型
    """

    # 模型配置
    DEFAULT_MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"

    # 显存需求估算 (MB)
    VRAM_REQUIREMENTS = {
        QuantizationMode.NONE: 6144,   # ~6GB FP32
        QuantizationMode.FP16: 4096,   # ~4GB FP16
        QuantizationMode.INT8: 2560,   # ~2.5GB INT8
        QuantizationMode.INT4: 1536,   # ~1.5GB INT4
    }

    def __init__(
        self,
        model_id: str = None,
        quantization: QuantizationMode = QuantizationMode.FP16,
        device: str = "auto",
        enable_flash_attention: bool = True,
        max_image_size: int = 384
    ):
        """
        初始化SmolVLM2引擎

        Args:
            model_id: 模型ID或路径
            quantization: 量化模式
            device: 设备 ('auto', 'cuda', 'cpu')
            enable_flash_attention: 是否启用Flash Attention
            max_image_size: 最大图像尺寸
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch未安装")
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers未安装")

        self.model_id = model_id or self.DEFAULT_MODEL_ID
        self.quantization = quantization
        self.device = self._resolve_device(device)
        self.enable_flash_attention = enable_flash_attention
        self.max_image_size = max_image_size

        self.model = None
        self.processor = None
        self._is_loaded = False

        logger.info(f"SmolVLM2Engine初始化: model={self.model_id}, "
                    f"quant={quantization.value}, device={self.device}")

    def _resolve_device(self, device: str) -> str:
        """解析设备"""
        if device == "auto":
            if TORCH_AVAILABLE and torch.cuda.is_available():
                return "cuda"
            return "cpu"
        return device

    @property
    def is_loaded(self) -> bool:
        """模型是否已加载"""
        return self._is_loaded

    @property
    def estimated_vram_mb(self) -> int:
        """估算的显存需求"""
        return self.VRAM_REQUIREMENTS.get(self.quantization, 4096)

    def load(self) -> bool:
        """
        加载模型

        Returns:
            是否加载成功
        """
        if self._is_loaded:
            logger.debug("模型已加载")
            return True

        try:
            logger.info(f"加载SmolVLM2模型: {self.model_id}")
            start_time = time.time()

            # 加载processor
            self.processor = AutoProcessor.from_pretrained(
                self.model_id,
                trust_remote_code=True
            )

            # 准备模型加载参数
            model_kwargs = {
                "trust_remote_code": True,
                "low_cpu_mem_usage": True,
            }

            # 量化配置
            if self.quantization == QuantizationMode.FP16:
                model_kwargs["torch_dtype"] = torch.float16
            elif self.quantization == QuantizationMode.INT8:
                try:
                    from transformers import BitsAndBytesConfig
                    model_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_8bit=True
                    )
                except ImportError:
                    logger.warning("bitsandbytes未安装，回退到FP16")
                    model_kwargs["torch_dtype"] = torch.float16
            elif self.quantization == QuantizationMode.INT4:
                try:
                    from transformers import BitsAndBytesConfig
                    model_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16
                    )
                except ImportError:
                    logger.warning("bitsandbytes未安装，回退到FP16")
                    model_kwargs["torch_dtype"] = torch.float16

            # Flash Attention
            if self.enable_flash_attention:
                try:
                    model_kwargs["attn_implementation"] = "flash_attention_2"
                except Exception:
                    logger.debug("Flash Attention不可用")

            # 设备映射
            if self.device == "cuda":
                model_kwargs["device_map"] = "auto"
            else:
                model_kwargs["device_map"] = "cpu"

            # 加载模型
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.model_id,
                **model_kwargs
            )

            self._is_loaded = True
            load_time = time.time() - start_time

            # 获取实际显存使用
            if self.device == "cuda":
                vram_used = torch.cuda.memory_allocated() / (1024 * 1024)
                logger.info(f"模型加载完成: {load_time:.1f}s, 显存使用: {vram_used:.0f}MB")
            else:
                logger.info(f"模型加载完成: {load_time:.1f}s (CPU模式)")

            return True

        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            self._is_loaded = False
            return False

    def unload(self) -> bool:
        """
        卸载模型

        Returns:
            是否卸载成功
        """
        if not self._is_loaded:
            return True

        try:
            logger.info("卸载SmolVLM2模型")

            del self.model
            del self.processor
            self.model = None
            self.processor = None

            if TORCH_AVAILABLE and torch.cuda.is_available():
                torch.cuda.empty_cache()

            import gc
            gc.collect()

            self._is_loaded = False
            logger.info("模型卸载完成")
            return True

        except Exception as e:
            logger.error(f"模型卸载失败: {e}")
            return False

    def generate(
        self,
        images: Union[List[np.ndarray], List[Image.Image]],
        prompt: str,
        config: GenerationConfig = None
    ) -> VLMResponse:
        """
        生成响应

        Args:
            images: 图像列表 (numpy数组或PIL Image)
            prompt: 提示词
            config: 生成配置

        Returns:
            VLM响应
        """
        if not self._is_loaded:
            raise RuntimeError("模型未加载，请先调用load()")

        config = config or GenerationConfig()

        try:
            start_time = time.time()

            # 转换图像为PIL格式
            pil_images = []
            for img in images:
                if isinstance(img, np.ndarray):
                    # BGR to RGB
                    if len(img.shape) == 3 and img.shape[2] == 3:
                        img = img[:, :, ::-1]
                    pil_img = Image.fromarray(img)
                else:
                    pil_img = img

                # 调整大小
                if max(pil_img.size) > self.max_image_size:
                    ratio = self.max_image_size / max(pil_img.size)
                    new_size = (int(pil_img.width * ratio), int(pil_img.height * ratio))
                    pil_img = pil_img.resize(new_size, Image.Resampling.LANCZOS)

                pil_images.append(pil_img)

            # 构建消息格式
            messages = self._build_messages(pil_images, prompt)

            # 处理输入
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
                return_dict=True
            )

            # 移动到设备
            if self.device == "cuda":
                inputs = {k: v.to("cuda") for k, v in inputs.items()}

            input_tokens = inputs["input_ids"].shape[1]

            # 生成
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=config.max_new_tokens,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    top_k=config.top_k,
                    do_sample=config.do_sample,
                    num_beams=config.num_beams,
                    repetition_penalty=config.repetition_penalty,
                    pad_token_id=self.processor.tokenizer.pad_token_id,
                    eos_token_id=self.processor.tokenizer.eos_token_id,
                )

            # 解码输出
            output_tokens = outputs.shape[1] - input_tokens
            generated_text = self.processor.decode(
                outputs[0][input_tokens:],
                skip_special_tokens=True
            )

            inference_time = time.time() - start_time

            logger.debug(f"生成完成: {output_tokens}tokens, {inference_time:.2f}s")

            return VLMResponse(
                text=generated_text.strip(),
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                inference_time=inference_time,
                metadata={
                    "num_images": len(pil_images),
                    "prompt_length": len(prompt)
                }
            )

        except Exception as e:
            logger.error(f"生成失败: {e}")
            raise

    def _build_messages(
        self,
        images: List[Image.Image],
        prompt: str
    ) -> List[Dict[str, Any]]:
        """构建消息格式"""
        # SmolVLM2消息格式
        content = []

        # 添加图像
        for img in images:
            content.append({
                "type": "image",
                "image": img
            })

        # 添加文本提示
        content.append({
            "type": "text",
            "text": prompt
        })

        messages = [
            {
                "role": "user",
                "content": content
            }
        ]

        return messages

    def analyze_video_frames(
        self,
        frames: List[np.ndarray],
        query: str,
        timestamps: List[float] = None,
        config: GenerationConfig = None
    ) -> VLMResponse:
        """
        分析视频帧

        Args:
            frames: 帧图像列表
            query: 分析查询
            timestamps: 帧时间戳列表
            config: 生成配置

        Returns:
            分析结果
        """
        # 构建带时间戳的提示词
        if timestamps:
            frame_info = ", ".join([f"帧{i+1}(@{t:.1f}s)" for i, t in enumerate(timestamps)])
            enhanced_prompt = f"""分析以下视频帧序列 ({frame_info}):

{query}

请识别视频中的精彩时刻，并给出每个片段的时间范围和描述。
输出格式：
[开始时间-结束时间]: 描述"""
        else:
            enhanced_prompt = f"""分析以下视频帧序列:

{query}

请识别视频中的精彩时刻，给出描述和相对位置。"""

        return self.generate(frames, enhanced_prompt, config)

    def get_status(self) -> Dict[str, Any]:
        """获取引擎状态"""
        status = {
            "model_id": self.model_id,
            "quantization": self.quantization.value,
            "device": self.device,
            "is_loaded": self._is_loaded,
            "estimated_vram_mb": self.estimated_vram_mb
        }

        if self._is_loaded and self.device == "cuda":
            status["current_vram_mb"] = torch.cuda.memory_allocated() / (1024 * 1024)

        return status
