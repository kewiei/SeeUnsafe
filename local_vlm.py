import base64
import os
from io import BytesIO

import torch
from PIL import Image
from packaging.version import Version
from transformers import AutoModel, AutoProcessor, AutoTokenizer, __version__ as transformers_version

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None

try:
    from transformers import AutoModelForVision2Seq
except ImportError:
    AutoModelForVision2Seq = None


DEFAULT_VLM_ROOT = "/data/data_1t/VLMs"
MODEL_SPECS = {
    "qwen": {
        "path": os.path.join(DEFAULT_VLM_ROOT, "Qwen3.5-9B"),
        "trust_remote_code": False,
        "min_transformers": "4.57.0",
    },
    "llama": {
        "path": os.path.join(DEFAULT_VLM_ROOT, "Llama-3.2-11B-Vision-Instruct"),
        "trust_remote_code": False,
        "min_transformers": "4.45.0",
    },
    "llava": {
        "path": os.path.join(DEFAULT_VLM_ROOT, "LLaVA-OneVision-2-8B-Instruct"),
        "trust_remote_code": True,
        "min_transformers": "4.57.0",
    },
    "internvl": {
        "path": os.path.join(DEFAULT_VLM_ROOT, "InternVL3_5-8B"),
        "trust_remote_code": True,
        "min_transformers": "4.57.0",
    },
}


class LocalVLMClient:
    def __init__(self, model_key, model_path=None, max_new_tokens=400):
        if model_key not in MODEL_SPECS:
            raise ValueError(f"Unsupported model_key: {model_key}")

        self.model_key = model_key
        self.spec = MODEL_SPECS[model_key]
        self.model_path = model_path or self.spec["path"]
        self.max_new_tokens = max_new_tokens
        self.trust_remote_code = self.spec["trust_remote_code"]

        min_version = Version(self.spec["min_transformers"])
        current_version = Version(transformers_version)
        if current_version < min_version:
            raise RuntimeError(
                f"{model_key} requires transformers>={min_version}, "
                f"but current version is {current_version}. "
                "Please upgrade the local environment before running this model."
            )

        self.processor = AutoProcessor.from_pretrained(
            self.model_path,
            trust_remote_code=self.trust_remote_code,
        )

        model_kwargs = {
            "trust_remote_code": self.trust_remote_code,
            "device_map": "auto",
            "low_cpu_mem_usage": True,
            "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        }

        self.model = self._load_model(model_kwargs)
        self.model.eval()
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=self.trust_remote_code,
                use_fast=False,
            )

    def _load_model(self, model_kwargs):
        model_classes = [AutoModelForImageTextToText, AutoModelForVision2Seq, AutoModel]
        errors = []
        for model_cls in model_classes:
            if model_cls is None:
                continue
            try:
                return model_cls.from_pretrained(self.model_path, **model_kwargs)
            except Exception as exc:
                errors.append(f"{model_cls.__name__}: {exc}")
        raise RuntimeError(
            f"Failed to load local model from {self.model_path}.\n"
            + "\n".join(errors)
        )

    def infer_from_prompt_messages(self, prompt_messages):
        system_text, user_text, images = self._extract_prompt_and_images(prompt_messages)
        messages = []
        if system_text:
            messages.append(
                {
                    "role": "system",
                    "content": [{"type": "text", "text": system_text}],
                }
            )

        user_content = [{"type": "image"} for _ in images]
        user_content.append({"type": "text", "text": user_text})
        messages.append({"role": "user", "content": user_content})

        prompt_text = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )

        processor_kwargs = {"text": prompt_text, "return_tensors": "pt"}
        if images:
            processor_kwargs["images"] = images
        model_inputs = self.processor(**processor_kwargs)
        model_inputs = {
            key: value.to(self.model.device) if isinstance(value, torch.Tensor) else value
            for key, value in model_inputs.items()
        }

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        prompt_length = model_inputs["input_ids"].shape[1]
        generated_ids = generated_ids[:, prompt_length:]

        if hasattr(self.processor, "batch_decode"):
            outputs = self.processor.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        else:
            outputs = self.tokenizer.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        return outputs[0].strip()

    @staticmethod
    def _extract_prompt_and_images(prompt_messages):
        system_parts = []
        user_parts = []
        images = []

        for message in prompt_messages:
            role = message.get("role", "user")
            text_parts = system_parts if role == "system" else user_parts
            content = message.get("content", [])
            if isinstance(content, str):
                text_parts.append(content)
                continue

            for item in content:
                if isinstance(item, str):
                    text_parts.append(item)
                elif isinstance(item, dict) and "image" in item:
                    image_bytes = base64.b64decode(item["image"])
                    images.append(Image.open(BytesIO(image_bytes)).convert("RGB"))
                elif isinstance(item, dict) and item.get("type") == "text":
                    text_parts.append(item["text"])
                elif isinstance(item, dict) and item.get("type") == "image_url":
                    image_url = item["image_url"]["url"]
                    if image_url.startswith("data:image"):
                        image_bytes = base64.b64decode(image_url.split(",", 1)[1])
                        images.append(Image.open(BytesIO(image_bytes)).convert("RGB"))

        return "\n".join(system_parts).strip(), "\n".join(user_parts).strip(), images
