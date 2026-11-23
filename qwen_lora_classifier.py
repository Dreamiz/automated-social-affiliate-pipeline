"""Nạp Qwen base model cùng LoRA adapter để phân loại ngữ cảnh."""

from qwen_lora_inference import *  # noqa: F401,F403


if __name__ == "__main__":
    import runpy

    runpy.run_module("qwen_lora_inference", run_name="__main__")
