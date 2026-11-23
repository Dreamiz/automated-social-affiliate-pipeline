"""Bộ lọc tiếng Việt và client Qwen4B/Ollama."""

from test_qwen_api import *  # noqa: F401,F403


if __name__ == "__main__":
    import runpy

    runpy.run_module("test_qwen_api", run_name="__main__")
