"""PhoBERT inference và các luật sentiment/context hiện có."""

from sarcasm import *  # noqa: F401,F403


if __name__ == "__main__":
    import runpy

    runpy.run_module("sarcasm", run_name="__main__")
