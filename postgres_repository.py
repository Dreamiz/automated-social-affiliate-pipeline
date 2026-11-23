"""Tên module theo chức năng: repository và schema helper cho PostgreSQL."""

from db_handler import *  # noqa: F401,F403


if __name__ == "__main__":
    import runpy

    runpy.run_module("db_handler", run_name="__main__")
