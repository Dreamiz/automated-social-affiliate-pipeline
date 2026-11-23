"""Create a conservative, non-destructive dependency audit for cleanup.

This script never deletes or edits project code.  It is intentionally more
conservative than a linter: a file with no detected reference is only marked
for *manual review*, never declared safe to remove.  That protects research
artifacts, report builders and reproducibility utilities whose dependency may
be invoked by an operator rather than Python import syntax.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SKIP_PARTS = {
    "venv", ".venv", "dbt_venv", "__pycache__", ".git", "outputs",
    "staticfiles", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules",
}
TEXT_SUFFIXES = {".py", ".ps1", ".md", ".yml", ".yaml", ".txt", ".sh", ".json"}
ENTRYPOINTS = {
    "run_product_pipeline.py",
    "video_short_ingestion.py",
    "run_comments_by_channel.py",
    "run_test_pipeline.py",
    "channel_discovery.py",
    "manage.py",
    "docker-compose.yml",
    "render.yaml",
    "Dockerfile",
}


def _should_scan(path: Path) -> bool:
    return not any(part in SKIP_PARTS for part in path.parts) and path.suffix.lower() in TEXT_SUFFIXES


def _project_files() -> list[Path]:
    files: list[Path] = []
    # Prune heavy runtime/cache folders before descending. ``Path.rglob`` would
    # visit every installed package in venv before _should_scan could reject it.
    for directory, child_directories, filenames in os.walk(PROJECT_ROOT):
        child_directories[:] = [
            name for name in child_directories if name not in SKIP_PARTS
        ]
        directory_path = Path(directory)
        for filename in filenames:
            path = directory_path / filename
            if _should_scan(path):
                files.append(path)
    return sorted(files)


def _python_imports(path: Path) -> set[str]:
    if path.suffix != ".py":
        return set()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return set()
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    return imports


def _relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def audit() -> dict[str, object]:
    files = _project_files()
    refs: dict[str, set[str]] = defaultdict(set)
    modules = {
        path.stem: path
        for path in files
        if path.suffix == ".py" and path.name != "__init__.py"
    }
    paths_by_filename: dict[str, list[Path]] = defaultdict(list)
    for path in files:
        paths_by_filename[path.name].append(path)
    # One compiled expression avoids an O(number_of_files² × text_size) scan.
    # ``__init__.py`` and other duplicate basenames are still conservatively
    # mapped to every matching path instead of being treated as unreferenced.
    filename_pattern = re.compile(
        r"(?<![A-Za-z0-9_.-])("
        + "|".join(re.escape(name) for name in sorted(paths_by_filename, key=len, reverse=True))
        + r")(?![A-Za-z0-9_.-])"
    )

    for source in files:
        source_name = _relative(source)
        try:
            text = source.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        imports = _python_imports(source)
        for module in imports:
            target = modules.get(module)
            if target and target != source:
                refs[_relative(target)].add(f"import:{source_name}")
        # Filename references in commands/config/docs are conservative evidence
        # that a file remains part of the project workflow.
        for target_name in set(filename_pattern.findall(text)):
            for target in paths_by_filename[target_name]:
                if target != source:
                    refs[_relative(target)].add(f"text:{source_name}")

    entries = []
    manual_review = []
    for path in files:
        relative = _relative(path)
        if relative in {"scripts/audit_project_dependencies.py"}:
            continue
        inbound = sorted(refs.get(relative, set()))
        item = {
            "path": relative,
            "entrypoint": path.name in ENTRYPOINTS,
            "inbound_references": inbound,
            "reference_count": len(inbound),
        }
        entries.append(item)
        if not inbound and not item["entrypoint"]:
            manual_review.append({
                "path": relative,
                "reason": "No static reference found; retain until runtime, report and reproducibility review is complete.",
            })

    return {
        "audit_scope": "static references only; no files are deleted by this tool",
        "project_root": str(PROJECT_ROOT),
        "entrypoints": sorted(ENTRYPOINTS),
        "files": entries,
        "manual_review_only": manual_review,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit dependencies without deleting files.")
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "outputs" / "project_dependency_audit.json"),
        help="Đường dẫn JSON audit; mặc định nằm trong outputs/.",
    )
    args = parser.parse_args()
    result = audit()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Audit written: {output}")
    print(f"Files scanned: {len(result['files'])}")
    print(f"Manual-review candidates: {len(result['manual_review_only'])}")
    print("No file was deleted.")


if __name__ == "__main__":
    main()
