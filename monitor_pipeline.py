"""CLI theo dõi tiến độ cho full NLP pipeline mà không can thiệp vào worker.

Đọc status/log do ``run_full_pipeline_task.ps1`` tạo, rồi hiển thị tiến độ của
PhoBERT, Qwen3-1.7B hoặc Qwen3-4B. Tốc độ live được tính từ các lần refresh
cục bộ, do đó không bị lệch khi Windows từng sleep trong lúc pipeline chạy.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Optional


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TASK_STATUS_PATH = OUTPUT_DIR / "full_pipeline_task_status.json"
RUN_REPORT_PATH = OUTPUT_DIR / "sentiment_run_report.json"

QWEN_PROGRESS_RE = re.compile(
    r"^(?P<stage>Qwen1\.7B\+LoRA|Qwen4B review): "
    r"(?P<done>[\d,]+)/(?P<total>[\d,]+) \| Case (?P<case>\d+) \| "
    r"(?P<rate>[\d.]+) case/s \| ETA: (?P<eta>[\d.]+) min$"
)
PHOBERT_PROGRESS_RE = re.compile(
    r"^(?P<stage>PhoBERT inference|PhoBERT routing rules): "
    r"(?P<done>[\d,]+)/(?P<total>[\d,]+) \| "
    r"(?P<rate>[\d.]+) comment/s$"
)
CANDIDATE_RE = re.compile(r"^Qwen candidates: (?P<count>\d+)$")
VIETNAMESE_RE = re.compile(
    r"^Vietnamese language filter: kept (?P<kept>[\d,]+) / (?P<total>[\d,]+) comments$"
)

DISPLAY_STAGE = {
    "PhoBERT inference": "PhoBERT fine-tune — phân loại ban đầu",
    "PhoBERT routing rules": "Rule định tuyến câu khó",
    "Qwen1.7B+LoRA": "Qwen3-1.7B + LoRA — phân tích ngữ cảnh",
    "Qwen4B review": "Qwen3-4B QLoRA — review cuối",
}


@dataclass(frozen=True)
class StageProgress:
    """Mốc tiến độ cuối cùng trích được từ log pipeline."""

    raw_stage: str
    done: int
    total: int
    index: Optional[int]
    logged_rate: Optional[float]
    logged_eta_seconds: Optional[float]

    @property
    def percent(self) -> float:
        return 100.0 * self.done / self.total if self.total else 0.0


@dataclass(frozen=True)
class GpuStats:
    name: str
    temperature_c: str
    memory_used_mb: str
    memory_total_mb: str
    utilization_percent: str
    power_w: str


class LiveRateTracker:
    """Tính throughput từ thời gian đơn điệu của CLI, không dùng wall-clock."""

    def __init__(self, window_seconds: float = 300.0) -> None:
        self.window_seconds = window_seconds
        self._stage = ""
        self._samples: Deque[tuple[float, int]] = deque()

    def observe(self, progress: Optional[StageProgress]) -> Optional[float]:
        if progress is None:
            self._stage = ""
            self._samples.clear()
            return None

        if progress.raw_stage != self._stage:
            self._stage = progress.raw_stage
            self._samples.clear()

        now = time.monotonic()
        if not self._samples or progress.done != self._samples[-1][1]:
            self._samples.append((now, progress.done))

        while len(self._samples) > 1 and now - self._samples[0][0] > self.window_seconds:
            self._samples.popleft()

        if len(self._samples) < 2:
            return None

        start_time, start_done = self._samples[0]
        end_time, end_done = self._samples[-1]
        elapsed = end_time - start_time
        if elapsed <= 0 or end_done < start_done:
            return None
        return (end_done - start_done) / elapsed

    @property
    def sample_seconds(self) -> float:
        if len(self._samples) < 2:
            return 0.0
        return self._samples[-1][0] - self._samples[0][0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Theo dõi live tiến độ full NLP pipeline từ terminal.",
    )
    parser.add_argument(
        "--refresh",
        type=float,
        default=5.0,
        help="Số giây giữa hai lần cập nhật (mặc định: 5).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Chỉ in một snapshot rồi thoát.",
    )
    parser.add_argument(
        "--no-clear",
        action="store_true",
        help="Không xóa màn hình giữa các lần refresh; tiện lưu log hoặc debug.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        help="Đường dẫn log cụ thể; mặc định đọc log trong task status.",
    )
    args = parser.parse_args()
    if args.refresh <= 0:
        parser.error("--refresh phải lớn hơn 0.")
    return args


def read_json(path: Path) -> Optional[dict]:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            value = json.load(handle)
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def resolve_log_path(explicit_path: Optional[Path], task_status: Optional[dict]) -> Optional[Path]:
    if explicit_path is not None:
        return explicit_path.resolve()

    if task_status and task_status.get("log_path"):
        return Path(task_status["log_path"])

    # The Render-bound GPU runner writes a separate stdout log. Prefer the
    # newest known pipeline log so the monitor remains useful even when the
    # older PowerShell task-status file is stale or absent.
    logs = sorted(
        [
            *OUTPUT_DIR.glob("full_pipeline_*.log"),
            *OUTPUT_DIR.glob("logs/nlp_render_*.stdout.log"),
        ],
        key=lambda path: path.stat().st_mtime,
    )
    return logs[-1] if logs else None


def read_log_tail(path: Optional[Path], max_bytes: int = 512_000) -> tuple[str, Optional[datetime]]:
    if path is None:
        return "", None
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes), os.SEEK_SET)
            text = handle.read().decode("utf-8", errors="replace")
        return text, datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    except OSError:
        return "", None


def last_stage_progress(log_text: str) -> Optional[StageProgress]:
    latest: Optional[StageProgress] = None
    for raw_line in log_text.splitlines():
        line = raw_line.strip()
        match = QWEN_PROGRESS_RE.match(line)
        if match:
            latest = StageProgress(
                raw_stage=match["stage"],
                done=int(match["done"].replace(",", "")),
                total=int(match["total"].replace(",", "")),
                index=int(match["case"]),
                logged_rate=float(match["rate"]),
                logged_eta_seconds=float(match["eta"]) * 60.0,
            )
            continue

        match = PHOBERT_PROGRESS_RE.match(line)
        if match:
            latest = StageProgress(
                raw_stage=match["stage"],
                done=int(match["done"].replace(",", "")),
                total=int(match["total"].replace(",", "")),
                index=None,
                logged_rate=float(match["rate"]),
                logged_eta_seconds=None,
            )
    return latest


def extract_log_context(log_text: str) -> tuple[Optional[int], Optional[tuple[int, int]]]:
    qwen_candidates: Optional[int] = None
    vietnamese_counts: Optional[tuple[int, int]] = None
    for raw_line in log_text.splitlines():
        line = raw_line.strip()
        match = CANDIDATE_RE.match(line)
        if match:
            qwen_candidates = int(match["count"])
        match = VIETNAMESE_RE.match(line)
        if match:
            vietnamese_counts = (
                int(match["kept"].replace(",", "")),
                int(match["total"].replace(",", "")),
            )
    return qwen_candidates, vietnamese_counts


def get_gpu_stats() -> Optional[GpuStats]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,temperature.gpu,memory.used,memory.total,utilization.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if completed.returncode != 0 or not completed.stdout.strip():
        return None

    row = next(csv.reader([completed.stdout.splitlines()[0]]), [])
    if len(row) < 6:
        return None
    return GpuStats(*(cell.strip() for cell in row[:6]))


def format_duration(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0:
        return "đang đo..."
    seconds = int(round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours} giờ {minutes:02d} phút"
    if minutes:
        return f"{minutes} phút {seconds:02d} giây"
    return f"{seconds} giây"


def format_age(timestamp: Optional[datetime]) -> str:
    if timestamp is None:
        return "không có log"
    seconds = max(0, int((datetime.now(timezone.utc) - timestamp).total_seconds()))
    return f"{format_duration(seconds)} trước"


def progress_bar(percent: float, width: int = 36) -> str:
    completed = max(0, min(width, round(width * percent / 100.0)))
    return "█" * completed + "░" * (width - completed)


def display_state(
    task_status: Optional[dict], report: Optional[dict], log_text: str = ""
) -> str:
    # A previous run report can legitimately remain in outputs/ while a newer
    # task is still running.  The task status is therefore authoritative when
    # it is RUNNING/FAILED/COMPLETED; otherwise the CLI would falsely display
    # COMPLETED during the next long Qwen review.
    # A terminal marker in the selected log belongs to the run being watched,
    # unlike an old status file or an unrelated historical run report.
    if "Pipeline completed." in log_text:
        return "COMPLETED"
    if "Run status: FAILED" in log_text or "Pipeline failed." in log_text:
        return "FAILED"

    if task_status:
        state = str(task_status.get("state", "unknown")).upper()
        if state == "RUNNING":
            return "RUNNING"
        if state == "COMPLETED":
            return "COMPLETED"
        if state == "FAILED":
            return "FAILED"
        if state and state != "UNKNOWN":
            return state
    if report and report.get("run_finished_at"):
        return "COMPLETED — report kết quả đã được ghi"
    return "KHÔNG TÌM THẤY TASK STATUS"


def render(
    *,
    task_status: Optional[dict],
    report: Optional[dict],
    log_path: Optional[Path],
    log_mtime: Optional[datetime],
    progress: Optional[StageProgress],
    live_rate: Optional[float],
    tracker: LiveRateTracker,
    gpu: Optional[GpuStats],
    qwen_candidates: Optional[int],
    vietnamese_counts: Optional[tuple[int, int]],
    log_text: str,
) -> str:
    width = max(24, min(44, shutil.get_terminal_size(fallback=(100, 24)).columns - 46))
    lines = [
        "=" * 78,
        "AUTOMATED PIPELINE SYSTEM  |  LIVE CLI MONITOR",
        "=" * 78,
        f"Trạng thái: {display_state(task_status, report, log_text)}",
    ]

    if log_path:
        lines.append(f"Log: {log_path.name}  |  cập nhật {format_age(log_mtime)}")
    else:
        lines.append("Log: chưa tìm thấy")

    if vietnamese_counts:
        kept, candidate_total = vietnamese_counts
        lines.append(f"Bình luận tiếng Việt: {kept:,}/{candidate_total:,}")
    if qwen_candidates is not None:
        lines.append(f"Câu khó chuyển Qwen: {qwen_candidates:,}")

    lines.append("-" * 78)
    if progress is None:
        lines.append("Stage: đang khởi tạo hoặc chưa có dòng tiến độ trong log.")
    else:
        stage_title = DISPLAY_STAGE.get(progress.raw_stage, progress.raw_stage)
        lines.append(f"Stage: {stage_title}")
        lines.append(
            f"[{progress_bar(progress.percent, width)}] {progress.percent:6.2f}%"
        )
        detail = f"Tiến độ: {progress.done:,}/{progress.total:,} câu"
        if progress.index is not None:
            detail += f"  |  dòng dữ liệu gốc: {progress.index:,}"
        lines.append(detail)

        if live_rate is not None and live_rate > 0:
            lines.append(
                f"Tốc độ live: {live_rate:.3f} câu/giây "
                f"(mẫu cục bộ {tracker.sample_seconds:.0f}s)"
            )
            lines.append(
                f"ETA live: {format_duration((progress.total - progress.done) / live_rate)}"
            )
        else:
            lines.append("Tốc độ live: đang lấy mẫu — chờ lần refresh có tiến độ tiếp theo.")
            lines.append("ETA live: đang đo...")

        if progress.logged_rate is not None:
            lines.append(
                f"Tốc độ theo log: {progress.logged_rate:.3f} câu/giây"
                " (có thể lệch nếu máy từng sleep)"
            )
        if progress.logged_eta_seconds is not None:
            lines.append(f"ETA theo log: {format_duration(progress.logged_eta_seconds)}")

    lines.append("-" * 78)
    if gpu is None:
        lines.append("GPU: không đọc được nvidia-smi.")
    else:
        lines.append(
            f"GPU: {gpu.name} | {gpu.temperature_c}°C | "
            f"VRAM {gpu.memory_used_mb}/{gpu.memory_total_mb} MB | "
            f"GPU util {gpu.utilization_percent}% | {gpu.power_w} W"
        )

    lines.extend(
        [
            "-" * 78,
            "Ctrl+C để thoát monitor. Monitor chỉ đọc log/GPU, không dừng pipeline.",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    # Windows PowerShell cũ có thể mở stdout bằng CP1252/CP437. Reconfigure để
    # CLI không lỗi khi in tiếng Việt, kể cả khi người dùng chưa đặt PYTHONUTF8.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass

    args = parse_args()
    tracker = LiveRateTracker()

    try:
        while True:
            task_status = read_json(TASK_STATUS_PATH)
            report = read_json(RUN_REPORT_PATH)
            log_path = resolve_log_path(args.log, task_status)
            log_text, log_mtime = read_log_tail(log_path)
            progress = last_stage_progress(log_text)
            qwen_candidates, vietnamese_counts = extract_log_context(log_text)
            live_rate = tracker.observe(progress)
            gpu = get_gpu_stats()

            if not args.no_clear:
                print("\x1b[2J\x1b[H", end="")
            print(
                render(
                    task_status=task_status,
                    report=report,
                    log_path=log_path,
                    log_mtime=log_mtime,
                    progress=progress,
                    live_rate=live_rate,
                    tracker=tracker,
                    gpu=gpu,
                    qwen_candidates=qwen_candidates,
                    vietnamese_counts=vietnamese_counts,
                    log_text=log_text,
                ),
                flush=True,
            )

            if args.once:
                return 0
            time.sleep(args.refresh)
    except KeyboardInterrupt:
        print("\nĐã dừng monitor; pipeline vẫn tiếp tục chạy.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
