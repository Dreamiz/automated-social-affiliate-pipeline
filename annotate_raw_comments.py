"""Small UTF-8 GUI annotator for the raw-comment evaluation CSV.

Run on Windows or Colab with a desktop session:
    python annotate_raw_comments.py --input colab_bundle/evaluation_raw_500_utf8.csv

The AI provisional label is shown as a suggestion only. It is never copied to
gold fields automatically. Output is written as UTF-8 with BOM for Excel.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk


SENTIMENTS = ("POS", "NEU", "NEG")
BOOLEAN_FIELDS = ("sarcasm_gold", "mixed_sentiment_gold", "language_vi_gold", "spam_gold", "readable_gold")


class Annotator(tk.Tk):
    def __init__(self, rows: list[dict[str, str]], fields: list[str], output: Path):
        super().__init__()
        self.title("Raw comment annotator")
        self.geometry("980x650")
        self.rows, self.fields, self.output = rows, fields, output
        self.checkpoint_fallback: Path | None = None
        # Migrate rows completed with the previous schema: Spam was not yet
        # available, so an existing annotation means Spam=FALSE by default.
        for row in rows:
            if self._legacy_row_done(row) and not row.get("spam_gold"):
                row["spam_gold"] = "FALSE"
            if row.get("spam_gold") == "TRUE" and not row.get("readable_gold"):
                row["readable_gold"] = "FALSE"
            elif self._legacy_row_done(row) and not row.get("readable_gold"):
                row["readable_gold"] = "TRUE"
        self.index = next((i for i, row in enumerate(rows) if not self._row_done(row)), 0)
        self.sentiment = tk.StringVar()
        self.sarcasm = tk.StringVar()
        self.mixed = tk.StringVar()
        self.spam = tk.StringVar()
        self.readable = tk.StringVar()
        self.language_vi = tk.StringVar()
        self.dependent_widgets: list[tk.Widget] = []
        self.spam_widgets: list[tk.Widget] = []
        self.readability_widgets: list[tk.Widget] = []
        self.text = tk.StringVar()
        self.meta = tk.StringVar()
        self.stats = tk.StringVar()
        self.suggestion = tk.StringVar()
        self._build()
        self._load_row()

    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)
        ttk.Label(self, textvariable=self.meta, font=("Segoe UI", 12, "bold")).grid(
            row=0, column=0, sticky="w", padx=18, pady=(16, 4)
        )
        ttk.Label(self, textvariable=self.suggestion, foreground="#666").grid(
            row=1, column=0, sticky="w", padx=18, pady=4
        )
        ttk.Label(self, textvariable=self.stats, foreground="#465a73").grid(
            row=1, column=0, sticky="e", padx=18, pady=4
        )
        text_frame = ttk.LabelFrame(self, text="Raw comment")
        text_frame.grid(row=2, column=0, sticky="nsew", padx=18, pady=8)
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)
        self.text_widget = tk.Text(
            text_frame,
            wrap="char",
            font=("Segoe UI", 16),
            relief="flat",
            borderwidth=0,
            padx=16,
            pady=16,
            cursor="arrow",
        )
        self.text_widget.grid(row=0, column=0, sticky="nsew")
        vertical_scrollbar = ttk.Scrollbar(text_frame, orient="vertical", command=self.text_widget.yview)
        vertical_scrollbar.grid(row=0, column=1, sticky="ns")
        self.text_widget.configure(yscrollcommand=vertical_scrollbar.set)
        controls = ttk.Frame(self)
        controls.grid(row=3, column=0, sticky="ew", padx=18, pady=8)
        self._radio_group(controls, "Tiếng Việt", self.language_vi, ("TRUE", "MIXED", "FALSE"), 0, language=True)
        self._radio_group(controls, "Sentiment", self.sentiment, SENTIMENTS, 1)
        self._radio_group(controls, "Sarcasm", self.sarcasm, ("TRUE", "FALSE"), 2)
        self._radio_group(controls, "Mixed Sentiment", self.mixed, ("TRUE", "FALSE"), 3)
        self._radio_group(controls, "Spam", self.spam, ("TRUE", "FALSE"), 4, spam=True)
        self._radio_group(controls, "Readable", self.readable, ("TRUE", "FALSE"), 5, readability=True)
        nav = ttk.Frame(self)
        nav.grid(row=4, column=0, sticky="ew", padx=18, pady=(4, 18))
        ttk.Button(nav, text="← Câu trước", command=self.previous).pack(side="left")
        ttk.Button(nav, text="Lưu câu", command=self.save_current).pack(side="left", padx=8)
        ttk.Button(nav, text="Bỏ qua / Chưa rõ", command=self.skip_current).pack(side="left", padx=8)
        ttk.Button(nav, text="Câu sau →", command=self.next).pack(side="left")
        ttk.Button(nav, text="Copy text", command=self.copy_text).pack(side="left", padx=8)
        ttk.Button(nav, text="Xuất file mới", command=self.export).pack(side="right")
        self.bind("<Left>", lambda _event: self.previous())
        self.bind("<Right>", lambda _event: self.next())
        self.bind("<Control-s>", lambda _event: self.export())
        self.bind("<Control-c>", lambda _event: self.copy_text())

    def _radio_group(self, parent: ttk.Frame, title: str, variable: tk.StringVar, values: tuple[str, ...], column: int, language: bool = False, spam: bool = False, readability: bool = False) -> None:
        group = ttk.LabelFrame(parent, text=title)
        group.grid(row=0, column=column, sticky="nw", padx=(0, 12))
        for value in values:
            button = ttk.Radiobutton(group, text=value, value=value, variable=variable)
            button.pack(anchor="w", padx=8, pady=2)
            if language:
                variable.trace_add("write", lambda *_args: self._update_dependent_controls())
            elif spam:
                self.spam_widgets.append(button)
                variable.trace_add("write", lambda *_args: self._update_dependent_controls())
            elif readability:
                self.readability_widgets.append(button)
            else:
                self.dependent_widgets.append(button)

    def _load_row(self) -> None:
        row = self.rows[self.index]
        self.text_widget.configure(state="normal")
        self.text_widget.delete("1.0", "end")
        self.text_widget.insert("1.0", row.get("text", ""))
        self.text_widget.configure(state="disabled")
        self.text_widget.yview_moveto(0)
        self.suggestion.set(f"Gợi ý AI tham khảo: {row.get('ai_provisional_label') or '—'} (không tự động dùng)")
        self.meta.set(
            f"Câu {self.index + 1} / {len(self.rows)}  •  Đã gán nhãn: {self._annotated_count()}"
            f"  •  Không phải TV: {self._non_vietnamese_count()}  •  Đã bỏ qua: {self._skipped_count()}"
            f"  •  Còn lại: {len(self.rows) - self._annotated_count() - self._non_vietnamese_count() - self._skipped_count()}"
        )
        self.stats.set(
            f"POS: {self._sentiment_count('POS')}  •  NEU: {self._sentiment_count('NEU')}  •  "
            f"NEG: {self._sentiment_count('NEG')}  •  Sarcasm: {self._flag_count('sarcasm_gold')}  •  "
            f"Mixed sentiment: {self._flag_count('mixed_sentiment_gold')}  •  Spam: {self._flag_count('spam_gold')}"
        )
        self.sentiment.set(row.get("sentiment_gold", ""))
        self.sarcasm.set(row.get("sarcasm_gold", ""))
        self.mixed.set(row.get("mixed_sentiment_gold", ""))
        self.spam.set(row.get("spam_gold", ""))
        self.readable.set(row.get("readable_gold", ""))
        self.language_vi.set(row.get("language_vi_gold", ""))
        self._update_dependent_controls()

    def _update_dependent_controls(self) -> None:
        enabled = self.language_vi.get() in {"TRUE", "MIXED"}
        spam_selected = self.spam.get() == "TRUE"
        state = "normal" if enabled and not spam_selected else "disabled"
        for widget in self.dependent_widgets:
            widget.configure(state=state)
        for widget in self.spam_widgets:
            widget.configure(state="normal" if enabled else "disabled")
        for widget in self.readability_widgets:
            widget.configure(state="normal" if enabled else "disabled")
        if not enabled:
            self.sentiment.set("")
            self.sarcasm.set("")
            self.mixed.set("")
            self.spam.set("FALSE")
            self.readable.set("TRUE")
        elif spam_selected:
            self.sentiment.set("")
            self.sarcasm.set("")
            self.mixed.set("")

    def _annotated_count(self) -> int:
        return sum(bool(row.get("language_vi_gold") in {"TRUE", "MIXED"} and row.get("spam_gold") and row.get("readable_gold") and (
            row.get("spam_gold") == "TRUE" or
            (row.get("sentiment_gold") and row.get("sarcasm_gold") and row.get("mixed_sentiment_gold"))
        )) for row in self.rows)

    @staticmethod
    def _legacy_row_done(row: dict[str, str]) -> bool:
        return row.get("annotation_status") == "SKIPPED" or row.get("language_vi_gold") == "FALSE" or bool(
            row.get("sentiment_gold") and row.get("sarcasm_gold") and
            row.get("mixed_sentiment_gold") and row.get("language_vi_gold")
        )

    @staticmethod
    def _row_done(row: dict[str, str]) -> bool:
        return row.get("annotation_status") == "SKIPPED" or row.get("language_vi_gold") == "FALSE" or bool(
            row.get("language_vi_gold") in {"TRUE", "MIXED"} and row.get("spam_gold") and row.get("readable_gold") and (
                row.get("spam_gold") == "TRUE" or
                (row.get("sentiment_gold") and row.get("sarcasm_gold") and row.get("mixed_sentiment_gold"))
            )
        )

    def _skipped_count(self) -> int:
        return sum(row.get("annotation_status") == "SKIPPED" for row in self.rows)

    def _non_vietnamese_count(self) -> int:
        return sum(row.get("language_vi_gold") == "FALSE" for row in self.rows)

    def _sentiment_count(self, label: str) -> int:
        return sum(row.get("sentiment_gold") == label for row in self.rows)

    def _flag_count(self, field: str) -> int:
        return sum(row.get(field) == "TRUE" for row in self.rows)

    def copy_text(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.rows[self.index].get("text", ""))
        self.update()

    def _write_checkpoint(self) -> None:
        fields = list(self.fields)
        for field in ("language_vi_gold", "spam_gold", "readable_gold", "annotation_status"):
            if field not in fields:
                fields.append(field)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.output.with_suffix(self.output.suffix + ".tmp")
        try:
            with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(self.rows)
            temporary.replace(self.output)
        except PermissionError:
            # Excel/LibreOffice may lock the target CSV. Keep navigation usable
            # and preserve the checkpoint in a separate file instead.
            fallback = self.checkpoint_fallback or self.output.with_name(
                f"{self.output.stem}_checkpoint{self.output.suffix}"
            )
            self.checkpoint_fallback = fallback
            with fallback.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(self.rows)
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            self.output = fallback

    def save_current(self) -> bool:
        if not self.language_vi.get():
            messagebox.showwarning("Thiếu nhãn", "Hãy chọn TRUE, MIXED hoặc FALSE cho Tiếng Việt.")
            return False
        if self.language_vi.get() in {"TRUE", "MIXED"} and not all((self.spam.get(), self.readable.get())):
            messagebox.showwarning("Thiếu nhãn", "Hãy chọn Spam và Readable TRUE hoặc FALSE.")
            return False
        if self.language_vi.get() in {"TRUE", "MIXED"} and self.spam.get() == "FALSE" and not all((self.sentiment.get(), self.sarcasm.get(), self.mixed.get())):
            messagebox.showwarning("Thiếu nhãn", "Câu Việt hoặc Việt-mixed cần chọn sentiment, sarcasm, mixed và spam.")
            return False
        row = self.rows[self.index]
        row.update({"sentiment_gold": self.sentiment.get(), "sarcasm_gold": self.sarcasm.get(), "mixed_sentiment_gold": self.mixed.get(), "language_vi_gold": self.language_vi.get(), "spam_gold": self.spam.get() or "FALSE", "readable_gold": self.readable.get() or "TRUE"})
        self._write_checkpoint()
        self._load_row()
        return True

    def _autosave_for_navigation(self) -> None:
        """Persist a complete selection without interrupting navigation."""
        language = self.language_vi.get()
        complete = language == "FALSE" or (
            language in {"TRUE", "MIXED"}
            and self.spam.get()
            and self.readable.get()
            and (self.spam.get() == "TRUE" or (self.sentiment.get() and self.sarcasm.get() and self.mixed.get()))
        )
        if not complete:
            return
        row = self.rows[self.index]
        row.update(
            {
                "sentiment_gold": self.sentiment.get(),
                "sarcasm_gold": self.sarcasm.get(),
                "mixed_sentiment_gold": self.mixed.get(),
                "language_vi_gold": language,
                "spam_gold": self.spam.get() or "FALSE",
                "readable_gold": self.readable.get() or "TRUE",
            }
        )
        self._write_checkpoint()

    def skip_current(self) -> None:
        row = self.rows[self.index]
        row["annotation_status"] = "SKIPPED"
        row["annotation_notes"] = "Chưa đủ ngữ cảnh hoặc không giải mã được câu."
        self._write_checkpoint()
        if self.index < len(self.rows) - 1:
            self.index += 1
            self._load_row()
        else:
            self._load_row()

    def next(self) -> None:
        self._autosave_for_navigation()
        if self.index < len(self.rows) - 1:
            self.index += 1
            self._load_row()

    def previous(self) -> None:
        self._autosave_for_navigation()
        if self.index > 0:
            self.index -= 1
            self._load_row()

    def export(self) -> None:
        self.save_current()
        output = filedialog.asksaveasfilename(initialfile=self.output.name, defaultextension=".csv", filetypes=[("CSV UTF-8", "*.csv")])
        if not output: return
        fields = list(self.fields)
        if "language_vi_gold" not in fields: fields.append("language_vi_gold")
        if "spam_gold" not in fields: fields.append("spam_gold")
        if "readable_gold" not in fields: fields.append("readable_gold")
        if "annotation_status" not in fields: fields.append("annotation_status")
        with Path(output).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.rows)
        messagebox.showinfo("Đã xuất", f"Đã xuất {len(self.rows)} câu:\n{output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("evaluation_raw_500_labeled.csv"))
    args = parser.parse_args()
    with args.input.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    for field in BOOLEAN_FIELDS:
        if field not in fields: fields.append(field)
    Annotator(rows, fields, args.output).mainloop()


if __name__ == "__main__":
    main()
