from monitor_pipeline import display_state


def test_running_task_status_overrides_stale_completed_report():
    state = display_state(
        {"state": "running"},
        {"run_finished_at": "2026-11-22T12:02:50+07:00"},
    )

    assert state == "RUNNING"


def test_report_is_used_only_when_task_status_is_missing():
    state = display_state(None, {"run_finished_at": "2026-11-22T12:02:50+07:00"})

    assert state.startswith("COMPLETED")


def test_terminal_marker_in_selected_log_overrides_stale_running_status():
    state = display_state(
        {"state": "running"},
        None,
        "Qwen4B review: 10/10 | Case 10 | 1.0 case/s | ETA: 0.0 min\nPipeline completed.",
    )

    assert state == "COMPLETED"
