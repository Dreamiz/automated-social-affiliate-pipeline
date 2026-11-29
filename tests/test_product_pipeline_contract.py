from run_product_pipeline import STAGE_ORDER, _command_for


def test_product_pipeline_has_no_channel_discovery_stage():
    assert STAGE_ORDER == ("metadata", "comments", "nlp", "catalog", "intent")
    commands = [_command_for(stage) for stage in STAGE_ORDER]
    assert all("channel_discovery.py" not in command for command in commands)


def test_product_pipeline_uses_canonical_data_to_final_entry_points():
    assert _command_for("metadata")[-1] == "video_short_ingestion.py"
    assert _command_for("comments")[-1] == "run_comments_by_channel.py"
    assert _command_for("nlp")[-1] == "run_test_pipeline.py"
    assert _command_for("catalog")[-2:] == ["manage.py", "sync_accesstrade_catalog"]
    assert _command_for("intent")[-2:] == ["manage.py", "process_purchase_intent"]
