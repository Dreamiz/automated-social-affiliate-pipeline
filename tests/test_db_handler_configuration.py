from db_handler import get_connection_pool_settings


def test_database_url_takes_priority_for_managed_postgres(monkeypatch):
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://app:secret@example.test:5432/social?sslmode=require",
    )
    monkeypatch.setenv("DB_HOST", "ignored-host")

    settings = get_connection_pool_settings()

    assert settings["dsn"].startswith("postgresql://app:")
    assert settings["connect_timeout"] == 10
    assert "host" not in settings


def test_local_database_fields_remain_supported_when_no_dsn(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("DB_HOST", "localhost")
    monkeypatch.setenv("DB_NAME", "affiliate_platform")
    monkeypatch.setenv("DB_USER", "affiliate")
    monkeypatch.setenv("DB_PASSWORD", "local")
    monkeypatch.setenv("DB_PORT", "5432")

    settings = get_connection_pool_settings()

    assert settings["host"] == "localhost"
    assert settings["database"] == "affiliate_platform"
    assert settings["user"] == "affiliate"
    assert settings["port"] == "5432"
