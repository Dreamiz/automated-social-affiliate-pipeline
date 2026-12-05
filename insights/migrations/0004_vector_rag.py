from django.db import migrations


def create_vector_table(apps, schema_editor):
    if schema_editor.connection.vendor != "postgresql":
        return
    schema_editor.execute("CREATE EXTENSION IF NOT EXISTS vector")
    schema_editor.execute(
        """
        CREATE TABLE IF NOT EXISTS insights_rag_embedding (
            id BIGSERIAL PRIMARY KEY,
            namespace VARCHAR(40) NOT NULL,
            source_key VARCHAR(220) NOT NULL,
            text_content TEXT NOT NULL,
            metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
            embedding vector(384) NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            CONSTRAINT insights_rag_embedding_namespace_key UNIQUE (namespace, source_key)
        )
        """
    )
    schema_editor.execute(
        "CREATE INDEX IF NOT EXISTS insights_rag_embedding_hnsw_idx "
        "ON insights_rag_embedding USING hnsw (embedding vector_cosine_ops)"
    )
    schema_editor.execute(
        "CREATE INDEX IF NOT EXISTS insights_rag_embedding_namespace_idx "
        "ON insights_rag_embedding (namespace)"
    )


def drop_vector_table(apps, schema_editor):
    if schema_editor.connection.vendor == "postgresql":
        schema_editor.execute("DROP TABLE IF EXISTS insights_rag_embedding")


class Migration(migrations.Migration):
    dependencies = [("insights", "0003_affiliate_product_source_metadata")]
    operations = [migrations.RunPython(create_vector_table, drop_vector_table)]
