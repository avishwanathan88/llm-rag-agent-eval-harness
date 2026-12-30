import json
from pathlib import Path
import phoenix as px
from openinference.instrumentation.openai import OpenAIInstrumentor
from opentelemetry import trace
from phoenix.client import Client
from phoenix.otel import register

def init_tracing(project_name: str = "support-agent-eval"):
    """Launch local Arize Phoenix collector and auto-instrument OpenAI/LLM calls."""
    session = px.launch_app()
    tracer_provider = register(
        project_name=project_name,
        endpoint="http://localhost:6006/v1/traces",
    )
    OpenAIInstrumentor().instrument(tracer_provider=tracer_provider)
    tracer = trace.get_tracer(__name__)
    print(f"Arize Phoenix UI running at: {session.url}")
    return tracer

def export_spans_to_jsonl(output_path: Path, project_name: str = "support-agent-eval") -> int:
    """Export captured Phoenix spans to a local JSONL file for offline evaluation."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    client = Client()
    df = client.spans.get_spans_dataframe(project_identifier=project_name)
    if df is None or df.empty:
        return 0

    records = json.loads(df.to_json(orient="records", date_format="iso"))
    with output_path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row) + "\n")
    return len(records)
