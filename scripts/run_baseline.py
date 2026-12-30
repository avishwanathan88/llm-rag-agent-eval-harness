import json
from pathlib import Path
from dotenv import load_dotenv
from src.agent.support_agent import run_support_agent
from src.observability.tracer import export_spans_to_jsonl, init_tracing

load_dotenv()

DATASET_PATH = Path("data/golden_dataset.jsonl")
RESULTS_PATH = Path("data/baseline_results.jsonl")
TRACES_PATH = Path("data/baseline_traces.jsonl")


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Missing {DATASET_PATH}. Create your golden dataset first!")

    tracer = init_tracing()
    cases = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    results = []
    for case in cases:
        print(f"Running [{case['id']}]: {case['query']}")
        resp = run_support_agent(case["query"], tracer)
        results.append({
            "id": case["id"],
            "category": case["category"],
            "expected_tools": case["expected_tools"],
            "ground_truth_facts": case["ground_truth_facts"],
            **resp.model_dump(),
        })

    with RESULTS_PATH.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")

    span_count = export_spans_to_jsonl(TRACES_PATH)
    print(f"\nSaved {len(results)} responses to {RESULTS_PATH}")
    print(f"Exported {span_count} Phoenix spans to {TRACES_PATH}")


if __name__ == "__main__":
    main()

