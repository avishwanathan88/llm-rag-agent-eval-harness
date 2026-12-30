import json
import os
import time
from openai import OpenAI
from opentelemetry import trace
from pydantic import BaseModel

ORDERS_DB = {
    "ORD-1001": {"status": "shipped", "carrier": "BlueDart", "eta": "2027-01-04", "item": "Merino Wool Sweater"},
    "ORD-1002": {"status": "delayed", "carrier": "Delhivery", "eta": "2027-01-09", "item": "Classic Cotton Tee"},
}

POLICY_DOCS = {
    "returns": "Unworn items with tags attached may be returned within 30 days of delivery for a full refund. Final-sale accessories are non-returnable.",
    "shipping": "Standard shipping takes 3-5 business days. Express shipping takes 1-2 business days and costs $15.",
    "care": "Merino Wool Sweater: Machine wash cold on gentle wool cycle, lay flat to dry. Classic Cotton Tee: Machine wash warm.",
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up customer order status, carrier, and ETA by order ID (e.g., ORD-1001).",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": "Search store policies for returns, shipping, or garment care instructions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "enum": ["returns", "shipping", "care"]}
                },
                "required": ["topic"],
            },
        },
    },
]


class AgentResponse(BaseModel):
    query: str
    answer: str
    tools_called: list[str]
    tool_outputs: dict[str, str]
    latency_ms: float


def execute_tool(name: str, args: dict, tracer: trace.Tracer) -> str:
    with tracer.start_as_current_span(name) as span:
        span.set_attribute("openinference.span.kind", "TOOL")
        span.set_attribute("input.value", json.dumps(args))

        if name == "lookup_order":
            order_id = args.get("order_id", "").upper()
            result = ORDERS_DB.get(order_id, {"found": False, "error": f"Order {order_id} not found."})
        elif name == "search_policy":
            topic = args.get("topic", "").lower()
            result = {"topic": topic, "policy": POLICY_DOCS.get(topic, "No policy document found for this topic.")}
        else:
            result = {"error": f"Unknown tool: {name}"}

        serialized = json.dumps(result)
        span.set_attribute("output.value", serialized)
        return serialized


def run_support_agent(query: str, tracer: trace.Tracer) -> AgentResponse:
    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL") or None,
    )
    model = os.getenv("MODEL_NAME", "gpt-4o-mini")
    start = time.perf_counter()

    tools_called: list[str] = []
    tool_outputs: dict[str, str] = {}

    with tracer.start_as_current_span("support_agent_run") as root_span:
        root_span.set_attribute("openinference.span.kind", "CHAIN")
        root_span.set_attribute("input.value", query)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful apparel store support assistant. Always use tools to verify "
                    "order details or store policies before answering. Do not invent facts."
                ),
            },
            {"role": "user", "content": query},
        ]

        final_answer = ""
        for _ in range(3):
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOLS_SCHEMA,
                temperature=0.0,
            )
            msg = response.choices[0].message
            messages.append(msg)

            if not msg.tool_calls:
                final_answer = msg.content or ""
                break

            for tc in msg.tool_calls:
                fn_name = tc.function.name
                fn_args = json.loads(tc.function.arguments or "{}")
                output = execute_tool(fn_name, fn_args, tracer)
                tools_called.append(fn_name)
                tool_outputs[fn_name] = output
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": output})

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        root_span.set_attribute("output.value", final_answer)

    return AgentResponse(
        query=query,
        answer=final_answer,
        tools_called=tools_called,
        tool_outputs=tool_outputs,
        latency_ms=latency_ms,
    )

