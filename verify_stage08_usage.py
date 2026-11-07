
"""Stage 8: Verify LLM token usage tracking."""

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback

from app.rag_workflow import build_stage8_workflow_graph


load_dotenv()

graph = build_stage8_workflow_graph()

question = (
    "When must generative AI use be disclosed "
    "in a research manuscript?"
)

# Track model usage during the complete graph execution.
with get_usage_metadata_callback() as callback:
    result = graph.invoke({"question": question})

usage = callback.usage_metadata

input_tokens = sum(
    details.get("input_tokens", 0)
    for details in usage.values()
)

output_tokens = sum(
    details.get("output_tokens", 0)
    for details in usage.values()
)

print("\n=== STAGE 8 TOKEN USAGE VERIFICATION ===")
print("Question:", question)
print("Answer:", result["answer"])
print("Input tokens:", input_tokens)
print("Output tokens:", output_tokens)
print("Total LLM tokens:", input_tokens + output_tokens)
print("Models:", list(usage.keys()))

if not usage:
    raise RuntimeError("No LLM token usage was captured.")

print("\nToken usage tracking: PASS")
