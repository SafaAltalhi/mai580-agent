"""Stage 14 observed LLM usage guard: limits calls and detects cost overruns.

Token-based cost is ESTIMATED from observed usage. It cannot guarantee a hard
USD ceiling because a call may incur charges before its response is received,
and nested graphs may not propagate callbacks. See the README.
"""
from langchain_core.callbacks import BaseCallbackHandler


class CostBudgetCallback(BaseCallbackHandler):
    raise_error = True

    def __init__(self, max_calls=12, budget_usd=0.10,
                 input_per_million=0.40, output_per_million=1.60):
        super().__init__()
        self.max_calls = max_calls
        self.budget_usd = budget_usd
        self.input_per_million = input_per_million
        self.output_per_million = output_per_million
        self.calls = 0
        self.observed_cost_usd = 0.0

    def _begin(self):
        if self.calls >= self.max_calls or self.observed_cost_usd >= self.budget_usd:
            raise RuntimeError('Stage 14 LLM usage budget reached')
        self.calls += 1

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
        self._begin()

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self._begin()

    def on_llm_end(self, response, *, run_id, **kwargs):
        output = getattr(response, 'llm_output', None) or {}
        tokens = output.get('token_usage') or {}
        inp = tokens.get('prompt_tokens', 0) or 0
        out = tokens.get('completion_tokens', 0) or 0
        if not inp and not out:
            # Some model integrations expose usage only on AIMessage.
            for group in getattr(response, 'generations', []) or []:
                for gen in group:
                    usage = getattr(getattr(gen, 'message', None), 'usage_metadata', None) or {}
                    inp += usage.get('input_tokens', 0) or 0
                    out += usage.get('output_tokens', 0) or 0
        self.observed_cost_usd += (inp*self.input_per_million+out*self.output_per_million)/1_000_000
        if self.observed_cost_usd > self.budget_usd:
            raise RuntimeError('Observed model cost exceeded the configured safety budget')
