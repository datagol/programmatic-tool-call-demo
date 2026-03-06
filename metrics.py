"""Metrics collection for comparing agent runs."""

from langchain_core.messages import AIMessage


class Metrics:
    def __init__(self, label: str):
        self.label = label
        self.api_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.per_call: list[dict] = []
        self.final_answer = ""
        self.elapsed = 0.0

    @classmethod
    def from_result(cls, label: str, result: dict, elapsed: float) -> "Metrics":
        m = cls(label)
        m.elapsed = elapsed
        call_num = 0

        for msg in result.get("messages", []):
            if isinstance(msg, AIMessage) and msg.usage_metadata:
                call_num += 1
                meta = msg.usage_metadata
                inp = meta.get("input_tokens", 0)
                out = meta.get("output_tokens", 0)
                m.input_tokens += inp
                m.output_tokens += out
                m.per_call.append({"call": call_num, "input": inp, "output": out})

        m.api_calls = call_num

        for msg in reversed(result.get("messages", [])):
            if isinstance(msg, AIMessage) and isinstance(msg.content, str) and msg.content:
                m.final_answer = msg.content
                break

        return m

    def print_summary(self):
        print(f"\n{'─' * 50}")
        print(f"  {self.label}")
        print(f"{'─' * 50}")
        print(f"  API round-trips:    {self.api_calls}")
        print(f"  Total input tokens: {self.input_tokens:,}")
        print(f"  Total output tokens:{self.output_tokens:,}")
        print(f"  Total tokens:       {self.input_tokens + self.output_tokens:,}")
        if self.per_call:
            last = self.per_call[-1]
            print(f"  Final-call input:   {last['input']:,}  (context at end)")
        print(f"  Wall-clock time:    {self.elapsed:.2f}s")
        print()
        print("  Per-call breakdown:")
        for c in self.per_call:
            print(f"    Call #{c['call']:>2}: {c['input']:>6,} in / {c['output']:>6,} out")
        print()
