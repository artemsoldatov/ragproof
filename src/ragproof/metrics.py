from prometheus_client import Counter, Histogram

questions_total = Counter("questions_total", "Questions asked")
refusals_total = Counter("refusals_total", "Questions refused", ["reason"])
ask_latency = Histogram(
    "ask_latency_seconds",
    "End-to-end /ask latency",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
