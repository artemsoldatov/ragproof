from dataclasses import dataclass

DOCUMENTS: list[tuple[str, str]] = [
    (
        "billing.md",
        "Aurora Cloud bills monthly in arrears. The free tier includes 10 gigabytes of "
        "storage. Invoices are issued on the first day of each month.",
    ),
    (
        "regions.md",
        "Aurora Cloud runs in five regions. The default region is eu-central. Data never "
        "leaves the region it was written to.",
    ),
    (
        "auth.md",
        "Aurora Cloud uses API keys for authentication. An API key can be rotated at any "
        "time from the dashboard. Keys are shown only once at creation.",
    ),
    (
        "limits.md",
        "The maximum object size is 50 megabytes. Rate limits are 100 requests per second "
        "on the free tier and 1000 requests per second on the pro tier.",
    ),
    (
        "support.md",
        "Support responds within 24 hours on the free tier. Pro customers get a four hour "
        "response time. Support is available in English only.",
    ),
    (
        "backups.md",
        "Backups run every night at 02:00 UTC. Backups are retained for 30 days. A backup "
        "can be restored from the dashboard.",
    ),
]


@dataclass(frozen=True)
class GoldenQuestion:
    question: str
    expected: str  # a phrase that must appear in the grounding chunk / answer


QUESTIONS: list[GoldenQuestion] = [
    GoldenQuestion("How much storage does the free tier include?", "10 gigabytes"),
    GoldenQuestion("What is the default region?", "eu-central"),
    GoldenQuestion("How does Aurora Cloud authenticate requests?", "api keys"),
    GoldenQuestion("What is the maximum object size?", "50 megabytes"),
    GoldenQuestion("How fast does support respond for pro customers?", "four hour"),
    GoldenQuestion("How long are backups retained?", "30 days"),
    GoldenQuestion("What is the rate limit on the pro tier?", "1000 requests"),
    GoldenQuestion("When do backups run?", "02:00"),
]
