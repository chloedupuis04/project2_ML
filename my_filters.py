"""
Selection filters for the data pipeline (README §5.1): "filter": "my_filters:<function>" in a data config.
A filter only keeps or drops a document; it never changes it.
"""


def gsm8k_short(document, record):
    """GSM8K problems solved with 1 or 2 calculator calls (gsm8k_easy: at most 2 calculation steps)."""
    parts = document["messages"][-1]["content"]
    if isinstance(parts, str):
        return False
    return 1 <= sum(part["type"] == "python" for part in parts) <= 2
