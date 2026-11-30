"""Summarize the fixed-budget pilot from its saved trial records."""
import json
import sys
from statistics import median

with open(sys.argv[1], encoding="utf-8") as source:
    report = json.load(source)
print("| Fact position | Policy | First word correct | Resident KV MiB | TTFT ms | Subsequent ms/token |")
print("| --- | --- | --- | ---: | ---: | ---: |")
for case in report["cases"]:
    for policy, diag in case["diagnostics"].items():
        trials = [r for r in case["trials"] if r["policy"] == policy]
        first = median(r["ttft_ms"] for r in trials)
        subsequent = median(r["tpot_ms"] for r in trials)
        size = diag["resident_bytes"] / 2**20
        print(f"| {case['position']} | {policy} | {diag['correct']} | {size:g} | {first:.1f} | {subsequent:.1f} |")
