"""Summarize the fixed-budget pilot from its saved trial records."""
import json
import sys
from statistics import median

with open(sys.argv[1], encoding="utf-8") as source:
    report = json.load(source)
if all("fact_page" in case for case in report["cases"]):
    print("| Fact page | Distractor page | Target | Policy | Resident pages | Fact retained | Answer | Correct |")
    print("| ---: | --- | --- | --- | --- | --- | --- | --- |")
    for case in report["cases"]:
        for policy, diag in case["diagnostics"].items():
            resident = diag["resident_at_answer"]
            pages = ", ".join(map(str, resident))
            answer = " ".join(diag["text"].split()) or "(empty)"
            fact_page = case["fact_page"]
            distractor = case.get("distractor_page")
            print(f"| {fact_page} | {distractor if distractor is not None else '-'} | {case['target']} | {policy} | {pages} | {fact_page in resident} | {answer} | {diag['correct']} |")
    sys.exit(0)

if all(not case["trials"] for case in report["cases"]):
    print("| Fact position | Target | Policy | First word correct | Generated text | Evicted pages |")
    print("| --- | --- | --- | --- | --- | --- |")
    for case in report["cases"]:
        for policy, diag in case["diagnostics"].items():
            answer = " ".join(diag["text"].split()) or "(empty)"
            victims = ", ".join(str(e["evicted"]) for e in diag["evictions"])
            print(f"| {case['position']} | {case['target']} | {policy} | {diag['correct']} | {answer} | {victims} |")
    sys.exit(0)

print("| Fact position | Policy | First word correct | Resident KV MiB | TTFT ms | Subsequent ms/token |")
print("| --- | --- | --- | ---: | ---: | ---: |")
for case in report["cases"]:
    for policy, diag in case["diagnostics"].items():
        trials = [r for r in case["trials"] if r["policy"] == policy]
        first = median(r["ttft_ms"] for r in trials)
        subsequent = median(r["tpot_ms"] for r in trials)
        size = diag["resident_bytes"] / 2**20
        print(f"| {case['position']} | {policy} | {diag['correct']} | {size:g} | {first:.1f} | {subsequent:.1f} |")
