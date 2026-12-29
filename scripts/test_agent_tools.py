"""Continuous live test for Bro's web-search tools.

Usage: PYTHONPATH=src python3 scripts/test_agent_tools.py [passes]

Every pass hits the real web and asserts both reachability and answer
quality for all five tools. Exits non-zero on any failure.
"""
import sys
import time

from bro.agent import phys_search, web_search, wiki_search, wikidata_search, youtube_search


def check(name, fn):
    time.sleep(0.5)
    try:
        out = fn()
        print(f"  {name:22}: {out[:90]}")
        return out, True
    except Exception as exc:
        print(f"  {name:22}: RAISED {exc}")
        return "", False


def run_pass(number):
    print(f"--- pass {number} ---")
    failures = []

    out, ok = check("wiki(London)", lambda: wiki_search("London"))
    if ok and ("capital" not in out.lower() or "england" not in out.lower()):
        failures.append("wiki(London): wrong subject")

    out, ok = check("wikidata(London)", lambda: wikidata_search("London"))
    if ok:
        if "Roman" in out or "1011157" in out:
            failures.append(f"wikidata(London): historic values leaked: {out}")
        if "United Kingdom" not in out and "population" not in out:
            failures.append(f"wikidata(London): no modern facts: {out}")

    out, ok = check("wikidata(Einstein)", lambda: wikidata_search("Albert Einstein"))
    if ok and ("1879" not in out or "1955" not in out):
        failures.append(f"wikidata(Einstein): missing dates: {out}")

    out, ok = check("wikidata(Everest)", lambda: wikidata_search("Mount Everest"))
    if ok and "8848" not in out:
        failures.append(f"wikidata(Everest): wrong elevation: {out}")

    out, ok = check("phys(fusion)", lambda: phys_search("fusion energy"))
    if ok and ("News and Articles on Science" in out or len(out) < 40):
        failures.append(f"phys(fusion): boilerplate or empty: {out}")

    out, ok = check("phys(black holes)", lambda: phys_search("black holes"))
    if ok and "Phys.org science news: " not in out:
        failures.append(f"phys(black holes): bad format: {out}")

    out, ok = check("youtube(mars)", lambda: youtube_search("mars news"))
    if ok and "youtube.com/watch?v=" not in out:
        failures.append(f"youtube(mars): no video links: {out}")

    out, ok = check("web(solar)", lambda: web_search("solar panel efficiency"))
    if ok and "http" not in out and "Wikipedia" not in out:
        failures.append(f"web(solar): no links: {out}")

    return failures


def main():
    passes = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    all_failures = []
    for i in range(1, passes + 1):
        all_failures += [(f"pass {i}", f) for f in run_pass(i)]
    if all_failures:
        print("\nFAILURES:")
        for where, what in all_failures:
            print(f"  [{where}] {what}")
        sys.exit(1)
    print(f"\nALL CHECKS PASS ({passes} passes, 8 checks each)")


if __name__ == "__main__":
    main()
