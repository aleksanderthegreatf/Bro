"""Bro's web-search agent: wraps the char transformer with tool markers.

The model was trained on lessons showing this exact format:

    Q: <question>
    A: [WIKI: <query>]
    [WIKI_RESULT]: <fact>
    A: <final answer>

Supported tools: [WIKI:], [WIKIDATA:], [YOUTUBE:], [PHYS:] (phys.org),
[SEARCH:] (general web via DuckDuckGo Lite). The agent parses the marker,
runs the search, feeds the result back, and lets the model answer.
"""
import argparse
import html
import json
import re
import sys
import time
import urllib.parse
import urllib.request

import numpy as np

from .network import Transformer
from .tokenizer import CharTokenizer

USER_AGENT = "Mozilla/5.0 (compatible; bro-agent/1.0)"
MARKER_RE = re.compile(r"\[(WIKI|WIKIDATA|YOUTUBE|PHYS|SEARCH):\s*([^\]]+)\]")


def _get(url, timeout=12, data=None, headers=None, attempts=3):
    """HTTP GET with retry - one dropped connection is not an answer."""
    base_headers = {"User-Agent": USER_AGENT, "Accept-Language": "en",
                    **(headers or {})}
    last_exc = None
    for attempt in range(attempts):
        request = urllib.request.Request(url, data=data,
                                         headers=base_headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read().decode("utf-8", errors="replace")
        except Exception as exc:
            last_exc = exc
            if attempt < attempts - 1:
                time.sleep(1 + attempt)
    raise last_exc


def _get_json(url, timeout=12, data=None, headers=None):
    return json.loads(_get(url, timeout=timeout, data=data, headers=headers))


def wiki_search(query):
    """Wikipedia: full-text search, then the top page's intro extract."""
    try:
        hits = _get_json(
            "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
                "action": "query", "format": "json", "list": "search",
                "srsearch": query, "srlimit": "3"}),
            timeout=10).get("query", {}).get("search", [])
        if not hits:
            return "No Wikipedia results found."
        title = hits[0]["title"]
        pages = _get_json(
            "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode({
                "action": "query", "format": "json", "prop": "extracts",
                "exintro": "1", "explaintext": "1", "exsentences": "3",
                "titles": title, "redirects": "1"}),
            timeout=10).get("query", {}).get("pages", {})
        for page in pages.values():
            extract = page.get("extract")
            if extract:
                return f"{title}: {extract.strip()}"
        snippet = re.sub(r"<[^>]+>", "", hits[0].get("snippet", "")).strip()
        return f"{title}: {snippet}" if snippet else "No Wikipedia summary found."
    except Exception as exc:
        return f"Wikipedia lookup failed: {exc}"


WIKIDATA_PROPS = {
    "P1082": "population", "P2044": "elevation", "P2043": "length",
    "P36": "capital", "P17": "country", "P569": "date of birth",
    "P570": "date of death", "P50": "author", "P571": "founded",
    "P577": "publication date", "P170": "creator", "P57": "director",
}


def _best_snak(snak_list):
    """Pick the best claim: preferred rank over normal, never deprecated;
    among equals, the most recent point-in-time qualifier wins (so London's
    population is today's, not Rome's)."""
    ranked = [s for s in snak_list if s.get("rank") != "deprecated"]
    if not ranked:
        return None
    preferred = [s for s in ranked if s.get("rank") == "preferred"]
    pool = preferred or ranked

    def point_in_time(snak):
        try:
            return snak["qualifiers"]["P585"][0]["datavalue"]["value"]["time"]
        except (KeyError, IndexError, TypeError):
            return ""

    return max(pool, key=point_in_time)


def _render_time(value):
    t = value.get("time", "")
    precision = value.get("precision", 9)
    if precision >= 11 and len(t) >= 11:
        return t[1:11]
    if precision >= 10 and len(t) >= 8:
        return t[1:8]
    return t[1:5]


def _wd_api(params, attempts=3):
    """Wikidata API call with retry - throttled responses back off
    exponentially and honour Retry-After instead of failing the lookup."""
    last_exc = None
    for attempt in range(attempts):
        try:
            return _get_json(
                "https://www.wikidata.org/w/api.php?"
                + urllib.parse.urlencode(dict(params, format="json")),
                timeout=10)
        except Exception as exc:
            last_exc = exc
            if attempt < attempts - 1:
                wait = min(2.0 ** attempt, 10.0)
                headers = getattr(exc, "headers", None)
                if headers is not None:
                    try:
                        wait = max(wait, float(headers.get("Retry-After", 0)))
                    except (TypeError, ValueError):
                        pass
                time.sleep(wait)
    raise last_exc


def wikidata_search(query):
    """Wikidata: structured facts - exact numbers for measurements, dates."""
    found = []
    lookup_error = None
    for attempt in range(2):
        try:
            found = _wd_api({
                "action": "wbsearchentities", "search": query,
                "language": "en", "limit": 1}).get("search", [])
        except Exception as exc:
            lookup_error = exc
            found = []
        if found:
            break
        if attempt == 0:
            time.sleep(1)
    if not found:
        if lookup_error is not None:
            return f"Wikidata lookup failed: {lookup_error}"
        return "No Wikidata results found."
    entity = found[0]
    try:
        claims = _wd_api({
            "action": "wbgetentities", "ids": entity["id"],
            "props": "claims", "languages": "en"}).get(
            "entities", {}).get(entity["id"], {}).get("claims", {})
    except Exception as exc:
        return f"Wikidata lookup failed: {exc}"
    names, refs = [], []
    for prop_id, label in WIKIDATA_PROPS.items():
        snak = _best_snak(claims.get(prop_id, []))
        if snak is None:
            continue
        value = snak.get("mainsnak", {}).get("datavalue", {}).get("value")
        if isinstance(value, dict):
            if "amount" in value:
                names.append(f"{label}: {value['amount'].lstrip('+')}")
            elif "time" in value:
                names.append(f"{label}: {_render_time(value)}")
            elif "id" in value:
                refs.append(value["id"])
                names.append(f"{label}: (value {value['id']})")
    if not names:
        return "No Wikidata facts found."
    text = "; ".join(names[:8])
    if refs:
        try:
            labels = _get_json(
                "https://www.wikidata.org/w/api.php?" + urllib.parse.urlencode({
                    "action": "wbgetentities", "ids": "|".join(refs[:8]),
                    "props": "labels", "languages": "en", "format": "json"}),
                timeout=10).get("entities", {})
            for qid, ent in labels.items():
                name = ent.get("labels", {}).get("en", {}).get("value")
                if name:
                    text = text.replace(f"(value {qid})", name)
        except Exception:
            pass
    return f"{entity.get('label', entity['id'])}: {text}"


def youtube_search(query):
    """YouTube via its public web-client endpoint - fresh-news signal."""
    body = json.dumps({
        "context": {"client": {"clientName": "WEB",
                               "clientVersion": "2.20240101.00.00",
                               "hl": "en", "gl": "US"}},
        "query": query,
    }).encode("utf-8")
    try:
        data = _get_json(
            "https://www.youtube.com/youtubei/v1/search?prettyPrint=false",
            timeout=12, data=body,
            headers={"Content-Type": "application/json"})
    except Exception:
        return "No YouTube results found."

    def walk(node, videos):
        if isinstance(node, dict):
            if "videoRenderer" in node:
                video = node["videoRenderer"]
                title = "".join(run.get("text", "") for run in
                                video.get("title", {}).get("runs", []))
                video_id = video.get("videoId", "")
                if video_id and title:
                    videos.append(f"{title} (youtube.com/watch?v={video_id})")
                return
            for value in node.values():
                walk(value, videos)
        elif isinstance(node, list):
            for value in node:
                walk(value, videos)

    videos: list = []
    walk(data.get("contents", {}), videos)
    if not videos:
        return "No YouTube results found."
    return "Latest on YouTube: " + "; ".join(videos[:3])


PHYS_BOILERPLATE = re.compile(
    r"news and articles on science|phys\.org$|^home\b|^search results",
    re.IGNORECASE)


def _clean_phys_title(title):
    title = html.unescape(re.sub(r"<[^>]+>", "", title))
    title = re.sub(r"\s+", " ", title)
    title = re.sub(r"\s*-\s*Phys\.?[Oo]rg\.?\s*$", "", title).strip(" -|")
    return title


def phys_search(query):
    """Phys.org science news: Google News RSS (reliable) first, direct
    scrape of phys.org's own search as fallback."""
    results = []
    try:
        rss = _get(
            "https://news.google.com/rss/search?q="
            + urllib.parse.quote(f"site:phys.org {query}")
            + "&hl=en-GB&gl=GB&ceid=GB:en", timeout=12)
        for title in re.findall(r"<item>\s*<title>(.*?)</title>", rss):
            title = _clean_phys_title(title)
            if len(title) < 25 or PHYS_BOILERPLATE.search(title):
                continue
            if title not in results:
                results.append(title)
            if len(results) >= 3:
                break
    except Exception:
        pass
    if not results:
        try:
            page = _get("https://phys.org/search/?search="
                        + urllib.parse.quote(query), timeout=12,
                        headers={"User-Agent":
                                 "Mozilla/5.0 (X11; Linux x86_64; rv:130.0) "
                                 "Gecko/20100101 Firefox/130.0",
                                 "Accept": "text/html,application/xhtml+xml",
                                 "Referer": "https://phys.org/"})
        except Exception:
            page = ""
        seen = set()
        for match in re.finditer(
                r'<a[^>]+href="(/news/[^"]+)"[^>]*>(.*?)</a>', page,
                flags=re.S):
            title = _clean_phys_title(match.group(2))
            path = match.group(1).split("?")[0].rstrip("/")
            if (len(title) < 25 or path in seen
                    or PHYS_BOILERPLATE.search(title)):
                continue
            seen.add(path)
            results.append(f"{title} (phys.org{path})")
            if len(results) >= 3:
                break
    if not results:
        return "No Phys.org results found."
    return "Phys.org science news: " + "; ".join(results)


def web_search(query):
    """General web search via DuckDuckGo Lite, Wikipedia as fallback."""
    try:
        page = _get("https://lite.duckduckgo.com/lite/?q="
                    + urllib.parse.quote(query), timeout=12)
    except Exception:
        page = ""
    results, seen = [], set()
    for match in re.finditer(
            r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', page, flags=re.S):
        url = urllib.parse.unquote(match.group(1))
        title = re.sub(r"<[^>]+>", "", match.group(2)).strip()
        if url.startswith("//duckduckgo.com/l/?uddg="):
            url = urllib.parse.unquote(
                url.split("uddg=")[1].split("&")[0])
        if not url.startswith(("http://", "https://")):
            continue
        if "duckduckgo.com" in url or url in seen or not title:
            continue
        seen.add(url)
        results.append(f"{title} ({url})")
        if len(results) >= 3:
            break
    if not results:
        return wiki_search(query)
    return "Web results: " + "; ".join(results)


TOOLS = {
    "WIKI": wiki_search,
    "WIKIDATA": wikidata_search,
    "YOUTUBE": youtube_search,
    "PHYS": phys_search,
    "SEARCH": web_search,
}

SYSTEM = "System: You can search the web.\n"


def generate(model, tokenizer, prompt, n_chars=140, temperature=0.8,
             top_k=20, rng=None, deadline=None):
    rng = rng if rng is not None else np.random.default_rng(0)
    context = model.config.context
    ids = tokenizer.encode(prompt) or tokenizer.encode("\n")
    ids = ids[-context:]
    out = list(ids)
    for _ in range(n_chars):
        if deadline is not None and time.time() > deadline:
            break
        window = np.array(out[-context:], dtype=np.int64)[None, :]
        logits = model.forward(window)
        logits = logits[0, -1] / max(temperature, 1e-6)
        if top_k and top_k < len(logits):
            cutoff = np.sort(logits)[-top_k]
            logits = np.where(logits < cutoff, -1e9, logits)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        out.append(int(rng.choice(len(probs), p=probs)))
    return tokenizer.decode(out[len(ids):])


def ask(model, tokenizer, question, max_tool_calls=3, temperature=0.8,
        top_k=20, rng=None, prior_turns="", max_new_chars=140,
        deadline=None):
    conversation = (SYSTEM + prior_turns + f"Q: {question}\nA: ")
    context = model.config.context
    used_tools = 0
    for _ in range(max_tool_calls + 1):
        if deadline is not None and time.time() > deadline:
            break
        completion = generate(model, tokenizer, conversation[-context:],
                              n_chars=max_new_chars, temperature=temperature,
                              top_k=top_k, rng=rng, deadline=deadline)
        match = MARKER_RE.search(completion)
        if match and used_tools < max_tool_calls:
            name, query = match.group(1), match.group(2).strip()
            result = TOOLS[name](query)[:220]
            conversation += (f"[{name}: {query}]\n[{name}_RESULT]: {result}\nA: ")
            used_tools += 1
            continue
        answer = completion.split("\nQ:")[0].strip()
        return answer if answer else "I could not form an answer."
    fallback = conversation.split("\nA: ")[-1].strip()
    return fallback if fallback else "I am still thinking - try again in a moment."


def main():
    parser = argparse.ArgumentParser(
        description="Bro: chat with the model; it can search Wikipedia, "
                    "Wikidata, YouTube, Phys.org and the web")
    parser.add_argument("--ckpt", default="checkpoints/bro_v1")
    parser.add_argument("question", nargs="*", help="one question, or none for chat mode")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-tool-calls", type=int, default=3)
    args = parser.parse_args()
    model, tokenizer = Transformer.load(args.ckpt)
    rng = np.random.default_rng()
    if args.question:
        print(ask(model, tokenizer, " ".join(args.question),
                  max_tool_calls=args.max_tool_calls,
                  temperature=args.temperature, top_k=args.top_k, rng=rng))
        return
    print("Bro ready. Type a question, or 'exit' to quit.")
    while True:
        try:
            question = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question or question.lower() in ("exit", "quit"):
            break
        try:
            print("bro>", ask(model, tokenizer, question,
                              max_tool_calls=args.max_tool_calls,
                              temperature=args.temperature,
                              top_k=args.top_k, rng=rng))
        except Exception as exc:
            print(f"bro> error: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
