"""Grade one answer, and check that each answer key's accepted request is on its docs page
(`python -B -m judge.grade SET.jsonl`, reads the docs pages, no API keys)."""

from __future__ import annotations

import html
import http.client
import json
import re
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

from .checks import grade as grade_call

# HTTP statuses confirming a docs URL is gone (not merely browser-gated like 403 or a JS shell).
DEAD_HTTP_STATUSES = frozenset({404, 410})


# Vendors whose docs put a path segment in the base URL, so their pages and guides write paths without it
# (UKG: base https://{hostname}/api, paths /v1/...).
BASE_SEGMENT = {"ukg": "api"}


def grade(question: dict, answer: str) -> bool:
    base = BASE_SEGMENT.get(str(question.get("vendor") or "").split("-")[0].lower())
    return grade_call(question["retrieval_key"]["accepted"], answer, base)


SAP_TOPIC = re.compile(r"https://help\.sap\.com/docs/([^/]+)/([^/]+)/([^/?#]+)")
SAP_LOCK = threading.Lock()  # help.sap.com answers parallel requests with 403 Access Denied


def _fetch_with_status(url: str, timeout: int = 20) -> tuple[str | None, int | None]:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", "replace"), getattr(response, "status", 200)
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        return None, code
    except (OSError, ValueError, http.client.HTTPException):
        return None, None


def _fetch(url: str, timeout: int = 20) -> str | None:
    return _fetch_with_status(url, timeout=timeout)[0]


@cache
def _page_status(url: str) -> tuple[str | None, int | None]:
    """(plain text or None, HTTP status or None). SAP Help draws its pages with scripts, so its pages are read from
    the page content service the scripts load."""
    url = url.split("#")[0]
    if topic := SAP_TOPIC.match(url):
        product, deliverable, file = topic.groups()
        found = {"product_url": product, "deliverable_url": deliverable, "topic_url": file, "version": "LATEST"}
        with SAP_LOCK:
            meta, status = _fetch_with_status("https://help.sap.com/http.svc/deliverableMetadata?" + urllib.parse.urlencode(found))
        try:
            data = json.loads(meta)["data"]
            ask = {"deliverableInfo": 1, "deliverable_id": data["deliverable"]["id"], "buildNo": data["deliverable"]["buildNo"]}
            with SAP_LOCK:
                content, status = _fetch_with_status("https://help.sap.com/http.svc/pagecontent?" + urllib.parse.urlencode({**ask, "file_path": data["filePath"]}))
            return (_text(json.loads(content)["data"]["body"]) or None), status
        except (TypeError, ValueError, KeyError):
            return None, status
    text, status = _fetch_with_status(url)
    if text is None:
        return None, status
    text = _text(text)
    return (text if len(text) >= 2000 else None), status


def _page(url: str) -> str | None:
    """A docs page as plain text, or None when it cannot be read without a browser."""
    return _page_status(url)[0]


def _text(page: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", page)).replace("\\", "")


def _shows(right: dict, page: str) -> bool:
    """Whether a docs page writes the accepted request: the SOAP operation; else the last three path segments,
    with any placeholder or version standing for whatever the page puts there and any key in parentheses after a
    segment, as in `User('cgrant')/teamMembersSize`. An OData entity set or function import (`/odata/v2/<Name>`)
    is often shown only by name on its reference page, so the bare name counts when no URI on the page puts it
    under another path (`/odata/v2/restricted/<Name>`)."""
    if right.get("soap"):
        return right["soap"] in page
    path = re.sub(r"\([^)]*\)", "", right["address"].split("?")[0]).strip("/").split("/")
    if len(path) == 3 and path[0] == "odata" and re.fullmatch(r"v\d+", path[1]):
        name = re.escape(path[2])
        if re.search(rf"odata/v\d+/\s*{name}\b", page, re.IGNORECASE):
            return True
        return not re.search(rf"/\s*{name}\b", page) and bool(re.search(rf"\b{name}\b", page))
    parts = [r"[^/\s]*" if p.startswith("{") or re.fullmatch(r"v\d+(\.\d+)?", p) else re.escape(p) for p in path[-3:]]
    return bool(re.search(r"(?:\([^)]*\))?/\s*".join(parts), page, re.IGNORECASE))


def check_urls(question: dict) -> dict:
    """Structured reachability and match result for one question's docs URLs.

    Distinguishes confirmed dead URLs (HTTP 404/410) from browser-gated/unreadable URLs (e.g. HTTP 403 or JS shell).
    """
    key = question["retrieval_key"]
    urls = list(dict.fromkeys(key.get("docs") or [question["source_url"]]))
    fetched = [(url, *_page_status(url)) for url in urls]
    readable = [text for _, text, _ in fetched if text is not None]
    dead_urls = [(url, status) for url, text, status in fetched if text is None and status in DEAD_HTTP_STATUSES]
    browser_urls = [(url, status) for url, text, status in fetched if text is None and status not in DEAD_HTTP_STATUSES]
    if any(_shows(right, page) for right in key["accepted"] for page in readable):
        return {"status": "shown", "dead_urls": dead_urls, "browser_urls": browser_urls, "reason": None}
    if dead_urls:
        reason = "dead docs URL: " + ", ".join(f"HTTP {s} {u}" for u, s in dead_urls)
        notes = []
        if readable:
            notes.append(f"{len(readable)} readable page{'s' if len(readable) != 1 else ''} lacked the accepted request")
        if browser_urls:
            notes.append(f"{len(browser_urls)} page{'s' if len(browser_urls) != 1 else ''} need{'s' if len(browser_urls) == 1 else ''} a browser")
        if notes:
            reason += f" (also: {', '.join(notes)})"
        return {"status": "dead", "dead_urls": dead_urls, "browser_urls": browser_urls, "reason": reason}
    if browser_urls:
        return {"status": "browser", "dead_urls": dead_urls, "browser_urls": browser_urls, "reason": None}
    shown = "; ".join(f"{r['method']} {r['address']}" for r in key["accepted"])
    return {"status": "not_shown", "dead_urls": [], "browser_urls": [],
            "reason": f"{shown} is not on {', '.join(urls)}"}


def key_check(question: dict):
    """True when an accepted request appears on its docs page (any one of the key's accepted calls is enough), a reason
    string when every page was read and none shows one or a docs URL is confirmed dead (HTTP 404/410), None when a
    page needs a browser."""
    result = check_urls(question)
    if result["status"] == "shown":
        return True
    if result["status"] == "browser":
        return None
    return result["reason"]


def main(path: Path) -> int:
    """Exit 1 when a readable docs page shows none of its key's accepted requests or a docs URL is confirmed dead
    (HTTP 404/410); pages that need a browser (e.g. HTTP 403 or JS shell) are listed as soft warnings, not failed."""
    rows = [json.loads(line) for line in path.read_text().split("\n") if line.strip()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(check_urls, rows))
    failed = [(row["task_id"], r["reason"]) for row, r in zip(rows, results) if r["status"] == "not_shown"]
    dead = [(row["task_id"], r["reason"]) for row, r in zip(rows, results) if r["status"] == "dead"]
    partial_dead = [(row["task_id"], r["dead_urls"]) for row, r in zip(rows, results)
                    if r["status"] == "shown" and r["dead_urls"]]
    unread = [row["task_id"] for row, r in zip(rows, results) if r["status"] == "browser"]
    for task_id, reason in failed:
        print(f"FAIL {task_id}: {reason}")
    for task_id, reason in dead:
        print(f"DEAD {task_id}: {reason}")
    for task_id, urls in partial_dead:
        print(f"WARN {task_id}: partial dead docs URL ({', '.join(f'HTTP {s} {u}' for u, s in urls)})")
    shown = len(rows) - len(failed) - len(dead) - len(unread)
    note = f", {len(partial_dead)} with partial dead URL" if partial_dead else ""
    print(f"keys {len(rows)}: {shown} shown on their docs page, {len(failed)} not shown, "
          f"{len(dead)} dead (404/410), {len(unread)} pages need a browser{note}")
    return 1 if failed or dead else 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
