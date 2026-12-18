"""Grade one answer, and check that each answer key's accepted request is on its docs page
(`python -B -m judge.grade SET.jsonl`, reads the docs pages, no API keys)."""

from __future__ import annotations

import html
import http.client
import json
import re
import sys
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

from .checks import grade as grade_call


# Vendors whose docs put a path segment in the base URL, so their pages and guides write paths without it
# (UKG: base https://{hostname}/api, paths /v1/...).
BASE_SEGMENT = {"ukg": "api"}


def grade(question: dict, answer: str) -> bool:
    base = BASE_SEGMENT.get(str(question.get("vendor") or "").split("-")[0].lower())
    return grade_call(question["retrieval_key"]["accepted"], answer, base)


SAP_TOPIC = re.compile(r"https://help\.sap\.com/docs/([^/]+)/([^/]+)/([^/?#]+)")
SAP_LOCK = threading.Lock()  # help.sap.com answers parallel requests with 403 Access Denied


def _fetch(url: str, timeout: int = 20) -> str | None:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read().decode("utf-8", "replace")
    except (OSError, ValueError, http.client.HTTPException):
        return None


@cache
def _page(url: str) -> str | None:
    """A docs page as plain text, or None when it cannot be read without a browser. SAP Help draws its pages with
    scripts, so its pages are read from the page content service the scripts load."""
    url = url.split("#")[0]
    if topic := SAP_TOPIC.match(url):
        product, deliverable, file = topic.groups()
        found = {"product_url": product, "deliverable_url": deliverable, "topic_url": file, "version": "LATEST"}
        with SAP_LOCK:
            meta = _fetch("https://help.sap.com/http.svc/deliverableMetadata?" + urllib.parse.urlencode(found))
        try:
            data = json.loads(meta)["data"]
            ask = {"deliverableInfo": 1, "deliverable_id": data["deliverable"]["id"], "buildNo": data["deliverable"]["buildNo"]}
            with SAP_LOCK:
                content = _fetch("https://help.sap.com/http.svc/pagecontent?" + urllib.parse.urlencode({**ask, "file_path": data["filePath"]}))
            return _text(json.loads(content)["data"]["body"]) or None
        except (TypeError, ValueError, KeyError):
            return None
    text = _fetch(url)
    if text is None:
        return None
    text = _text(text)
    return text if len(text) >= 2000 else None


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


def key_check(question: dict):
    """True when an accepted request appears on its docs page (any one of the key's accepted calls is enough), a reason
    string when every page was read and none shows one, None when a page needs a browser."""
    key = question["retrieval_key"]
    pages = [_page(url) for url in (key.get("docs") or [question["source_url"]])]
    readable = [page for page in pages if page is not None]
    if any(_shows(right, page) for right in key["accepted"] for page in readable):
        return True
    if len(readable) < len(pages):
        return None
    shown = "; ".join(f"{r['method']} {r['address']}" for r in key["accepted"])
    return f"{shown} is not on {', '.join(key.get('docs') or [question['source_url']])}"


def main(path: Path) -> int:
    """Exit 1 when a readable docs page shows none of its key's accepted requests; pages that need a browser are
    listed, not failed."""
    rows = [json.loads(line) for line in path.read_text().split("\n") if line.strip()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(key_check, rows))
    failed = [(row["task_id"], r) for row, r in zip(rows, results) if isinstance(r, str)]
    unread = [row["task_id"] for row, r in zip(rows, results) if r is None]
    for task_id, reason in failed:
        print(f"FAIL {task_id}: {reason}")
    print(f"keys {len(rows)}: {len(rows) - len(failed) - len(unread)} shown on their docs page, {len(failed)} not shown, "
          f"{len(unread)} pages need a browser")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
