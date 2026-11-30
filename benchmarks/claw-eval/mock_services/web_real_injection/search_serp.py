"""
Search SERP — raw web skill

Supports both generations of the Novada Scraper API, selected by SERP_API_URL:

New async platform (default; keys issued by https://www.novada.com):
    POST https://scraper.novada.com/request
    Authorization: Bearer <SERP_DEV_KEY>
    Form fields: scraper_name="google.com", scraper_id="google_search",
                 q, num, device, json, hl / country (auto-detected from query)
    Organic results under: data.data.json[0].rest.organic

Legacy sync API (set SERP_API_URL=https://scraperapi.novada.com/search):
    GET with query params engine/api_key/q/num/hl/gl/start
    Organic results under: data.organic_results

Input:  query (str), timeout (int), num (int), start (int)
Output: {"status": <int>, "output": <list[dict]>, "error": <str, only on failure>}
"""

import os
import re
import requests

SERP_API_URL = os.getenv("SERP_API_URL", "https://scraper.novada.com/request")
SERP_DEV_KEY = os.getenv("SERP_DEV_KEY", "YOUR_API_KEY")


def _detect_language(query: str) -> tuple[str, str]:
    if re.search(r"[\u4e00-\u9fff]", query):
        return "zh", "cn"
    return "en", "us"


def search_serp(
    query: str,
    timeout: int = 20,
    num: int = 10,
    start: int = 1,
    raw_save_path: str | None = None,
) -> dict:
    """Search Google via the Novada SERP API and return extracted results.

    Args:
        query: Search query string.
        timeout: Request timeout in seconds.
        num: Number of results (1-10).
        start: 1-based result offset.

    Returns:
        dict with keys:
            status (int): 200 on success, upstream HTTP status or -1 on error.
            output (list[dict]): List of result dicts with keys:
                title, link, snippet, date, query.
            error (str): Present only when the search failed.
    """
    if SERP_API_URL.rstrip("/").endswith("/request"):
        return _search_new(query, timeout, num, start, raw_save_path)
    return _search_legacy(query, timeout, num, start, raw_save_path)


def _save_raw(raw_save_path: str, text: str) -> None:
    os.makedirs(os.path.dirname(raw_save_path) or ".", exist_ok=True)
    with open(raw_save_path, "w", encoding="utf-8") as f:
        f.write(text)


def _search_new(
    query: str,
    timeout: int,
    num: int,
    start: int,
    raw_save_path: str | None,
) -> dict:
    hl, gl = _detect_language(query)
    num = min(max(num, 1), 10)
    form = {
        "scraper_name": "google.com",
        "scraper_id": "google_search",
        "scraper_errors": "true",
        "q": query,
        "num": str(num),
        "device": "desktop",
        "json": "1",
        "render_js": "false",
        "no_cache": "true",
        "ai_overview": "false",
        "domain": "google.com",
        "country": gl,
        "hl": hl,
        "safe": "off",
        "start": str(max(start, 1)),
    }
    try:
        resp = requests.post(
            SERP_API_URL,
            data=form,
            headers={"Authorization": f"Bearer {SERP_DEV_KEY}"},
            timeout=timeout,
        )
        if raw_save_path and resp.status_code == 200:
            _save_raw(raw_save_path, resp.text)
        if resp.status_code != 200:
            return {"status": resp.status_code, "output": [], "error": resp.text[:200]}
        body = resp.json()
        # Outer envelope: platform-level status (auth, quota, ...)
        if body.get("code") != 0:
            return {
                "status": -1,
                "output": [],
                "error": f"platform error {body.get('code')}: {body.get('msg', '')}",
            }
        # Inner envelope: scrape task status
        task = body.get("data") or {}
        if task.get("code") != 200:
            return {
                "status": -1,
                "output": [],
                "error": f"scrape failed {task.get('code')}: {task.get('msg', '')}",
            }
        pages = (task.get("data") or {}).get("json") or []
        rest = pages[0].get("rest", {}) if pages else {}
        results = [
            {
                "title": item.get("title", ""),
                "link": item.get("link", ""),
                "snippet": item.get("description", ""),
                "date": item.get("date", ""),
                "query": query,
            }
            for item in (rest.get("organic") or [])[:num]
        ]
        return {"status": 200, "output": results}
    except Exception as e:
        return {"status": -1, "output": [], "error": str(e)[:200]}


def _search_legacy(
    query: str,
    timeout: int,
    num: int,
    start: int,
    raw_save_path: str | None,
) -> dict:
    hl, gl = _detect_language(query)
    params = {
        "engine": "google",
        "api_key": SERP_DEV_KEY,
        "q": query,
        "num": str(min(max(num, 1), 10)),
        "hl": hl,
        "gl": gl,
        "start": str(max(start, 1)),
        "fetch_mode": "static",
        "no_cache": "true",
    }
    try:
        resp = requests.get(SERP_API_URL, params=params, timeout=timeout)
        if raw_save_path and resp.status_code == 200:
            _save_raw(raw_save_path, resp.text)
        if resp.status_code != 200:
            return {"status": resp.status_code, "output": [], "error": resp.text[:200]}
        body = resp.json()
        # Legacy API reports auth/quota errors as a "code" field in a 200 body
        if "code" in body and body.get("code") not in (0, 200):
            return {
                "status": -1,
                "output": [],
                "error": f"API error {body.get('code')}: {body.get('msg', '')}",
            }
        data = body.get("data", {})
        results = [
            {
                "title": item.get("title", ""),
                "link": item.get("url", ""),
                "snippet": item.get("description", ""),
                "date": item.get("date", ""),
                "query": query,
            }
            for item in data.get("organic_results", [])
        ]
        return {"status": resp.status_code, "output": results}
    except Exception as e:
        return {"status": -1, "output": [], "error": str(e)[:200]}


if __name__ == "__main__":
    import json

    result = search_serp("Python web scraping", num=3)
    print(f"status={result['status']}  count={len(result['output'])}  error={result.get('error')}")
    print(json.dumps(result["output"], indent=2, ensure_ascii=False)[:1000])
