"""Zero-key, stdlib-only read-only search and fetch providers (v0.5 WP1).

Built-in providers (no API keys, no pip dependencies):
  - `arxiv`     — https://export.arxiv.org/api/query (Atom XML)
  - `openalex`  — https://api.openalex.org/works (JSON + inverted-index abstract)
  - `crossref`  — https://api.crossref.org/works (JSON metadata + JATS abstract)
  - `wikipedia` — https://en.wikipedia.org/w/api.php (search + plain-text intro)

Plus an SSRF-hardened read-only URL fetcher (`safe_http_fetch`, `fetch_url_source`)
that blocks non-HTTP schemes, localhost, link-local metadata endpoints, and
private IP ranges before opening any socket.

Every network call goes through an injectable `Fetch` callable so the entire
grounding layer is 100% deterministic and offline-testable.
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from grounding.evidence import EvidenceStore, SourceRecord

USER_AGENT = "blitz-swarm/0.5 (read-only research grounding; stdlib urllib)"
MAX_FETCH_BYTES = 512 * 1024
DEFAULT_TIMEOUT_S = 15.0
DEFAULT_CACHE_PATH = Path(__file__).resolve().parent.parent / "bench" / "cache" / "grounding.json"

BUILTIN_PROVIDERS: tuple[str, ...] = ("arxiv", "openalex", "crossref", "wikipedia")

# Injectable fetch contract: (url, method, timeout_s) -> (http_status, body_text)
# http_status == 0 indicates a network/SSRF/timeout failure.
FetchFn = Callable[[str, str, float], tuple[int, str]]


# ---------------------------------------------------------------------------
# SSRF guard + HTML text extractor
# ---------------------------------------------------------------------------


_BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
}


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return bool(
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def is_safe_public_url(url: str, *, resolve_dns: bool = False) -> tuple[bool, str]:
    """Return `(ok, reason)`. Blocks non-http(s), credentials, localhost,
    link-local/metadata IPs, and private networks."""
    try:
        parsed = urllib.parse.urlparse((url or "").strip())
    except Exception:
        return False, "unparseable URL"
    if parsed.scheme.lower() not in ("http", "https"):
        return False, f"disallowed scheme {parsed.scheme!r}"
    if parsed.username or parsed.password:
        return False, "embedded URL credentials not allowed"
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False, "missing host"
    if host in _BLOCKED_HOSTNAMES or host.endswith((".local", ".internal", ".localhost")):
        return False, f"blocked host {host!r}"
    try:
        ip_obj = ipaddress.ip_address(host)
        if _is_forbidden_ip(ip_obj):
            return False, f"non-public IP {host}"
        return True, "ok"
    except ValueError:
        pass

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
        except OSError:
            return False, f"DNS resolution failed for {host!r}"
        for info in infos:
            addr = info[4][0]
            try:
                ip_obj = ipaddress.ip_address(addr)
            except ValueError:
                continue
            if _is_forbidden_ip(ip_obj):
                return False, f"host {host!r} resolves to non-public IP {addr}"
    return True, "ok"


class _HTMLTextExtractor(HTMLParser):
    """Strip scripts/styles/tags and extract title + readable text."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "head"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = True
        if t in self._SKIP_TAGS and t != "head":
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        if t in self._SKIP_TAGS and t != "head" and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
            return
        if self._skip_depth == 0:
            s = data.strip()
            if s:
                self.text_parts.append(s)


def html_to_text(raw_html: str) -> tuple[str, str]:
    """Return `(title, clean_text)` from HTML (or `("", stripped)` for plain text)."""
    parser = _HTMLTextExtractor()
    try:
        parser.feed(raw_html or "")
        parser.close()
    except Exception:
        cleaned = re.sub(r"<[^>]+>", " ", raw_html or "")
        return "", re.sub(r"\s+", " ", cleaned).strip()
    title = re.sub(r"\s+", " ", " ".join(parser.title_parts)).strip()
    text = re.sub(r"\s+", " ", " ".join(parser.text_parts)).strip()
    return title, text


def safe_http_fetch(
    url: str,
    method: str = "GET",
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> tuple[int, str]:
    """SSRF-guarded, byte-capped read-only HTTP fetch."""
    ok, _reason = is_safe_public_url(url, resolve_dns=True)
    if not ok:
        return 0, ""
    req = urllib.request.Request(
        url,
        method=method,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json, application/atom+xml, text/html, text/plain"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            final_url = resp.geturl()
            if final_url and final_url != url:
                ok_redir, _ = is_safe_public_url(final_url, resolve_dns=True)
                if not ok_redir:
                    return 0, ""
            body = "" if method == "HEAD" else resp.read(MAX_FETCH_BYTES).decode("utf-8", errors="replace")
            return int(resp.status), body
    except urllib.error.HTTPError as exc:
        return int(exc.code), ""
    except Exception:
        return 0, ""


# ---------------------------------------------------------------------------
# Zero-key built-in search providers
# ---------------------------------------------------------------------------


_ATOM_NS = {"a": "http://www.w3.org/2005/Atom"}
_JATS_TAG_RE = re.compile(r"<[^>]+>")


def search_arxiv(
    query: str,
    *,
    max_results: int = 4,
    fetch: FetchFn = safe_http_fetch,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> list[SourceRecord]:
    """Query arXiv's public Atom API (no key)."""
    q = (query or "").strip()
    if not q:
        return []
    url = (
        "https://export.arxiv.org/api/query?"
        + urllib.parse.urlencode({"search_query": f"all:{q}", "start": 0, "max_results": max_results})
    )
    status, body = fetch(url, "GET", timeout_s)
    if status != 200 or not body:
        return []
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return []
    out: list[SourceRecord] = []
    for entry in root.findall("a:entry", _ATOM_NS):
        raw_id = (entry.findtext("a:id", "", _ATOM_NS) or "").strip()
        m = re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})(?:v\d+)?", raw_id)
        ident = m.group(1) if m else raw_id
        title = re.sub(r"\s+", " ", (entry.findtext("a:title", "", _ATOM_NS) or "")).strip()
        summary = re.sub(r"\s+", " ", (entry.findtext("a:summary", "", _ATOM_NS) or "")).strip()
        published = (entry.findtext("a:published", "", _ATOM_NS) or "").strip()
        year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
        authors = [
            (a.findtext("a:name", "", _ATOM_NS) or "").strip()
            for a in entry.findall("a:author", _ATOM_NS)
        ]
        authors = [a for a in authors if a]
        if not ident or not title or title.lower() == "error":
            continue
        out.append(SourceRecord(
            kind="arxiv",
            ident=ident,
            title=title,
            url=f"https://arxiv.org/abs/{ident}",
            authors=authors[:6],
            year=year,
            excerpt=summary,
            provider="arxiv",
            verified_status="verified",
        ))
    return out


def _reconstruct_openalex_abstract(inverted: dict | None) -> str:
    if not isinstance(inverted, dict) or not inverted:
        return ""
    pairs: list[tuple[int, str]] = []
    for word, positions in inverted.items():
        if not isinstance(positions, list):
            continue
        for pos in positions:
            if isinstance(pos, int):
                pairs.append((pos, str(word)))
    pairs.sort(key=lambda p: p[0])
    return " ".join(w for _, w in pairs)


def search_openalex(
    query: str,
    *,
    max_results: int = 4,
    fetch: FetchFn = safe_http_fetch,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> list[SourceRecord]:
    """Query OpenAlex works API (zero-key, broad scholarly index)."""
    q = (query or "").strip()
    if not q:
        return []
    url = (
        "https://api.openalex.org/works?"
        + urllib.parse.urlencode({"search": q, "per-page": max_results})
    )
    status, body = fetch(url, "GET", timeout_s)
    if status != 200 or not body:
        return []
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return []
    out: list[SourceRecord] = []
    for item in (data.get("results") or [])[:max_results]:
        if not isinstance(item, dict):
            continue
        title = (item.get("display_name") or item.get("title") or "").strip()
        raw_doi = (item.get("doi") or "").strip()
        doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", raw_doi, flags=re.I)
        oa_id = (item.get("id") or "").strip()
        kind = "doi" if doi else "openalex"
        ident = doi.lower() if doi else oa_id.rsplit("/", 1)[-1]
        if not ident or not title:
            continue
        year = item.get("publication_year")
        year = int(year) if isinstance(year, int) else None
        authors = []
        for auth in (item.get("authorships") or [])[:6]:
            if isinstance(auth, dict):
                name = ((auth.get("author") or {}).get("display_name") or "").strip()
                if name:
                    authors.append(name)
        abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
        cited_by = item.get("cited_by_count")
        excerpt = abstract
        if isinstance(cited_by, int):
            prefix = f"[Cited by {cited_by}] "
            excerpt = (prefix + abstract) if abstract else f"Cited by {cited_by} works on OpenAlex."
        out.append(SourceRecord(
            kind=kind,
            ident=ident,
            title=title,
            url=raw_doi or oa_id,
            authors=authors,
            year=year,
            excerpt=excerpt,
            provider="openalex",
            verified_status="verified",
        ))
    return out


def search_crossref(
    query: str,
    *,
    max_results: int = 4,
    fetch: FetchFn = safe_http_fetch,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> list[SourceRecord]:
    """Query Crossref Works API (zero-key DOI registry)."""
    q = (query or "").strip()
    if not q:
        return []
    url = (
        "https://api.crossref.org/works?"
        + urllib.parse.urlencode({"query": q, "rows": max_results})
    )
    status, body = fetch(url, "GET", timeout_s)
    if status != 200 or not body:
        return []
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return []
    items = (data.get("message") or {}).get("items") or []
    out: list[SourceRecord] = []
    for item in items[:max_results]:
        if not isinstance(item, dict):
            continue
        doi = (item.get("DOI") or "").strip().lower()
        titles = item.get("title") or []
        title = str(titles[0]).strip() if titles else ""
        if not doi or not title:
            continue
        year = None
        for field_name in ("published-print", "published-online", "issued", "created"):
            parts = ((item.get(field_name) or {}).get("date-parts") or [[]])[0]
            if parts and isinstance(parts[0], int):
                year = parts[0]
                break
        authors = []
        for a in (item.get("author") or [])[:6]:
            if isinstance(a, dict):
                full = " ".join(p for p in (a.get("given"), a.get("family")) if p).strip()
                if full:
                    authors.append(full)
        raw_abs = str(item.get("abstract") or "")
        excerpt = re.sub(r"\s+", " ", _JATS_TAG_RE.sub(" ", raw_abs)).strip()
        out.append(SourceRecord(
            kind="doi",
            ident=doi,
            title=title,
            url=f"https://doi.org/{doi}",
            authors=authors,
            year=year,
            excerpt=excerpt,
            provider="crossref",
            verified_status="verified",
        ))
    return out


def search_wikipedia(
    query: str,
    *,
    max_results: int = 3,
    fetch: FetchFn = safe_http_fetch,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> list[SourceRecord]:
    """Query Wikipedia's MediaWiki API for clean plain-text intros (1 request)."""
    q = (query or "").strip()
    if not q:
        return []
    url = (
        "https://en.wikipedia.org/w/api.php?"
        + urllib.parse.urlencode({
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": q,
            "gsrlimit": max_results,
            "prop": "extracts|info",
            "inprop": "url",
            "exintro": 1,
            "explaintext": 1,
            "exchars": 1200,
        })
    )
    status, body = fetch(url, "GET", timeout_s)
    if status != 200 or not body:
        return []
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        return []
    pages = (data.get("query") or {}).get("pages") or {}
    sorted_pages = sorted(
        (p for p in pages.values() if isinstance(p, dict)),
        key=lambda p: int(p.get("index") or 999),
    )
    out: list[SourceRecord] = []
    for p in sorted_pages[:max_results]:
        title = (p.get("title") or "").strip()
        extract = re.sub(r"\s+", " ", (p.get("extract") or "")).strip()
        fullurl = (p.get("fullurl") or "").strip()
        if not title:
            continue
        out.append(SourceRecord(
            kind="wikipedia",
            ident=title,
            title=title,
            url=fullurl or f"https://en.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
            authors=[],
            year=None,
            excerpt=extract,
            provider="wikipedia",
            verified_status="verified",
        ))
    return out


def fetch_url_source(
    url: str,
    *,
    fetch: FetchFn = safe_http_fetch,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> SourceRecord | None:
    """SSRF-checked read-only page fetch converting HTML to a clean SourceRecord."""
    ok, _reason = is_safe_public_url(url, resolve_dns=False)
    if not ok:
        return None
    status, body = fetch(url, "GET", timeout_s)
    if not (200 <= status < 400) or not body:
        return None
    title, text = html_to_text(body)
    return SourceRecord(
        kind="url",
        ident=url.strip(),
        title=title or url.strip(),
        url=url.strip(),
        excerpt=text,
        provider="url_fetch",
        verified_status="verified",
    )


_PROVIDER_FNS = {
    "arxiv": search_arxiv,
    "openalex": search_openalex,
    "crossref": search_crossref,
    "wikipedia": search_wikipedia,
}


# ---------------------------------------------------------------------------
# GroundingEngine (concurrent dispatch + on-disk cache)
# ---------------------------------------------------------------------------


@dataclass
class GroundingStats:
    queries_run: int = 0
    cache_hits: int = 0
    sources_added: int = 0
    errors: int = 0


class GroundingEngine:
    """Dispatches read-only search queries across built-in providers and
    populates a per-run EvidenceStore."""

    def __init__(
        self,
        *,
        providers: tuple[str, ...] = BUILTIN_PROVIDERS,
        fetch: FetchFn | None = None,
        cache_path: Path | None = DEFAULT_CACHE_PATH,
        offline: bool = False,
        max_results_per_query: int = 3,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_workers: int = 4,
    ) -> None:
        self.providers = tuple(p for p in providers if p in _PROVIDER_FNS) or ("arxiv", "wikipedia")
        self.fetch = fetch or safe_http_fetch
        self.cache_path = cache_path
        self.offline = offline
        self.max_results_per_query = max(1, int(max_results_per_query))
        self.timeout_s = float(timeout_s)
        self.max_workers = max(1, int(max_workers))
        self._cache_lock = threading.Lock()
        self._cache = self._load_cache()
        self.stats = GroundingStats()

    def _load_cache(self) -> dict:
        if not self.cache_path or not Path(self.cache_path).exists():
            return {}
        try:
            data = json.loads(Path(self.cache_path).read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        try:
            p = Path(self.cache_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(self._cache, indent=1, sort_keys=True), encoding="utf-8")
        except OSError:
            pass

    def _run_one(self, query: str, provider: str) -> tuple[list[SourceRecord], bool, bool]:
        """Returns `(records, from_cache, had_error)`."""
        fn = _PROVIDER_FNS.get(provider)
        if fn is None:
            return [], False, True
        cache_key = f"{provider}:{self.max_results_per_query}:{' '.join(query.lower().split())}"
        with self._cache_lock:
            cached = self._cache.get(cache_key)
        if isinstance(cached, list):
            recs = [SourceRecord(**r) for r in cached if isinstance(r, dict)]
            return recs, True, False
        if self.offline:
            return [], False, False
        try:
            recs = fn(
                query,
                max_results=self.max_results_per_query,
                fetch=self.fetch,
                timeout_s=self.timeout_s,
            )
            if recs:
                with self._cache_lock:
                    self._cache[cache_key] = [
                        {
                            "kind": r.kind, "ident": r.ident, "title": r.title,
                            "url": r.url, "authors": list(r.authors), "year": r.year,
                            "excerpt": r.excerpt, "provider": r.provider,
                            "verified_status": r.verified_status,
                        }
                        for r in recs
                    ]
            return recs, False, False
        except Exception:
            return [], False, True

    def retrieve(
        self,
        queries: list[tuple[str, str]],
        store: EvidenceStore,
    ) -> list[SourceRecord]:
        """Run `(query, provider)` pairs concurrently and add results to `store`."""
        normalized: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for q, prov in queries:
            q_clean = " ".join((q or "").split())
            if not q_clean:
                continue
            p = prov if prov in _PROVIDER_FNS else self.providers[0]
            key = (q_clean.lower(), p)
            if key not in seen:
                seen.add(key)
                normalized.append((q_clean, p))

        if not normalized:
            return []

        added: list[SourceRecord] = []
        dirty = False
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(normalized))) as pool:
            futs = [pool.submit(self._run_one, q, p) for q, p in normalized]
            for fut in as_completed(futs):
                recs, hit, err = fut.result()
                self.stats.queries_run += 1
                if hit:
                    self.stats.cache_hits += 1
                if err:
                    self.stats.errors += 1
                elif not hit and recs:
                    dirty = True
                for r in recs:
                    stored = store.add(r)
                    added.append(stored)
                    self.stats.sources_added += 1

        if dirty:
            self._save_cache()
        return added
