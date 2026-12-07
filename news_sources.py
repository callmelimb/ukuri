"""Adapters for NewsAPI.org, RSS feeds, and Tavily web search."""
import html
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from dotenv import load_dotenv

import re
import xml.etree.ElementTree as ET
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen


DEFAULT_RSS_FEEDS = "https://feeds.bbci.co.uk/news/world/rss.xml"
TIMEOUT_SECONDS = 15
MAX_ARTICLES = 5
MAX_EVIDENCE_RESULTS = 4
MAX_ARTICLE_TEXT_CHARS = 12000
DEBUG = os.environ.get("UKURI_DEBUG", True)

if DEBUG:
    load_dotenv(Path(__file__).with_name(".env"))

class ProviderError(RuntimeError):
    """A configured news/search provider returned an unusable response."""


class ProviderNotConfigured(ProviderError):
    """A provider requires an API key that has not been configured."""


def _read(request: Request, provider: str) -> bytes:
    try:
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.read()
    except HTTPError as exc:
        raise ProviderError(f"{provider} returned HTTP {exc.code}.") from exc
    except (URLError, TimeoutError) as exc:
        raise ProviderError(f"Could not reach {provider}: {exc.reason if isinstance(exc, URLError) else exc}.") from exc


def _json_request(request: Request, provider: str) -> Any:
    try:
        return json.loads(_read(request, provider))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProviderError(f"{provider} returned invalid JSON.") from exc


def _clean_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    value = re.sub(r"<[^>]+>", " ", value or "")
    return re.sub(r"\s+", " ", html.unescape(value)).strip()


def _valid_web_url(value: object) -> str:
    if not isinstance(value, str):
        return ""
    try:
        parts = urlsplit(value)
    except ValueError:
        return ""
    return value if parts.scheme in {"http", "https"} and parts.netloc else ""


def _newsapi_articles(
    query: str,
    limit: int,
    from_date: str | None = None,
    to_date: str | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    key = os.environ.get("NEWSAPI_API_KEY")
    if not key:
        return [], "NewsAPI is disabled: set NEWSAPI_API_KEY to enable it."

    query_params: dict[str, str | int] = {
        "q": query,
        "language": "en",
        "sortBy": "relevancy",
        "pageSize": min(limit, MAX_ARTICLES),
    }
    if from_date:
        query_params["from"] = from_date
    if to_date:
        query_params["to"] = to_date
    params = urlencode(query_params)
    request = Request(
        f"https://newsapi.org/v2/everything?{params}",
        headers={"X-Api-Key": key, "User-Agent": "Ukuri/1.0"},
    )
    payload: Mapping[str, Any] | None = _json_request(request, "NewsAPI")
    if not isinstance(payload, Mapping):
        raise ProviderError("NewsAPI returned an unexpected response.")
    if payload.get("status") != "ok":
        raise ProviderError(f"NewsAPI error: {payload.get('message', 'request failed')}")

    items: list[Mapping[str, Any] | None] | None = payload.get("articles", [])
    if not isinstance(items, list):
        raise ProviderError("NewsAPI returned an invalid articles list.")
    articles: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        url = _valid_web_url(item.get("url"))
        title = _clean_text(item.get("title"))
        if not url or not title:
            continue
        content = " ".join(
            part for part in (
                _clean_text(item.get("description")),
                _clean_text(item.get("content")),
            ) if part
        )
        source: Mapping[str, Any] | None = item.get("source") or {}
        if not isinstance(source, Mapping):
            source = {}
        articles.append({
            "provider": "NewsAPI",
            "title": title,
            "url": url,
            "source": _clean_text(source.get("name")) or urlsplit(url).netloc,
            "published_at": item.get("publishedAt") or "",
            "content": content,
        })
    return articles, None


def _rss_entries(feed_url: str) -> list[dict[str, Any]]:
    if not _valid_web_url(feed_url):
        raise ProviderError("RSS feed URL must be a valid HTTP or HTTPS URL.")
    request = Request(feed_url, headers={"User-Agent": "Ukuri/1.0"})
    try:
        root = ET.fromstring(_read(request, "RSS feed"))
    except ET.ParseError as exc:
        raise ProviderError("RSS feed returned invalid XML.") from exc

    def child_text(node: ET.Element, name: str) -> str:
        for child in node:
            if child.tag.rsplit("}", 1)[-1] == name:
                return "".join(child.itertext()).strip()
        return ""

    feed_title = ""
    for node in root.iter():
        if node.tag.rsplit("}", 1)[-1] in {"channel", "feed"}:
            feed_title = child_text(node, "title")
            break

    entries: list[dict[str, Any]] = []
    for node in root.iter():
        tag = node.tag.rsplit("}", 1)[-1]
        if tag not in {"item", "entry"}:
            continue
        title = _clean_text(child_text(node, "title"))
        link = child_text(node, "link")
        if not link:
            for child in node:
                if child.tag.rsplit("}", 1)[-1] == "link":
                    link = child.attrib.get("href", "")
                    if child.attrib.get("rel", "alternate") == "alternate":
                        break
        url = _valid_web_url(link)
        if not title or not url:
            continue
        summary = child_text(node, "description") or child_text(node, "summary")
        summary = summary or child_text(node, "encoded")
        published = child_text(node, "pubDate") or child_text(node, "published")
        entries.append({
            "provider": "RSS",
            "title": title,
            "url": url,
            "source": feed_title or urlsplit(feed_url).netloc,
            "published_at": published,
            "content": _clean_text(summary),
        })
    return entries


def _rss_articles(
    query: str,
    limit: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    feed_urls = [
        url.strip() for url in os.environ.get("UKURI_RSS_FEEDS", DEFAULT_RSS_FEEDS).split(",")
        if url.strip()
    ]
    terms = {term for term in re.findall(r"[a-z0-9]{3,}", query.lower())}
    articles: list[dict[str, Any]] = []
    warnings: list[str] = []
    for feed_url in feed_urls:
        try:
            entries = _rss_entries(feed_url)
        except ProviderError as exc:
            warnings.append(f"{feed_url}: {exc}")
            continue
        for article in entries:
            searchable = f"{article['title']} {article['content']}".lower()
            if not terms or any(term in searchable for term in terms):
                articles.append(article)
    return articles[:limit], warnings


def fetch_articles(
    query: str,
    limit: int = MAX_ARTICLES,
    from_date: str | None = None,
    to_date: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Return deduplicated matching articles and visible provider warnings."""
    limit = max(1, min(int(limit), MAX_ARTICLES))
    provider_articles: list[list[dict[str, Any]]] = []
    warnings: list[str] = []
    try:
        found, warning = _newsapi_articles(query, limit, from_date, to_date)
        provider_articles.append(found)
        if warning:
            warnings.append(warning)
    except ProviderError as exc:
        warnings.append(str(exc))

    found, feed_warnings = _rss_articles(query, limit)
    provider_articles.append(found)
    warnings.extend(feed_warnings)

    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index in range(max((len(items) for items in provider_articles), default=0)):
        for items in provider_articles:
            if index >= len(items):
                continue
            article: dict[str, Any] = items[index]
            url: str = article["url"]
            parts = urlsplit(url)
            tracking = {"fbclid", "gclid"}
            canonical_params = [
                (key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
                if key.lower() not in tracking and not key.lower().startswith("utm_")
            ]
            canonical_url = urlunsplit((
                parts.scheme.lower(), parts.netloc.lower(),
                parts.path.rstrip("/") or "/", urlencode(sorted(canonical_params)), "",
            ))
            if canonical_url not in seen:
                seen.add(canonical_url)
                unique.append(article)
                if len(unique) >= limit:
                    return unique, warnings
    return unique, warnings


def tavily_configured() -> bool:
    return bool(os.environ.get("TAVILY_API_KEY"))


def fact_check_configured() -> bool:
    return bool(os.environ.get("GOOGLE_FACT_CHECK_API_KEY"))


def search_fact_checks(
    query: str,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Return published fact-check reviews; they are references, not NLI evidence."""
    key = os.environ.get("GOOGLE_FACT_CHECK_API_KEY")
    if not key:
        raise ProviderNotConfigured(
            "Google Fact Check search is disabled: set GOOGLE_FACT_CHECK_API_KEY."
        )
    params = urlencode({
        "key": key,
        "query": query,
        "languageCode": "en",
        "pageSize": min(max(1, limit), 10),
    })
    request = Request(
        f"https://factchecktools.googleapis.com/v1alpha1/claims:search?{params}",
        headers={"User-Agent": "Ukuri/1.0"},
    )
    payload: Mapping[str, Any] | None = _json_request(request, "Google Fact Check Tools")
    if not isinstance(payload, Mapping):
        raise ProviderError("Google Fact Check Tools returned an unexpected response.")
    claims: list[Mapping[str, Any] | None] | None = payload.get("claims", [])
    if not isinstance(claims, list):
        raise ProviderError("Google Fact Check Tools returned an invalid claims list.")

    reviews: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for claim in claims:
        if not isinstance(claim, Mapping):
            continue
        claim_reviews: list[Mapping[str, Any] | None] | None = claim.get(
            "claimReview", []
        )
        if not isinstance(claim_reviews, list):
            continue
        for review in claim_reviews:
            if not isinstance(review, Mapping):
                continue
            url = _valid_web_url(review.get("url"))
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            publisher: Mapping[str, Any] | None = review.get("publisher") or {}
            if not isinstance(publisher, Mapping):
                publisher = {}
            reviews.append({
                "claim": _clean_text(claim.get("text")),
                "claimant": _clean_text(claim.get("claimant")),
                "claim_date": _clean_text(claim.get("claimDate")),
                "title": _clean_text(review.get("title")),
                "publisher": _clean_text(publisher.get("name")),
                "publisher_site": _clean_text(publisher.get("site")),
                "review_date": _clean_text(review.get("reviewDate")),
                "rating": _clean_text(review.get("textualRating")),
                "url": url,
            })
            if len(reviews) >= limit:
                return reviews
    return reviews


def extract_article_text(
    urls: Sequence[str],
) -> tuple[dict[str, str], list[str]]:
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        raise ProviderNotConfigured("Tavily is disabled: set TAVILY_API_KEY to extract article text.")
    urls = [_valid_web_url(url) for url in urls[:MAX_ARTICLES]]
    urls = [url for url in urls if url]
    if not urls:
        return {}, []

    body = json.dumps({
        "api_key": key,
        "urls": urls,
        "query": "Extract the article's factual reporting.",
        "chunks_per_source": 5,
        "extract_depth": "basic",
        "format": "text",
        "timeout": TIMEOUT_SECONDS,
    }).encode("utf-8")
    request = Request(
        "https://api.tavily.com/extract",
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "Ukuri/1.0"},
        method="POST",
    )
    payload: Mapping[str, Any] | None = _json_request(request, "Tavily")
    if not isinstance(payload, Mapping):
        raise ProviderError("Tavily returned an unexpected extraction response.")
    items: list[Mapping[str, Any] | None] | None = payload.get("results", [])
    failures: list[Mapping[str, Any] | None] | None = payload.get(
        "failed_results", []
    )
    if not isinstance(items, list) or not isinstance(failures, list):
        raise ProviderError("Tavily returned invalid extraction results.")

    extracted: dict[str, str] = {}
    for item in items:
        if not isinstance(item, Mapping):
            continue
        url = _valid_web_url(item.get("url"))
        content = _clean_text(item.get("raw_content"))[:MAX_ARTICLE_TEXT_CHARS]
        if url and content:
            extracted[url] = content
    warnings = [
        f"Tavily could not extract {item.get('url', 'an article')}: {item.get('error', 'unknown error')}."
        for item in failures if isinstance(item, Mapping)
    ]
    return extracted, warnings


def search_web_evidence(
    query: str,
    limit: int = MAX_EVIDENCE_RESULTS,
) -> list[dict[str, Any]]:
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        raise ProviderNotConfigured("Tavily is disabled: set TAVILY_API_KEY to enable web evidence search.")

    body = json.dumps({
        "api_key": key,
        "query": query,
        "topic": "news",
        "search_depth": "basic",
        "max_results": min(max(1, limit), MAX_EVIDENCE_RESULTS),
    }).encode("utf-8")
    request = Request(
        "https://api.tavily.com/search",
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "Ukuri/1.0"},
        method="POST",
    )
    payload: Mapping[str, Any] | None = _json_request(request, "Tavily")
    if not isinstance(payload, Mapping):
        raise ProviderError("Tavily returned an unexpected response.")
    items: list[Mapping[str, Any] | None] | None = payload.get("results", [])
    if not isinstance(items, list):
        raise ProviderError("Tavily returned an invalid results list.")
    results: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        url = _valid_web_url(item.get("url"))
        content = _clean_text(item.get("content"))
        if not url or not content:
            continue
        results.append({
            "title": _clean_text(item.get("title")) or urlsplit(url).netloc,
            "url": url,
            "source": urlsplit(url).netloc.removeprefix("www."),
            "content": content,
            "score": item.get("score") if isinstance(item.get("score"), (int, float)) else 0.0,
        })
    return results
