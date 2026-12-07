import json
import os
from datetime import date
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import streamlit as st


st.set_page_config(page_title="Ukuri Claim Verification", layout="wide")

API_BASE_URL = os.environ.get(
    "UKURI_API_URL", "http://127.0.0.1:5000"
).strip().rstrip("/")
API_TIMEOUT_SECONDS = 180
VERDICT_LABELS = {
    "VERIFIED": "VERIFIED",
    "FALSE": "FALSE",
    "MISLEADING": "MISLEADING",
    "UNVERIFIED": "UNVERIFIED",
}


class ApiError(RuntimeError):
    """The Flask API could not complete a request."""


def _api_request(path, method="GET", body=None, timeout=API_TIMEOUT_SECONDS):
    headers = {"Accept": "application/json"}
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = Request(
        f"{API_BASE_URL}{path}",
        data=data,
        headers=headers,
        method=method,
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            response_body = response.read()
    except HTTPError as exc:
        message = f"Flask API returned HTTP {exc.code}."
        try:
            error_body = json.loads(exc.read())
        except (json.JSONDecodeError, UnicodeDecodeError):
            error_body = None
        if isinstance(error_body, dict) and isinstance(error_body.get("error"), str):
            message = error_body["error"]
        raise ApiError(message) from exc
    except (URLError, TimeoutError) as exc:
        reason = exc.reason if isinstance(exc, URLError) else exc
        raise ApiError(f"Could not reach the Flask API: {reason}.") from exc
    try:
        result = json.loads(response_body)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ApiError("Flask API returned an invalid JSON response.") from exc
    if not isinstance(result, dict):
        raise ApiError("Flask API returned an unexpected response.")
    return result


@st.cache_data(ttl=15, show_spinner=False)
def _get_health(api_base_url):
    if api_base_url != API_BASE_URL:
        raise ApiError("The configured Flask API URL changed; restart Streamlit.")
    return _api_request("/api/health", timeout=5)


def _safe_url(value):
    if not isinstance(value, str):
        return None
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username
        or parsed.password
    ):
        return None
    return value


def _show_link(label, value):
    url = _safe_url(value)
    if url:
        st.link_button(label, url)


def _show_warnings(warnings):
    for warning in warnings or []:
        st.warning(str(warning))


def _show_fact_checks(reviews):
    if not reviews:
        return
    with st.expander(f"Published fact-check reviews ({len(reviews)})"):
        for review in reviews:
            title = review.get("title") or "Fact-check review"
            st.text(title)
            st.text(
                " · ".join(
                    part for part in (
                        review.get("publisher"),
                        f"Rating: {review['rating']}" if review.get("rating") else None,
                        f"Reviewed: {review['review_date']}"
                        if review.get("review_date") else None,
                    )
                    if part
                )
            )
            if review.get("claim"):
                st.text(review["claim"])
            _show_link("Open published review", review.get("url"))


def _show_context_findings(findings):
    if not findings:
        return
    with st.expander(f"Source-backed context findings ({len(findings)})"):
        for finding in findings:
            st.text(finding.get("title") or finding.get("rating") or "Review")
            st.text(
                " · ".join(
                    part for part in (
                        finding.get("publisher"),
                        finding.get("rating"),
                        finding.get("source"),
                    )
                    if part
                )
            )
            _show_link("Open context review", finding.get("url"))


def _show_evidence(evidence):
    if not evidence:
        st.caption("No matching evidence was returned.")
        return
    for item in evidence:
        title = (
            item.get("title")
            or item.get("statement")
            or item.get("excerpt")
            or item.get("content")
            or "Evidence source"
        )
        st.text(title)
        metadata = [
            item.get("source"),
            item.get("stance"),
            (
                f"relevance {item['similarity']:.0%}"
                if isinstance(item.get("similarity"), (int, float))
                else None
            ),
        ]
        st.text(" · ".join(str(part) for part in metadata if part))
        excerpt = item.get("excerpt") or item.get("content")
        if excerpt and excerpt != title:
            st.text(excerpt)
        _show_link("Open source", item.get("url") or item.get("homepage"))
        st.divider()


def _show_claim(claim, news_claim=False):
    label = str(
        claim.get("verification_label")
        or claim.get("verdict")
        or "UNVERIFIED"
    ).upper()
    heading = VERDICT_LABELS.get(label, label)
    if label == "VERIFIED":
        st.success(heading)
    elif label == "FALSE":
        st.error(heading)
    elif label == "MISLEADING":
        st.warning("MISLEADING — review the separate context findings.")
    else:
        st.info("UNVERIFIED — evidence may be insufficient or conflicting.")

    st.text(claim.get("claim") or "Claim text unavailable.")
    if news_claim:
        status = claim.get("verification_status")
        if status == "not_configured":
            st.caption("Independent web evidence search is not configured.")
        elif status == "error":
            st.caption("Independent web evidence search was unavailable.")

    sufficiency = claim.get("evidence_sufficiency") or {}
    confidence = claim.get("model_confidence")
    metrics = st.columns(4)
    metrics[0].metric("Evidence sufficiency", sufficiency.get("status", "unknown"))
    metrics[1].metric(
        "Supporting sources",
        sufficiency.get("supporting_source_count", 0),
    )
    metrics[2].metric(
        "Contradicting sources",
        sufficiency.get("contradicting_source_count", 0),
    )
    metrics[3].metric(
        "Model confidence",
        f"{confidence:.0%}" if isinstance(confidence, (int, float)) else "N/A",
    )
    st.caption(
        sufficiency.get("reason")
        or "Model confidence is not a calibrated probability of truth."
    )

    evidence = claim.get("evidence") or []
    with st.expander(f"Evidence ({len(evidence)})"):
        _show_evidence(evidence)
    _show_context_findings(claim.get("context_findings") or [])
    _show_fact_checks(claim.get("fact_checks") or [])


def _render_verification_result(result):
    _show_warnings(result.get("warnings"))
    submission_id = result.get("submission_id")
    if submission_id is not None:
        st.caption(f"Saved submission #{submission_id}")
    claims = result.get("claims") or []
    if not claims:
        st.info("No checkable factual claims were found.")
        return
    for index, claim in enumerate(claims, start=1):
        with st.container(border=True):
            st.subheader(f"Claim {index}")
            _show_claim(claim)


def _render_news_result(result):
    _show_warnings(result.get("warnings"))
    articles = result.get("articles") or []
    if not articles:
        st.info("No matching articles were found.")
        return
    for article in articles:
        title = article.get("title") or "News article"
        with st.container(border=True):
            st.subheader("News article")
            st.text(title)
            st.text(
                " · ".join(
                    str(part)
                    for part in (
                        article.get("source"),
                        article.get("provider"),
                        article.get("published_at"),
                    )
                    if part
                )
            )
            _show_link("Open article", article.get("url"))
            if article.get("content"):
                st.text(article["content"])
            claims = article.get("claims") or []
            if not claims:
                st.caption("No checkable claims were extracted from this article.")
            for index, claim in enumerate(claims, start=1):
                with st.expander(f"Article claim {index}"):
                    _show_claim(claim, news_claim=True)


def _verify_tab():
    st.subheader("Check a message or claim")
    st.caption(
        "Ukuri extracts factual claims, checks retrieved evidence, "
        "and keeps evidence sufficiency separate from model confidence."
    )
    with st.form("verify_form"):
        text = st.text_area(
            "Text to check",
            max_chars=4000,
            height=180,
            placeholder=(
                "Paste a post, forwarded message, headline, or several sentences."
            ),
        )
        submitted = st.form_submit_button("Check claims", type="primary")
    if submitted:
        if not text.strip():
            st.error("Enter text to check.")
        else:
            st.session_state.pop("verification_result", None)
            try:
                with st.spinner("Checking claims and gathering evidence..."):
                    result = _api_request(
                        "/api/check",
                        method="POST",
                        body={"text": text},
                    )
                st.session_state["verification_result"] = result
            except ApiError as exc:
                st.error(str(exc))
    result = st.session_state.get("verification_result")
    if result:
        _render_verification_result(result)


def _news_tab():
    st.subheader("Search current news")
    st.caption(
        "Searches configured news providers, extracts claims, "
        "and checks them against independent evidence."
    )
    with st.form("news_form"):
        query = st.text_input(
            "Topic or search phrase",
            max_chars=300,
            placeholder="For example: Rwanda elections",
        )
        use_from = st.checkbox("Set a start date")
        from_date = st.date_input("From", value=date.today()) if use_from else None
        use_to = st.checkbox("Set an end date")
        to_date = st.date_input("To", value=date.today()) if use_to else None
        submitted = st.form_submit_button("Search news", type="primary")
    if submitted:
        if not query.strip():
            st.error("Enter a topic or search phrase.")
        else:
            body = {"query": query}
            if from_date:
                body["from"] = from_date.isoformat()
            if to_date:
                body["to"] = to_date.isoformat()
            st.session_state.pop("news_result", None)
            try:
                with st.spinner("Searching news and checking extracted claims..."):
                    result = _api_request(
                        "/api/news/check",
                        method="POST",
                        body=body,
                    )
                st.session_state["news_result"] = result
            except ApiError as exc:
                st.error(str(exc))
    result = st.session_state.get("news_result")
    if result:
        _render_news_result(result)


def _history_tab():
    st.subheader("Recent verification history")
    if st.button("Refresh history"):
        st.session_state.pop("history_result", None)
        try:
            with st.spinner("Loading history..."):
                st.session_state["history_result"] = _api_request("/api/history")
        except ApiError as exc:
            st.error(str(exc))

    result = st.session_state.get("history_result")
    if not result:
        st.caption("Refresh to load recent checks and verdict totals.")
        return

    totals = result.get("totals") or {}
    verification_totals = result.get("verification_totals") or {}
    columns = st.columns(4)
    for column, label in zip(
        columns,
        ("VERIFIED", "FALSE", "MISLEADING", "UNVERIFIED"),
    ):
        column.metric(label, verification_totals.get(label, 0))
    with st.expander("Legacy verdict totals"):
        st.json(totals)

    recent = result.get("recent") or []
    if not recent:
        st.info("No saved claims yet.")
        return
    for row in recent:
        with st.container(border=True):
            st.markdown(
                f"**{row.get('verification_label') or 'UNVERIFIED'}** "
                f"· {row.get('evidence_sufficiency') or 'unknown'}"
            )
            st.text(row.get("claim_text") or "Claim text unavailable.")
            _show_context_findings(row.get("context_findings") or [])


st.title("Ukuri")
st.caption(
    "AI-assisted claim verification. Review the cited sources before relying "
    "on any result."
)

with st.sidebar:
    st.header("Flask API")
    st.code(API_BASE_URL, language=None)
    try:
        health = _get_health(API_BASE_URL)
        if health.get("status") == "ok":
            st.success("API connected")
            st.caption(
                f"Engine: {health.get('engine', 'unknown')} · "
                f"claim analysis: {health.get('claim_analysis_engine', 'unknown')}"
            )
        else:
            st.warning("API responded, but did not report a healthy status.")
    except ApiError as exc:
        st.error(str(exc))
    st.caption(
        "The Streamlit UI talks only to Flask. Supabase credentials stay on "
        "the backend."
    )

verify_tab, news_tab, history_tab = st.tabs(
    ["Verify text", "Search news", "History"]
)
with verify_tab:
    _verify_tab()
with news_tab:
    _news_tab()
with history_tab:
    _history_tab()
