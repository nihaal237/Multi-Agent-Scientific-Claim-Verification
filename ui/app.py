"""VeriSci — scientific claim verification dashboard."""

import json
import os
from pathlib import Path
from urllib.parse import quote_plus

import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://127.0.0.1:8001").rstrip("/")
CATALOG_PATH = Path(__file__).parent / "claims.json"

st.set_page_config(
    page_title="VeriSci | Scientific Evidence Intelligence",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp {
    background: #0A111D;
    color: #E8F0F8;
}
[data-testid="stSidebar"] {
    background: #101B2B;
    border-right: 1px solid #253348;
}
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3.5rem;
}
h1, h2, h3 {
    color: #F2F7FC !important;
    letter-spacing: -0.025em;
}
h1 {
    font-weight: 750 !important;
    font-size: 2.5rem !important;
}
p, label {
    line-height: 1.65;
}
div[data-testid="stForm"],
div[data-testid="stVerticalBlockBorderWrapper"] > div {
    border-radius: 14px;
}
div[data-testid="stForm"] {
    border: 1px solid #293A50;
    background: #111E2F;
    padding: 1.3rem;
}
div[data-testid="stMetric"] {
    background: #142236;
    border: 1px solid #2A3A4E;
    border-radius: 12px;
    padding: 13px 16px;
}
div[data-testid="stMetricValue"] {
    color: #E9F5F7;
}
div[data-testid="stFormSubmitButton"] button[kind="primary"] {
    background: #0D8277;
    color: #FFFFFF;
    border: 1px solid #16A394;
    border-radius: 9px;
    font-weight: 700;
}
div[data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
    background: #109B8B;
    color: white;
}
div[data-testid="stSelectbox"] [data-baseweb="select"],
div[data-testid="stTextArea"] textarea {
    background: #0B1625 !important;
    color: #E8F0F8 !important;
    border-radius: 9px;
}
.kicker {
    color: #5EEAD4;
    font-size: .8rem;
    font-weight: 700;
    letter-spacing: .14em;
    text-transform: uppercase;
}
.subtitle {
    color: #9CAEC2;
    font-size: 1rem;
    line-height: 1.8;
}
.section {
    color: #B5C6D8;
    font-size: .79rem;
    font-weight: 750;
    text-transform: uppercase;
    letter-spacing: .12em;
    margin: 1rem 0;
}
.verdict {
    border: 1px solid #2F6E62;
    background: #123129;
    padding: 20px 24px;
    border-radius: 14px;
    margin: 12px 0 20px;
}
.verdict.bad {
    background: #341B27;
    border-color: #8F4257;
}
.verdict.unknown {
    background: #342A17;
    border-color: #8B6D31;
}
.verdict-title {
    color: #EAFBF5;
    font-size: 1.7rem;
    font-weight: 800;
}
.verdict-small {
    color: #BDDDD3;
    font-size: .83rem;
    margin-bottom: 7px;
    font-weight: 700;
}
.flow-step {
    min-height: 78px;
    border: 1px solid #284154;
    background: #132737;
    border-radius: 11px;
    text-align: center;
    padding: 12px 6px;
}
.flow-num {
    color: #5EEAD4;
    font-size: .75rem;
    font-weight: 700;
}
.flow-name {
    color: #E6EEF6;
    font-size: .9rem;
    font-weight: 650;
    margin-top: 5px;
}
.note {
    font-size: .82rem;
    color: #99AEC2;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def get_catalog():
    if not CATALOG_PATH.exists():
        return []
    with CATALOG_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)
    return [
        x for x in data
        if isinstance(x, dict) and x.get("id") and x.get("claim")
    ]


def api_get(endpoint, timeout=5):
    try:
        response = requests.get(API_URL + endpoint, timeout=timeout)
        return response.status_code, response.json()
    except (requests.RequestException, ValueError):
        return None, {}


def show_workflow():
    stages = [
        ("01", "Analyze"),
        ("02", "Retrieve"),
        ("03", "Rerank"),
        ("04", "Verify"),
        ("05", "Report"),
    ]
    cols = st.columns(5, gap="small")
    for col, (number, name) in zip(cols, stages):
        with col:
            st.markdown(
                f'<div class="flow-step">'
                f'<div class="flow-num">{number}</div>'
                f'<div class="flow-name">{name}</div>'
                '</div>',
                unsafe_allow_html=True,
            )


def show_evidence(items):
    if not items:
        st.info("No evidence sentences were returned.")
        return

    for idx, item in enumerate(items, 1):
        if not isinstance(item, dict):
            continue

        title = str(item.get("title") or "Untitled publication")
        doc_id = str(item.get("doc_id", "Unknown"))
        sentence_id = item.get("sentence_id", "—")
        score = item.get("score")

        with st.container(border=True):
            top, right = st.columns([4, 1])
            with top:
                st.caption(f"EVIDENCE {idx:02d} · DOCUMENT {doc_id}")
                st.markdown(f"**{title}**")
                if title != "Untitled publication":
                    search_url = (
                        "https://scholar.google.com/scholar?q="
                        + quote_plus(title)
                    )
                    st.link_button(
                        "Find publication",
                        search_url,
                        help="Search Google Scholar by title; exact match not verified.",
                    )
            with right:
                if isinstance(score, (int, float)):
                    st.metric("Rerank score", f"{score:.2f}")

            st.write(item.get("text") or "No sentence text available.")
            st.caption(f"Document ID {doc_id} · Sentence {sentence_id}")


def show_result(result):
    verdict = str(result.get("verdict", "UNKNOWN")).upper()

    if verdict == "SUPPORT":
        label = "Evidence supports this claim"
        cls = ""
    elif verdict in ("CONTRADICT", "REFUTE", "REFUTES"):
        label = "Evidence contradicts this claim"
        cls = "bad"
    else:
        label = "Insufficient or uncertain evidence"
        cls = "unknown"

    st.markdown(
        '<div class="section">Verification outcome</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="verdict {cls}">'
        f'<div class="verdict-small">MODEL VERDICT · {verdict}</div>'
        f'<div class="verdict-title">{label}</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.caption("SCIENTIFIC CLAIM ANALYZED")
        st.write(result.get("claim") or "Claim unavailable")

    evidence = result.get("evidence", [])
    if not isinstance(evidence, list):
        evidence = []

    paper_ids = result.get("paper_ids", [])
    if not isinstance(paper_ids, list):
        paper_ids = []

    try:
        agreement = f"{float(result['confidence']):.2f}"
    except (KeyError, TypeError, ValueError):
        agreement = "—"

    try:
        latency = f"{float(result['latency_seconds']):.1f}s"
    except (KeyError, TypeError, ValueError):
        latency = "—"

    a, b, c, d = st.columns(4)
    a.metric("Vote agreement", agreement)
    b.metric("Evidence", len(evidence))
    c.metric("Retrieved papers", len(paper_ids))
    d.metric("API latency", latency)

    st.caption(
        "Vote agreement measures consistency of weighted evidence predictions; "
        "it is not the probability that the claim is true."
    )

    st.write("")
    st.markdown(
        '<div class="section">Verification pipeline</div>',
        unsafe_allow_html=True,
    )
    show_workflow()

    st.caption(
        "These represent the implemented verification stages. "
        "Individual stage timings and intermediate agent traces "
        "are not currently exposed by the API."
    )

    with st.expander("How the five-stage verification works"):
        st.markdown(
            "**01 ? Analyze** ? Prepare the scientific claim "
            "for evidence retrieval.\n\n"
            "**02 ? Retrieve** ? Search the indexed scientific "
            "corpus using hybrid retrieval.\n\n"
            "**03 ? Rerank** ? Score candidate evidence sentences "
            "and select the most relevant passages.\n\n"
            "**04 ? Verify** ? Apply the scientific-domain NLI "
            "model and aggregate evidence predictions.\n\n"
            "**05 ? Report** ? Produce the verdict, selected "
            "evidence, and supporting verification metadata."
        )

    st.write("")
    evidence_tab, retrieval_tab, technical_tab = st.tabs([
        "Research evidence",
        "Retrieval inspection",
        "Technical report",
    ])

    with evidence_tab:
        st.markdown("#### Selected scientific evidence")
        show_evidence(evidence)

    with retrieval_tab:
        st.markdown("#### Retrieved publications")
        st.caption(
            "Ordered document identifiers returned by the retrieval pipeline. "
            "The API currently exposes the final retrieved paper list and "
            "selected evidence, not every intermediate candidate."
        )

        if paper_ids:
            for i, paper_id in enumerate(paper_ids, 1):
                st.markdown(f"`{i:02d}` · Paper `{paper_id}`")
        else:
            st.info("No retrieved paper IDs were returned.")

        st.divider()
        st.markdown("#### Ranked evidence scores")
        st.caption(
            "These are sentence reranking scores, not probabilities "
            "or NLI confidence values."
        )

        ranked = [
            x for x in evidence
            if isinstance(x, dict)
            and isinstance(x.get("score"), (int, float))
        ]
        if ranked:
            st.dataframe(
                [
                    {
                        "Paper": x.get("doc_id"),
                        "Sentence": x.get("sentence_id"),
                        "Rerank score": round(float(x["score"]), 3),
                        "Evidence text": x.get("text", ""),
                    }
                    for x in ranked
                ],
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("No sentence reranking scores available.")

    with technical_tab:
        report = result.get("report")
        if isinstance(report, dict):
            st.markdown("#### Model explanation")
            st.write(report.get(
                "explanation",
                "No explanation was returned.",
            ))

            c1, c2, c3 = st.columns(3)
            c1.metric("Tool calls", report.get("tool_calls", "—"))
            c2.metric("Retries", report.get("retry_count", "—"))
            c3.metric("Model V", result.get("model_version", "4"))

        with st.expander("Full prediction JSON"):
            st.json(result)

    st.write("")
    st.download_button(
        "Download verification report",
        data=json.dumps(result, indent=2, default=str),
        file_name="verisci_verification.json",
        mime="application/json",
        use_container_width=True,
    )


catalog = get_catalog()

with st.sidebar:
    st.markdown("## 🔬 VeriSci")
    st.caption("SCIENTIFIC EVIDENCE INTELLIGENCE")
    st.divider()

    st.markdown("**System status**")
    health_code, _ = api_get("/health")
    ready_code, _ = api_get("/ready")
    _, model_info = api_get("/model-info")

    if health_code == 200:
        st.success("API connected")
    else:
        st.error("API offline")

    if ready_code == 200:
        st.success("Model ready")
    elif health_code == 200:
        st.info("Model will load on first request")
    else:
        st.warning("Model unavailable")

    st.divider()
    st.markdown("**Registered model**")
    st.write("ScientificClaimVerifier")
    st.caption(f"MLflow version {model_info.get('model_version', '4')}")

    st.divider()
    st.markdown("**Research catalog**")
    st.write(f"{len(catalog)} annotated SciFact claims")
    st.caption(
        "Dataset claims are for demonstration and are not a "
        "separate independent benchmark."
    )
    st.divider()
    st.caption(
        "VeriSci provides evidence-based model assessments, "
        "not scientific consensus or medical advice."
    )


st.markdown(
    '<div class="kicker">Research intelligence platform</div>',
    unsafe_allow_html=True,
)
st.title("Scientific verification, grounded in evidence.")
st.markdown(
    '<div class="subtitle">'
    'Choose a scientific statement, review the predicted verdict, '
    'and explore the research retrieved by the multi-agent system.'
    '</div>',
    unsafe_allow_html=True,
)

st.write("")
st.markdown(
    '<div class="section">Claim verification</div>',
    unsafe_allow_html=True,
)

mode = st.radio(
    "Claim source",
    ["SciFact dataset", "Custom scientific claim"],
    horizontal=True,
)

with st.form("verify_form"):
    if mode == "SciFact dataset":
        if catalog:
            selected_id = st.selectbox(
                "Select a scientific claim",
                options=list(range(len(catalog))),
                format_func=lambda idx: catalog[idx]["claim"],
                help="Search by typing a word or phrase in the dropdown.",
            )
            claim = catalog[selected_id]["claim"]
            st.caption(
                f"SciFact development claim ID: {catalog[selected_id]['id']}"
            )
        else:
            claim = ""
            st.warning(
                "Claim catalog missing. Generate ui/claims.json first."
            )
    else:
        claim = st.text_area(
            "Enter a scientific statement",
            placeholder="Enter one specific scientific claim...",
            height=125,
            max_chars=2000,
        )
        st.caption(
            "Custom claims are allowed, but evidence coverage "
            "is limited to the indexed SciFact corpus."
        )

    submitted = st.form_submit_button(
        "Verify scientific claim",
        type="primary",
        use_container_width=True,
    )

if submitted:
    if len(claim.strip()) < 5:
        st.warning("Please select or enter a valid scientific claim.")
    else:
        st.session_state.pop("result", None)

        with st.spinner(
            "Retrieving publications, reranking evidence, "
            "and calculating the verification verdict..."
        ):
            try:
                response = requests.post(
                    API_URL + "/verify",
                    json={"claim": claim.strip()},
                    timeout=900,
                )
                response.raise_for_status()
                st.session_state["result"] = response.json()
            except requests.Timeout:
                st.error("Verification timed out.")
            except requests.RequestException:
                st.error(
                    "The API could not verify this claim. "
                    "Inspect Docker Compose logs for details."
                )
            except ValueError:
                st.error("The API response was not valid JSON.")

if "result" in st.session_state:
    st.divider()
    show_result(st.session_state["result"])
else:
    st.write("")
    with st.container(border=True):
        st.markdown("#### How VeriSci works")
        show_workflow()
        st.caption(
            "Hybrid retrieval finds candidate research, "
            "reranking selects relevant passages, and a scientific "
            "NLI verifier produces evidence-based predictions."
        )

st.divider()
st.caption(
    "VeriSci · ScientificClaimVerifier V4 · "
    "Evidence-backed assessments, not guaranteed scientific truth."
)
