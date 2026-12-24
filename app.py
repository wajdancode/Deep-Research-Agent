import os
import sys
import time
from datetime import datetime
from typing import Type

# --- Fix SQLite version on Streamlit Community Cloud (must be at the very top) ---
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

# Disable background telemetry on cloud hosting
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["OTEL_SDK_DISABLED"] = "true"

import streamlit as st
from pydantic import BaseModel, Field
from crewai import Agent, Task, Crew, LLM, Process
from crewai.tools import BaseTool
from ddgs import DDGS

# --- Page Config ---
st.set_page_config(
    page_title="AI Research Agent",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Editorial Light CSS ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=Inter:wght@400;500;600&display=swap');

    .stApp {
        background-color: #FAF9F6;
        color: #1F1F1D;
        font-family: 'Inter', sans-serif;
    }

    header[data-testid="stHeader"] {
        background-color: transparent;
    }
    .block-container {
        max-width: 860px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
    }

    section[data-testid="stSidebar"] {
        background-color: #F3F2EE;
        border-right: 1px solid #E6E3DC;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }

    .sidebar-brand {
        font-family: 'Inter', sans-serif;
        font-size: 0.95rem;
        font-weight: 600;
        color: #1F1F1D;
        display: flex;
        align-items: center;
        gap: 0.45rem;
        padding-bottom: 1rem;
        margin-bottom: 1rem;
        border-bottom: 1px solid #E6E3DC;
    }
    .sidebar-label {
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #6B6A65;
        margin-bottom: 0.75rem;
    }
    .status-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-size: 0.85rem;
        margin-bottom: 1.1rem;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        background-color: #FFFFFF;
        border: 1px solid #E2DFD7;
        border-radius: 999px;
        padding: 0.18rem 0.65rem;
        font-size: 0.78rem;
        font-weight: 500;
        color: #1F1F1D;
    }
    .status-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: #2E9E5B;
        display: inline-block;
    }
    .status-dot-missing {
        background-color: #D97706;
    }
    .sidebar-footer {
        font-size: 0.75rem;
        color: #8A8880;
        border-top: 1px solid #E6E3DC;
        padding-top: 0.8rem;
        margin-top: 2rem;
    }

    .hero-title {
        font-family: 'Newsreader', Georgia, serif;
        font-size: 2.75rem;
        font-weight: 600;
        color: #1A1A18;
        text-align: center;
        letter-spacing: -0.02em;
        margin-bottom: 0.3rem;
        line-height: 1.15;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #6B6A65;
        text-align: center;
        margin-bottom: 1.8rem;
    }

    div[data-testid="stForm"] {
        background-color: #FFFFFF;
        border: 1px solid #E2DFD7;
        border-radius: 12px;
        padding: 0.45rem 0.55rem 0.45rem 0.7rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
        margin-bottom: 1.75rem;
    }
    div[data-testid="stForm"] input {
        border: none !important;
        box-shadow: none !important;
        background-color: transparent !important;
        font-size: 0.95rem !important;
        color: #1F1F1D !important;
        padding-left: 0.2rem !important;
    }
    div[data-testid="stForm"] div[data-testid="stTextInputRootElement"] {
        border: none !important;
        background: transparent !important;
        box-shadow: none !important;
    }

    div[data-testid="stFormSubmitButton"] button {
        background-color: #1C1C1C !important;
        color: #FFFFFF !important;
        border: 1px solid #1C1C1C !important;
        border-radius: 8px !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
        padding: 0.45rem 1.1rem !important;
        white-space: nowrap !important;
        transition: background-color 0.15s ease;
    }
    div[data-testid="stFormSubmitButton"] button:hover {
        background-color: #333330 !important;
        border-color: #333330 !important;
    }

    .report-meta-kicker {
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        color: #6B6A65;
        text-transform: uppercase;
    }
    .report-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #1A1A18;
        margin-top: 0.15rem;
    }
    .report-submeta {
        font-size: 0.8rem;
        color: #7D7B74;
        margin-top: 0.15rem;
    }
    .report-divider {
        border: none;
        border-top: 1px solid #ECEAE4;
        margin: 1.25rem 0;
    }

    div[data-testid="stDownloadButton"] button {
        background-color: #FFFFFF !important;
        color: #1F1F1D !important;
        border: 1px solid #D8D5CD !important;
        border-radius: 8px !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        padding: 0.35rem 0.85rem !important;
    }
    div[data-testid="stDownloadButton"] button:hover {
        background-color: #F6F5F0 !important;
        border-color: #C4C0B6 !important;
    }

    .sources-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.75rem;
    }
    .source-tag {
        background-color: #F4F3EE;
        border: 1px solid #E5E2DA;
        border-radius: 6px;
        padding: 0.2rem 0.55rem;
        font-size: 0.76rem;
        color: #4A4945 !important;
        text-decoration: none !important;
    }
    .source-tag:hover {
        background-color: #EAE8E1;
        color: #1F1F1D !important;
    }

    .report-body h1, .report-body h2, .report-body h3 {
        font-family: 'Inter', sans-serif;
        color: #1A1A18;
        font-weight: 600;
        letter-spacing: -0.01em;
    }
    .report-body h2 {
        font-size: 1.15rem;
        margin-top: 1.4rem;
        padding-top: 1rem;
        border-top: 1px solid #ECEAE4;
    }
    .report-body p, .report-body li {
        font-size: 0.93rem;
        line-height: 1.65;
        color: #2B2A27;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Check Secret for Groq API Key ---
secret_key = st.secrets.get("GROQ_API_KEY") if "GROQ_API_KEY" in st.secrets else None

# --- Sidebar ---
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">📖 Research Agent <span style="color:#8A8880;font-weight:400;font-size:0.78rem;">v1.0</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-label">Settings</div>', unsafe_allow_html=True)

    if secret_key:
        api_key = secret_key
        st.markdown(
            """
            <div class="status-row">
                <span>API Key Status</span>
                <span class="status-pill"><span class="status-dot"></span> Connected</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="status-row">
                <span>API Key Status</span>
                <span class="status-pill"><span class="status-dot status-dot-missing"></span> Needed</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        api_key = st.text_input(
            "Groq API Key",
            type="password",
            placeholder="gsk_...",
            help="Add GROQ_API_KEY in Streamlit Secrets to hide this field.",
        )

    max_results = st.slider("Max search results", min_value=3, max_value=10, value=5)

    depth = st.selectbox(
        "Research Depth",
        options=["Concise", "Balanced", "Comprehensive"],
        index=1,
    )

    st.markdown('<div class="sidebar-footer">Streamlit App · 2026</div>', unsafe_allow_html=True)

# --- Centered Hero Header ---
st.markdown('<div class="hero-title">AI Research Agent</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">Synthesize web intelligence, verify key findings, and generate cited reports</div>',
    unsafe_allow_html=True,
)

# --- Depth Instructions ---
DEPTH_GUIDE = {
    "Concise": "Keep the report brief and punchy (~300-450 words): a short Executive Summary and 3-5 crisp Key Findings.",
    "Balanced": "Write a clear, well-paced report (~550-800 words) with an Executive Summary, Key Findings, and Key Implications.",
    "Comprehensive": "Write a thorough, detailed report (~900-1300 words) with an Executive Summary, detailed Key Findings, Trends & Challenges, and Strategic Implications.",
}


# --- Run CrewAI Research ---
def run_research(topic: str, groq_api_key: str, max_res: int, research_depth: str):
    collected_sources = []
    seen_urls = set()

    def do_ddgs_search(query: str) -> str:
        with DDGS() as ddgs:
            results = ddgs.text(query, max_results=max_res)
        if not results:
            return "No search results found for this query."

        formatted = []
        for i, item in enumerate(results, start=1):
            title = item.get("title", "No title")
            href = item.get("href", "")
            body = item.get("body", "")
            if href and href not in seen_urls:
                seen_urls.add(href)
                collected_sources.append({"title": title, "url": href})
            formatted.append(f"{i}. {title}\n   URL: {href}\n   Summary: {body}")
        return "\n\n".join(formatted)

    class SearchInput(BaseModel):
        query: str = Field(
            ...,
            description="A plain text search query string, e.g. 'solid-state batteries 2026'.",
        )

    class LookupFactsTool(BaseTool):
        name: str = "lookup_facts"
        description: str = (
            "Search the internet for factual information. "
            "Always pass only one argument: {'query': '<search text>'}."
        )
        args_schema: Type[BaseModel] = SearchInput

        def _run(self, query: str) -> str:
            try:
                return do_ddgs_search(query)
            except Exception as e:
                return f"Search error occurred: {e}"

    llm = LLM(
        model="groq/openai/gpt-oss-120b",
        api_key=groq_api_key,
        temperature=0.4,
    )

    start_time = time.time()

    def build_and_run(extra_context: str = "", use_tool: bool = True) -> str:
        researcher = Agent(
            role="Senior Research Analyst",
            goal=(
                f"Research '{topic}' and write a clear, factual, "
                "cited Markdown report."
            ),
            backstory=(
                "You are a careful analyst who synthesizes accurate facts "
                "and writes clean editorial reports with verified source links."
            ),
            tools=[LookupFactsTool()] if use_tool else [],
            llm=llm,
            verbose=False,
            allow_delegation=False,
            max_iter=5,
        )

        context_block = (
            f"\n\nSearch results already gathered for you:\n{extra_context}\n"
            if extra_context
            else '\n1. Call `lookup_facts` using ONLY {"query": "..."} (never pass `cursor` or `id`).\n'
        )

        task = Task(
            description=(
                f"Research the topic: **{topic}**.\n"
                f"Depth requirement: {DEPTH_GUIDE[research_depth]}"
                f"{context_block}\n"
                "Write the report in clean Markdown using `##` headings:\n"
                "- `## Executive Summary`\n"
                "- `## Key Findings` (use bold lead-in bullet points)\n"
                "- `## Trends & Implications` (include for Balanced/Comprehensive depth)\n"
                "Only state facts supported by the search results, and do not invent URLs."
            ),
            expected_output="A clean, well-structured Markdown research report using ## headings.",
            agent=researcher,
        )

        crew = Crew(
            agents=[researcher],
            tasks=[task],
            process=Process.sequential,
            verbose=False,
        )
        return str(crew.kickoff())

    try:
        output = build_and_run(use_tool=True)
    except Exception as err:
        if "tool_use_failed" in str(err) or "Tool call validation failed" in str(err):
            # Fallback: fetch live DuckDuckGo results directly, then let CrewAI write the report
            fallback_results = do_ddgs_search(topic)
            output = build_and_run(extra_context=fallback_results, use_tool=False)
        else:
            raise

    elapsed = int(round(time.time() - start_time))
    return output, collected_sources, elapsed


# --- Unified Search Bar Form ---
with st.form(key="research_form", border=False):
    col_input, col_btn = st.columns([4.6, 1.4], vertical_alignment="center")
    with col_input:
        topic_input = st.text_input(
            "Research topic",
            placeholder="Latest breakthroughs in solid-state batteries in 2026",
            label_visibility="collapsed",
        )
    with col_btn:
        submitted = st.form_submit_button("Generate Report", use_container_width=True)

if submitted:
    if not api_key:
        st.error("Please add your Groq API key in Streamlit Secrets or the sidebar.")
    elif not topic_input.strip():
        st.warning("Enter a research topic to get started.")
    else:
        with st.spinner("Researching sources and drafting your report..."):
            try:
                report_md, sources, elapsed_sec = run_research(
                    topic_input.strip(),
                    api_key.strip(),
                    max_results,
                    depth,
                )
                st.session_state["report_data"] = {
                    "topic": topic_input.strip(),
                    "markdown": report_md,
                    "sources": sources,
                    "elapsed": elapsed_sec,
                    "timestamp": datetime.now().strftime("%H:%M"),
                }
            except Exception as e:
                st.error(f"Something went wrong: {e}")

# --- Editorial Report Card ---
if "report_data" in st.session_state:
    data = st.session_state["report_data"]
    num_sources = len(data["sources"])

    with st.container(border=True):
        header_left, header_right = st.columns([4, 1.3], vertical_alignment="center")
        with header_left:
            st.markdown(
                f"""
                <div class="report-meta-kicker">Report</div>
                <div class="report-title">{data['topic']}</div>
                <div class="report-submeta">Generated at {data['timestamp']} · {data['elapsed']}s · {num_sources} source{'s' if num_sources != 1 else ''} analyzed</div>
                """,
                unsafe_allow_html=True,
            )
        with header_right:
            safe_name = data["topic"][:40].replace(" ", "_").lower()
            st.download_button(
                label="⬇ Download .md",
                data=data["markdown"],
                file_name=f"{safe_name}_report.md",
                mime="text/markdown",
                use_container_width=True,
            )

        st.markdown('<hr class="report-divider">', unsafe_allow_html=True)

        st.markdown('<div class="report-body">', unsafe_allow_html=True)
        st.markdown(data["markdown"])
        st.markdown("</div>", unsafe_allow_html=True)

        if data["sources"]:
            st.markdown('<hr class="report-divider">', unsafe_allow_html=True)
            st.markdown('<div class="report-meta-kicker">Sources</div>', unsafe_allow_html=True)
            chips_html = "".join(
                f'<a class="source-tag" href="{s["url"]}" target="_blank">{s["title"][:48]}</a>'
                for s in data["sources"]
            )
            st.markdown(f'<div class="sources-wrap">{chips_html}</div>', unsafe_allow_html=True)
