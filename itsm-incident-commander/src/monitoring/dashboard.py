"""
dashboard.py — LLMOps monitoring dashboard built with Streamlit.

Launch: streamlit run src/monitoring/dashboard.py

Sections:
  1. Live KPI cards   — accuracy, hallucination rate, escalation precision, SLA compliance.
  2. Action breakdown — pie chart of close/update/escalate/notify distribution.
  3. Latency trend    — line chart of rolling P50 latency per model.
  4. Accuracy trend   — rolling 20-decision accuracy window.
  5. Model comparison — teacher vs student accuracy/latency side-by-side bar chart.
  6. Recent decisions — scrollable table of last 20 decisions with colour coding.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page config — must be first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ITSM Incident Commander — LLMOps",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Custom CSS — industrial/utilitarian dark theme
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
        background-color: #0d0f14;
        color: #e2e8f0;
    }

    .main { background-color: #0d0f14; }

    .kpi-card {
        background: linear-gradient(135deg, #13171f 0%, #1a1f2e 100%);
        border: 1px solid #2a3042;
        border-radius: 8px;
        padding: 1.2rem 1.5rem;
        text-align: center;
        font-family: 'IBM Plex Mono', monospace;
    }

    .kpi-value {
        font-size: 2.2rem;
        font-weight: 600;
        line-height: 1.1;
    }

    .kpi-label {
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #64748b;
        margin-top: 4px;
    }

    .kpi-green  { color: #22d3a1; }
    .kpi-red    { color: #ef4444; }
    .kpi-yellow { color: #f59e0b; }
    .kpi-blue   { color: #38bdf8; }

    h1 { font-family: 'IBM Plex Mono', monospace; font-size: 1.4rem !important; letter-spacing: 0.05em; }
    h2 { font-family: 'IBM Plex Mono', monospace; font-size: 1rem !important; color: #64748b; text-transform: uppercase; letter-spacing: 0.1em; }

    .status-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.72rem;
        font-family: 'IBM Plex Mono', monospace;
        font-weight: 600;
    }

    .badge-online  { background: #14532d; color: #4ade80; }
    .badge-offline { background: #7f1d1d; color: #fca5a5; }

    .stDataFrame { font-family: 'IBM Plex Mono', monospace !important; font-size: 0.8rem !important; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

METRICS_LOG = Path("./logs/metrics.jsonl")
DECISIONS_LOG = Path("./logs/decisions.jsonl")


@st.cache_data(ttl=5)
def load_metrics_log(path: Path) -> List[Dict[str, Any]]:
    """Load JSONL metrics log. Returns empty list if file absent."""
    if not path.exists():
        return []
    records = []
    with open(path) as f:
        for line in f:
            try:
                records.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue
    return records


def generate_demo_data(n: int = 80) -> List[Dict[str, Any]]:
    """
    Generate synthetic demo data when no real log file exists.
    Simulates two models with realistic performance differences.
    """
    actions = ["close_ticket", "update_ticket", "escalate_ticket", "notify_manager"]
    models = ["gpt-4o", "mistralai/Mistral-7B-Instruct-v0.2"]
    priorities = ["P1", "P2", "P3", "P4"]
    records = []
    for i in range(n):
        model = models[i % 2]
        is_teacher = model == "gpt-4o"
        action = random.choices(actions, weights=[0.3, 0.4, 0.2, 0.1])[0]
        correct = random.random() < (0.91 if is_teacher else 0.84)
        hallucination = random.random() < (0.04 if is_teacher else 0.09)
        latency = random.gauss(900 if is_teacher else 450, 80 if is_teacher else 60)
        records.append({
            "ticket_id": f"INC{100000 + i:06d}",
            "action": action,
            "latency_ms": max(100, latency),
            "model": model,
            "is_correct": correct,
            "is_hallucination": hallucination,
            "priority": random.choice(priorities),
            "ts": time.time() - (n - i) * 180,  # ~3 min apart
        })
    return records


def compute_kpis(records: List[Dict]) -> Dict[str, float]:
    if not records:
        return {}
    labelled = [r for r in records if r.get("is_correct") is not None]
    accuracy = sum(r["is_correct"] for r in labelled) / len(labelled) if labelled else 0

    hal_checked = [r for r in records if r.get("is_hallucination") is not None]
    hallucination_rate = sum(r["is_hallucination"] for r in hal_checked) / len(hal_checked) if hal_checked else 0

    escalations = [r for r in records if r.get("action") == "escalate_ticket"]
    correct_esc = [r for r in escalations if r.get("priority") in ("P1", "P2")]
    escalation_precision = len(correct_esc) / len(escalations) if escalations else 1.0

    avg_latency = sum(r["latency_ms"] for r in records) / len(records)

    return {
        "accuracy": accuracy,
        "hallucination_rate": hallucination_rate,
        "escalation_precision": escalation_precision,
        "avg_latency_ms": avg_latency,
        "total_tickets": len(records),
    }


# ---------------------------------------------------------------------------
# Main dashboard layout
# ---------------------------------------------------------------------------

def main() -> None:
    # Header
    col_title, col_status = st.columns([4, 1])
    with col_title:
        st.markdown("# 🛡️ ITSM INCIDENT COMMANDER")
        st.markdown("#### LLMOps Observability Dashboard")
    with col_status:
        st.markdown("""
        <div style="margin-top:20px; text-align:right">
            <span class="status-badge badge-online">● LIVE</span>
        </div>""", unsafe_allow_html=True)

    st.divider()

    # Load data
    raw_records = load_metrics_log(METRICS_LOG)
    if not raw_records:
        st.info("No live data found — showing demo data. Run the agent to populate real metrics.")
        raw_records = generate_demo_data(80)

    df = pd.DataFrame(raw_records)
    df["ts"] = pd.to_datetime(df["ts"], unit="s")
    kpis = compute_kpis(raw_records)

    # ── KPI Row ──────────────────────────────────────────────────────────
    st.markdown("## KEY PERFORMANCE INDICATORS")
    k1, k2, k3, k4, k5 = st.columns(5)

    def kpi_card(col, label: str, value: str, css_class: str) -> None:
        col.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-value {css_class}">{value}</div>
            <div class="kpi-label">{label}</div>
        </div>""", unsafe_allow_html=True)

    kpi_card(k1, "TOTAL TICKETS", f"{kpis.get('total_tickets',0):,}", "kpi-blue")
    acc = kpis.get("accuracy", 0)
    kpi_card(k2, "ROLLING ACCURACY", f"{acc*100:.1f}%", "kpi-green" if acc > 0.85 else "kpi-yellow")
    hr = kpis.get("hallucination_rate", 0)
    kpi_card(k3, "HALLUCINATION RATE", f"{hr*100:.1f}%", "kpi-green" if hr < 0.05 else "kpi-red")
    ep = kpis.get("escalation_precision", 1)
    kpi_card(k4, "ESCALATION PRECISION", f"{ep*100:.1f}%", "kpi-green" if ep > 0.8 else "kpi-yellow")
    lat = kpis.get("avg_latency_ms", 0)
    kpi_card(k5, "AVG LATENCY (ms)", f"{lat:.0f}", "kpi-blue" if lat < 1000 else "kpi-yellow")

    st.divider()

    # ── Row 2: Action Distribution + Accuracy Trend ──────────────────────
    col_pie, col_acc = st.columns(2)

    with col_pie:
        st.markdown("## ACTION DISTRIBUTION")
        if "action" in df.columns:
            action_counts = df["action"].value_counts().reset_index()
            action_counts.columns = ["Action", "Count"]
            fig_pie = px.pie(
                action_counts,
                values="Count",
                names="Action",
                color_discrete_sequence=["#22d3a1", "#38bdf8", "#f59e0b", "#a78bfa"],
                hole=0.4,
            )
            fig_pie.update_layout(
                paper_bgcolor="#0d0f14",
                plot_bgcolor="#0d0f14",
                font_color="#e2e8f0",
                legend=dict(orientation="h", yanchor="bottom", y=-0.2),
                margin=dict(t=20, b=40),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

    with col_acc:
        st.markdown("## ROLLING ACCURACY (LAST 100 TICKETS)")
        labelled = df[df["is_correct"].notna()].copy()
        if not labelled.empty:
            labelled = labelled.sort_values("ts")
            labelled["rolling_acc"] = labelled["is_correct"].rolling(window=20, min_periods=1).mean()
            fig_acc = px.line(
                labelled,
                x="ts",
                y="rolling_acc",
                color="model",
                color_discrete_map={
                    "gpt-4o": "#22d3a1",
                    "mistralai/Mistral-7B-Instruct-v0.2": "#38bdf8",
                },
                labels={"rolling_acc": "Accuracy", "ts": "Time"},
            )
            fig_acc.update_layout(
                paper_bgcolor="#0d0f14",
                plot_bgcolor="#13171f",
                font_color="#e2e8f0",
                xaxis=dict(gridcolor="#2a3042"),
                yaxis=dict(gridcolor="#2a3042", range=[0.5, 1.0], tickformat=".0%"),
                legend=dict(orientation="h", yanchor="bottom", y=-0.35),
                margin=dict(t=20, b=40),
            )
            st.plotly_chart(fig_acc, use_container_width=True)

    # ── Row 3: Hallucination Trend + Model Comparison ─────────────────────
    col_hal, col_cmp = st.columns(2)

    with col_hal:
        st.markdown("## HALLUCINATION RATE TREND")
        hal_df = df[df["is_hallucination"].notna()].copy().sort_values("ts")
        if not hal_df.empty:
            hal_df["rolling_hal"] = hal_df["is_hallucination"].rolling(window=20, min_periods=1).mean()
            fig_hal = px.area(
                hal_df,
                x="ts",
                y="rolling_hal",
                color="model",
                color_discrete_sequence=["#ef4444", "#f97316"],
                labels={"rolling_hal": "Hallucination Rate", "ts": "Time"},
            )
            fig_hal.update_layout(
                paper_bgcolor="#0d0f14",
                plot_bgcolor="#13171f",
                font_color="#e2e8f0",
                xaxis=dict(gridcolor="#2a3042"),
                yaxis=dict(gridcolor="#2a3042", tickformat=".0%"),
                legend=dict(orientation="h", yanchor="bottom", y=-0.35),
                margin=dict(t=20, b=40),
            )
            st.plotly_chart(fig_hal, use_container_width=True)

    with col_cmp:
        st.markdown("## MODEL COMPARISON")
        if "model" in df.columns:
            model_stats = df.groupby("model").agg(
                accuracy=("is_correct", "mean"),
                hallucination=("is_hallucination", "mean"),
                latency=("latency_ms", "median"),
                count=("ticket_id", "count"),
            ).reset_index()

            fig_bar = go.Figure()
            metrics_to_show = [
                ("accuracy", "Accuracy", "#22d3a1"),
                ("hallucination", "Hallucination Rate", "#ef4444"),
            ]
            for field, label, colour in metrics_to_show:
                if field in model_stats.columns:
                    fig_bar.add_trace(go.Bar(
                        name=label,
                        x=model_stats["model"].str.split("/").str[-1],
                        y=model_stats[field] * 100,
                        marker_color=colour,
                        text=(model_stats[field] * 100).round(1).astype(str) + "%",
                        textposition="outside",
                    ))
            fig_bar.update_layout(
                barmode="group",
                paper_bgcolor="#0d0f14",
                plot_bgcolor="#13171f",
                font_color="#e2e8f0",
                xaxis=dict(gridcolor="#2a3042"),
                yaxis=dict(gridcolor="#2a3042", title="Percentage (%)"),
                legend=dict(orientation="h", yanchor="bottom", y=-0.35),
                margin=dict(t=20, b=60),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # ── Row 4: Latency histogram ──────────────────────────────────────────
    st.markdown("## LATENCY DISTRIBUTION BY MODEL")
    if "latency_ms" in df.columns and "model" in df.columns:
        fig_lat = px.histogram(
            df,
            x="latency_ms",
            color="model",
            nbins=40,
            barmode="overlay",
            opacity=0.7,
            color_discrete_map={
                "gpt-4o": "#22d3a1",
                "mistralai/Mistral-7B-Instruct-v0.2": "#38bdf8",
            },
            labels={"latency_ms": "Latency (ms)"},
        )
        fig_lat.update_layout(
            paper_bgcolor="#0d0f14",
            plot_bgcolor="#13171f",
            font_color="#e2e8f0",
            xaxis=dict(gridcolor="#2a3042"),
            yaxis=dict(gridcolor="#2a3042"),
            margin=dict(t=20, b=40),
            height=250,
        )
        st.plotly_chart(fig_lat, use_container_width=True)

    # ── Row 5: Recent decisions table ─────────────────────────────────────
    st.markdown("## RECENT DECISIONS")
    recent = df.sort_values("ts", ascending=False).head(20).copy()
    if not recent.empty:
        display_cols = ["ticket_id", "action", "model", "latency_ms", "is_correct", "is_hallucination", "ts"]
        available = [c for c in display_cols if c in recent.columns]
        display_df = recent[available].rename(columns={
            "ticket_id": "Ticket",
            "action": "Action",
            "model": "Model",
            "latency_ms": "Latency (ms)",
            "is_correct": "Correct",
            "is_hallucination": "Hallucination",
            "ts": "Timestamp",
        })
        if "Latency (ms)" in display_df.columns:
            display_df["Latency (ms)"] = display_df["Latency (ms)"].round(0).astype(int)
        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )

    # Auto-refresh
    st.markdown("---")
    col_refresh, col_info = st.columns([2, 3])
    with col_refresh:
        if st.button("🔄 Refresh Metrics"):
            st.cache_data.clear()
            st.rerun()
    with col_info:
        st.caption(f"Dashboard auto-refreshes on button click. Last loaded: {pd.Timestamp.now().strftime('%H:%M:%S')}")


if __name__ == "__main__":
    main()
