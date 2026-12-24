"""Explore the saved weekly portfolios without downloading quotes or loading models."""

import json

import altair as alt
import pandas as pd
import streamlit as st

from portfolio.analysis import (
    ALGOS, INDEX, RESULTS, RETURN, ROOT, STOCKS, TARGETS, TICKERS, WINDOWS,
    drawdowns, metrics, period_returns, read_curve, slice_year,
)

st.set_page_config(page_title="Weekly equity allocation", layout="wide")
st.html("""
<style>
.block-container {max-width:1210px;padding-top:3.7rem;padding-bottom:2rem}
h1 {letter-spacing:-.035em;line-height:1.15}
.kicker {color:#08796f;letter-spacing:.15em;font-size:.76rem;font-weight:700}
.stat {border-top:2px solid #ccdadd; padding:9px 0}
.stat b {font-size:clamp(1.35rem,2.3vw,2.1rem);letter-spacing:-.04em;display:block}
.stat span {font-size:.88rem;color:#53697a}
</style>""")
COLORS = ["#00786E", "#7247B4", "#C74A20", "#2671AC", "#708296", "#142E48"]
st.html('<div class="kicker">INDIA &nbsp; / &nbsp; WEEKLY PORTFOLIOS &nbsp; · &nbsp; FIVE NSE EQUITIES</div>')
st.title("Dynamic asset allocation")
st.write("**PPO gained 6.92%** from March 2024 to February 2026, ahead of weekly equal weights "
         "by 4.75 percentage points and behind the NIFTY 50 by 5.81 points.")
perf, weights, checks, files = st.tabs(["Performance", "Weekly weights", "Validation & costs", "Study files"])
growth = read_curve()
with perf:
    left, right = st.columns([3, 2])
    period = left.radio("Historical window", ["Full period", "2024", "2025", "2026"], horizontal=True)
    view = right.radio("Chart", ["Growth", "Drawdown"], horizontal=True)
    levels = slice_year(growth, period)
    table = metrics(levels)
    for slot, name, color in zip(st.columns(len(table)), table.index, COLORS):
        slot.html(f'<div class="stat" style="border-color:{color}"><span>{name}</span>'
                  f'<b style="color:{color}">{table.loc[name, RETURN]:+.2f}%</b></div>')
    plotted = levels * 100 if view == "Growth" else 100 * drawdowns(levels)
    frame = plotted.reset_index().melt("Date", var_name="Portfolio", value_name="Value")
    chart = alt.Chart(frame).mark_line(strokeWidth=2).encode(
        x=alt.X("Date:T", title=None),
        y=alt.Y("Value:Q", title="Growth of 100" if view == "Growth" else "Drawdown (%)",
                scale=alt.Scale(zero=False)),
        color=alt.Color("Portfolio:N", scale=alt.Scale(domain=list(table.index), range=COLORS),
                        legend=None),
        strokeDash=alt.condition(alt.FieldOneOfPredicate(field="Portfolio", oneOf=ALGOS),
                                 alt.value([1, 0]), alt.value([5, 3])),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Portfolio:N",
                 alt.Tooltip("Value:Q", format=".2f")])
    st.altair_chart(chart.properties(height=285), width="stretch", theme=None)
    st.caption(f"{levels.index[0]:%d %b %Y} – {levels.index[-1]:%d %b %Y} · "
               f"{len(levels)-1} returns · Dashed lines show benchmarks. The NIFTY 50 is a gross price index. "
               "Annual views begin at the previous year-end when available.")
    st.dataframe(table.style.format("{:.3f}"), width="stretch")
    st.download_button("Download comparison", table.to_csv(), f"comparison-{period}.csv", "text/csv")
    with st.expander("Calendar returns (%)"):
        st.dataframe(period_returns(growth).round(2), width="stretch")
with weights:
    selected = st.radio("Combined portfolio", ["PPO", "SAC", "DDPG"], horizontal=True)
    log = pd.read_csv(RESULTS/"execution_log.csv", parse_dates=["execution_date"])
    ledger = log[(log.window == "historical") & (log.seed == "combined") &
                 (log.strategy == selected)].set_index("execution_date")
    w = ledger[TARGETS].copy()
    w.columns = [t.split(".")[0] for t in TICKERS]
    avg_trade = ledger.traded_fraction.iloc[1:].mean()
    st.subheader(f"{selected} · {len(w)} weekly targets")
    st.write(f"Average traded value after entry was **{avg_trade:.2%}** of the portfolio. "
             "The 30% limit applies at execution. Weights drift until the next trade.")
    tidy = w.reset_index().melt("execution_date", var_name="Stock", value_name="Weight")
    area = alt.Chart(tidy).mark_area(interpolate="step-after").encode(
        x=alt.X("execution_date:T", title=None),
        y=alt.Y("Weight:Q", stack="zero", title="Target weight", axis=alt.Axis(format=".0%")),
        color=alt.Color("Stock:N", scale=alt.Scale(domain=list(w.columns),
                        range=["#153E5C","#2678AB","#078679","#E0AF42","#AE5639"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("execution_date:T", title="Trade"), "Stock:N",
                 alt.Tooltip("Weight:Q", format=".2%")])
    st.altair_chart(area.properties(height=290), width="stretch", theme=None)
    st.dataframe(w.sort_index(ascending=False).style.format("{:.2%}"), height=210, width="stretch")
    st.download_button("Download order history", ledger.to_csv(), f"{selected}-orders.csv", "text/csv")
with checks:
    window = st.selectbox("Evaluation period", WINDOWS, index=2,
                          format_func=lambda v: dict(zip(WINDOWS, ["2018–2020", "2021–11 Mar 2024",
                                                                  "12 Mar 2024–27 Feb 2026"]))[v])
    st.subheader("Combined portfolios")
    st.dataframe(metrics(read_curve(window=window)).round(3), width="stretch")
    seeds = pd.read_csv(RESULTS/"individual_seeds.csv")
    st.subheader("Individual seed returns (%)")
    st.dataframe(seeds[seeds.window == window].pivot(index="seed", columns="strategy", values=RETURN)
                 .round(3), width="stretch")
    st.caption("Each seed trades its own account. The combined portfolio averages proposed weights "
               "on a shared account before trading.")
    st.subheader("Historical cost sensitivity")
    st.write("Cumulative return (%) for the March 2024–February 2026 trades. "
             "The assumed fee applies per unit of stock bought or sold.")
    costs = pd.read_csv(RESULTS/"cost_sensitivity.csv", index_col=0)
    costs.columns = [f"{float(c):g} bps" for c in costs]
    st.dataframe(costs.round(3), width="stretch")
with files:
    st.subheader("Reproduce the study")
    st.write("Each model uses prices through the previous close, then targets the following close. "
             "The simulator charges 10 basis points on purchases and sales. "
             "Each of 27 fits uses 50,000 transitions on the training history available at its cutoff.")
    for title, path, mime in [
        ("Research brief", ROOT/"reports/Weekly-Study.pdf", "application/pdf"),
        ("Interview guide", ROOT/"reports/Interview-Guide.pdf", "application/pdf"),
        ("Run notebook", next((ROOT/"notebooks").glob("Dynamic*.ipynb")), "application/x-ipynb+json"),
        ("Full results and 27 models", RESULTS/"weekly_allocation_results.zip", "application/zip"),
    ]:
        st.download_button(f"Download {title.lower()}", path.read_bytes(), path.name, mime)
    with st.expander("Settings and library versions"):
        st.json(json.loads((RESULTS/"settings.json").read_bytes()))
st.divider()
st.caption("Historical analysis · The final period was previously inspected. "
           "The study does not establish future performance.")
