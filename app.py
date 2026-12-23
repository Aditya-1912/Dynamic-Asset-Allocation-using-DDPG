"""Offline dashboard for the archived five-stock experiment."""

import altair as alt
import pandas as pd
import streamlit as st

from portfolio.analysis import (
    ROOT, RESULTS, SERIES, drawdowns, metrics, period_returns, read_study, worst_drawdown,
)

st.set_page_config(page_title="DDPG · Portfolio study", layout="wide")
st.html("""
<style>
.block-container {max-width:1220px; padding-top:3.4rem; padding-bottom:2rem}
h1 {letter-spacing:-.035em;line-height:1.15}
.kicker {color:#08796f;letter-spacing:.15em;font-size:.76rem;font-weight:700}
.stat {border-top:2px solid #ccdadd; padding:12px 0}
.stat b {font-size:clamp(1.35rem,2.3vw,2.1rem);letter-spacing:-.04em;display:block}
.stat span {font-size:.88rem;color:#53697a}
</style>""")
try:
    study = read_study()
except (ValueError, OSError) as exc:
    st.error(f"Could not validate the saved study. {exc}")
    st.stop()

st.html('<div class="kicker">EQUITY RESEARCH &nbsp; / &nbsp; INDIA &nbsp; · &nbsp; FIVE NSE STOCKS</div>')
st.title("DDPG portfolio study")
st.write("One action after training set the coefficients for the entire test. "
         "Infosys represented **99.84%** of starting value.")

performance, weights, evidence = st.tabs(["Performance", "Concentration", "Run details"])
with performance:
    left, right = st.columns([3, 2])
    window = left.radio("Return window", ["Full test", "2024", "2025", "2026"],
                        horizontal=True, help="Partial calendar years at both ends.")
    view = right.radio("Chart", ["Growth", "Drawdown"], horizontal=True)
    levels = study.growth
    if window != "Full test":
        selected = levels[levels.index.year == int(window)]
        # A year's first return starts at the preceding close.
        start = max(0, levels.index.get_loc(selected.index[0]) - 1)
        levels = levels.loc[levels.index[start]:selected.index[-1]]
    levels = levels / levels.iloc[0]
    table = metrics(levels)
    gap = table.iloc[0, 0] - table.iloc[1, 0]
    tiles = [
        ("DDPG return", f"{table.iloc[0, 0]:+.2f}%", "#00786d"),
        ("NIFTY 50 return", f"{table.iloc[1, 0]:+.2f}%", "#1b4267"),
        ("Equal-weight return", f"{table.iloc[2, 0]:+.2f}%", "#a55517"),
        ("DDPG minus NIFTY 50", f"{gap:+.2f} pp", "#243c50"),
    ]
    for col, (label, value, color) in zip(st.columns(4), tiles):
        col.html(f'<div class="stat" style="border-color:{color}"><span>{label}</span>'
                 f'<b style="color:{color}">{value}</b></div>')
    st.caption(f"{levels.index[0]:%d %b %Y} – {levels.index[-1]:%d %b %Y}  ·  "
               f"{len(levels)-1} returns  ·  Each window starts at 100 and resets its peak.")
    values = levels * 100 if view == "Growth" else drawdowns(levels) * 100
    title = "Value of 100" if view == "Growth" else "Below peak (%)"
    data = values.reset_index().melt("Date", var_name="Series", value_name="Value")
    line = alt.Chart(data).mark_line(strokeWidth=2.4).encode(
        x=alt.X("Date:T", title=None, axis=alt.Axis(format="%b %y", tickCount=7)),
        y=alt.Y("Value:Q", title=title, scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", scale=alt.Scale(
            domain=SERIES, range=["#00786d", "#1b4267", "#b35b15"]),
            legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("Series:N", sort=SERIES, legend=None),
        tooltip=[alt.Tooltip("Date:T", format="%d %b %Y"), "Series:N",
                 alt.Tooltip("Value:Q", title=title, format=".2f")],
    )
    st.altair_chart(line.properties(height=310), theme=None, width="stretch")
    peak, valley, recovered = worst_drawdown(levels["DDPG"])
    recovery = f"recovered on {recovered:%d %b %Y}" if recovered is not None else "unrecovered at window end"
    st.markdown(f"**DDPG drawdown {table.iloc[0, 3]:.2f}%** from {peak:%d %b %Y} "
                f"to {valley:%d %b %Y}, {recovery}.")
    st.dataframe(table.style.format(precision=3), width="stretch")
    st.caption("252 sessions per year · zero risk-free rate · pp = percentage points. "
               "The 2024 and 2026 windows cover partial years.")
    with st.expander("Compare calendar periods"):
        st.dataframe(period_returns(study.growth).style.format("{:+.2f}%"), width="stretch")
        st.write("The portfolio led through December 2024. It then lost 11.49% in 2025 "
                 "and 19.50% from the 2025 year-end through 27 February 2026.")
    st.download_button("Download this comparison", table.to_csv(),
                       file_name=f"performance-{window.replace(' ', '-')}.csv", mime="text/csv")

with weights:
    st.subheader("Five inputs, one dominant holding")
    st.write("The starting value of each position depends on its raw action and its first "
             "adjusted close. Equal weight gives each company 20% of capital on day one.")
    capital = study.allocation["Starting value share (%)"]
    frame = pd.DataFrame({"DDPG": capital, "Equal weight": 100 / len(capital)})
    long = frame.reset_index().melt("Ticker", var_name="Portfolio", value_name="Share")
    bar = alt.Chart(long).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Share:Q", title="Share of starting value (%)", scale=alt.Scale(domain=[0, 100])),
        y=alt.Y("Ticker:N", title=None, sort=capital.sort_values(ascending=False).index.tolist()),
        yOffset="Portfolio:N",
        color=alt.Color("Portfolio:N", scale=alt.Scale(range=["#00786d", "#b35b15"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Ticker:N", "Portfolio:N", alt.Tooltip("Share:Q", format=".6f")],
    )
    st.altair_chart(bar.properties(height=270), theme=None, width="stretch")
    st.dataframe(study.allocation.style.format(precision=8), width="stretch")
    st.caption("Normalized action shares describe the model output. Value shares include prices.")
    st.markdown(f"**Effective number of holdings**  {1 / (capital / 100).pow(2).sum():.3f} "
                "out of 5. This is the reciprocal of the sum of squared starting value fractions.")
    st.download_button("Download allocation", (RESULTS / "allocation.csv").read_bytes(),
                       file_name="allocation.csv", mime="text/csv")

with evidence:
    st.subheader("How the run works")
    st.markdown("""
1. Fit a min–max scaler to **4,063** common training closes, from 17 September 2007 to 11 March 2024.
2. Train DDPG for **5,000** steps. The environment multiplies simulated wealth by the weighted scaled price level. This can shrink the reward toward zero.
3. Reset to the first training row and predict once. Use the raw action as constant coefficients on test closing prices.
4. Match **487** closes with the NIFTY 50. Compare the resulting **486** returns with both benchmarks.
""")
    st.info("This tests one fixed portfolio. A test of repeated policy decisions would need "
            "new observations and actions during the test window.")
    st.download_button("Download the research brief", (ROOT / "reports/DDPG-Study.pdf").read_bytes(),
                       file_name="DDPG-Study.pdf", mime="application/pdf")
    with st.expander("Training statistics"):
        st.caption("Annualized open-to-close changes. These exclude overnight moves.")
        st.dataframe(study.training.style.format(precision=2), width="stretch")
    with st.expander("Configuration and package versions"):
        st.json(study.config)
    with st.expander("QuantStats details"):
        st.code((RESULTS / "quantstats/metrics.txt").read_text(), language="text")

st.divider()
st.caption("Historical research · One selection of stocks, one seed and one split · No trading costs modeled")
