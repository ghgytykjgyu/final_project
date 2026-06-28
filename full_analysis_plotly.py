"""
full_analysis_plotly.py
------------------------
Generates a complete, interactive EDA report on the railway dataset using Plotly,
saved as a single standalone HTML file you can open in any browser (no server needed).

Usage:
    python full_analysis_plotly.py "path\\to\\your.csv"
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

DATA_PATH = sys.argv[1] if len(sys.argv) > 1 else "railway.csv"
OUT_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "railway_full_analysis.html")

# ---------------------------------------------------------------------------
# Load & prepare
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
df["Date of Journey"] = pd.to_datetime(df["Date of Journey"])
df["Date of Purchase"] = pd.to_datetime(df["Date of Purchase"])
df["Railcard"] = df["Railcard"].fillna("None")
df["Reason for Delay"] = df["Reason for Delay"].fillna("N/A")
df["Departure Hour"] = pd.to_datetime(df["Departure Time"], format="%H:%M:%S").dt.hour
df["DOW"] = df["Date of Journey"].dt.day_name()
df["Days to Travel"] = (df["Date of Journey"] - df["Date of Purchase"]).dt.days
df["Route"] = df["Departure Station"] + " → " + df["Arrival Destination"]

dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

sections_html = []


def add_fig(fig, title=None):
    if title:
        sections_html.append(f"<h2>{title}</h2>")
    sections_html.append(fig.to_html(full_html=False, include_plotlyjs=False))


# ---------------------------------------------------------------------------
# 1. Overview KPIs
# ---------------------------------------------------------------------------
total_revenue = df["Price"].sum()
total_trips = len(df)
avg_price = df["Price"].mean()
delay_rate = (df["Journey Status"] == "Delayed").mean()
cancel_rate = (df["Journey Status"] == "Cancelled").mean()
refund_rate = (df["Refund Request"] == "Yes").mean()

kpi_html = f"""
<h2>Overview</h2>
<div class="kpi-grid">
  <div class="kpi"><div class="kpi-val">£{total_revenue:,.0f}</div><div class="kpi-label">Total Revenue</div></div>
  <div class="kpi"><div class="kpi-val">{total_trips:,}</div><div class="kpi-label">Total Tickets</div></div>
  <div class="kpi"><div class="kpi-val">£{avg_price:,.2f}</div><div class="kpi-label">Avg Ticket Price</div></div>
  <div class="kpi"><div class="kpi-val">{delay_rate*100:.1f}%</div><div class="kpi-label">Delay Rate</div></div>
  <div class="kpi"><div class="kpi-val">{cancel_rate*100:.1f}%</div><div class="kpi-label">Cancellation Rate</div></div>
  <div class="kpi"><div class="kpi-val">{refund_rate*100:.1f}%</div><div class="kpi-label">Refund Request Rate</div></div>
</div>
"""

# ---------------------------------------------------------------------------
# 2. Revenue & volume over time
# ---------------------------------------------------------------------------
daily = df.groupby("Date of Journey").agg(revenue=("Price", "sum"), tickets=("Transaction ID", "count")).reset_index()
fig = make_subplots(specs=[[{"secondary_y": True}]])
fig.add_trace(go.Scatter(x=daily["Date of Journey"], y=daily["revenue"], name="Revenue (£)", line=dict(color="#2563eb")))
fig.add_trace(go.Scatter(x=daily["Date of Journey"], y=daily["tickets"], name="Tickets", line=dict(color="#f97316")), secondary_y=True)
fig.update_layout(title="Daily Revenue & Ticket Volume", hovermode="x unified", template="plotly_white")
fig.update_yaxes(title_text="Revenue (£)", secondary_y=False)
fig.update_yaxes(title_text="Tickets", secondary_y=True)
add_fig(fig, "Revenue & Volume Over Time")

# 7-day moving average
daily["revenue_ma7"] = daily["revenue"].rolling(7).mean()
fig2 = px.line(daily, x="Date of Journey", y=["revenue", "revenue_ma7"], template="plotly_white",
               title="Daily Revenue with 7-Day Moving Average",
               labels={"value": "Revenue (£)", "variable": ""})
add_fig(fig2)

# ---------------------------------------------------------------------------
# 3. Day-of-week & hour patterns
# ---------------------------------------------------------------------------
dow_stats = df.groupby("DOW").agg(revenue=("Price", "sum"), tickets=("Transaction ID", "count")).reindex(dow_order).reset_index()
fig = px.bar(dow_stats, x="DOW", y="revenue", template="plotly_white", title="Total Revenue by Day of Week",
             color="revenue", color_continuous_scale="Blues")
add_fig(fig, "Time Patterns")

hour_stats = df.groupby("Departure Hour").agg(tickets=("Transaction ID", "count")).reset_index()
fig = px.bar(hour_stats, x="Departure Hour", y="tickets", template="plotly_white", title="Tickets by Departure Hour")
add_fig(fig)

# ---------------------------------------------------------------------------
# 4. Journey status & delay analysis
# ---------------------------------------------------------------------------
status_counts = df["Journey Status"].value_counts().reset_index()
status_counts.columns = ["Status", "Count"]
fig = px.pie(status_counts, names="Status", values="Count", title="Journey Status Breakdown",
             color="Status", color_discrete_map={"On Time": "#22c55e", "Delayed": "#f59e0b", "Cancelled": "#ef4444"},
             hole=0.4)
add_fig(fig, "Delays & Cancellations")

reason_counts = df[df["Reason for Delay"] != "N/A"]["Reason for Delay"].value_counts().reset_index()
reason_counts.columns = ["Reason", "Count"]
fig = px.bar(reason_counts, x="Reason", y="Count", template="plotly_white", title="Delay Reasons",
             color="Count", color_continuous_scale="Oranges")
add_fig(fig)

dow_status = df.groupby(["DOW", "Journey Status"]).size().reset_index(name="Count")
fig = px.bar(dow_status, x="DOW", y="Count", color="Journey Status", barmode="stack",
             category_orders={"DOW": dow_order}, template="plotly_white",
             title="Journey Status by Day of Week",
             color_discrete_map={"On Time": "#22c55e", "Delayed": "#f59e0b", "Cancelled": "#ef4444"})
add_fig(fig)

# ---------------------------------------------------------------------------
# 5. Routes & stations
# ---------------------------------------------------------------------------
route_stats = df.groupby("Route").agg(
    trips=("Transaction ID", "count"),
    avg_price=("Price", "mean"),
    revenue=("Price", "sum"),
    delay_rate=("Journey Status", lambda s: (s == "Delayed").mean()),
    cancel_rate=("Journey Status", lambda s: (s == "Cancelled").mean()),
).reset_index().sort_values("trips", ascending=False)

fig = px.bar(route_stats.head(15), x="Route", y="trips", color="delay_rate", template="plotly_white",
             color_continuous_scale="Reds", title="Top 15 Routes by Trips (colored by delay rate)")
fig.update_layout(xaxis_tickangle=-45)
add_fig(fig, "Routes & Stations")

fig = px.scatter(route_stats, x="avg_price", y="delay_rate", size="trips", color="cancel_rate",
                  hover_name="Route", template="plotly_white", color_continuous_scale="Reds",
                  title="Route Risk Map: Avg Price vs Delay Rate (bubble size = trips)",
                  labels={"avg_price": "Avg Price (£)", "delay_rate": "Delay Rate"})
add_fig(fig)

dep_stats = df.groupby("Departure Station").agg(trips=("Transaction ID", "count"), revenue=("Price", "sum")).reset_index().sort_values("trips", ascending=False)
fig = px.bar(dep_stats, x="Departure Station", y="trips", template="plotly_white", title="Trips by Departure Station",
             color="revenue", color_continuous_scale="Blues")
fig.update_layout(xaxis_tickangle=-45)
add_fig(fig)

# ---------------------------------------------------------------------------
# 6. Pricing analysis
# ---------------------------------------------------------------------------
fig = px.histogram(df, x="Price", nbins=50, template="plotly_white", title="Ticket Price Distribution",
                    color_discrete_sequence=["#2563eb"])
add_fig(fig, "Pricing")

fig = px.box(df, x="Ticket Class", y="Price", template="plotly_white", title="Price by Ticket Class", color="Ticket Class")
add_fig(fig)

fig = px.box(df, x="Ticket Type", y="Price", template="plotly_white", title="Price by Ticket Type", color="Ticket Type")
add_fig(fig)

class_type = df.groupby(["Ticket Class", "Ticket Type"]).size().reset_index(name="Count")
fig = px.sunburst(class_type, path=["Ticket Class", "Ticket Type"], values="Count", template="plotly_white",
                   title="Ticket Class → Type Breakdown")
add_fig(fig)

# ---------------------------------------------------------------------------
# 7. Customer behavior
# ---------------------------------------------------------------------------
fig = px.histogram(df, x="Days to Travel", nbins=40, template="plotly_white",
                    title="Booking Lead Time (Days Between Purchase and Journey)",
                    color_discrete_sequence=["#16a34a"])
add_fig(fig, "Customer Behavior")

purchase_type_counts = df["Purchase Type"].value_counts().reset_index()
purchase_type_counts.columns = ["Purchase Type", "Count"]
fig = px.pie(purchase_type_counts, names="Purchase Type", values="Count", hole=0.4, template="plotly_white",
             title="Purchase Channel")
add_fig(fig)

payment_counts = df["Payment Method"].value_counts().reset_index()
payment_counts.columns = ["Payment Method", "Count"]
fig = px.bar(payment_counts, x="Payment Method", y="Count", template="plotly_white", title="Payment Method Usage",
             color="Count", color_continuous_scale="Purples")
add_fig(fig)

railcard_counts = df["Railcard"].value_counts().reset_index()
railcard_counts.columns = ["Railcard", "Count"]
fig = px.bar(railcard_counts, x="Railcard", y="Count", template="plotly_white", title="Railcard Usage",
             color="Count", color_continuous_scale="Teal")
add_fig(fig)

refund_by_status = df.groupby(["Journey Status", "Refund Request"]).size().reset_index(name="Count")
fig = px.bar(refund_by_status, x="Journey Status", y="Count", color="Refund Request", barmode="group",
             template="plotly_white", title="Refund Requests by Journey Status")
add_fig(fig)

# ---------------------------------------------------------------------------
# 8. Correlation-ish view: price vs delay rate vs railcard
# ---------------------------------------------------------------------------
rc_status = df.groupby(["Railcard", "Journey Status"]).size().reset_index(name="Count")
rc_total = df.groupby("Railcard").size().reset_index(name="Total")
rc_status = rc_status.merge(rc_total, on="Railcard")
rc_status["Rate"] = rc_status["Count"] / rc_status["Total"]
fig = px.bar(rc_status, x="Railcard", y="Rate", color="Journey Status", barmode="stack", template="plotly_white",
             title="Journey Status Rate by Railcard Type",
             color_discrete_map={"On Time": "#22c55e", "Delayed": "#f59e0b", "Cancelled": "#ef4444"})
add_fig(fig, "Cross-Cutting Views")

# ---------------------------------------------------------------------------
# Assemble HTML report
# ---------------------------------------------------------------------------
html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Railway Data — Full Analysis</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }}
  .container {{ max-width: 1100px; margin: 0 auto; padding: 32px 20px 80px; }}
  h1 {{ font-size: 32px; margin-bottom: 4px; }}
  .subtitle {{ color: #94a3b8; margin-bottom: 32px; }}
  h2 {{ margin-top: 56px; border-bottom: 2px solid #1e293b; padding-bottom: 8px; color: #f1f5f9; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin: 20px 0 40px; }}
  .kpi {{ background: #1e293b; border-radius: 12px; padding: 20px; text-align: center; }}
  .kpi-val {{ font-size: 26px; font-weight: 700; color: #38bdf8; }}
  .kpi-label {{ color: #94a3b8; margin-top: 4px; font-size: 13px; }}
  @media (max-width: 700px) {{ .kpi-grid {{ grid-template-columns: repeat(2, 1fr); }} }}
</style>
</head>
<body>
<div class="container">
  <h1>🚆 Railway Data — Full Analysis</h1>
  <div class="subtitle">Generated from {os.path.basename(DATA_PATH)} · {total_trips:,} transactions · {df['Date of Journey'].min().date()} to {df['Date of Journey'].max().date()}</div>
  {kpi_html}
  {''.join(sections_html)}
</div>
</body>
</html>
"""

with open(OUT_HTML, "w", encoding="utf-8") as f:
    f.write(html)

print(f"Report saved to: {OUT_HTML}")
print(f"Open it by double-clicking the file, or in a browser.")
