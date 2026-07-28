"""
finance_dashboard.py — Personal Finance Dashboard
Run: streamlit run finance_dashboard.py
"""

# ════════════════════════════════════════════════════════════════════════════
# IMPORTS
# ════════════════════════════════════════════════════════════════════════════

import re
import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")  # suppress ARIMA convergence noise


# ════════════════════════════════════════════════════════════════════════════
# SECTION 1 — INGESTION & CATEGORIZATION
# ════════════════════════════════════════════════════════════════════════════

_COL_MAP = {
    "Posting Date":           "posting_date",
    "Transaction Date":       "transaction_date",
    "Date":                   "transaction_date",
    "Amount":                 "amount",
    "Credit Debit Indicator": "direction",
    "type":                   "txn_type",
    "Type":                   "txn_type",
    "Description":            "description",
    "Category":               "nfcu_category",
}

# NFCU category → (display category, 50/30/20 bucket)
CATEGORY_MAP: dict[str, tuple[str, str]] = {
    # NEEDS
    "Mortgages":                ("Housing",          "Needs"),
    "Rent":                     ("Housing",          "Needs"),
    "Utilities":                ("Utilities",        "Needs"),
    "Gasoline/Fuel":            ("Transportation",   "Needs"),
    "Healthcare/Medical":       ("Healthcare",       "Needs"),
    "Insurance":                ("Insurance",        "Needs"),
    "Groceries":                ("Groceries",        "Needs"),
    "Education":                ("Education",        "Needs"),
    "Child/Dependent Expenses": ("Childcare",        "Needs"),
    "Postage and Shipping":     ("Other Needs",      "Needs"),
    "Online Services":          ("Other Needs",      "Needs"),
    "Telephone Services":       ("Phone/Internet",   "Needs"),
    "Cable/Satellite Services": ("Phone/Internet",   "Needs"),
    "Automotive Expenses":      ("Transportation",   "Needs"),
    "Taxes":                    ("Taxes",            "Needs"),
    "Other Bills":              ("Utilities",        "Needs"),
    "Personal & Family":        ("Childcare",        "Needs"),
    # WANTS
    "Restaurants/Dining":       ("Dining Out",       "Wants"),
    "Entertainment":            ("Entertainment",    "Wants"),
    "Dues and Subscriptions":   ("Subscriptions",    "Wants"),
    "General Merchandise":      ("Shopping",         "Wants"),
    "Clothing/Shoes":           ("Clothing",         "Wants"),
    "Pets/Pet Care":            ("Pets",             "Wants"),
    "Personal Care":            ("Personal Care",    "Wants"),
    "Home Improvement":         ("Home Improvement", "Wants"),
    "Electronics":              ("Shopping",         "Wants"),
    "Travel":                   ("Travel",           "Wants"),
    "Hobbies":                  ("Hobbies",          "Wants"),
    "Gifts":                    ("Gifts",            "Wants"),
    "Charitable Giving":        ("Charitable",       "Wants"),
    "Educational Expenses":     ("Subscriptions",    "Wants"),
    "Other Expenses":           ("Other",            "Wants"),
    "Service Charges/Fees":     ("Fees",             "Wants"),
    "Printing":                 ("Other",            "Wants"),
    "ATM/Cash Withdrawals":     ("Cash",             "Wants"),
    # SAVINGS / DEBT
    "Loans":                    ("Loan Payments",    "Savings"),
    "Credit Card Payments":     ("Credit Card Pay",  "Savings"),
    "Securities Trades":        ("Investments",      "Savings"),
    "Savings":                  ("Savings",          "Savings"),
    # INCOME
    "Paychecks/Salary":         ("Salary",           "Income"),
    "Investment Income":        ("Investment Income","Income"),
    "Deposits":                 ("Other Income",     "Income"),
    "Interest":                 ("Investment Income","Income"),
    "Refunds/Adjustments":      ("Refund",           "Income"),
    # TRANSFERS (excluded from expense analysis by default)
    "Transfers":                ("Transfer",         "Transfer"),
    "Checks":                   ("Transfer",         "Transfer"),
}

# Keyword fallback for legacy rows with empty NFCU Category
_KEYWORD_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"mortgage|pennymac",                                    re.I), "Mortgages"),
    (re.compile(r"rent|apartment",                                        re.I), "Rent"),
    (re.compile(r"electric|gas co|water|utility",                        re.I), "Utilities"),
    (re.compile(r"shell|exxon|bp|chevron|sunoco|sheetz.gas|wawa.gas|fuel|gasolin", re.I), "Gasoline/Fuel"),
    (re.compile(r"cvs|walgreen|pharmacy|urgent.care|doctor|dental|medical|health", re.I), "Healthcare/Medical"),
    (re.compile(r"wegmans|trader.joe|giant|safeway|costco|bj.s|whole.food|kroger|aldi|harris.teeter|grocery|food.lion|publix", re.I), "Groceries"),
    (re.compile(r"chick.fil|mcdonald|taco.bell|chipotle|dunkin|starbuck|restaurant|dining|pizza|sushi|cafe|bistro|grill|bbq|burger|wingstop|panera|subway|outback|applebee|denny|ihop|waffle|fuddruckers|tropical.smoothie|smoothie.king|krispy|donut|bakery", re.I), "Restaurants/Dining"),
    (re.compile(r"netflix|hulu|spotify|disney|hbo|paramount|apple.tv|amazon.prime.video|peacock|theater|cinema|concert|winery", re.I), "Entertainment"),
    (re.compile(r"amazon(?!.prime.video)|target|walmart|wal.mart|best.buy|ebay|etsy", re.I), "General Merchandise"),
    (re.compile(r"clothing|shoes|apparel|zara|h&m|gap|old.navy", re.I), "Clothing/Shoes"),
    (re.compile(r"petco|petsmart|chewy|animal", re.I), "Pets/Pet Care"),
    (re.compile(r"lowes|home.depot|at.home|home improvement|hardware|bed bath", re.I), "Home Improvement"),
    (re.compile(r"salary|paycheck|direct.dep|payroll", re.I), "Paychecks/Salary"),
    (re.compile(r"venmo|zelle|paypal|transfer|credit.card|savings|loan|ira|529", re.I), "Transfers"),
    (re.compile(r"dividend|interest",                                    re.I), "Investment Income"),
    (re.compile(r"acorns|invest|fidelity|vanguard|schwab|robinhood",    re.I), "Transfers"),
    (re.compile(r"clickpay|hoa|condo",                                  re.I), "Online Services"),
    (re.compile(r"school|tuition|daycare|childcare",                    re.I), "Education"),
    (re.compile(r"usps|fedex|ups|shipping|postage",                     re.I), "Postage and Shipping"),
    (re.compile(r"apple(?!.tv)",                                        re.I), "Electronics"),
    (re.compile(r"verizon|comcast|xfinity|att.com|t-mobile",           re.I), "Telephone Services"),
    (re.compile(r"county.tax|irs|state.tax|gov",                        re.I), "Taxes"),
    (re.compile(r"personal.care|salon|spa|barber|nail|unwind",         re.I), "Personal Care"),
    (re.compile(r"atm.withdrawal|atm fee",                              re.I), "ATM/Cash Withdrawals"),
    (re.compile(r"car.wash|advance.auto|autozone|jiffy|firestone|carmax", re.I), "Automotive Expenses"),
]


def _clean_description(raw: str) -> str:
    """Strip legacy NFCU POS noise from raw description strings."""
    s = re.sub(r"^(pos\s+debit[-\s]+\d+\s+\d+\s+|debit[-\s]*dc\s+\d+\s+)", "", raw, flags=re.I)
    s = re.sub(r"\s+\d{3}-\d{3}-\d{4}\s+\w{2}$", "", s)
    s = re.sub(r"\s+[A-Z]{2}\s+US$", "", s)
    s = re.sub(r"\s+[A-Z]{2}$", "", s)
    return s.strip().title()


def _infer_category(description: str, txn_type: str) -> str:
    """Keyword-match fallback when NFCU category field is absent."""
    for pattern, cat in _KEYWORD_RULES:
        if pattern.search(description):
            return cat
    if txn_type == "ACH Credit":
        return "Paychecks/Salary"
    if txn_type == "Transfer":
        return "Transfers"
    return "Uncategorized"


def load_csv(source) -> pd.DataFrame:
    """
    Parse a bank transaction CSV export (path or file-like object).

    Understands Navy Federal's modern (2024+) and legacy (2023-) export formats
    natively, and falls back to a generic Date/Description/Amount[/Category]
    layout (the shape most banks export) for everything else. Signed amounts
    (negative = debit) are used to infer credit/debit when no explicit
    indicator column is present.
    """
    df = pd.read_csv(source, encoding="utf-8-sig")
    df = df.rename(columns={k: v for k, v in _COL_MAP.items() if k in df.columns})

    df["transaction_date"] = pd.to_datetime(df.get("transaction_date", pd.NaT), format="mixed", errors="coerce")
    df["posting_date"]     = pd.to_datetime(df.get("posting_date",     pd.NaT), format="mixed", errors="coerce")
    df["date"]  = df["transaction_date"].fillna(df["posting_date"])
    df["month"] = df["date"].dt.to_period("M")
    df["year"]  = df["date"].dt.year

    df["description"] = df.get("description", pd.Series(dtype=str)).fillna("").astype(str).apply(_clean_description)

    raw_amount = pd.to_numeric(df["amount"], errors="coerce").fillna(0)
    if "direction" not in df.columns:
        df["direction"] = np.where(raw_amount < 0, "Debit", "Credit")
    df["amount"] = raw_amount.abs()

    if "nfcu_category" not in df.columns:
        df["nfcu_category"] = ""
    missing = df["nfcu_category"].isna() | (df["nfcu_category"].str.strip() == "")
    df.loc[missing, "nfcu_category"] = df.loc[missing].apply(
        lambda r: _infer_category(r["description"], r.get("txn_type", "")), axis=1
    )

    df["category"] = df["nfcu_category"].map(lambda c: CATEGORY_MAP.get(c, ("Uncategorized", "Wants"))[0])
    df["bucket"]   = df["nfcu_category"].map(lambda c: CATEGORY_MAP.get(c, ("Uncategorized", "Wants"))[1])

    df["record_type"] = "expense"
    direction = df.get("direction", pd.Series(dtype=str))
    df.loc[direction == "Credit", "record_type"] = "income"
    df.loc[df["bucket"] == "Transfer", "record_type"] = "transfer"

    return df.dropna(subset=["date"]).sort_values("date", ascending=False).reset_index(drop=True)


def merge_uploads(existing: pd.DataFrame | None, new_df: pd.DataFrame) -> pd.DataFrame:
    """Merge new CSV into master dataset; dedup on (date, amount, description)."""
    if existing is None or existing.empty:
        return new_df
    combined = pd.concat([existing, new_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["date", "amount", "description"], keep="last")
    return combined.sort_values("date", ascending=False).reset_index(drop=True)


# ════════════════════════════════════════════════════════════════════════════
# SECTION 2 — ANALYTICS
# ════════════════════════════════════════════════════════════════════════════

FORECAST_MIN_MONTHS = 4


def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per month: income, expenses, needs, wants, savings_contrib, savings_rate."""
    exp  = df[df["record_type"] == "expense"]
    inc  = df[(df["record_type"] == "income") & (df["bucket"] == "Income")]

    m_exp  = exp.groupby("month")["amount"].sum().rename("expenses")
    m_inc  = inc.groupby("month")["amount"].sum().rename("income")
    needs  = exp[exp["bucket"] == "Needs"].groupby("month")["amount"].sum().rename("needs")
    wants  = exp[exp["bucket"] == "Wants"].groupby("month")["amount"].sum().rename("wants")

    s = pd.concat([m_inc, m_exp, needs, wants], axis=1).fillna(0)
    s["net_savings"]     = s["income"] - s["expenses"]
    s["savings_rate"]    = (s["net_savings"] / s["income"].replace(0, np.nan)).fillna(0)
    s["savings_contrib"] = s["net_savings"].clip(lower=0)
    return s.reset_index().sort_values("month")


def category_monthly(df: pd.DataFrame) -> pd.DataFrame:
    """Expense totals grouped by (month, category)."""
    return (
        df[df["record_type"] == "expense"]
        .groupby(["month", "category"])["amount"].sum()
        .reset_index()
        .sort_values(["month", "amount"], ascending=[True, False])
    )


def top_merchants(df: pd.DataFrame, month: str | None = None, n: int = 15) -> pd.DataFrame:
    """Top N merchants by spend, optionally filtered to one month."""
    exp = df[df["record_type"] == "expense"].copy()
    if month:
        exp = exp[exp["month"].astype(str) == month]
    return (
        exp.groupby("description")["amount"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "total", "count": "transactions"})
        .sort_values("total", ascending=False)
        .head(n)
        .reset_index()
    )


def generate_insights(df: pd.DataFrame, summary: pd.DataFrame) -> list[dict]:
    """Rules-based budget coaching against the most recent month in summary."""
    insights = []
    if summary.empty or len(summary) < 2:
        return insights

    latest = summary.iloc[-1]
    prior  = summary.iloc[-2]
    income = latest["income"]
    if income == 0:
        return insights

    def pct(v): return v / income * 100

    needs_pct   = pct(latest["needs"])
    wants_pct   = pct(latest["wants"])
    savings_pct = pct(latest["savings_contrib"])

    if needs_pct > 55:
        insights.append({"level": "warning",
            "title": f"Needs at {needs_pct:.0f}% of income (target ≤50%)",
            "detail": "Essential spending is above the 50% guideline. Review housing, groceries, and transportation for cuts."})
    elif needs_pct <= 50:
        insights.append({"level": "success",
            "title": f"Needs at {needs_pct:.0f}% — within target",
            "detail": "Essential spending is well-controlled this month."})

    if wants_pct > 35:
        insights.append({"level": "warning",
            "title": f"Discretionary at {wants_pct:.0f}% of income (target ≤30%)",
            "detail": "Dining, entertainment, and shopping are running high. A 30-day spending freeze on non-essentials can reset the baseline."})

    if savings_pct < 10:
        insights.append({"level": "warning",
            "title": f"Savings rate at {savings_pct:.0f}% (target ≥20%)",
            "detail": "Low retention this month. Auto-routing even $100 more to savings before discretionary spending compounds significantly over time."})
    elif savings_pct >= 20:
        insights.append({"level": "success",
            "title": f"Savings rate at {savings_pct:.0f}% — on track",
            "detail": "Hitting the 20% savings benchmark this month."})

    if prior["expenses"] > 0:
        chg_pct = (latest["expenses"] - prior["expenses"]) / prior["expenses"] * 100
        chg_abs = latest["expenses"] - prior["expenses"]
        if chg_pct > 15:
            insights.append({"level": "warning",
                "title": f"Expenses up {chg_pct:.0f}% vs. prior month (+${chg_abs:,.0f})",
                "detail": "Significant month-over-month increase. Check the category breakdown to isolate the driver."})
        elif chg_pct < -10:
            insights.append({"level": "success",
                "title": f"Expenses down {abs(chg_pct):.0f}% vs. prior month (-${abs(chg_abs):,.0f})",
                "detail": "Meaningful spending decrease this month."})

    period_df = df[df["month"] == latest["month"]]
    dining    = period_df[(period_df["record_type"] == "expense") & (period_df["category"] == "Dining Out")]["amount"].sum()
    groceries = period_df[(period_df["record_type"] == "expense") & (period_df["category"] == "Groceries")]["amount"].sum()

    if dining / income > 0.10:
        insights.append({"level": "warning",
            "title": f"Dining out is ${dining:,.0f} ({dining/income*100:.0f}% of income)",
            "detail": "Restaurants and delivery are a top discretionary expense. Cooking at home 2–3 more days/week can recover $100–$200/month."})

    if groceries > 0 and dining > groceries:
        insights.append({"level": "info",
            "title": "Dining out exceeds grocery spending",
            "detail": f"${dining:,.0f} dining vs. ${groceries:,.0f} groceries — one of the most common household budget drains."})

    if latest["net_savings"] > 0:
        insights.append({"level": "info",
            "title": f"Net positive: ${latest['net_savings']:,.0f} retained this month",
            "detail": "Income exceeded expenses. Consider auto-routing the surplus to savings before it erodes."})

    return insights


def _fit_arima(series: pd.Series, steps: int) -> pd.Series | None:
    """ARIMA(1,1,0) on a monthly series; returns None if data is insufficient."""
    series = series.dropna()
    if len(series) < FORECAST_MIN_MONTHS or series.sum() == 0:
        return None
    try:
        result = ARIMA(series.values, order=(1, 1, 0)).fit()
        fc     = result.forecast(steps=steps)
        future = pd.period_range(start=series.index[-1] + 1, periods=steps, freq="M")
        return pd.Series(np.clip(fc, 0, None), index=future)
    except Exception:
        return None


def forecast_expenses(df: pd.DataFrame, steps: int = 3) -> dict[str, pd.Series]:
    """Forecast total expenses, Needs, Wants, and Income for `steps` months ahead."""
    exp     = df[df["record_type"] == "expense"]
    results = {}

    fc = _fit_arima(exp.groupby("month")["amount"].sum().sort_index(), steps)
    if fc is not None:
        results["Total Expenses"] = fc

    for bucket in ("Needs", "Wants"):
        fc = _fit_arima(
            exp[exp["bucket"] == bucket].groupby("month")["amount"].sum().sort_index(), steps
        )
        if fc is not None:
            results[bucket] = fc

    fc = _fit_arima(
        df[(df["record_type"] == "income") & (df["bucket"] == "Income")]
        .groupby("month")["amount"].sum().sort_index(), steps
    )
    if fc is not None:
        results["Income"] = fc

    return results


# ════════════════════════════════════════════════════════════════════════════
# SECTION 3 — CHARTS
# ════════════════════════════════════════════════════════════════════════════

P = {
    "bg": "#0F1117", "card": "#1A1D27", "border": "#2A2D3A",
    "text": "#E8EAF0", "muted": "#8B90A0",
    "teal": "#2DD4BF", "coral": "#FF6B6B", "amber": "#FBBF24",
    "purple": "#A78BFA", "green": "#34D399", "blue": "#60A5FA",
}
CAT_COLORS = [
    "#2DD4BF","#FF6B6B","#FBBF24","#A78BFA","#34D399",
    "#60A5FA","#F97316","#EC4899","#84CC16","#06B6D4",
    "#FB923C","#8B5CF6","#10B981","#F59E0B","#6366F1",
]
_BASE_LAYOUT = dict(
    paper_bgcolor=P["bg"], plot_bgcolor=P["card"],
    font=dict(family="Inter, system-ui, sans-serif", color=P["text"], size=13),
    margin=dict(l=16, r=16, t=44, b=16),
    hoverlabel=dict(bgcolor=P["card"], bordercolor=P["border"], font_size=13),
    xaxis=dict(gridcolor=P["border"], zerolinecolor=P["border"]),
    yaxis=dict(gridcolor=P["border"], zerolinecolor=P["border"]),
)


def _fig(title: str = "") -> go.Figure:
    fig = go.Figure()
    fig.update_layout(**_BASE_LAYOUT,
                      title=dict(text=title, font_size=15, x=0, xanchor="left", pad=dict(l=4)))
    return fig


def chart_income_vs_expenses(summary: pd.DataFrame) -> go.Figure:
    months = summary["month"].astype(str)
    fig = _fig("Income vs. Expenses")
    fig.add_bar(x=months, y=summary["income"],   name="Income",   marker_color=P["blue"])
    fig.add_bar(x=months, y=summary["expenses"], name="Expenses", marker_color=P["coral"])
    fig.add_scatter(x=months, y=summary["net_savings"], name="Net Savings",
                    mode="lines+markers",
                    line=dict(color=P["green"], width=2, dash="dot"), marker_size=6)
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.14, x=0))
    return fig


def chart_category_donut(df: pd.DataFrame, month: str | None = None) -> go.Figure:
    exp = df[df["record_type"] == "expense"]
    if month:
        exp = exp[exp["month"].astype(str) == month]
    by_cat = exp.groupby("category")["amount"].sum().sort_values(ascending=False)
    period = month or "All Time"
    fig = _fig(f"Spending by Category — {period}")
    fig.add_trace(go.Pie(
        labels=by_cat.index, values=by_cat.values, hole=0.52,
        marker_colors=CAT_COLORS[:len(by_cat)], textinfo="label+percent",
        hovertemplate="<b>%{label}</b><br>$%{value:,.0f}<br>%{percent}<extra></extra>",
    ))
    fig.update_layout(showlegend=False, annotations=[dict(
        text=period, x=0.5, y=0.5, font_size=12, showarrow=False, font_color=P["muted"]
    )])
    return fig


def chart_bucket_gauge(summary: pd.DataFrame) -> go.Figure:
    if summary.empty:
        return _fig()
    latest = summary.iloc[-1]
    income = latest["income"] if latest["income"] > 0 else 1
    actuals = {
        "Needs":   latest["needs"]            / income * 100,
        "Wants":   latest["wants"]            / income * 100,
        "Savings": latest["savings_contrib"]  / income * 100,
    }
    targets = {"Needs": 50, "Wants": 30, "Savings": 20}
    colors  = {"Needs": P["teal"], "Wants": P["coral"], "Savings": P["green"]}
    fig = _fig("50/30/20 Budget Split — Latest Month")
    for i, (bucket, actual) in enumerate(actuals.items()):
        target = targets[bucket]
        over   = actual > target
        # Ghost bar shows the target ceiling
        fig.add_bar(x=[target], y=[bucket], orientation="h",
                    marker_color=P["border"], showlegend=False, hoverinfo="skip", width=0.4)
        # Actual bar turns coral when over-budget
        fig.add_bar(x=[actual], y=[bucket], orientation="h",
                    marker_color=colors[bucket] if not over else P["coral"],
                    showlegend=False, width=0.4,
                    hovertemplate=f"<b>{bucket}</b><br>Actual: {actual:.1f}%<br>Target: {target}%<extra></extra>")
        fig.add_shape(type="line", x0=target, x1=target, y0=i-0.3, y1=i+0.3,
                      line=dict(color=P["muted"], width=2, dash="dot"))
        fig.add_annotation(x=max(actual, target)+2, y=bucket,
                           text=f"{actual:.0f}% / {target}%",
                           showarrow=False, font_color=P["muted"], font_size=12)
    fig.update_layout(barmode="overlay",
                      xaxis=dict(range=[0, 110], title="% of Income", gridcolor=P["border"]),
                      height=230)
    return fig


def chart_category_trend(cat_monthly: pd.DataFrame, top_n: int = 8) -> go.Figure:
    pivot = cat_monthly.pivot_table(index="month", columns="category", values="amount", fill_value=0)
    pivot.index = pivot.index.astype(str)
    top_cats = pivot.sum().sort_values(ascending=False).head(top_n).index
    pivot = pivot[top_cats]
    fig = _fig(f"Monthly Spend Trend — Top {top_n} Categories")
    for i, cat in enumerate(top_cats):
        fig.add_scatter(x=pivot.index, y=pivot[cat], name=cat,
                        mode="lines+markers", stackgroup="one",
                        line=dict(width=1.5, color=CAT_COLORS[i % len(CAT_COLORS)]),
                        hovertemplate=f"<b>{cat}</b><br>$%{{y:,.0f}}<extra></extra>")
    fig.update_layout(legend=dict(orientation="h", y=-0.22, x=0, font_size=11))
    return fig


def chart_heatmap(cat_monthly: pd.DataFrame) -> go.Figure:
    pivot = cat_monthly.pivot_table(index="category", columns="month", values="amount", fill_value=0)
    pivot.columns = pivot.columns.astype(str)
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index]
    fig = _fig("Spending Heatmap — Category × Month")
    fig.add_trace(go.Heatmap(
        z=pivot.values, x=pivot.columns, y=pivot.index,
        colorscale=[[0, P["card"]], [0.5, "rgba(45,212,191,0.53)"], [1, P["teal"]]],
        hovertemplate="<b>%{y}</b><br>%{x}<br>$%{z:,.0f}<extra></extra>",
        showscale=True, colorbar=dict(tickfont=dict(color=P["muted"])),
    ))
    fig.update_layout(xaxis=dict(tickangle=-45), yaxis=dict(autorange="reversed"),
                      height=max(300, len(pivot)*28))
    return fig


def chart_savings_rate(summary: pd.DataFrame) -> go.Figure:
    months = summary["month"].astype(str)
    fig = _fig("Savings Rate Month-over-Month")
    fig.add_scatter(x=months, y=summary["savings_rate"]*100,
                    mode="lines+markers", name="Savings Rate %",
                    line=dict(color=P["green"], width=2.5), marker_size=7,
                    fill="tozeroy", fillcolor="rgba(52,211,153,0.13)",
                    hovertemplate="%{x}<br>%{y:.1f}%<extra></extra>")
    fig.add_hline(y=20, line_dash="dot", line_color=P["amber"],
                  annotation_text="20% target", annotation_position="top right",
                  annotation_font_color=P["amber"])
    lo = min(summary["savings_rate"].min()*100 - 5, -5)
    hi = max(summary["savings_rate"].max()*100 + 5, 30)
    fig.update_yaxes(ticksuffix="%", range=[lo, hi])
    return fig


def chart_forecast(summary: pd.DataFrame, forecasts: dict) -> go.Figure:
    fig = _fig("Expense & Income Forecast (ARIMA)")
    months_hist = summary["month"].astype(str).tolist()
    fig.add_scatter(x=months_hist, y=summary["expenses"], name="Actual Expenses",
                    mode="lines+markers", line=dict(color=P["coral"], width=2.5), marker_size=6)
    fig.add_scatter(x=months_hist, y=summary["income"],   name="Actual Income",
                    mode="lines+markers", line=dict(color=P["blue"],  width=2.5), marker_size=6)
    if "Total Expenses" in forecasts:
        fc = forecasts["Total Expenses"]
        fig.add_scatter(x=[str(p) for p in fc.index], y=fc.values,
                        name="Forecast Expenses", mode="lines+markers",
                        line=dict(color=P["purple"], width=2, dash="dash"),
                        marker=dict(size=7, symbol="diamond"))
    if "Income" in forecasts:
        fc = forecasts["Income"]
        fig.add_scatter(x=[str(p) for p in fc.index], y=fc.values,
                        name="Forecast Income", mode="lines+markers",
                        line=dict(color=P["teal"], width=2, dash="dash"),
                        marker=dict(size=7, symbol="diamond"))
    if forecasts:
        first = str(list(forecasts.values())[0].index[0])
        # add_vline fails on categorical string x-axes; use add_shape + add_annotation instead
        fig.add_shape(type="line", xref="x", yref="paper",
                      x0=first, x1=first, y0=0, y1=1,
                      line=dict(color=P["border"], width=1.5, dash="dot"))
        fig.add_annotation(x=first, yref="paper", y=1.02,
                           text="Forecast →", showarrow=False,
                           font=dict(color=P["muted"], size=11), xanchor="left")
    fig.update_layout(legend=dict(orientation="h", y=1.14, x=0))
    return fig


def chart_top_merchants(merchants_df: pd.DataFrame) -> go.Figure:
    df_m = merchants_df.sort_values("total")
    fig  = _fig("Top Merchants by Spend")
    fig.add_trace(go.Bar(
        x=df_m["total"], y=df_m["description"], orientation="h",
        marker_color=P["teal"],
        hovertemplate="<b>%{y}</b><br>$%{x:,.2f}<extra></extra>",
        text=df_m["total"].apply(lambda x: f"${x:,.0f}"), textposition="outside",
    ))
    fig.update_layout(yaxis_tickfont_size=12, xaxis_title="Total Spent ($)",
                      height=max(300, len(df_m)*36))
    return fig


# ════════════════════════════════════════════════════════════════════════════
# SECTION 4 — STREAMLIT UI
# ════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Finance Dashboard",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .stApp { background-color: #0F1117; color: #E8EAF0; }
  [data-testid="stSidebar"] { background-color: #1A1D27; border-right: 1px solid #2A2D3A; }

  [data-testid="metric-container"] {
    background: #1A1D27; border: 1px solid #2A2D3A;
    border-radius: 12px; padding: 16px 20px;
  }
  [data-testid="stMetricLabel"] { color: #8B90A0 !important; font-size: 0.78rem; letter-spacing: 0.05em; }
  [data-testid="stMetricValue"] { color: #E8EAF0 !important; font-size: 1.5rem; font-weight: 600; }

  .insight-warning { background:#FF6B6B18; border-left:3px solid #FF6B6B; border-radius:8px; padding:12px 16px; margin:8px 0; }
  .insight-success { background:#34D39918; border-left:3px solid #34D399; border-radius:8px; padding:12px 16px; margin:8px 0; }
  .insight-info    { background:#60A5FA18; border-left:3px solid #60A5FA; border-radius:8px; padding:12px 16px; margin:8px 0; }
  .insight-title   { font-weight:600; font-size:0.9rem; margin-bottom:4px; }
  .insight-detail  { font-size:0.82rem; color:#8B90A0; }

  .section-label { font-size:0.7rem; font-weight:700; letter-spacing:0.12em; color:#8B90A0; text-transform:uppercase; margin-bottom:8px; }

  .stTabs [data-baseweb="tab-list"] { background:#1A1D27; border-radius:10px; gap:4px; }
  .stTabs [data-baseweb="tab"]      { border-radius:8px; color:#8B90A0; }
  .stTabs [aria-selected="true"]    { background:#2A2D3A; color:#E8EAF0; }

  hr { border-color: #2A2D3A; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
if "df" not in st.session_state:
    st.session_state.df = None

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💳 Finance Dashboard")
    st.markdown("---")
    st.markdown('<div class="section-label">Upload Transactions</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Bank CSV export", type=["csv"],
        help="Export your transactions as CSV from your bank's online portal "
             "(Accounts → Transaction History → Export). Works with Navy Federal's "
             "export format and most generic Date/Description/Amount layouts.",
    )
    if uploaded:
        try:
            new_df = load_csv(uploaded)
            st.session_state.df = merge_uploads(st.session_state.df, new_df)
            st.success(f"✓ {len(new_df):,} transactions loaded")
        except Exception as e:
            st.error(f"Parse error: {e}")

    df = st.session_state.df

    if df is not None:
        st.markdown("---")
        st.markdown('<div class="section-label">Filters</div>', unsafe_allow_html=True)

        all_months = sorted(df["month"].unique().astype(str))
        if len(all_months) > 1:
            rng = st.select_slider("Month Range", options=all_months,
                                   value=(all_months[0], all_months[-1]))
            df = df[(df["month"].astype(str) >= rng[0]) & (df["month"].astype(str) <= rng[1])]

        if not st.toggle("Include internal transfers", value=False,
                         help="Venmo, credit card payments, savings transfers, etc."):
            df = df[df["record_type"] != "transfer"]

        st.markdown("---")
        n_mo = df["month"].nunique()
        st.markdown(f'<div class="section-label">{n_mo} months loaded</div>', unsafe_allow_html=True)
        st.markdown(f"`{df['date'].min().strftime('%b %Y')}` → `{df['date'].max().strftime('%b %Y')}`")

        if st.button("🗑 Clear all data", use_container_width=True):
            st.session_state.df = None
            st.rerun()

# ── Empty state ───────────────────────────────────────────────────────────────
if df is None or df.empty:
    st.markdown("""
# Personal Finance Dashboard
### Upload a bank CSV to get started.

**How to export from your bank:**
1. Log into your bank's online portal
2. Go to **Accounts → [Your Account] → Transaction History**
3. Click **Export** → choose **CSV** → select your date range
4. Upload the file in the sidebar ←

Works out of the box with Navy Federal's export format, and with most banks'
generic Date / Description / Amount CSV layout.

**What this dashboard shows:**
- Income vs. expenses and net savings month-over-month
- 50/30/20 budget split benchmarked against your actual spending
- Category breakdown, trend lines, and spending heatmap
- Top merchants by total spend
- ARIMA-based forecasts (unlocked after 4 months of data)
- Rules-based budget coaching and anomaly alerts
    """)
    st.stop()

# ── Derived data ──────────────────────────────────────────────────────────────
summary  = monthly_summary(df)
cat_mo   = category_monthly(df)
n_months = df["month"].nunique()
latest   = summary.iloc[-1] if not summary.empty else None
prior    = summary.iloc[-2] if len(summary) > 1 else None
insights = generate_insights(df, summary)
mo_opts  = sorted(df["month"].unique().astype(str), reverse=True)

# ── KPI strip ─────────────────────────────────────────────────────────────────
if latest is not None:
    inc  = latest["income"]
    exp  = latest["expenses"]
    sav  = latest["net_savings"]
    rate = latest["savings_rate"] * 100

    def _delta(curr, prev):
        return f"{(curr-prev)/abs(prev)*100:+.1f}%" if prev and prev != 0 else None

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Monthly Income",   f"${inc:,.0f}",  _delta(inc, prior["income"]     if prior is not None else None))
    c2.metric("Monthly Expenses", f"${exp:,.0f}",  _delta(exp, prior["expenses"]   if prior is not None else None), delta_color="inverse")
    c3.metric("Net Savings",      f"${sav:,.0f}",  _delta(sav, prior["net_savings"]if prior is not None else None))
    c4.metric("Savings Rate",     f"{rate:.1f}%")
    c5.metric("Months of Data",   str(n_months),
              "Forecast ready ✓" if n_months >= FORECAST_MIN_MONTHS else f"{FORECAST_MIN_MONTHS - n_months} more needed")

st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
t1, t2, t3, t4, t5, t6 = st.tabs([
    "📊 Overview", "🏷 Categories", "🏪 Merchants", "🔮 Forecast", "💡 Insights", "📋 Raw Data"
])

with t1:  # Overview
    col_l, col_r = st.columns([2, 1])
    with col_l:
        st.plotly_chart(chart_income_vs_expenses(summary), use_container_width=True)
    with col_r:
        st.plotly_chart(chart_bucket_gauge(summary), use_container_width=True)
    st.plotly_chart(chart_savings_rate(summary), use_container_width=True)

with t2:  # Categories
    sel_col, _ = st.columns([2, 4])
    with sel_col:
        mo_sel = st.selectbox("Month", ["All Time"] + mo_opts, key="cat_mo")
    m = None if mo_sel == "All Time" else mo_sel
    cl, cr = st.columns(2)
    with cl:
        st.plotly_chart(chart_category_donut(df, m), use_container_width=True)
    with cr:
        st.plotly_chart(chart_top_merchants(top_merchants(df, m, n=10)), use_container_width=True)
    st.plotly_chart(chart_category_trend(cat_mo), use_container_width=True)
    st.plotly_chart(chart_heatmap(cat_mo), use_container_width=True)

with t3:  # Merchants
    ca, cb = st.columns(2)
    with ca:
        mo_m  = st.selectbox("Month", ["All Time"] + mo_opts, key="merch_mo")
    with cb:
        top_n = st.slider("Top N merchants", 5, 30, 15)
    m2 = None if mo_m == "All Time" else mo_m
    merch = top_merchants(df, m2, n=top_n)
    st.plotly_chart(chart_top_merchants(merch), use_container_width=True)
    tbl = merch.copy()
    tbl["total"] = tbl["total"].apply(lambda x: f"${x:,.2f}")
    tbl.columns  = ["Merchant", "Total Spent", "# Transactions"]
    st.dataframe(tbl, use_container_width=True, hide_index=True)

with t4:  # Forecast
    if n_months < FORECAST_MIN_MONTHS:
        st.info(f"📈 Forecasting requires ≥{FORECAST_MIN_MONTHS} months. "
                f"You have {n_months} — upload {FORECAST_MIN_MONTHS - n_months} more to unlock.")
    else:
        steps = st.slider("Forecast horizon (months)", 1, 6, 3)
        with st.spinner("Fitting ARIMA models…"):
            forecasts = forecast_expenses(df, steps=steps)
        if forecasts:
            st.plotly_chart(chart_forecast(summary, forecasts), use_container_width=True)
            rows = [{"Month": str(p), "Series": lbl, "Projected": f"${v:,.0f}"}
                    for lbl, s in forecasts.items() for p, v in s.items()]
            if rows:
                st.dataframe(
                    pd.DataFrame(rows).pivot(index="Month", columns="Series", values="Projected"),
                    use_container_width=True
                )
            st.caption("ARIMA(1,1,0) directional estimates. Large one-time expenses may skew projections.")
        else:
            st.warning("Insufficient variation to fit forecast models.")

with t5:  # Insights
    if not insights:
        st.info("Upload more data to generate budget insights.")
    else:
        for ins in insights:
            icon = {"warning": "⚠️", "success": "✅", "info": "ℹ️"}.get(ins["level"], "•")
            st.markdown(f"""
            <div class="insight-{ins['level']}">
              <div class="insight-title">{icon} {ins['title']}</div>
              <div class="insight-detail">{ins['detail']}</div>
            </div>""", unsafe_allow_html=True)
    with st.expander("📖 50/30/20 Budget Reference"):
        st.markdown("""
| Bucket | Target | Includes |
|--------|--------|----------|
| **Needs** | 50% | Housing, groceries, utilities, gas, healthcare, insurance, childcare |
| **Wants** | 30% | Dining out, entertainment, subscriptions, clothing, pets, shopping |
| **Savings / Debt** | 20% | Investments, emergency fund, retirement, extra debt payments |

*Percentages are of net (take-home) income.*
        """)

with t6:  # Raw Data
    f1, f2, f3 = st.columns(3)
    with f1:
        type_f = st.multiselect("Record Type", ["expense", "income", "transfer"],
                                default=["expense", "income"])
    with f2:
        cat_f = st.multiselect("Category", sorted(df["category"].unique()))
    with f3:
        search = st.text_input("Search description")

    filt = df[df["record_type"].isin(type_f)]
    if cat_f:
        filt = filt[filt["category"].isin(cat_f)]
    if search:
        filt = filt[filt["description"].str.contains(search, case=False, na=False)]

    cols = ["date", "description", "amount", "direction", "category", "bucket", "record_type", "txn_type"]
    st.dataframe(
        filt[cols].rename(columns={
            "date": "Date", "description": "Description", "amount": "Amount ($)",
            "direction": "Direction", "category": "Category", "bucket": "Bucket",
            "record_type": "Type", "txn_type": "Txn Type",
        }),
        use_container_width=True, hide_index=True,
        column_config={
            "Amount ($)": st.column_config.NumberColumn(format="$%.2f"),
            "Date":       st.column_config.DateColumn(format="MMM D, YYYY"),
        }
    )
    st.download_button("⬇ Export filtered CSV", filt[cols].to_csv(index=False),
                       file_name="finance_export.csv", mime="text/csv")
