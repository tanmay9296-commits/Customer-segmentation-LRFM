import streamlit as st
import pandas as pd
import numpy as np
from tslearn.clustering import TimeSeriesKMeans
from tslearn.preprocessing import TimeSeriesScalerMinMax
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(
    page_title="Prophet Analysis Solutions",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Syne:wght@700;800&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)

st.markdown("""
<style>
    /* ── Font & base ── */
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    /* ── Page background: deep navy with subtle grain ── */
    .stApp {
        background: #0d1117;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: #161b22 !important;
        border-right: 1px solid #21262d;
    }
    [data-testid="stSidebar"] * {
        color: #c9d1d9 !important;
    }
    [data-testid="stSidebar"] .stSlider > div > div {
        background: #30363d;
    }

    /* ── Headings ── */
    h1 {
        font-family: 'Syne', sans-serif !important;
        font-weight: 800 !important;
        font-size: 2.2rem !important;
        background: linear-gradient(135deg, #7ee8fa 0%, #80ff72 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.25rem !important;
    }
    h2 {
        font-family: 'Syne', sans-serif !important;
        font-weight: 700 !important;
        color: #e6edf3 !important;
        font-size: 1.5rem !important;
        border-bottom: 1px solid #21262d;
        padding-bottom: 0.4rem;
        margin-top: 1.5rem !important;
    }
    h3, h4, h5, h6 {
        font-family: 'DM Sans', sans-serif !important;
        color: #c9d1d9 !important;
    }
    p, li, span, div {
        color: #8b949e;
    }
    strong, b {
        color: #c9d1d9 !important;
    }

    /* ── KPI metric cards ── */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #161b22 0%, #1c2128 100%);
        border: 1px solid #30363d;
        border-top: 3px solid #7ee8fa;
        border-radius: 12px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 4px 24px rgba(0,0,0,0.4);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    [data-testid="metric-container"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 32px rgba(126,232,250,0.12);
    }
    [data-testid="metric-container"] [data-testid="stMetricLabel"] {
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #7ee8fa !important;
    }
    [data-testid="metric-container"] [data-testid="stMetricValue"] {
        font-family: 'Syne', sans-serif !important;
        font-size: 1.7rem !important;
        font-weight: 800 !important;
        color: #e6edf3 !important;
    }

    /* ── Section info banners ── */
    .section-note {
        background: rgba(126,232,250,0.06);
        border-left: 3px solid #7ee8fa;
        padding: 0.65rem 1rem;
        border-radius: 0 8px 8px 0;
        font-size: 0.88rem;
        color: #8b949e;
        margin-bottom: 1.2rem;
    }

    /* ── Dataframes ── */
    [data-testid="stDataFrame"] {
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid #21262d;
    }

    /* ── Expanders ── */
    [data-testid="stExpander"] {
        background: #161b22 !important;
        border: 1px solid #30363d !important;
        border-radius: 10px !important;
        margin-bottom: 0.5rem;
    }
    [data-testid="stExpander"] summary {
        font-weight: 600;
        color: #c9d1d9 !important;
        font-size: 0.95rem;
    }
    [data-testid="stExpander"] summary:hover {
        color: #7ee8fa !important;
    }

    /* ── Select boxes & widgets ── */
    [data-testid="stSelectbox"] > div,
    [data-testid="stRadio"] > div {
        background: #161b22 !important;
        border-color: #30363d !important;
        border-radius: 8px !important;
        color: #c9d1d9 !important;
    }
    .stSelectbox label, .stRadio label, .stSlider label {
        color: #8b949e !important;
        font-size: 0.85rem !important;
    }

    /* ── Dividers ── */
    hr {
        border-color: #21262d !important;
        margin: 2rem 0 !important;
    }

    /* ── Spinner ── */
    .stSpinner > div {
        border-top-color: #7ee8fa !important;
    }

    /* ── Download buttons ── */
    [data-testid="stDownloadButton"] button {
        background: #161b22 !important;
        border: 1px solid #30363d !important;
        color: #7ee8fa !important;
        border-radius: 8px !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }
    [data-testid="stDownloadButton"] button:hover {
        background: rgba(126,232,250,0.1) !important;
        border-color: #7ee8fa !important;
    }

    /* ── Success / warning / info alerts ── */
    .stSuccess {
        background: rgba(16,185,129,0.1) !important;
        border: 1px solid rgba(16,185,129,0.3) !important;
        border-radius: 8px !important;
        color: #6ee7b7 !important;
    }
    .stWarning {
        background: rgba(217,119,6,0.1) !important;
        border: 1px solid rgba(217,119,6,0.3) !important;
        border-radius: 8px !important;
    }
    .stError {
        background: rgba(225,29,72,0.1) !important;
        border: 1px solid rgba(225,29,72,0.3) !important;
        border-radius: 8px !important;
    }

    /* ── Health Engine diagnosis cards ── */
    .fh-critical {
        background: rgba(225,29,72,0.08);
        border-left: 4px solid #e11d48;
        border: 1px solid rgba(225,29,72,0.2);
        border-left: 4px solid #e11d48;
        padding: .85rem 1.1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: .6rem;
        font-size: .87rem;
        color: #c9d1d9;
    }
    .fh-warning {
        background: rgba(217,119,6,0.08);
        border: 1px solid rgba(217,119,6,0.2);
        border-left: 4px solid #d97706;
        padding: .85rem 1.1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: .6rem;
        font-size: .87rem;
        color: #c9d1d9;
    }
    .fh-ok {
        background: rgba(5,150,105,0.08);
        border: 1px solid rgba(5,150,105,0.2);
        border-left: 4px solid #059669;
        padding: .85rem 1.1rem;
        border-radius: 0 8px 8px 0;
        margin-bottom: .6rem;
        font-size: .87rem;
        color: #c9d1d9;
    }
    .fh-badge {
        font-weight: 700;
        font-size: .72rem;
        text-transform: uppercase;
        letter-spacing: .1em;
        margin-bottom: 6px;
    }
    .fh-fix {
        background: rgba(255,255,255,0.03);
        border: 1px solid #30363d;
        border-radius: 6px;
        padding: .6rem .9rem;
        margin-top: 8px;
        font-size: .85rem;
        color: #8b949e;
        line-height: 1.6;
    }
    .fh-fix b { color: #7ee8fa !important; }

    /* ── Before/After comparison labels ── */
    .chart-label-before {
        background: rgba(225,29,72,0.1);
        border: 1px solid rgba(225,29,72,0.35);
        border-radius: 8px;
        padding: .5rem 1rem;
        font-weight: 700;
        font-size: .85rem;
        color: #fca5a5;
        text-align: center;
        margin-bottom: .5rem;
        letter-spacing: 0.04em;
    }
    .chart-label-after {
        background: rgba(5,150,105,0.1);
        border: 1px solid rgba(5,150,105,0.35);
        border-radius: 8px;
        padding: .5rem 1rem;
        font-weight: 700;
        font-size: .85rem;
        color: #6ee7b7;
        text-align: center;
        margin-bottom: .5rem;
        letter-spacing: 0.04em;
    }
    .comparison-note {
        background: rgba(255,255,255,0.03);
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: .7rem 1rem;
        font-size: .85rem;
        color: #8b949e;
        margin-bottom: .9rem;
        line-height: 1.55;
    }

    /* ── Page title subtitle ── */
    .dash-subtitle {
        color: #8b949e;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
        font-weight: 400;
    }

    /* ── Section pill labels ── */
    .section-pill {
        display: inline-block;
        background: rgba(126,232,250,0.1);
        border: 1px solid rgba(126,232,250,0.25);
        color: #7ee8fa;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        padding: 0.2rem 0.7rem;
        border-radius: 20px;
        margin-bottom: 0.4rem;
    }

    /* ── Plotly chart containers ── */
    .stPlotlyChart {
        border-radius: 12px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)


PLOTLY_DARK = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(22,27,34,0.8)',
    font=dict(family='DM Sans, sans-serif', color='#8b949e', size=12),
    xaxis=dict(gridcolor='#21262d', linecolor='#30363d', tickfont=dict(color='#8b949e')),
    yaxis=dict(gridcolor='#21262d', linecolor='#30363d', tickfont=dict(color='#8b949e')),
    hoverlabel=dict(bgcolor='#161b22', bordercolor='#30363d',
                    font=dict(color='#e6edf3', family='DM Sans')),
    colorway=['#7ee8fa','#80ff72','#f472b6','#fb923c','#a78bfa','#38bdf8','#facc15','#34d399'],
)

DARK_LEGEND = dict(bgcolor='rgba(22,27,34,0.9)', bordercolor='#30363d',
                   borderwidth=1, font=dict(color='#c9d1d9'))

PERSONA_POOL = {
    0: "👍 Steady Supporters",
    1: "⏳ At-Risk Sleepers",
    2: "🌟 Loyal Champions",
    3: "🌱 New Potentials",
    4: "💎 High-Value Occasional",
    5: "📉 Low-Value Churning",
    6: "💬 Engaged but Low-Spend",
    7: "🚀 High-Potential Newbies"
}

def build_forecast_figure(hist_df, forecast_df, persona, title_prefix,
                          line_color="#4f46e5", band_color="rgba(173,216,230,0.35)"):
    """
    Returns a go.Figure showing historical dots + forecast line + uncertainty band.
    Used for both the original and fixed forecast charts.
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=forecast_df['ds'], y=forecast_df['yhat_upper'],
        mode='lines', line=dict(width=0), showlegend=False,
        hoverinfo='skip'
    ))
    fig.add_trace(go.Scatter(
        x=forecast_df['ds'], y=forecast_df['yhat_lower'],
        mode='lines', line=dict(width=0),
        fill='tonexty', fillcolor=band_color,
        name='Uncertainty Band', showlegend=True,
        hovertemplate='Lower: $%{y:,.0f}<extra></extra>'
    ))

    fig.add_trace(go.Scatter(
        x=forecast_df['ds'], y=forecast_df['yhat'],
        mode='lines', name=f'{title_prefix} Forecast',
        line=dict(color=line_color, width=2.5),
        hovertemplate='Forecast: $%{y:,.0f}<extra></extra>'
    ))

    fig.add_trace(go.Scatter(
        x=hist_df['transaction_date'], y=hist_df['monetary'],
        mode='markers', name='Historical Actual',
        marker=dict(color='#475569', size=7),
        hovertemplate='Actual: $%{y:,.0f}<extra></extra>'
    ))

    cutoff = hist_df['transaction_date'].max()
    y_vals = forecast_df['yhat']
    y_min  = float(y_vals.min()) * 0.9
    y_max  = float(y_vals.max()) * 1.1
    fig.add_trace(go.Scatter(
        x=[cutoff, cutoff],
        y=[y_min, y_max],
        mode='lines',
        line=dict(color='#94a3b8', dash='dash', width=1.5),
        name='Forecast Start',
        showlegend=False,
        hoverinfo='skip'
    ))

    fig.update_layout(
        **PLOTLY_DARK,
        title=dict(text=f"{title_prefix} — {persona}",
                   font=dict(size=12, color='#e6edf3', family='Syne, sans-serif')),
        xaxis_title="Date",
        yaxis_title="Avg Monthly Spend ($)",
        height=380,
        legend=dict(orientation='h', yanchor='bottom', y=-0.38,
                    font=dict(size=10, color='#c9d1d9'),
                    bgcolor='rgba(22,27,34,0.9)', bordercolor='#30363d',
                    borderwidth=1),
        margin=dict(t=45, b=10, l=10, r=10),
        hovermode='x unified'
    )
    return fig

def build_fixed_forecast(prophet_df, issues):
    """
    Runs a corrected Prophet model based on what the Health Engine detected.
    Returns (fixed_forecast_df, fix_description_str).

    Fix strategies applied:
      - Negative forecast  → logistic growth with floor=0
      - Wide band / few points → conservative changepoint + 3-month horizon
      - High volatility    → conservative changepoint + multiplicative seasonality
      - Severe decline     → conservative changepoint to dampen over-reaction
      - Default            → same as original but changepoint_prior_scale=0.05
    """
    severities = [i['severity'] for i in issues]
    problems   = " ".join(i['problem'] for i in issues).lower()

    has_negative   = any('negative' in i['problem'].lower() for i in issues)
    has_volatile   = any('volatility' in i['problem'].lower() for i in issues)
    has_wide_band  = any('uncertainty band' in i['problem'].lower() for i in issues)
    has_few_points = any('data point' in i['problem'].lower() for i in issues)
    has_decline    = any('decline' in i['problem'].lower() for i in issues)

    periods      = 6
    fix_desc     = []
    growth       = 'linear'
    cp_scale     = 0.05     
    seasonality_mode = 'additive'

    df = prophet_df.copy()

    if has_negative:
        growth   = 'logistic'
        df['floor'] = 0
        df['cap']   = df['y'].max() * 2.5
        fix_desc.append("Applied logistic growth with floor=0 to prevent negative predictions.")

    if has_few_points or has_wide_band:
        periods   = 3
        cp_scale  = 0.05
        fix_desc.append(
            "Reduced forecast horizon to 3 months and applied conservative "
            "trend sensitivity (changepoint_prior_scale=0.05) to reduce uncertainty band width.")

    if has_volatile:
        seasonality_mode = 'multiplicative'
        cp_scale         = 0.03
        fix_desc.append(
            "Switched to multiplicative seasonality mode to better handle "
            "burst-buying patterns and irregular spend spikes.")

    if has_decline and not has_negative:
        cp_scale = 0.05
        fix_desc.append(
            "Applied conservative changepoint sensitivity (changepoint_prior_scale=0.05) "
            "to prevent the model from over-reacting to the recent drop in the trend.")

    if not fix_desc:
        cp_scale = 0.05
        fix_desc.append(
            "Applied conservative changepoint prior (0.05) for a more stable, "
            "less reactive forecast line.")

    try:
        model = Prophet(
            growth=growth,
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=cp_scale,
            seasonality_mode=seasonality_mode
        )
        model.fit(df)
        future = model.make_future_dataframe(periods=periods, freq='M')

        if growth == 'logistic':
            future['floor'] = 0
            future['cap']   = df['cap'].max()

        fixed_forecast = model.predict(future)
        fixed_forecast['yhat']       = fixed_forecast['yhat'].clip(lower=0)
        fixed_forecast['yhat_lower'] = fixed_forecast['yhat_lower'].clip(lower=0)
        fixed_forecast['yhat_upper'] = fixed_forecast['yhat_upper'].clip(lower=0)

        return fixed_forecast, fix_desc

    except Exception as e:
        return None, [f"Fixed model failed to run: {e}"]

def analyse_forecast_health(persona, hist_df, forecast_df):
    issues    = []
    hist_vals = hist_df['monetary'].values
    cutoff    = hist_df['transaction_date'].max()
    future_df = forecast_df[forecast_df['ds'] > cutoff].copy()

    if len(hist_vals) == 0 or len(future_df) == 0:
        return issues

    yhat       = future_df['yhat'].values
    yhat_upper = future_df['yhat_upper'].values
    yhat_lower = future_df['yhat_lower'].values
    hist_mean  = float(np.mean(hist_vals))
    hist_std   = float(np.std(hist_vals))
    last_hist  = float(hist_vals[-1])
    last_yhat  = float(yhat[-1])
    n_points   = len(hist_vals)
    pct_change = ((last_yhat - last_hist) / last_hist * 100) if last_hist != 0 else 0

    if pct_change <= -25:
        issues.append({
            "severity": "critical",
            "problem":  f"Severe revenue decline of {abs(pct_change):.1f}% forecast by month 6 "
                        f"(${last_hist:,.0f} → ${last_yhat:,.0f}).",
            "cause":    "Sharply downward trajectory. Likely: high churn, competitor migration, "
                        "seasonal drop-off, or product availability issue.",
            "fix":      "<b>Immediate Action Required:</b><br>"
                        "1. Launch a win-back campaign within 30 days.<br>"
                        "2. Offer a time-limited incentive — discount, loyalty points, or free shipping.<br>"
                        "3. Re-engage via personalised email/SMS using past purchase history.<br>"
                        "4. Investigate whether a price change or competitor event caused the decline.<br>"
                        "5. If seasonal, plan a pre-season campaign 6–8 weeks ahead next year."
        })
    elif -25 < pct_change <= -10:
        issues.append({
            "severity": "warning",
            "problem":  f"Moderate revenue decline of {abs(pct_change):.1f}% forecast by month 6 "
                        f"(${last_hist:,.0f} → ${last_yhat:,.0f}).",
            "cause":    "Gradual disengagement — customers buying less frequently or spending less per visit.",
            "fix":      "<b>Recommended Action:</b><br>"
                        "1. Introduce a cross-sell or upsell campaign now.<br>"
                        "2. Review product mix — are preferred items still competitively priced?<br>"
                        "3. Consider a loyalty tier upgrade to re-energise before decline accelerates.<br>"
                        "4. Monitor monthly — if trend continues 2 more months, escalate to critical strategy."
        })

    if pct_change >= 15:
        issues.append({
            "severity": "ok",
            "problem":  f"Strong growth of {pct_change:.1f}% forecast by month 6 "
                        f"(${last_hist:,.0f} → ${last_yhat:,.0f}).",
            "cause":    "Segment is on a strong upward spending trajectory.",
            "fix":      "<b>Capitalise on this growth:</b><br>"
                        "1. Increase marketing investment for this segment.<br>"
                        "2. Introduce premium or higher-margin products.<br>"
                        "3. Launch a referral programme — growing customers recruit new ones.<br>"
                        "4. Ensure stock and fulfilment can handle the projected increase."
        })

    avg_band = float(np.mean(yhat_upper - yhat_lower))
    if hist_mean > 0 and (avg_band / hist_mean) > 1.0:
        issues.append({
            "severity": "warning",
            "problem":  f"Very wide uncertainty band — avg range ${avg_band:,.0f} exceeds "
                        f"100% of historical mean (${hist_mean:,.0f}). Model is not confident.",
            "cause":    "Data is too sparse, irregular, or short for Prophet to find a reliable trend.",
            "fix":      "<b>Data & Model Fix:</b><br>"
                        "1. Do not make large budget decisions based on this forecast alone.<br>"
                        "2. Gather 12–24 months of data before treating forecast as fully actionable.<br>"
                        "3. Consider merging this persona with the nearest similar segment.<br>"
                        "4. The fixed model below reduces forecast horizon to 3 months for better accuracy."
        })

    cv = (hist_std / hist_mean) if hist_mean > 0 else 0
    if cv > 0.6:
        issues.append({
            "severity": "warning",
            "problem":  f"High spending volatility detected (std=${hist_std:,.0f}, "
                        f"mean=${hist_mean:,.0f}, CV={cv:.2f}). Customers buy in irregular bursts.",
            "cause":    "Burst buyers create an unstable trend line that Prophet struggles to model reliably.",
            "fix":      "<b>Segmentation Fix:</b><br>"
                        "1. Consider splitting this persona into 'Burst Buyers' and 'Regular Buyers'.<br>"
                        "2. Or increase k by 1 in the sidebar — burst buyers may form their own cluster.<br>"
                        "3. The fixed model below uses multiplicative seasonality to handle spikes better.<br>"
                        "4. For budget planning, use the lower bound (worst-case) line for this segment."
        })

    if n_points >= 2:
        prev, last = float(hist_vals[-2]), float(hist_vals[-1])
        if prev > 0:
            drop = ((last - prev) / prev) * 100
            if drop <= -30:
                issues.append({
                    "severity": "critical",
                    "problem":  f"Sharp single-month drop in latest data: "
                                f"${prev:,.0f} → ${last:,.0f} ({abs(drop):.1f}% fall). "
                                "Prophet may extrapolate this aggressively.",
                    "cause":    "Sudden collapse could be a data issue (missing records) or a "
                                "genuine churn event — a promotion expiry, stock-out, or competitor action.",
                    "fix":      "<b>Verify First — Then Act:</b><br>"
                                "1. Check if records for that month are actually missing from the pipeline.<br>"
                                "2. If data issue: fix the pipeline and re-run.<br>"
                                "3. If real: contact customers directly within 2 weeks with a targeted offer.<br>"
                                "4. Investigate competitor promotions or product stock-outs in that month.<br>"
                                "5. The fixed model dampens trend sensitivity to avoid over-extrapolating."
                })

    if np.any(yhat < 0):
        neg = int(np.sum(yhat < 0))
        issues.append({
            "severity": "critical",
            "problem":  f"Forecast predicts negative spend in {neg} future month(s). "
                        "Negative revenue is not physically possible — model has broken down.",
            "cause":    "Prophet extrapolated a downward trend past zero. Data too volatile or sparse "
                        "to forecast reliably, or a misleading recent trend was picked up.",
            "fix":      "<b>Technical Fix — Floor Constraint Applied in Fixed Model:</b><br>"
                        "The fixed forecast below uses logistic growth with floor=0, "
                        "preventing Prophet from predicting below zero. "
                        "All negative values are also clamped to 0 as a safety net."
        })

    if n_points < 6:
        issues.append({
            "severity": "warning",
            "problem":  f"Only {n_points} historical data point(s). "
                        "Prophet needs at least 6 for a stable forecast.",
            "cause":    "Segment has very few customers or only appeared recently.",
            "fix":      "<b>Data Fix:</b><br>"
                        "1. Do not use this forecast for planning decisions yet.<br>"
                        "2. Wait until 6+ months of data are available.<br>"
                        "3. The fixed model below reduces horizon to 3 months to improve near-term accuracy.<br>"
                        "4. Consider merging with the nearest persona for better data volume."
        })

    if not issues:
        issues.append({
            "severity": "ok",
            "problem":  "No forecast issues detected.",
            "cause":    "Stable data, confident model, healthy or neutral trend.",
            "fix":      "<b>All clear.</b> Monitor monthly and maintain current strategy."
        })

    return issues


def render_health_cards(issues):
    for issue in issues:
        sev   = issue["severity"]
        css   = {"critical": "fh-critical", "warning": "fh-warning", "ok": "fh-ok"}[sev]
        badge = {"critical": "🔴 CRITICAL", "warning": "🟡 WARNING", "ok": "🟢 HEALTHY"}[sev]
        st.markdown(f"""
        <div class="{css}">
            <div class="fh-badge">{badge}</div>
            <div style="margin-bottom:4px"><b>Problem:</b> {issue['problem']}</div>
            <div style="margin-bottom:4px"><b>Why:</b> {issue['cause']}</div>
            <div class="fh-fix"><b>How to fix it →</b><br>{issue['fix']}</div>
        </div>""", unsafe_allow_html=True)


@st.cache_data
def load_and_prepare_data():
    try:
        transactions_df = pd.read_csv('Transactions_Cleaned.csv')
        demographics_df = pd.read_csv('CustomerDemographic_Cleaned.csv')
        address_df      = pd.read_csv('CustomerAddress_Cleaned.csv')
    except FileNotFoundError:
        st.error("Error: Make sure all three CSV files are in the SAME folder as app.py.")
        return None, None, None

    master_df = pd.merge(transactions_df, demographics_df, on='customer_id', how='left')
    master_df = pd.merge(master_df, address_df, on='customer_id', how='left')
    master_df['transaction_date'] = pd.to_datetime(master_df['transaction_date'])
    master_df = master_df[master_df['order_status'] == 'Approved'].copy()

    abt = master_df[['customer_id', 'transaction_date', 'list_price',
                      'gender', 'wealth_segment', 'state', 'Age']].copy()
    abt = abt.rename(columns={'list_price': 'monetary_value'})
    abt.dropna(subset=['customer_id', 'transaction_date', 'monetary_value'], inplace=True)
    abt['customer_id'] = abt['customer_id'].astype(int)

    abt_indexed    = abt.set_index('transaction_date')
    time_series_df = abt_indexed.groupby('customer_id').resample('M').agg(
        frequency=('customer_id', 'size'),
        monetary=('monetary_value', 'sum')
    ).reset_index()
    time_series_df[['frequency', 'monetary']] = (
        time_series_df[['frequency', 'monetary']].fillna(0))

    first_purchase = abt.groupby('customer_id')['transaction_date'].min().reset_index()
    first_purchase.rename(columns={'transaction_date': 'first_purchase_date'}, inplace=True)

    abt['transaction_month']    = abt['transaction_date'].dt.to_period('M').dt.start_time
    last_purchase_in_period     = abt.groupby(
        ['customer_id', 'transaction_month'])['transaction_date'].max().reset_index()
    last_purchase_in_period.rename(columns={
        'transaction_date':  'last_purchase_date',
        'transaction_month': 'transaction_date'}, inplace=True)

    ts_final = pd.merge(time_series_df, first_purchase, on='customer_id', how='left')
    ts_final = pd.merge(ts_final, last_purchase_in_period,
                        on=['customer_id', 'transaction_date'], how='left')
    ts_final['last_purchase_date'] = (
        ts_final.groupby('customer_id')['last_purchase_date'].ffill())
    ts_final['length']  = (
        ts_final['last_purchase_date'] - ts_final['first_purchase_date']).dt.days
    ts_final['recency'] = (
        ts_final['transaction_date'].dt.to_period('M').dt.end_time
        - ts_final['last_purchase_date']).dt.days
    ts_final.fillna(0, inplace=True)

    features      = ['length', 'recency', 'frequency', 'monetary']
    final_lrfm_df = ts_final[['customer_id', 'transaction_date'] + features]
    return final_lrfm_df, abt, (transactions_df, demographics_df, address_df)

@st.cache_data
def run_clustering(lrfm_df, k, metric):
    features   = ['length', 'recency', 'frequency', 'monetary']
    pivoted_df = lrfm_df.pivot(
        index='customer_id', columns='transaction_date', values=features)
    pivoted_df.fillna(0, inplace=True)

    data_array  = pivoted_df.values.reshape(len(pivoted_df.index), -1, len(features))
    scaler      = TimeSeriesScalerMinMax()
    scaled_data = scaler.fit_transform(data_array)

    model  = TimeSeriesKMeans(n_clusters=k, metric=metric,
                              max_iter=5, random_state=42, n_jobs=-1)
    labels = model.fit_predict(scaled_data)

    flat_data = scaled_data.reshape(scaled_data.shape[0], -1)
    sil_score = silhouette_score(flat_data, labels)

    customer_clusters = pd.DataFrame(
        {'customer_id': pivoted_df.index, 'cluster': labels})
    return customer_clusters, sil_score

st.title("Prophet Analysis Solutions")
st.markdown('<p class="dash-subtitle">Explore behavioral trajectories, identify key personas, and forecast revenue trends across customer segments.</p>', unsafe_allow_html=True)

lrfm_data, demographic_data, raw_data = load_and_prepare_data()

if lrfm_data is not None:

    st.sidebar.header("Dashboard Settings")
    k_clusters = st.sidebar.slider(
        "1. Select number of clusters (k):", min_value=2, max_value=8, value=4,
        help="Choose how many customer segments you want to identify.")
    metric_choice = st.sidebar.radio(
        "2. Choose a clustering algorithm:",
        ('Euclidean (Fast)', 'DTW (Accurate, but slow)'),
        help="Euclidean is fast. DTW is more accurate but can take several minutes.")
    metric = 'euclidean' if metric_choice == 'Euclidean (Fast)' else 'dtw'
    if metric == 'dtw':
        st.sidebar.warning("⚠️ DTW can take several minutes on large datasets.")

    with st.spinner(f"Running clustering with k={k_clusters}, metric='{metric}'..."):
        customer_clusters, sil_score = run_clustering(lrfm_data, k_clusters, metric)

    cluster_personas             = {i: PERSONA_POOL[i] for i in range(k_clusters)}
    customer_clusters['persona'] = customer_clusters['cluster'].map(cluster_personas)
    analysis_df = pd.merge(demographic_data,
                           customer_clusters[['customer_id', 'cluster', 'persona']],
                           on='customer_id')
    enriched_export = pd.merge(
        lrfm_data.groupby('customer_id')[
            ['length', 'recency', 'frequency', 'monetary']].mean().reset_index(),
        customer_clusters[['customer_id', 'cluster', 'persona']], on='customer_id')
    st.sidebar.markdown("---")
    st.sidebar.download_button("⬇️ Download Cluster Results",
                               customer_clusters.to_csv(index=False),
                               "customer_clusters.csv", "text/csv")
    st.sidebar.download_button("⬇️ Download Full LRFM Table",
                               enriched_export.to_csv(index=False),
                               "customer_enriched_lrfm.csv", "text/csv")

    st.markdown("---")
    st.markdown('<div style="margin-top:1rem"><span class="section-pill">SECTION 01</span></div>', unsafe_allow_html=True)
    st.header("About the Source Data")
    st.markdown("""
    This application is powered by three separate datasets, which are cleaned and merged
    to create the analytical model. The data covers transactions and customer information
    for the year 2017.
    """)
    st.subheader("1. Transactions Dataset")
    st.markdown("Individual transaction records — customer ID, date, purchase price.")
    st.dataframe(raw_data[0].head(), use_container_width=True)
    st.subheader("2. Customer Demographics Dataset")
    st.markdown("Demographic information: gender, age, wealth segment.")
    st.dataframe(raw_data[1].head(), use_container_width=True)
    st.subheader("3. Customer Address Dataset")
    st.markdown("Address information for geographic distribution analysis.")
    st.dataframe(raw_data[2].head(), use_container_width=True)

    st.markdown("---")
    st.markdown('<span class="section-pill">SECTION 02</span>', unsafe_allow_html=True)
    st.header("Interactive Dashboard")

    st.markdown('<span class="section-pill">KPIs</span>', unsafe_allow_html=True)
    st.subheader("Overall Business Performance")
    st.markdown('<div class="section-note">High-level snapshot of business health — '
                'total scale, customer base size, and average transaction value.</div>',
                unsafe_allow_html=True)

    total_revenue      = analysis_df['monetary_value'].sum()
    total_customers    = analysis_df['customer_id'].nunique()
    total_transactions = len(raw_data[0])

    with st.container():
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Revenue",          f"${total_revenue:,.0f}",
                    help="Total value of all approved transactions.")
        col2.metric("Total Customers",         f"{total_customers:,}",
                    help="Unique customers with at least one purchase.")
        col3.metric("Avg. Revenue / Customer",
                    f"${total_revenue/total_customers:,.2f}",
                    help="Average value each customer brings (ARPC).")
        col4.metric("Avg. Order Value",
                    f"${total_revenue/total_transactions:,.2f}",
                    help="Average value of a single transaction (AOV).")

    st.markdown("---")

    st.markdown('<span class="section-pill">CLUSTER OVERVIEW</span>', unsafe_allow_html=True)
    st.subheader("Cluster Overview — LRFM Averages")
    st.markdown('<div class="section-note">Compare all clusters side by side. '
                '<b>Higher Monetary + Frequency = more valuable.</b> '
                '<b>Higher Recency = drifting away.</b></div>', unsafe_allow_html=True)

    lrfm_summary  = lrfm_data.groupby('customer_id')[
        ['length', 'recency', 'frequency', 'monetary']].mean().reset_index()
    lrfm_summary  = pd.merge(lrfm_summary,
                             customer_clusters[['customer_id', 'persona']], on='customer_id')
    cluster_table = lrfm_summary.groupby('persona')[
        ['length', 'recency', 'frequency', 'monetary']].mean().round(1)
    cluster_table.columns = [
        'Avg Length (days)', 'Avg Recency (days)', 'Avg Frequency', 'Avg Monetary ($)']
    cluster_size  = customer_clusters['persona'].value_counts().rename('# Customers')
    cluster_table = cluster_table.join(cluster_size)
    st.dataframe(
        cluster_table.style
            .background_gradient(cmap='Blues',  subset=['Avg Monetary ($)', 'Avg Frequency'])
            .background_gradient(cmap='Reds_r', subset=['Avg Recency (days)']),
        use_container_width=True)

    st.markdown('<span class="section-pill">DISTRIBUTION</span>', unsafe_allow_html=True)
    st.subheader("Customer Distribution Across Segments")
    st.markdown('<div class="section-note">How many customers fall into each group.</div>',
                unsafe_allow_html=True)
    cluster_counts = customer_clusters['persona'].value_counts().sort_values(ascending=False)
    fig_dist = px.bar(x=cluster_counts.index, y=cluster_counts.values,
                      labels={'x': 'Persona', 'y': 'Number of Customers'},
                      color=cluster_counts.values,
                      color_continuous_scale=[[0,'#1c2128'],[1,'#7ee8fa']],
                      text=cluster_counts.values)
    fig_dist.update_traces(textposition='outside',
                           marker_line_color='rgba(126,232,250,0.3)',
                           marker_line_width=1)
    fig_dist.update_layout(**PLOTLY_DARK, showlegend=False,
                           coloraxis_showscale=False, height=420,
                           margin=dict(t=30, b=10),
                           legend=DARK_LEGEND)
    st.plotly_chart(fig_dist, use_container_width=True)

    st.markdown("---")

    st.markdown('<span class="section-pill">DEEP DIVE</span>', unsafe_allow_html=True)
    st.subheader("Customer Segment Deep-Dive")
    st.markdown('<div class="section-note">Select a persona to explore its revenue '
                'contribution, behavioral fingerprint, and demographic breakdown.</div>',
                unsafe_allow_html=True)

    segment_lrfm_avg = lrfm_data.groupby('customer_id').mean(
        numeric_only=True).reset_index()
    segment_lrfm_avg = pd.merge(segment_lrfm_avg, customer_clusters, on='customer_id')

    persona_options  = sorted(customer_clusters['persona'].dropna().unique())
    selected_persona = st.selectbox("Choose a customer persona to analyze:",
                                    options=persona_options)
    segment_data     = analysis_df[analysis_df['persona'] == selected_persona]

    if segment_data.empty:
        st.warning("No customers found in this segment. Try a different persona or adjust k.")
        st.stop()

    original_cluster_num = next(
        (k for k, v in cluster_personas.items() if v == selected_persona), 0)
    segment_lrfm_data = segment_lrfm_avg[
        segment_lrfm_avg['cluster'] == original_cluster_num]

    st.write(f"#### Profile of: {selected_persona}")
    seg_customers = segment_data['customer_id'].nunique()
    seg_revenue   = segment_data['monetary_value'].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Number of Customers",        f"{seg_customers:,}")
    c2.metric("% of Total Customers",
              f"{(seg_customers/total_customers)*100:.1f}%" if total_customers > 0 else "0%")
    c3.metric("Total Revenue from Segment", f"${seg_revenue:,.0f}")
    c4.metric("% of Total Revenue",
              f"{(seg_revenue/total_revenue)*100:.1f}%" if total_revenue > 0 else "0%")

    col1, col2 = st.columns(2)
    with col1:
        st.write("##### Behavioral Profile (LRFM)")
        st.markdown('<div class="section-note"><b>Purple</b> = this segment · '
                    '<b>Blue</b> = overall average.</div>', unsafe_allow_html=True)
        if not segment_lrfm_data.empty:
            features_radar = ['length', 'recency', 'frequency', 'monetary']
            scaler         = MinMaxScaler()
            scaler.fit(lrfm_summary[features_radar].values)
            avg_all_scaled = scaler.transform(
                lrfm_summary[features_radar].mean().values.reshape(1, -1))[0]
            avg_seg_scaled = scaler.transform(
                segment_lrfm_data[features_radar].mean(
                    numeric_only=True).values.reshape(1, -1))[0]
            labels_radar   = ['Length', 'Recency', 'Frequency', 'Monetary']
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=list(avg_seg_scaled) + [avg_seg_scaled[0]],
                theta=labels_radar + [labels_radar[0]], fill='toself',
                name=selected_persona,
                line=dict(color='#7ee8fa', width=2), fillcolor='rgba(126,232,250,0.15)'))
            fig.add_trace(go.Scatterpolar(
                r=list(avg_all_scaled) + [avg_all_scaled[0]],
                theta=labels_radar + [labels_radar[0]], fill='toself',
                name='Overall Average',
                line=dict(color='#80ff72', width=1.5), fillcolor='rgba(128,255,114,0.08)'))
            fig.update_layout(
                polar=dict(
                    bgcolor='rgba(22,27,34,0.8)',
                    radialaxis=dict(visible=True, range=[0,1],
                                   gridcolor='#30363d', linecolor='#30363d',
                                   tickfont=dict(color='#8b949e', size=9)),
                    angularaxis=dict(gridcolor='#30363d', linecolor='#30363d',
                                     tickfont=dict(color='#c9d1d9', size=11))
                ),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(family='DM Sans, sans-serif', color='#8b949e'),
                legend=dict(bgcolor='rgba(22,27,34,0.9)', bordercolor='#30363d',
                            borderwidth=1, font=dict(color='#c9d1d9')),
                height=400, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No data for behavioral profile.")

    with col2:
        st.write("##### Wealth Distribution")
        st.markdown('<div class="section-note">Wealth tier breakdown for this persona.</div>',
                    unsafe_allow_html=True)
        if not segment_data.empty:
            wealth_dist = segment_data['wealth_segment'].value_counts()
            fig = px.pie(wealth_dist, values=wealth_dist.values, names=wealth_dist.index,
                         hole=0.45,
                         color_discrete_sequence=['#7ee8fa','#80ff72','#f472b6','#fb923c'])
            fig.update_traces(textposition='inside', textinfo='percent+label',
                              textfont=dict(size=11, color='#1e293b'),
                              marker=dict(line=dict(color='#0d1117', width=2)))
            fig.update_layout(**PLOTLY_DARK, height=400,
                              margin=dict(l=20, r=20, t=40, b=20),
                              legend=DARK_LEGEND)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No data for wealth distribution.")

    col3, col4 = st.columns(2)
    with col3:
        st.write("##### Gender Breakdown")
        gender_dist = segment_data['gender'].value_counts()
        fig_g = px.pie(gender_dist, values=gender_dist.values, names=gender_dist.index,
                       hole=0.45,
                       color_discrete_sequence=['#7ee8fa','#a78bfa','#f472b6','#38bdf8'])
        fig_g.update_traces(textposition='inside', textinfo='percent+label',
                            textfont=dict(size=11, color='#1e293b'),
                            marker=dict(line=dict(color='#0d1117', width=2)))
        fig_g.update_layout(**PLOTLY_DARK, height=350,
                            margin=dict(l=10, r=10, t=30, b=10),
                            legend=DARK_LEGEND)
        st.plotly_chart(fig_g, use_container_width=True)

    st.markdown("---")

    st.markdown('<span class="section-pill">FORECAST</span>', unsafe_allow_html=True)
    st.subheader("Future Spend Forecast")
    st.markdown('<div class="section-note">Predicts average monthly spend per segment '
                'for the next 6 months.</div>', unsafe_allow_html=True)

    cluster_trends = lrfm_data.groupby(
        ['customer_id', 'transaction_date'])['monetary'].sum().reset_index()
    cluster_trends = pd.merge(cluster_trends,
                              customer_clusters[['customer_id', 'persona']], on='customer_id')
    cluster_trends = cluster_trends.groupby(
        ['persona', 'transaction_date'])['monetary'].mean().reset_index()

    personas_to_forecast = sorted(cluster_trends['persona'].dropna().unique())
    forecast_options     = ["All Segments"] + personas_to_forecast
    selected_forecast    = st.selectbox("Select a segment to forecast:",
                                        options=forecast_options)

    all_forecasts  = []
    forecast_store = {}
    history_store  = {}
    prophet_input  = {}

    for persona in personas_to_forecast:
        prophet_df = (
            cluster_trends[cluster_trends['persona'] == persona]
            [['transaction_date', 'monetary']]
            .rename(columns={'transaction_date': 'ds', 'monetary': 'y'})
        )
        if len(prophet_df) > 1:
            try:
                model = Prophet(yearly_seasonality=True,
                                weekly_seasonality=False, daily_seasonality=False)
                model.fit(prophet_df)
                future   = model.make_future_dataframe(periods=6, freq='M')
                forecast = model.predict(future)
                forecast['persona'] = persona
                all_forecasts.append(forecast)
                forecast_store[persona] = forecast
                history_store[persona]  = cluster_trends[
                    cluster_trends['persona'] == persona].copy()
                prophet_input[persona]  = prophet_df.copy()
            except Exception as e:
                st.warning(f"Forecast failed for **{persona}**: {e}")
                continue

    if all_forecasts:
        combined_forecast_df = pd.concat(all_forecasts)
        personas_to_plot = (personas_to_forecast if selected_forecast == "All Segments"
                            else [selected_forecast])
        chart_title = ("6-Month Spend Forecast for All Segments"
                       if selected_forecast == "All Segments"
                       else f"6-Month Spend Forecast — {selected_forecast}")

        fig_forecast = go.Figure()
        for persona in personas_to_plot:
            persona_df = combined_forecast_df[combined_forecast_df['persona'] == persona]
            fig_forecast.add_trace(go.Scatter(
                x=persona_df['ds'], y=persona_df['yhat_upper'],
                mode='lines', line=dict(width=0), showlegend=False))
            fig_forecast.add_trace(go.Scatter(
                x=persona_df['ds'], y=persona_df['yhat_lower'],
                mode='lines', line=dict(width=0), fill='tonexty',
                fillcolor='rgba(173,216,230,0.3)', name='Uncertainty Band', showlegend=False))
            fig_forecast.add_trace(go.Scatter(
                x=persona_df['ds'], y=persona_df['yhat'],
                mode='lines', name=f'Forecast: {persona}'))
            hist_df = cluster_trends[cluster_trends['persona'] == persona]
            fig_forecast.add_trace(go.Scatter(
                x=hist_df['transaction_date'], y=hist_df['monetary'],
                mode='markers', name=f'Actual: {persona}'))

        fig_forecast.update_layout(
            **PLOTLY_DARK,
            title=dict(text=chart_title, font=dict(size=14, color='#e6edf3',
                       family='Syne, sans-serif')),
            xaxis_title="Date", yaxis_title="Avg Monthly Spend ($)",
            height=520,
            legend=dict(orientation='h', yanchor='bottom', y=-0.32,
                        **{k: v for k, v in DARK_LEGEND.items() if k != 'font'},
                        font=dict(color='#c9d1d9')))
        st.plotly_chart(fig_forecast, use_container_width=True)

        st.markdown("""
        **How to read this chart:**
        - **Dots** = actual historical average spend for the group.
        - **Solid line** = model's predicted future spending.
        - **Shaded area** = uncertainty range (best-case to worst-case).
        """)
        st.markdown("---")
        st.markdown('<span class="section-pill">DIAGNOSTICS</span>', unsafe_allow_html=True)
        st.subheader("🩺 Forecast Health Report & Fix Comparisons")
        st.markdown(
            '<div class="section-note">'
            'Every segment is automatically diagnosed. Issues are colour-coded: '
            '<b style="color:#e11d48">🔴 Critical</b> = act immediately · '
            '<b style="color:#d97706">🟡 Warning</b> = monitor and plan · '
            '<b style="color:#059669">🟢 Healthy</b> = no action needed.<br>'
            'For every problem detected, a <b>fixed forecast is automatically generated '
            'and shown side-by-side</b> with the original so you can see exactly '
            'what changes after the fix is applied.'
            '</div>', unsafe_allow_html=True)

        summary_rows     = []
        all_issues_store = {}
        all_fixed_store  = {}

        for persona in personas_to_forecast:
            if persona not in forecast_store:
                continue
            hist_df  = history_store[persona]
            fc_df    = forecast_store[persona]
            issues   = analyse_forecast_health(persona, hist_df, fc_df)
            all_issues_store[persona] = issues

            severities = [i['severity'] for i in issues]
            top_sev    = ('critical' if 'critical' in severities
                          else 'warning' if 'warning' in severities else 'ok')
            badge_map  = {'critical': '🔴 Critical',
                          'warning':  '🟡 Warning',
                          'ok':       '🟢 Healthy'}
            n_issues   = len([i for i in issues if i['severity'] != 'ok'])

            fixed_fc, fix_desc = build_fixed_forecast(prophet_input[persona], issues)
            all_fixed_store[persona] = (fixed_fc, fix_desc)

            summary_rows.append({
                'Segment':      persona,
                'Status':       badge_map[top_sev],
                'Issues Found': n_issues if n_issues > 0 else '—',
                'Fix Applied':  '✅ Yes' if fixed_fc is not None else '⚠️ Failed',
            })

        st.dataframe(pd.DataFrame(summary_rows),
                     use_container_width=True, hide_index=True)
        st.markdown("<br>", unsafe_allow_html=True)

        for persona in personas_to_forecast:
            if persona not in all_issues_store:
                continue

            issues     = all_issues_store[persona]
            severities = [i['severity'] for i in issues]
            top_sev    = ('critical' if 'critical' in severities
                          else 'warning' if 'warning' in severities else 'ok')
            icon       = {'critical': '🔴', 'warning': '🟡', 'ok': '🟢'}[top_sev]

            with st.expander(f"{icon}  {persona}", expanded=(top_sev == 'critical')):

                render_health_cards(issues)

                fixed_fc, fix_desc = all_fixed_store.get(persona, (None, []))

                st.markdown("---")
                st.markdown("#### 📊 Before vs After Fix — Forecast Comparison")

                if fixed_fc is not None:
                    hist_df  = history_store[persona]
                    orig_fc  = forecast_store[persona]

                    st.markdown(
                        '<div class="comparison-note">'
                        '<b>Fixes applied to the right chart:</b><br>'
                        + '<br>'.join(f'• {d}' for d in fix_desc)
                        + '</div>', unsafe_allow_html=True)

                    left_col, right_col = st.columns(2)

                    with left_col:
                        st.markdown(
                            '<div class="chart-label-before">'
                            '⚠️ BEFORE — Original Forecast (with issues)'
                            '</div>', unsafe_allow_html=True)
                        fig_before = build_forecast_figure(
                            hist_df, orig_fc, persona,
                            title_prefix="Original",
                            line_color="#e11d48",
                            band_color="rgba(252,165,165,0.25)")
                        st.plotly_chart(fig_before, use_container_width=True)

                    with right_col:
                        st.markdown(
                            '<div class="chart-label-after">'
                            '✅ AFTER — Fixed Forecast (corrections applied)'
                            '</div>', unsafe_allow_html=True)
                        fig_after = build_forecast_figure(
                            hist_df, fixed_fc, persona,
                            title_prefix="Fixed",
                            line_color="#059669",
                            band_color="rgba(134,239,172,0.25)")
                        st.plotly_chart(fig_after, use_container_width=True)

                    cutoff      = hist_df['transaction_date'].max()
                    orig_future = orig_fc[orig_fc['ds'] > cutoff]
                    fix_future  = fixed_fc[fixed_fc['ds'] > cutoff]

                    n_periods = min(len(orig_future), len(fix_future))
                    if n_periods > 0:
                        orig_total = float(orig_future['yhat'].iloc[:n_periods].sum())
                        fix_total  = float(fix_future['yhat'].iloc[:n_periods].sum())
                        orig_end   = float(orig_future['yhat'].iloc[n_periods - 1])
                        fix_end    = float(fix_future['yhat'].iloc[n_periods - 1])
                        orig_neg   = int((orig_future['yhat'].iloc[:n_periods] < 0).sum())
                        fix_neg    = int((fix_future['yhat'].iloc[:n_periods] < 0).sum())

                        orig_band  = float(
                            (orig_future['yhat_upper'] - orig_future['yhat_lower'])
                            .iloc[:n_periods].mean())
                        fix_band   = float(
                            (fix_future['yhat_upper'] - fix_future['yhat_lower'])
                            .iloc[:n_periods].mean())

                        st.markdown('<span class="section-pill">IMPACT SUMMARY</span>', unsafe_allow_html=True)
                        st.markdown("##### 📈 What the Fix Changed")
                        m1, m2, m3, m4 = st.columns(4)

                        rev_delta = fix_total - orig_total
                        rev_sign  = "+" if rev_delta >= 0 else ""
                        m1.metric(
                            label="Total Forecast Revenue",
                            value=f"${fix_total:,.0f}",
                            delta=f"{rev_sign}${rev_delta:,.0f} vs original",
                            delta_color="normal")

                        end_delta = fix_end - orig_end
                        end_sign  = "+" if end_delta >= 0 else ""
                        m2.metric(
                            label="End-of-Period Spend",
                            value=f"${fix_end:,.0f}",
                            delta=f"{end_sign}${end_delta:,.0f} vs original",
                            delta_color="normal")

                        band_delta = fix_band - orig_band
                        band_sign  = "+" if band_delta >= 0 else ""
                        m3.metric(
                            label="Avg Uncertainty Band",
                            value=f"${fix_band:,.0f}",
                            delta=f"{band_sign}${band_delta:,.0f} vs original",
                            delta_color="inverse")

                        

                       # ── What-If Simulation ─────────────────────────────────
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown('<span class="section-pill">SIMULATION</span>', unsafe_allow_html=True)
                    st.markdown("##### 🎯 What-If Sales Simulator")
                    st.markdown(
                        '<div class="comparison-note">'
                        '<b>Demonstrate to the board how targeted interventions prevent future drops.</b><br>'
                        'Adjust the monthly sales targets below and see how injecting those values '
                        'into the forecast changes the projected trajectory — stopping dips before they happen.'
                        '</div>', unsafe_allow_html=True)

                    future_rows = fix_future.iloc[:n_periods].copy()
                    future_dates = future_rows['ds'].dt.strftime('%b %Y').tolist()
                    future_yhats = future_rows['yhat'].tolist()

                    # Compute bounds FIRST so defaults can be clamped correctly
                    yhat_min = 0.0
                    yhat_max = max(float(fix_future['yhat_upper'].max()) * 1.6, 100.0)

                    # Build per-month current values: use session_state if set, else forecast default
                    current_vals = {}
                    for mth, base_val in zip(future_dates, future_yhats):
                        wkey = f"slider_{persona}_{mth}"
                        if wkey in st.session_state:
                            current_vals[mth] = float(st.session_state[wkey])
                        else:
                            current_vals[mth] = float(max(yhat_min, min(yhat_max, round(base_val, 0))))

                    n_cols = min(n_periods, 3)
                    slider_cols = st.columns(n_cols)
                    for idx, mth in enumerate(future_dates):
                        current_vals[mth] = slider_cols[idx % n_cols].slider(
                            label=f"📅 {mth}",
                            min_value=yhat_min,
                            max_value=yhat_max,
                            value=current_vals[mth],
                            step=50.0,
                            key=f"slider_{persona}_{mth}",
                            format="$%.0f"
                        )

                    sim_yhats = [current_vals[mth] for mth in future_dates]

                    # Recalculate bands proportionally
                    band_widths = (future_rows['yhat_upper'] - future_rows['yhat_lower']).tolist()
                    sim_upper = [v + bw * 0.5 for v, bw in zip(sim_yhats, band_widths)]
                    sim_lower = [max(0, v - bw * 0.5) for v, bw in zip(sim_yhats, band_widths)]

                    fig_sim = go.Figure()

                    # Original fixed forecast (dim reference line)
                    fig_sim.add_trace(go.Scatter(
                        x=fix_future['ds'].tolist(),
                        y=fix_future['yhat'].tolist(),
                        mode='lines',
                        name='Fixed Forecast (reference)',
                        line=dict(color='rgba(5,150,105,0.35)', width=1.5, dash='dot'),
                        hovertemplate='Reference: $%{y:,.0f}<extra></extra>'
                    ))

                    # Simulated band
                    fig_sim.add_trace(go.Scatter(
                        x=future_rows['ds'].tolist(),
                        y=sim_upper,
                        mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip'
                    ))
                    fig_sim.add_trace(go.Scatter(
                        x=future_rows['ds'].tolist(),
                        y=sim_lower,
                        mode='lines', line=dict(width=0),
                        fill='tonexty', fillcolor='rgba(250,204,21,0.15)',
                        name='Simulated Band', showlegend=True,
                        hovertemplate='Lower: $%{y:,.0f}<extra></extra>'
                    ))

                    # Simulated forecast line
                    fig_sim.add_trace(go.Scatter(
                        x=future_rows['ds'].tolist(),
                        y=sim_yhats,
                        mode='lines+markers',
                        name='Simulated Forecast',
                        line=dict(color='#facc15', width=2.5),
                        marker=dict(color='#facc15', size=9, symbol='circle',
                                    line=dict(color='#0d1117', width=2)),
                        hovertemplate='Simulated: $%{y:,.0f}<extra></extra>'
                    ))

                    # Historical actuals
                    fig_sim.add_trace(go.Scatter(
                        x=hist_df['transaction_date'],
                        y=hist_df['monetary'],
                        mode='markers', name='Historical Actual',
                        marker=dict(color='#475569', size=7),
                        hovertemplate='Actual: $%{y:,.0f}<extra></extra>'
                    ))

                    # Cutoff line
                    fig_sim.add_vline(
                        x=cutoff.timestamp() * 1000,
                        line=dict(color='#94a3b8', dash='dash', width=1.5),
                        annotation_text="Forecast Start",
                        annotation_position="top right",
                        annotation_font_color="#94a3b8"
                    )

                    # Annotate drop-prevention zones (months where sim > fixed reference)
                    for i, (ds, sv, rv) in enumerate(zip(future_rows['ds'].tolist(), sim_yhats, fix_future['yhat'].tolist())):
                        diff = sv - rv
                        if diff > 50:
                            fig_sim.add_annotation(
                                x=ds, y=sv,
                                text=f"+${diff:,.0f}",
                                showarrow=True, arrowhead=2,
                                arrowcolor='#facc15', font=dict(color='#facc15', size=10),
                                ay=-30, ax=0
                            )

                    fig_sim.update_layout(
                        **PLOTLY_DARK,
                        title=dict(
                            text=f"What-If Simulation — {persona}",
                            font=dict(size=13, color='#e6edf3', family='Syne, sans-serif')),
                        xaxis_title="Date",
                        yaxis_title="Avg Monthly Spend ($)",
                        height=420,
                        legend=dict(orientation='h', yanchor='bottom', y=-0.38,
                                    font=dict(size=10, color='#c9d1d9'),
                                    bgcolor='rgba(22,27,34,0.9)', bordercolor='#30363d', borderwidth=1),
                        margin=dict(t=50, b=10, l=10, r=10),
                        hovermode='x unified'
                    )

                    st.markdown(
                        '<div class="chart-label-after" style="border-color:rgba(250,204,21,0.4);'
                        'background:rgba(250,204,21,0.08);color:#fde68a;">'
                        '🎯 SIMULATION — Adjust sliders above to model intervention scenarios'
                        '</div>', unsafe_allow_html=True)
                    st.plotly_chart(fig_sim, use_container_width=True)

                    # Simulation KPI delta
                    sim_total  = sum(sim_yhats)
                    fix_t      = float(fix_future['yhat'].iloc[:n_periods].sum())
                    sim_delta  = sim_total - fix_t
                    sim_sign   = "+" if sim_delta >= 0 else ""
                    sim_neg    = sum(1 for v in sim_yhats if v < 0)
                    fix_neg2   = int((fix_future['yhat'].iloc[:n_periods] < 0).sum())
                    neg_diff   = fix_neg2 - sim_neg

                    sa, sb, sc = st.columns(3)
                    sa.metric("Simulated Total Revenue", f"${sim_total:,.0f}",
                              delta=f"{sim_sign}${sim_delta:,.0f} vs fixed forecast",
                              delta_color="normal")
                    sb.metric("Projected End-Month Spend", f"${sim_yhats[-1]:,.0f}",
                              delta=f"{'+'if sim_yhats[-1]-fix_future['yhat'].iloc[n_periods-1]>=0 else ''}${sim_yhats[-1]-float(fix_future['yhat'].iloc[n_periods-1]):,.0f} vs fixed",
                              delta_color="normal")
                   

                    if st.button(f"🔄 Reset to Fixed Forecast Defaults", key=f"reset_{persona}"):
                        for mth, base_val in zip(future_dates, future_yhats):
                            st.session_state[f"slider_{persona}_{mth}"] = float(round(base_val, 0))
                        st.rerun()

                else:
                    st.warning(
                        "Fixed forecast could not be generated for this segment. "
                        "Please check the fix description above for manual steps.")

    else:
        st.warning("Not enough data to generate forecasts.")

    st.markdown("---")
    st.markdown('<span class="section-pill">SECTION 03</span>', unsafe_allow_html=True)
    st.header("Project Methodology")
    st.markdown("This project uses an advanced, time-series approach to customer segmentation.")

    st.subheader("1. What is Dynamic Segmentation?")
    st.markdown("""
    Traditional segmentation takes a single snapshot (photograph). Dynamic Segmentation
    analyzes behavior over time (movie) — catching shifts like a loyal customer becoming
    less active, which a static model completely misses.
    """)

    st.subheader("2. The LRFM Model")
    st.markdown("""
    Monthly behavioral fingerprint per customer:
    - **(L) Length** — loyalty tenure · **(R) Recency** — current engagement
    - **(F) Frequency** — purchasing habit · **(M) Monetary** — direct value
    """)

    st.subheader("3. Time-Series Clustering Algorithm")
    st.markdown("""
    **TimeSeries K-Means** groups customers by LRFM trajectory similarity.
    - **Euclidean** — fast, direct · **DTW** — accurate, finds shifted patterns
    """)

    st.subheader("4. The Forecasting Model")
    st.markdown("""
    **Prophet** (Meta) predicts 6-month segment spend with uncertainty intervals.
    The **Forecast Health Engine** automatically detects 8 types of forecast problems
    and generates a corrected forecast for visual comparison.
    """)