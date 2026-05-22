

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

# --- Page Configuration ---
st.set_page_config(
    page_title="Prophet Analysis Solutions",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Minimal style tweaks ---
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    [data-testid="metric-container"] {
        background: #f0f2f6;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        border-left: 4px solid #4f46e5;
    }
    .section-note {
        background: #eef2ff;
        border-left: 4px solid #6366f1;
        padding: 0.6rem 1rem;
        border-radius: 6px;
        font-size: 0.9rem;
        color: #374151;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# --- Persona name pool (dynamic based on k) ---
PERSONA_POOL = {
    0: "🌟 Loyal Champions",
    1: "⏳ At-Risk Sleepers",
    2: "👍 Steady Supporters",
    3: "🌱 New Potentials",
    4: "💎 High-Value Occasional",
    5: "📉 Low-Value Churning",
    6: "💬 Engaged but Low-Spend",
    7: "🚀 High-Potential Newbies"
}

# =========================================================
# STABILIZATION STRATEGY ENGINE  (v6)
# Key fix: detect_declining_segments() now uses % change between
# the first-half avg and second-half avg of the forecast window.
# A segment is ONLY flagged if the drop is > DECLINE_THRESHOLD_PCT.
# Stable / growing segments are completely skipped — no output at all.
# No UI / layout changes — only backend logic is updated.
# =========================================================

# ---------- LRFM thresholds (retail-mart context) ----------
HIGH_RECENCY_DAYS = 60    # days since last store visit → inactive
LOW_FREQUENCY     = 2     # avg monthly trips → weak routine
LOW_MONETARY      = 500   # avg monthly spend ($) → small basket
HIGH_MONETARY     = 1500  # avg monthly spend ($) → premium customer
HIGH_FREQUENCY    = 5     # avg monthly trips → frequent buyer
SHORT_TENURE      = 90    # days as customer → still onboarding

# ---------- Decline detection thresholds ----------
DECLINE_THRESHOLD_PCT = -5.0    # % change; only flag if drop exceeds this
SHARP_DECLINE_PCT     = -20.0   # % change; classify as Sharp if worse than this


def _pct_change(early_avg: float, late_avg: float) -> float:
    """Returns % change from early_avg to late_avg. Returns 0 if early_avg is zero."""
    if early_avg == 0:
        return 0.0
    return ((late_avg - early_avg) / abs(early_avg)) * 100.0


def detect_declining_segments(combined_forecast_df: pd.DataFrame, forecast_periods: int = 6) -> dict:
    """
    Strictly detects segments with a REAL declining trend in the Prophet forecast.

    Method:
      1. Isolate the future forecast window (last `forecast_periods` rows per persona).
      2. Split into first-half and second-half.
      3. Compute % change between their averages.
      4. ONLY include the segment if pct_change < DECLINE_THRESHOLD_PCT (default −5%).
         Everything else is silently skipped — no output, no card, no message.

    Returns:
        {
            persona_name: {
                "pct_change": float,   # e.g. −18.4
                "severity":   str,     # "Sharp Decline" | "Gradual Decline"
            }
        }
    """
    results   = {}
    sorted_df = combined_forecast_df.sort_values("ds")

    for persona, grp in sorted_df.groupby("persona"):
        # Take only the future forecast window
        forecast_tail = grp.tail(forecast_periods)["yhat"].values
        if len(forecast_tail) < 2:
            continue

        mid        = len(forecast_tail) // 2
        early_avg  = float(np.mean(forecast_tail[:mid]))
        late_avg   = float(np.mean(forecast_tail[mid:]))
        pct_change = _pct_change(early_avg, late_avg)

        # STRICT GATE: only flag if drop is meaningful
        if pct_change >= DECLINE_THRESHOLD_PCT:
            continue   # stable or growing → skip entirely

        severity = "Sharp Decline" if pct_change <= SHARP_DECLINE_PCT else "Gradual Decline"
        results[persona] = {
            "pct_change": round(pct_change, 1),
            "severity":   severity,
        }

    return results   # { persona: { pct_change, severity } }


def generate_general_suggestions(declining_map: dict, lrfm_per_persona: pd.DataFrame) -> list:
    """
    Aggregates LRFM signals across ALL declining segments and returns a single
    unified list of general retail stabilization suggestions.

    Logic:
      - Counts how many declining segments exhibit each LRFM problem signal.
      - Adds a suggestion to the output list only if at least one declining
        segment shows that signal. No duplicates, no per-segment repetition.

    Returns: list of suggestion strings (max ~6).
    """
    # Collect LRFM averages for declining segments only
    declining_personas = list(declining_map.keys())
    if lrfm_per_persona.empty or not declining_personas:
        return []

    subset = lrfm_per_persona.loc[
        lrfm_per_persona.index.intersection(declining_personas)
    ]
    if subset.empty:
        return []

    suggestions = []

    high_recency  = (subset["recency"]   > HIGH_RECENCY_DAYS).any()
    low_freq      = (subset["frequency"] < LOW_FREQUENCY).any()
    low_monetary  = (subset["monetary"]  < LOW_MONETARY).any()
    high_monetary = (subset["monetary"]  >= HIGH_MONETARY).any()
    short_tenure  = (subset["length"]    < SHORT_TENURE).any()
    any_sharp     = any(v["severity"] == "Sharp Decline" for v in declining_map.values())

    if high_recency:
        suggestions.append(
            "📲 **Re-activate inactive customers** — send a time-limited push notification "
            "or SMS with a discount on their most-purchased category to trigger a return visit."
        )
        if any_sharp:
            suggestions.append(
                "🚨 **Emergency re-engagement for sharp decliners** — offer a pre-packed "
                "'Essential Grocery Bundle' at a flat 20–25% off to remove decision friction "
                "and drive immediate footfall."
            )

    if low_freq:
        suggestions.append(
            "🗓️ **Build a repeat-purchase routine** — introduce a weekly 'Grocery Subscription' "
            "for staples (rice, oil, dal) or a 'Visit 3× this month, earn a free item' stamp card."
        )

    if low_monetary:
        suggestions.append(
            "🛒 **Grow basket size at checkout** — place cross-sell displays (snacks, beverages, "
            "personal care) at billing counters and run 'Add ₹200 more, save ₹30' threshold offers."
        )

    if high_monetary:
        suggestions.append(
            "👑 **Protect premium customers** — enrol high-spend shoppers in an exclusive cashback "
            "loyalty tier with monthly spend milestones and early access to new product launches."
        )

    if short_tenure:
        suggestions.append(
            "🚀 **Accelerate onboarding for new customers** — run a 90-day milestone reward "
            "journey (visits 2, 5, 10) with a free-item incentive at each step to build habit early."
        )

    # Always-on general stabilization action
    suggestions.append(
        "📅 **Run consistent weekly promotions** — a predictable 'Weekly Essentials Deal' "
        "across declining segments creates a reliable value anchor that stabilises visit rhythm."
    )

    return suggestions


def build_drop_annotations(
    declining_map: dict,
    plot_forecast_df: pd.DataFrame,
    lrfm_per_persona: pd.DataFrame,
) -> list:
    """
    For each declining segment, finds the single lowest forecast point and
    returns a Plotly annotation dict pinned to that point.

    The annotation text is a 1-line LRFM-derived reason, chosen by comparing
    the segment's LRFM values against the defined thresholds.
    """
    ANNOTATION_COLORS = {
        "Sharp Decline":   "#ef4444",   # red
        "Gradual Decline": "#f59e0b",   # amber
    }

    annotations = []

    for persona, meta in declining_map.items():
        severity   = meta["severity"]
        pct_change = meta["pct_change"]

        # Get the clipped forecast rows for this persona
        pf = plot_forecast_df[plot_forecast_df["persona"] == persona].sort_values("ds")
        if pf.empty:
            continue

        # Pin annotation to the month with the lowest yhat in the future window
        future_pf  = pf.tail(6)
        min_idx    = future_pf["yhat"].idxmin()
        min_row    = future_pf.loc[min_idx]
        pin_x      = min_row["ds"]
        pin_y      = min_row["yhat"]

        # Derive reason from LRFM
        reason = _drop_reason(persona, meta, lrfm_per_persona)

        color = ANNOTATION_COLORS.get(severity, "#94a3b8")
        short_name = persona.split(" ", 1)[-1]   # strip leading emoji

        annotations.append(dict(
            x          = pin_x,
            y          = pin_y,
            xref       = "x",
            yref       = "y",
            text       = f"<b>{short_name}</b><br>{pct_change:+.1f}%<br><i>{reason}</i>",
            showarrow  = True,
            arrowhead  = 2,
            arrowsize  = 1,
            arrowwidth = 1.5,
            arrowcolor = color,
            ax         = 0,
            ay         = -60,
            bgcolor    = "rgba(15,15,15,0.82)",
            bordercolor= color,
            borderwidth= 1.5,
            borderpad  = 4,
            font       = dict(size=11, color=color),
            align      = "left",
        ))

    return annotations


def _drop_reason(persona: str, meta: dict, lrfm_per_persona: pd.DataFrame) -> str:
    """
    Returns a short 1-line reason string derived from LRFM signals.
    Falls back to severity + persona-name heuristics if no LRFM row exists.
    """
    if persona not in lrfm_per_persona.index:
        return "Spend declining — LRFM data unavailable"

    row       = lrfm_per_persona.loc[persona]
    recency   = float(row.get("recency",   0))
    frequency = float(row.get("frequency", 0))
    monetary  = float(row.get("monetary",  0))
    length    = float(row.get("length",    0))
    severity  = meta["severity"]

    # Priority waterfall — first matching condition wins
    if monetary >= HIGH_MONETARY and severity == "Sharp Decline":
        return "Premium buyers losing interest — loyalty risk"
    if monetary >= HIGH_MONETARY:
        return "High-spenders reducing basket — assortment fatigue"
    if recency > HIGH_RECENCY_DAYS and severity == "Sharp Decline":
        return f"Customers inactive {recency:.0f}d — near churn"
    if recency > HIGH_RECENCY_DAYS:
        return f"Rising inactivity ({recency:.0f}d gap) — engagement falling"
    if frequency < LOW_FREQUENCY and monetary < LOW_MONETARY:
        return "Low visits + small basket — weak buying habit"
    if frequency < LOW_FREQUENCY:
        return f"Only {frequency:.1f} trips/mo — routine not established"
    if monetary < LOW_MONETARY:
        return "Frequent visits but small baskets — upsell gap"
    if length < SHORT_TENURE:
        return f"New customers ({length:.0f}d tenure) disengaging early"

    # Persona-name fallback
    name = persona.lower()
    if "risk" in name or "sleep" in name:
        return "Dormant shoppers approaching churn threshold"
    if "potential" in name or "new" in name:
        return "Early-stage buyers not converting to habit"
    if "champion" in name or "loyal" in name or "steady" in name:
        return "Loyal segment showing spend fatigue"
    return "Forecast trend declining — monitor closely"


# =========================================================
# END OF STABILIZATION ENGINE
# =========================================================


# --- Helper Functions (Cached for performance) ---

@st.cache_data
def load_and_prepare_data():
    """Loads, merges, and prepares the LRFM time-series data."""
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

    abt = master_df[['customer_id', 'transaction_date', 'list_price', 'gender', 'wealth_segment', 'state', 'Age']].copy()
    abt = abt.rename(columns={'list_price': 'monetary_value'})
    abt.dropna(subset=['customer_id', 'transaction_date', 'monetary_value'], inplace=True)
    abt['customer_id'] = abt['customer_id'].astype(int)

    abt_indexed = abt.set_index('transaction_date')
    time_series_df = abt_indexed.groupby('customer_id').resample('M').agg(
        frequency=('customer_id', 'size'),
        monetary=('monetary_value', 'sum')
    ).reset_index()
    time_series_df[['frequency', 'monetary']] = time_series_df[['frequency', 'monetary']].fillna(0)

    first_purchase = abt.groupby('customer_id')['transaction_date'].min().reset_index()
    first_purchase.rename(columns={'transaction_date': 'first_purchase_date'}, inplace=True)

    abt['transaction_month'] = abt['transaction_date'].dt.to_period('M').dt.start_time
    last_purchase_in_period = abt.groupby(['customer_id', 'transaction_month'])['transaction_date'].max().reset_index()
    last_purchase_in_period.rename(columns={
        'transaction_date': 'last_purchase_date',
        'transaction_month': 'transaction_date'
    }, inplace=True)

    ts_final = pd.merge(time_series_df, first_purchase, on='customer_id', how='left')
    ts_final = pd.merge(ts_final, last_purchase_in_period, on=['customer_id', 'transaction_date'], how='left')
    ts_final['last_purchase_date'] = ts_final.groupby('customer_id')['last_purchase_date'].ffill()
    ts_final['length']  = (ts_final['last_purchase_date'] - ts_final['first_purchase_date']).dt.days
    ts_final['recency'] = (ts_final['transaction_date'].dt.to_period('M').dt.end_time - ts_final['last_purchase_date']).dt.days
    ts_final.fillna(0, inplace=True)

    features = ['length', 'recency', 'frequency', 'monetary']
    final_lrfm_df = ts_final[['customer_id', 'transaction_date'] + features]

    return final_lrfm_df, abt, (transactions_df, demographics_df, address_df)


@st.cache_data
def run_clustering(lrfm_df, k, metric):
    """Performs time-series clustering on the LRFM data."""
    features   = ['length', 'recency', 'frequency', 'monetary']
    pivoted_df = lrfm_df.pivot(index='customer_id', columns='transaction_date', values=features)
    pivoted_df.fillna(0, inplace=True)

    data_array  = pivoted_df.values.reshape(len(pivoted_df.index), -1, len(features))
    scaler      = TimeSeriesScalerMinMax()
    scaled_data = scaler.fit_transform(data_array)

    model  = TimeSeriesKMeans(n_clusters=k, metric=metric, max_iter=5, random_state=42, n_jobs=-1)
    labels = model.fit_predict(scaled_data)

    flat_data = scaled_data.reshape(scaled_data.shape[0], -1)
    sil_score = silhouette_score(flat_data, labels)

    customer_clusters = pd.DataFrame({'customer_id': pivoted_df.index, 'cluster': labels})
    return customer_clusters, sil_score


# --- Main App ---

st.title("📊 Dynamic Customer Segmentation Dashboard")
st.markdown("An interactive tool to explore customer behavior over time, identify key segments, and forecast future trends.")

# Load data
lrfm_data, demographic_data, raw_data = load_and_prepare_data()

if lrfm_data is not None:

    # --- Sidebar ---
    st.sidebar.header("Dashboard Settings")

    k_clusters = st.sidebar.slider(
        "1. Select number of clusters (k):", min_value=2, max_value=8, value=4,
        help="Choose how many customer segments you want to identify."
    )

    metric_choice = st.sidebar.radio(
        "2. Choose a clustering algorithm:",
        ('Euclidean (Fast)', 'DTW (Accurate, but slow)'),
        help="Euclidean is fast. DTW is more accurate for time-series patterns but can take several minutes."
    )
    metric = 'euclidean' if metric_choice == 'Euclidean (Fast)' else 'dtw'

    if metric == 'dtw':
        st.sidebar.warning("⚠️ DTW can take several minutes on large datasets.")

    # --- Run Clustering ---
    with st.spinner(f"Running clustering with k={k_clusters}, metric='{metric}'..."):
        customer_clusters, sil_score = run_clustering(lrfm_data, k_clusters, metric)

    cluster_personas = {i: PERSONA_POOL[i] for i in range(k_clusters)}
    customer_clusters['persona'] = customer_clusters['cluster'].map(cluster_personas)

    # --- Merge Steady Supporters + Loyal Champions into one combined segment ---
    # Applied immediately after persona mapping so ALL downstream logic
    # (LRFM table, distribution chart, deep-dive, forecasting, suggestions)
    # sees only the merged label — no further changes needed anywhere else.
    MERGE_INTO = "🌟 Loyal & Steady Champions"
    MERGE_FROM = {"🌟 Loyal Champions", "👍 Steady Supporters"}
    customer_clusters['persona'] = customer_clusters['persona'].replace(
        {p: MERGE_INTO for p in MERGE_FROM}
    )

    analysis_df = pd.merge(demographic_data, customer_clusters[['customer_id', 'cluster', 'persona']], on='customer_id')

    score_color = "🟢" if sil_score > 0.35 else "🟡" if sil_score > 0.2 else "🔴"
    st.sidebar.markdown(f"**Cluster Quality Score:** {score_color} `{sil_score:.3f}`")
    st.sidebar.caption("🟢 Good (>0.35) · 🟡 Fair (0.2–0.35) · 🔴 Weak (<0.2)")

    enriched_export = pd.merge(
        lrfm_data.groupby('customer_id')[['length', 'recency', 'frequency', 'monetary']].mean().reset_index(),
        customer_clusters[['customer_id', 'cluster', 'persona']],
        on='customer_id'
    )
    st.sidebar.markdown("---")
    st.sidebar.download_button(
        label="⬇️ Download Cluster Results",
        data=customer_clusters.to_csv(index=False),
        file_name="customer_clusters.csv",
        mime="text/csv"
    )
    st.sidebar.download_button(
        label="⬇️ Download Full LRFM Table",
        data=enriched_export.to_csv(index=False),
        file_name="customer_enriched_lrfm.csv",
        mime="text/csv"
    )

    # =========================================================
    # SECTION 1: ABOUT THE DATA
    # =========================================================
    st.markdown("---")
    st.header("About the Source Data")
    st.markdown("""
    This application is powered by three separate datasets, which are cleaned and merged to create the analytical model.
    The data covers transactions and customer information for the year 2017. Below is a small sample from each source file to provide context.
    """)

    st.subheader("1. Transactions Dataset")
    st.markdown("Individual transaction records including customer ID, date, and purchase price — the core data for calculating spending habits.")
    st.dataframe(raw_data[0].head(), use_container_width=True)

    st.subheader("2. Customer Demographics Dataset")
    st.markdown("Demographic information per customer: gender, age, and wealth segment — used to enrich the final customer groups.")
    st.dataframe(raw_data[1].head(), use_container_width=True)

    st.subheader("3. Customer Address Dataset")
    st.markdown("Address information enabling geographic distribution analysis across customer segments.")
    st.dataframe(raw_data[2].head(), use_container_width=True)

    # =========================================================
    # SECTION 2: THE DASHBOARD
    # =========================================================
    st.markdown("---")
    st.header("Interactive Dashboard")

    # --- Overall Business Performance KPIs ---
    st.subheader("Overall Business Performance")
    st.markdown('<div class="section-note">High-level snapshot of business health — total scale, customer base size, and average transaction value.</div>', unsafe_allow_html=True)

    total_revenue      = analysis_df['monetary_value'].sum()
    total_customers    = analysis_df['customer_id'].nunique()
    total_transactions = len(raw_data[0])

    with st.container():
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Revenue",           f"${total_revenue:,.0f}",                      help="Total value of all approved transactions.")
        col2.metric("Total Customers",          f"{total_customers:,}",                        help="Unique customers with at least one purchase.")
        col3.metric("Avg. Revenue / Customer", f"${total_revenue/total_customers:,.2f}",       help="Average value each customer brings (ARPC).")
        col4.metric("Avg. Order Value",        f"${total_revenue/total_transactions:,.2f}",    help="Average value of a single transaction (AOV).")

    st.markdown("---")

    # --- Cluster Overview Table ---
    st.subheader("Cluster Overview — LRFM Averages")
    st.markdown('<div class="section-note">Compare all clusters side by side. <b>Higher Monetary + Frequency = more valuable.</b> <b>Higher Recency = customer is drifting away.</b> Highlighted cells make the best and worst performers instantly visible.</div>', unsafe_allow_html=True)

    lrfm_summary = lrfm_data.groupby('customer_id')[['length', 'recency', 'frequency', 'monetary']].mean().reset_index()
    lrfm_summary = pd.merge(lrfm_summary, customer_clusters[['customer_id', 'persona']], on='customer_id')
    cluster_table = lrfm_summary.groupby('persona')[['length', 'recency', 'frequency', 'monetary']].mean().round(1)
    cluster_table.columns = ['Avg Length (days)', 'Avg Recency (days)', 'Avg Frequency', 'Avg Monetary ($)']
    cluster_size  = customer_clusters['persona'].value_counts().rename('# Customers')
    cluster_table = cluster_table.join(cluster_size)
    st.dataframe(
        cluster_table.style
            .background_gradient(cmap='Blues',  subset=['Avg Monetary ($)', 'Avg Frequency'])
            .background_gradient(cmap='Reds_r', subset=['Avg Recency (days)']),
        use_container_width=True
    )

    # --- Cluster Distribution ---
    st.subheader("Customer Distribution Across Segments")
    st.markdown('<div class="section-note">How many customers fall into each group — instantly see which segments are the largest and smallest.</div>', unsafe_allow_html=True)
    cluster_counts = customer_clusters['persona'].value_counts().sort_values(ascending=False)
    fig_dist = px.bar(
        x=cluster_counts.index, y=cluster_counts.values,
        labels={'x': 'Persona', 'y': 'Number of Customers'},
        color=cluster_counts.values,
        color_continuous_scale='Blues',
        text=cluster_counts.values
    )
    fig_dist.update_traces(textposition='outside')
    fig_dist.update_layout(showlegend=False, coloraxis_showscale=False, height=380, margin=dict(t=20, b=10))
    st.plotly_chart(fig_dist, use_container_width=True)

    st.markdown("---")

    # --- Segment Deep-Dive ---
    st.subheader("Customer Segment Deep-Dive")
    st.markdown('<div class="section-note">Select a persona to explore its revenue contribution, behavioral fingerprint, and demographic breakdown.</div>', unsafe_allow_html=True)

    segment_lrfm_avg = lrfm_data.groupby('customer_id').mean(numeric_only=True).reset_index()
    segment_lrfm_avg = pd.merge(segment_lrfm_avg, customer_clusters, on='customer_id')

    persona_options  = sorted(customer_clusters['persona'].dropna().unique())
    selected_persona = st.selectbox("Choose a customer persona to analyze:", options=persona_options)

    segment_data = analysis_df[analysis_df['persona'] == selected_persona]

    if segment_data.empty:
        st.warning("No customers found in this segment. Try a different persona or adjust k.")
        st.stop()

    original_cluster_num = next((key for key, value in cluster_personas.items() if value == selected_persona), 0)
    segment_lrfm_data    = segment_lrfm_avg[segment_lrfm_avg['cluster'] == original_cluster_num]

    st.write(f"#### Profile of: {selected_persona}")
    seg_customers = segment_data['customer_id'].nunique()
    seg_revenue   = segment_data['monetary_value'].sum()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Number of Customers",       f"{seg_customers:,}")
    c2.metric("% of Total Customers",      f"{(seg_customers/total_customers)*100:.1f}%" if total_customers > 0 else "0%")
    c3.metric("Total Revenue from Segment",f"${seg_revenue:,.0f}")
    c4.metric("% of Total Revenue",        f"{(seg_revenue/total_revenue)*100:.1f}%"     if total_revenue   > 0 else "0%")

    col1, col2 = st.columns(2)

    with col1:
        st.write("##### Behavioral Profile (LRFM)")
        st.markdown('<div class="section-note"><b>Purple</b> = this segment · <b>Blue</b> = overall average. Larger shape = more valuable & engaged. A spike toward one axis reveals the group\'s defining trait.</div>', unsafe_allow_html=True)
        if not segment_lrfm_data.empty:
            features_radar = ['length', 'recency', 'frequency', 'monetary']
            scaler = MinMaxScaler()
            scaler.fit(lrfm_summary[features_radar].values)
            avg_all_scaled = scaler.transform(lrfm_summary[features_radar].mean().values.reshape(1, -1))[0]
            avg_seg_scaled = scaler.transform(segment_lrfm_data[features_radar].mean(numeric_only=True).values.reshape(1, -1))[0]
            labels_radar   = ['Length', 'Recency', 'Frequency', 'Monetary']

            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=list(avg_seg_scaled) + [avg_seg_scaled[0]],
                theta=labels_radar + [labels_radar[0]],
                fill='toself', name=selected_persona,
                line=dict(color='#7c3aed'), fillcolor='rgba(124,58,237,0.2)'
            ))
            fig.add_trace(go.Scatterpolar(
                r=list(avg_all_scaled) + [avg_all_scaled[0]],
                theta=labels_radar + [labels_radar[0]],
                fill='toself', name='Overall Average',
                line=dict(color='#2563eb'), fillcolor='rgba(37,99,235,0.1)'
            ))
            fig.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                height=400, margin=dict(l=20, r=20, t=40, b=20)
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No data for behavioral profile.")

    with col2:
        st.write("##### Wealth Distribution")
        st.markdown('<div class="section-note">Wealth tier breakdown for this persona — use this to tailor marketing messages and product recommendations.</div>', unsafe_allow_html=True)
        if not segment_data.empty:
            wealth_dist = segment_data['wealth_segment'].value_counts()
            fig = px.pie(
                wealth_dist, values=wealth_dist.values, names=wealth_dist.index,
                hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            fig.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No data for wealth distribution.")

    col3, col4 = st.columns(2)

    with col3:
        st.write("##### Gender Breakdown")
        gender_dist = segment_data['gender'].value_counts()
        fig_g = px.pie(gender_dist, values=gender_dist.values, names=gender_dist.index, hole=0.4,
                       color_discrete_sequence=px.colors.qualitative.Set2)
        fig_g.update_traces(textposition='inside', textinfo='percent+label')
        fig_g.update_layout(height=350, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig_g, use_container_width=True)

    # with col4:
        # st.write("##### Geographic Distribution")
        # state_counts = segment_data['state'].value_counts()
        # fig_geo = px.bar(
        #     # state_counts, x=state_counts.index, y=state_counts.values,
        #     # labels={'x': 'State', 'y': 'Customers'},
        #     # color=state_counts.values, color_continuous_scale='Teal', text=state_counts.values
        # )
        # fig_geo.update_traces(textposition='outside')
        # fig_geo.update_layout(height=350, coloraxis_showscale=False, margin=dict(t=30, b=10))
        # st.plotly_chart(fig_geo, use_container_width=True)

    st.markdown("---")

    # =========================================================
    # FORECASTING
    # =========================================================
    st.subheader("Future Spend Forecast")
    st.markdown('<div class="section-note">Predicts average monthly spend per segment for the next 6 months — use this to plan proactively for revenue trends across groups.</div>', unsafe_allow_html=True)

    cluster_trends = lrfm_data.groupby(['customer_id', 'transaction_date'])['monetary'].sum().reset_index()
    cluster_trends = pd.merge(cluster_trends, customer_clusters[['customer_id', 'persona']], on='customer_id')
    cluster_trends = cluster_trends.groupby(['persona', 'transaction_date'])['monetary'].mean().reset_index()

    personas_to_forecast = sorted(cluster_trends['persona'].dropna().unique())
    forecast_options     = ["All Segments"] + personas_to_forecast
    selected_forecast    = st.selectbox("Select a segment to forecast:", options=forecast_options)

    all_forecasts = []
    for persona in personas_to_forecast:
        prophet_df = cluster_trends[cluster_trends['persona'] == persona][['transaction_date', 'monetary']].rename(
            columns={'transaction_date': 'ds', 'monetary': 'y'}
        )
        if len(prophet_df) > 1:
            try:
                model  = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
                model.fit(prophet_df)
                future   = model.make_future_dataframe(periods=6, freq='M')
                forecast = model.predict(future)
                forecast['persona'] = persona
                all_forecasts.append(forecast)
            except Exception as e:
                st.warning(f"Forecast failed for **{persona}**: {e}")
                continue

    if all_forecasts:
        combined_forecast_df = pd.concat(all_forecasts)


        actual_vals  = cluster_trends['monetary'].dropna()
        hist_max     = float(actual_vals.max())
        clip_upper   =  hist_max * 1.5    # 50% above historical peak
        clip_lower   = -hist_max * 0.15   # small negative floor (15% of peak)

        # Clip only for plotting — work on a copy so detection is unaffected
        plot_forecast_df = combined_forecast_df.copy()
        for col in ['yhat', 'yhat_upper', 'yhat_lower']:
            plot_forecast_df[col] = plot_forecast_df[col].clip(lower=clip_lower, upper=clip_upper)

        personas_to_plot = personas_to_forecast if selected_forecast == "All Segments" else [selected_forecast]
        chart_title      = (
            "6-Month Spend Forecast for All Segments"
            if selected_forecast == "All Segments"
            else f"6-Month Spend Forecast — {selected_forecast}"
        )

        # Pre-compute declining map + LRFM averages so annotations can be added
        # to the chart immediately — before the stabilization text section below.
        declining_map_for_chart = detect_declining_segments(combined_forecast_df)
        lrfm_per_persona_chart  = (
            lrfm_summary
            .groupby("persona")[["length", "recency", "frequency", "monetary"]]
            .mean()
        )
        drop_annotations = build_drop_annotations(
            declining_map_for_chart, plot_forecast_df, lrfm_per_persona_chart
        ) if declining_map_for_chart else []

        fig_forecast = go.Figure()
        for persona in personas_to_plot:
            persona_df = plot_forecast_df[plot_forecast_df['persona'] == persona]
            fig_forecast.add_trace(go.Scatter(x=persona_df['ds'], y=persona_df['yhat_upper'], mode='lines', line=dict(width=0), showlegend=False))
            fig_forecast.add_trace(go.Scatter(x=persona_df['ds'], y=persona_df['yhat_lower'], mode='lines', line=dict(width=0), fill='tonexty', fillcolor='rgba(173,216,230,0.3)', name='Uncertainty Band', showlegend=False))
            fig_forecast.add_trace(go.Scatter(x=persona_df['ds'], y=persona_df['yhat'], mode='lines', name=f'Forecast: {persona}'))
            hist_df = cluster_trends[cluster_trends['persona'] == persona]
            fig_forecast.add_trace(go.Scatter(x=hist_df['transaction_date'], y=hist_df['monetary'], mode='markers', name=f'Actual: {persona}'))

        fig_forecast.update_layout(
            title=chart_title, xaxis_title="Date", yaxis_title="Average Monthly Spend ($)",
            height=560,
            legend=dict(orientation='h', yanchor='bottom', y=-0.3),
            annotations=drop_annotations,   # ← LRFM-reasoned drop callouts
        )
        st.plotly_chart(fig_forecast, use_container_width=True)

        st.markdown("""
        **How to read this chart:**
        - **Dots** = actual historical average spend for the group.
        - **Solid line** = model's predicted future spending.
        - **Shaded area** = uncertainty range (best-case to worst-case).
        """)

        # =========================================================
        # GENERAL STABILIZATION SUGGESTIONS — Declining Segments Only
        # =========================================================
        declining_map = declining_map_for_chart   # already computed above for annotations

        if declining_map:
            st.markdown("---")
            st.subheader("🛡️ General Stabilization Suggestions")

            # Summary of which segments are declining (informational, no per-segment actions)
            declining_names  = sorted(declining_map.keys())
            severity_labels  = {p: declining_map[p]["severity"] for p in declining_names}
            pct_labels       = {p: declining_map[p]["pct_change"] for p in declining_names}

            badge_map = {"Sharp Decline": "🔴", "Gradual Decline": "🟡"}
            summary_parts = [
                f"{badge_map.get(severity_labels[p], '📉')} **{p}** ({pct_labels[p]:+.1f}%)"
                for p in declining_names
            ]
            st.markdown(
                '<div class="section-note">'
                f"<b>{len(declining_map)}</b> of <b>{len(personas_to_forecast)}</b> segments "
                "show a meaningful declining spend trend (forecast drop &gt; 5%): "
                + " &nbsp;|&nbsp; ".join(summary_parts) +
                ". The actions below apply across all declining segments."
                "</div>",
                unsafe_allow_html=True,
            )

            # Build LRFM averages for declining segments → feed into suggestion engine
            lrfm_per_persona = (
                lrfm_summary
                .groupby("persona")[["length", "recency", "frequency", "monetary"]]
                .mean()
            )

            suggestions = generate_general_suggestions(declining_map, lrfm_per_persona)

            st.markdown("**🛠️ Recommended Actions:**")
            for i, suggestion in enumerate(suggestions, 1):
                st.markdown(f"**{i}.** {suggestion}")


    else:
        st.warning("Not enough data to generate forecasts.")