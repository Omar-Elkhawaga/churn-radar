"""Churn Radar - Credit Card Customer Retention Dashboard (Streamlit)

Run:
    py -m streamlit run app.py

Put BankChurners.csv next to this file (or upload it from the page).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import confusion_matrix
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DATA_FILE = "BankChurners.csv"

st.set_page_config(page_title="Churn Radar", page_icon="💳", layout="wide",
                   initial_sidebar_state="expanded")

# ----------------------------------------------------------------------
# Colours
# ----------------------------------------------------------------------
# One colour identity: shades of the dashboard blue (the names are old, the colours are all blues).
NAVY = "#1B2B48"
TEAL = "#2F4B7C"
SKY = "#4F72B0"
VIOLET = "#2F4B7C"
CORAL = "#4F72B0"
GOLD = "#2F4B7C"
GREEN = "#2FAE66"   # only for "existing / stays"
RED = "#E5484D"     # only for "attrited / leaves"
THEME_KEY = "|".join([NAVY, TEAL, SKY, VIOLET, CORAL, GOLD, GREEN, RED])  # changes -> cache refreshes
COLORS = {"Existing": GREEN, "Attrited": RED}
INCOME_ORDER = ["Less than $40K", "$40K - $60K", "$60K - $80K", "$80K - $120K", "$120K +", "Unknown"]

PALETTE = [(TEAL, TEAL)]

# ----------------------------------------------------------------------
# Look
# ----------------------------------------------------------------------
CSS = """
<style>
/* ---------- page: grey background + one big white rounded panel ---------- */
[data-testid="stAppViewContainer"] { background: #C5CED3; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"], .block-container {
    background: #FFFFFF; border-radius: 28px; padding: 1.8rem 2rem 2.5rem 2rem !important;
    margin: 1rem auto; max-width: calc(100% - 2.4rem) !important;
    box-shadow: 0 10px 30px rgba(20, 30, 50, 0.14); }

/* ---------- sidebar: dark navy, selected item = white pill ---------- */
[data-testid="stSidebar"] { background: #111D31; width: 250px !important; min-width: 250px !important;
    max-width: 250px !important; }
[data-testid="stSidebar"] > div:first-child { width: 250px !important; background: #111D31; }
.logo-row { display: flex; justify-content: center; align-items: center; gap: 16px; font-size: 3rem;
            margin-top: 0.2rem; line-height: 1.1; }
.logo-row .bank { animation: floaty 3.2s ease-in-out infinite; }
.logo-row .card { animation: floaty 3.2s ease-in-out infinite 1.6s; }
@keyframes floaty { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-6px); } }
.brand { text-align: center; color: #FFFFFF; font-weight: 800; font-size: 1.45rem; letter-spacing: 0.5px;
         margin-top: 0.3rem; }
.tagline { text-align: center; color: #8FA0BD; font-size: 0.85rem; margin-bottom: 0.4rem; }
.eng { font-size: 1.02rem; font-weight: 700; color: #BFD0EE; letter-spacing: 0.3px; text-align: center;
       margin: 0.2rem 0 1.3rem 0; }
[data-testid="stSidebar"] [data-testid="stElementContainer"],
[data-testid="stSidebar"] [data-testid="stButton"],
[data-testid="stSidebar"] .stButton { width: 100% !important; margin-bottom: 0.45rem; }
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] [data-testid="stButton"] > button {
    width: 100% !important; min-width: 100% !important; height: 60px !important; min-height: 60px !important;
    max-height: 60px !important; box-sizing: border-box; border-radius: 14px; border: none;
    background: transparent; color: #C8D3E8; justify-content: flex-start; padding-left: 1.1rem;
    transition: all 0.15s ease; }
[data-testid="stSidebar"] .stButton > button p { color: inherit; font-size: 1.05rem; font-weight: 600; margin: 0; }
[data-testid="stSidebar"] .stButton > button:hover { background: rgba(255, 255, 255, 0.09); color: #FFFFFF; }
[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
    background: #FFFFFF; color: #111D31; box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25); }
[data-testid="stSidebar"] .stButton > button[kind="primary"] p,
[data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] p { color: #111D31; font-weight: 800; }

/* ---------- hide the old page while the new one loads ---------- */
[data-stale="true"] { opacity: 0 !important; transition: none !important; }
[data-testid="stMain"] [data-stale="true"] { display: none !important; }

/* ---------- cards ---------- */
[data-testid="stPlotlyChart"] { background: #FFFFFF; border: 1px solid #E6EBF3; border-radius: 18px;
    overflow: hidden; padding: 4px; box-shadow: 0 2px 10px rgba(20, 30, 50, 0.06); }
[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E6EBF3; border-radius: 16px;
    padding: 12px 16px; box-shadow: 0 2px 10px rgba(20, 30, 50, 0.06); }
.banner { background: #111D31; border-radius: 18px; padding: 1rem 1.6rem 0.9rem 1.6rem; }
div[data-testid="stElementContainer"]:has(.banner.pin), .element-container:has(.banner.pin) {
    position: sticky; top: 0; z-index: 900; background: #FFFFFF; padding: 0.4rem 0 0.8rem 0; }
div[data-testid="stElementContainer"]:has(.banner:not(.pin)), .element-container:has(.banner:not(.pin)) {
    padding-bottom: 1rem; }
.prog { height: 5px; background: #24365A; border-radius: 4px; margin-top: 0.8rem; overflow: hidden; }
.prog-fill { height: 100%; width: 0%; background: #6F8FC6; border-radius: 4px; }
.banner h1 { margin: 0; padding: 0; font-size: 1.8rem; color: #FFFFFF; font-weight: 800; }
.banner p { margin: 0.25rem 0 0 0; color: #BFD0EE; font-size: 1.05rem; }
.banner .accent { width: 64px; height: 5px; border-radius: 4px; margin-top: 0.7rem; background: #4F72B0; }
.qbar { color: #16233B; font-weight: 800; font-size: 1rem; padding: 0.55rem 1rem; border-radius: 12px;
        margin-bottom: 0.5rem; min-height: 3.1em; display: flex; align-items: center;
        background: #F3F6FB; border-left: 6px solid var(--c); }
.note { background: #F7F9FC; border-radius: 12px; padding: 0.55rem 0.9rem; margin: 0.45rem 0 0.2rem 0;
        font-size: 0.95rem; color: #2A3B5E; border-left: 5px solid #8FAAD6; }
.dot { display: inline-block; width: 12px; height: 12px; border-radius: 50%; margin-right: 10px; }
.card-w { background: #FFFFFF; border: 1px solid #E6EBF3; border-radius: 18px; padding: 1rem 1.3rem;
          margin-bottom: 0.8rem; box-shadow: 0 2px 10px rgba(20, 30, 50, 0.06); }
.risk { padding: 1.1rem 1.4rem; border-radius: 18px; color: #FFFFFF; margin-top: 0.6rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18); }
.risk h2 { margin: 0; color: #FFFFFF; font-size: 1.7rem; }
.risk p { margin: 0.4rem 0 0 0; color: #FFFFFF; font-size: 1.02rem; }
.sec-title { font-weight: 800; color: #16233B; font-size: 1.15rem; margin: 0 0 0.4rem 0; }
[data-testid="stForm"] { border: none; padding: 0; background: transparent; }
[data-testid="stFormSubmitButton"] button { width: 100%; height: 60px; border: none; border-radius: 16px;
    background: #16233B; box-shadow: 0 6px 16px rgba(22, 35, 59, 0.35); }
[data-testid="stFormSubmitButton"] button p { color: #FFFFFF; font-size: 1.25rem; font-weight: 800; }
[data-testid="stFormSubmitButton"] button:hover { background: #24375C; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
def banner(title, subtitle, accent, pin=False):
    bar = "<div class='prog'><div class='prog-fill'></div></div>" if pin else ""
    st.markdown(
        f"<div class='banner{' pin' if pin else ''}' style='--c: {accent};'><h1>{title}</h1><p>{subtitle}</p>"
        f"{bar}</div>",
        unsafe_allow_html=True,
    )


def title_bar(text, idx):
    c1, _ = PALETTE[idx % len(PALETTE)]
    st.markdown(f"<div class='qbar' style='--c: {c1};'>{text}</div>", unsafe_allow_html=True)


def style(fig, height):
    fig.update_layout(
        height=height, margin=dict(l=15, r=15, t=25, b=15), template="plotly_white",
        font=dict(size=14), title_text="",
        legend=dict(orientation="h", y=1.08, x=0, title_text=""),
    )
    return fig


def fit(fig, height):
    """Sets the height, a white plot background and removes the in-chart title (the title bar above it is enough)."""
    fig.update_layout(height=height, template="plotly_white", title_text="", margin=dict(t=30))
    return fig


def full_button(label, **kw):
    """Button that fills the width in every Streamlit version."""
    try:
        return st.button(label, width="stretch", **kw)
    except TypeError:
        return st.button(label, use_container_width=True, **kw)


def render_rows(page, rows):
    """rows = list of (height, [(title, fig, note), ...])."""
    n = 0
    for height, row in rows:
        cols = st.columns(len(row))
        for col, (title, fig, note) in zip(cols, row):
            with col:
                title_bar(title, n)
                st.plotly_chart(fit(fig, height), theme=None, key=f"{page}_{n}",
                                config={"displayModeBar": False})
                if note:
                    st.markdown(f"<div class='note'>💡 {note}</div>", unsafe_allow_html=True)
            n += 1
        st.markdown("<div style='height: 14px'></div>", unsafe_allow_html=True)


def progress_js():
    """Fills the thin bar under the pinned title (EDA and Factors pages) while scrolling."""
    try:
        components.html(
            """<script>
            const w = window.parent, d = w.document;
            if (w.__progTimer) w.clearInterval(w.__progTimer);
            w.__progTimer = w.setInterval(() => {
              const sc = d.querySelector('[data-testid="stMain"]') || d.querySelector('section.main');
              const bar = d.querySelector('.prog-fill');
              if (!sc || !bar) return;
              const max = sc.scrollHeight - sc.clientHeight;
              bar.style.width = (max > 0 ? Math.min(100, sc.scrollTop / max * 100) : 0) + '%';
            }, 80);
            </script>""",
            height=0,
        )
    except Exception:
        pass


def scroll_top():
    """Every page opens at the top (fixes the 'opens at the bottom' problem)."""
    n = st.session_state.get("scroll_n", 0)
    try:
        components.html(
            f"""<script>
            const go = () => {{
              const d = window.parent.document;
              [d.querySelector('[data-testid="stMain"]'), d.querySelector('section.main'),
               d.querySelector('[data-testid="stAppViewContainer"]'), d.documentElement, d.body
              ].forEach(e => {{ if (e) e.scrollTop = 0; }});
              window.parent.scrollTo(0, 0);
            }};
            go(); setTimeout(go, 120); setTimeout(go, 400);
            </script><!-- {n} -->""",
            height=0,
        )
    except Exception:
        pass


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def prepare(raw):
    df = raw.copy()
    df = df.drop(columns=[c for c in df.columns if c.startswith("Naive_Bayes")])
    if df["Attrition_Flag"].dtype == object or str(df["Attrition_Flag"].dtype) in ("str", "string"):
        df["Attrition_Flag"] = df["Attrition_Flag"].map({"Existing Customer": 0, "Attrited Customer": 1})
    return df


@st.cache_data(show_spinner=False)
def load_csv(path):
    return prepare(pd.read_csv(path))


def get_data():
    path = Path(__file__).parent / DATA_FILE
    if path.exists():
        return load_csv(str(path))
    st.markdown("### Upload the data")
    st.info(f"Put **{DATA_FILE}** next to app.py, or upload it here.")
    up = st.file_uploader("BankChurners.csv", type="csv")
    if up is None:
        st.stop()
    return prepare(pd.read_csv(up))


def with_status(df):
    return df.assign(Status=df["Attrition_Flag"].map({0: "Existing", 1: "Attrited"}))


# ----------------------------------------------------------------------
# Page 1 - EDA  (same charts, colours and settings as the notebook)
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def build_eda(df, theme_key):
    colors = COLORS
    n = len(df)

    # ----- the 4 KPIs (same indicators as the notebook) -----
    total = len(df)
    attr_pct = df['Attrition_Flag'].mean() * 100
    card_share = df['Card_Category'].value_counts(normalize=True) * 100
    top_card = card_share.index[0]
    top_card_pct = card_share.iloc[0]
    income_share = df['Income_Category'].value_counts(normalize=True) * 100
    top_income = income_share.index[0]
    top_income_pct = income_share.iloc[0]

    kpis = [
        go.Figure(go.Indicator(
            mode='number', value=total, title={'text': 'Total customers'}, number={'valueformat': ','})),
        go.Figure(go.Indicator(
            mode='number', value=attr_pct, title={'text': 'Attrition rate'},
            number={'suffix': '%', 'valueformat': '.1f', 'font': {'color': 'red'}})),
        go.Figure(go.Indicator(
            mode='number', value=top_card_pct, title={'text': 'Most common card category:<br>' + top_card, 'font': {'size': 15}},
            number={'suffix': '%', 'valueformat': '.1f'})),
        go.Figure(go.Indicator(
            mode='number', value=top_income_pct, title={'text': 'Most common income category:<br>' + top_income, 'font': {'size': 15}},
            number={'suffix': '%', 'valueformat': '.1f'})),
    ]

    # ----- 5. % of each gender -----
    gender = df['Gender'].map({'M': 'Male', 'F': 'Female'}).value_counts().reset_index()
    gender.columns = ['Gender', 'Customers']
    f_gender = px.pie(
        gender, names='Gender', values='Customers', title='Percentage of each gender',
        color='Gender', color_discrete_map={'Male': NAVY, 'Female': CORAL}
    ).update_traces(textinfo='percent+label')
    g = gender.set_index('Gender')['Customers'] / n * 100

    # ----- 6. marital status -----
    marital = df['Marital_Status'].value_counts().reset_index()
    marital.columns = ['Marital Status', 'Customers']
    f_marital = px.bar(
        marital, x='Marital Status', y='Customers', text_auto=True, title='Customers by marital status'
    ).update_traces(marker_color=TEAL)

    # ----- 7. age -----
    f_age = px.histogram(df, x='Customer_Age', nbins=10, title='Customer age (histogram)').update_traces(
        marker_color=TEAL)

    # ----- 8. months on book -----
    f_mob = px.histogram(df, x='Months_on_book', nbins=10, title='Months on book (histogram)').update_traces(
        marker_color=VIOLET)

    # ----- 9. income category -----
    inc = df['Income_Category'].value_counts().reset_index()
    inc.columns = ['Income Category', 'Customers']
    f_income = px.bar(
        inc, x='Income Category', y='Customers', text_auto=True,
        category_orders={'Income Category': INCOME_ORDER}, title='Customers by income category'
    ).update_traces(marker_color=NAVY)

    # ----- 10. card category -----
    card = df['Card_Category'].value_counts().reset_index()
    card.columns = ['Card Category', 'Customers']
    f_card = px.bar(
        card, x='Card Category', y='Customers', text_auto=True, title='Customers by card category'
    ).update_traces(marker_color=CORAL)

    # ----- 11. credit limit -----
    f_limit = px.histogram(df, x='Credit_Limit', nbins=30, title='Customers by credit limit').update_traces(
        marker_color=GOLD)

    # ----- 12. number of transactions -----
    f_trans = px.histogram(df, x='Total_Trans_Ct', nbins=30, title='Customers by number of transactions'
                           ).update_traces(marker_color=TEAL)

    q = df['Customer_Age'].quantile([0.25, 0.75])
    rows = [
        (420, [("% of each gender", f_gender,
                f"Female {g.get('Female', 0):.1f}% and Male {g.get('Male', 0):.1f}% - almost balanced."),
               ("Distribution of customers by marital status", f_marital,
                f"{marital.iloc[0, 0]} is the largest group ({marital.iloc[0, 1] / n * 100:.0f}% of customers).")]),
        (420, [("Distribution of customers by age", f_age,
                f"Half of the customers are between {q.iloc[0]:.0f} and {q.iloc[1]:.0f} years old."),
               ("Distribution of customers by months on book", f_mob,
                f"Typical customer has been with the bank {df['Months_on_book'].median():.0f} months; "
                f"{df['Months_on_book'].mode().iloc[0]} months is the most common tenure.")]),
        (420, [("Distribution of customers by income category", f_income,
                f"'{top_income}' is the largest group ({top_income_pct:.1f}%)."),
               ("Distribution of customers by card category", f_card,
                f"{top_card} cards are {top_card_pct:.1f}% of all cards - the other types are rare.")]),
        (420, [("Distribution of customers by credit limit", f_limit,
                f"Median limit {df['Credit_Limit'].median():,.0f} but mean {df['Credit_Limit'].mean():,.0f}: "
                f"a few customers have very high limits."),
               ("Distribution of customers by number of transactions", f_trans,
                f"Median {df['Total_Trans_Ct'].median():.0f} transactions per year "
                f"(from {df['Total_Trans_Ct'].min()} to {df['Total_Trans_Ct'].max()}).")]),
    ]
    return kpis, rows


def page_eda(df):
    banner("Exploratory Data Analysis", "Who are the bank's credit card customers?", TEAL, pin=True)
    kpis, rows = build_eda(df, THEME_KEY)
    c = st.columns(4)
    for i, (col, fig) in enumerate(zip(c, kpis)):
        with col:
            fig.update_layout(height=190, margin=dict(l=10, r=10, t=60, b=10))
            st.plotly_chart(fig, theme=None, key=f"eda_kpi_{i}", config={"displayModeBar": False})
    st.markdown("<div style='height: 18px'></div>", unsafe_allow_html=True)
    render_rows("eda", rows)


# ----------------------------------------------------------------------
# Page 2 - What drives attrition  (same charts, colours and settings as the notebook)
# ----------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def build_drivers(df, theme_key):
    colors = COLORS
    d = df.assign(Status=df['Attrition_Flag'].map({0: 'Existing', 1: 'Attrited'}))
    m = d.groupby('Status')

    # 1. marital status
    mar = (d.groupby('Status')['Marital_Status'].value_counts(normalize=True) * 100).reset_index(name='percent')
    f1 = px.bar(
        mar, x='Marital_Status', y='percent', color='Status', facet_col='Status',
        color_discrete_map=colors, text_auto='.1f', title='Marital status (%) within each group'
    ).update_layout(showlegend=False)
    p1 = mar.pivot(index='Marital_Status', columns='Status', values='percent')
    gap1 = (p1['Attrited'] - p1['Existing']).abs()
    n1 = f"Small differences: the biggest gap is {gap1.max():.1f} points ({gap1.idxmax()})."

    # 2. income category
    inc = (d.groupby('Status')['Income_Category'].value_counts(normalize=True) * 100).reset_index(name='percent')
    f2 = px.bar(
        inc, x='Income_Category', y='percent', color='Status', facet_col='Status',
        color_discrete_map=colors, text_auto='.1f', category_orders={'Income_Category': INCOME_ORDER},
        title='Income category (%) within each group'
    ).update_layout(showlegend=False)
    p2 = inc.pivot(index='Income_Category', columns='Status', values='percent')
    gap2 = (p2['Attrited'] - p2['Existing']).abs()
    n2 = f"Income barely matters: the biggest gap is {gap2.max():.1f} points ({gap2.idxmax()})."

    # 3. credit limit
    f3 = px.histogram(
        d, x='Credit_Limit', color='Status', barmode='overlay', histnorm='percent', opacity=0.7, nbins=30,
        color_discrete_map=colors, title='Credit limit by status (% within each group)')
    md = m['Credit_Limit'].median()
    n3 = (f"Median limit {md['Attrited']:,.0f} for attrited vs {md['Existing']:,.0f} for existing - "
          f"a small difference.")

    # 4. total revolving balance
    f4 = px.histogram(
        d, x='Total_Revolving_Bal', color='Status', barmode='overlay', opacity=0.7, nbins=30,
        color_discrete_map=colors, title='Revolving balance by status')
    z = d.assign(zero=d['Total_Revolving_Bal'] == 0).groupby('Status')['zero'].mean() * 100
    n4 = (f"{z['Attrited']:.0f}% of attrited customers carried no balance, vs {z['Existing']:.0f}% of "
          f"existing customers.")

    # 5. number of transactions
    f5 = px.histogram(
        d, x='Total_Trans_Ct', color='Status', barmode='overlay', histnorm='percent', opacity=0.7, nbins=30,
        color_discrete_map=colors, title='Number of transactions by status (% within each group)')
    mt = m['Total_Trans_Ct'].mean()
    n5 = (f"Attrited customers made {mt['Attrited']:.0f} transactions on average vs {mt['Existing']:.0f} "
          f"for existing customers - the clearest difference in the data.")

    # 6. change in transaction count Q4 vs Q1
    f6 = px.histogram(
        d, x='Total_Ct_Chng_Q4_Q1', color='Status', marginal='box', barmode='overlay', opacity=0.7,
        color_discrete_map=colors, title='Change in transaction count (Q4 vs Q1) by status')
    mc = m['Total_Ct_Chng_Q4_Q1'].mean()
    n6 = (f"Average ratio {mc['Attrited']:.2f} for attrited vs {mc['Existing']:.2f} for existing: "
          f"customers who leave were already slowing down.")

    # 7. inactive months
    inact = d.groupby(['Months_Inactive_12_mon', 'Status']).size().reset_index(name='customers')
    f7 = px.bar(
        inact, x='Months_Inactive_12_mon', y='customers', color='Status', color_discrete_map=colors,
        text_auto=True, title='Number of customers by inactive months'
    ).update_xaxes(type='category')
    att = inact[inact['Status'] == 'Attrited'].set_index('Months_Inactive_12_mon')['customers']
    zero_n = int((df['Months_Inactive_12_mon'] == 0).sum())
    n7 = (f"Most attrited customers ({int(att.max()):,} of {int(att.sum()):,}) were inactive "
          f"{int(att.idxmax())} months. Only {zero_n} customers had 0 inactive months, so that bar is not "
          f"reliable.")

    # 8. transaction amount vs count
    f8 = px.scatter(
        d, x='Total_Trans_Ct', y='Total_Trans_Amt', color='Status', opacity=0.5,
        color_discrete_map=colors, title='Transaction amount vs number of transactions')
    ma = m['Total_Trans_Amt'].mean()
    mx = m['Total_Trans_Amt'].max()
    n8 = (f"Each dot is a customer. Attrited customers have fewer transactions and a smaller amount "
          f"(avg {ma['Attrited']:,.0f} vs {ma['Existing']:,.0f}); the highest amount among attrited customers "
          f"is {mx['Attrited']:,.0f} vs {mx['Existing']:,.0f} for existing.")

    # 9. products held
    rel = (d.groupby('Total_Relationship_Count')['Status'].value_counts(normalize=True) * 100).reset_index(
        name='percent')
    f9 = px.bar(
        rel, x='Total_Relationship_Count', y='percent', color='Status', color_discrete_map=colors,
        text_auto='.0f', title='Existing vs attrited (%) by number of products held'
    ).update_xaxes(type='category')
    low = df.loc[df['Total_Relationship_Count'] <= 2, 'Attrition_Flag'].mean() * 100
    high = df.loc[df['Total_Relationship_Count'] >= 4, 'Attrition_Flag'].mean() * 100
    n9 = f"Customers with 1-2 products leave at {low:.0f}% vs {high:.0f}% for customers with 4+ products."

    # 10. bank contacts
    cont = (d.groupby('Status')['Contacts_Count_12_mon'].value_counts(normalize=True) * 100).reset_index(
        name='percent')
    f10 = px.bar(
        cont, x='Contacts_Count_12_mon', y='percent', color='Status', facet_col='Status',
        color_discrete_map=colors, text_auto='.1f', title='Bank contacts (%) within each group'
    ).update_xaxes(type='category').update_layout(showlegend=False)
    few = df.loc[df['Contacts_Count_12_mon'] <= 2, 'Attrition_Flag'].mean() * 100
    many = df.loc[df['Contacts_Count_12_mon'] >= 4, 'Attrition_Flag'].mean() * 100
    n10 = f"Customers contacted 4+ times leave at {many:.0f}% vs {few:.0f}% for 0-2 contacts."

    # 11. card utilization ratio
    f11 = px.histogram(
        d, x='Avg_Utilization_Ratio', color='Status', barmode='overlay', histnorm='percent', opacity=0.7,
        nbins=20, color_discrete_map=colors, title='Card utilization ratio by status (% within each group)')
    mu = m['Avg_Utilization_Ratio'].mean()
    n11 = (f"Average utilization {mu['Attrited']:.2f} for attrited vs {mu['Existing']:.2f} for existing "
           f"(same story as the revolving balance).")

    # 12. correlation
    corr = df.select_dtypes('number').corr()['Attrition_Flag'].drop(
        ['Attrition_Flag', 'CLIENTNUM'], errors='ignore').sort_values().reset_index()
    corr.columns = ['Feature', 'Correlation']
    corr['Effect'] = corr['Correlation'].apply(
        lambda x: 'Positive (more attrition)' if x > 0 else 'Negative (less attrition)')
    f12 = px.bar(
        corr, x='Correlation', y='Feature', orientation='h', color='Effect',
        color_discrete_map={'Positive (more attrition)': 'red', 'Negative (less attrition)': 'green'},
        text_auto='.2f', title='Correlation of each numeric feature with Attrition_Flag')
    n12 = (f"Strongest protective factor: {corr.iloc[0]['Feature']} ({corr.iloc[0]['Correlation']:.2f}). "
           f"Strongest risk factor: {corr.iloc[-1]['Feature']} (+{corr.iloc[-1]['Correlation']:.2f}).")

    rows = [
        (440, [("1. Marital status by attrition status", f1, n1),
               ("2. Most common income category by attrition status", f2, n2)]),
        (420, [("3. Credit limit by attrition status", f3, n3),
               ("4. Total revolving balance by attrition status", f4, n4)]),
        (420, [("5. Number of transactions by attrition status", f5, n5),
               ("6. Change in transaction count (Q4 vs Q1) by attrition status", f6, n6)]),
        (470, [("7. Inactive months (last 12 months) by attrition status", f7, n7),
               ("8. Transaction amount vs count by attrition status", f8, n8)]),
        (440, [("9. Number of products held (relationship count) by attrition status", f9, n9),
               ("10. Number of bank contacts (last 12 months) by attrition status", f10, n10)]),
        (520, [("11. Card utilization ratio by attrition status", f11, n11),
               ("12. Correlation of features with attrition", f12, n12)]),
    ]
    return rows


def page_drivers(df):
    banner("Factors Associated with Attrition", "Existing (green) vs attrited (red) customers - what is different?", CORAL, pin=True)
    render_rows("drv", build_drivers(df, THEME_KEY))


# ----------------------------------------------------------------------
# Model - trained inside the app with the same steps as the notebook
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Training the model (only the first time)...")
def train_model(_df):
    df = _df
    x = df.drop(columns=["CLIENTNUM", "Attrition_Flag"])
    y = df["Attrition_Flag"]
    cat_cols = x.select_dtypes(exclude="number").columns
    num_cols = x.select_dtypes(include="number").columns
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    pre = ColumnTransformer([
        ("OneHotEncoder", OneHotEncoder(drop="first"), cat_cols),
        ("StandardScaler", StandardScaler(), num_cols),
    ])
    xtr = pre.fit_transform(x_train)
    xte = pre.transform(x_test)
    xr, yr = RandomOverSampler(random_state=42).fit_resample(xtr, y_train)
    model = XGBClassifier(learning_rate=0.2, max_depth=3, n_estimators=200, random_state=42)
    model.fit(xr, yr)
    pred = model.predict(xte)
    return dict(model=model, pre=pre, columns=list(x.columns), cm=confusion_matrix(y_test, pred))


def predict_churn(bundle, row):
    r = pd.DataFrame([row])[bundle["columns"]]
    return float(bundle["model"].predict_proba(bundle["pre"].transform(r))[0, 1])


# ----------------------------------------------------------------------
# Page 3 - Model Lab (results from the notebook)
# ----------------------------------------------------------------------
# (accuracy, precision, recall, f1) for the churn class on the test set
MODELS = {
    "Logistic Regression": (0.90, 0.77, 0.54, 0.63),
    "KNN": (0.87, 0.76, 0.29, 0.42),
    "SVM": (0.92, 0.87, 0.56, 0.68),
    "Decision Tree": (0.93, 0.80, 0.78, 0.79),
    "Random Forest": (0.95, 0.94, 0.77, 0.84),
    "AdaBoost": (0.94, 0.90, 0.73, 0.81),
    "Gradient Boosting": (0.96, 0.96, 0.81, 0.88),
    "XGBoost": (0.97, 0.93, 0.86, 0.90),
}
SAMPLERS = {
    "XGB (no sampling)": (0.97, 0.93, 0.86, 0.90),
    "SMOTE": (0.97, 0.94, 0.87, 0.91),
    "ADASYN": (0.97, 0.93, 0.87, 0.90),
    "RandomOverSampler": (0.97, 0.92, 0.90, 0.91),
}
TUNED = {
    "XGB default": (0.97, 0.93, 0.86, 0.90),
    "XGB tuned": (0.98, 0.96, 0.88, 0.92),
    "XGB tuned + RandomOverSampler": (0.97, 0.91, 0.92, 0.91),
}
# top 15 importances printed in the notebook (feature names without the transformer prefix)
FEATURE_IMPORTANCE = {
    "Total_Trans_Ct": 0.207735, "Total_Revolving_Bal": 0.201860, "Total_Relationship_Count": 0.125975,
    "Total_Ct_Chng_Q4_Q1": 0.072059, "Total_Trans_Amt": 0.062824, "Months_Inactive_12_mon": 0.054923,
    "Contacts_Count_12_mon": 0.034786, "Total_Amt_Chng_Q4_Q1": 0.029255, "Gender_M": 0.021714,
    "Customer_Age": 0.021498, "Months_on_book": 0.017303, "Avg_Open_To_Buy": 0.016568,
    "Marital_Status_Married": 0.016367, "Credit_Limit": 0.013208, "Income_Category_$60K - $80K": 0.012656,
}
CV_FOLDS = [0.91255962, 0.90251572, 0.91419657, 0.90880503]
METRIC_COLORS = [NAVY, SKY, CORAL]
METRIC_NAMES = ["Accuracy", "Precision", "Recall", "F1"]


def metric_table(data):
    return pd.DataFrame(data, index=METRIC_NAMES).T


def grouped_metrics(data, colors):
    rows = []
    for name, vals in data.items():
        for metric, v in zip(METRIC_NAMES[1:], vals[1:]):
            rows.append({"Model": name, "Metric": metric, "Score": v})
    fig = px.bar(pd.DataFrame(rows), x="Model", y="Score", color="Metric", barmode="group", text_auto=".2f",
                 color_discrete_sequence=colors)
    fig.update_layout(yaxis_range=[0, 1.05])
    return fig


def page_lab(df):
    banner("Model Lab", "How the models were compared, tuned and validated", VIOLET)
    t = st.tabs(["1 · All models", "2 · Oversampling", "3 · Grid Search", "4 · Tuned model",
                 "5 · Cross-validation", "6 · Best model", "7 · Feature importance"])

    with t[0]:
        tbl = metric_table(MODELS).sort_values("F1")
        fig = px.bar(tbl.reset_index(), x="F1", y="index", orientation="h", text_auto=".2f",
                     color="F1", color_continuous_scale=[[0, "#C9D6F2"], [1, NAVY]])
        fig.update_layout(coloraxis_showscale=False, yaxis_title="", xaxis_range=[0, 1])
        title_bar("F1-score of the churn class for each model", 0)
        st.plotly_chart(style(fig, 440), theme=None, key="lab_models", config={"displayModeBar": False})
        st.markdown("<div class='note'>💡 Tree-based boosting models win clearly: XGBoost has the best F1 "
                    "(0.90) and recall (0.86). KNN and Logistic Regression miss most churners.</div>",
                    unsafe_allow_html=True)

    with t[1]:
        title_bar("XGBoost with different oversampling methods (train set only)", 2)
        st.plotly_chart(style(grouped_metrics(SAMPLERS, METRIC_COLORS), 440), theme=None,
                        key="lab_samplers", config={"displayModeBar": False})
        st.markdown("<div class='note'>💡 Oversampling raises recall (more churners caught). "
                    "RandomOverSampler gives the best recall (0.90) with the same F1 as SMOTE.</div>",
                    unsafe_allow_html=True)

    with t[2]:
        title_bar("Best parameters", 5)
        m = st.columns(3)
        m[0].metric("learning_rate", "0.2")
        m[1].metric("max_depth", "3")
        m[2].metric("n_estimators", "200")
        st.metric("Best cross-validated F1", "0.9172")
        st.markdown("<div class='note'>💡 27 combinations x 5 folds = 135 fits. The improvement over the "
                    "default model is small - the default XGBoost was already strong.</div>",
                    unsafe_allow_html=True)

    with t[3]:
        title_bar("Default vs tuned XGBoost, with and without oversampling", 0)
        st.plotly_chart(style(grouped_metrics(TUNED, METRIC_COLORS), 440), theme=None,
                        key="lab_tuned", config={"displayModeBar": False})
        st.markdown("<div class='note'>💡 Tuned XGBoost alone has the highest precision (0.96). With "
                    "RandomOverSampler it catches more churners (recall 0.92 vs 0.88) at the cost of some "
                    "precision. For a retention team, missing a churner is costlier, so the second one was "
                    "chosen.</div>", unsafe_allow_html=True)

    with t[4]:
        title_bar("Stratified 4-fold cross-validation (F1 per fold)", 2)
        fig = px.bar(x=[f"Fold {i}" for i in range(1, 5)], y=CV_FOLDS, text_auto=".3f",
                     color_discrete_sequence=[VIOLET])
        fig.add_hline(y=float(np.mean(CV_FOLDS)), line_dash="dash", line_color=NAVY,
                      annotation_text=f"mean {np.mean(CV_FOLDS):.4f}")
        fig.update_layout(yaxis_range=[0.8, 0.95], xaxis_title="", yaxis_title="F1")
        st.plotly_chart(style(fig, 420), theme=None, key="lab_cv", config={"displayModeBar": False})
        st.markdown("<div class='note'>💡 The fold scores are close to each other (0.90 - 0.91) and to the "
                    "test score, so the result is stable and not a lucky split.</div>",
                    unsafe_allow_html=True)

    with t[5]:
        st.markdown("<div class='sec-title'>XGBoost + RandomOverSampler with the Grid Search parameters</div>",
                    unsafe_allow_html=True)
        m = st.columns(4)
        m[0].metric("Precision", "0.91")
        m[1].metric("Recall", "0.92")
        m[2].metric("F1", "0.91")
        m[3].metric("Accuracy", "0.97")
        bundle = train_model(df)
        c = st.columns(2)
        with c[0]:
            title_bar("Confusion matrix on the test set", 4)
            cm = bundle["cm"]
            fig = px.imshow(cm, text_auto=True, x=["Existing", "Attrited"], y=["Existing", "Attrited"],
                            labels=dict(x="Predicted", y="Actual"),
                            color_continuous_scale=[[0, "#FFFFFF"], [1, NAVY]])
            fig.update_layout(coloraxis_showscale=False)
            fig.update_traces(textfont_size=22)
            st.plotly_chart(style(fig, 400), theme=None, key="lab_cm", config={"displayModeBar": False})
        with c[1]:
            title_bar("What the numbers mean", 5)
            st.markdown(
                "<div class='card-w'><p><b>Recall 0.92</b>: out of every 100 customers who really leave, the "
                "model catches about 92.</p><p><b>Precision 0.91</b>: out of every 100 customers the model "
                "flags as leaving, about 91 really leave.</p><p><b>Accuracy 0.97</b>: overall, the model is "
                "right on about 97 of 100 customers.</p></div>", unsafe_allow_html=True)
            title_bar("What does it explain?", 6)
            tn, fp, fn, tp = int(cm[0][0]), int(cm[0][1]), int(cm[1][0]), int(cm[1][1])
            st.markdown(
                "<div class='card-w'><p>It compares what the model predicted with what really happened, so you "
                "see not only how often it is right, but which kind of mistakes it makes.</p>"
                f"<p><span class='dot' style='background:#2E8B57'></span><b>True Negative: {tn}</b> - customers "
                "who stayed, correctly called staying</p>"
                f"<p><span class='dot' style='background:#E8782A'></span><b>False Positive: {fp}</b> - customers "
                "who stayed, wrongly flagged as leaving (false alarm)</p>"
                f"<p><span class='dot' style='background:#C8203C'></span><b>False Negative: {fn}</b> - customers "
                "who left and the model missed, the most costly error</p>"
                f"<p><span class='dot' style='background:#2E8B57'></span><b>True Positive: {tp}</b> - customers "
                "who left, correctly detected</p></div>", unsafe_allow_html=True)

    with t[6]:
        title_bar("Top 15 features by importance", 0)
        imp = pd.DataFrame({"Feature": FEATURE_IMPORTANCE.keys(), "Importance": FEATURE_IMPORTANCE.values()})
        imp = imp.sort_values("Importance")
        fig = px.bar(imp, x="Importance", y="Feature", orientation="h", text_auto=".3f",
                     color_discrete_sequence=[TEAL])
        st.plotly_chart(style(fig, 560), theme=None, key="lab_imp", config={"displayModeBar": False})
        st.markdown("<div class='note'>💡 The model relies mostly on <b>number of transactions</b>, "
                    "<b>revolving balance</b> and <b>products held</b> - the same factors that showed the "
                    "biggest differences between existing and attrited customers.</div>",
                    unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Page 4 - Churn Radar (prediction demo)
# ----------------------------------------------------------------------
def med(df, col, step=1):
    return int(round(df[col].median() / step) * step)


def defaults(df):
    return {
        "in_age": med(df, "Customer_Age"), "in_gender": "M", "in_dep": med(df, "Dependent_count"),
        "in_edu": df["Education_Level"].mode().iloc[0], "in_mar": df["Marital_Status"].mode().iloc[0],
        "in_inc": df["Income_Category"].mode().iloc[0], "in_card": df["Card_Category"].mode().iloc[0],
        "in_mob": med(df, "Months_on_book"), "in_prod": med(df, "Total_Relationship_Count"),
        "in_inact": med(df, "Months_Inactive_12_mon"), "in_cont": med(df, "Contacts_Count_12_mon"),
        "in_limit": med(df, "Credit_Limit", 100), "in_rev": med(df, "Total_Revolving_Bal", 10),
        "in_amt": med(df, "Total_Trans_Amt", 50), "in_ct": med(df, "Total_Trans_Ct"),
        "in_amtchg": round(float(df["Total_Amt_Chng_Q4_Q1"].median()), 2),
        "in_ctchg": round(float(df["Total_Ct_Chng_Q4_Q1"].median()), 2),
    }


def page_radar(df):
    banner("Churn Radar", "Enter a customer's details, press Predict, and see the chance that they stay or leave",
           GOLD)
    base = defaults(df)
    for key, val in base.items():
        if key not in st.session_state:
            st.session_state[key] = val
    if "radar_done" not in st.session_state:
        st.session_state["radar_done"] = False

    ss = st.session_state
    with st.form("radar_form"):
        with st.container(border=True):
            st.markdown("<div class='sec-title'>👤 Customer profile</div>", unsafe_allow_html=True)
            a, b, c = st.columns(3)
            a.slider("Age", int(df["Customer_Age"].min()), int(df["Customer_Age"].max()), key="in_age")
            b.selectbox("Gender", ["M", "F"], format_func=lambda g: "Male" if g == "M" else "Female",
                        key="in_gender")
            c.slider("Dependents", 0, int(df["Dependent_count"].max()), key="in_dep")
            a.selectbox("Marital status", sorted(df["Marital_Status"].unique()), key="in_mar")
            b.selectbox("Education level", sorted(df["Education_Level"].unique()), key="in_edu")
            income_opts = [i for i in INCOME_ORDER if i in set(df["Income_Category"])]
            c.selectbox("Income category", income_opts, key="in_inc")
            a.selectbox("Card category", ["Blue", "Silver", "Gold", "Platinum"], key="in_card")
        with st.container(border=True):
            st.markdown("<div class='sec-title'>🏦 Account</div>", unsafe_allow_html=True)
            a, b = st.columns(2)
            a.slider("Months with the bank", int(df["Months_on_book"].min()), int(df["Months_on_book"].max()),
                     key="in_mob")
            b.slider("Products held", 1, 6, key="in_prod")
            a.slider("Credit limit", 1000, 35000, step=100, key="in_limit")
            b.slider("Revolving balance (debt on the card)", 0, 2600, step=10, key="in_rev")
        with st.container(border=True):
            st.markdown("<div class='sec-title'>📈 Activity (last 12 months)</div>", unsafe_allow_html=True)
            a, b = st.columns(2)
            a.slider("Number of transactions", int(df["Total_Trans_Ct"].min()), int(df["Total_Trans_Ct"].max()),
                     key="in_ct")
            b.slider("Total transaction amount", 500, 19000, step=50, key="in_amt")
            a.slider("Change in transaction count (Q4 vs Q1)", 0.0, 3.8, step=0.01, key="in_ctchg")
            b.slider("Change in transaction amount (Q4 vs Q1)", 0.0, 3.6, step=0.01, key="in_amtchg")
            a.slider("Inactive months", 0, 6, key="in_inact")
            b.slider("Contacts with the bank", 0, 6, key="in_cont")
        submitted = st.form_submit_button("🔮  Predict churn risk")

    if submitted:
        ss["radar_done"] = True

    if not ss["radar_done"]:
        st.markdown("<div class='note'>👆 Fill in the customer's details, then press "
                    "<b>Predict churn risk</b>.</div>", unsafe_allow_html=True)
        return

    limit = float(ss["in_limit"])
    rev = float(min(ss["in_rev"], limit))
    row = {
        "Customer_Age": ss["in_age"], "Gender": ss["in_gender"], "Dependent_count": ss["in_dep"],
        "Education_Level": ss["in_edu"], "Marital_Status": ss["in_mar"], "Income_Category": ss["in_inc"],
        "Card_Category": ss["in_card"], "Months_on_book": ss["in_mob"],
        "Total_Relationship_Count": ss["in_prod"], "Months_Inactive_12_mon": ss["in_inact"],
        "Contacts_Count_12_mon": ss["in_cont"], "Credit_Limit": limit, "Total_Revolving_Bal": rev,
        "Avg_Open_To_Buy": limit - rev, "Total_Amt_Chng_Q4_Q1": ss["in_amtchg"],
        "Total_Trans_Amt": ss["in_amt"], "Total_Trans_Ct": ss["in_ct"],
        "Total_Ct_Chng_Q4_Q1": ss["in_ctchg"], "Avg_Utilization_Ratio": round(rev / limit, 3),
    }
    p = predict_churn(train_model(df), row)

    if p < 0.30:
        level, color, advice = "Low risk", GREEN, ("This customer is likely to stay. Keep the relationship "
                                                    "healthy with regular offers; no urgent action.")
    elif p < 0.60:
        level, color, advice = "Medium risk", TEAL, ("Keep an eye on this customer. A check-in call or a "
                                                      "personalised offer (e.g. cashback) can help.")
    else:
        level, color, advice = "High risk", RED, ("High chance of leaving. Contact the customer soon, ask "
                                                   "about problems and offer a retention benefit "
                                                   "(fee waiver, limit review, bundled products).")

    st.markdown("<div class='sec-title' style='margin-top: 0.6rem;'>Result</div>", unsafe_allow_html=True)
    g1, g2 = st.columns(2, gap="large")
    with g1:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=round(p * 100, 1),
            number={"suffix": "%", "font": {"size": 54, "color": "#1B2A49"}},
            title={"text": "Chance of leaving the bank", "font": {"size": 18}},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": NAVY, "thickness": 0.28},
                   "steps": [{"range": [0, 30], "color": "#CDE7D6"}, {"range": [30, 60], "color": "#D6E2F5"},
                             {"range": [60, 100], "color": "#F2C4C6"}]},
        ))
        fig.update_layout(height=320, margin=dict(l=25, r=25, t=70, b=10), template="plotly_white")
        st.plotly_chart(fig, theme=None, key="radar_gauge", config={"displayModeBar": False})
    with g2:
        st.markdown(
            f"<div class='risk' style='background: {color}; margin-top: 0;'><h2>{level}</h2>"
            f"<p>Stay: <b>{(1 - p) * 100:.1f}%</b> &nbsp;·&nbsp; Leave: <b>{p * 100:.1f}%</b></p>"
            f"<p>{advice}</p></div>", unsafe_allow_html=True)
        st.caption("The model was trained on balanced data, so the percentage reads higher than the real-life "
                   "attrition rate (about 16%). Use it to rank customers, not as an exact probability.")


# ----------------------------------------------------------------------
# App shell
# ----------------------------------------------------------------------
PAGES = ["📊  EDA", "🔍  Factors Associated with Attrition", "🧪  Model Lab", "🎯  Churn Radar"]


def go_to(page):
    st.session_state["page"] = page
    st.session_state["scroll_n"] = st.session_state.get("scroll_n", 0) + 1
    st.session_state["need_scroll"] = True


def main():
    if "page" not in st.session_state:
        st.session_state["page"] = PAGES[0]

    with st.sidebar:
        st.markdown(
            "<div class='logo-row'><span class='bank'>🏦</span><span class='card'>💳</span></div>"
            "<div class='brand'>Churn Radar</div>"
            "<div class='tagline'>Credit card customer retention</div>"
            "<div class='eng'>ENG: Omar Elkhawaga</div>",
            unsafe_allow_html=True,
        )
        for p in PAGES:
            full_button(p, key=f"nav_{p}", on_click=go_to, args=(p,),
                        type="primary" if st.session_state["page"] == p else "secondary")

    df = get_data()
    page = st.session_state["page"]
    if page == PAGES[0]:
        page_eda(df)
    elif page == PAGES[1]:
        page_drivers(df)
    elif page == PAGES[2]:
        page_lab(df)
    else:
        page_radar(df)

    if st.session_state.pop("need_scroll", False):
        scroll_top()
    progress_js()


main()