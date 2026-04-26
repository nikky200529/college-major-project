import pandas as pd
import numpy as np
import pickle as pkl
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
import time, pathlib

st.set_page_config(page_title="HealthGuard Premium Predictor", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")

css_path = pathlib.Path(__file__).parent / "styles.css"
st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

model = pkl.load(open('MIPML.pkl', 'rb'))
df = pd.read_csv('insurance.csv')

def get_model_metrics():
    df_m = df.copy()
    df_m.replace({'sex': {'female': 0, 'male': 1}}, inplace=True)
    df_m.replace({'smoker': {'no': 0, 'yes': 1}}, inplace=True)
    df_m.replace({'region': {'southeast': 0, 'southwest': 1, 'northeast': 2, 'northwest': 3}}, inplace=True)
    X = df_m.drop(columns='charges')
    y = df_m['charges']
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    preds = model.predict(X_test)
    return r2_score(y_test, preds), mean_absolute_error(y_test, preds)

r2, mae = get_model_metrics()
avg_premium = df['charges'].mean()

if 'history' not in st.session_state:
    st.session_state.history = []

def get_insights(age, gender_str, bmi, children, smoker_str, premium, avg_p):
    insights = []
    if smoker_str == 'Yes':
        insights.append(("danger", "🚬", "<strong>Smoking</strong> is the strongest premium driver — smokers pay 3-4x more on average."))
    if bmi > 30:
        insights.append(("warning", "⚠️", f"<strong>BMI of {bmi:.1f}</strong> is in the obese range, significantly increasing health risk and premium."))
    elif bmi > 25:
        insights.append(("warning", "📊", f"<strong>BMI of {bmi:.1f}</strong> is overweight, contributing to a moderately higher premium."))
    if age >= 50:
        insights.append(("info", "👴", f"<strong>Age {age}</strong> — older individuals face higher premiums due to increased health risks."))
    elif age >= 35:
        insights.append(("info", "🧑", f"<strong>Age {age}</strong> — middle-aged bracket contributes to moderate premium increase."))
    else:
        insights.append(("success", "🧑", f"<strong>Age {age}</strong> — younger age helps keep the premium relatively lower."))
    if children >= 3:
        insights.append(("warning", "👨‍👩‍👧‍👦", f"<strong>{children} dependents</strong> — more children increase coverage costs."))
    if premium > avg_p:
        insights.append(("danger", "📈", f"Your premium is <strong>₹{premium - avg_p:,.0f} above</strong> the dataset average."))
    else:
        insights.append(("success", "📉", f"Your premium is <strong>₹{avg_p - premium:,.0f} below</strong> the dataset average."))
    return insights

with st.sidebar:
    st.markdown('<div class="sidebar-title">🛡️ HealthGuard</div>', unsafe_allow_html=True)
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    page = st.radio("Navigation", ["🏠 Dashboard", "📈 Analytics", "ℹ️ About"], label_visibility="collapsed")
    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="metric-badge"><div class="m-val">{r2:.1%}</div><div class="m-lbl">R² Score</div></div>
    """, unsafe_allow_html=True)
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div class="metric-badge"><div class="m-val">₹{mae:,.0f}</div><div class="m-lbl">Avg Error (MAE)</div></div>
    """, unsafe_allow_html=True)
    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
    st.markdown("<div style='text-align:center;color:rgba(255,255,255,0.2);font-size:0.7rem;'>v2.0 · Powered by AI</div>", unsafe_allow_html=True)

CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, sans-serif", color="rgba(255,255,255,0.6)", size=12),
    margin=dict(l=40, r=40, t=50, b=40),
    xaxis=dict(gridcolor="rgba(255,255,255,0.04)", zerolinecolor="rgba(255,255,255,0.04)"),
    yaxis=dict(gridcolor="rgba(255,255,255,0.04)", zerolinecolor="rgba(255,255,255,0.04)"),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor="#1e293b", font_size=12, font_family="Inter", bordercolor="rgba(56,189,248,0.3)"),
)
COLORS = ["#38bdf8", "#a78bfa", "#f472b6", "#34d399", "#fb923c"]

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PAGE: DASHBOARD
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
if page == "🏠 Dashboard":
    st.markdown("""
    <div class="hero-banner">
        <h1>🛡️ HealthGuard Premium Predictor</h1>
        <p>AI-powered health insurance premium estimation — accurate, fast, and transparent.</p>
    </div>
    """, unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        (k1, "📊", f"{len(df):,}", "Total Records"),
        (k2, "💰", f"₹{avg_premium:,.0f}", "Avg Premium"),
        (k3, "🔺", f"₹{df['charges'].max():,.0f}", "Max Premium"),
        (k4, "🎯", f"{r2:.2%}", "Model R² Score"),
    ]
    for i, (col, icon, val, label) in enumerate(kpis):
        col.markdown(f'<div class="kpi-card" style="animation-delay:{i*0.1}s"><div class="kpi-icon">{icon}</div><div class="kpi-value">{val}</div><div class="kpi-label">{label}</div></div>', unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    left_col, right_col = st.columns([1, 1], gap="large")

    with left_col:
        st.markdown('<div class="glass-card"><h3>📝 Enter Your Details</h3></div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            gender = st.selectbox('👤 Gender', ['', 'Female', 'Male'], key='g')
            smoker = st.selectbox('🚬 Smoker Status', ['', 'Yes', 'No'], key='s')
            region = st.selectbox('📍 Region', ['', 'SouthEast', 'SouthWest', 'NorthEast', 'NorthWest'], key='r')
        with c2:
            age = st.number_input('🎂 Age', 18, 64, value=25, key='a')
            bmi = st.number_input('⚖️ BMI', 10.0, 55.0, value=25.0, format="%.1f", key='b')
            children = st.number_input('👶 Children', 0, 5, value=0, key='c')

        if bmi > 30:
            st.warning("⚠️ BMI above 30 (obese range) may significantly increase your premium.")
        if smoker == 'Yes':
            st.error("🚬 Smoking is the #1 factor that increases insurance premiums.")

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        if st.button('🚀  Predict Insurance Premium', key='predict_btn'):
            if gender == '' or smoker == '' or region == '':
                st.warning("⚠️ Please fill in all fields before predicting.")
            else:
                with st.spinner('🔮 Analyzing your health profile...'):
                    time.sleep(1.2)
                    g = 0 if gender == 'Female' else 1
                    sm = 0 if smoker == 'No' else 1
                    rg = {'SouthEast': 0, 'SouthWest': 1, 'NorthEast': 2, 'NorthWest': 3}[region]
                    input_data = np.asarray((age, g, bmi, children, sm, rg)).reshape(1, -1)
                    premium = model.predict(input_data)[0]

                st.markdown(f"""
                <div class="prediction-result">
                    <div class="pred-label">Estimated Annual Premium</div>
                    <div class="pred-value">₹{premium:,.2f}</div>
                    <div class="pred-sub">INR per year · Based on your health profile</div>
                </div>
                """, unsafe_allow_html=True)

                diff = premium - avg_premium
                if diff > 0:
                    comp_msg = f"Your premium is <strong style='color:#f472b6'>₹{diff:,.0f} higher</strong> than the dataset average (₹{avg_premium:,.0f})."
                else:
                    comp_msg = f"Your premium is <strong style='color:#34d399'>₹{abs(diff):,.0f} lower</strong> than the dataset average (₹{avg_premium:,.0f})."
                st.markdown(f'<div class="compare-card"><h4>📊 How You Compare</h4><p>{comp_msg}</p></div>', unsafe_allow_html=True)

                st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
                st.markdown('<div class="glass-card"><h3>🧠 AI Insights — Why This Premium?</h3></div>', unsafe_allow_html=True)
                for idx, (typ, icon, msg) in enumerate(get_insights(age, gender, bmi, children, smoker, premium, avg_premium)):
                    st.markdown(f'<div class="insight-card insight-{typ}" style="animation-delay:{idx*0.1}s"><span style="font-size:1.2rem">{icon}</span><p>{msg}</p></div>', unsafe_allow_html=True)

                st.session_state.history.insert(0, {
                    'age': age, 'gender': gender, 'bmi': bmi,
                    'children': children, 'smoker': smoker, 'region': region,
                    'premium': premium
                })
                if len(st.session_state.history) > 10:
                    st.session_state.history = st.session_state.history[:10]

    with right_col:
        st.markdown('<div class="glass-card"><h3>📈 Age vs Premium</h3></div>', unsafe_allow_html=True)
        fig1 = px.scatter(df, x="age", y="charges", color="smoker", color_discrete_sequence=[COLORS[0], COLORS[2]], opacity=0.6, labels={"age":"Age","charges":"Premium (₹)","smoker":"Smoker"})
        fig1.update_layout(**CHART_LAYOUT, height=340)
        st.plotly_chart(fig1, width='stretch')

        st.markdown('<div class="glass-card"><h3>⚖️ BMI vs Premium</h3></div>', unsafe_allow_html=True)
        fig2 = px.scatter(df, x="bmi", y="charges", color="smoker", color_discrete_sequence=[COLORS[1], COLORS[3]], opacity=0.6, labels={"bmi":"BMI","charges":"Premium (₹)","smoker":"Smoker"})
        fig2.update_layout(**CHART_LAYOUT, height=340)
        st.plotly_chart(fig2, width='stretch')

    if st.session_state.history:
        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        st.markdown('<div class="glass-card"><h3>🕘 Prediction History</h3></div>', unsafe_allow_html=True)
        for i, h in enumerate(st.session_state.history):
            st.markdown(f"""
            <div class="history-row">
                <span>#{i+1} · {h['gender']}, Age {h['age']}, BMI {h['bmi']:.1f}, {'Smoker' if h['smoker']=='Yes' else 'Non-smoker'}, {h['region']}</span>
                <span class="h-val">₹{h['premium']:,.2f}</span>
            </div>
            """, unsafe_allow_html=True)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PAGE: ANALYTICS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
elif page == "📈 Analytics":
    st.markdown("""
    <div class="hero-banner" style="padding:32px 48px;">
        <h1 style="font-size:2rem;">📈 Analytics Dashboard</h1>
        <p>Deep dive into insurance data patterns and distributions.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="glass-card"><h3>🎂 Age vs Premium</h3></div>', unsafe_allow_html=True)
        fig1 = px.scatter(df, x="age", y="charges", color="smoker", color_discrete_sequence=[COLORS[0], COLORS[2]], opacity=0.65, labels={"age":"Age","charges":"Premium (₹)","smoker":"Smoker"})
        fig1.update_layout(**CHART_LAYOUT, height=380)
        st.plotly_chart(fig1, width='stretch')
    with c2:
        st.markdown('<div class="glass-card"><h3>⚖️ BMI vs Premium</h3></div>', unsafe_allow_html=True)
        fig2 = px.scatter(df, x="bmi", y="charges", color="smoker", color_discrete_sequence=[COLORS[1], COLORS[3]], opacity=0.65, labels={"bmi":"BMI","charges":"Premium (₹)","smoker":"Smoker"})
        fig2.update_layout(**CHART_LAYOUT, height=380)
        st.plotly_chart(fig2, width='stretch')

    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="glass-card"><h3>📍 Premium by Region</h3></div>', unsafe_allow_html=True)
        ra = df.groupby("region")["charges"].mean().reset_index()
        ra.columns = ["Region", "Avg Premium"]
        fig3 = px.bar(ra, x="Region", y="Avg Premium", color="Avg Premium", color_continuous_scale=["#6366f1","#38bdf8","#34d399"], labels={"Avg Premium":"Avg Premium (₹)"})
        fig3.update_layout(**CHART_LAYOUT, height=380, coloraxis_showscale=False)
        fig3.update_traces(marker_line_width=0, marker_cornerradius=8)
        st.plotly_chart(fig3, width='stretch')
    with c4:
        st.markdown('<div class="glass-card"><h3>🚬 Smoker vs Non-Smoker</h3></div>', unsafe_allow_html=True)
        sa = df.groupby("smoker")["charges"].mean().reset_index()
        sa.columns = ["Smoker", "Avg Premium"]
        fig4 = px.pie(sa, values="Avg Premium", names="Smoker", color_discrete_sequence=[COLORS[0], COLORS[2]], hole=0.55)
        fig4.update_layout(**CHART_LAYOUT, height=380)
        fig4.update_traces(textfont_size=14, textfont_color="#fff", textinfo="percent+label")
        st.plotly_chart(fig4, width='stretch')

    st.markdown('<div class="glass-card"><h3>📊 Premium Distribution</h3></div>', unsafe_allow_html=True)
    fig5 = px.histogram(df, x="charges", nbins=50, color_discrete_sequence=["#6366f1"], labels={"charges":"Premium (₹)","count":"Frequency"}, opacity=0.85)
    fig5.update_layout(**CHART_LAYOUT, height=350, bargap=0.08)
    st.plotly_chart(fig5, width='stretch')

    st.markdown('<div class="glass-card"><h3>🔥 Feature Correlation Heatmap</h3></div>', unsafe_allow_html=True)
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    fig6 = go.Figure(data=go.Heatmap(z=corr.values, x=corr.columns.tolist(), y=corr.columns.tolist(), colorscale=[[0,"#0f172a"],[0.5,"#6366f1"],[1,"#38bdf8"]], text=np.round(corr.values,2), texttemplate="%{text}", textfont=dict(size=13, color="#fff")))
    fig6.update_layout(**CHART_LAYOUT, height=420)
    st.plotly_chart(fig6, width='stretch')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PAGE: ABOUT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
else:
    st.markdown("""
    <div class="hero-banner" style="padding:32px 48px;">
        <h1 style="font-size:2rem;">ℹ️ About HealthGuard</h1>
        <p>Learn more about this AI-powered insurance prediction system.</p>
    </div>
    """, unsafe_allow_html=True)

    a1, a2 = st.columns(2)
    with a1:
        st.markdown("""<div class="about-card"><h4>🎯 Purpose</h4><p>HealthGuard Premium Predictor uses machine learning to estimate your annual health insurance premium based on key health and demographic factors. Get instant, data-driven estimates without lengthy quotes.</p></div>""", unsafe_allow_html=True)
        st.markdown("""<div class="about-card"><h4>🧠 How It Works</h4><p>A Random Forest Regressor trained on real-world insurance data analyzes six factors — age, gender, BMI, children, smoking status, and region — to predict your expected annual premium with high accuracy.</p></div>""", unsafe_allow_html=True)
    with a2:
        st.markdown(f"""<div class="about-card"><h4>📊 Dataset</h4><p>Trained on a curated dataset of {len(df):,} insurance records from Kaggle, covering beneficiaries across four US regions with diverse demographic and health profiles.</p></div>""", unsafe_allow_html=True)
        st.markdown("""<div class="about-card"><h4>⚙️ Key Features</h4><p><strong>• Age:</strong> 18–64 years<br><strong>• BMI:</strong> Body Mass Index<br><strong>• Children:</strong> 0–5 dependents<br><strong>• Smoker:</strong> Yes / No<br><strong>• Region:</strong> NE, NW, SE, SW</p></div>""", unsafe_allow_html=True)
    st.markdown("""<div class="about-card" style="text-align:center;margin-top:8px;"><h4>🔒 Disclaimer</h4><p>This tool provides estimates for educational purposes only. Actual premiums may vary. Always consult a licensed insurance provider for official quotes.</p></div>""", unsafe_allow_html=True)

st.markdown("<div style='height:40px'></div>", unsafe_allow_html=True)
st.markdown("""<div style="text-align:center;color:rgba(255,255,255,0.15);font-size:0.78rem;padding-bottom:24px;">
    Developed as an AI-powered ML system · Built with Streamlit & Scikit-Learn · HealthGuard Premium Predictor v2.0
</div>""", unsafe_allow_html=True)