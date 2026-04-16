import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import IsolationForest

st.set_page_config(
    page_title="Global Energy Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

COUNTRY_COLORS = {
    "France":        "#1f77b4",
    "United States": "#ff7f0e",
    "Canada":        "#2ca02c",
}

# ─── DATA ────────────────────────────────────────────────────────────────────

@st.cache_data
def load_and_process(path):
    raw = pd.read_csv(path)
    cols = ['country', 'year', 'population',
            'primary_energy_consumption',
            'renewables_consumption',
            'fossil_fuel_consumption']
    df = raw[cols].copy()
    df = df[df['country'].isin(['France', 'United States', 'Canada'])]
    df = df.dropna(subset=['primary_energy_consumption',
                            'renewables_consumption',
                            'fossil_fuel_consumption'])
    df['renew_share']  = df['renewables_consumption']  / df['primary_energy_consumption']
    df['fossil_share'] = df['fossil_fuel_consumption'] / df['primary_energy_consumption']
    df['annual_change'] = df.groupby('country')['primary_energy_consumption'].diff()
    df = df.sort_values(['country', 'year'])
    return df

@st.cache_resource
def train_model(df):
    dft = df.copy()
    dft['target_next_year'] = dft.groupby('country')['primary_energy_consumption'].shift(-1)
    dft = dft.dropna(subset=['target_next_year', 'primary_energy_consumption', 'renewables_consumption'])
    X = dft[['year', 'primary_energy_consumption', 'renewables_consumption']]
    y = dft['target_next_year']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    coeffs = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
    return model, rmse, r2, mse, X_test, y_test, y_pred, coeffs

def compute_kpis(df, country):
    dfc  = df[df['country'] == country].sort_values('year')
    last = dfc.iloc[-1]
    prev = dfc.iloc[-2]
    renew_share   = last['renewables_consumption'] / last['primary_energy_consumption'] * 100
    growth_rate   = (last['primary_energy_consumption'] - prev['primary_energy_consumption']) / prev['primary_energy_consumption'] * 100
    energy_capita = last['primary_energy_consumption'] / last['population']
    return {
        "Renewable Share (%)":       round(renew_share,   2),
        "YoY Growth Rate (%)":       round(growth_rate,   3),
        "Energy per Capita (TWh/p)": round(energy_capita, 4),
        "Primary Consumption":       round(last['primary_energy_consumption'], 2),
        "Latest Year":               int(last['year']),
    }

def make_forecast(df, model, rmse, country, n_years):
    last_row = df[df['country'] == country].sort_values('year').iloc[-1]
    cp, cr   = last_row['primary_energy_consumption'], last_row['renewables_consumption']
    cur_year = last_row['year']
    rows = []
    for i in range(1, n_years + 1):
        ny   = cur_year + i
        Xi   = pd.DataFrame([[ny, cp, cr]],
                             columns=['year', 'primary_energy_consumption', 'renewables_consumption'])
        pred = model.predict(Xi)[0]
        rows.append({"Year": int(ny),
                     "Predicted (TWh)": round(pred, 2),
                     "Lower Bound":     round(pred - rmse, 2),
                     "Upper Bound":     round(pred + rmse, 2)})
        cp = pred
    return pd.DataFrame(rows)

def run_anomaly(df, country, contamination):
    dfa = df[df['country'] == country].sort_values('year').copy()
    iso = IsolationForest(n_estimators=100, contamination=contamination, random_state=42)
    dfa['anomaly'] = iso.fit_predict(dfa[['primary_energy_consumption']])
    return dfa, dfa[dfa['anomaly'] == -1]

# ─── LOAD ─────────────────────────────────────────────────────────────────────

df = load_and_process("World Energy Consumption.csv")
model, rmse, r2, mse, X_test, y_test, y_pred, coeffs = train_model(df)

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚡ Energy Dashboard")
    st.caption("France · United States · Canada")
    st.divider()
    page = st.radio("Navigation", [
        "🏠  Overview",
        "📈  Trends",
        "🤖  ML Model",
        "🔮  Forecast",
        "🚨  Anomaly Detection",
        "📊  KPIs",
    ])
    st.divider()
    st.caption(f"Model RMSE : **{rmse:.1f}** TWh")
    st.caption(f"Model R²   : **{r2:.4f}**")

# ─── OVERVIEW ─────────────────────────────────────────────────────────────────

if page == "🏠  Overview":
    st.title("⚡ Global Energy Dashboard")
    st.caption("Primary energy · Renewables · ML Forecast · Anomaly Detection")
    st.divider()

    # KPI cards
    cols = st.columns(3)
    for i, country in enumerate(["France", "United States", "Canada"]):
        kpis = compute_kpis(df, country)
        with cols[i]:
            st.markdown(f"### {country}")
            c1, c2 = st.columns(2)
            c1.metric("🌿 Renewables",  f"{kpis['Renewable Share (%)']:.1f} %")
            c2.metric("📈 YoY Growth",  f"{kpis['YoY Growth Rate (%)']:+.2f} %")
            st.metric("⚡ Primary Consumption", f"{kpis['Primary Consumption']:,.0f} TWh",
                      help=f"Latest year: {kpis['Latest Year']}")

    st.divider()

    # Bar chart comparaison derniere annee
    latest_year = df.groupby('country')['year'].max().min()
    df_latest   = df[df['year'] == latest_year]

    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader(f"Primary Energy ({int(latest_year)})")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        bars = ax.bar(df_latest['country'],
                      df_latest['primary_energy_consumption'],
                      color=[COUNTRY_COLORS[c] for c in df_latest['country']],
                      width=0.5, edgecolor='white', linewidth=0.5)
        ax.bar_label(bars, fmt='%.0f', padding=4, fontsize=9)
        ax.set_ylabel("TWh"); ax.grid(axis='y', linestyle='--', alpha=0.4)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    with col_b:
        st.subheader(f"Renewable Share ({int(latest_year)})")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        shares = df_latest['renew_share'] * 100
        bars = ax.bar(df_latest['country'], shares,
                      color=[COUNTRY_COLORS[c] for c in df_latest['country']],
                      width=0.5, edgecolor='white', linewidth=0.5)
        ax.bar_label(bars, fmt='%.1f%%', padding=4, fontsize=9)
        ax.set_ylabel("%"); ax.set_ylim(0, 100)
        ax.grid(axis='y', linestyle='--', alpha=0.4)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    # Evolution annuelle
    st.divider()
    st.subheader("Annual Change in Primary Consumption")
    country_ov = st.selectbox("Country", df['country'].unique(), key="ov_country")
    dfc_ov = df[df['country'] == country_ov].sort_values('year').dropna(subset=['annual_change'])
    fig, ax = plt.subplots(figsize=(11, 3.5))
    colors_bar = ['#e74c3c' if v < 0 else '#2ecc71' for v in dfc_ov['annual_change']]
    ax.bar(dfc_ov['year'], dfc_ov['annual_change'], color=colors_bar, width=0.8)
    ax.axhline(0, color='white', linewidth=0.8)
    ax.set_xlabel("Year"); ax.set_ylabel("ΔTWh")
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.spines[['top','right']].set_visible(False)
    st.pyplot(fig); plt.close()

# ─── TRENDS ───────────────────────────────────────────────────────────────────

elif page == "📈  Trends":
    st.title("📈 Historical Trends")
    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs([
        "Primary Energy", "Renewables", "Fossil Fuels", "Energy Mix"])

    with tab1:
        fig, ax = plt.subplots(figsize=(11, 5))
        for country in df['country'].unique():
            dfc = df[df['country'] == country]
            ax.plot(dfc['year'], dfc['primary_energy_consumption'],
                    label=country, color=COUNTRY_COLORS[country], linewidth=2)
        ax.set_title("Primary Energy Consumption Over Time")
        ax.set_xlabel("Year"); ax.set_ylabel("TWh")
        ax.legend(); ax.grid(True, linestyle='--', alpha=0.4)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    with tab2:
        fig, ax = plt.subplots(figsize=(11, 5))
        for country in df['country'].unique():
            dfc = df[df['country'] == country]
            ax.plot(dfc['year'], dfc['renewables_consumption'],
                    label=country, color=COUNTRY_COLORS[country], linewidth=2)
        ax.set_title("Renewables Consumption Over Time")
        ax.set_xlabel("Year"); ax.set_ylabel("TWh")
        ax.legend(); ax.grid(True, linestyle='--', alpha=0.4)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    with tab3:
        fig, ax = plt.subplots(figsize=(11, 5))
        for country in df['country'].unique():
            dfc = df[df['country'] == country]
            ax.plot(dfc['year'], dfc['fossil_fuel_consumption'],
                    label=country, color=COUNTRY_COLORS[country], linewidth=2)
        ax.set_title("Fossil Fuel Consumption Over Time")
        ax.set_xlabel("Year"); ax.set_ylabel("TWh")
        ax.legend(); ax.grid(True, linestyle='--', alpha=0.4)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    with tab4:
        country_mix = st.selectbox("Country", df['country'].unique(), key="mix")
        dfc = df[df['country'] == country_mix].sort_values('year')
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.stackplot(dfc['year'],
                     dfc['renewables_consumption'],
                     dfc['fossil_fuel_consumption'],
                     labels=['Renewables', 'Fossil Fuels'],
                     colors=['#2ecc71', '#e67e22'], alpha=0.85)
        ax.set_title(f"Energy Mix — {country_mix}")
        ax.set_xlabel("Year"); ax.set_ylabel("TWh")
        ax.legend(loc='upper left')
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    # Year range filter
    st.divider()
    st.subheader("Zoom on a time period")
    year_min, year_max = int(df['year'].min()), int(df['year'].max())
    y_from, y_to = st.slider("Year range", year_min, year_max,
                              (year_min, year_max), key="year_range")
    country_zoom = st.selectbox("Country", df['country'].unique(), key="zoom_c")
    dfc_z = df[(df['country'] == country_zoom) &
               (df['year'] >= y_from) & (df['year'] <= y_to)]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(dfc_z['year'], dfc_z['primary_energy_consumption'],
            color=COUNTRY_COLORS[country_zoom], linewidth=2, label="Primary")
    ax.fill_between(dfc_z['year'], dfc_z['primary_energy_consumption'],
                    alpha=0.15, color=COUNTRY_COLORS[country_zoom])
    ax.set_xlabel("Year"); ax.set_ylabel("TWh")
    ax.set_title(f"{country_zoom} — {y_from} to {y_to}")
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.spines[['top','right']].set_visible(False)
    st.pyplot(fig); plt.close()

# ─── ML MODEL ─────────────────────────────────────────────────────────────────

elif page == "🤖  ML Model":
    st.title("🤖 ML Model — Linear Regression")
    st.caption("Trained to predict next-year primary energy consumption from current year features.")
    st.divider()

    # Metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("R² Score", f"{r2:.4f}", help="Closer to 1 = better fit")
    m2.metric("RMSE",     f"{rmse:.2f} TWh", help="Average prediction error")
    m3.metric("MSE",      f"{mse:.2f}")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Actual vs Predicted")
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(y_test, y_pred, alpha=0.6, color='teal', s=40, label="Predictions")
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, 'r--', lw=1.5, label="Perfect accuracy")
        ax.set_xlabel("Actual Consumption (T+1)")
        ax.set_ylabel("Predicted Consumption (T+1)")
        ax.legend(); ax.grid(True, linestyle='--', alpha=0.4)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    with col2:
        st.subheader("Residuals Distribution")
        residuals = y_test.values - y_pred
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.hist(residuals, bins=20, color='steelblue', edgecolor='white', alpha=0.85)
        ax.axvline(0, color='red', linestyle='--', linewidth=1.5)
        ax.set_xlabel("Residual (Actual - Predicted)")
        ax.set_ylabel("Count")
        ax.set_title("Residuals should be centered around 0")
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    st.divider()
    st.subheader("Feature Importance (Coefficients)")
    fig, ax = plt.subplots(figsize=(7, 3))
    colors_coef = ['#2ecc71' if v > 0 else '#e74c3c' for v in coeffs['Coefficient']]
    ax.barh(coeffs.index, coeffs['Coefficient'], color=colors_coef, edgecolor='white')
    ax.axvline(0, color='white', linewidth=0.8)
    ax.set_xlabel("Coefficient value")
    ax.grid(axis='x', linestyle='--', alpha=0.4)
    ax.spines[['top','right']].set_visible(False)
    st.pyplot(fig); plt.close()
    st.dataframe(coeffs.style.format({"Coefficient": "{:.4f}"}), use_container_width=True)

# ─── FORECAST ─────────────────────────────────────────────────────────────────

elif page == "🔮  Forecast":
    st.title("🔮 Energy Forecast")
    st.caption("Iterative prediction — each year's output feeds the next year's input.")
    st.info("📌 **Δ vs Last Real (TWh)** : difference between the predicted consumption and the last known real value. A **positive** value means the country is expected to consume **more** energy than today. A **negative** value means a **decline**. **Δ %** expresses the same gap as a percentage.")
    st.divider()

    col_ctrl1, col_ctrl2 = st.columns(2)
    country_f = col_ctrl1.selectbox("Country", df['country'].unique(), key="fc_country")
    n_years   = col_ctrl2.slider("Projection horizon (years)", 1, 10, 5)

    df_fc = make_forecast(df, model, rmse, country_f, n_years)

    # Historical + forecast on same chart
    dfc_hist = df[df['country'] == country_f].sort_values('year')

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(dfc_hist['year'], dfc_hist['primary_energy_consumption'],
            color=COUNTRY_COLORS[country_f], linewidth=2, label="Historical")
    ax.plot(df_fc['Year'], df_fc['Predicted (TWh)'],
            color=COUNTRY_COLORS[country_f], linewidth=2,
            linestyle='--', marker='o', markersize=5, label="Forecast")
    ax.fill_between(df_fc['Year'], df_fc['Lower Bound'], df_fc['Upper Bound'],
                    alpha=0.15, color=COUNTRY_COLORS[country_f], label="Uncertainty (±RMSE)")
    # vertical line at last real year
    last_real = int(dfc_hist['year'].max())
    ax.axvline(last_real, color='grey', linestyle=':', linewidth=1.2, label=f"Last real data ({last_real})")
    ax.set_title(f"Energy Forecast — {country_f} (+{n_years} years)")
    ax.set_xlabel("Year"); ax.set_ylabel("Primary Energy Consumption (TWh)")
    ax.legend(); ax.grid(True, linestyle='--', alpha=0.4)
    ax.spines[['top','right']].set_visible(False)
    st.pyplot(fig); plt.close()

    st.divider()

    # Forecast table with delta vs last real
    last_real_val  = dfc_hist["primary_energy_consumption"].iloc[-1]
    last_real_year = int(dfc_hist["year"].iloc[-1])
    df_fc[f'Δ vs {last_real_year} (TWh)'] = (df_fc['Predicted (TWh)'] - last_real_val).round(2)
    df_fc[f'Δ vs {last_real_year} (%)'] = ((df_fc['Predicted (TWh)'] - last_real_val) / last_real_val * 100).round(2)

    st.subheader("Forecast Table")
    st.dataframe(
        df_fc.set_index("Year").style
            .format({
                "Predicted (TWh)":    "{:,.2f}",
                "Lower Bound":        "{:,.2f}",
                "Upper Bound":        "{:,.2f}",
                f"Δ vs {last_real_year} (TWh)": "{:+,.2f}",
                f"Δ vs {last_real_year} (%)": "{:+.2f}%",
            })
            .background_gradient(subset=["Predicted (TWh)"], cmap="Blues"),
        use_container_width=True
    )

    # Compare all countries
    st.divider()
    st.subheader("Compare Forecast — All Countries")
    fig, ax = plt.subplots(figsize=(12, 5))
    for country in ["France", "United States", "Canada"]:
        dfc_h = df[df['country'] == country].sort_values('year')
        df_fc_c = make_forecast(df, model, rmse, country, n_years)
        ax.plot(dfc_h['year'], dfc_h['primary_energy_consumption'],
                color=COUNTRY_COLORS[country], linewidth=1.8)
        ax.plot(df_fc_c['Year'], df_fc_c['Predicted (TWh)'],
                color=COUNTRY_COLORS[country], linestyle='--',
                linewidth=1.8, label=country)
    ax.axvline(last_real, color='grey', linestyle=':', linewidth=1)
    ax.set_xlabel("Year"); ax.set_ylabel("TWh")
    ax.set_title("Historical + Forecast — All Countries")
    ax.legend(); ax.grid(True, linestyle='--', alpha=0.4)
    ax.spines[['top','right']].set_visible(False)
    st.pyplot(fig); plt.close()

# ─── ANOMALY ──────────────────────────────────────────────────────────────────

elif page == "🚨  Anomaly Detection":
    st.title("🚨 Anomaly Detection — Isolation Forest")
    st.divider()

    col_a1, col_a2 = st.columns(2)
    country_a     = col_a1.selectbox("Country", df['country'].unique(), key="anom_c")
    contamination = col_a2.slider("Contamination rate", 0.05, 0.30, 0.10, 0.01,
                                   help="Expected % of anomalous years in the data")

    dfa, anomalies = run_anomaly(df, country_a, contamination)

    # Alert
    if len(anomalies) > 0:
        st.warning(f"⚠️  **{len(anomalies)} anomalous year(s)** detected for {country_a}.")
    else:
        st.success("✅ No anomalies detected with current settings.")

    col_b1, col_b2 = st.columns([2, 1])

    with col_b1:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(dfa['year'], dfa['primary_energy_consumption'],
                color=COUNTRY_COLORS[country_a], linewidth=2, zorder=1, label="Consumption")
        ax.scatter(anomalies['year'], anomalies['primary_energy_consumption'],
                   color='red', s=90, zorder=2, edgecolors='white',
                   linewidths=0.8, label=f"Anomaly ({len(anomalies)})")
        # Annotate anomaly years
        for _, row in anomalies.iterrows():
            ax.annotate(str(int(row['year'])),
                        (row['year'], row['primary_energy_consumption']),
                        textcoords="offset points", xytext=(0, 10),
                        ha='center', fontsize=8, color='red')
        ax.set_title(f"Anomaly Detection — {country_a}")
        ax.set_xlabel("Year"); ax.set_ylabel("TWh")
        ax.legend(); ax.grid(True, linestyle='--', alpha=0.4)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    with col_b2:
        st.subheader("Anomalous Years")
        if not anomalies.empty:
            display_anom = anomalies[['year', 'primary_energy_consumption',
                                      'renewables_consumption']].copy()
            display_anom.columns = ['Year', 'Primary (TWh)', 'Renewables (TWh)']
            st.dataframe(display_anom.set_index('Year')
                         .style.format("{:,.2f}"), use_container_width=True)
        else:
            st.info("No anomalies to display.")

    # Score distribution
    st.divider()
    st.subheader("Consumption Distribution")
    fig, ax = plt.subplots(figsize=(10, 3.5))
    normal_vals   = dfa[dfa['anomaly'] ==  1]['primary_energy_consumption']
    anomaly_vals  = dfa[dfa['anomaly'] == -1]['primary_energy_consumption']
    ax.hist(normal_vals,  bins=20, color='steelblue', alpha=0.75, label='Normal',  edgecolor='white')
    ax.hist(anomaly_vals, bins=10, color='red',       alpha=0.85, label='Anomaly', edgecolor='white')
    ax.set_xlabel("Primary Energy Consumption (TWh)")
    ax.set_ylabel("Count")
    ax.legend(); ax.grid(True, linestyle='--', alpha=0.4)
    ax.spines[['top','right']].set_visible(False)
    st.pyplot(fig); plt.close()

# ─── KPIs ─────────────────────────────────────────────────────────────────────

elif page == "📊  KPIs":
    st.title("📊 Key Performance Indicators")
    st.divider()

    country_k = st.selectbox("Country", df['country'].unique(), key="kpi_c")
    kpis = compute_kpis(df, country_k)
    dfc  = df[df['country'] == country_k].sort_values('year')

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🌿 Renewable Share",    f"{kpis['Renewable Share (%)']:.1f} %")
    k2.metric("📈 YoY Growth",         f"{kpis['YoY Growth Rate (%)']:+.2f} %")
    k3.metric("👤 Energy / Capita",    f"{kpis['Energy per Capita (TWh/p)']:.4f}")
    k4.metric("⚡ Primary Consumption",f"{kpis['Primary Consumption']:,.0f} TWh")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Renewable Share Over Time")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.fill_between(dfc['year'], dfc['renew_share'] * 100,
                        alpha=0.2, color='#2ecc71')
        ax.plot(dfc['year'], dfc['renew_share'] * 100,
                color='#2ecc71', linewidth=2)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter())
        ax.set_xlabel("Year"); ax.set_ylabel("Share (%)")
        ax.set_title(f"Renewable Share — {country_k}")
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    with col2:
        st.subheader("Fossil Fuel Share Over Time")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.fill_between(dfc['year'], dfc['fossil_share'] * 100,
                        alpha=0.2, color='#e67e22')
        ax.plot(dfc['year'], dfc['fossil_share'] * 100,
                color='#e67e22', linewidth=2)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter())
        ax.set_xlabel("Year"); ax.set_ylabel("Share (%)")
        ax.set_title(f"Fossil Fuel Share — {country_k}")
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.spines[['top','right']].set_visible(False)
        st.pyplot(fig); plt.close()

    st.divider()

    # KPI evolution over time
    st.subheader("Energy per Capita Over Time")
    dfc_cap = dfc.dropna(subset=['population'])
    dfc_cap = dfc_cap.copy()
    dfc_cap['energy_capita'] = dfc_cap['primary_energy_consumption'] / dfc_cap['population']
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(dfc_cap['year'], dfc_cap['energy_capita'],
            color=COUNTRY_COLORS[country_k], linewidth=2)
    ax.fill_between(dfc_cap['year'], dfc_cap['energy_capita'],
                    alpha=0.15, color=COUNTRY_COLORS[country_k])
    ax.set_xlabel("Year"); ax.set_ylabel("TWh per person")
    ax.set_title(f"Energy per Capita — {country_k}")
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.spines[['top','right']].set_visible(False)
    st.pyplot(fig); plt.close()

    # Compare all 3 countries KPIs
    st.divider()
    st.subheader("KPI Comparison — All Countries")
    kpi_rows = []
    for c in ["France", "United States", "Canada"]:
        k = compute_kpis(df, c)
        k['Country'] = c
        kpi_rows.append(k)
    df_kpi = pd.DataFrame(kpi_rows).set_index('Country')
    st.dataframe(
        df_kpi.style.format({
            "Renewable Share (%)":       "{:.2f} %",
            "YoY Growth Rate (%)":       "{:+.3f} %",
            "Energy per Capita (TWh/p)": "{:.4f}",
            "Primary Consumption":       "{:,.2f} TWh",
        }).background_gradient(subset=["Renewable Share (%)"], cmap="Greens")
          .background_gradient(subset=["Primary Consumption"], cmap="Oranges"),
        use_container_width=True
    )

    with st.expander("📋 Raw Data"):
        st.dataframe(
            dfc[['year', 'primary_energy_consumption', 'renewables_consumption',
                 'fossil_fuel_consumption', 'renew_share', 'fossil_share', 'population']]
            .set_index('year')
            .style.format("{:,.3f}"),
            use_container_width=True
        )