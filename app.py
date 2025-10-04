
import os
import math
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

try:
    import yfinance as yf
except Exception as e:
    st.error("yfinance non installé. Ajoutez 'yfinance' à requirements.txt")
    raise

st.set_page_config(page_title="Barbell Momentum AI", page_icon="💹", layout="wide")

# --------- Helpers ---------
@st.cache_data(show_spinner=False)
def fetch_prices(tickers, period="6mo", interval="1d"):
    if not tickers:
        return pd.DataFrame(), pd.DataFrame()
    data = yf.download(
        tickers,
        period=period,
        interval=interval,
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
    )
    # Normalize
    if isinstance(data.columns, pd.MultiIndex):
        closes = pd.DataFrame({t: data[t]["Adj Close"] for t in tickers}).dropna(how="all")
        vols = pd.DataFrame({t: data[t]["Volume"] for t in tickers}).fillna(0)
    else:
        closes = pd.DataFrame({tickers[0]: data["Adj Close"]})
        vols = pd.DataFrame({tickers[0]: data["Volume"]})
    closes = closes.dropna(how="all")
    vols = vols.reindex_like(closes).fillna(0)
    return closes, vols

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up = np.where(delta > 0, delta, 0.0)
    down = np.where(delta < 0, -delta, 0.0)
    roll_up = pd.Series(up, index=series.index).ewm(alpha=1/period, adjust=False).mean()
    roll_down = pd.Series(down, index=series.index).ewm(alpha=1/period, adjust=False).mean()
    rs = roll_up / roll_down.replace(0, np.nan)
    r = 100 - (100 / (1 + rs))
    return r.fillna(50.0)

def compute_momentum(univ_closes: pd.DataFrame, univ_vols: pd.DataFrame,
                     rsi_min=55, rsi_max=75, min_ret_14d=0.15, min_vol_ratio=1.5):
    rsi_df = univ_closes.apply(rsi, period=14)
    ret_14d = univ_closes.pct_change(14)
    vol_ma20 = univ_vols.rolling(20).mean().replace(0, np.nan)
    vol_ratio = univ_vols / vol_ma20

    last = univ_closes.index.max()
    rows = []
    for t in univ_closes.columns:
        try:
            r = float(rsi_df.loc[last, t])
            r14 = float(ret_14d.loc[last, t])
            vr = float(vol_ratio.loc[last, t])
            p = float(univ_closes.loc[last, t])
        except Exception:
            continue
        passes = (rsi_min <= r <= rsi_max) and (r14 >= min_ret_14d) and (vr >= min_vol_ratio)
        base_score = 0.6*(r14*100) + 0.3*(min(vr, 5.0)/5.0*100) + 0.1*(100 - abs(65 - r))  # heuristic 0-100
        rows.append(dict(ticker=t, price=p, rsi14=r, ret_14d=r14, vol_ratio=vr, base_score=base_score, passes=passes))
    scan = pd.DataFrame(rows).sort_values(["passes","ret_14d","vol_ratio","rsi14"], ascending=[False, False, False, True]).reset_index(drop=True)
    return scan

@st.cache_data(show_spinner=False)
def get_earnings_map(tickers, window_days: int = 10):
    out = {}
    today = dt.date.today()
    horizon = today + dt.timedelta(days=window_days)
    for t in tickers:
        try:
            cal = yf.Ticker(t).get_earnings_dates(limit=12)
            if isinstance(cal, pd.DataFrame) and not cal.empty:
                dates = [d.date() for d in cal.index if isinstance(d, pd.Timestamp)]
                next_dates = [d for d in dates if d >= today]
                next_date = min(next_dates) if next_dates else None
                out[t] = next_date
            else:
                out[t] = None
        except Exception:
            out[t] = None
    return out

def load_universe(default_path: Path) -> list:
    if "universe_upload" in st.session_state and st.session_state["universe_upload"] is not None:
        df = st.session_state["universe_upload"]
        if "ticker" in df.columns:
            tickers = [str(x).strip() for x in df["ticker"].dropna().tolist()]
            return list(dict.fromkeys(tickers))
    if default_path.exists():
        df = pd.read_csv(default_path)
        tickers = [str(x).strip() for x in df["ticker"].dropna().tolist()]
        return list(dict.fromkeys(tickers))
    # fallback hardcoded
    fallback = ["NVDA","MSFT","AAPL","AMZN","GOOGL","META","AVGO","TSLA","AMD","SMCI",
                "PLTR","CRWD","NET","NOW","SNOW","DDOG","SHOP","ABNB","UBER",
                "NIO","LI","XPEV","RIVN","ENPH","FSLR",
                "IOVA","REGN","VRTX","ASML","SAP","LVMH.PA","TTE.PA","BNP.PA",
                "CVNA","GME","AMC","KLAC","LRCX","TSM","INTC","MU","AMAT","XLV","XLK","QQQ","SPY"]
    return fallback

def save_csv(df: pd.DataFrame, path: Path):
    df.to_csv(path, index=False)

def read_history(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])
    return pd.DataFrame(columns=["date","portfolio_value","daily_return","core_value","spec_value","cash_value",
                                 "benchmark_value","benchmark_symbol","max_drawdown","realized_pnl","unrealized_pnl"])

def write_history(df: pd.DataFrame, path: Path):
    df.to_csv(path, index=False)

# ---------- UI Sidebar ----------
with st.sidebar:
    st.markdown("## ⚙️ Paramètres")
    capital = st.number_input("Capital (€)", min_value=1000, value=100000, step=1000)
    core_ratio = st.slider("Part CORE (%)", min_value=60, max_value=90, value=80, step=1) / 100.0
    spec_ratio = 1.0 - core_ratio
    st.caption(f"Part SPEC = {int(spec_ratio*100)} %")
    spec_count = st.slider("Nombre d'actions momentum", 3, 7, 5, 1)
    stop_loss = st.number_input("Stop loss (%)", value=-7.0, step=0.5, help="Ex: -7%")
    take_profit = st.number_input("Take profit (%)", value=20.0, step=0.5, help="Ex: +20%")
    st.markdown("---")
    st.markdown("### 📅 Earnings")
    earn_window = st.slider("Fenêtre (jours)", 3, 30, 10, 1)
    prioritize_earn = st.checkbox("Prioriser les titres avec résultats ≤ fenêtre", value=True)
    st.markdown("---")
    st.markdown("### 💤 Repli (fallback)")
    fallback_ticker = st.selectbox("ETF de repli", ["QQQ","SPY","XLK","XLV"], index=0)
    st.markdown("---")
    up = st.file_uploader("Importer universe.csv (colonne 'ticker')", type=["csv"])
    if up is not None:
        try:
            st.session_state["universe_upload"] = pd.read_csv(up)
            st.success("Universe chargé.")
        except Exception as e:
            st.error(f"Erreur import: {e}")

st.title("💹 Barbell Momentum AI — Concours 1 mois (100.000 €)")

# ---------- Universe & Data ----------
default_universe_path = Path("universe.csv")
universe = load_universe(default_universe_path)
core_list = ["QQQ","MSFT","LVMH.PA","TTE.PA","XLV"]

# Ensure core are in universe for prices
tickers = list(dict.fromkeys(core_list + universe))
with st.spinner("Téléchargement des prix..."):
    closes, vols = fetch_prices(tickers)

if closes.empty:
    st.warning("Aucune donnée chargée. Vérifiez votre connexion ou les tickers.")
    st.stop()

# ---------- Controls ----------
colA, colB, colC = st.columns([1.2,1,1])
with colA:
    scan_btn = st.button("🔎 Scanner le marché", use_container_width=True)
with colB:
    alloc_btn = st.button("📐 Générer l'allocation", use_container_width=True)
with colC:
    refresh_btn = st.button("🔄 Rafraîchir prix", use_container_width=True)
if refresh_btn:
    st.cache_data.clear()
    st.experimental_rerun()

# ---------- Scanner ----------
scan_df = None
if scan_btn or "last_scan" in st.session_state:
    if scan_btn:
        st.session_state.pop("last_selection", None)  # invalidate old selection when rescanning
    univ = [t for t in universe if t in closes.columns]
    univ_closes = closes[univ]
    univ_vols = vols[univ]
    scan_df = compute_momentum(univ_closes, univ_vols)
    # Earnings
    earn_map = get_earnings_map(univ, window_days=earn_window)
    scan_df["next_earnings"] = scan_df["ticker"].map(earn_map)
    today = dt.date.today()
    scan_df["days_to_earn"] = scan_df["next_earnings"].apply(lambda d: (d - today).days if pd.notna(d) and d is not None else None)
    scan_df["within_window"] = scan_df["days_to_earn"].apply(lambda x: (x is not None) and (0 <= x <= earn_window))
    # Momentum score (0-100) + earnings boost
    scan_df["momentum_score"] = scan_df["base_score"].clip(0, 100)
    if prioritize_earn:
        scan_df.loc[scan_df["within_window"]==True, "momentum_score"] += 10
    # Rank
    if prioritize_earn:
        scan_df = scan_df.sort_values(["within_window","momentum_score","ret_14d"], ascending=[False, False, False])
    else:
        scan_df = scan_df.sort_values(["momentum_score","ret_14d"], ascending=[False, False])
    st.session_state["last_scan"] = scan_df.copy()

if "last_scan" in st.session_state:
    st.subheader("📊 Résultats du scan")
    st.dataframe(
        st.session_state["last_scan"].head(25)[["ticker","price","rsi14","ret_14d","vol_ratio","within_window","next_earnings","momentum_score","passes"]],
        use_container_width=True
    )
    top10 = st.session_state["last_scan"].head(10)
    fig = px.bar(top10, x="ticker", y="ret_14d", title="Top 10 — Performance 14 jours")
    st.plotly_chart(fig, use_container_width=True)

# ---------- Allocation ----------
plan_path = Path("barbell_trade_plan.csv")
logs_path = Path("barbell_debug_summary.txt")

def build_allocation(scan_df):
    # Select speculative tickers
    selected = []
    if scan_df is not None and not scan_df.empty:
        selected = scan_df[scan_df["passes"]==True].head(spec_count)["ticker"].tolist()
        if prioritize_earn:
            # stable order based on sorting already applied
            selected = selected[:spec_count]
    fallback_active = False
    if len(selected) == 0:
        fallback_active = True
        selected = [fallback_ticker]

    last_date = closes.index.max().date()
    # Core allocation
    core_cap = capital * core_ratio
    per_core = core_cap / len(core_list)
    rows = []
    for t in core_list:
        price = float(closes[t].iloc[-1])
        qty = math.floor(per_core / price) if price > 0 else 0
        rows.append(dict(date=last_date, bucket="CORE", ticker=t, price=round(price,4),
                         target_amount_eur=round(per_core,2), target_qty=int(qty),
                         stop_loss_pct=stop_loss/100.0, take_profit_pct=take_profit/100.0, is_fallback=False))
    # Spec allocation
    spec_cap = capital * spec_ratio
    per_spec = spec_cap / len(selected)
    for t in selected:
        price = float(closes[t].iloc[-1])
        qty = math.floor(per_spec / price) if price > 0 else 0
        rows.append(dict(date=last_date, bucket="SPEC (fallback)" if fallback_active else "SPEC", ticker=t, price=round(price,4),
                         target_amount_eur=round(per_spec,2), target_qty=int(qty),
                         stop_loss_pct=stop_loss/100.0, take_profit_pct=take_profit/100.0, is_fallback=fallback_active))
    plan = pd.DataFrame(rows)
    # Save & logs
    save_csv(plan, plan_path)
    top15 = (st.session_state.get("last_scan") or pd.DataFrame()).head(15)
    with open(logs_path, "w", encoding="utf-8") as f:
        f.write(f"Date: {last_date}\nCapital: €{capital:,.2f}\nCore ratio: {core_ratio:.2f} | Spec ratio: {spec_ratio:.2f}\n")
        f.write("---- Core allocation ----\n")
        for t in core_list:
            f.write(f"{t}\n")
        f.write("---- Spec scan (top 15) ----\n")
        try:
            f.write(top15.to_string(index=False))
        except Exception:
            f.write("N/A")
        if plan["is_fallback"].any():
            f.write(f"\n⚠️ Fallback activé : {fallback_ticker}\n")
    return plan

if alloc_btn or "current_plan" in st.session_state:
    if alloc_btn:
        st.session_state["current_plan"] = build_allocation(st.session_state.get("last_scan"))
    st.subheader("📐 Plan d'allocation")
    st.dataframe(st.session_state["current_plan"], use_container_width=True)
    # Donut chart
    core_total = float(st.session_state["current_plan"].query("bucket.str.startswith('CORE')", engine="python")["target_amount_eur"].sum())
    spec_total = float(st.session_state["current_plan"].query("bucket.str.startswith('SPEC')", engine="python")["target_amount_eur"].sum())
    donut = px.pie(values=[core_total, spec_total], names=["Core","Spéculatif"], title="Répartition Core vs Spéculatif")
    st.plotly_chart(donut, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        if plan_path.exists():
            st.download_button("⬇️ Télécharger plan CSV", data=plan_path.read_bytes(), file_name="barbell_trade_plan.csv", mime="text/csv", use_container_width=True)
        if logs_path.exists():
            st.download_button("⬇️ Télécharger logs", data=logs_path.read_bytes(), file_name="barbell_debug_summary.txt", use_container_width=True)
    with col2:
        st.info("Règles: STOP = {:.1f}% | TP = +{:.1f}%".format(stop_loss, take_profit))

# ---------- P&L simple (snapshot) ----------
hist_path = Path("performance_history.csv")
history = read_history(hist_path)

st.markdown("---")
st.subheader("📈 Suivi de performance (simplifié)")
snap_col1, snap_col2, snap_col3 = st.columns(3)

def compute_snapshot(plan_df: pd.DataFrame) -> dict:
    if plan_df is None or plan_df.empty:
        return dict(date=dt.date.today(), portfolio_value=capital, daily_return=0.0, core_value=0.0, spec_value=0.0,
                    cash_value=capital, benchmark_value=capital, benchmark_symbol="QQQ",
                    max_drawdown=0.0, realized_pnl=0.0, unrealized_pnl=0.0)
    # value calc
    total = 0.0
    core_v = 0.0
    spec_v = 0.0
    for _, row in plan_df.iterrows():
        t = row["ticker"]
        qty = row["target_qty"]
        price = float(closes[t].iloc[-1]) if t in closes.columns else 0.0
        val = qty * price
        total += val
        if str(row["bucket"]).startswith("CORE"):
            core_v += val
        else:
            spec_v += val
    cash = max(0.0, capital - (core_v + spec_v))
    # daily return approx (vs yesterday if history exists)
    today = dt.date.today()
    if not history.empty:
        yday_val = float(history.sort_values("date")["portfolio_value"].iloc[-1])
        dret = (total - yday_val) / yday_val if yday_val > 0 else 0.0
        peak = float(history["portfolio_value"].max())
        mdd = (total - peak) / peak if peak > 0 else 0.0
    else:
        dret = 0.0
        mdd = 0.0
    snap = dict(date=today, portfolio_value=total, daily_return=dret, core_value=core_v, spec_value=spec_v, cash_value=cash,
                benchmark_value=np.nan, benchmark_symbol="QQQ", max_drawdown=mdd, realized_pnl=0.0, unrealized_pnl=0.0)
    return snap

with snap_col1:
    save_snap = st.button("💾 Enregistrer le snapshot du jour", use_container_width=True)
with snap_col2:
    if not history.empty:
        dl = st.download_button("⬇️ Exporter l'historique CSV", data=hist_path.read_bytes(), file_name="performance_history.csv", use_container_width=True)
with snap_col3:
    reset = st.button("🗑️ Réinitialiser l'historique", use_container_width=True)

if reset:
    if hist_path.exists():
        hist_path.unlink(missing_ok=True)
    history = read_history(hist_path)
    st.success("Historique réinitialisé.")

if save_snap:
    plan_df = st.session_state.get("current_plan")
    snap = compute_snapshot(plan_df)
    df = read_history(hist_path)
    if not df.empty and (pd.to_datetime(df["date"]).dt.date == snap["date"]).any():
        # update same-day row
        idx = pd.to_datetime(df["date"]).dt.date == snap["date"]
        for k, v in snap.items():
            df.loc[idx, k] = v
    else:
        df = pd.concat([df, pd.DataFrame([snap])], ignore_index=True)
    write_history(df, hist_path)
    history = df
    st.success("Snapshot enregistré.")

if not history.empty:
    k1, k2, k3, k4 = st.columns(4)
    last = history.sort_values("date").iloc[-1]
    k1.metric("Valeur portefeuille (€)", f"{last['portfolio_value']:,.0f}".replace(",", " "))
    k2.metric("P&L jour (%)", f"{last['daily_return']*100:,.2f}%")
    k3.metric("Core (€)", f"{last['core_value']:,.0f}".replace(",", " "))
    k4.metric("Spec (€)", f"{last['spec_value']:,.0f}".replace(",", " "))

    fig_line = go.Figure()
    fig_line.add_trace(go.Scatter(x=history["date"], y=history["portfolio_value"], mode="lines", name="Portefeuille"))
    st.plotly_chart(fig_line, use_container_width=True)
else:
    st.info("Pas encore d'historique. Générez un plan puis cliquez 'Enregistrer le snapshot du jour'.")

st.markdown("---")
st.caption("Made by Gloire N’kela Ouad × ChatGPT — Barbell Momentum AI")
