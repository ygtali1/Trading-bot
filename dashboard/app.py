"""
Kripto Trading Bot — Web Arayüzü
Çalıştır: streamlit run dashboard/app.py
"""

import sys
import os
import subprocess
import time
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# Proje kökünü path'e ekle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

st.set_page_config(
    page_title="Kripto Bot",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .buy-card  { background:#0d3b26; border-left:4px solid #00c853; padding:16px; border-radius:8px; }
    .sell-card { background:#3b0d0d; border-left:4px solid #f44336; padding:16px; border-radius:8px; }
    .hold-card { background:#1e1e2e; border-left:4px solid #9e9e9e; padding:16px; border-radius:8px; }
    .signal-text { font-size:2rem; font-weight:700; margin:0; }
    .sub-text    { font-size:0.85rem; color:#aaa; margin-top:4px; }
</style>
""", unsafe_allow_html=True)

try:
    from config import BotConfig
    from data.binance_live import BinanceLive
    from data.fear_greed import FearGreedClient
    from storage.db import DBStorage
    from storage.model_store import ModelStore
    _ok = True
except Exception as e:
    _ok = False
    _err = str(e)

# ─── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.title("📈 Kripto Bot")
    st.markdown("---")
    page = st.radio(
        "Sayfa",
        ["📊 Dashboard", "📋 İşlem Geçmişi", "🤖 Model", "🎓 Eğitim", "⚙️ Ayarlar"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    if st.button("🔄 Yenile", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    auto = st.checkbox("Otomatik yenile (30s)")
    if auto:
        time.sleep(30)
        st.cache_data.clear()
        st.rerun()
    st.caption(f"Son güncelleme: {datetime.now().strftime('%H:%M:%S')}")

if not _ok:
    st.error(f"Modül yükleme hatası: {_err}")
    st.info("Terminalde: `pip install -r requirements.txt`")
    st.stop()


@st.cache_resource
def get_clients():
    cfg    = BotConfig()
    live   = BinanceLive(coin=cfg.coin, interval=cfg.interval)
    live.connect()
    fg     = FearGreedClient()
    db     = DBStorage(path=cfg.db_path)
    store  = ModelStore(model_dir=cfg.model_dir)
    return cfg, live, fg, db, store


@st.cache_data(ttl=60)
def fetch_market(_live, coin, interval):
    price = _live.get_price()
    df    = _live.get_latest_ohlcv(limit=120)
    return price, df


@st.cache_data(ttl=3600)
def fetch_fg(_fg):
    return _fg.get_index(), _fg.get_label()


cfg, live, fg_client, db, store = get_clients()


# ══════════════════════════════════════════════════════════════
#  DASHBOARD
# ══════════════════════════════════════════════════════════════
if page == "📊 Dashboard":
    st.title("📊 Dashboard")

    price, df_ohlcv = fetch_market(live, cfg.coin, cfg.interval)
    fg_index, fg_label = fetch_fg(fg_client)

    # ── Metrikler ─────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        prev  = float(df_ohlcv["close"].iloc[-2]) if df_ohlcv is not None and len(df_ohlcv) > 1 else price
        delta = ((price - prev) / prev * 100) if prev else 0
        st.metric(f"💰 {cfg.coin}", f"${price:,.2f}" if price else "—", f"{delta:+.2f}%")
    with c2:
        if df_ohlcv is not None and len(df_ohlcv) >= 24:
            ch24 = (price - float(df_ohlcv["close"].iloc[-24])) / float(df_ohlcv["close"].iloc[-24]) * 100
        else:
            ch24 = 0
        st.metric("📅 24s Değişim", f"{ch24:+.2f}%")
    with c3:
        st.metric("😱 Fear & Greed", str(fg_index), fg_label)
    with c4:
        st.metric("📝 Toplam İşlem", db.stats()["total"])

    st.markdown("---")

    col_left, col_right = st.columns([1, 2])

    with col_left:
        # Son karar kartı
        st.subheader("Son Karar")
        trades = db.last(1)
        if trades:
            t      = trades[0]
            action = t["action"]
            css    = {"BUY": "buy-card", "SELL": "sell-card", "HOLD": "hold-card"}.get(action, "hold-card")
            icon   = {"BUY": "🟢", "SELL": "🔴", "HOLD": "⚪"}.get(action, "⚪")
            st.markdown(f"""
            <div class="{css}">
                <p class="signal-text">{icon} {action}</p>
                <p class="sub-text">📅 {t['timestamp'][:19].replace('T',' ')}</p>
                <p class="sub-text">💵 ${t['price']:,.2f}</p>
                <p class="sub-text">🤖 Model: {t['model_signal']:+d} | 💬 Sentiment: {t['sentiment']:+d}</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("Henüz işlem kaydı yok.")

        # Fear & Greed gauge
        st.markdown("")
        st.subheader("Fear & Greed")
        fig_fg = go.Figure(go.Indicator(
            mode="gauge+number",
            value=fg_index,
            title={"text": fg_label, "font": {"size": 14}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar":  {"color": "#4fc3f7"},
                "steps": [
                    {"range": [0,  25],  "color": "#f44336"},
                    {"range": [25, 50],  "color": "#ff9800"},
                    {"range": [50, 75],  "color": "#8bc34a"},
                    {"range": [75, 100], "color": "#2196f3"},
                ],
            },
        ))
        fig_fg.update_layout(height=220, margin=dict(t=30, b=10, l=20, r=20),
                             paper_bgcolor="#0e1117", font_color="#fafafa")
        st.plotly_chart(fig_fg, use_container_width=True)

    with col_right:
        st.subheader(f"{cfg.coin} Fiyat Grafiği")
        if df_ohlcv is not None and not df_ohlcv.empty:
            fig = go.Figure(data=[go.Candlestick(
                x=df_ohlcv.index,
                open=df_ohlcv["open"], high=df_ohlcv["high"],
                low=df_ohlcv["low"],   close=df_ohlcv["close"],
                increasing_line_color="#00c853",
                decreasing_line_color="#f44336",
            )])
            # İşlem noktaları
            recent = db.last(30)
            if recent:
                df_tr = pd.DataFrame(recent)
                df_tr["timestamp"] = pd.to_datetime(df_tr["timestamp"])
                for action, sym, color in [("BUY", "triangle-up", "#00c853"), ("SELL", "triangle-down", "#f44336")]:
                    sub = df_tr[df_tr["action"] == action]
                    if not sub.empty:
                        fig.add_trace(go.Scatter(
                            x=sub["timestamp"], y=sub["price"],
                            mode="markers", name=action,
                            marker=dict(symbol=sym, size=14, color=color),
                        ))
            fig.update_layout(
                height=380, xaxis_rangeslider_visible=False,
                plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
                font_color="#fafafa", margin=dict(t=10, b=10),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Fiyat verisi alınamadı.")

    # Son sinyaller tablosu
    st.markdown("---")
    st.subheader("Son Sinyaller")
    recent_trades = db.last(10)
    if recent_trades:
        df_show = pd.DataFrame(recent_trades)
        df_show["timestamp"] = df_show["timestamp"].str[:19].str.replace("T", " ")
        df_show["Karar"] = df_show["action"].map({"BUY": "🟢 AL", "SELL": "🔴 SAT", "HOLD": "⚪ BEKLE"})
        st.dataframe(
            df_show[["timestamp", "coin", "Karar", "price", "model_signal", "sentiment", "amount_usdt"]]
            .rename(columns={"timestamp": "Zaman", "coin": "Coin", "price": "Fiyat ($)",
                             "model_signal": "Model", "sentiment": "Sentiment", "amount_usdt": "USDT"}),
            use_container_width=True, hide_index=True,
        )
    else:
        st.info("Bot çalıştıkça burası dolacak.")


# ══════════════════════════════════════════════════════════════
#  İŞLEM GEÇMİŞİ
# ══════════════════════════════════════════════════════════════
elif page == "📋 İşlem Geçmişi":
    st.title("📋 İşlem Geçmişi")

    stats = db.stats()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Toplam", stats["total"])
    c2.metric("🟢 AL",  stats["buy"])
    c3.metric("🔴 SAT", stats["sell"])
    c4.metric("⚪ BEKLE", stats["hold"])
    st.markdown("---")

    all_trades = db.list()
    if not all_trades:
        st.info("Henüz işlem kaydı yok.")
        st.stop()

    df = pd.DataFrame(all_trades)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Karar Dağılımı")
        counts = df["action"].value_counts().reset_index()
        counts.columns = ["Karar", "Adet"]
        fig_pie = px.pie(
            counts, values="Adet", names="Karar", hole=0.4,
            color="Karar",
            color_discrete_map={"BUY": "#00c853", "SELL": "#f44336", "HOLD": "#9e9e9e"},
        )
        fig_pie.update_layout(paper_bgcolor="#0e1117", font_color="#fafafa", margin=dict(t=20,b=20))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        st.subheader("İşlem Noktaları")
        fig_sc = px.scatter(
            df.tail(100), x="timestamp", y="price", color="action",
            color_discrete_map={"BUY": "#00c853", "SELL": "#f44336", "HOLD": "#9e9e9e"},
            symbol="action",
            symbol_map={"BUY": "triangle-up", "SELL": "triangle-down", "HOLD": "circle"},
        )
        fig_sc.update_layout(paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                              font_color="#fafafa", height=280, margin=dict(t=20,b=20))
        st.plotly_chart(fig_sc, use_container_width=True)

    st.markdown("---")
    st.subheader("Tüm Kayıtlar")
    action_filter = st.multiselect("Filtrele", ["BUY", "SELL", "HOLD"], default=["BUY", "SELL", "HOLD"])
    n_rows = st.selectbox("Göster", [50, 100, 200, 500], index=0)

    df_filtered = df[df["action"].isin(action_filter)].tail(n_rows).sort_values("timestamp", ascending=False)
    df_filtered["price"] = df_filtered["price"].apply(lambda x: f"{x:,.2f}")
    st.dataframe(
        df_filtered[["timestamp", "coin", "action", "price", "model_signal", "sentiment", "amount_usdt", "note"]]
        .rename(columns={"timestamp": "Zaman", "coin": "Coin", "action": "Karar",
                         "price": "Fiyat ($)", "model_signal": "Model", "sentiment": "Sentiment",
                         "amount_usdt": "USDT", "note": "Not"}),
        use_container_width=True, hide_index=True,
    )


# ══════════════════════════════════════════════════════════════
#  MODEL
# ══════════════════════════════════════════════════════════════
elif page == "🤖 Model":
    st.title("🤖 Model")

    models_list = store.list()
    if not models_list:
        st.warning("Henüz eğitilmiş model yok. 🎓 Eğitim sayfasına git.")
        st.stop()

    st.subheader("Kayıtlı Modeller")
    df_m = pd.DataFrame(models_list)
    df_m["Doğruluk"] = (df_m["accuracy"] * 100).round(2).astype(str) + "%"
    df_m["saved_at"] = df_m["saved_at"].str[:19].str.replace("T", " ")
    st.dataframe(
        df_m[["name", "saved_at", "Doğruluk", "coin", "note"]]
        .rename(columns={"name": "Ad", "saved_at": "Tarih", "coin": "Coin", "note": "Not"}),
        use_container_width=True, hide_index=True,
    )

    st.markdown("---")
    st.subheader("Doğruluk Karşılaştırması")
    fig_bar = px.bar(
        df_m.sort_values("accuracy"), x="accuracy", y="name", orientation="h",
        color="accuracy", color_continuous_scale=["#f44336", "#ff9800", "#00c853"],
        range_color=[0.4, 0.8], labels={"accuracy": "Doğruluk", "name": "Model"},
    )
    fig_bar.update_layout(paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                          font_color="#fafafa", coloraxis_showscale=False,
                          margin=dict(t=10,b=10), height=max(200, len(df_m)*45))
    st.plotly_chart(fig_bar, use_container_width=True)

    # XGBoost özellik önemi
    xgb_models = [m["name"] for m in models_list if "xgboost" in m["name"].lower()]
    if xgb_models:
        st.markdown("---")
        st.subheader("Özellik Önemi (XGBoost)")
        selected = st.selectbox("Model seç", xgb_models)
        if st.button("Göster"):
            with st.spinner("Model yükleniyor..."):
                try:
                    from features.models.xgboost_model import XGBoostModel
                    m = XGBoostModel()
                    m.load(store.load(selected))
                    imp = m.feature_importance()
                    df_imp = pd.DataFrame(list(imp.items()), columns=["Özellik", "Önem"]).head(20)
                    fig_imp = px.bar(
                        df_imp.sort_values("Önem"), x="Önem", y="Özellik", orientation="h",
                        color="Önem", color_continuous_scale=["#1565c0", "#4fc3f7", "#00c853"],
                    )
                    fig_imp.update_layout(paper_bgcolor="#0e1117", plot_bgcolor="#0e1117",
                                          font_color="#fafafa", coloraxis_showscale=False,
                                          margin=dict(t=10,b=10), height=500)
                    st.plotly_chart(fig_imp, use_container_width=True)
                except Exception as e:
                    st.error(f"Model yüklenemedi: {e}")


# ══════════════════════════════════════════════════════════════
#  EĞİTİM
# ══════════════════════════════════════════════════════════════
elif page == "🎓 Eğitim":
    st.title("🎓 Model Eğitimi")
    st.info("Eğitim tamamlanana kadar bu sayfada kal.")

    with st.form("train_form"):
        c1, c2 = st.columns(2)
        with c1:
            model_type = st.selectbox("Model", ["xgboost", "lstm"])
            coin       = st.text_input("Coin", value="BTC/USDT")
            interval   = st.selectbox("Mum aralığı", ["1h", "4h", "1d"])
        with c2:
            limit     = st.number_input("Mum sayısı", min_value=500, max_value=10000, value=3000, step=500)
            period    = st.number_input("Etiket periyodu (saat)", min_value=4, max_value=168, value=24)
            threshold = st.slider("Etiket eşiği (%)", 0.5, 10.0, 2.0, 0.5) / 100
        submitted = st.form_submit_button("🚀 Eğitimi Başlat", use_container_width=True)

    if submitted:
        cmd = [
            sys.executable, "pipeline.py",
            "--model", model_type, "--coin", coin,
            "--interval", interval, "--limit", str(int(limit)),
            "--period", str(int(period)), "--threshold", str(threshold),
        ]
        st.markdown("---")
        st.subheader("Çıktı")
        out_box = st.empty()
        progress = st.progress(0, text="Başlatılıyor...")
        log_lines = []
        steps = {"[1/5]": 10, "[2/5]": 30, "[3/5]": 50, "[4/5]": 65, "[5/5]": 80,
                 "Test": 90, "kaydedildi": 100}
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1, cwd=os.path.dirname(os.path.dirname(__file__)))
            for line in iter(proc.stdout.readline, ""):
                line = line.rstrip()
                log_lines.append(line)
                out_box.code("\n".join(log_lines[-40:]))
                for kw, pct in steps.items():
                    if kw in line:
                        progress.progress(pct / 100, text=line[:60])
            proc.wait()
            if proc.returncode == 0:
                progress.progress(1.0, text="✅ Tamamlandı!")
                st.success("Eğitim başarıyla tamamlandı.")
                st.cache_resource.clear()
            else:
                st.error("Eğitim sırasında hata oluştu.")
        except Exception as e:
            st.error(f"Süreç başlatılamadı: {e}")


# ══════════════════════════════════════════════════════════════
#  AYARLAR
# ══════════════════════════════════════════════════════════════
elif page == "⚙️ Ayarlar":
    st.title("⚙️ Ayarlar")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Binance")
        st.write(f"**Coin:** {cfg.coin}")
        st.write(f"**Aralık:** {cfg.interval}")
        st.write(f"**Testnet:** {'✅' if cfg.testnet else '🔴 Canlı!'}")
        st.write(f"**API Key:** {'✅ Ayarlı' if cfg.binance_api_key else '❌ Eksik'}")

        st.markdown("---")
        st.subheader("LLM")
        st.write(f"**Sağlayıcı:** {cfg.llm_provider}")
        if cfg.llm_provider == "groq":
            st.write(f"**Model:** {cfg.groq_model}")
            st.write(f"**API Key:** {'✅' if cfg.groq_api_key else '❌ Eksik'}")
        else:
            st.write(f"**Model:** {cfg.ollama_model}")
            st.write(f"**Host:** {cfg.ollama_host}")

        st.markdown("---")
        st.subheader("Risk Yönetimi")
        st.write(f"**Günlük maks. işlem:** {cfg.max_daily_trades}")
        st.write(f"**Stop-loss:** %{cfg.stop_loss_pct*100:.0f}")
        st.write(f"**Take-profit:** %{cfg.take_profit_pct*100:.0f}")

    with c2:
        st.subheader("ML Modeli")
        st.write(f"**Tip:** {cfg.model_type}")
        st.write(f"**Eğitim verisi:** {cfg.historical_limit} mum")
        st.write(f"**Train/Test:** %{int(cfg.train_ratio*100)} / %{int((1-cfg.train_ratio)*100)}")
        st.write(f"**Etiket periyodu:** {cfg.label_period}h")
        st.write(f"**Etiket eşiği:** %{cfg.label_threshold*100:.0f}")

        st.markdown("---")
        st.subheader("Bot Döngüsü")
        st.write(f"**Döngü:** {cfg.loop_interval // 60} dakika")
        st.write(f"**Sinyal modu:** {cfg.signal_mode}")
        st.write(f"**İşlem miktarı:** ${cfg.trade_amount_usdt} USDT")
        st.write(f"**DB:** `{cfg.db_path}`")
        st.write(f"**Model dizini:** `{cfg.model_dir}`")

    st.markdown("---")
    st.subheader("Komutlar")
    c1, c2, c3 = st.columns(3)
    c1.code("pip install -r requirements.txt")
    c2.code("python pipeline.py --model xgboost")
    c3.code("python bot.py --dry-run")

    st.caption("Ayarları değiştirmek için `.env` dosyasını düzenle.")
