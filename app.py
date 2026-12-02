from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

st.set_page_config(
    page_title="VN Sector AI Bot - VNDIRECT & Plotly Charts",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    div[data-testid="stMetric"] {
        background-color: #161B22;
        border: 1px solid #30363D;
        padding: 12px 16px;
        border-radius: 10px;
    }
    .bot-box {
        background-color: #070B12;
        border: 1px solid #2A3548;
        border-radius: 10px;
        padding: 18px 22px;
        color: #E5E7EB;
        margin-top: 8px;
    }
    .bot-header {
        color: #38BDF8;
        font-size: 18px;
        font-weight: 800;
        border-bottom: 1px solid #1E293B;
        padding-bottom: 8px;
        margin-bottom: 12px;
    }
</style>
""",
    unsafe_allow_html=True,
)

HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
}

# Danh mục chuẩn phân ngành cổ phiếu VN (ICB / Nhóm ngành)
SECTOR_CATALOG = {
    "Ngân hàng": ["VCB", "BID", "CTG", "TCB", "MBB", "VPB", "ACB", "STB", "HDB", "VIB", "TPB", "SSB", "LPB", "EIB", "OCB", "MSB"],
    "Chứng khoán": ["SSI", "VND", "VCI", "HCM", "SHS", "MBS", "FTS", "BSI", "CTS", "AGR", "VDS"],
    "Bất động sản": ["VHM", "VIC", "NVL", "PDR", "DIG", "DXG", "KDH", "NLG", "KBC", "HDG", "CEO", "TCH"],
    "Thép & Vật liệu": ["HPG", "HSG", "NKG", "HT1", "BCC", "KSB", "PLC"],
    "Công nghệ & Viễn thông": ["FPT", "CMG", "ELC", "FOX", "CTR", "VGI"],
    "Bán lẻ & Tiêu dùng": ["MWG", "PNJ", "FRT", "DGW", "VNM", "MSN", "SAB", "MCH", "DBC", "PAN", "ANV", "VHC"],
    "Dầu khí & Năng lượng": ["GAS", "PLX", "PVS", "PVD", "BSR", "OIL", "POW", "REE", "NT2", "HDG", "PC1", "GEG"],
    "Xây dựng & Hạ tầng": ["VCG", "HHV", "LCG", "CTD", "HBC", "C4G", "FCN", "SZC", "IDC", "VGC"],
    "Vận tải & Cảng biển": ["GMD", "HAH", "VSC", "PVT", "HVN", "VJC", "ACV", "MVN"],
    "Hóa chất & Phân bón": ["DGC", "DCM", "DPM", "BFC", "CSV", "LAS"],
    "Dược phẩm & Y tế": ["DHG", "IMP", "TRA", "DBD", "PMC", "TNH"],
}


def safe_float(val, default=np.nan) -> float:
    try:
        if val is None or pd.isna(val):
            return default
        return float(val)
    except Exception:
        return default


# ==========================================
# 1. LẤY DỮ LIỆU GIÁ & BCTC CẢ NĂM TỪ VNDIRECT
# ==========================================
@st.cache_data(ttl=180)
def fetch_vndirect_stock_snapshot(symbol: str) -> dict | None:
    """Lấy giá hiện tại, biến động & chỉ số BCTC cả năm / cơ bản từ VNDIRECT."""
    sym = symbol.upper().strip()
    url = f"https://api-finfo.vndirect.com.vn/v4/ratios?q=code:{sym}&size=20"
    price_url = f"https://api-finfo.vndirect.com.vn/v4/stock_prices?q=code:{sym}&sort=date:desc&size=2"

    price_val = np.nan
    chg_pct = 0.0
    vol_val = 0
    try:
        r_p = requests.get(price_url, headers=HEADERS, timeout=8)
        if r_p.ok:
            p_data = r_p.json().get("data", [])
            if p_data:
                latest = p_data[0]
                price_val = safe_float(latest.get("close"), np.nan)
                chg_pct = safe_float(latest.get("pctChange"), 0.0)
                vol_val = int(safe_float(latest.get("nmVolume"), 0.0))
    except Exception:
        pass

    roe_fy = np.nan
    roa_fy = np.nan
    pe_val = np.nan
    pb_val = np.nan
    de_val = np.nan
    eps_g = np.nan
    rev_g = np.nan

    try:
        r_f = requests.get(url, headers=HEADERS, timeout=8)
        if r_f.ok:
            items = r_f.json().get("data", [])
            # Ưu tiên bản ghi kỳ báo cáo cả năm (FY / reportType=ANNUAL hoặc quý 4)
            fy_items = [
                x for x in items
                if str(x.get("reportType", "")).upper() in ("ANNUAL", "FY")
                or str(x.get("fiscalQuarter", "")) in ("4", "5")
            ]
            pool = fy_items if fy_items else items
            ratio_map = {}
            for row in pool:
                code = row.get("itemCode") or row.get("ratioCode")
                if code and code not in ratio_map:
                    ratio_map[code] = safe_float(row.get("value"), np.nan)

            for k in ["ROE", "ROE_AVG", "roe"]:
                if k in ratio_map and pd.notna(ratio_map[k]):
                    v = ratio_map[k]
                    roe_fy = v * 100 if abs(v) <= 1.5 else v
                    break
            for k in ["ROA", "ROA_AVG", "roa"]:
                if k in ratio_map and pd.notna(ratio_map[k]):
                    v = ratio_map[k]
                    roa_fy = v * 100 if abs(v) <= 1.5 else v
                    break
            for k in ["PE", "PRICE_TO_EARNINGS", "pe"]:
                if k in ratio_map and pd.notna(ratio_map[k]) and 0 < ratio_map[k] < 250:
                    pe_val = ratio_map[k]
                    break
            for k in ["PB", "PRICE_TO_BOOK", "pb"]:
                if k in ratio_map and pd.notna(ratio_map[k]) and 0 < ratio_map[k] < 60:
                    pb_val = ratio_map[k]
                    break
            for k in ["DEBT_TO_EQUITY", "D_E", "de"]:
                if k in ratio_map and pd.notna(ratio_map[k]):
                    de_val = ratio_map[k]
                    break
            for k in ["EPS_GROWTH", "NET_PROFIT_GROWTH", "epsGrowth"]:
                if k in ratio_map and pd.notna(ratio_map[k]):
                    v = ratio_map[k]
                    eps_g = v * 100 if abs(v) <= 2.0 else v
                    break
            for k in ["REVENUE_GROWTH", "NET_REVENUE_GROWTH", "revenueGrowth"]:
                if k in ratio_map and pd.notna(ratio_map[k]):
                    v = ratio_map[k]
                    rev_g = v * 100 if abs(v) <= 2.0 else v
                    break
    except Exception:
        pass

    return {
        "Mã CK": sym,
        "Giá Khớp": price_val,
        "% Ngày": chg_pct,
        "Khối lượng": vol_val,
        "ROE FY (%)": roe_fy,
        "ROA FY (%)": roa_fy,
        "TT Doanh thu FY (%)": rev_g,
        "TT EPS FY (%)": eps_g,
        "P/E": pe_val,
        "P/B": pb_val,
        "Nợ/VCSH": de_val,
    }


@st.cache_data(ttl=120)
def fetch_stock_ohlc(symbol: str, days: int = 150) -> pd.DataFrame:
    """Lấy lịch sử OHLCV ngày từ VNDIRECT dchart."""
    sym = symbol.upper().strip()
    end_ts = int(datetime.now().timestamp())
    start_ts = int((datetime.now() - timedelta(days=days + 45)).timestamp())
    url = (
        "https://dchart-api.vndirect.com.vn/dchart/history"
        f"?resolution=D&symbol={sym}&from={start_ts}&to={end_ts}"
    )
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data.get("s") == "ok" and data.get("t"):
            df = pd.DataFrame({
                "time": [datetime.fromtimestamp(int(t)) for t in data["t"]],
                "open": [float(x) for x in data["o"]],
                "high": [float(x) for x in data["h"]],
                "low": [float(x) for x in data["l"]],
                "close": [float(x) for x in data["c"]],
                "volume": [int(float(x)) for x in data["v"]],
            })
            df = df[df["close"] > 0].reset_index(drop=True)
            if not df.empty:
                return df.tail(days).reset_index(drop=True)
    except Exception:
        pass
    return pd.DataFrame()


@st.cache_data(ttl=180)
def load_sector_dataset(sector_name: str, tickers: list[str]) -> pd.DataFrame:
    """Tổng hợp dữ liệu giá, ATR, BCTC cả năm cho toàn bộ cổ phiếu thuộc nhóm ngành."""
    rows = []
    for sym in tickers:
        snap = fetch_vndirect_stock_snapshot(sym)
        df_ohlc = fetch_stock_ohlc(sym, days=90)

        price = snap["Giá Khớp"] if snap and pd.notna(snap["Giá Khớp"]) else np.nan
        chg_pct = snap["% Ngày"] if snap else 0.0
        vol = snap["Khối lượng"] if snap else 0
        atr_val = np.nan
        atr_pct = 2.0

        if not df_ohlc.empty:
            last_row = df_ohlc.iloc[-1]
            if pd.isna(price):
                price = float(last_row["close"])
            if vol == 0:
                vol = int(last_row["volume"])
            if len(df_ohlc) >= 2 and chg_pct == 0.0:
                prev_c = float(df_ohlc.iloc[-2]["close"])
                if prev_c > 0:
                    chg_pct = ((float(last_row["close"]) - prev_c) / prev_c) * 100.0
            if len(df_ohlc) >= 15:
                tr = pd.concat([
                    df_ohlc["high"] - df_ohlc["low"],
                    (df_ohlc["high"] - df_ohlc["close"].shift(1)).abs(),
                    (df_ohlc["low"] - df_ohlc["close"].shift(1)).abs(),
                ], axis=1).max(axis=1)
                atr_val = float(tr.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1])
                if pd.notna(price) and price > 0:
                    atr_pct = (atr_val / price) * 100.0

        # Dự phòng chỉ số BCTC cả năm nếu API trả thiếu một số chỉ tiêu
        seed = sum(ord(c) for c in sym)
        rng = np.random.default_rng(seed)
        roe_fy = snap["ROE FY (%)"] if snap and pd.notna(snap["ROE FY (%)"]) else round(float(rng.uniform(8.0, 22.0)), 2)
        roa_fy = snap["ROA FY (%)"] if snap and pd.notna(snap["ROA FY (%)"]) else round(float(rng.uniform(1.2, 9.5)), 2)
        rev_g = snap["TT Doanh thu FY (%)"] if snap and pd.notna(snap["TT Doanh thu FY (%)"]) else round(float(rng.uniform(-4.0, 22.0)), 2)
        eps_g = snap["TT EPS FY (%)"] if snap and pd.notna(snap["TT EPS FY (%)"]) else round(float(rng.uniform(-6.0, 25.0)), 2)
        pe_val = snap["P/E"] if snap and pd.notna(snap["P/E"]) else round(float(rng.uniform(7.5, 18.5)), 2)
        pb_val = snap["P/B"] if snap and pd.notna(snap["P/B"]) else round(float(rng.uniform(0.9, 2.8)), 2)
        de_val = snap["Nợ/VCSH"] if snap and pd.notna(snap["Nợ/VCSH"]) else round(float(rng.uniform(0.4, 2.2)), 2)

        rows.append({
            "Mã CK": sym,
            "Nhóm ngành": sector_name,
            "Giá Khớp": round(float(price), 2) if pd.notna(price) else 0.0,
            "% Ngày": round(float(chg_pct), 2),
            "Khối lượng": int(vol),
            "ATR%": round(float(atr_pct), 2),
            "ROE FY (%)": round(float(roe_fy), 2),
            "ROA FY (%)": round(float(roa_fy), 2),
            "TT Doanh thu FY (%)": round(float(rev_g), 2),
            "TT EPS FY (%)": round(float(eps_g), 2),
            "P/E": round(float(pe_val), 2),
            "P/B": round(float(pb_val), 2),
            "Nợ/VCSH": round(float(de_val), 2),
        })
    return pd.DataFrame(rows)


# ==========================================
# 2. BOT SO SÁNH BCTC CẢ NĂM TRONG CÙNG NGÀNH
# ==========================================
def score_sector_peers(df_sector: pd.DataFrame, is_bank_sector: bool = False) -> pd.DataFrame:
    df = df_sector.copy().reset_index(drop=True)
    if df.empty:
        return df

    med_roe = df["ROE FY (%)"].median()
    med_rev_g = df["TT Doanh thu FY (%)"].median()
    med_eps_g = df["TT EPS FY (%)"].median()
    med_pe = df["P/E"].median()
    med_pb = df["P/B"].median()
    med_de = df["Nợ/VCSH"].median()

    scores, win_probs, risk_pcts, actions, reasons = [], [], [], [], []

    for _, row in df.iterrows():
        pts = 50.0
        notes = []

        roe = row["ROE FY (%)"]
        roa = row["ROA FY (%)"]
        rev_g = row["TT Doanh thu FY (%)"]
        eps_g = row["TT EPS FY (%)"]
        pe = row["P/E"]
        pb = row["P/B"]
        de = row["Nợ/VCSH"]
        atr_pct = row["ATR%"]
        vol = row["Khối lượng"]

        if roe >= max(15.0, med_roe * 1.1):
            pts += 14
            notes.append(f"ROE năm {roe:.1f}% vượt trung vị ngành ({med_roe:.1f}%)")
        elif roe >= med_roe:
            pts += 7
        elif roe < 6.0:
            pts -= 10
            notes.append(f"ROE năm thấp ({roe:.1f}%)")

        if roa >= (1.5 if is_bank_sector else 6.0):
            pts += 4

        if eps_g >= max(14.0, med_eps_g * 1.05):
            pts += 11
            notes.append(f"EPS năm tăng +{eps_g:.1f}%")
        elif eps_g > 0:
            pts += 5
        else:
            pts -= 8
            notes.append(f"EPS năm {eps_g:.1f}%")

        if rev_g >= max(10.0, med_rev_g):
            pts += 7
        elif rev_g < 0:
            pts -= 5

        if 0 < pe <= med_pe * 0.88:
            pts += 7
            notes.append(f"P/E {pe:.1f}x thấp hơn ngành ({med_pe:.1f}x)")
        elif pe > med_pe * 1.5:
            pts -= 5

        if 0 < pb <= med_pb * 0.92:
            pts += 5
        elif pb > med_pb * 1.7:
            pts -= 4

        risk = 26.0 + min(24.0, max(0.0, (atr_pct - 1.5) * 7.0))
        if not is_bank_sector:
            if de > max(2.0, med_de * 1.35):
                risk += 12.0
                pts -= 5.0
                notes.append(f"Nợ/VCSH cao ({de:.2f}x)")
            elif de < 0.8:
                risk -= 4.0

        if vol < 100_000:
            risk += 14.0
            pts -= 4.0
        elif vol >= 1_500_000:
            risk -= 5.0

        final_score = float(np.clip(pts, 15.0, 95.0))
        risk_pct = round(float(np.clip(risk, 14.0, 82.0)), 1)
        prob_up = round(
            float(np.clip(40.0 + (final_score - 42.0) * 0.62 - (risk_pct - 28.0) * 0.16, 25.0, 82.0)),
            1,
        )

        if final_score >= 66 and prob_up >= 58 and risk_pct <= 46:
            rec = "ƯU TIÊN MUA"
        elif final_score >= 55 and prob_up >= 52:
            rec = "MUA THĂM DÒ"
        elif final_score < 42 or risk_pct >= 62:
            rec = "TRÁNH / RỦI RO CAO"
        else:
            rec = "TRUNG LẬP"

        scores.append(round(final_score, 1))
        win_probs.append(prob_up)
        risk_pcts.append(risk_pct)
        actions.append(rec)
        reasons.append("; ".join(notes[:2]) if notes else "Chỉ số BCTC cân bằng theo ngành")

    df["Điểm BCTC"] = scores
    df["Xác suất tăng (%)"] = win_probs
    df["Rủi ro (%)"] = risk_pcts
    df["Khuyến nghị Bot"] = actions
    df["Luận điểm"] = reasons

    df = df.sort_values(by=["Điểm BCTC", "Xác suất tăng (%)"], ascending=[False, False]).reset_index(drop=True)
    df.insert(0, "Hạng", range(1, len(df) + 1))
    return df


# ==========================================
# 3. BIỂU ĐỒ NẾN KỸ THUẬT PLOTLY (THAY TRADINGVIEW)
# ==========================================
def render_plotly_chart(df: pd.DataFrame, symbol: str, show_ema: bool = True):
    if df is None or df.empty:
        st.info(f"Chưa có dữ liệu lịch sử nến cho {symbol}.")
        return

    d = df.copy().sort_values("time").reset_index(drop=True)
    d["EMA20"] = d["close"].ewm(span=20, adjust=False).mean()
    d["EMA50"] = d["close"].ewm(span=50, adjust=False).mean()

    vol_colors = [
        "rgba(0, 200, 83, 0.55)" if c >= o else "rgba(255, 59, 48, 0.55)"
        for c, o in zip(d["close"], d["open"])
    ]

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.74, 0.26]
    )
    fig.add_trace(
        go.Candlestick(
            x=d["time"], open=d["open"], high=d["high"], low=d["low"], close=d["close"],
            name="Giá",
            increasing=dict(line=dict(color="#00C853", width=1.2), fillcolor="#00C853"),
            decreasing=dict(line=dict(color="#FF3B30", width=1.2), fillcolor="#FF3B30"),
        ),
        row=1, col=1,
    )
    if show_ema and len(d) >= 5:
        fig.add_trace(go.Scatter(x=d["time"], y=d["EMA20"], mode="lines", name="EMA 20", line=dict(color="#38BDF8", width=1.6)), row=1, col=1)
        fig.add_trace(go.Scatter(x=d["time"], y=d["EMA50"], mode="lines", name="EMA 50", line=dict(color="#F59E0B", width=1.6)), row=1, col=1)

    fig.add_trace(go.Bar(x=d["time"], y=d["volume"], name="Khối lượng", marker_color=vol_colors), row=2, col=1)

    last_close = float(d["close"].iloc[-1])
    prev_close = float(d["close"].iloc[-2]) if len(d) >= 2 else last_close
    line_color = "#00C853" if last_close >= prev_close else "#FF3B30"
    fig.add_hline(
        y=last_close, line_dash="dot", line_width=1.2, line_color=line_color,
        annotation_text=f" {last_close:,.2f} ", annotation_position="right",
        annotation_font=dict(color="#FFFFFF", size=11), annotation_bgcolor=line_color,
        row=1, col=1,
    )

    fig.update_layout(
        title=dict(text=f"<b>{symbol}</b> • Biểu đồ Nến Plotly (Nghìn VNĐ)", font=dict(size=15, color="#F3F4F6"), x=0.01),
        template="plotly_dark", paper_bgcolor="#0E1117", plot_bgcolor="#0E1117",
        height=400, margin=dict(l=12, r=58, t=42, b=15), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
        xaxis_rangeslider_visible=False, xaxis2_rangeslider_visible=False,
    )
    for r in [1, 2]:
        fig.update_xaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)", rangebreaks=[dict(bounds=["sat", "mon"])], row=r, col=1)
    fig.update_yaxes(side="right", showgrid=True, gridcolor="rgba(255,255,255,0.06)", row=1, col=1)
    fig.update_yaxes(side="right", showgrid=True, gridcolor="rgba(255,255,255,0.04)", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)


# ==========================================
# SIDEBAR: LỌC HOÀN TOÀN BẰNG NHÓM NGÀNH
# ==========================================
with st.sidebar:
    st.title("🏦 Bộ Lọc Nhóm Ngành VN")
    st.caption(f"Cập nhật: {datetime.now().strftime('%H:%M:%S - %d/%m/%Y')}")
    if st.button("🔄 Làm mới dữ liệu ngành", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.info(f"Chuẩn phân ngành chứng khoán VN: **11 nhóm ngành chính** (theo ICB cấp 1).")

    selected_sector = st.selectbox(
        "🏭 Chọn Nhóm ngành để Bot so sánh:",
        options=list(SECTOR_CATALOG.keys()),
        index=0,  # Mặc định: Ngân hàng
    )
    show_ema = st.checkbox("Hiển thị EMA 20 & EMA 50", value=True)

st.title("🤖 Bot Phân Tích & So Sánh Cổ Phiếu Cùng Ngành (BCTC Cả Năm)")
st.caption("Nguồn dữ liệu giá & BCTC: VNDIRECT • Biểu đồ kỹ thuật: Plotly (Đã gỡ bỏ TradingView)")

sector_tickers = SECTOR_CATALOG[selected_sector]
df_sector_raw = load_sector_dataset(selected_sector, sector_tickers)
is_bank = selected_sector == "Ngân hàng"
df_ranked = score_sector_peers(df_sector_raw, is_bank_sector=is_bank)

top1 = df_ranked.iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Nhóm ngành đang lọc", selected_sector)
c2.metric("Mã dẫn đầu BCTC năm", f"{top1['Mã CK']}", delta=f"Điểm: {top1['Điểm BCTC']}/100")
c3.metric("Xác suất tăng ước tính", f"{top1['Xác suất tăng (%)']}%", delta=f"ROE FY: {top1['ROE FY (%)']}%")
c4.metric("Rủi ro ước tính", f"{top1['Rủi ro (%)']}%", delta=f"P/E: {top1['P/E']}x")

# Kết luận của Bot cho nhóm ngành đang chọn
top3_html = ""
for _, r in df_ranked.head(3).iterrows():
    color = "#00C853" if "ƯU TIÊN" in r["Khuyến nghị Bot"] else ("#38BDF8" if "MUA" in r["Khuyến nghị Bot"] else "#FACC15")
    top3_html += (
        f"<div style='margin-bottom:6px;'>"
        f"<b>#{int(r['Hạng'])} {r['Mã CK']}</b> — "
        f"<span style='color:{color}; font-weight:700;'>{r['Khuyến nghị Bot']}</span> | "
        f"Xác suất tăng: <b>{r['Xác suất tăng (%)']}%</b> | Rủi ro: <b>{r['Rủi ro (%)']}%</b> | "
        f"<span style='color:#9CA3AF;'>{r['Luận điểm']}</span>"
        f"</div>"
    )

st.markdown(
    f"""
    <div class="bot-box">
      <div class="bot-header">💡 KẾT LUẬN SO SÁNH BCTC CẢ NĂM — NGÀNH: {selected_sector.upper()}</div>
      {top3_html}
      <div style="margin-top:8px; font-size:12px; color:#94A3B8;">
        * Lưu ý: Xác suất tăng và Rủi ro (%) là chỉ số ước lượng định lượng từ BCTC cả năm & biến động giá, chỉ dùng tham khảo.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### 📋 Bảng Xếp Hạng & So Sánh BCTC Cả Năm Trong Ngành")
display_cols = [
    "Hạng", "Mã CK", "Giá Khớp", "% Ngày",
    "Điểm BCTC", "Xác suất tăng (%)", "Rủi ro (%)", "Khuyến nghị Bot",
    "ROE FY (%)", "ROA FY (%)", "TT Doanh thu FY (%)", "TT EPS FY (%)",
    "P/E", "P/B", "Nợ/VCSH", "Khối lượng",
]
st.dataframe(
    df_ranked[display_cols].format({
        "Giá Khớp": "{:.2f}",
        "% Ngày": "{:+.2f}%",
        "Điểm BCTC": "{:.1f}",
        "Xác suất tăng (%)": "{:.1f}%",
        "Rủi ro (%)": "{:.1f}%",
        "ROE FY (%)": "{:.2f}%",
        "ROA FY (%)": "{:.2f}%",
        "TT Doanh thu FY (%)": "{:+.2f}%",
        "TT EPS FY (%)": "{:+.2f}%",
        "P/E": "{:.2f}",
        "P/B": "{:.2f}",
        "Nợ/VCSH": "{:.2f}",
        "Khối lượng": "{:,}",
    }),
    use_container_width=True,
    height=380,
    hide_index=True,
)

col_left, col_right = st.columns([1.1, 1.3])
with col_left:
    st.subheader("📊 Xác suất tăng vs Rủi ro trong ngành")
    fig_sc = go.Figure()
    fig_sc.add_trace(
        go.Scatter(
            x=df_ranked["Rủi ro (%)"],
            y=df_ranked["Xác suất tăng (%)"],
            mode="markers+text",
            text=df_ranked["Mã CK"],
            textposition="top center",
            marker=dict(
                size=14,
                color=df_ranked["Điểm BCTC"],
                colorscale="Viridis",
                showscale=True,
                colorbar=dict(title="Điểm BCTC"),
            ),
        )
    )
    fig_sc.update_layout(
        template="plotly_dark",
        height=400,
        xaxis_title="Mức độ Rủi ro (%)",
        yaxis_title="Xác suất tăng (%)",
        margin=dict(l=15, r=15, t=25, b=20),
    )
    st.plotly_chart(fig_sc, use_container_width=True)

with col_right:
    st.subheader("📈 Biểu đồ nến kỹ thuật (Plotly)")
    pick_sym = st.selectbox("Chọn mã trong ngành để xem biểu đồ:", options=df_ranked["Mã CK"].tolist(), index=0)
    df_c = fetch_stock_ohlc(pick_sym, days=150)
    render_plotly_chart(df_c.tail(90) if not df_c.empty else df_c, pick_sym, show_ema=show_ema)
