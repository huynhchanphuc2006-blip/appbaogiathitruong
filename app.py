from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="VN Sector AI Bot - Trợ Lý Thị Trường & Cân Đo Rủi Ro",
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
    .warn-box {
        background-color: #1F1617;
        border: 1px solid #7F1D1D;
        border-radius: 8px;
        padding: 10px 14px;
        color: #FCA5A5;
        margin-top: 8px;
        font-size: 13px;
    }
    .ok-box {
        background-color: #0B1F17;
        border: 1px solid #14532D;
        border-radius: 8px;
        padding: 10px 14px;
        color: #86EFAC;
        margin-top: 8px;
        font-size: 13px;
    }
    .chart-note {
        background-color: #0F172A;
        border-left: 3px solid #38BDF8;
        padding: 10px 14px;
        border-radius: 6px;
        color: #CBD5E1;
        font-size: 13px;
        margin-top: 6px;
        margin-bottom: 10px;
    }
</style>
""",
    unsafe_allow_html=True,
)

TV_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Content-Type": "application/json",
    "Origin": "https://www.tradingview.com",
    "Referer": "https://www.tradingview.com/",
}

SECTOR_VI_MAP = {
    "Finance": "Tài chính (Ngân hàng, Chứng khoán, BĐS, Bảo hiểm)",
    "Consumer Non-Durables": "Hàng tiêu dùng thiết yếu (Thực phẩm, Đồ uống)",
    "Transportation": "Vận tải & Logistics (Hàng không, Cảng biển)",
    "Utilities": "Tiện ích công cộng (Điện, Nước, Khí đốt)",
    "Process Industries": "Công nghiệp chế biến (Hóa chất, Phân bón, Nông sản)",
    "Non-Energy Minerals": "Khoáng sản & Vật liệu (Thép, Xi măng, Đá)",
    "Retail Trade": "Bán lẻ",
    "Consumer Services": "Dịch vụ tiêu dùng & Du lịch",
    "Distribution Services": "Dịch vụ phân phối & Bán buôn",
    "Energy Minerals": "Dầu khí & Năng lượng",
    "Technology Services": "Dịch vụ Công nghệ & Phần mềm",
    "Industrial Services": "Xây dựng & Dịch vụ công nghiệp",
    "Consumer Durables": "Hàng tiêu dùng lâu bền",
    "Producer Manufacturing": "Sản xuất chế tạo & Thiết bị điện",
    "Electronic Technology": "Công nghệ điện tử",
    "Health Technology": "Dược phẩm & Công nghệ y tế",
    "Commercial Services": "Dịch vụ thương mại",
    "Health Services": "Dịch vụ chăm sóc sức khỏe",
    "Communications": "Viễn thông & Truyền thông",
    "Miscellaneous": "Nhóm hỗn hợp",
}

INDUSTRY_VI_MAP = {
    "Major Banks": "Ngân hàng quy mô lớn",
    "Regional Banks": "Ngân hàng thương mại khu vực",
    "Investment Banks/Brokers": "Chứng khoán & Ngân hàng đầu tư",
    "Real Estate Development": "Phát triển Bất động sản",
    "Steel": "Thép & Kim loại",
    "Information Technology Services": "Dịch vụ Công nghệ thông tin",
    "Engineering & Construction": "Xây dựng & Hạ tầng",
    "Electric Utilities": "Điện lực",
    "Food: Major Diversified": "Thực phẩm đa ngành",
    "Food: Meat/Fish/Dairy": "Thủy sản, Thịt & Sữa",
    "Agricultural Commodities/Milling": "Nông sản & Lương thực",
    "Chemicals: Agricultural": "Phân bón & Hóa chất nông nghiệp",
    "Pharmaceuticals: Major": "Dược phẩm",
    "Marine Shipping": "Vận tải biển",
    "Airlines": "Hàng không",
    "Oil Refining/Marketing": "Lọc hóa dầu & Xăng dầu",
    "Gas Distributors": "Phân phối Khí đốt",
    "Specialty Stores": "Bán lẻ chuyên doanh",
    "Life/Health Insurance": "Bảo hiểm nhân thọ & Sức khỏe",
    "Multi-Line Insurance": "Bảo hiểm phi nhân thọ / Hỗn hợp",
}


def normalize_vn_price(val, default: float = 0.0) -> float:
    if val is None or pd.isna(val):
        return default
    try:
        p = float(val)
    except Exception:
        return default
    if not np.isfinite(p):
        return default
    return p / 1000.0 if p > 500 else p


def safe_float(val, default=np.nan) -> float:
    try:
        if val is None or pd.isna(val):
            return default
        f = float(val)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def format_vnd_compact(amount: float) -> str:
    if amount is None or pd.isna(amount) or not np.isfinite(float(amount)):
        return "—"
    val = float(amount)
    abs_val = abs(val)
    sign = "-" if val < 0 else ""
    if abs_val >= 1_000_000_000:
        return f"{sign}{abs_val / 1_000_000_000:,.2f} tỷ đ"
    if abs_val >= 1_000_000:
        return f"{sign}{abs_val / 1_000_000:,.2f} tr đ"
    return f"{sign}{abs_val:,.0f} đ"


def style_bot_action(val):
    if "ƯU TIÊN MUA" in str(val):
        return "color: #00C853; font-weight: bold;"
    if "MUA THĂM DÒ" in str(val):
        return "color: #38BDF8; font-weight: bold;"
    if "TRÁNH" in str(val):
        return "color: #FF3B30; font-weight: bold;"
    return "color: #FACC15;"


def style_pnl(val):
    v = safe_float(val, np.nan)
    if pd.isna(v):
        return ""
    if v > 0:
        return "color: #00C853; font-weight: bold;"
    if v < 0:
        return "color: #FF3B30; font-weight: bold;"
    return "color: #CBD5E1;"


def render_styled_table(df_sub: pd.DataFrame, fmt_dict: dict, height: int = 300, pnl_cols: list = None):
    if df_sub is None or df_sub.empty:
        st.info("Không có dữ liệu phù hợp để hiển thị.")
        return
    clean_sub = df_sub.copy()
    for col, fmt in fmt_dict.items():
        if col in clean_sub.columns and ("{:" in fmt):
            clean_sub[col] = pd.to_numeric(clean_sub[col], errors="coerce")
    styler = clean_sub.style.format(fmt_dict, na_rep="—")
    if "Khuyến nghị Bot" in clean_sub.columns:
        styler = styler.map(style_bot_action, subset=["Khuyến nghị Bot"])
    if pnl_cols:
        valid_pnl_cols = [c for c in pnl_cols if c in clean_sub.columns]
        if valid_pnl_cols:
            styler = styler.map(style_pnl, subset=valid_pnl_cols)
    st.dataframe(styler, use_container_width=True, height=height, hide_index=True)


# ==========================================
# 1. LỚP DỮ LIỆU: BCTC CẢ NĂM + OHLC LỊCH SỬ
# ==========================================
@st.cache_data(ttl=180)
def fetch_vn_market_with_fundamentals() -> pd.DataFrame:
    url = "https://scanner.tradingview.com/vietnam/scan"
    payload = {
        "options": {"lang": "vi"},
        "markets": ["vietnam"],
        "symbols": {"query": {"types": ["stock", "dr"]}},
        "columns": [
            "name",
            "description",
            "exchange",
            "sector",
            "industry",
            "close",
            "change",
            "volume",
            "market_cap_basic",
            "price_earnings_ttm",
            "price_book_fq",
            "return_on_equity_fy",
            "return_on_assets_fy",
            "total_revenue_yoy_growth_fy",
            "earnings_per_share_diluted_yoy_growth_fy",
            "debt_to_equity_fq",
            "dividend_yield_recent",
            "ATR",
        ],
        "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
        "range": [0, 2000],
    }
    try:
        resp = requests.post(url, json=payload, headers=TV_HEADERS, timeout=18)
        resp.raise_for_status()
        body = resp.json()
        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            return pd.DataFrame()

        rows = []
        for item in body.get("data", []):
            if not isinstance(item, dict):
                continue
            d = item.get("d", [])
            if not isinstance(d, list) or len(d) < 18 or not d[0] or d[5] is None:
                continue

            sym = str(d[0]).upper().strip()
            comp_name = str(d[1] or sym).strip()
            exch = str(d[2] or "HOSE").upper().strip()
            sec_raw = str(d[3] or "Miscellaneous").strip()
            ind_raw = str(d[4] or sec_raw).strip()

            sec_vi = SECTOR_VI_MAP.get(sec_raw, sec_raw)
            ind_vi = INDUSTRY_VI_MAP.get(ind_raw, ind_raw)

            close_p = normalize_vn_price(d[5])
            if close_p <= 0:
                continue
            chg_pct = safe_float(d[6], 0.0)
            vol = max(0, int(safe_float(d[7], 0.0)))
            mkt_cap_bil = safe_float(d[8], 0.0) / 1e9
            pe = safe_float(d[9], np.nan)
            pb = safe_float(d[10], np.nan)
            roe_fy = safe_float(d[11], np.nan)
            roa_fy = safe_float(d[12], np.nan)
            rev_g_fy = safe_float(d[13], np.nan)
            eps_g_fy = safe_float(d[14], np.nan)
            de_ratio = safe_float(d[15], np.nan)
            div_yield = safe_float(d[16], 0.0)
            atr_val = normalize_vn_price(d[17], close_p * 0.02)

            rows.append({
                "Mã CK": sym,
                "Doanh nghiệp": comp_name,
                "Sàn": exch,
                "TV_Ticker": f"{exch}:{sym}",
                "Sector_Raw": sec_raw,
                "Lĩnh vực": sec_vi,
                "Industry_Raw": ind_raw,
                "Nhóm ngành": f"{ind_vi} ({ind_raw})",
                "Giá Khớp": round(close_p, 2),
                "% Ngày": round(chg_pct, 2),
                "Khối lượng": vol,
                "Vốn hóa (Tỷ)": round(mkt_cap_bil, 1),
                "P/E": round(pe, 2) if pd.notna(pe) and 0 < pe < 200 else np.nan,
                "P/B": round(pb, 2) if pd.notna(pb) and 0 < pb < 50 else np.nan,
                "ROE FY (%)": round(roe_fy, 2) if pd.notna(roe_fy) else np.nan,
                "ROA FY (%)": round(roa_fy, 2) if pd.notna(roa_fy) else np.nan,
                "TT Doanh thu FY (%)": round(rev_g_fy, 2) if pd.notna(rev_g_fy) else np.nan,
                "TT EPS FY (%)": round(eps_g_fy, 2) if pd.notna(eps_g_fy) else np.nan,
                "Nợ/VCSH": round(de_ratio, 2) if pd.notna(de_ratio) else np.nan,
                "Cổ tức (%)": round(div_yield, 2) if pd.notna(div_yield) else 0.0,
                "ATR": round(atr_val, 2),
            })
        return pd.DataFrame(rows)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=120)
def fetch_stock_ohlc(symbol: str, days: int = 120) -> pd.DataFrame:
    sym = symbol.upper().strip()
    end_ts = int(datetime.now().timestamp())
    start_ts = int((datetime.now() - timedelta(days=days + 40)).timestamp())
    url = (
        "https://dchart-api.vndirect.com.vn/dchart/history"
        f"?resolution=D&symbol={sym}&from={start_ts}&to={end_ts}"
    )
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, dict) and data.get("s") == "ok" and data.get("t"):
            n = len(data["t"])
            if all(k in data and len(data[k]) == n for k in ["o", "h", "l", "c", "v"]) and n > 0:
                df = pd.DataFrame({
                    "time": [datetime.fromtimestamp(int(t)) for t in data["t"]],
                    "open": [normalize_vn_price(x) for x in data["o"]],
                    "high": [normalize_vn_price(x) for x in data["h"]],
                    "low": [normalize_vn_price(x) for x in data["l"]],
                    "close": [normalize_vn_price(x) for x in data["c"]],
                    "volume": [max(0, int(safe_float(x, 0.0))) for x in data["v"]],
                })
                df = df[df["close"] > 0].reset_index(drop=True)
                if not df.empty:
                    return df.tail(days).reset_index(drop=True)
    except Exception:
        pass
    return pd.DataFrame()


# ==========================================
# 2. LỚP CHẤM ĐIỂM BCTC & CÂN ĐO RỦI RO THEO VỐN
# ==========================================
def score_sector_peers(
    df_sector: pd.DataFrame,
    is_bank_sector: bool = False,
    capital_vnd: float = 100_000_000.0,
    max_risk_per_trade_pct: float = 2.0,
    max_weight_pct: float = 20.0,
    atr_mult: float = 1.5,
    max_allowed_risk_pct: float = 65.0,
) -> pd.DataFrame:
    df = df_sector.copy().reset_index(drop=True)
    if df.empty:
        return df

    capital_vnd = max(0.0, float(safe_float(capital_vnd, 0.0)))
    max_risk_per_trade_pct = max(0.0, float(safe_float(max_risk_per_trade_pct, 2.0)))
    max_weight_pct = max(0.0, float(safe_float(max_weight_pct, 20.0)))
    atr_mult = max(0.1, float(safe_float(atr_mult, 1.5)))
    max_allowed_risk_pct = float(safe_float(max_allowed_risk_pct, 65.0))

    med_roe = float(df["ROE FY (%)"].median()) if df["ROE FY (%)"].notna().any() else 12.0
    med_rev_g = float(df["TT Doanh thu FY (%)"].median()) if df["TT Doanh thu FY (%)"].notna().any() else 8.0
    med_eps_g = float(df["TT EPS FY (%)"].median()) if df["TT EPS FY (%)"].notna().any() else 10.0
    med_pe = float(df["P/E"].median()) if df["P/E"].notna().any() else 12.0
    med_pb = float(df["P/B"].median()) if df["P/B"].notna().any() else 1.5
    med_de = float(df["Nợ/VCSH"].median()) if df["Nợ/VCSH"].notna().any() else 1.2

    scores = []
    win_probs = []
    risk_pcts = []
    actions = []
    reasons = []
    stop_losses = []
    risk_per_share_list = []
    pos_weights = []
    pos_values_vnd = []
    est_shares_list = []
    est_loss_vnd_list = []
    actual_cap_risk_pct_list = []
    rm_notes = []

    risk_budget_vnd = capital_vnd * (max_risk_per_trade_pct / 100.0)
    cap_budget_vnd = capital_vnd * (max_weight_pct / 100.0)

    for _, row in df.iterrows():
        pts = 50.0
        note_list = []
        rm_list = []

        roe = safe_float(row.get("ROE FY (%)"))
        roa = safe_float(row.get("ROA FY (%)"))
        rev_g = safe_float(row.get("TT Doanh thu FY (%)"))
        eps_g = safe_float(row.get("TT EPS FY (%)"))
        pe = safe_float(row.get("P/E"))
        pb = safe_float(row.get("P/B"))
        de = safe_float(row.get("Nợ/VCSH"))
        div_y = safe_float(row.get("Cổ tức (%)"), 0.0)
        price = safe_float(row.get("Giá Khớp"), 0.0)
        atr = safe_float(row.get("ATR"), np.nan)
        vol = safe_float(row.get("Khối lượng"), 0.0)

        if pd.notna(roe):
            if roe >= max(15.0, med_roe * 1.15):
                pts += 14
                note_list.append(f"ROE năm {roe:.1f}% (trung vị ngành {med_roe:.1f}%)")
            elif roe >= med_roe:
                pts += 7
            elif roe < 5.0:
                pts -= 12
                note_list.append(f"ROE năm thấp ({roe:.1f}%)")
        if pd.notna(roa) and roa >= (1.2 if is_bank_sector else 6.0):
            pts += 4

        if pd.notna(eps_g):
            if eps_g >= max(15.0, med_eps_g * 1.1):
                pts += 11
                note_list.append(f"EPS năm +{eps_g:.1f}%")
            elif eps_g > 0:
                pts += 5
            elif eps_g < -10.0:
                pts -= 10
                note_list.append(f"EPS năm {eps_g:.1f}%")

        if pd.notna(rev_g):
            if rev_g >= max(10.0, med_rev_g):
                pts += 7
            elif rev_g < -5.0:
                pts -= 6

        if pd.notna(pe) and pe > 0 and med_pe > 0:
            if pe <= med_pe * 0.85:
                pts += 7
                note_list.append(f"P/E {pe:.1f}x < ngành ({med_pe:.1f}x)")
            elif pe > med_pe * 1.6:
                pts -= 6
        if pd.notna(pb) and pb > 0 and med_pb > 0:
            if pb <= med_pb * 0.9:
                pts += 5
            elif pb > med_pb * 1.8:
                pts -= 4

        if pd.notna(div_y) and div_y >= 3.0:
            pts += 4

        risk = 28.0
        atr_pct = (atr / price * 100.0) if (price > 0 and pd.notna(atr) and atr > 0) else 2.5
        risk += min(25.0, max(0.0, (atr_pct - 1.5) * 6.5))

        if not is_bank_sector and pd.notna(de):
            if de > max(2.0, med_de * 1.4):
                risk += 14.0
                pts -= 6.0
                note_list.append(f"Nợ/VCSH cao ({de:.2f}x)")
                rm_list.append(f"Nợ/VCSH {de:.2f}x")
            elif de < 0.8:
                risk -= 5.0

        if vol < 50_000:
            risk += 16.0
            pts -= 5.0
            note_list.append("Thanh khoản thấp")
            rm_list.append("KL < 50k")
        elif vol >= 1_000_000:
            risk -= 6.0

        if atr_pct >= 4.5:
            rm_list.append(f"ATR/Giá {atr_pct:.1f}%")

        missing_bctc = sum(pd.isna(x) for x in [roe, pe, pb, eps_g])
        risk += missing_bctc * 4.5

        final_score = float(np.clip(pts, 10.0, 96.0))
        risk_pct = round(float(np.clip(risk, 12.0, 88.0)), 1)
        prob_up = round(
            float(np.clip(38.0 + (final_score - 40.0) * 0.65 - (risk_pct - 30.0) * 0.18, 22.0, 84.0)),
            1,
        )

        if risk_pct > max_allowed_risk_pct or final_score < 42:
            rec = "TRÁNH / RỦI RO CAO"
        elif final_score >= 68 and prob_up >= 58 and risk_pct <= 48:
            rec = "ƯU TIÊN MUA"
        elif final_score >= 56 and prob_up >= 52:
            rec = "THEO DÕI / MUA THĂM DÒ"
        else:
            rec = "TRUNG LẬP"

        price_vnd = price * 1000.0 if price > 0 else np.nan
        eff_atr = atr if (pd.notna(atr) and atr > 0) else (price * 0.02 if price > 0 else np.nan)
        stop_p = max(0.01, price - atr_mult * eff_atr) if (price > 0 and pd.notna(eff_atr)) else np.nan
        risk_per_sh_vnd = max(0.0, (price - stop_p) * 1000.0) if (price > 0 and pd.notna(stop_p)) else np.nan

        if "TRÁNH" in rec or not (price > 0) or capital_vnd <= 0:
            alloc_pct = 0.0
            pos_vnd = 0.0
            shares = 0
            loss_vnd = 0.0
            cap_risk_pct = 0.0
        else:
            if pd.notna(risk_per_sh_vnd) and risk_per_sh_vnd > 0 and pd.notna(price_vnd) and price_vnd > 0:
                shares_by_risk = risk_budget_vnd / risk_per_sh_vnd
                val_by_risk = shares_by_risk * price_vnd
            else:
                val_by_risk = cap_budget_vnd * 0.5

            scale_factor = 1.0 if "ƯU TIÊN MUA" in rec else 0.5
            pos_vnd = min(cap_budget_vnd * scale_factor, val_by_risk)
            shares = int((pos_vnd // price_vnd) // 100 * 100) if (pd.notna(price_vnd) and price_vnd > 0) else 0
            if shares == 0 and pos_vnd >= price_vnd:
                shares = int(pos_vnd // price_vnd)

            actual_pos_vnd = shares * price_vnd if pd.notna(price_vnd) else 0.0
            alloc_pct = round((actual_pos_vnd / capital_vnd * 100.0), 1)
            pos_vnd = round(actual_pos_vnd, 0)
            loss_vnd = round(shares * (risk_per_sh_vnd if pd.notna(risk_per_sh_vnd) else 0.0), 0)
            cap_risk_pct = round((loss_vnd / capital_vnd * 100.0), 2)

        scores.append(round(final_score, 1))
        win_probs.append(prob_up)
        risk_pcts.append(risk_pct)
        actions.append(rec)
        reasons.append("; ".join(note_list[:2]) if note_list else "BCTC ở mức trung bình ngành")
        stop_losses.append(round(stop_p, 2) if pd.notna(stop_p) else np.nan)
        risk_per_share_list.append(round(risk_per_sh_vnd, 0) if pd.notna(risk_per_sh_vnd) else np.nan)
        pos_weights.append(alloc_pct)
        pos_values_vnd.append(pos_vnd)
        est_shares_list.append(shares)
        est_loss_vnd_list.append(loss_vnd)
        actual_cap_risk_pct_list.append(cap_risk_pct)
        rm_notes.append(" | ".join(rm_list) if rm_list else "Trong ngưỡng kiểm soát")

    df["Điểm BCTC"] = scores
    df["Xác suất tăng (%)"] = win_probs
    df["Rủi ro (%)"] = risk_pcts
    df["Cắt lỗ (Nghìn)"] = stop_losses
    df["Rủi ro/CP (đ)"] = risk_per_share_list
    df["Tỷ trọng thực tế (%)"] = pos_weights
    df["Vốn phân bổ (đ)"] = pos_values_vnd
    df["SL CP ước tính"] = est_shares_list
    df["Lỗ nếu chạm SL (đ)"] = est_loss_vnd_list
    df["Rủi ro / Tổng vốn (%)"] = actual_cap_risk_pct_list
    df["Khuyến nghị Bot"] = actions
    df["Cảnh báo rủi ro"] = rm_notes
    df["Luận điểm BCTC"] = reasons

    df = df.sort_values(by=["Điểm BCTC", "Xác suất tăng (%)"], ascending=[False, False]).reset_index(drop=True)
    df.insert(0, "Hạng", range(1, len(df) + 1))
    return df


# ==========================================
# 3. LỚP QUẢN LÝ DANH MỤC CÁ NHÂN ĐANG NẮM GIỮ
# ==========================================
def init_portfolio_state():
    if "personal_holdings" not in st.session_state:
        st.session_state["personal_holdings"] = [
            {"Mã CK": "VCB", "Số lượng CP": 1000, "Giá vốn (Nghìn)": 90.0, "Cắt lỗ riêng (Nghìn)": 0.0},
            {"Mã CK": "HPG", "Số lượng CP": 2000, "Giá vốn (Nghìn)": 26.5, "Cắt lỗ riêng (Nghìn)": 0.0},
        ]


def build_portfolio_risk_df(
    holdings_list: list,
    df_market: pd.DataFrame,
    capital_vnd: float,
    max_risk_per_trade_pct: float,
    max_weight_pct: float,
    atr_mult: float,
) -> pd.DataFrame:
    if not holdings_list:
        return pd.DataFrame()

    market_map = {}
    if df_market is not None and not df_market.empty:
        for _, r in df_market.iterrows():
            sym_key = str(r.get("Mã CK", "")).upper().strip()
            if sym_key:
                market_map[sym_key] = r

    risk_budget_vnd = max(0.0, capital_vnd) * (max(0.0, max_risk_per_trade_pct) / 100.0)
    rows = []

    for item in holdings_list:
        sym = str(item.get("Mã CK", "")).upper().strip()
        qty = max(0, int(safe_float(item.get("Số lượng CP"), 0)))
        cost_k = max(0.0, float(safe_float(item.get("Giá vốn (Nghìn)"), 0.0)))
        custom_sl_k = max(0.0, float(safe_float(item.get("Cắt lỗ riêng (Nghìn)"), 0.0)))
        if not sym or qty <= 0:
            continue

        m_row = market_map.get(sym)
        if m_row is not None:
            cur_k = max(0.01, float(safe_float(m_row.get("Giá Khớp"), cost_k if cost_k > 0 else 0.01)))
            raw_atr = safe_float(m_row.get("ATR"), np.nan)
            atr_k = float(raw_atr) if (pd.notna(raw_atr) and raw_atr > 0) else (cur_k * 0.02)
            ind_name = str(m_row.get("Nhóm ngành", "—"))
            roe_val = safe_float(m_row.get("ROE FY (%)"), np.nan)
            pe_val = safe_float(m_row.get("P/E"), np.nan)
        else:
            cur_k = cost_k if cost_k > 0 else 0.01
            atr_k = cur_k * 0.02
            ind_name = "Chưa khớp mã thị trường"
            roe_val = np.nan
            pe_val = np.nan

        atr_sl_k = max(0.01, cur_k - atr_mult * atr_k)
        eff_sl_k = custom_sl_k if custom_sl_k > 0 else atr_sl_k
        sl_source = "Cắt lỗ tự đặt" if custom_sl_k > 0 else f"ATR ({atr_mult:.2f}×ATR)"

        cost_vnd = qty * cost_k * 1000.0
        val_vnd = qty * cur_k * 1000.0
        pnl_vnd = val_vnd - cost_vnd
        pnl_pct = ((cur_k - cost_k) / cost_k * 100.0) if cost_k > 0 else 0.0

        weight_of_cap_pct = (val_vnd / capital_vnd * 100.0) if capital_vnd > 0 else 0.0
        loss_per_sh_vnd = max(0.0, (cur_k - eff_sl_k) * 1000.0)
        est_loss_vnd = qty * loss_per_sh_vnd
        loss_of_cap_pct = (est_loss_vnd / capital_vnd * 100.0) if capital_vnd > 0 else 0.0

        alerts = []
        if capital_vnd > 0 and weight_of_cap_pct > max_weight_pct:
            alerts.append(f"Vượt trần tỷ trọng ({weight_of_cap_pct:.1f}% > {max_weight_pct:.0f}%)")
        if risk_budget_vnd > 0 and est_loss_vnd > risk_budget_vnd:
            alerts.append(f"Lỗ chạm SL vượt ngân sách lệnh ({format_vnd_compact(est_loss_vnd)} > {format_vnd_compact(risk_budget_vnd)})")
        if cur_k <= eff_sl_k:
            alerts.append("Giá đã chạm/dưới vùng cắt lỗ")

        rows.append({
            "Mã CK": sym,
            "Nhóm ngành": ind_name,
            "Số lượng CP": qty,
            "Giá vốn (Nghìn)": round(cost_k, 2),
            "Giá hiện tại (Nghìn)": round(cur_k, 2),
            "Giá trị hiện tại (đ)": round(val_vnd, 0),
            "Lãi/Lỗ tạm tính (đ)": round(pnl_vnd, 0),
            "Lãi/Lỗ (%)": round(pnl_pct, 2),
            "Tỷ trọng / Vốn (%)": round(weight_of_cap_pct, 1),
            "Cắt lỗ áp dụng (Nghìn)": round(eff_sl_k, 2),
            "Nguồn SL": sl_source,
            "Lỗ nếu chạm SL (đ)": round(est_loss_vnd, 0),
            "Rủi ro / Tổng vốn (%)": round(loss_of_cap_pct, 2),
            "ROE FY (%)": round(roe_val, 2) if pd.notna(roe_val) else np.nan,
            "P/E": round(pe_val, 2) if pd.notna(pe_val) else np.nan,
            "Trạng thái quản trị": " | ".join(alerts) if alerts else "An toàn trong ngưỡng",
        })

    return pd.DataFrame(rows)


init_portfolio_state()

# ==========================================
# SIDEBAR: NHẬP VỐN, LỌC NGÀNH & QUẢN TRỊ RỦI RO
# ==========================================
df_all = fetch_vn_market_with_fundamentals()

if df_all.empty:
    st.error("Không tải được dữ liệu phân ngành từ TradingView lúc này. Vui lòng bấm làm mới.")
    if st.button("🔄 Thử tải lại"):
        st.cache_data.clear()
        st.rerun()
    st.stop()

with st.sidebar:
    st.title("🏦 Trợ Lý Market VN")
    st.caption(f"Cập nhật: {datetime.now().strftime('%H:%M:%S - %d/%m/%Y')}")
    if st.button("🔄 Cập nhật BCTC & Giá ngành", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.subheader("💰 Nhập Vốn & Cân Đo Rủi Ro")
    capital_unit = st.radio(
        "Đơn vị nhập vốn:",
        options=["Triệu VNĐ", "VNĐ", "Tỷ VNĐ"],
        horizontal=True,
    )
    unit_mult = {"VNĐ": 1.0, "Triệu VNĐ": 1_000_000.0, "Tỷ VNĐ": 1_000_000_000.0}[capital_unit]
    default_cap_display = 100.0 if capital_unit == "Triệu VNĐ" else (100_000_000.0 if capital_unit == "VNĐ" else 0.1)

    capital_input = st.number_input(
        f"Tổng vốn giao dịch ({capital_unit}):",
        min_value=0.0,
        max_value=1_000_000_000_000.0,
        value=float(default_cap_display),
        step=10.0 if capital_unit == "Triệu VNĐ" else (1_000_000.0 if capital_unit == "VNĐ" else 0.05),
    )
    capital_vnd = float(capital_input) * unit_mult
    st.caption(f"Vốn quy đổi: **{format_vnd_compact(capital_vnd)}**")

    max_risk_per_trade_pct = st.slider(
        "Rủi ro tối đa mỗi lệnh (% vốn):",
        min_value=0.5,
        max_value=10.0,
        value=2.0,
        step=0.5,
    )
    max_weight_pct = st.slider(
        "Trần tỷ trọng tối đa 1 mã (% vốn):",
        min_value=5.0,
        max_value=50.0,
        value=20.0,
        step=5.0,
    )
    atr_mult = st.slider(
        "Hệ số cắt lỗ theo ATR (× ATR):",
        min_value=0.5,
        max_value=4.0,
        value=1.5,
        step=0.25,
    )
    max_allowed_risk_pct = st.slider(
        "Ngưỡng loại mã rủi ro cao (%):",
        min_value=35.0,
        max_value=85.0,
        value=65.0,
        step=5.0,
    )

    st.divider()
    st.subheader("🏭 Bộ Lọc Nhóm Ngành")
    all_sectors = sorted(df_all["Lĩnh vực"].dropna().unique().tolist())
    all_industries = sorted(df_all["Nhóm ngành"].dropna().unique().tolist())

    filter_level = st.radio(
        "Chế độ lọc ngành:",
        options=[
            "Theo Nhóm ngành chi tiết",
            "Theo Lĩnh vực lớn (20 nhóm cấp 1)",
        ],
    )

    if filter_level.startswith("Theo Nhóm ngành chi tiết"):
        bank_industries = [x for x in all_industries if "Banks" in x]
        default_idx = all_industries.index(bank_industries[0]) if bank_industries else 0
        selected_group = st.selectbox(
            "Chọn Nhóm ngành:",
            options=all_industries,
            index=default_idx,
        )
        df_group = df_all[df_all["Nhóm ngành"] == selected_group].copy()
    else:
        default_sec_idx = 0
        for i, s in enumerate(all_sectors):
            if "Tài chính" in s:
                default_sec_idx = i
                break
        selected_group = st.selectbox(
            "Chọn Lĩnh vực lớn:",
            options=all_sectors,
            index=default_sec_idx,
        )
        df_group = df_all[df_all["Lĩnh vực"] == selected_group].copy()

    min_vol_filter = st.number_input(
        "Thanh khoản tối thiểu (CP/phiên):",
        min_value=0,
        max_value=50_000_000,
        value=10_000,
        step=10_000,
    )
    df_filtered = df_group[df_group["Khối lượng"] >= min_vol_filter].copy()
    if df_filtered.empty:
        df_filtered = df_group.copy()


# ==========================================
# GIAO DIỆN CHÍNH
# ==========================================
st.title("🤖 Trợ Lý Market VN — Phân Tích Ngành, BCTC Cả Năm & Cân Đo Rủi Ro")

tab_bot, tab_portfolio, tab_detail, tab_overview = st.tabs([
    f"🏆 Cân Đo & So Sánh Ngành: {selected_group}",
    "💼 Danh Mục Cá Nhân & Quản Trị Rủi Ro",
    "📈 Soi Chi Tiết Mã & Vùng Cắt Lỗ",
    f"🗂️ Toàn Cảnh {len(all_industries)} Nhóm Ngành",
])

with tab_bot:
    is_bank = "Bank" in selected_group or "Ngân hàng" in selected_group
    df_ranked = score_sector_peers(
        df_filtered,
        is_bank_sector=is_bank,
        capital_vnd=capital_vnd,
        max_risk_per_trade_pct=max_risk_per_trade_pct,
        max_weight_pct=max_weight_pct,
        atr_mult=atr_mult,
        max_allowed_risk_pct=max_allowed_risk_pct,
    )

    if df_ranked.empty:
        st.warning("Nhóm ngành này hiện chưa có mã đạt điều kiện lọc.")
    else:
        top1 = df_ranked.iloc[0]
        risk_budget_total = capital_vnd * (max_risk_per_trade_pct / 100.0)
        total_alloc_vnd = float(df_ranked["Vốn phân bổ (đ)"].sum())
        total_sl_loss_vnd = float(df_ranked["Lỗ nếu chạm SL (đ)"].sum())
        total_sl_risk_pct = (total_sl_loss_vnd / capital_vnd * 100.0) if capital_vnd > 0 else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tổng vốn nhập", format_vnd_compact(capital_vnd), delta=f"Ngân sách rủi ro/lệnh: {format_vnd_compact(risk_budget_total)}")
        c2.metric("Ứng viên #1 ngành", f"{top1['Mã CK']} ({top1['Sàn']})", delta=f"Điểm BCTC: {top1['Điểm BCTC']}/100")
        c3.metric("Lỗ ước tính #1 (nếu chạm SL)", format_vnd_compact(top1["Lỗ nếu chạm SL (đ)"]), delta=f"{top1['Rủi ro / Tổng vốn (%)']:.2f}% tổng vốn")
        c4.metric("Tổng vốn đề xuất (ngành)", format_vnd_compact(total_alloc_vnd), delta=f"Tổng lỗ nếu tất cả chạm SL: {total_sl_risk_pct:.2f}% vốn")

        if capital_vnd <= 0:
            st.markdown(
                '<div class="warn-box">⚠️ Tổng vốn đang là 0 đ — hãy nhập số vốn ở thanh bên trái để tính khối lượng CP và mức lỗ theo tiền mặt.</div>',
                unsafe_allow_html=True,
            )
        elif total_alloc_vnd > capital_vnd:
            st.markdown(
                f'<div class="warn-box">⚠️ Tổng vốn đề xuất cho các mã trong nhóm ({format_vnd_compact(total_alloc_vnd)}) đang vượt tổng vốn nhập ({format_vnd_compact(capital_vnd)}). Hãy thu hẹp số lượng mã chọn mua hoặc hạ trần tỷ trọng mỗi mã.</div>',
                unsafe_allow_html=True,
            )

        rec_lines = ""
        for _, r in df_ranked.head(3).iterrows():
            badge_color = (
                "#00C853"
                if "ƯU TIÊN" in r["Khuyến nghị Bot"]
                else ("#38BDF8" if "MUA" in r["Khuyến nghị Bot"] else "#FACC15")
            )
            rec_lines += (
                f"<div style='margin-bottom:6px;'>"
                f"<b>#{int(r['Hạng'])} {r['Mã CK']}</b> ({r['Doanh nghiệp']}) — "
                f"<span style='color:{badge_color}; font-weight:700;'>{r['Khuyến nghị Bot']}</span> | "
                f"SL gợi ý: <b>{int(r['SL CP ước tính']):,} CP</b> ({format_vnd_compact(r['Vốn phân bổ (đ)'])}, {r['Tỷ trọng thực tế (%)']}%) | "
                f"Cắt lỗ: <b>{r['Cắt lỗ (Nghìn)']}k</b> | Lỗ tối đa: <b>{format_vnd_compact(r['Lỗ nếu chạm SL (đ)'])}</b> ({r['Rủi ro / Tổng vốn (%)']}%) | "
                f"<span style='color:#9CA3AF;'>{r['Luận điểm BCTC']}</span>"
                f"</div>"
            )

        st.markdown(
            f"""
            <div class="bot-box">
              <div class="bot-header">💡 TÓM TẮT KHUYẾN NGHỊ & RỦI RO THEO VỐN ({format_vnd_compact(capital_vnd)}) — {selected_group.upper()}</div>
              <div style="margin-bottom:10px; color:#CBD5E1;">
                Khung quản trị: tối đa <b>{max_risk_per_trade_pct:.1f}% vốn/lệnh</b> ({format_vnd_compact(risk_budget_total)}), trần tỷ trọng <b>{max_weight_pct:.0f}%/mã</b>, cắt lỗ <b>{atr_mult:.2f}×ATR</b>:
              </div>
              {rec_lines}
              <div style="margin-top:10px; font-size:12px; color:#94A3B8;">
                * Lưu ý: Số liệu phục vụ mô phỏng và quản trị rủi ro tham khảo, không tự động đặt lệnh và không phải lời khuyên đầu tư.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # BƯỚC 1: TÍN HIỆU & XẾP HẠNG
        st.markdown("### 1️⃣ Bước 1 — Chấm Điểm & Tín Hiệu Ưu Tiên Trong Ngành")
        cols_step1 = [
            "Hạng",
            "Mã CK",
            "Sàn",
            "Giá Khớp",
            "% Ngày",
            "Điểm BCTC",
            "Xác suất tăng (%)",
            "Rủi ro (%)",
            "Khuyến nghị Bot",
            "Luận điểm BCTC",
        ]
        render_styled_table(
            df_ranked[cols_step1],
            {
                "Giá Khớp": "{:.2f}",
                "% Ngày": "{:+.2f}%",
                "Điểm BCTC": "{:.1f}",
                "Xác suất tăng (%)": "{:.1f}%",
                "Rủi ro (%)": "{:.1f}%",
            },
            height=280,
        )

        # BƯỚC 2: CÂN ĐO RỦI RO & PHÂN BỔ VỐN
        st.markdown("### 2️⃣ Bước 2 — Cân Đo Rủi Ro & Phân Bổ Vốn Theo Danh Mục")
        cols_step2 = [
            "Hạng",
            "Mã CK",
            "Giá Khớp",
            "Cắt lỗ (Nghìn)",
            "Rủi ro/CP (đ)",
            "SL CP ước tính",
            "Vốn phân bổ (đ)",
            "Tỷ trọng thực tế (%)",
            "Lỗ nếu chạm SL (đ)",
            "Rủi ro / Tổng vốn (%)",
            "Cảnh báo rủi ro",
        ]
        render_styled_table(
            df_ranked[cols_step2],
            {
                "Giá Khớp": "{:.2f}",
                "Cắt lỗ (Nghìn)": "{:.2f}",
                "Rủi ro/CP (đ)": "{:,.0f}",
                "SL CP ước tính": "{:,.0f}",
                "Vốn phân bổ (đ)": "{:,.0f}",
                "Tỷ trọng thực tế (%)": "{:.1f}%",
                "Lỗ nếu chạm SL (đ)": "{:,.0f}",
                "Rủi ro / Tổng vốn (%)": "{:.2f}%",
            },
            height=280,
        )

        # BƯỚC 3 & 4: CHIA HAI BẢNG NHỎ ĐỂ SOI BCTC CẢ NĂM VÀ ĐỊNH GIÁ/THANH KHOẢN
        col_bctc, col_val = st.columns(2)

        with col_bctc:
            st.markdown("### 3️⃣ Bước 3 — Sức Khỏe & Tăng Trưởng BCTC Cả Năm")
            cols_step3 = [
                "Hạng",
                "Mã CK",
                "ROE FY (%)",
                "ROA FY (%)",
                "TT Doanh thu FY (%)",
                "TT EPS FY (%)",
                "Nợ/VCSH",
            ]
            render_styled_table(
                df_ranked[cols_step3],
                {
                    "ROE FY (%)": "{:.2f}%",
                    "ROA FY (%)": "{:.2f}%",
                    "TT Doanh thu FY (%)": "{:+.2f}%",
                    "TT EPS FY (%)": "{:+.2f}%",
                    "Nợ/VCSH": "{:.2f}",
                },
                height=280,
            )

        with col_val:
            st.markdown("### 4️⃣ Bước 4 — Định Giá, Cổ Tức & Thanh Khoản")
            cols_step4 = [
                "Hạng",
                "Mã CK",
                "P/E",
                "P/B",
                "Cổ tức (%)",
                "Khối lượng",
                "Vốn hóa (Tỷ)",
            ]
            render_styled_table(
                df_ranked[cols_step4],
                {
                    "P/E": "{:.2f}",
                    "P/B": "{:.2f}",
                    "Cổ tức (%)": "{:.2f}%",
                    "Khối lượng": "{:,.0f}",
                    "Vốn hóa (Tỷ)": "{:,.1f}",
                },
                height=280,
            )

        # BIỂU ĐỒ TÁCH THANG ĐO + SỐ LIỆU RÕ RÀNG NGAY BÊN DƯỚI
        st.markdown("### 📊 Biểu Đồ Điểm BCTC vs Rủi Ro & Bảng Số Liệu Đối Chiếu Nhanh")
        show_all_chart = False
        if len(df_ranked) > 15:
            show_all_chart = st.checkbox(
                f"Hiển thị toàn bộ {len(df_ranked)} mã trên biểu đồ (mặc định hiển thị Top 15 mã xếp hạng đầu để dễ đọc)",
                value=False,
            )
        df_chart_src = df_ranked if show_all_chart else df_ranked.head(15)

        best_score_row = df_chart_src.loc[df_chart_src["Điểm BCTC"].idxmax()]
        lowest_risk_row = df_chart_src.loc[df_chart_src["Rủi ro (%)"].idxmin()]

        st.markdown(
            f"""
            <div class="chart-note">
              <b>Cách đọc nhanh:</b> <b>Điểm BCTC</b> càng cao càng tốt (thang 0–100); <b>Rủi ro (%)</b> càng thấp càng an toàn.
              Trong nhóm đang hiển thị ({len(df_chart_src)} mã): cao điểm nhất là <b>{best_score_row['Mã CK']}</b> (<b>{best_score_row['Điểm BCTC']:.1f} điểm</b>),
              rủi ro ước lượng thấp nhất là <b>{lowest_risk_row['Mã CK']}</b> (<b>{lowest_risk_row['Rủi ro (%)']:.1f}%</b>).
            </div>
            """,
            unsafe_allow_html=True,
        )

        ch1, ch2 = st.columns(2)
        with ch1:
            st.caption("Điểm BCTC (thang 0–100 — càng cao càng tốt)")
            df_sc_chart = df_chart_src.set_index("Mã CK")[["Điểm BCTC"]].dropna()
            if not df_sc_chart.empty:
                st.bar_chart(df_sc_chart, height=240)
        with ch2:
            st.caption("Rủi ro ước lượng (%) (càng thấp càng an toàn)")
            df_rk_chart = df_chart_src.set_index("Mã CK")[["Rủi ro (%)"]].dropna()
            if not df_rk_chart.empty:
                st.bar_chart(df_rk_chart, height=240)

        st.caption("📋 Số liệu đối chiếu trực tiếp dưới biểu đồ (đúng thứ tự đang hiển thị):")
        cols_chart_ref = [
            "Hạng",
            "Mã CK",
            "Điểm BCTC",
            "Rủi ro (%)",
            "Lỗ nếu chạm SL (đ)",
            "Khuyến nghị Bot",
        ]
        render_styled_table(
            df_chart_src[cols_chart_ref],
            {
                "Điểm BCTC": "{:.1f}",
                "Rủi ro (%)": "{:.1f}%",
                "Lỗ nếu chạm SL (đ)": "{:,.0f}",
            },
            height=260,
        )

with tab_portfolio:
    st.subheader("💼 Sổ Nắm Giữ Cá Nhân & Kiểm Soát Rủi Ro Danh Mục")

    all_syms = sorted(df_all["Mã CK"].dropna().unique().tolist())

    with st.form("add_holding_form", clear_on_submit=True):
        f1, f2, f3, f4, f5 = st.columns([2, 1.5, 1.5, 1.5, 1.2])
        new_sym = f1.selectbox("Chọn mã nắm giữ:", options=all_syms, index=all_syms.index("VCB") if "VCB" in all_syms else 0)
        new_qty = f2.number_input("Số lượng CP:", min_value=1, max_value=100_000_000, value=500, step=100)
        default_px = float(df_all.loc[df_all["Mã CK"] == new_sym, "Giá Khớp"].iloc[0]) if new_sym in all_syms else 25.0
        new_cost = f3.number_input("Giá vốn (Nghìn đ):", min_value=0.01, max_value=10_000.0, value=round(default_px, 2), step=0.1)
        new_sl = f4.number_input("Cắt lỗ riêng (0 = dùng ATR):", min_value=0.0, max_value=10_000.0, value=0.0, step=0.1)
        submitted = f5.form_submit_button("➕ Lưu / Cập nhật", use_container_width=True)

        if submitted:
            sym_clean = str(new_sym).upper().strip()
            updated = False
            for h in st.session_state["personal_holdings"]:
                if h["Mã CK"] == sym_clean:
                    h["Số lượng CP"] = int(new_qty)
                    h["Giá vốn (Nghìn)"] = float(new_cost)
                    h["Cắt lỗ riêng (Nghìn)"] = float(new_sl)
                    updated = True
                    break
            if not updated:
                st.session_state["personal_holdings"].append({
                    "Mã CK": sym_clean,
                    "Số lượng CP": int(new_qty),
                    "Giá vốn (Nghìn)": float(new_cost),
                    "Cắt lỗ riêng (Nghìn)": float(new_sl),
                })
            st.rerun()

    act_c1, act_c2, act_c3 = st.columns([1.5, 2, 2.5])
    if act_c1.button("🗑️ Xóa toàn bộ danh mục", use_container_width=True):
        st.session_state["personal_holdings"] = []
        st.rerun()

    uploaded_csv = act_c2.file_uploader("Tải danh mục từ file CSV:", type=["csv"], label_visibility="collapsed")
    if uploaded_csv is not None:
        try:
            df_up = pd.read_csv(uploaded_csv)
            req_cols = {"Mã CK", "Số lượng CP", "Giá vốn (Nghìn)"}
            if req_cols.issubset(set(df_up.columns)):
                imported = []
                for _, r in df_up.iterrows():
                    s_up = str(r["Mã CK"]).upper().strip()
                    q_up = int(safe_float(r["Số lượng CP"], 0))
                    c_up = float(safe_float(r["Giá vốn (Nghìn)"], 0.0))
                    sl_up = float(safe_float(r.get("Cắt lỗ riêng (Nghìn)"), 0.0))
                    if s_up and q_up > 0 and c_up > 0:
                        imported.append({
                            "Mã CK": s_up,
                            "Số lượng CP": q_up,
                            "Giá vốn (Nghìn)": c_up,
                            "Cắt lỗ riêng (Nghìn)": max(0.0, sl_up),
                        })
                if imported:
                    st.session_state["personal_holdings"] = imported
                    st.rerun()
            else:
                st.warning("File CSV cần có các cột: Mã CK, Số lượng CP, Giá vốn (Nghìn).")
        except Exception:
            st.warning("Không đọc được file CSV đã tải lên.")

    df_port = build_portfolio_risk_df(
        st.session_state["personal_holdings"],
        df_all,
        capital_vnd=capital_vnd,
        max_risk_per_trade_pct=max_risk_per_trade_pct,
        max_weight_pct=max_weight_pct,
        atr_mult=atr_mult,
    )

    if df_port.empty:
        st.info("Danh mục cá nhân hiện đang trống. Hãy thêm mã cổ phiếu ở biểu mẫu phía trên để theo dõi vị thế và rủi ro.")
    else:
        tot_val_vnd = float(df_port["Giá trị hiện tại (đ)"].sum())
        tot_pnl_vnd = float(df_port["Lãi/Lỗ tạm tính (đ)"].sum())
        tot_cost_vnd = tot_val_vnd - tot_pnl_vnd
        tot_pnl_pct = (tot_pnl_vnd / tot_cost_vnd * 100.0) if tot_cost_vnd > 0 else 0.0
        tot_port_sl_vnd = float(df_port["Lỗ nếu chạm SL (đ)"].sum())
        tot_port_sl_pct = (tot_port_sl_vnd / capital_vnd * 100.0) if capital_vnd > 0 else 0.0
        port_weight_pct = (tot_val_vnd / capital_vnd * 100.0) if capital_vnd > 0 else 0.0

        p1, p2, p3, p4 = st.columns(4)
        p1.metric("Giá trị danh mục đang giữ", format_vnd_compact(tot_val_vnd), delta=f"{port_weight_pct:.1f}% tổng vốn")
        p2.metric("Lãi/Lỗ tạm tính", format_vnd_compact(tot_pnl_vnd), delta=f"{tot_pnl_pct:+.2f}%")
        p3.metric("Tổng lỗ ước tính nếu chạm SL", format_vnd_compact(tot_port_sl_vnd), delta=f"{tot_port_sl_pct:.2f}% tổng vốn")
        p4.metric("Số mã đang nắm giữ", f"{len(df_port)} mã", delta=f"Ngân sách rủi ro/lệnh: {format_vnd_compact(capital_vnd * max_risk_per_trade_pct / 100.0)}")

        has_alerts = df_port["Trạng thái quản trị"].str.contains("Vượt|chạm", regex=True).any()
        if has_alerts:
            st.markdown(
                '<div class="warn-box">⚠️ Có mã trong danh mục đang chạm vùng cắt lỗ, vượt trần tỷ trọng hoặc vượt ngân sách rủi ro/lệnh — hãy rà soát cột <b>Trạng thái quản trị</b> bên dưới.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="ok-box">✅ Các vị thế đang nắm giữ nằm trong giới hạn tỷ trọng và ngân sách rủi ro thiết lập.</div>',
                unsafe_allow_html=True,
            )

        st.markdown("#### 📋 Bảng 1 — Hiệu Quả Vị Thế & Tỷ Trọng Danh Mục")
        cols_p1 = [
            "Mã CK",
            "Nhóm ngành",
            "Số lượng CP",
            "Giá vốn (Nghìn)",
            "Giá hiện tại (Nghìn)",
            "Giá trị hiện tại (đ)",
            "Lãi/Lỗ tạm tính (đ)",
            "Lãi/Lỗ (%)",
            "Tỷ trọng / Vốn (%)",
        ]
        render_styled_table(
            df_port[cols_p1],
            {
                "Số lượng CP": "{:,.0f}",
                "Giá vốn (Nghìn)": "{:.2f}",
                "Giá hiện tại (Nghìn)": "{:.2f}",
                "Giá trị hiện tại (đ)": "{:,.0f}",
                "Lãi/Lỗ tạm tính (đ)": "{:+,.0f}",
                "Lãi/Lỗ (%)": "{:+.2f}%",
                "Tỷ trọng / Vốn (%)": "{:.1f}%",
            },
            height=250,
            pnl_cols=["Lãi/Lỗ tạm tính (đ)", "Lãi/Lỗ (%)"],
        )

        st.markdown("#### 🛡️ Bảng 2 — Cắt Lỗ, Mức Lỗ Tối Đa & Cảnh Báo Rủi Ro Từng Mã")
        cols_p2 = [
            "Mã CK",
            "Giá hiện tại (Nghìn)",
            "Cắt lỗ áp dụng (Nghìn)",
            "Nguồn SL",
            "Lỗ nếu chạm SL (đ)",
            "Rủi ro / Tổng vốn (%)",
            "ROE FY (%)",
            "P/E",
            "Trạng thái quản trị",
        ]
        render_styled_table(
            df_port[cols_p2],
            {
                "Giá hiện tại (Nghìn)": "{:.2f}",
                "Cắt lỗ áp dụng (Nghìn)": "{:.2f}",
                "Lỗ nếu chạm SL (đ)": "{:,.0f}",
                "Rủi ro / Tổng vốn (%)": "{:.2f}%",
                "ROE FY (%)": "{:.2f}%",
                "P/E": "{:.2f}",
            },
            height=250,
        )

        # Thao tác xóa nhanh 1 mã
        del_syms = df_port["Mã CK"].tolist()
        del_c1, del_c2 = st.columns([2, 4])
        sym_to_remove = del_c1.selectbox("Chọn mã cần xóa khỏi danh mục:", options=del_syms, key="del_holding_sel")
        if del_c1.button("❌ Xóa mã đã chọn"):
            st.session_state["personal_holdings"] = [
                h for h in st.session_state["personal_holdings"] if h["Mã CK"] != sym_to_remove
            ]
            st.rerun()

        csv_export = pd.DataFrame(st.session_state["personal_holdings"]).to_csv(index=False).encode("utf-8-sig")
        act_c3.download_button(
            "⬇️ Tải danh mục cá nhân (.CSV)",
            data=csv_export,
            file_name=f"danh_muc_ca_nhan_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True,
        )

with tab_detail:
    st.subheader("📈 Kiểm Tra Biến Động Lịch Sử & Tính Nhanh Rủi Ro Theo Số Lượng Cổ Phiếu")
    if df_filtered.empty:
        st.info("Không có mã nào trong bộ lọc hiện tại.")
    else:
        ticker_options = df_filtered["Mã CK"].dropna().unique().tolist()
        picked_sym = st.selectbox("Chọn mã cổ phiếu để soi lịch sử & mô phỏng lệnh:", options=ticker_options)
        matched = df_filtered[df_filtered["Mã CK"] == picked_sym]
        if matched.empty:
            st.info("Không tìm thấy dữ liệu mã được chọn.")
        else:
            row_sel = matched.iloc[0]

            cur_price_k = max(0.01, float(safe_float(row_sel.get("Giá Khớp"), 0.01)))
            raw_atr = safe_float(row_sel.get("ATR"), np.nan)
            cur_atr_k = float(raw_atr) if (pd.notna(raw_atr) and raw_atr > 0) else (cur_price_k * 0.02)
            sl_price_k = max(0.01, cur_price_k - atr_mult * cur_atr_k)
            loss_per_share_vnd = max(0.0, (cur_price_k - sl_price_k) * 1000.0)
            price_vnd_sel = cur_price_k * 1000.0

            col_sim1, col_sim2, col_sim3 = st.columns(3)
            custom_shares = col_sim1.number_input(
                "Số lượng cổ phiếu dự kiến mua (CP):",
                min_value=0,
                max_value=10_000_000,
                value=1000,
                step=100,
            )
            custom_sl_k = col_sim2.number_input(
                "Mức cắt lỗ tùy chỉnh (Nghìn đ):",
                min_value=0.01,
                max_value=max(1.0, cur_price_k * 2.0),
                value=round(sl_price_k, 2),
                step=0.1,
            )
            sim_loss_per_sh = max(0.0, (cur_price_k - custom_sl_k) * 1000.0)
            sim_pos_vnd = custom_shares * price_vnd_sel
            sim_loss_vnd = custom_shares * sim_loss_per_sh
            sim_risk_of_cap = (sim_loss_vnd / capital_vnd * 100.0) if capital_vnd > 0 else 0.0
            sim_weight_of_cap = (sim_pos_vnd / capital_vnd * 100.0) if capital_vnd > 0 else 0.0

            col_sim3.metric(
                "Lỗ ước tính nếu chạm cắt lỗ",
                format_vnd_compact(sim_loss_vnd),
                delta=f"{sim_risk_of_cap:.2f}% vốn | Tỷ trọng: {sim_weight_of_cap:.1f}%",
            )

            st.caption(
                f"Giá trị vị thế dự kiến: **{format_vnd_compact(sim_pos_vnd)}** | "
                f"Lỗ/CP: **{sim_loss_per_sh:,.0f} đ** (ATR gợi ý cắt lỗ: **{sl_price_k:.2f}k**, lỗ/CP ATR: **{loss_per_share_vnd:,.0f} đ**)"
            )

            df_ohlc = fetch_stock_ohlc(picked_sym, days=120)
            if not df_ohlc.empty:
                plot_df = df_ohlc.set_index("time")[["close"]].copy()
                plot_df["Cắt lỗ ATR tham chiếu"] = round(sl_price_k, 2)
                st.line_chart(plot_df, height=300)
            else:
                st.info("Chưa lấy được chuỗi giá lịch sử cho mã này lúc này.")

with tab_overview:
    st.subheader(f"Danh Mục Toàn Bộ {len(all_sectors)} Lĩnh Vực & {len(all_industries)} Nhóm Ngành Chứng Khoán VN")
    summary_ind = (
        df_all.groupby(["Lĩnh vực", "Nhóm ngành"], as_index=False)
        .agg(
            Số_mã=("Mã CK", "count"),
            Tổng_vốn_hóa_Tỷ=("Vốn hóa (Tỷ)", "sum"),
            ROE_FY_trung_vị=("ROE FY (%)", "median"),
            PE_trung_vị=("P/E", "median"),
            Rủi_ro_TB_ước_tính=("ATR", lambda s: round(float(s.dropna().mean()), 2) if s.dropna().any() else np.nan),
            Mã_tiêu_biểu=("Mã CK", lambda s: ", ".join(s.dropna().head(5))),
        )
        .sort_values(by="Tổng_vốn_hóa_Tỷ", ascending=False)
        .reset_index(drop=True)
    )
    render_styled_table(
        summary_ind,
        {
            "Số_mã": "{:,.0f}",
            "Tổng_vốn_hóa_Tỷ": "{:,.0f}",
            "ROE_FY_trung_vị": "{:.2f}%",
            "PE_trung_vị": "{:.2f}",
            "Rủi_ro_TB_ước_tính": "{:.2f}",
        },
        height=540,
    )
