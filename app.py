from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="VN Sector AI Bot - Phân Tích Ngành & BCTC Cả Năm",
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
    p = float(val)
    return p / 1000.0 if p > 500 else p


def safe_float(val, default=np.nan) -> float:
    try:
        if val is None or pd.isna(val):
            return default
        return float(val)
    except Exception:
        return default


# ==========================================
# 1. TẢI TOÀN BỘ CỔ PHIẾU VN KÈM NGÀNH & BCTC CẢ NĂM (FY)
# ==========================================
@st.cache_data(ttl=180)
def fetch_vn_market_with_fundamentals() -> pd.DataFrame:
    """
    Quét toàn bộ cổ phiếu Việt Nam trên TradingView kèm:
    - Phân ngành (sector, industry)
    - Giá & thanh khoản
    - Báo cáo tài chính cả năm (ROE FY, ROA FY, P/E, P/B, Tăng trưởng doanh thu/EPS YoY, Nợ/VCSH, Cổ tức)
    """
    url = "https://scanner.tradingview.com/vietnam/scan"
    payload = {
        "options": {"lang": "vi"},
        "markets": ["vietnam"],
        "symbols": {"query": {"types": ["stock", "dr"]}},
        "columns": [
            "name",                                        # 0: Mã CK
            "description",                                 # 1: Tên công ty
            "exchange",                                    # 2: Sàn
            "sector",                                      # 3: Lĩnh vực (Sector)
            "industry",                                    # 4: Nhóm ngành chi tiết (Industry)
            "close",                                       # 5: Giá khớp
            "change",                                      # 6: % Thay đổi
            "volume",                                      # 7: Khối lượng
            "market_cap_basic",                            # 8: Vốn hóa
            "price_earnings_ttm",                          # 9: P/E
            "price_book_fq",                               # 10: P/B
            "return_on_equity_fy",                         # 11: ROE cả năm (%)
            "return_on_assets_fy",                         # 12: ROA cả năm (%)
            "total_revenue_yoy_growth_fy",                 # 13: Tăng trưởng doanh thu cả năm YoY (%)
            "earnings_per_share_diluted_yoy_growth_fy",    # 14: Tăng trưởng EPS cả năm YoY (%)
            "debt_to_equity_fq",                           # 15: Nợ / Vốn chủ sở hữu
            "dividend_yield_recent",                       # 16: Tỷ suất cổ tức (%)
            "ATR",                                         # 17: ATR biến động giá
        ],
        "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
        "range": [0, 2000],
    }
    try:
        resp = requests.post(url, json=payload, headers=TV_HEADERS, timeout=18)
        resp.raise_for_status()
        rows = []
        for item in resp.json().get("data", []):
            d = item.get("d", [])
            if len(d) < 18 or not d[0] or d[5] is None:
                continue

            sym = str(d[0]).upper().strip()
            comp_name = str(d[1] or sym).strip()
            exch = str(d[2] or "HOSE").upper().strip()
            sec_raw = str(d[3] or "Miscellaneous").strip()
            ind_raw = str(d[4] or sec_raw).strip()

            sec_vi = SECTOR_VI_MAP.get(sec_raw, sec_raw)
            ind_vi = INDUSTRY_VI_MAP.get(ind_raw, ind_raw)

            close_p = normalize_vn_price(d[5])
            chg_pct = safe_float(d[6], 0.0)
            vol = int(safe_float(d[7], 0.0))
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


# ==========================================
# 2. BOT SO SÁNH BCTC CẢ NĂM & QUẢN LÝ RỦI RO TRONG CÙNG NGÀNH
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

    med_roe = df["ROE FY (%)"].median() if df["ROE FY (%)"].notna().any() else 12.0
    med_rev_g = df["TT Doanh thu FY (%)"].median() if df["TT Doanh thu FY (%)"].notna().any() else 8.0
    med_eps_g = df["TT EPS FY (%)"].median() if df["TT EPS FY (%)"].notna().any() else 10.0
    med_pe = df["P/E"].median() if df["P/E"].notna().any() else 12.0
    med_pb = df["P/B"].median() if df["P/B"].notna().any() else 1.5
    med_de = df["Nợ/VCSH"].median() if df["Nợ/VCSH"].notna().any() else 1.2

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
    rm_notes = []

    for _, row in df.iterrows():
        pts = 50.0
        note_list = []
        rm_list = []

        roe = row["ROE FY (%)"]
        roa = row["ROA FY (%)"]
        rev_g = row["TT Doanh thu FY (%)"]
        eps_g = row["TT EPS FY (%)"]
        pe = row["P/E"]
        pb = row["P/B"]
        de = row["Nợ/VCSH"]
        div_y = row["Cổ tức (%)"]
        price = row["Giá Khớp"]
        atr = row["ATR"]
        vol = row["Khối lượng"]

        # 1. ROE & ROA cả năm
        if pd.notna(roe):
            if roe >= max(15.0, med_roe * 1.15):
                pts += 14
                note_list.append(f"ROE năm đạt {roe:.1f}% (vượt trung vị ngành {med_roe:.1f}%)")
            elif roe >= med_roe:
                pts += 7
            elif roe < 5.0:
                pts -= 12
                note_list.append(f"ROE năm thấp ({roe:.1f}%)")
        if pd.notna(roa) and roa >= (1.2 if is_bank_sector else 6.0):
            pts += 4

        # 2. Tăng trưởng doanh thu & EPS cả năm
        if pd.notna(eps_g):
            if eps_g >= max(15.0, med_eps_g * 1.1):
                pts += 11
                note_list.append(f"EPS năm tăng mạnh +{eps_g:.1f}%")
            elif eps_g > 0:
                pts += 5
            elif eps_g < -10.0:
                pts -= 10
                note_list.append(f"EPS năm giảm {eps_g:.1f}%")

        if pd.notna(rev_g):
            if rev_g >= max(10.0, med_rev_g):
                pts += 7
            elif rev_g < -5.0:
                pts -= 6

        # 3. Định giá tương đối so với ngành
        if pd.notna(pe) and pe > 0:
            if pe <= med_pe * 0.85:
                pts += 7
                note_list.append(f"Định giá P/E {pe:.1f}x hấp dẫn hơn ngành ({med_pe:.1f}x)")
            elif pe > med_pe * 1.6:
                pts -= 6
        if pd.notna(pb) and pb > 0:
            if pb <= med_pb * 0.9:
                pts += 5
            elif pb > med_pb * 1.8:
                pts -= 4

        # 4. Cổ tức
        if div_y >= 3.0:
            pts += 4

        # 5. Tính Rủi ro (%)
        risk = 28.0
        atr_pct = (atr / price * 100.0) if price > 0 else 2.5
        risk += min(25.0, max(0.0, (atr_pct - 1.5) * 6.5))

        if not is_bank_sector and pd.notna(de):
            if de > max(2.0, med_de * 1.4):
                risk += 14.0
                pts -= 6.0
                note_list.append(f"Đòn bẩy Nợ/VCSH cao ({de:.2f}x)")
                rm_list.append(f"Nợ/VCSH {de:.2f}x cao")
            elif de < 0.8:
                risk -= 5.0

        if vol < 50_000:
            risk += 16.0
            pts -= 5.0
            note_list.append("Thanh khoản thấp")
            rm_list.append("Thanh khoản thấp (<50k)")
        elif vol >= 1_000_000:
            risk -= 6.0

        if atr_pct >= 4.5:
            rm_list.append(f"Biến động ATR/giá cao ({atr_pct:.1f}%)")

        missing_bctc = sum(pd.isna(x) for x in [roe, pe, pb, eps_g])
        risk += missing_bctc * 4.5

        final_score = float(np.clip(pts, 10.0, 96.0))
        risk_pct = round(float(np.clip(risk, 12.0, 88.0)), 1)
        prob_up = round(
            float(np.clip(38.0 + (final_score - 40.0) * 0.65 - (risk_pct - 30.0) * 0.18, 22.0, 84.0)),
            1,
        )

        # Khuyến nghị hành động kết hợp ngưỡng rủi ro tối đa cho phép
        if risk_pct > max_allowed_risk_pct or final_score < 42:
            rec = "TRÁNH / RỦI RO CAO"
        elif final_score >= 68 and prob_up >= 58 and risk_pct <= 48:
            rec = "ƯU TIÊN MUA"
        elif final_score >= 56 and prob_up >= 52:
            rec = "THEO DÕI / MUA THĂM DÒ"
        else:
            rec = "TRUNG LẬP"

        # Quản lý rủi ro vị thế: Cắt lỗ theo ATR & giới hạn vốn theo ngân sách rủi ro
        price_vnd = price * 1000.0 if price > 0 else np.nan
        eff_atr = atr if (pd.notna(atr) and atr > 0) else (price * 0.02 if price > 0 else np.nan)
        stop_p = max(0.01, price - atr_mult * eff_atr) if (price > 0 and pd.notna(eff_atr)) else np.nan
        risk_per_sh_vnd = max(0.0, (price - stop_p) * 1000.0) if (price > 0 and pd.notna(stop_p)) else np.nan

        risk_budget_vnd = capital_vnd * (max_risk_per_trade_pct / 100.0)
        cap_budget_vnd = capital_vnd * (max_weight_pct / 100.0)

        if "TRÁNH" in rec or not (price > 0):
            alloc_pct = 0.0
            pos_vnd = 0.0
            shares = 0
        else:
            if pd.notna(risk_per_sh_vnd) and risk_per_sh_vnd > 0 and pd.notna(price_vnd) and price_vnd > 0:
                shares_by_risk = risk_budget_vnd / risk_per_sh_vnd
                val_by_risk = shares_by_risk * price_vnd
            else:
                val_by_risk = cap_budget_vnd * 0.5

            # Giảm tỷ trọng nếu chỉ ở mức thăm dò hoặc trung lập
            scale_factor = 1.0 if "ƯU TIÊN MUA" in rec else 0.5
            pos_vnd = min(cap_budget_vnd * scale_factor, val_by_risk)
            alloc_pct = round((pos_vnd / capital_vnd * 100.0) if capital_vnd > 0 else 0.0, 1)
            shares = int((pos_vnd // price_vnd) // 100 * 100) if (pd.notna(price_vnd) and price_vnd > 0) else 0
            if shares == 0 and pos_vnd >= price_vnd:
                shares = int(pos_vnd // price_vnd)

        scores.append(round(final_score, 1))
        win_probs.append(prob_up)
        risk_pcts.append(risk_pct)
        actions.append(rec)
        reasons.append("; ".join(note_list[:2]) if note_list else "Chỉ số BCTC ở mức trung bình ngành")
        stop_losses.append(round(stop_p, 2) if pd.notna(stop_p) else np.nan)
        risk_per_share_list.append(round(risk_per_sh_vnd, 0) if pd.notna(risk_per_sh_vnd) else np.nan)
        pos_weights.append(alloc_pct)
        pos_values_vnd.append(round(pos_vnd, 0))
        est_shares_list.append(shares)
        rm_notes.append(" | ".join(rm_list) if rm_list else "Trong ngưỡng kiểm soát")

    df["Điểm BCTC"] = scores
    df["Xác suất tăng (%)"] = win_probs
    df["Rủi ro (%)"] = risk_pcts
    df["Cắt lỗ (Nghìn)"] = stop_losses
    df["Rủi ro/CP (đ)"] = risk_per_share_list
    df["Tỷ trọng tối đa (%)"] = pos_weights
    df["Vốn phân bổ (đ)"] = pos_values_vnd
    df["SL CP ước tính"] = est_shares_list
    df["Khuyến nghị Bot"] = actions
    df["Cảnh báo rủi ro"] = rm_notes
    df["Luận điểm BCTC"] = reasons

    df = df.sort_values(by=["Điểm BCTC", "Xác suất tăng (%)"], ascending=[False, False]).reset_index(drop=True)
    df.insert(0, "Hạng", range(1, len(df) + 1))
    return df


# ==========================================
# SIDEBAR: LỌC NHÓM NGÀNH & THIẾT LẬP QUẢN LÝ RỦI RO
# ==========================================
df_all = fetch_vn_market_with_fundamentals()

if df_all.empty:
    st.error("Không tải được dữ liệu phân ngành từ TradingView lúc này. Vui lòng bấm làm mới.")
    if st.button("🔄 Thử tải lại"):
        st.cache_data.clear()
        st.rerun()
    st.stop()

with st.sidebar:
    st.title("🏦 Bộ Lọc Nhóm Ngành VN")
    st.caption(f"Dữ liệu cập nhật: {datetime.now().strftime('%H:%M:%S - %d/%m/%Y')}")
    if st.button("🔄 Cập nhật BCTC & Giá ngành", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()

    all_sectors = sorted(df_all["Lĩnh vực"].unique().tolist())
    all_industries = sorted(df_all["Nhóm ngành"].unique().tolist())
    st.info(
        f"📊 Toàn thị trường hiện có **{len(all_sectors)} Lĩnh vực lớn** "
        f"và **{len(all_industries)} Nhóm ngành chi tiết** ({len(df_all)} cổ phiếu)."
    )

    filter_level = st.radio(
        "Chế độ lọc ngành:",
        options=[
            "Theo Nhóm ngành chi tiết (VD: Ngân hàng, Thép, Chứng khoán...)",
            "Theo Lĩnh vực lớn (20 nhóm cấp 1)",
        ],
    )

    if filter_level.startswith("Theo Nhóm ngành chi tiết"):
        bank_industries = [x for x in all_industries if "Banks" in x]
        default_idx = all_industries.index(bank_industries[0]) if bank_industries else 0
        selected_group = st.selectbox(
            "🏭 Chọn Nhóm ngành cần Bot so sánh:",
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
            "🌐 Chọn Lĩnh vực lớn:",
            options=all_sectors,
            index=default_sec_idx,
        )
        df_group = df_all[df_all["Lĩnh vực"] == selected_group].copy()

    min_vol_filter = st.number_input(
        "Lọc thanh khoản tối thiểu (CP/phiên):",
        min_value=0,
        max_value=50_000_000,
        value=10_000,
        step=10_000,
    )
    if min_vol_filter > 0:
        df_filtered = df_group[df_group["Khối lượng"] >= min_vol_filter].copy()
        if df_filtered.empty:
            df_filtered = df_group.copy()
    else:
        df_filtered = df_group.copy()

    st.divider()
    st.subheader("🛡️ Quản Lý Rủi Ro Vị Thế")
    capital_vnd = st.number_input(
        "Tổng vốn danh mục (VNĐ):",
        min_value=1_000_000.0,
        max_value=100_000_000_000.0,
        value=100_000_000.0,
        step=5_000_000.0,
    )
    max_risk_per_trade_pct = st.slider(
        "Rủi ro tối đa mỗi lệnh (% vốn):",
        min_value=0.5,
        max_value=10.0,
        value=2.0,
        step=0.5,
    )
    max_weight_pct = st.slider(
        "Trần tỷ trọng tối đa 1 mã (%):",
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

# ==========================================
# GIAO DIỆN CHÍNH: TỔNG HỢP NGÀNH, QUẢN LÝ RỦI RO & KHUYẾN NGHỊ
# ==========================================
st.title("🤖 Bot Phân Tích & So Sánh Cổ Phiếu Cùng Ngành (BCTC Cả Năm)")

tab_bot, tab_overview = st.tabs([
    f"🏆 Bot So Sánh Ngành: {selected_group}",
    f"🗂️ Tổng Hợp Tất Cả {len(all_industries)} Nhóm Ngành Chứng Khoán VN",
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

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Số cổ phiếu cùng ngành", f"{len(df_ranked)} mã")
        c2.metric("Ứng viên số 1 ngành", f"{top1['Mã CK']} ({top1['Sàn']})", delta=f"Điểm BCTC: {top1['Điểm BCTC']}/100")
        c3.metric("Ngân sách rủi ro / mã", f"{risk_budget_total:,.0f} đ", delta=f"Trần tỷ trọng: {max_weight_pct:.0f}%")
        c4.metric("Cắt lỗ tham chiếu #1", f"{top1['Cắt lỗ (Nghìn)']}k", delta=f"Rủi ro: {top1['Rủi ro (%)']}%")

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
                f"Xác suất tăng: <b>{r['Xác suất tăng (%)']}%</b> | Rủi ro: <b>{r['Rủi ro (%)']}%</b> | "
                f"Cắt lỗ: <b>{r['Cắt lỗ (Nghìn)']}k</b> | Tỷ trọng gợi ý: <b>{r['Tỷ trọng tối đa (%)']}%</b> ({int(r['SL CP ước tính']):,} CP) | "
                f"<span style='color:#9CA3AF;'>{r['Luận điểm BCTC']}</span>"
                f"</div>"
            )

        st.markdown(
            f"""
            <div class="bot-box">
              <div class="bot-header">💡 KẾT LUẬN SO SÁNH BCTC CẢ NĂM & QUẢN LÝ RỦI RO — NGÀNH: {selected_group.upper()}</div>
              <div style="margin-bottom:10px; color:#CBD5E1;">
                Bot đã đối chiếu <b>ROE cả năm, ROA cả năm, Tăng trưởng Doanh thu/EPS YoY, Định giá P/E – P/B</b> và áp dụng <b>khung quản lý rủi ro ({max_risk_per_trade_pct:.1f}% vốn/lệnh, cắt lỗ {atr_mult:.2f}×ATR)</b> trên {len(df_ranked)} doanh nghiệp cùng ngành:
              </div>
              {rec_lines}
              <div style="margin-top:10px; font-size:12px; color:#94A3B8;">
                - Lưu ý: Chỉ số định lượng, mức cắt lỗ ATR và khối lượng ước tính dùng để hỗ trợ phân tích và quản trị rủi ro tham khảo, không tự động đặt lệnh và không phải lời khuyên đầu tư.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### 📋 Bảng Xếp Hạng, Quản Lý Rủi Ro & Chỉ Số BCTC Cả Năm")
        show_cols = [
            "Hạng",
            "Mã CK",
            "Sàn",
            "Giá Khớp",
            "% Ngày",
            "Điểm BCTC",
            "Xác suất tăng (%)",
            "Rủi ro (%)",
            "Cắt lỗ (Nghìn)",
            "Rủi ro/CP (đ)",
            "Tỷ trọng tối đa (%)",
            "Vốn phân bổ (đ)",
            "SL CP ước tính",
            "Khuyến nghị Bot",
            "Cảnh báo rủi ro",
            "ROE FY (%)",
            "ROA FY (%)",
            "TT Doanh thu FY (%)",
            "TT EPS FY (%)",
            "P/E",
            "P/B",
            "Nợ/VCSH",
            "Cổ tức (%)",
            "Vốn hóa (Tỷ)",
        ]

        def style_bot_action(val):
            if "ƯU TIÊN MUA" in str(val):
                return "color: #00C853; font-weight: bold;"
            if "MUA THĂM DÒ" in str(val):
                return "color: #38BDF8; font-weight: bold;"
            if "TRÁNH" in str(val):
                return "color: #FF3B30; font-weight: bold;"
            return "color: #FACC15;"

        styled_rank = (
            df_ranked[show_cols]
            .style.map(style_bot_action, subset=["Khuyến nghị Bot"])
            .format(
                {
                    "Giá Khớp": "{:.2f}",
                    "% Ngày": "{:+.2f}%",
                    "Điểm BCTC": "{:.1f}",
                    "Xác suất tăng (%)": "{:.1f}%",
                    "Rủi ro (%)": "{:.1f}%",
                    "Cắt lỗ (Nghìn)": "{:.2f}",
                    "Rủi ro/CP (đ)": "{:,.0f}",
                    "Tỷ trọng tối đa (%)": "{:.1f}%",
                    "Vốn phân bổ (đ)": "{:,.0f}",
                    "SL CP ước tính": "{:,.0f}",
                    "ROE FY (%)": "{:.2f}%",
                    "ROA FY (%)": "{:.2f}%",
                    "TT Doanh thu FY (%)": "{:+.2f}%",
                    "TT EPS FY (%)": "{:+.2f}%",
                    "P/E": "{:.2f}",
                    "P/B": "{:.2f}",
                    "Nợ/VCSH": "{:.2f}",
                    "Cổ tức (%)": "{:.2f}%",
                    "Vốn hóa (Tỷ)": "{:,.1f}",
                },
                na_rep="—",
            )
        )
        st.dataframe(styled_rank, use_container_width=True, height=460, hide_index=True)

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
            Mã_tiêu_biểu=("Mã CK", lambda s: ", ".join(s.head(5))),
        )
        .sort_values(by="Tổng_vốn_hóa_Tỷ", ascending=False)
        .reset_index(drop=True)
    )
    st.dataframe(
        summary_ind.style.format(
            {
                "Tổng_vốn_hóa_Tỷ": "{:,.0f}",
                "ROE_FY_trung_vị": "{:.2f}%",
                "PE_trung_vị": "{:.2f}",
                "Rủi_ro_TB_ước_tính": "{:.2f}",
            },
            na_rep="—",
        ),
        use_container_width=True,
        height=540,
        hide_index=True,
    )
