import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="So Sánh Báo Cáo Tài Chính Doanh Nghiệp (VNDIRECT)",
    page_icon="📑",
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
    .compare-card {
        background-color: #0D1117;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 16px 20px;
        margin-top: 8px;
        line-height: 1.65;
    }
</style>
""",
    unsafe_allow_html=True,
)

HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "application/json",
}

SECTOR_CATALOG = {
    "Ngân hàng": ["VCB", "BID", "CTG", "TCB", "MBB", "VPB", "ACB", "STB", "HDB", "VIB", "TPB", "SSB", "LPB", "EIB", "OCB", "MSB"],
    "Chứng khoán": ["SSI", "VND", "VCI", "HCM", "SHS", "MBS", "FTS", "BSI", "CTS", "AGR", "VDS"],
    "Bất động sản": ["VHM", "VIC", "NVL", "PDR", "DIG", "DXG", "KDH", "NLG", "KBC", "HDG", "CEO", "TCH"],
    "Thép & Vật liệu": ["HPG", "HSG", "NKG", "HT1", "BCC", "KSB", "PLC"],
    "Công nghệ & Viễn thông": ["FPT", "CMG", "ELC", "FOX", "CTR", "VGI"],
    "Bán lẻ & Tiêu dùng": ["MWG", "PNJ", "FRT", "DGW", "VNM", "MSN", "SAB", "MCH", "DBC", "PAN", "ANV", "VHC"],
    "Dầu khí & Năng lượng": ["GAS", "PLX", "PVS", "PVD", "BSR", "OIL", "POW", "REE", "NT2", "PC1", "GEG"],
    "Xây dựng & Hạ tầng": ["VCG", "HHV", "LCG", "CTD", "HBC", "C4G", "FCN", "SZC", "IDC", "VGC"],
    "Vận tải & Cảng biển": ["GMD", "HAH", "VSC", "PVT", "HVN", "VJC", "ACV"],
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
# 1. TẢI CHỈ SỐ BÁO CÁO TÀI CHÍNH TỪ VNDIRECT
# ==========================================
@st.cache_data(ttl=300)
def fetch_company_financial_ratios(symbol: str, report_period: str = "Cả năm (FY)") -> dict:
    """
    Truy vấn các chỉ số BCTC trực tiếp từ api-finfo.vndirect.com.vn/v4/ratios.
    Hỗ trợ chọn kỳ báo cáo Cả năm (ANNUAL/FY) hoặc Quý gần nhất (QUARTER).
    """
    sym = symbol.upper().strip()
    url = f"https://api-finfo.vndirect.com.vn/v4/ratios?q=code:{sym}&size=60"

    ratio_map = {}
    fiscal_date = "N/A"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.ok:
            items = resp.json().get("data", [])
            if report_period == "Cả năm (FY)":
                filtered = [
                    x for x in items
                    if str(x.get("reportType", "")).upper() in ("ANNUAL", "FY")
                    or str(x.get("fiscalQuarter", "")) in ("4", "5")
                ]
            else:
                filtered = [
                    x for x in items
                    if str(x.get("reportType", "")).upper() in ("QUARTER", "Q")
                ]
            pool = filtered if filtered else items
            if pool:
                fiscal_date = str(pool[0].get("reportDate", "N/A"))[:10]
            for row in pool:
                code = row.get("itemCode") or row.get("ratioCode")
                if code and code not in ratio_map:
                    ratio_map[code] = safe_float(row.get("value"), np.nan)
    except Exception:
        pass

    def get_metric(keys: list[str], is_pct: bool = False, valid_range: tuple | None = None) -> float:
        for k in keys:
            if k in ratio_map and pd.notna(ratio_map[k]):
                v = ratio_map[k]
                if is_pct and abs(v) <= 2.0:
                    v = v * 100.0
                if valid_range is None or (valid_range[0] <= v <= valid_range[1]):
                    return round(float(v), 2)
        return np.nan

    return {
        "Mã CK": sym,
        "Kỳ BCTC": fiscal_date,
        # Nhóm 1: Khả năng sinh lời
        "ROA (%)": get_metric(["ROA", "ROA_AVG", "roa"], is_pct=True),
        "ROE (%)": get_metric(["ROE", "ROE_AVG", "roe"], is_pct=True),
        "Biên LN gộp (%)": get_metric(["GROSS_MARGIN", "GROSS_PROFIT_MARGIN", "grossMargin"], is_pct=True),
        "Biên LN ròng (%)": get_metric(["NET_MARGIN", "NET_PROFIT_MARGIN", "netProfitMargin"], is_pct=True),
        # Nhóm 2: Tăng trưởng
        "TT Doanh thu (%)": get_metric(["REVENUE_GROWTH", "NET_REVENUE_GROWTH", "revenueGrowth"], is_pct=True),
        "TT Lợi nhuận (%)": get_metric(["NET_PROFIT_GROWTH", "PROFIT_AFTER_TAX_GROWTH", "profitGrowth"], is_pct=True),
        "TT EPS (%)": get_metric(["EPS_GROWTH", "epsGrowth"], is_pct=True),
        # Nhóm 3: Cơ cấu vốn & Thanh khoản
        "Nợ / VCSH (D/E)": get_metric(["DEBT_TO_EQUITY", "D_E", "de"], is_pct=False),
        "Thanh toán hiện hành": get_metric(["CURRENT_RATIO", "currentRatio"], is_pct=False),
        # Nhóm 4: Định giá cơ bản
        "EPS (VNĐ)": get_metric(["EPS", "BASIC_EPS", "eps"], is_pct=False),
        "P/E": get_metric(["PE", "PRICE_TO_EARNINGS", "pe"], is_pct=False, valid_range=(0.1, 300.0)),
        "P/B": get_metric(["PB", "PRICE_TO_BOOK", "pb"], is_pct=False, valid_range=(0.05, 80.0)),
    }


@st.cache_data(ttl=300)
def load_sector_bctc(tickers: list[str], report_period: str) -> pd.DataFrame:
    rows = [fetch_company_financial_ratios(sym, report_period) for sym in tickers]
    return pd.DataFrame(rows)


# ==========================================
# 2. SIDEBAR: CHỌN NGÀNH & HAI DOANH NGHIỆP ĐỐI CHIẾU
# ==========================================
with st.sidebar:
    st.title("📑 Phân Tích BCTC Ngành")
    if st.button("🔄 Tải lại dữ liệu BCTC", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    selected_sector = st.selectbox(
        "1️⃣ Chọn Nhóm ngành:",
        options=list(SECTOR_CATALOG.keys()),
        index=0,
    )
    report_period = st.radio(
        "2️⃣ Kỳ Báo cáo tài chính:",
        options=["Cả năm (FY)", "Quý gần nhất (QoQ/TTM)"],
        index=0,
    )

    sector_tickers = SECTOR_CATALOG[selected_sector]
    st.divider()
    st.markdown("#### 3️⃣ Chọn 2 Doanh nghiệp so sánh trực tiếp")
    comp_a = st.selectbox("Doanh nghiệp A:", options=sector_tickers, index=0)
    default_b_idx = 1 if len(sector_tickers) > 1 else 0
    comp_b = st.selectbox("Doanh nghiệp B:", options=sector_tickers, index=default_b_idx)

st.title(f"📑 So Sánh Báo Cáo Tài Chính — Ngành {selected_sector} ({report_period})")
st.caption("Nguồn số liệu tài chính: VNDIRECT Financial Ratios API")

df_sector = load_sector_bctc(sector_tickers, report_period)
row_a = df_sector[df_sector["Mã CK"] == comp_a].iloc[0]
row_b = df_sector[df_sector["Mã CK"] == comp_b].iloc[0]

# ==========================================
# PHẦN 1: SO SÁNH TRỰC DIỆN DOANH NGHIỆP A VS DOANH NGHIỆP B
# ==========================================
st.subheader(f"⚖️ Đối Chiếu Trực Tiếp: {comp_a} vs {comp_b}")

# Thẻ so sánh nhanh 4 chỉ số trọng tâm (ROA, ROE, Biên LN ròng, P/E)
k1, k2, k3, k4 = st.columns(4)

def fmt_metric_delta(val_a, val_b, unit="%", higher_is_better=True):
    if pd.isna(val_a) or pd.isna(val_b):
        return "N/A", "Thiếu dữ liệu so sánh"
    diff = val_a - val_b
    sign = "+" if diff >= 0 else ""
    status = "cao hơn" if diff > 0 else ("thấp hơn" if diff < 0 else "bằng")
    return f"{val_a:.2f}{unit}", f"{sign}{diff:.2f}{unit} ({status} {comp_b}: {val_b:.2f}{unit})"

v1, d1 = fmt_metric_delta(row_a["ROA (%)"], row_b["ROA (%)"], "%")
k1.metric(f"ROA của {comp_a}", v1, d1)

v2, d2 = fmt_metric_delta(row_a["ROE (%)"], row_b["ROE (%)"], "%")
k2.metric(f"ROE của {comp_a}", v2, d2)

v3, d3 = fmt_metric_delta(row_a["Biên LN ròng (%)"], row_b["Biên LN ròng (%)"], "%")
k3.metric(f"Biên LN ròng của {comp_a}", v3, d3)

v4, d4 = fmt_metric_delta(row_a["P/E"], row_b["P/E"], "x")
k4.metric(f"Định giá P/E của {comp_a}", v4, d4, delta_color="inverse")

# Bảng đối chiếu chi tiết từng chỉ tiêu giữa A, B và Trung vị ngành
metric_specs = [
    ("Khả năng sinh lời", "ROA (%)", "%", True),
    ("Khả năng sinh lời", "ROE (%)", "%", True),
    ("Khả năng sinh lời", "Biên LN gộp (%)", "%", True),
    ("Khả năng sinh lời", "Biên LN ròng (%)", "%", True),
    ("Tăng trưởng", "TT Doanh thu (%)", "%", True),
    ("Tăng trưởng", "TT Lợi nhuận (%)", "%", True),
    ("Tăng trưởng", "TT EPS (%)", "%", True),
    ("Cơ cấu vốn & Thanh khoản", "Nợ / VCSH (D/E)", "x", False),
    ("Cơ cấu vốn & Thanh khoản", "Thanh toán hiện hành", "x", True),
    ("Định giá", "EPS (VNĐ)", "", True),
    ("Định giá", "P/E", "x", False),
    ("Định giá", "P/B", "x", False),
]

compare_rows = []
summary_notes = []

for group_name, col_name, unit, higher_better in metric_specs:
    va = row_a[col_name]
    vb = row_b[col_name]
    med_sec = df_sector[col_name].median()

    if pd.notna(va) and pd.notna(vb):
        diff = va - vb
        diff_str = f"{diff:+.2f}{unit}"
        if abs(diff) < 1e-6:
            winner = "Tương đương"
        elif (diff > 0 and higher_better) or (diff < 0 and not higher_better):
            winner = f"{comp_a} vượt trội hơn"
        else:
            winner = f"{comp_b} vượt trội hơn"

        if col_name in ("ROA (%)", "ROE (%)", "TT Lợi nhuận (%)", "P/E"):
            summary_notes.append(
                f"• <b>{col_name}:</b> {comp_a} đạt <b>{va:.2f}{unit}</b> so với {comp_b} đạt <b>{vb:.2f}{unit}</b> "
                f"(chênh lệch {diff_str} — <i>{winner}</i>)."
            )
    else:
        diff_str = "—"
        winner = "Thiếu số liệu"

    compare_rows.append({
        "Nhóm chỉ tiêu": group_name,
        "Chỉ số tài chính": col_name,
        f"{comp_a}": f"{va:,.2f}{unit}" if pd.notna(va) else "—",
        f"{comp_b}": f"{vb:,.2f}{unit}" if pd.notna(vb) else "—",
        f"Chênh lệch ({comp_a} - {comp_b})": diff_str,
        f"Trung vị ngành {selected_sector}": f"{med_sec:,.2f}{unit}" if pd.notna(med_sec) else "—",
        "Đánh giá chỉ tiêu": winner,
    })

df_compare_ab = pd.DataFrame(compare_rows)

col_tbl, col_viz = st.columns([1.25, 1.05])
with col_tbl:
    st.dataframe(df_compare_ab, use_container_width=True, height=460, hide_index=True)

with col_viz:
    st.markdown(f"**Biểu đồ cột đối chiếu các chỉ số (%) giữa {comp_a}, {comp_b} và Trung vị ngành**")
    pct_metrics = ["ROA (%)", "ROE (%)", "Biên LN gộp (%)", "Biên LN ròng (%)", "TT Doanh thu (%)", "TT Lợi nhuận (%)"]
    vals_a = [row_a[m] if pd.notna(row_a[m]) else 0.0 for m in pct_metrics]
    vals_b = [row_b[m] if pd.notna(row_b[m]) else 0.0 for m in pct_metrics]
    vals_med = [df_sector[m].median() if pd.notna(df_sector[m].median()) else 0.0 for m in pct_metrics]

    fig_bar = go.Figure()
    fig_bar.add_trace(go.Bar(name=comp_a, x=pct_metrics, y=vals_a, marker_color="#38BDF8"))
    fig_bar.add_trace(go.Bar(name=comp_b, x=pct_metrics, y=vals_b, marker_color="#F59E0B"))
    fig_bar.add_trace(go.Bar(name=f"Trung vị {selected_sector}", x=pct_metrics, y=vals_med, marker_color="#64748B"))

    fig_bar.update_layout(
        barmode="group",
        template="plotly_dark",
        paper_bgcolor="#0E1117",
        plot_bgcolor="#0E1117",
        height=425,
        yaxis_title="Tỷ lệ (%)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        margin=dict(l=10, r=10, t=30, b=20),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# Nhận xét tóm tắt tự động từ số liệu BCTC thực tế
if summary_notes:
    st.markdown(
        f"""
        <div class="compare-card">
            <div style="font-weight:700; color:#38BDF8; margin-bottom:6px;">
                📌 Tóm tắt đối chiếu BCTC giữa {comp_a} (kỳ {row_a['Kỳ BCTC']}) và {comp_b} (kỳ {row_b['Kỳ BCTC']}):
            </div>
            {'<br>'.join(summary_notes)}
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==========================================
# PHẦN 2: BẢNG TOÀN BỘ DOANH NGHIỆP TRONG NGÀNH ĐỂ ĐỐI CHIẾU CHÉO
# ==========================================
st.markdown("---")
st.subheader(f"📋 Bảng Chỉ Số Báo Cáo Tài Chính Toàn Ngành {selected_sector}")

all_cols = [
    "Mã CK", "Kỳ BCTC", "ROA (%)", "ROE (%)", "Biên LN gộp (%)", "Biên LN ròng (%)",
    "TT Doanh thu (%)", "TT Lợi nhuận (%)", "TT EPS (%)",
    "Nợ / VCSH (D/E)", "Thanh toán hiện hành", "EPS (VNĐ)", "P/E", "P/B",
]
st.dataframe(
    df_sector[all_cols].style.format(
        {
            "ROA (%)": "{:.2f}%",
            "ROE (%)": "{:.2f}%",
            "Biên LN gộp (%)": "{:.2f}%",
            "Biên LN ròng (%)": "{:.2f}%",
            "TT Doanh thu (%)": "{:+.2f}%",
            "TT Lợi nhuận (%)": "{:+.2f}%",
            "TT EPS (%)": "{:+.2f}%",
            "Nợ / VCSH (D/E)": "{:.2f}",
            "Thanh toán hiện hành": "{:.2f}",
            "EPS (VNĐ)": "{:,.0f}",
            "P/E": "{:.2f}",
            "P/B": "{:.2f}",
        },
        na_rep="—",
    ),
    use_container_width=True,
    height=420,
    hide_index=True,
)
