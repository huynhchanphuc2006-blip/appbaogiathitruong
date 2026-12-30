from datetime import datetime, timedelta
import os

from google import genai
from google.genai import types
import numpy as np
import pandas as pd
import requests
import streamlit as st
from supabase import Client, create_client

try:
    from streamlit.errors import StreamlitSecretNotFoundError
except Exception:
    StreamlitSecretNotFoundError = Exception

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
        margin-bottom: 14px;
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
        margin-bottom: 10px;
        font-size: 13px;
    }
    .ok-box {
        background-color: #0B1F17;
        border: 1px solid #14532D;
        border-radius: 8px;
        padding: 10px 14px;
        color: #86EFAC;
        margin-top: 8px;
        margin-bottom: 10px;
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

# ==========================================
# CẤU HÌNH SECRETS, GEMINI AI & SUPABASE
# ==========================================
GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_USER_KEY = "default_user"


def get_secret(name: str, default: str = "") -> str:
    """Lấy giá trị từ Streamlit Secrets hoặc biến môi trường."""
    try:
        val = st.secrets[name]
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    except (KeyError, StreamlitSecretNotFoundError, Exception):
        pass

    env_val = os.getenv(name, default)
    return str(env_val).strip() if env_val is not None else default


def get_api_key() -> str:
    """Ưu tiên GOOGLE_API_KEY, dự phòng GEMINI_API_KEY."""
    return get_secret("GOOGLE_API_KEY") or get_secret("GEMINI_API_KEY")


@st.cache_resource(show_spinner=False)
def _cached_genai_client(api_key: str) -> genai.Client:
    return genai.Client(api_key=api_key)


def get_ai_client():
    api_key = get_api_key()
    if not api_key:
        return None
    return _cached_genai_client(api_key)


@st.cache_resource(show_spinner=False)
def _cached_supabase_client(url: str, key: str) -> Client:
    return create_client(url, key)


def get_supabase_client():
    url = get_secret("SUPABASE_URL")
    key = get_secret("SUPABASE_KEY")
    if not url or not key:
        return None
    try:
        return _cached_supabase_client(url, key)
    except Exception:
        return None


# ==========================================
# HẰNG SỐ & ĐỊNH DẠNG THỊ TRƯỜNG VN
# ==========================================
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


def render_styled_table(df_sub: pd.DataFrame, fmt_dict: dict, height: int = 320, pnl_cols: list = None):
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
# LỚP ĐỌC / GHI DỮ LIỆU SUPABASE
# ==========================================
def sb_load_risk_settings(user_key: str = DEFAULT_USER_KEY) -> dict:
    defaults = {
        "capital_input": 100.0,
        "capital_unit": "Triệu VNĐ",
        "capital_vnd": 100_000_000.0,
        "max_risk_per_trade_pct": 2.0,
        "max_weight_pct": 20.0,
        "atr_mult": 1.5,
        "max_allowed_risk_pct": 65.0,
    }
    sb = get_supabase_client()
    if sb is None:
        return defaults
    try:
        res = sb.table("risk_settings").select("*").eq("user_key", user_key).limit(1).execute()
        if res.data:
            row = res.data[0]
            return {
                "capital_input": float(row.get("capital_input", 100.0)),
                "capital_unit": str(row.get("capital_unit", "Triệu VNĐ")),
                "capital_vnd": float(row.get("capital_vnd", 100_000_000.0)),
                "max_risk_per_trade_pct": float(row.get("max_risk_per_trade_pct", 2.0)),
                "max_weight_pct": float(row.get("max_weight_pct", 20.0)),
                "atr_mult": float(row.get("atr_mult", 1.5)),
                "max_allowed_risk_pct": float(row.get("max_allowed_risk_pct", 65.0)),
            }
    except Exception as e:
        st.sidebar.warning(f"Không tải được risk_settings từ Supabase: {e}")
    return defaults


def sb_save_risk_settings(settings: dict, user_key: str = DEFAULT_USER_KEY) -> bool:
    sb = get_supabase_client()
    if sb is None:
        return False
    try:
        payload = {
            "user_key": user_key,
            "capital_input": float(settings["capital_input"]),
            "capital_unit": str(settings["capital_unit"]),
            "capital_vnd": float(settings["capital_vnd"]),
            "max_risk_per_trade_pct": float(settings["max_risk_per_trade_pct"]),
            "max_weight_pct": float(settings["max_weight_pct"]),
            "atr_mult": float(settings["atr_mult"]),
            "max_allowed_risk_pct": float(settings["max_allowed_risk_pct"]),
        }
        sb.table("risk_settings").upsert(payload, on_conflict="user_key").execute()
        return True
    except Exception as e:
        st.sidebar.error(f"Lỗi lưu risk_settings lên Supabase: {e}")
        return False


def sb_load_holdings(user_key: str = DEFAULT_USER_KEY) -> list:
    fallback = [
        {"Mã CK": "VCB", "Số lượng CP": 1000, "Giá vốn (Nghìn)": 90.0, "Cắt lỗ riêng (Nghìn)": 0.0},
        {"Mã CK": "HPG", "Số lượng CP": 2000, "Giá vốn (Nghìn)": 26.5, "Cắt lỗ riêng (Nghìn)": 0.0},
    ]
    sb = get_supabase_client()
    if sb is None:
        return fallback
    try:
        res = (
            sb.table("portfolio_holdings")
            .select("symbol, quantity, cost_price_k, custom_stop_loss_k")
            .eq("user_key", user_key)
            .order("created_at")
            .execute()
        )
        if res.data is not None:
            if len(res.data) == 0:
                return []
            return [
                {
                    "Mã CK": str(r.get("symbol", "")).upper().strip(),
                    "Số lượng CP": int(safe_float(r.get("quantity"), 0)),
                    "Giá vốn (Nghìn)": float(safe_float(r.get("cost_price_k"), 0.0)),
                    "Cắt lỗ riêng (Nghìn)": float(safe_float(r.get("custom_stop_loss_k"), 0.0)),
                }
                for r in res.data
                if str(r.get("symbol", "")).strip()
            ]
    except Exception as e:
        st.warning(f"Không tải được portfolio_holdings từ Supabase: {e}")
    return fallback


def sb_upsert_holding(item: dict, user_key: str = DEFAULT_USER_KEY) -> bool:
    sb = get_supabase_client()
    if sb is None:
        return False
    try:
        sym = str(item.get("Mã CK", "")).upper().strip()
        if not sym:
            return False
        payload = {
            "user_key": user_key,
            "symbol": sym,
            "quantity": max(0, int(safe_float(item.get("Số lượng CP"), 0))),
            "cost_price_k": max(0.0, float(safe_float(item.get("Giá vốn (Nghìn)"), 0.0))),
            "custom_stop_loss_k": max(0.0, float(safe_float(item.get("Cắt lỗ riêng (Nghìn)"), 0.0))),
        }
        sb.table("portfolio_holdings").upsert(payload, on_conflict="user_key,symbol").execute()
        return True
    except Exception as e:
        st.error(f"Lỗi lưu mã lên Supabase: {e}")
        return False


def sb_sync_all_holdings(holdings_list: list, user_key: str = DEFAULT_USER_KEY) -> bool:
    """Đồng bộ toàn bộ bảng danh mục sau khi chỉnh sửa trên st.data_editor."""
    sb = get_supabase_client()
    if sb is None:
        return False
    try:
        clean_rows = []
        seen = set()
        for item in holdings_list:
            sym = str(item.get("Mã CK", "")).upper().strip()
            qty = max(0, int(safe_float(item.get("Số lượng CP"), 0)))
            if not sym or qty <= 0 or sym in seen:
                continue
            seen.add(sym)
            clean_rows.append({
                "user_key": user_key,
                "symbol": sym,
                "quantity": qty,
                "cost_price_k": max(0.0, float(safe_float(item.get("Giá vốn (Nghìn)"), 0.0))),
                "custom_stop_loss_k": max(0.0, float(safe_float(item.get("Cắt lỗ riêng (Nghìn)"), 0.0))),
            })

        sb.table("portfolio_holdings").delete().eq("user_key", user_key).execute()
        if clean_rows:
            sb.table("portfolio_holdings").insert(clean_rows).execute()
        return True
    except Exception as e:
        st.error(f"Lỗi đồng bộ danh mục lên Supabase: {e}")
        return False


def sb_load_chat_logs(user_key: str = DEFAULT_USER_KEY, limit: int = 30) -> list:
    sb = get_supabase_client()
    if sb is None:
        return []
    try:
        res = (
            sb.table("chat_logs")
            .select("role, content")
            .eq("user_key", user_key)
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        if res.data:
            rows = list(reversed(res.data))
            return [
                {"role": r["role"], "content": r["content"]}
                for r in rows
                if r.get("role") in ("user", "assistant") and r.get("content")
            ]
    except Exception:
        pass
    return []


def sb_append_chat_log(role: str, content: str, user_key: str = DEFAULT_USER_KEY) -> None:
    sb = get_supabase_client()
    if sb is None or role not in ("user", "assistant") or not content:
        return
    try:
        sb.table("chat_logs").insert({"user_key": user_key, "role": role, "content": content}).execute()
    except Exception:
        pass


def sb_clear_chat_logs(user_key: str = DEFAULT_USER_KEY) -> None:
    sb = get_supabase_client()
    if sb is None:
        return
    try:
        sb.table("chat_logs").delete().eq("user_key", user_key).execute()
    except Exception:
        pass


# ==========================================
# GEMINI CHATBOT HELPER
# ==========================================
def build_market_context_text(
    selected_group: str,
    capital_vnd: float,
    max_risk_per_trade_pct: float,
    max_weight_pct: float,
    atr_mult: float,
    df_ranked: pd.DataFrame,
    df_port: pd.DataFrame,
    picked_sym: str,
) -> str:
    sector_csv = ""
    if df_ranked is not None and not df_ranked.empty:
        sec_cols = [
            "Hạng", "Mã CK", "Giá Khớp", "% Ngày", "Điểm BCTC", "Xác suất tăng (%)",
            "Rủi ro (%)", "Khuyến nghị Bot", "SL CP ước tính", "Vốn phân bổ (đ)",
            "Cắt lỗ (Nghìn)", "Lỗ nếu chạm SL (đ)", "ROE FY (%)", "P/E", "P/B",
        ]
        avail_sec = [c for c in sec_cols if c in df_ranked.columns]
        sector_csv = df_ranked[avail_sec].head(8).to_csv(index=False)

    port_csv = ""
    if df_port is not None and not df_port.empty:
        port_cols = [
            "Mã CK", "Số lượng CP", "Giá vốn (Nghìn)", "Giá hiện tại (Nghìn)",
            "Lãi/Lỗ (%)", "Tỷ trọng / Vốn (%)", "Cắt lỗ áp dụng (Nghìn)",
            "Lỗ nếu chạm SL (đ)", "Trạng thái quản trị",
        ]
        avail_port = [c for c in port_cols if c in df_port.columns]
        port_csv = df_port[avail_port].to_csv(index=False)

    now_str = datetime.now().strftime("%H:%M %d/%m/%Y")
    cap_str = format_vnd_compact(capital_vnd)
    return (
        f"Thời điểm: {now_str}\n"
        f"Tổng vốn giao dịch: {cap_str}\n"
        f"Rủi ro tối đa mỗi lệnh: {max_risk_per_trade_pct:.1f}% vốn | "
        f"Trần tỷ trọng 1 mã: {max_weight_pct:.1f}% vốn | Hệ số cắt lỗ: {atr_mult:.2f}x ATR\n"
        f"Nhóm ngành đang chọn: {selected_group} | Mã đang soi chi tiết: {picked_sym}\n\n"
        f"TOP MÃ TRONG NHÓM NGÀNH:\n{sector_csv or 'Chưa có dữ liệu'}\n\n"
        f"DANH MỤC ĐANG NẮM GIỮ:\n{port_csv or 'Chưa có dữ liệu'}"
    )


def ask_gemini_chatbot(user_message: str, chat_history: list, context_text: str) -> str:
    client = get_ai_client()
    if client is None:
        return (
            "⚠️ Chưa tìm thấy `GOOGLE_API_KEY` (hoặc `GEMINI_API_KEY`). "
            "Hãy thêm key vào `.streamlit/secrets.toml` hoặc biến môi trường rồi thử lại."
        )

    system_prompt = (
        "Bạn là trợ lý phân tích cổ phiếu Việt Nam và quản trị rủi ro danh mục cho ứng dụng VN Sector AI Bot. "
        "Hãy trả lời ngắn gọn, rõ ràng, thực tế bằng tiếng Việt. "
        "Dựa vào dữ liệu ngữ cảnh được cung cấp để giải thích luận điểm BCTC, rủi ro cắt lỗ, "
        "tỷ trọng vốn và gợi ý kịch bản kiểm soát rủi ro. Luôn nhấn mạnh thông tin chỉ mang tính "
        "tham khảo hỗ trợ quyết định, không phải tư vấn đầu tư tài chính bắt buộc."
    )

    contents = []
    for msg in chat_history[-10:]:
        role = msg.get("role")
        text = str(msg.get("content", "")).strip()
        if not text:
            continue
        if role == "user":
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=text)]))
        elif role == "assistant":
            contents.append(types.Content(role="model", parts=[types.Part.from_text(text=text)]))

    prompt_with_ctx = f"[NGỮ CẢNH DỮ LIỆU HIỆN TẠI]\n{context_text}\n\n[CÂU HỎI CỦA NGƯỜI DÙNG]\n{user_message}"
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=prompt_with_ctx)]))

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=system_prompt),
        )
        return (response.text or "").strip() or "Mô hình không trả về nội dung văn bản."
    except Exception as e:
        return f"❌ Lỗi gọi Gemini API (`{GEMINI_MODEL}`): {e}"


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
    url = f"https://dchart-api.vndirect.com.vn/dchart/history?resolution=D&symbol={sym}&from={start_ts}&to={end_ts}"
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

    scores, win_probs, risk_pcts, actions, reasons = [], [], [], [], []
    stop_losses, risk_per_share_list, pos_weights, pos_values_vnd = [], [], [], []
    est_shares_list, est_loss_vnd_list, actual_cap_risk_pct_list, rm_notes = [], [], [], []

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
            alloc_pct, pos_vnd, shares, loss_vnd, cap_risk_pct = 0.0, 0.0, 0, 0.0, 0.0
        else:
            if pd.notna(risk_per_sh_vnd) and risk_per_sh_vnd > 0 and pd.notna(price_vnd) and price_vnd > 0:
                val_by_risk = (risk_budget_vnd / risk_per_sh_vnd) * price_vnd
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
def init_session_state():
    if "risk_settings_loaded" not in st.session_state:
        st.session_state["risk_settings"] = sb_load_risk_settings()
        st.session_state["risk_settings_loaded"] = True

    if "personal_holdings" not in st.session_state:
        st.session_state["personal_holdings"] = sb_load_holdings()

    if "chat_messages" not in st.session_state:
        loaded_logs = sb_load_chat_logs(limit=30)
        if loaded_logs:
            st.session_state["chat_messages"] = loaded_logs
        else:
            st.session_state["chat_messages"] = [
                {
                    "role": "assistant",
                    "content": (
                        f"Xin chào! Tôi là Trợ lý AI (**`{GEMINI_MODEL}`**). "
                        "Bạn có thể hỏi về top cổ phiếu trong ngành đang lọc, mức cắt lỗ theo ATR, "
                        "hoặc kiểm tra mức độ tập trung vốn và rủi ro trong danh mục cá nhân."
                    ),
                }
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


init_session_state()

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

rs = st.session_state["risk_settings"]

with st.sidebar:
    st.title("🏦 Trợ Lý Market VN")
    st.caption(f"Cập nhật: {datetime.now().strftime('%H:%M:%S - %d/%m/%Y')}")

    if get_supabase_client() is not None:
        st.caption("🗄️ Supabase: **Đã kết nối**")
    else:
        st.caption("⚠️ Supabase: **Chưa cấu hình URL/KEY**")

    if get_ai_client() is not None:
        st.caption(f"🤖 Gemini sẵn sàng: `{GEMINI_MODEL}`")
    else:
        st.caption("⚠️ Chưa có `GOOGLE_API_KEY` (Chatbot ở chế độ nhắc cấu hình)")

    col_btn1, col_btn2 = st.columns(2)
    if col_btn1.button("🔄 Giá mới", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    if col_btn2.button("☁️ Tải lại DB", use_container_width=True):
        st.session_state["risk_settings"] = sb_load_risk_settings()
        st.session_state["personal_holdings"] = sb_load_holdings()
        loaded_logs = sb_load_chat_logs(limit=30)
        if loaded_logs:
            st.session_state["chat_messages"] = loaded_logs
        st.rerun()

    st.divider()
    st.subheader("💰 Nhập Vốn & Cân Đo Rủi Ro")
    unit_options = ["Triệu VNĐ", "VNĐ", "Tỷ VNĐ"]
    saved_unit_idx = unit_options.index(rs["capital_unit"]) if rs["capital_unit"] in unit_options else 0
    capital_unit = st.radio(
        "Đơn vị nhập vốn:",
        options=unit_options,
        index=saved_unit_idx,
        horizontal=True,
    )
    unit_mult = {"VNĐ": 1.0, "Triệu VNĐ": 1_000_000.0, "Tỷ VNĐ": 1_000_000_000.0}[capital_unit]

    capital_input = st.number_input(
        f"Tổng vốn giao dịch ({capital_unit}):",
        min_value=0.0,
        max_value=1_000_000_000_000.0,
        value=float(rs["capital_input"]),
        step=10.0 if capital_unit == "Triệu VNĐ" else (1_000_000.0 if capital_unit == "VNĐ" else 0.05),
    )
    capital_vnd = float(capital_input) * unit_mult
    st.caption(f"Vốn quy đổi: **{format_vnd_compact(capital_vnd)}**")

    max_risk_per_trade_pct = st.slider(
        "Rủi ro tối đa mỗi lệnh (% vốn):",
        min_value=0.5,
        max_value=10.0,
        value=float(rs["max_risk_per_trade_pct"]),
        step=0.5,
    )
    max_weight_pct = st.slider(
        "Trần tỷ trọng tối đa 1 mã (% vốn):",
        min_value=5.0,
        max_value=50.0,
        value=float(rs["max_weight_pct"]),
        step=5.0,
    )
    atr_mult = st.slider(
        "Hệ số cắt lỗ theo ATR (× ATR):",
        min_value=0.5,
        max_value=4.0,
        value=float(rs["atr_mult"]),
        step=0.25,
    )
    max_allowed_risk_pct = st.slider(
        "Ngưỡng loại mã rủi ro cao (%):",
        min_value=35.0,
        max_value=85.0,
        value=float(rs["max_allowed_risk_pct"]),
        step=5.0,
    )

    if st.button("💾 Lưu cấu hình vốn lên Supabase", use_container_width=True):
        new_settings = {
            "capital_input": capital_input,
            "capital_unit": capital_unit,
            "capital_vnd": capital_vnd,
            "max_risk_per_trade_pct": max_risk_per_trade_pct,
            "max_weight_pct": max_weight_pct,
            "atr_mult": atr_mult,
            "max_allowed_risk_pct": max_allowed_risk_pct,
        }
        st.session_state["risk_settings"] = new_settings
        if sb_save_risk_settings(new_settings):
            st.success("Đã lưu cấu hình vốn lên Supabase!")
        else:
            st.info("Đã cập nhật cục bộ (chưa kết nối Supabase).")

    st.divider()
    st.subheader("🏭 Bộ Lọc Nhóm Ngành")
    all_sectors = sorted(df_all["Lĩnh vực"].dropna().unique().tolist())
    all_industries = sorted(df_all["Nhóm ngành"].dropna().unique().tolist())

    filter_level = st.radio(
        "Chế độ lọc ngành:",
        options=["Theo Nhóm ngành chi tiết", "Theo Lĩnh vực lớn (20 nhóm cấp 1)"],
    )

    if filter_level.startswith("Theo Nhóm ngành chi tiết"):
        bank_industries = [x for x in all_industries if "Banks" in x]
        default_idx = all_industries.index(bank_industries[0]) if bank_industries else 0
        selected_group = st.selectbox("Chọn Nhóm ngành:", options=all_industries, index=default_idx)
        df_group = df_all[df_all["Nhóm ngành"] == selected_group].copy()
    else:
        default_sec_idx = 0
        for i, s in enumerate(all_sectors):
            if "Tài chính" in s:
                default_sec_idx = i
                break
        selected_group = st.selectbox("Chọn Lĩnh vực lớn:", options=all_sectors, index=default_sec_idx)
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

tab_bot, tab_portfolio, tab_detail, tab_overview, tab_chat = st.tabs([
    f"🏆 Cân Đo & So Sánh Ngành: {selected_group}",
    "💼 Danh Mục Cá Nhân & Quản Trị Rủi Ro",
    "📈 Soi Chi Tiết Mã & Vùng Cắt Lỗ",
    f"🗂️ Toàn Cảnh {len(all_industries)} Nhóm Ngành",
    "💬 Chatbot Gemini AI",
])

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

df_port_preview = build_portfolio_risk_df(
    st.session_state["personal_holdings"],
    df_all,
    capital_vnd=capital_vnd,
    max_risk_per_trade_pct=max_risk_per_trade_pct,
    max_weight_pct=max_weight_pct,
    atr_mult=atr_mult,
)

# --- TAB 1: CÂN ĐO & SO SÁNH NGÀNH ---
with tab_bot:
    if df_ranked.empty:
        st.warning("Nhóm ngành này hiện chưa có mã đạt điều kiện lọc.")
    else:
        top1 = df_ranked.iloc[0]
        risk_budget_total = capital_vnd * (max_risk_per_trade_pct / 100.0)
        total_alloc_vnd = float(df_ranked["Vốn phân bổ (đ)"].sum())
        total_sl_loss_vnd = float(df_ranked["Lỗ nếu chạm SL (đ)"].sum())
        total_sl_risk_pct = (total_sl_loss_vnd / capital_vnd * 100.0) if capital_vnd > 0 else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Tổng vốn nhập",
            format_vnd_compact(capital_vnd),
            delta=f"Ngân sách rủi ro/lệnh: {format_vnd_compact(risk_budget_total)}",
        )
        c2.metric(
            "Ứng viên #1 ngành",
            f"{top1['Mã CK']} ({top1['Sàn']})",
            delta=f"Điểm BCTC: {top1['Điểm BCTC']}/100",
        )
        c3.metric(
            "Lỗ ước tính #1 (nếu chạm SL)",
            format_vnd_compact(top1["Lỗ nếu chạm SL (đ)"]),
            delta=f"{top1['Rủi ro / Tổng vốn (%)']:.2f}% tổng vốn",
        )
        c4.metric(
            "Tổng vốn đề xuất (ngành)",
            format_vnd_compact(total_alloc_vnd),
            delta=f"Tổng lỗ nếu tất cả chạm SL: {total_sl_risk_pct:.2f}% vốn",
        )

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
            f'<div class="bot-box"><div class="bot-header">💡 Gợi Ý Phân Bổ & Kiểm Soát Rủi Ro — {selected_group}</div>{rec_lines}</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="chart-note">📊 <b>Bảng xếp hạng & phân bổ vốn theo rủi ro:</b> Cắt lỗ tính theo <code>Giá khớp - Hệ số ATR × ATR</code>, khối lượng làm tròn theo lô 100 CP trên sàn VN.</div>',
            unsafe_allow_html=True,
        )

        cols_show = [
            "Hạng", "Mã CK", "Sàn", "Giá Khớp", "% Ngày", "Điểm BCTC",
            "Xác suất tăng (%)", "Rủi ro (%)", "Khuyến nghị Bot", "SL CP ước tính",
            "Vốn phân bổ (đ)", "Tỷ trọng thực tế (%)", "Cắt lỗ (Nghìn)",
            "Lỗ nếu chạm SL (đ)", "Rủi ro / Tổng vốn (%)", "ROE FY (%)",
            "P/E", "P/B", "Cảnh báo rủi ro", "Luận điểm BCTC",
        ]
        fmt_dict = {
            "Giá Khớp": "{:,.2f}",
            "% Ngày": "{:+.2f}%",
            "Điểm BCTC": "{:.1f}",
            "Xác suất tăng (%)": "{:.1f}%",
            "Rủi ro (%)": "{:.1f}%",
            "SL CP ước tính": "{:,.0f}",
            "Vốn phân bổ (đ)": "{:,.0f}",
            "Tỷ trọng thực tế (%)": "{:.1f}%",
            "Cắt lỗ (Nghìn)": "{:,.2f}",
            "Lỗ nếu chạm SL (đ)": "{:,.0f}",
            "Rủi ro / Tổng vốn (%)": "{:.2f}%",
            "ROE FY (%)": "{:.2f}%",
            "P/E": "{:.2f}",
            "P/B": "{:.2f}",
        }
        render_styled_table(df_ranked[cols_show], fmt_dict, height=420, pnl_cols=["% Ngày"])

# --- TAB 2: DANH MỤC CÁ NHÂN ---
with tab_portfolio:
    st.subheader("💼 Quản Lý Danh Mục Đang Nắm Giữ & Cắt Lỗ Thực Tế")

    with st.expander("➕ Thêm hoặc cập nhật mã đang nắm giữ", expanded=False):
        with st.form("add_holding_form", clear_on_submit=True):
            f1, f2, f3, f4 = st.columns(4)
            in_sym = f1.text_input("Mã CK (VD: FPT, SSI, MBB):").upper().strip()
            in_qty = f2.number_input("Số lượng CP:", min_value=0, step=100, value=1000)
            in_cost = f3.number_input("Giá vốn (Nghìn đ):", min_value=0.0, step=0.1, value=25.0)
            in_sl = f4.number_input("Cắt lỗ riêng (Nghìn đ, 0 = dùng ATR):", min_value=0.0, step=0.1, value=0.0)
            submitted = st.form_submit_button("Lưu vào danh mục")
            if submitted and in_sym and in_qty > 0:
                new_item = {
                    "Mã CK": in_sym,
                    "Số lượng CP": int(in_qty),
                    "Giá vốn (Nghìn)": float(in_cost),
                    "Cắt lỗ riêng (Nghìn)": float(in_sl),
                }
                updated = False
                for h in st.session_state["personal_holdings"]:
                    if h["Mã CK"] == in_sym:
                        h.update(new_item)
                        updated = True
                        break
                if not updated:
                    st.session_state["personal_holdings"].append(new_item)
                sb_upsert_holding(new_item)
                st.success(f"Đã lưu mã {in_sym} vào danh mục & Supabase.")
                st.rerun()

    editor_df = (
        pd.DataFrame(st.session_state["personal_holdings"])
        if st.session_state["personal_holdings"]
        else pd.DataFrame(columns=["Mã CK", "Số lượng CP", "Giá vốn (Nghìn)", "Cắt lỗ riêng (Nghìn)"])
    )
    edited_holdings = st.data_editor(
        editor_df,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="portfolio_editor",
    )
    if st.button("💾 Áp dụng thay đổi bảng danh mục"):
        records = edited_holdings.to_dict(orient="records")
        st.session_state["personal_holdings"] = records
        if sb_sync_all_holdings(records):
            st.success("Đã đồng bộ toàn bộ danh mục lên Supabase!")
        st.rerun()

    if df_port_preview.empty:
        st.info("Danh mục hiện chưa có mã nào với số lượng > 0.")
    else:
        tot_val = float(df_port_preview["Giá trị hiện tại (đ)"].sum())
        tot_pnl = float(df_port_preview["Lãi/Lỗ tạm tính (đ)"].sum())
        tot_sl_loss = float(df_port_preview["Lỗ nếu chạm SL (đ)"].sum())
        tot_sl_pct = (tot_sl_loss / capital_vnd * 100.0) if capital_vnd > 0 else 0.0

        p1, p2, p3, p4 = st.columns(4)
        p1.metric(
            "Giá trị danh mục",
            format_vnd_compact(tot_val),
            delta=f"{(tot_val / capital_vnd * 100):.1f}% vốn" if capital_vnd > 0 else None,
        )
        p2.metric("Lãi/Lỗ tạm tính", format_vnd_compact(tot_pnl))
        p3.metric("Tổng lỗ nếu chạm SL", format_vnd_compact(tot_sl_loss))
        p4.metric("Rủi ro SL / Tổng vốn", f"{tot_sl_pct:.2f}%")

        port_fmt = {
            "Số lượng CP": "{:,.0f}",
            "Giá vốn (Nghìn)": "{:,.2f}",
            "Giá hiện tại (Nghìn)": "{:,.2f}",
            "Giá trị hiện tại (đ)": "{:,.0f}",
            "Lãi/Lỗ tạm tính (đ)": "{:+,.0f}",
            "Lãi/Lỗ (%)": "{:+.2f}%",
            "Tỷ trọng / Vốn (%)": "{:.1f}%",
            "Cắt lỗ áp dụng (Nghìn)": "{:,.2f}",
            "Lỗ nếu chạm SL (đ)": "{:,.0f}",
            "Rủi ro / Tổng vốn (%)": "{:.2f}%",
            "ROE FY (%)": "{:.2f}%",
            "P/E": "{:.2f}",
        }
        render_styled_table(df_port_preview, port_fmt, height=340, pnl_cols=["Lãi/Lỗ tạm tính (đ)", "Lãi/Lỗ (%)"])

# --- TAB 3: SOI CHI TIẾT MÃ ---
sym_options = df_all["Mã CK"].tolist()
default_sym_idx = sym_options.index("VCB") if "VCB" in sym_options else 0

with tab_detail:
    st.subheader("📈 Soi Chi Tiết Mã & Biểu Đồ Giá Lịch Sử")
    picked_sym = st.selectbox("Chọn mã cổ phiếu để soi:", options=sym_options, index=default_sym_idx)

    row_info = df_all[df_all["Mã CK"] == picked_sym].iloc[0]
    pe_disp = f"{row_info['P/E']}" if pd.notna(row_info["P/E"]) else "—"
    pb_disp = f"{row_info['P/B']}" if pd.notna(row_info["P/B"]) else "—"
    roe_disp = f"{row_info['ROE FY (%)']}%" if pd.notna(row_info["ROE FY (%)"]) else "—"

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Giá khớp", f"{row_info['Giá Khớp']:,.2f}k", delta=f"{row_info['% Ngày']:+.2f}%")
    d2.metric("Vốn hóa", f"{row_info['Vốn hóa (Tỷ)']:,.1f} tỷ")
    d3.metric("P/E / P/B", f"{pe_disp} / {pb_disp}")
    d4.metric("ROE FY / ATR", f"{roe_disp} / {row_info['ATR']:,.2f}k")

    st.caption(f"**Doanh nghiệp:** {row_info['Doanh nghiệp']} | **Sàn:** {row_info['Sàn']} | **Nhóm ngành:** {row_info['Nhóm ngành']}")

    lookback_days = st.slider("Số ngày lịch sử (OHLC):", min_value=30, max_value=365, value=120, step=15)
    df_ohlc = fetch_stock_ohlc(picked_sym, days=lookback_days)
    if df_ohlc.empty:
        st.warning("Chưa lấy được chuỗi giá lịch sử cho mã này.")
    else:
        chart_df = df_ohlc.set_index("time")[["close"]]
        chart_df.columns = ["Giá đóng cửa (Nghìn đ)"]
        st.line_chart(chart_df, height=340)

# --- TAB 4: TOÀN CẢNH NGÀNH ---
with tab_overview:
    st.subheader(f"🗂️ Tổng Hợp {len(all_industries)} Nhóm Ngành")
    sec_summary = (
        df_all.groupby(["Lĩnh vực", "Nhóm ngành"], dropna=False)
        .agg(
            Số_mã=("Mã CK", "count"),
            Vốn_hóa_tỷ=("Vốn hóa (Tỷ)", "sum"),
            ROE_trung_vị=("ROE FY (%)", "median"),
            PE_trung_vị=("P/E", "median"),
            TB_ngày_pct=("% Ngày", "mean"),
        )
        .reset_index()
        .sort_values(by="Vốn_hóa_tỷ", ascending=False)
    )
    ov_fmt = {
        "Số_mã": "{:,.0f}",
        "Vốn_hóa_tỷ": "{:,.1f}",
        "ROE_trung_vị": "{:.2f}%",
        "PE_trung_vị": "{:.2f}",
        "TB_ngày_pct": "{:+.2f}%",
    }
    render_styled_table(sec_summary, ov_fmt, height=440, pnl_cols=["TB_ngày_pct"])

# --- TAB 5: CHATBOT GEMINI AI ---
with tab_chat:
    st.subheader(f"💬 Chatbot Phân Tích Thị Trường & Rủi Ro (`{GEMINI_MODEL}`)")

    top_col1, top_col2, top_col3 = st.columns([2, 2, 1])
    prompt_preset = None
    if top_col1.button("📌 Tóm tắt top mã ngành đang chọn", use_container_width=True):
        prompt_preset = f"Tóm tắt 3 mã nổi bật nhất trong nhóm ngành '{selected_group}' dựa trên điểm BCTC, cắt lỗ ATR và rủi ro chạm SL theo vốn hiện tại."
    if top_col2.button("🛡️ Rà soát rủi ro danh mục nắm giữ", use_container_width=True):
        prompt_preset = "Rà soát danh mục đang nắm giữ: mã nào có tỷ trọng hoặc mức lỗ chạm SL vượt ngưỡng quản trị rủi ro và cần lưu ý gì?"
    if top_col3.button("🗑️ Xóa chat", use_container_width=True):
        sb_clear_chat_logs()
        st.session_state["chat_messages"] = [
            {
                "role": "assistant",
                "content": "Đã xóa lịch sử hội thoại trên ứng dụng và Supabase. Bạn cần phân tích thêm mã, ngành hay mức rủi ro nào?",
            }
        ]
        st.rerun()

    current_ctx = build_market_context_text(
        selected_group=selected_group,
        capital_vnd=capital_vnd,
        max_risk_per_trade_pct=max_risk_per_trade_pct,
        max_weight_pct=max_weight_pct,
        atr_mult=atr_mult,
        df_ranked=df_ranked,
        df_port=df_port_preview,
        picked_sym=sym_options[default_sym_idx] if sym_options else "",
    )

    for m in st.session_state["chat_messages"]:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    user_q = st.chat_input("Nhập câu hỏi về cổ phiếu, BCTC, cắt lỗ ATR hoặc quản trị vốn...")
    final_q = user_q or prompt_preset

    if final_q:
        st.session_state["chat_messages"].append({"role": "user", "content": final_q})
        sb_append_chat_log("user", final_q)
        with st.chat_message("user"):
            st.markdown(final_q)

        with st.chat_message("assistant"):
            with st.spinner("Đang phân tích dữ liệu với Gemini..."):
                reply = ask_gemini_chatbot(
                    user_message=final_q,
                    chat_history=st.session_state["chat_messages"][:-1],
                    context_text=current_ctx,
                )
            st.markdown(reply)

        st.session_state["chat_messages"].append({"role": "assistant", "content": reply})
        sb_append_chat_log("assistant", reply)
