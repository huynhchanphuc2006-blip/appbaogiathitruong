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
