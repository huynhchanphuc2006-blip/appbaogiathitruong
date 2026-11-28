@st.cache_data(ttl=120)
def fetch_vci_history(symbol: str, days: int = 90) -> pd.DataFrame | None:
  """Lấy dữ liệu OHLCV thực tế từ VNDirect DChart API (không bị chặn IP quốc tế)"""
  end_ts = int(datetime.now().timestamp())
  start_ts = int((datetime.now() - timedelta(days=days + 20)).timestamp())
  url = (
      "https://dchart-api.vndirect.com.vn/dchart/history"
      f"?resolution=D&symbol={symbol.upper()}&from={start_ts}&to={end_ts}"
  )
  headers = {"User-Agent": "Mozilla/5.0"}

  try:
    resp = requests.get(url, headers=headers, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    if data.get("s") != "ok" or not data.get("t"):
      return None

    df = pd.DataFrame({
        "time": [datetime.fromtimestamp(int(t)) for t in data["t"]],
        "open": [round(float(x), 2) for x in data["o"]],
        "high": [round(float(x), 2) for x in data["h"]],
        "low": [round(float(x), 2) for x in data["l"]],
        "close": [round(float(x), 2) for x in data["c"]],
        "volume": [int(x) for x in data["v"]],
    })
    return df.tail(days).reset_index(drop=True)
  except Exception:
    return None
