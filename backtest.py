import os
import io
import time
from datetime import datetime, timezone, timedelta
import requests
from requests.adapters import HTTPAdapter
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor

# ==========================================
# [백테스트 v3 설정] 핵심선(0/1/2) 전용 + 서킷브레이커 + 1.1R 70% 분할익절
# ==========================================
START_KST_STR = "2026-11-11 08:00:00"
MAX_COINS = 80
LEVERAGE = 30
SEED_ALLOC_PCT = 1.0        # 1회 진입 시드 비중 (1.0%)
ROUND_TRIP_FEE_PCT = 0.08   # 왕복 수수료 (0.08% -> 30배 ROE -2.4%)

# [포트폴리오 & 서킷 브레이커]
MAX_OPEN_POSITIONS = 2      # 최대 동시 보유 2종목으로 집중
COOLDOWN_HOURS = 12         # 동일 종목 청산 후 12시간 재진입 금지
STREAK_LIMIT = 2            # 24시간 내 2연속 손절 시
PAUSE_HOURS_ON_STREAK = 24  # 24시간 매매 중단 (약세장 연쇄 손절 차단)

CFG_1H = {"limit": 300, "swing": 5, "min_gap": 18, "max_drop": 0.35, "ms": 3600_000}
CFG_4H = {"limit": 120, "ms": 14400_000}

VOL_MULT = 1.0
ALLOW_WICK_PCT = 1.5
MAX_SPIKE_WICK = 0.08

# [손익비 & 분할 익절 최적화]
MAX_SL_PCT = 1.8            # 최대 손절폭 (-1.8% -> 30배 -54% ROE)
MIN_SL_PCT = 0.45           # 최소 손절폭 (-0.45%)
TP1_RR_MULT = 1.1           # TP1 = 손절폭의 1.1배 (빠른 70% 수익 확정 + 본절 전환)
MIN_TP1_PCT = 1.4           # TP1 최소 상승폭 (+1.4% -> 30배 +42% ROE)
TP1_CLOSE_WEIGHT = 0.70     # TP1 도달 시 70% 익절, 30% 본절 홀딩

ENTRY_MIN_PCT = -0.40       # 지지선 아래 꼬리 허용 (-0.40%)
ENTRY_MAX_PCT = 0.25        # 지지선 위 진입 허용 (+0.25%)
MIN_TP2_PCT = 2.8           # TP2(+0.5선) 최소 기대 수익률 (+2.8%)
MAX_RSI = 55.0              # 눌림목 구간만 허용

# 진입은 핵심 정수 레벨(0.0, 1.0, 2.0)만 허용, TP2는 바로 위 0.5 단위 저항선 활용
ENTRY_LEVELS = [0.0, 1.0, 2.0]
# ==========================================

TOKEN = (os.environ.get("TELEGRAM_TOKEN") or "").strip()
CHAT_ID = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
KST = timezone(timedelta(hours=9))

session = requests.Session()
adapter = HTTPAdapter(pool_connections=20, pool_maxsize=20)
session.mount("https://", adapter)


def send_telegram_text(text):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    lines = text.split("\n")
    chunks, cur = [], ""
    for line in lines:
        if len(cur) + len(line) + 1 > 3800:
            chunks.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        chunks.append(cur)

    for chunk in chunks:
        data = {
            "chat_id": CHAT_ID,
            "text": chunk,
            "parse_mode": "HTML",
            "disable_web_page_preview": True
        }
        resp = session.post(url, data=data, timeout=15)
        resp.raise_for_status()
        time.sleep(0.25)


def send_telegram_photo(img_buf, caption):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    files = {"photo": ("backtest_v3.png", img_buf, "image/png")}
    data = {"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"}
    resp = session.post(url, files=files, data=data, timeout=15)
    resp.raise_for_status()


def fetch_klines_range(symbol, interval, start_ms, end_ms):
    url = "https://data-api.binance.vision/api/v3/klines"
    all_rows = []
    cur_start = start_ms

    while cur_start < end_ms:
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": cur_start,
            "endTime": end_ms,
            "limit": 1000
        }
        res = session.get(url, params=params, timeout=(4, 8))
        if res.status_code != 200:
            break
        rows = res.json()
        if not rows:
            break
        all_rows.extend(rows)
        last_open = rows[-1][0]
        if last_open <= cur_start or len(rows) < 1000:
            break
        cur_start = last_open + 1

    if len(all_rows) < 50:
        return None

    df = pd.DataFrame(all_rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"
    ])
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["open_time"] = df["open_time"].astype(np.int64)
    df["close_time"] = df["close_time"].astype(np.int64)

    df["vol_ma20"] = df["volume"].rolling(20).mean()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi14"] = (100 - (100 / (1 + rs))).fillna(50.0)

    body_top = np.maximum(df["open"].values, df["close"].values)
    df["wick_ratio"] = (df["high"].values - body_top) / np.where(body_top > 0, body_top, 1.0)
    return df


def get_top_matched_symbols(max_coins=80):
    upbit_res = session.get("https://api.upbit.com/v1/market/all", timeout=(3, 5)).json()
    krw_markets = [m["market"] for m in upbit_res if m["market"].startswith("KRW-")]

    tickers = []
    for i in range(0, len(krw_markets), 100):
        chunk = ",".join(krw_markets[i:i + 100])
        res = session.get(
            "https://api.upbit.com/v1/ticker",
            params={"markets": chunk},
            timeout=(3, 5)
        ).json()
        tickers.extend(res)

    tickers.sort(key=lambda x: x.get("acc_trade_price_24h", 0), reverse=True)

    bn_res = session.get(
        "https://data-api.binance.vision/api/v3/exchangeInfo",
        timeout=(3, 5)
    ).json()
    bn_bases = {
        s["baseAsset"] for s in bn_res["symbols"]
        if s["quoteAsset"] == "USDT" and s["status"] == "TRADING"
    }

    matched = []
    rank = 0
    for t in tickers:
        base = t["market"].split("-")[1]
        if base in bn_bases:
            rank += 1
            matched.append({
                "symbol": f"{base}USDT",
                "rank": rank,
                "is_top30": rank <= 30,
            })
            if len(matched) >= max_coins:
                break
    return matched


def fetch_symbol_bundle(args):
    coin, start_ms, end_ms = args
    sym = coin["symbol"]
    df_1h = fetch_klines_range(sym, "1h", start_ms - 320 * CFG_1H["ms"], end_ms)
    df_4h = fetch_klines_range(sym, "4h", start_ms - 100 * CFG_4H["ms"], end_ms)
    if df_1h is None or df_4h is None:
        return sym, None
    return sym, {"1h": df_1h, "4h": df_4h}


def check_btc_at_time(btc_bundle, eval_ms):
    df1 = btc_bundle.get("1h")
    df4 = btc_bundle.get("4h")
    if df1 is None or df4 is None:
        return True

    idx1 = int(np.searchsorted(df1["close_time"].values, eval_ms, side="right")) - 1
    idx4 = int(np.searchsorted(df4["close_time"].values, eval_ms, side="right")) - 1
    if idx1 < 3 or idx4 < 2:
        return True

    c1_now = df1["close"].iloc[idx1]
    o1_now = df1["open"].iloc[idx1]
    ema1 = df1["ema20"].iloc[idx1]

    chg_1h = (c1_now - o1_now) / o1_now * 100.0
    chg_2h = (c1_now - df1["close"].iloc[idx1 - 2]) / df1["close"].iloc[idx1 - 2] * 100.0

    c4_now = df4["close"].iloc[idx4]
    o4_now = df4["open"].iloc[idx4]
    ema4 = df4["ema20"].iloc[idx4]
    chg_4h = (c4_now - o4_now) / o4_now * 100.0

    # BTC 급락 차단
    if chg_1h <= -1.0 or chg_2h <= -1.5 or chg_4h <= -1.8:
        return False

    # BTC 슬로우 블리드(서서히 흘러내리는 약세장) 차단:
    # 1H와 4H 모두 EMA20 아래에 놓여 있으면 알트 30배 롱 금지
    if c1_now < ema1 and c4_now < ema4:
        return False

    return True


def evaluate_1h_with_4h_filter(coin, bundle, eval_ms):
    df1 = bundle["1h"]
    df4 = bundle["4h"]

    end_idx = int(np.searchsorted(df1["close_time"].values, eval_ms, side="right"))
    if end_idx < 100:
        return None

    # 상위 타임프레임(4H) 하락 추세 필터
    idx4 = int(np.searchsorted(df4["close_time"].values, eval_ms, side="right")) - 1
    if idx4 >= 50:
        c4 = df4["close"].iloc[idx4]
        ema20_4 = df4["ema20"].iloc[idx4]
        ema50_4 = df4["ema50"].iloc[idx4]
        if c4 < ema20_4 * 0.985 and ema20_4 < ema50_4:
            return None

    limit = CFG_1H["limit"]
    start_idx = max(0, end_idx - limit)
    n = end_idx - start_idx
    if n < 80:
        return None

    x_last = end_idx - 1
    curr_rsi = float(df1["rsi14"].iloc[x_last])
    if curr_rsi > MAX_RSI:
        return None

    opens = df1["open"].values[start_idx:end_idx]
    highs = df1["high"].values[start_idx:end_idx]
    lows = df1["low"].values[start_idx:end_idx]
    closes = df1["close"].values[start_idx:end_idx]
    vols = df1["volume"].values[start_idx:end_idx]
    vol_ma = df1["vol_ma20"].values[start_idx:end_idx]
    wick_ratio = df1["wick_ratio"].values[start_idx:end_idx]

    curr_price = closes[-1]

    recent_low = float(np.min(lows[-3:]))
    struct_sl = recent_low * 0.9965
    sl_dist_pct = (curr_price - struct_sl) / curr_price * 100.0
    if not (MIN_SL_PCT <= sl_dist_pct <= MAX_SL_PCT):
        return None

    o_now, h_now, l_now, c_now = opens[-1], highs[-1], lows[-1], closes[-1]
    v_now, v_ma_now = vols[-1], vol_ma[-1]
    body_pct = (c_now - o_now) / o_now * 100.0

    c_range = h_now - l_now
    l_wick_ratio = ((min(o_now, c_now) - l_now) / c_range) if c_range > 0 else 0.0
    c_pos = ((c_now - l_now) / c_range) if c_range > 0 else 0.5

    strong_bull = (body_pct >= 0.40) and (c_pos >= 0.60)
    strong_hammer = (l_wick_ratio >= 0.50) and (c_pos >= 0.65) and (c_now >= closes[-2] * 0.998)
    if not (strong_bull or strong_hammer):
        return None

    if not np.isnan(v_ma_now) and not strong_bull and v_now > v_ma_now * 1.4:
        return None

    swing_order = CFG_1H["swing"]
    min_gap = CFG_1H["min_gap"]
    max_drop = CFG_1H["max_drop"]

    s_high = pd.Series(highs)
    rolling_max = s_high.rolling(window=swing_order * 2 + 1, center=True).max().values
    swing_indices = np.where(highs == rolling_max)[0].tolist()

    early_swings = [
        i for i in swing_indices
        if swing_order <= i <= int(n * 0.55) and wick_ratio[i] <= MAX_SPIKE_WICK
    ]
    if not early_swings:
        return None
    x1 = max(early_swings, key=lambda i: highs[i])
    y1 = highs[x1]

    candidates_x2 = []
    for i in swing_indices:
        if i < x1 + min_gap or i > n - 12:
            continue
        if highs[i] >= y1 or wick_ratio[i] > MAX_SPIKE_WICK:
            continue

        drop_per_bar = ((y1 - highs[i]) / y1) / (i - x1) * 100.0
        if drop_per_bar > max_drop:
            continue

        local_vol = np.max(vols[max(0, i - 2):min(n, i + 3)])
        if not np.isnan(vol_ma[i]) and local_vol < vol_ma[i] * VOL_MULT:
            continue

        slope = (highs[i] - y1) / (i - x1)
        mid_idx = np.arange(x1 + 1, i)
        line_vals = y1 + slope * (mid_idx - x1)
        if np.all(highs[mid_idx] <= line_vals * (1.0 + ALLOW_WICK_PCT / 100.0)):
            candidates_x2.append(i)

    if not candidates_x2:
        return None

    x2 = max(candidates_x2, key=lambda i: highs[i])
    y2 = highs[x2]
    slope = (y2 - y1) / (x2 - x1)

    post_idx = np.arange(x2 + 1, n - 6)
    if len(post_idx) < 4:
        return None
    line0_post = y1 + slope * (post_idx - x1)
    breakouts = post_idx[closes[post_idx] > line0_post * 1.005]
    if len(breakouts) == 0:
        return None
    brk_idx = breakouts[0]

    post_swings = [i for i in swing_indices if brk_idx <= i <= n - 6]
    if not post_swings:
        return None

    heights = [highs[i] - (y1 + slope * (i - x1)) for i in post_swings]
    best_idx = int(np.argmax(heights))
    x3 = post_swings[best_idx]
    H_val = heights[best_idx]

    line0_at_x3 = y1 + slope * (x3 - x1)
    width_ratio = (highs[x3] - line0_at_x3) / highs[x3]
    if H_val <= 0 or width_ratio < 0.02 or width_ratio > 0.45:
        return None

    x_now = n - 1
    line0_now = y1 + slope * (x_now - x1)
    line0_prev = y1 + slope * ((x_now - 1) - x1)

    lookback_start = max(x3, n - 12)
    recent_idx = np.arange(lookback_start, n - 1)
    if len(recent_idx) == 0:
        return None

    best_match = None
    best_score = -999.0

    # 핵심 정수 레벨(0.0, 1.0, 2.0)에서만 진입 검증
    for lv in ENTRY_LEVELS:
        lv_price = line0_now + lv * H_val
        lv_price_prev = line0_prev + lv * H_val
        if lv_price <= 0:
            continue

        dist_pct = (curr_price - lv_price) / lv_price * 100.0
        if not (ENTRY_MIN_PCT <= dist_pct <= ENTRY_MAX_PCT):
            continue
