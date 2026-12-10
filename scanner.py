import os
import io
import time
import requests
from requests.adapters import HTTPAdapter
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor

# ==========================================
# [사용자 설정 파라미터] 전 타임프레임 선형(LIN) + 캔들차트 기준
# ==========================================
MAX_COINS = 80          # 업비트 거래대금 상위 80개 (1~30위: TOP 30 / 31~80위: 기타)

TIMEFRAMES = {
    "1h": {"limit": 300, "swing": 5, "min_gap": 18, "max_drop": 0.35, "use_log": False},
    "4h": {"limit": 300, "swing": 4, "min_gap": 15, "max_drop": 0.50, "use_log": False},
    "1d": {"limit": 250, "swing": 4, "min_gap": 14, "max_drop": 0.60, "use_log": False},
}

VOL_MULT = 1.0          # 2번 고점 거래량 배수 (평균 대비)
ALLOW_WICK_PCT = 1.5    # 0선 꼬리 침범 허용치 (%)
MAX_SPIKE_WICK = 0.08   # 몸통 대비 위꼬리가 8% 초과로 튄 1일 펌핑 캔들 제외
THRESHOLD_PCT = 1.5     # 알림 발송 이격도 기준 (±1.5% 이내)
LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

MAX_CHARTS_TOP30 = 5    # TOP 30 중 차트 이미지로 받을 최대 개수
MAX_CHARTS_OTHER = 3    # 31~80위 중 차트 이미지로 받을 최대 개수
# ==========================================

TOKEN = (os.environ.get("TELEGRAM_TOKEN") or "").strip()
CHAT_ID = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
EVENT_NAME = os.environ.get("GITHUB_EVENT_NAME", "")

session = requests.Session()
adapter = HTTPAdapter(pool_connections=20, pool_maxsize=20)
session.mount("https://", adapter)

def send_telegram_text(text):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    data = {
        "chat_id": CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }
    resp = session.post(url, data=data, timeout=10)
    resp.raise_for_status()

def send_telegram_photo(img_buf, caption):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    files = {"photo": ("chart.png", img_buf, "image/png")}
    data = {"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"}
    resp = session.post(url, files=files, data=data, timeout=15)
    resp.raise_for_status()

def get_top_matched_symbols(max_coins=80):
    upbit_res = session.get("https://api.upbit.com/v1/market/all", timeout=(3, 5)).json()
    krw_markets = [m["market"] for m in upbit_res if m["market"].startswith("KRW-")]

    tickers = []
    for i in range(0, len(krw_markets), 100):
        chunk = ",".join(krw_markets[i:i+100])
        res = session.get("https://api.upbit.com/v1/ticker", params={"markets": chunk}, timeout=(3, 5)).json()
        tickers.extend(res)

    tickers.sort(key=lambda x: x.get("acc_trade_price_24h", 0), reverse=True)

    bn_res = session.get("https://data-api.binance.vision/api/v3/exchangeInfo", timeout=(3, 5)).json()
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
            vol_eok = round(t["acc_trade_price_24h"] / 1e8, 1)
            matched.append({
                "symbol": f"{base}USDT",
                "rank": rank,
                "is_top30": rank <= 30,
                "vol_eok": vol_eok
            })
            if len(matched) >= max_coins:
                break
    return matched

def fetch_klines(symbol, interval, limit):
    url = "https://data-api.binance.vision/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    res = session.get(url, params=params, timeout=(3, 5))
    if res.status_code != 200:
        return None
    data = res.json()
    if len(data) < 80:
        return None

    df = pd.DataFrame(data, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"
    ])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["vol_ma20"] = df["volume"].rolling(20).mean()
    return df

def analyze_task(task):
    coin, tf, cfg = task
    symbol = coin["symbol"]
    use_log = cfg["use_log"]
    swing_order = cfg["swing"]
    min_gap = cfg["min_gap"]
    max_drop = cfg["max_drop"]

    f_val = (lambda p: np.log(p)) if use_log else (lambda p: p)
    f_inv = (lambda v: np.exp(v)) if use_log else (lambda v: v)

    try:
        df = fetch_klines(symbol, tf, cfg["limit"])
        if df is None:
            return None

        opens = df["open"].values
        highs = df["high"].values
        closes = df["close"].values
        vols = df["volume"].values
        vol_ma = df["vol_ma20"].values
        n = len(df)

        # 몸통 상단 대비 위꼬리 비율 계산 (1일짜리 비정상 펌핑 꼬리 걸러내기용)
        body_top = np.maximum(opens, closes)
        wick_ratio = (highs - body_top) / np.where(body_top > 0, body_top, 1.0)

        rolling_max = df["high"].rolling(window=swing_order * 2 + 1, center=True).max()
        swing_indices = df.index[df["high"] == rolling_max].tolist()

        # 1. 1번 고점: 차트 앞 55% 구간 내 최고점 (단일 펌핑 스파이크 제외)
        early_swings = [
            i for i in swing_indices
            if swing_order <= i <= int(n * 0.55) and wick_ratio[i] <= MAX_SPIKE_WICK
        ]
        if not early_swings:
            return None
        x1 = max(early_swings, key=lambda i: highs[i])
        y1 = highs[x1]
        vy1 = f_val(y1)

        # 2. 2번 고점: 완만한 하락 기울기 + 거래량 동반 + 0선 침범 허용치 이내
        candidates_x2 = []
        for i in swing_indices:
            if i < x1 + min_gap or i > n - 12:
                continue
            if highs[i] >= y1 or wick_ratio[i] > MAX_SPIKE_WICK:
                continue

            drop_per_bar = ((y1 - highs[i]) / y1) / (i - x1) * 100.0
            if drop_per_bar > max_drop:
                continue

            local_vol = np.max(vols[max(0, i-2):min(n, i+3)])
            if not np.isnan(vol_ma[i]) and local_vol < vol_ma[i] * VOL_MULT:
                continue

            v_slope = (f_val(highs[i]) - vy1) / (i - x1)
            mid_idx = np.arange(x1 + 1, i)
            line_vals = f_inv(vy1 + v_slope * (mid_idx - x1))
            if np.all(highs[mid_idx] <= line_vals * (1.0 + ALLOW_WICK_PCT / 100.0)):
                candidates_x2.append(i)

        if not candidates_x2:
            return None

        x2 = max(candidates_x2, key=lambda i: highs[i])
        y2 = highs[x2]
        vy2 = f_val(y2)
        v_slope = (vy2 - vy1) / (x2 - x1)

        # 3. 0선 돌파 확인
        post_idx = np.arange(x2 + 1, n - 6)
        if len(post_idx) < 4:
            return None
        line0_post = f_inv(vy1 + v_slope * (post_idx - x1))
        breakouts = post_idx[closes[post_idx] > line0_post * 1.005]
        if len(breakouts) == 0:
            return None
        brk_idx = breakouts[0]

        # 4. 3번 고점: 완성된 스윙 고점 중에서 선택
        post_swings = [i for i in swing_indices if brk_idx <= i <= n - 6]
        if not post_swings:
            return None

        v_heights = [f_val(highs[i]) - (vy1 + v_slope * (i - x1)) for i in post_swings]
        best_idx = int(np.argmax(v_heights))
        x3 = post_swings[best_idx]
        H_val = v_heights[best_idx]

        line0_at_x3 = f_inv(vy1 + v_slope * (x3 - x1))
        width_ratio = (highs[x3] - line0_at_x3) / highs[x3]
        if H_val <= 0 or width_ratio < 0.02 or width_ratio > 0.45:
            return None

        # 5. 현재가 이격도 계산
        x_now = n - 1
        curr_price = closes[x_now]
        v_line0_now = vy1 + v_slope * (x_now - x1)

        best_lv, best_price, best_dist = None, None, 999.0
        for lv in LEVELS:
            lv_price = f_inv(v_line0_now + lv * H_val)
            if lv_price <= 0:
                continue
            dist_pct = (curr_price - lv_price) / lv_price * 100
            if abs(dist_pct) < abs(best_dist):
                best_lv, best_price, best_dist = lv, lv_price, dist_pct

        if abs(best_dist) <= THRESHOLD_PCT:
            return {
                "symbol": symbol,
                "tf": tf,
                "use_log": use_log,
                "rank": coin["rank"],
                "is_top30": coin["is_top30"],
                "vol_eok": coin["vol_eok"],
                "curr_price": curr_price,
                "best_lv": best_lv,
                "best_price": best_price,
                "best_dist": round(best_dist, 2),
                "status": "지지" if best_dist >= 0 else "저항",
                "meta": (df, x1, y1, x2, y2, x3, H_val)
            }
    except Exception:
        return None
    return None

def make_chart_image(res):
    df, x1, y1, x2, y2, x3, H_val = res["meta"]
    use_log = res["use_log"]
    f_val = (lambda p: np.log(p)) if use_log else (lambda p: p)
    f_inv = (lambda v: np.exp(v)) if use_log else (lambda v: v)

    vy1, vy2 = f_val(y1), f_val(y2)
    v_slope = (vy2 - vy1) / (x2 - x1)
    x_arr = np.arange(len(df))

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    fig, ax = plt.subplots(figsize=(11, 5.8))

    # 트레이딩뷰 스타일 캔들차트 (꼬리 + 양봉/음봉 몸통)
    is_up = closes >= opens
    candle_colors = np.where(is_up, "#26a69a", "#ef5350")
    body_low = np.minimum(opens, closes)
    body_high = np.maximum(opens, closes)
    body_high = np.where(body_high <= body_low, body_low * 1.0005, body_high)

    ax.vlines(x_arr, lows, highs, color=candle_colors, linewidth=0.8, zorder=2)
    ax.vlines(x_arr, body_low, body_high, color=candle_colors, linewidth=2.6, zorder=3)

    # 1·2·3번 고점 꼬리 끝에 정확히 점 찍기
    ax.scatter([x1, x2, x3], [highs[x1], highs[x2], highs[x3]],
               color=["#d50000", "#ff6d00", "#2962ff"], edgecolors="white", linewidth=0.8,
               s=75, zorder=6, label="Peaks (1:Red, 2:Orange, 3:Blue)")

    for lv in LEVELS:
        line_y = f_inv((vy1 + v_slope * (x_arr - x1)) + lv * H_val)
        style = "--" if lv % 1 != 0
