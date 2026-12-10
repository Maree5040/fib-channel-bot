import os
import io
import requests
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 서버 환경(화면 없음)용 설정
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor

# ==========================================
# [사용자 설정 파라미터]
# ==========================================
TOP_N = 30            # 업비트 24시간 거래대금 상위 N개
INTERVAL = "1h"       # 타임프레임 ("1h", "4h" 등)
LIMIT = 300           # 캔들 개수
SWING_ORDER = 4       # 스윙 고점 민감도
MIN_GAP = 12          # 1번-2번 고점 최소 간격
VOL_MULT = 1.0        # 2번 고점 거래량 배수
ALLOW_WICK_PCT = 1.5  # 0선 꼬리 침범 허용치 (%)
THRESHOLD_PCT = 1.5   # 알림 발송 이격도 기준 (±1.5% 이내)
LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
# ==========================================

TOKEN = os.environ.get("TELEGRAM_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

def send_telegram_photo(img_buf, caption):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    files = {"photo": ("chart.png", img_buf, "image/png")}
    data = {"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"}
    requests.post(url, files=files, data=data, timeout=15)

def get_top_matched_symbols(top_n=30):
    upbit_res = requests.get("https://api.upbit.com/v1/market/all", timeout=10).json()
    krw_markets = [m["market"] for m in upbit_res if m["market"].startswith("KRW-")]

    tickers = []
    for i in range(0, len(krw_markets), 100):
        chunk = ",".join(krw_markets[i:i+100])
        res = requests.get("https://api.upbit.com/v1/ticker", params={"markets": chunk}, timeout=10).json()
        tickers.extend(res)

    tickers.sort(key=lambda x: x.get("acc_trade_price_24h", 0), reverse=True)

    bn_res = requests.get("https://data-api.binance.vision/api/v3/exchangeInfo", timeout=10).json()
    bn_bases = {
        s["baseAsset"] for s in bn_res["symbols"]
        if s["quoteAsset"] == "USDT" and s["status"] == "TRADING"
    }

    matched = []
    for t in tickers:
        base = t["market"].split("-")[1]
        if base in bn_bases:
            vol_eok = round(t["acc_trade_price_24h"] / 1e8, 1)
            matched.append((f"{base}USDT", vol_eok))
        if len(matched) >= top_n:
            break
    return matched

def fetch_klines(symbol):
    url = "https://data-api.binance.vision/api/v3/klines"
    params = {"symbol": symbol, "interval": INTERVAL, "limit": LIMIT}
    res = requests.get(url, params=params, timeout=10)
    if res.status_code != 200:
        return None
    data = res.json()
    if len(data) < 100:
        return None

    df = pd.DataFrame(data, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"
    ])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["vol_ma20"] = df["volume"].rolling(20).mean()
    return df

def analyze_symbol(item):
    symbol, vol_eok = item
    try:
        df = fetch_klines(symbol)
        if df is None:
            return None

        highs = df["high"].values
        closes = df["close"].values
        vols = df["volume"].values
        vol_ma = df["vol_ma20"].values
        n = len(df)

        rolling_max = df["high"].rolling(window=SWING_ORDER * 2 + 1, center=True).max()
        swing_indices = df.index[df["high"] == rolling_max].tolist()

        early_swings = [i for i in swing_indices if SWING_ORDER <= i <= int(n * 0.75)]
        if not early_swings:
            return None
        x1 = max(early_swings, key=lambda i: highs[i])
        y1 = highs[x1]

        candidates_x2 = []
        for i in swing_indices:
            if i < x1 + MIN_GAP or i > n - 8:
                continue
            if highs[i] >= y1:
                continue
            local_vol = np.max(vols[max(0, i-2):min(n, i+3)])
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

        post_idx = np.arange(x2 + 1, n - 2)
        if len(post_idx) < 5:
            return None
        line0_post = y1 + slope * (post_idx - x1)
        breakouts = post_idx[closes[post_idx] > line0_post * 1.005]
        if len(breakouts) == 0:
            return None
        brk_idx = breakouts[0]

        # 돌파 이후 스윙 고점 중 최대 거리 탐색
        post_swings = [i for i in swing_indices if brk_idx <= i <= n - 2]
        target_pool = post_swings if post_swings else list(range(brk_idx, n - 1))
        heights = [highs[i] - (y1 + slope * (i - x1)) for i in target_pool]
        best_idx = int(np.argmax(heights))
        x3 = target_pool[best_idx]
        H = heights[best_idx]

        if H <= 0 or (H / highs[x3]) < 0.02:
            return None

        x_now = n - 1
        curr_price = closes[x_now]
        line0_now = y1 + slope * (x_now - x1)

        best_lv, best_price, best_dist = None, None, 999.0
        for lv in LEVELS:
            lv_price = line0_now + lv * H
            if lv_price <= 0:
                continue
            dist_pct = (curr_price - lv_price) / lv_price * 100
            if abs(dist_pct) < abs(best_dist):
                best_lv, best_price, best_dist = lv, lv_price, dist_pct

        if abs(best_dist) <= THRESHOLD_PCT:
            return {
                "symbol": symbol,
                "vol_eok": vol_eok,
                "curr_price": curr_price,
                "best_lv": best_lv,
                "best_price": best_price,
                "best_dist": round(best_dist, 2),
                "status": "지지 리테스트(위)" if best_dist >= 0 else "저항 테스트(아래)",
                "meta": (df, x1, y1, x2, y2, x3, H)
            }
    except Exception:
        return None
    return None

def make_chart_image(res):
    df, x1, y1, x2, y2, x3, H = res["meta"]
    slope = (y2 - y1) / (x2 - x1)
    x_arr = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(x_arr, df["close"], color="#222222", linewidth=1.2, label="Close")
    ax.scatter([x1, x2, x3], [df["high"].iloc[x1], df["high"].iloc[x2], df["high"].iloc[x3]],
               color=["red", "orange", "blue"], s=65, zorder=5, label="Peaks (1:R, 2:O, 3:B)")

    for lv in LEVELS:
        line_y = (y1 + slope * (x_arr - x1)) + lv * H
        style = "--" if lv % 1 != 0 else "-"
        color = "red" if lv == 0 else ("#0099cc" if lv % 1 != 0 else "#d4a017")
        ax.plot(x_arr[x1:], line_y[x1:], linestyle=style, color=color, alpha=0.8, label=f"Lv {lv}")

    ax.set_title(f"{res['symbol']} ({INTERVAL}) | Near Lv {res['best_lv']} ({res['best_dist']}%)")
    ax.set_ylim(df["low"].min() * 0.96, df["high"].max() * 1.04)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", ncol=3, fontsize=8)

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return buf

def main():
    top_symbols = get_top_matched_symbols(TOP_N)
    results = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        for res in executor.map(analyze_symbol, top_symbols):
            if res is not None:
                results.append(res)

    results.sort(key=lambda x: abs(x["best_dist"]))

    # 이격도가 가장 가까운 상위 5개 종목만 텔레그램으로 전송 (알림 도배 방지)
    for res in results[:5]:
        img_buf = make_chart_image(res)
        tv_url = f"https://www.tradingview.com/chart/?symbol=BINANCE:{res['symbol']}"
        caption = (
            f"🔔 <b>{res['symbol']}</b> ({INTERVAL}봉)\n"
            f"• 근접 채널: <b>{res['best_lv']}선</b> ({res['status']})\n"
            f"• 현재가: {res['curr_price']:.6g} / 채널가: {res['best_price']:.6g}\n"
            f"• 이격도: <b>{res['best_dist']}%</b>\n"
            f"• 업비트 거래대금: {res['vol_eok']}억\n"
            f"👉 <a href='{tv_url}'>트레이딩뷰 차트 바로 열기</a>"
        )
        send_telegram_photo(img_buf, caption)

if __name__ == "__main__":
    main()
