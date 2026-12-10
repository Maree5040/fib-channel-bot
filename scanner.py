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
# [사용자 설정 파라미터] 전 타임프레임 선형(LIN) 기준
# ==========================================
TIMEFRAMES = {
    "1h": {"limit": 300, "swing": 4, "min_gap": 12, "use_log": False},
    "4h": {"limit": 300, "swing": 4, "min_gap": 12, "use_log": False},
    "1d": {"limit": 250, "swing": 4, "min_gap": 10, "use_log": False},
}

VOL_MULT = 1.0          # 2번 고점 거래량 배수 (평균 대비)
ALLOW_WICK_PCT = 1.5    # 0선 꼬리 침범 허용치 (%)
THRESHOLD_PCT = 1.5     # 알림 발송 이격도 기준 (±1.5% 이내)
LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

MAX_CHARTS_TOP30 = 5    # TOP 30 중 차트 이미지로 받을 최대 개수
MAX_CHARTS_OTHER = 3    # 기타 종목 중 차트 이미지로 받을 최대 개수
# ==========================================

TOKEN = os.environ.get("TELEGRAM_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")
EVENT_NAME = os.environ.get("GITHUB_EVENT_NAME", "")

# 연결 재사용 세션 (속도 20배 향상 핵심)
session = requests.Session()
adapter = HTTPAdapter(pool_connections=15, pool_maxsize=15)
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
    if not resp.ok:
        print(f"[텔레그램 텍스트 전송 오류] {resp.status_code}: {resp.text}", flush=True)

def send_telegram_photo(img_buf, caption):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    files = {"photo": ("chart.png", img_buf, "image/png")}
    data = {"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"}
    resp = session.post(url, files=files, data=data, timeout=15)
    if not resp.ok:
        print(f"[텔레그램 이미지 전송 오류] {resp.status_code}: {resp.text}", flush=True)

def get_all_matched_symbols():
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
    return matched

def fetch_klines(symbol, interval, limit):
    url = "https://data-api.binance.vision/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    res = session.get(url, params=params, timeout=(3, 5))
    if res.status_code != 200:
        return None
    data = res.json()
    if len(data) < 60:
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

    f_val = (lambda p: np.log(p)) if use_log else (lambda p: p)
    f_inv = (lambda v: np.exp(v)) if use_log else (lambda v: v)

    try:
        df = fetch_klines(symbol, tf, cfg["limit"])
        if df is None:
            return None

        highs = df["high"].values
        closes = df["close"].values
        vols = df["volume"].values
        vol_ma = df["vol_ma20"].values
        n = len(df)

        rolling_max = df["high"].rolling(window=swing_order * 2 + 1, center=True).max()
        swing_indices = df.index[df["high"] == rolling_max].tolist()

        early_swings = [i for i in swing_indices if swing_order <= i <= int(n * 0.75)]
        if not early_swings:
            return None
        x1 = max(early_swings, key=lambda i: highs[i])
        y1 = highs[x1]
        vy1 = f_val(y1)

        candidates_x2 = []
        for i in swing_indices:
            if i < x1 + min_gap or i > n - 6:
                continue
            if highs[i] >= y1:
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

        post_idx = np.arange(x2 + 1, n - 1)
        if len(post_idx) < 4:
            return None
        line0_post = f_inv(vy1 + v_slope * (post_idx - x1))
        breakouts = post_idx[closes[post_idx] > line0_post * 1.005]
        if len(breakouts) == 0:
            return None
        brk_idx = breakouts[0]

        post_swings = [i for i in swing_indices if brk_idx <= i <= n - 2]
        target_pool = post_swings if post_swings else list(range(brk_idx, n - 1))
        v_heights = [f_val(highs[i]) - (vy1 + v_slope * (i - x1)) for i in target_pool]
        best_idx = int(np.argmax(v_heights))
        x3 = target_pool[best_idx]
        H_val = v_heights[best_idx]

        line0_at_x3 = f_inv(vy1 + v_slope * (x3 - x1))
        if H_val <= 0 or ((highs[x3] - line0_at_x3) / highs[x3]) < 0.02:
            return None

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

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(x_arr, df["close"], color="#222222", linewidth=1.2, label="Close")
    ax.scatter([x1, x2, x3], [df["high"].iloc[x1], df["high"].iloc[x2], df["high"].iloc[x3]],
               color=["red", "orange", "blue"], s=65, zorder=5, label="Peaks (1:R, 2:O, 3:B)")

    for lv in LEVELS:
        line_y = f_inv((vy1 + v_slope * (x_arr - x1)) + lv * H_val)
        style = "--" if lv % 1 != 0 else "-"
        color = "red" if lv == 0 else ("#0099cc" if lv % 1 != 0 else "#d4a017")
        ax.plot(x_arr[x1:], line_y[x1:], linestyle=style, color=color, alpha=0.8, label=f"Lv {lv}")

    if use_log:
        ax.set_yscale("log")

    tag = f"TOP {res['rank']}" if res["is_top30"] else f"Rank {res['rank']}"
    scale_txt = "LOG" if use_log else "LIN"
    ax.set_title(f"[{tag}] {res['symbol']} ({res['tf']} / {scale_txt}) | Near Lv {res['best_lv']} ({res['best_dist']}%)")
    ax.set_ylim(df["low"].min() * 0.96, df["high"].max() * 1.04)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left", ncol=3, fontsize=8)

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", dpi=120)
    plt.close(fig)
    buf.seek(0)
    return buf

def format_summary_lines(items):
    lines = []
    for r in items:
        tv_url = f"https://www.tradingview.com/chart/?symbol=BINANCE:{r['symbol']}"
        lines.append(
            f"• <a href='{tv_url}'><b>{r['symbol']}</b></a> [{r['tf']}] "
            f"{r['best_lv']}선 ({r['status']} {r['best_dist']}%) | #{r['rank']}({r['vol_eok']}억)"
        )
    return "\n".join(lines)

def main():
    t0 = time.time()
    print("[1/4] 업비트-바이낸스 공통 종목 조회 중...", flush=True)
    all_coins = get_all_matched_symbols()
    tasks = [(coin, tf, cfg) for coin in all_coins for tf, cfg in TIMEFRAMES.items()]
    print(f"[2/4] 총 {len(all_coins)}개 종목 × 3개 봉 ({len(tasks)}개 차트) 고속 스캔 시작...", flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=12) as executor:
        for res in executor.map(analyze_task, tasks):
            if res is not None:
                results.append(res)

    elapsed = round(time.time() - t0, 1)
    print(f"[3/4] 스캔 완료 ({elapsed}초 소요) - 포착된 신호: {len(results)}개", flush=True)

    if not results:
        if EVENT_NAME == "workflow_dispatch":
            send_telegram_text(
                f"✅ <b>수동 스캔 테스트 완료! ({elapsed}초 소요)</b>\n"
                f"업비트 전 종목({len(all_coins)}개 × 1H/4H/1D 선형)을 검사했으나, "
                f"현재 채널 선 ±{THRESHOLD_PCT}% 이내로 근접한 종목은 0개입니다."
            )
        return

    top30_res = sorted([r for r in results if r["is_top30"]], key=lambda x: abs(x["best_dist"]))
    other_res = sorted([r for r in results if not r["is_top30"]], key=lambda x: abs(x["best_dist"]))

    print("[4/4] 텔레그램 알림 전송 중...", flush=True)
    msg_parts = [f"📊 <b>피보나치 채널 리테스트 스캔 ({elapsed}초 완료)</b>"]
    if top30_res:
        msg_parts.append("\n🔥 <b>[업비트 거래대금 TOP 30]</b>\n" + format_summary_lines(top30_res))
    if other_res:
        msg_parts.append("\n📌 <b>[업비트 기타 전체 (31위 이하)]</b>\n" + format_summary_lines(other_res[:20]))

    send_telegram_text("\n".join(msg_parts))
    time.sleep(0.3)

    chart_targets = top30_res[:MAX_CHARTS_TOP30] + other_res[:MAX_CHARTS_OTHER]
    for r in chart_targets:
        img_buf = make_chart_image(r)
        tv_url = f"https://www.tradingview.com/chart/?symbol=BINANCE:{r['symbol']}"
        badge = f"🔥 TOP 30 (#{r['rank']})" if r["is_top30"] else f"📌 기타 (#{r['rank']})"
        caption = (
            f"{badge} | <b>{r['symbol']}</b> ({r['tf']}봉)\n"
            f"• 근접 채널: <b>{r['best_lv']}선</b> ({r['status']} 테스트)\n"
            f"• 현재가: {r['curr_price']:.6g} / 채널가: {r['best_price']:.6g} (<b>{r['best_dist']}%</b>)\n"
            f"• 업비트 거래대금: {r['vol_eok']}억\n"
            f"👉 <a href='{tv_url}'>트레이딩뷰 차트 열기</a>"
        )
        send_telegram_photo(img_buf, caption)
        time.sleep(0.3)

if __name__ == "__main__":
    main()
