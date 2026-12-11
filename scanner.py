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
# [사용자 설정 파라미터] 지지 구간 반등 전용 (1H / 4H / 1D 선형)
# ==========================================
MAX_COINS = 80          # 업비트 거래대금 상위 80개 (1~30위: TOP 30 / 31~80위: 기타)

TIMEFRAMES = {
    "1h": {"limit": 300, "swing": 5, "min_gap": 18, "max_drop": 0.35, "use_log": False},
    "4h": {"limit": 300, "swing": 4, "min_gap": 15, "max_drop": 0.50, "use_log": False},
    "1d": {"limit": 250, "swing": 4, "min_gap": 14, "max_drop": 0.60, "use_log": False},
}

VOL_MULT = 1.0          # 2번 고점 거래량 배수 (평균 대비)
ALLOW_WICK_PCT = 1.5    # 0선 꼬리 침범 허용치 (%)
MAX_SPIKE_WICK = 0.08   # 몸통 대비 위꼬리 8% 초과 1일 펌핑 캔들 제외

SUPPORT_MIN_PCT = -0.8  # 지지선 아래 꼬리 이탈 허용치 (-0.8%)
SUPPORT_MAX_PCT = 1.5   # 지지선 위 반등 포착 범위 (+1.5%)
MIN_UPSIDE_PCT = 1.5    # 1차 목표가(다음 채널선)까지 최소 기대 수익률 (%)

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

        body_top = np.maximum(opens, closes)
        wick_ratio = (highs - body_top) / np.where(body_top > 0, body_top, 1.0)

        rolling_max = df["high"].rolling(window=swing_order * 2 + 1, center=True).max()
        swing_indices = df.index[df["high"] == rolling_max].tolist()

        # 1. 1번 고점 탐색
        early_swings = [
            i for i in swing_indices
            if swing_order <= i <= int(n * 0.55) and wick_ratio[i] <= MAX_SPIKE_WICK
        ]
        if not early_swings:
            return None
        x1 = max(early_swings, key=lambda i: highs[i])
        y1 = highs[x1]
        vy1 = f_val(y1)

        # 2. 2번 고점 탐색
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

        # 4. 3번 고점 탐색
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

        # 5. 지지 구간 전용 판별 (위에서 내려온 눌림목 + 다음 저항선 목표가 계산)
        x_now = n - 1
        curr_price = closes[x_now]
        v_line0_now = vy1 + v_slope * (x_now - x1)

        lookback_start = max(x3, n - 12)
        recent_idx = np.arange(lookback_start, n - 1)
        if len(recent_idx) == 0:
            return None

        best_match = None
        best_abs_dist = 999.0

        for lv in LEVELS:
            lv_price = f_inv(v_line0_now + lv * H_val)
            if lv_price <= 0:
                continue

            dist_pct = (curr_price - lv_price) / lv_price * 100.0
            if not (SUPPORT_MIN_PCT <= dist_pct <= SUPPORT_MAX_PCT):
                continue

            # 최근 11봉 이내에 이 지지선 위(+0.5% 이상)에서 종가가 안착했던 이력이 있는지 확인
            recent_line = f_inv((vy1 + v_slope * (recent_idx - x1)) + lv * H_val)
            came_from_above = np.any(closes[recent_idx] > recent_line * 1.005)
            if not came_from_above:
                continue

            # 1차 목표가(바로 위 +0.5 레벨) 및 기대 수익률 계산
            target_lv = lv + 0.5
            target_price = f_inv(v_line0_now + target_lv * H_val)
            upside_pct = (target_price - curr_price) / curr_price * 100.0
            if upside_pct < MIN_UPSIDE_PCT:
                continue

            if abs(dist_pct) < best_abs_dist:
                best_abs_dist = abs(dist_pct)
                best_match = (lv, lv_price, dist_pct, target_lv, target_price, upside_pct)

        if best_match is not None:
            lv, lv_price, dist_pct, target_lv, target_price, upside_pct = best_match
            status_txt = "꼬리이탈 회복" if dist_pct < 0 else "지지 안착"
            return {
                "symbol": symbol,
                "tf": tf,
                "use_log": use_log,
                "rank": coin["rank"],
                "is_top30": coin["is_top30"],
                "vol_eok": coin["vol_eok"],
                "curr_price": curr_price,
                "best_lv": lv,
                "best_price": lv_price,
                "best_dist": round(dist_pct, 2),
                "target_lv": target_lv,
                "target_price": target_price,
                "upside_pct": round(upside_pct, 1),
                "status": status_txt,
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

    is_up = closes >= opens
    candle_colors = np.where(is_up, "#26a69a", "#ef5350")
    body_low = np.minimum(opens, closes)
    body_high = np.maximum(opens, closes)
    body_high = np.where(body_high <= body_low, body_low * 1.0005, body_high)

    ax.vlines(x_arr, lows, highs, color=candle_colors, linewidth=0.8, zorder=2)
    ax.vlines(x_arr, body_low, body_high, color=candle_colors, linewidth=2.6, zorder=3)

    ax.scatter(
        [x1, x2, x3],
        [highs[x1], highs[x2], highs[x3]],
        color=["#d50000", "#ff6d00", "#2962ff"],
        edgecolors="white",
        linewidth=0.8,
        s=75,
        zorder=6,
        label="Peaks (1:Red, 2:Orange, 3:Blue)"
    )

    plot_levels = list(LEVELS)
    if res["target_lv"] not in plot_levels:
        plot_levels.append(res["target_lv"])

    for lv in plot_levels:
        line_y = f_inv((vy1 + v_slope * (x_arr - x1)) + lv * H_val)
        if lv == res["best_lv"]:
            style = "-"
            color = "#00c853"
            lw = 2.0
            lbl = f"Support Lv {lv}"
        elif lv == res["target_lv"]:
            style = "--"
            color = "#aa00ff"
            lw = 1.6
            lbl = f"Target Lv {lv}"
        elif lv == 0:
            style = "-"
            color = "#d50000"
            lw = 1.1
            lbl = "Lv 0.0"
        elif lv % 1 != 0:
            style = "--"
            color = "#0091ea"
            lw = 1.0
            lbl = f"Lv {lv}"
        else:
            style = "-"
            color = "#f9a825"
            lw = 1.1
            lbl = f"Lv {lv}"

        ax.plot(
            x_arr[x1:],
            line_y[x1:],
            linestyle=style,
            color=color,
            linewidth=lw,
            alpha=0.85,
            label=lbl
        )

    tag = f"TOP {res['rank']}" if res["is_top30"] else f"Rank {res['rank']}"
    ax.set_title(
        f"[{tag}] {res['symbol']} ({res['tf']} / LIN) | "
        f"Support Lv {res['best_lv']} ({res['best_dist']}%) -> Target Lv {res['target_lv']} (+{res['upside_pct']}%)"
    )
    ax.set_ylim(lows.min() * 0.96, highs.max() * 1.04)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", ncol=4, fontsize=8)

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return buf

def format_summary_lines(items):
    lines = []
    for r in items:
        tv_url = f"https://www.tradingview.com/chart/?symbol=BINANCE:{r['symbol']}"
        lines.append(
            f"• <a href='{tv_url}'><b>{r['symbol']}</b></a> [{r['tf']}] "
            f"<b>{r['best_lv']}선 지지</b>({r['best_dist']}%) → 목표 {r['target_lv']}선(+{r['upside_pct']}%) "
            f"| #{r['rank']}({r['vol_eok']}억)"
        )
    return "\n".join(lines)

def main():
    if not TOKEN or not CHAT_ID:
        raise RuntimeError(
            f"GitHub Secrets 값이 비어 있습니다. (TOKEN={bool(TOKEN)}, CHAT_ID={bool(CHAT_ID)})"
        )

    t0 = time.time()
    all_coins = get_top_matched_symbols(MAX_COINS)
    tasks = [(coin, tf, cfg) for coin in all_coins for tf, cfg in TIMEFRAMES.items()]

    results = []
    with ThreadPoolExecutor(max_workers=15) as executor:
        for res in executor.map(analyze_task, tasks):
            if res is not None:
                results.append(res)

    elapsed = round(time.time() - t0, 1)

    if not results:
        if EVENT_NAME == "workflow_dispatch":
            send_telegram_text(
                f"✅ <b>지지 구간 전용 스캔 완료 ({elapsed}초 소요)</b>\n"
                f"상위 {len(all_coins)}개 종목(1H/4H/1D 선형) 검사 결과, "
                f"현재 유효한 지지선 반등 구간에 진입한 종목은 0개입니다."
            )
        return

    top30_res = sorted([r for r in results if r["is_top30"]], key=lambda x: abs(x["best_dist"]))
    other_res = sorted([r for r in results if not r["is_top30"]], key=lambda x: abs(x["best_dist"]))

    msg_parts = [f"🟢 <b>피보나치 채널 지지선 반등 스캔 ({elapsed}초)</b>"]
    if top30_res:
        msg_parts.append("\n🔥 <b>[업비트 거래대금 TOP 30]</b>\n" + format_summary_lines(top30_res))
    if other_res:
        msg_parts.append("\n📌 <b>[업비트 31~80위]</b>\n" + format_summary_lines(other_res[:20]))

    send_telegram_text("\n".join(msg_parts))
    time.sleep(0.3)

    chart_targets = top30_res[:MAX_CHARTS_TOP30] + other_res[:MAX_CHARTS_OTHER]
    for r in chart_targets:
        img_buf = make_chart_image(r)
        tv_url = f"https://www.tradingview.com/chart/?symbol=BINANCE:{r['symbol']}"
        badge = f"🔥 TOP 30 (#{r['rank']})" if r["is_top30"] else f"📌 기타 (#{r['rank']})"
        caption = (
            f"{badge} | <b>{r['symbol']}</b> ({r['tf']}봉)\n"
            f"• 지지 구간: <b>{r['best_lv']}선</b> ({r['status']} / 이격 {r['best_dist']}%)\n"
            f"• 현재가: {r['curr_price']:.6g} / 지지선: {r['best_price']:.6g}\n"
            f"• 1차 목표: <b>{r['target_lv']}선</b> ({r['target_price']:.6g} / <b>+{r['upside_pct']}%</b>)\n"
            f"• 업비트 거래대금: {r['vol_eok']}억\n"
            f"👉 <a href='{tv_url}'>트레이딩뷰 차트 열기</a>"
        )
        send_telegram_photo(img_buf, caption)
        time.sleep(0.3)

if __name__ == "__main__":
    main()
