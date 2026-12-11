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
from matplotlib.ticker import FuncFormatter
from concurrent.futures import ThreadPoolExecutor

# ==========================================
# [실전 봇 v5 설정] 백테스트 +32.76% 검증 로직 이식판
# ==========================================
MAX_COINS = 80                  # 업비트 거래대금 상위 80개
LEVERAGE = 30                   # 기준 레버리지 (30배)
ROUND_TRIP_FEE_PCT = 0.08       # 왕복 수수료 (0.08% -> 30배 ROE -2.4%)

# [자금 관리] 건당 손절 시 총시드의 3.0% 손실 고정 (증거금 상한 18%)
RISK_PER_TRADE_PCT = 3.0        # 1회 최대 손실 허용치 (총시드 대비 3.0%)
MAX_MARGIN_ALLOC_PCT = 18.0     # 1회 최대 증거금 투입 상한 (총시드 대비 18.0%)

# 진입은 15m / 1h 핵심선에서만 실행, 4h는 상위 추세 필터로만 활용
ENTRY_TF_CONFIGS = {
    "15m": {"limit": 300, "swing": 5, "min_gap": 20, "max_drop": 0.25, "max_sl": 1.5, "ms": 900_000},
    "1h":  {"limit": 300, "swing": 5, "min_gap": 18, "max_drop": 0.35, "max_sl": 1.8, "ms": 3600_000},
}

VOL_MULT = 1.0
ALLOW_WICK_PCT = 1.5
MAX_SPIKE_WICK = 0.08

MIN_SL_PCT = 0.45               # 최소 손절폭 (-0.45% 미만 노이즈 차단)
TP1_RR_MULT = 1.2               # TP1 = 손절폭의 1.2배 (60% 익절 + 본절 이동)
MIN_TP1_PCT = 1.4               # TP1 최소 상승폭 (+1.4% -> 30배 +42% ROE)
TP2_RR_MULT = 2.0               # TP2 = 손절폭의 2.0배 (25% 추가 익절)
MIN_TP2_PCT = 2.0               # TP2 최소 상승폭 (+2.0% -> 30배 +60% ROE)
TRAIL_PCT = 1.2                 # 잔여 15% 물량 고점 대비 -1.2% 트레일링 스탑

ENTRY_MIN_PCT = -0.40           # 지지선 아래 꼬리 허용 (-0.40%)
ENTRY_MAX_PCT = 0.25            # 지지선 위 진입 허용 (+0.25%)
MAX_RSI = 56.0                  # 눌림목 구간만 허용

# 승률 75% 검증된 핵심 정수 레벨(0.0, 1.0, 2.0) 전용
ENTRY_LEVELS = [0.0, 1.0, 2.0]
ALL_PLOT_LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

MAX_CHARTS_TOP30 = 5
MAX_CHARTS_OTHER = 3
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
    files = {"photo": ("chart_v5.png", img_buf, "image/png")}
    data = {"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"}
    resp = session.post(url, files=files, data=data, timeout=15)
    resp.raise_for_status()


def fetch_klines_closed(symbol, interval, limit):
    url = "https://data-api.binance.vision/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit + 2}
    res = session.get(url, params=params, timeout=(3, 5))
    if res.status_code != 200:
        return None
    data = res.json()
    if len(data) < 85:
        return None

    df = pd.DataFrame(data, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"
    ])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["open_time"] = df["open_time"].astype(np.int64)
    df["close_time"] = df["close_time"].astype(np.int64)

    # 아직 마감되지 않은 진행 중 캔들을 제외하여 백테스트와 동일한 종가 기준 유지
    now_ms = int(time.time() * 1000)
    df = df[df["close_time"] <= now_ms].tail(limit).reset_index(drop=True)
    if len(df) < 85:
        return None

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


def check_btc_regime():
    df1 = fetch_klines_closed("BTCUSDT", "1h", 50)
    df4 = fetch_klines_closed("BTCUSDT", "4h", 50)
    if df1 is None or df4 is None:
        return True, "BTC 상태 확인 불가 (정상 스캔 진행)"

    c1_now = df1["close"].iloc[-1]
    o1_now = df1["open"].iloc[-1]
    ema1 = df1["ema20"].iloc[-1]
    chg_1h = (c1_now - o1_now) / o1_now * 100.0
    chg_2h = (c1_now - df1["close"].iloc[-3]) / df1["close"].iloc[-3] * 100.0

    c4_now = df4["close"].iloc[-1]
    o4_now = df4["open"].iloc[-1]
    ema4 = df4["ema20"].iloc[-1]
    chg_4h = (c4_now - o4_now) / o4_now * 100.0

    if chg_1h <= -1.0 or chg_2h <= -1.5 or chg_4h <= -1.8:
        msg = f"🚨 BTC 급락 감지 (1H {chg_1h:+.2f}% / 4H {chg_4h:+.2f}%) → 알트 30배 롱 차단"
        return False, msg

    if c1_now < ema1 and c4_now < ema4:
        msg = f"🚨 BTC 하락 추세 (1H·4H 모두 EMA20 하회) → 알트 30배 롱 차단"
        return False, msg

    status = "🟢 양호" if (c1_now >= ema1 and c4_now >= ema4) else "🟡 혼조"
    return True, f"{status} (BTC ${c1_now:,.0f} | 1H {chg_1h:+.2f}%, 4H {chg_4h:+.2f}%)"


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


def analyze_symbol(coin):
    symbol = coin["symbol"]
    try:
        df15 = fetch_klines_closed(symbol, "15m", ENTRY_TF_CONFIGS["15m"]["limit"])
        df1 = fetch_klines_closed(symbol, "1h", ENTRY_TF_CONFIGS["1h"]["limit"])
        df4 = fetch_klines_closed(symbol, "4h", 100)
        if df15 is None or df1 is None or df4 is None:
            return []

        bundles = {"15m": df15, "1h": df1, "4h": df4}
        hits = []

        for tf, cfg in ENTRY_TF_CONFIGS.items():
            df = bundles[tf]
            n = len(df)
            curr_rsi = float(df["rsi14"].iloc[-1])
            if curr_rsi > MAX_RSI:
                continue

            o_now = float(df["open"].iloc[-1])
            h_now = float(df["high"].iloc[-1])
            l_now = float(df["low"].iloc[-1])
            c_now = float(df["close"].iloc[-1])
            c_prev = float(df["close"].iloc[-2])
            v_now = float(df["volume"].iloc[-1])
            v_ma_now = float(df["vol_ma20"].iloc[-1])

            min_body = 0.30 if tf == "15m" else 0.40
            body_pct = (c_now - o_now) / o_now * 100.0
            c_range = h_now - l_now
            l_wick_ratio = ((min(o_now, c_now) - l_now) / c_range) if c_range > 0 else 0.0
            c_pos = ((c_now - l_now) / c_range) if c_range > 0 else 0.5

            strong_bull = (body_pct >= min_body) and (c_pos >= 0.60)
            strong_hammer = (l_wick_ratio >= 0.50) and (c_pos >= 0.65) and (c_now >= c_prev * 0.998)
            if not (strong_bull or strong_hammer):
                continue

            if not np.isnan(v_ma_now) and not strong_bull and v_now > v_ma_now * 1.4:
                continue

            recent_low = float(np.min(df["low"].values[-3:]))
            struct_sl = recent_low * 0.9965
            sl_dist_pct = (c_now - struct_sl) / c_now * 100.0
            if not (MIN_SL_PCT <= sl_dist_pct <= cfg["max_sl"]):
                continue

            # 상위 타임프레임 추세 필터
            if tf == "15m":
                if df1["close"].iloc[-1] < df1["ema20"].iloc[-1]:
                    continue
                if df4["close"].iloc[-1] < df4["ema20"].iloc[-1]:
                    continue
            elif tf == "1h":
                c4 = df4["close"].iloc[-1]
                ema20_4 = df4["ema20"].iloc[-1]
                ema50_4 = df4["ema50"].iloc[-1]
                if c4 < ema20_4 * 0.985 and ema20_4 < ema50_4:
                    continue

            highs = df["high"].values
            lows = df["low"].values
            closes = df["close"].values
            vols = df["volume"].values
            vol_ma = df["vol_ma20"].values
            wick_ratio = df["wick_ratio"].values

            swing_order = cfg["swing"]
            min_gap = cfg["min_gap"]
            max_drop = cfg["max_drop"]

            rolling_max = df["high"].rolling(window=swing_order * 2 + 1, center=True).max().values
            swing_indices = np.where(highs == rolling_max)[0].tolist()

            early_swings = [
                i for i in swing_indices
                if swing_order <= i <= int(n * 0.55) and wick_ratio[i] <= MAX_SPIKE_WICK
            ]
            if not early_swings:
                continue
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
                continue

            x2 = max(candidates_x2, key=lambda i: highs[i])
            y2 = highs[x2]
            slope = (y2 - y1) / (x2 - x1)

            post_idx = np.arange(x2 + 1, n - 6)
            if len(post_idx) < 4:
                continue
            line0_post = y1 + slope * (post_idx - x1)
            breakouts = post_idx[closes[post_idx] > line0_post * 1.005]
            if len(breakouts) == 0:
                continue
            brk_idx = breakouts[0]

            post_swings = [i for i in swing_indices if brk_idx <= i <= n - 6]
            if not post_swings:
                continue

            heights = [highs[i] - (y1 + slope * (i - x1)) for i in post_swings]
            best_idx = int(np.argmax(heights))
            x3 = post_swings[best_idx]
            H_val = heights[best_idx]

            line0_at_x3 = y1 + slope * (x3 - x1)
            width_ratio = (highs[x3] - line0_at_x3) / highs[x3]
            if H_val <= 0 or width_ratio < 0.02 or width_ratio > 0.45:
                continue

            x_now = n - 1
            line0_now = y1 + slope * (x_now - x1)
            line0_prev = y1 + slope * ((x_now - 1) - x1)

            lookback_start = max(x3, n - 12)
            recent_idx = np.arange(lookback_start, n - 1)
            if len(recent_idx) == 0:
                continue

            best_match = None
            best_score = -999.0

            for lv in ENTRY_LEVELS:
                lv_price = line0_now + lv * H_val
                lv_price_prev = line0_prev + lv * H_val
                if lv_price <= 0:
                    continue

                dist_pct = (c_now - lv_price) / lv_price * 100.0
                if not (ENTRY_MIN_PCT <= dist_pct <= ENTRY_MAX_PCT):
                    continue

                if not (lows[-1] <= lv_price * 1.0025 or lows[-2] <= lv_price_prev * 1.0025):
                    continue

                recent_line = (y1 + slope * (recent_idx - x1)) + lv * H_val
                if not np.any(closes[recent_idx] > recent_line * 1.004):
                    continue

                tp1_target_pct = max(MIN_TP1_PCT, sl_dist_pct * TP1_RR_MULT)
                tp1_price = c_now * (1.0 + tp1_target_pct / 100.0)

                ch_tp2_price = line0_now + (lv + 0.5) * H_val
                ch_upside_pct = (ch_tp2_price - c_now) / c_now * 100.0
                if ch_upside_pct < MIN_TP2_PCT:
                    continue

                tp2_target_pct = min(ch_upside_pct, max(MIN_TP2_PCT, sl_dist_pct * TP2_RR_MULT))
                tp2_price = c_now * (1.0 + tp2_target_pct / 100.0)

                sl_loss_roe = (sl_dist_pct + ROUND_TRIP_FEE_PCT) * LEVERAGE
                alloc_pct = min(MAX_MARGIN_ALLOC_PCT, (RISK_PER_TRADE_PCT / sl_loss_roe) * 100.0)

                rr_ratio = tp2_target_pct / sl_dist_pct
                tf_bonus = 0.4 if tf == "1h" else 0.15
                score = rr_ratio - abs(dist_pct) * 2.0 + tf_bonus + (0.6 if lv == 0.0 else 0.3)
                if curr_rsi <= 40.0:
                    score += 0.5
                if coin["is_top30"]:
                    score += 0.3

                if score > best_score:
                    best_score = score
                    candle_note = "강한양봉" if strong_bull else "망치형방어"
                    best_match = {
                        "symbol": symbol,
                        "tf": tf,
                        "rank": coin["rank"],
                        "is_top30": coin["is_top30"],
                        "vol_eok": coin["vol_eok"],
                        "curr_price": c_now,
                        "stop_price": struct_sl,
                        "sl_dist_pct": round(sl_dist_pct, 2),
                        "sl_roe": int(round(sl_dist_pct * LEVERAGE)),
                        "alloc_pct": round(alloc_pct, 1),
                        "best_lv": lv,
                        "best_price": lv_price,
                        "best_dist": round(dist_pct, 2),
                        "tp1_price": tp1_price,
                        "tp1_pct": round(tp1_target_pct, 2),
                        "tp1_roe": int(round(tp1_target_pct * LEVERAGE)),
                        "tp2_price": tp2_price,
                        "tp2_pct": round(tp2_target_pct, 2),
                        "tp2_roe": int(round(tp2_target_pct * LEVERAGE)),
                        "be_price": c_now * 1.0018,
                        "rr_ratio": round(rr_ratio, 1),
                        "rsi": round(curr_rsi, 1),
                        "trigger": candle_note,
                        "score": best_score,
                        "meta": (df, x1, y1, x2, y2, x3, H_val)
                    }

            if best_match is not None:
                hits.append(best_match)

        # 동일 종목에서 15m과 1h가 동시에 포착되면 점수가 높은 쪽 1개만 채택
        if len(hits) > 1:
            hits.sort(key=lambda x: x["score"], reverse=True)
            return [hits[0]]
        return hits
    except Exception:
        return []


def format_vol_axis(x, pos):
    if x >= 1e9:
        return f"{x / 1e9:.1f}B"
    if x >= 1e6:
        return f"{x / 1e6:.1f}M"
    if x >= 1e3:
        return f"{x / 1e3:.0f}K"
    return f"{x:.0f}"


def make_chart_image(res):
    df, x1, y1, x2, y2, x3, H_val = res["meta"]
    slope = (y2 - y1) / (x2 - x1)
    x_arr = np.arange(len(df))

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    vols = df["volume"].values
    vol_ma = df["vol_ma20"].values

    fig, (ax, ax_vol) = plt.subplots(
        2, 1,
        figsize=(11, 6.8),
        gridspec_kw={"height_ratios": [3.5, 1.0], "hspace": 0.08},
        sharex=True
    )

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
        label="Peaks (1:R, 2:O, 3:B)"
    )

    for lv in ALL_PLOT_LEVELS:
        line_y = (y1 + slope * (x_arr - x1)) + lv * H_val
        if lv == res["best_lv"]:
            style, color, lw, lbl = "-", "#00c853", 2.1, f"Support Lv {lv}"
        elif lv == 0:
            style, color, lw, lbl = "-", "#d50000", 1.1, "Lv 0.0"
        elif lv % 1 != 0:
            style, color, lw, lbl = "--", "#0091ea", 0.9, f"Lv {lv}"
        else:
            style, color, lw, lbl = "-", "#f9a825", 1.1, f"Lv {lv}"

        ax.plot(
            x_arr[x1:],
            line_y[x1:],
            linestyle=style,
            color=color,
            linewidth=lw,
            alpha=0.85,
            label=lbl
        )

    guide_start = max(x1, len(df) - 35)
    ax.hlines(
        res["stop_price"],
        guide_start,
        len(df) - 1,
        colors="#ff1744",
        linestyles=":",
        linewidth=1.6,
        label=f"SL -{res['sl_dist_pct']}%"
    )
    ax.hlines(
        res["tp1_price"],
        guide_start,
        len(df) - 1,
        colors="#00bfa5",
        linestyles=":",
        linewidth=1.5,
        label=f"TP1 +{res['tp1_pct']}% (60%)"
    )
    ax.hlines(
        res["tp2_price"],
        guide_start,
        len(df) - 1,
        colors="#aa00ff",
        linestyles=":",
        linewidth=1.5,
        label=f"TP2 +{res['tp2_pct']}% (25%)"
    )

    tag = f"TOP {res['rank']}" if res["is_top30"] else f"Rank {res['rank']}"
    ax.set_title(
        f"[{tag}] {res['symbol']} ({res['tf']}·Lv {res['best_lv']}) | "
        f"Alloc {res['alloc_pct']}% | SL -{res['sl_dist_pct']}% | TP1 +{res['tp1_pct']}% -> TP2 +{res['tp2_pct']}%"
    )
    y_min = min(lows.min(), res["stop_price"]) * 0.96
    y_max = max(highs.max(), res["tp2_price"]) * 1.03
    ax.set_ylim(y_min, y_max)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="upper left", ncol=4, fontsize=8)
    ax.tick_params(labelbottom=False)

    ax_vol.bar(x_arr, vols, color=candle_colors, width=0.68, alpha=0.75, zorder=2)
    ax_vol.plot(x_arr, vol_ma, color="#ff9100", linewidth=1.1, zorder=3, label="Vol MA20")
    ax_vol.yaxis.set_major_formatter(FuncFormatter(format_vol_axis))
    ax_vol.set_ylabel("Volume", fontsize=9)
    ax_vol.set_ylim(0, np.nanmax(vols) * 1.15)
    ax_vol.grid(True, which="both", alpha=0.25)
    ax_vol.legend(loc="upper left", fontsize=8)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def format_summary_lines(items):
    lines = []
    for r in items:
        tv_url = f"https://www.tradingview.com/chart/?symbol=BINANCE:{r['symbol']}"
        lines.append(
            f"• <a href='{tv_url}'><b>{r['symbol']}</b></a> [{r['tf']}·{r['best_lv']}선] "
            f"비중 <b>{r['alloc_pct']}%</b> | SL -{r['sl_dist_pct']}% / TP2 +{r['tp2_pct']}% "
            f"| #{r['rank']}({r['vol_eok']}억)"
        )
    return "\n".join(lines)


def main():
    if not TOKEN or not CHAT_ID:
        raise RuntimeError(
            f"GitHub Secrets 값이 비어 있습니다. (TOKEN={bool(TOKEN)}, CHAT_ID={bool(CHAT_ID)})"
        )

    t0 = time.time()

    btc_ok, btc_msg = check_btc_regime()
    if not btc_ok:
        if EVENT_NAME == "workflow_dispatch":
            send_telegram_text(f"⚠️ <b>v5 실전 스캔 보류</b>\n{btc_msg}")
        return

    all_coins = get_top_matched_symbols(MAX_COINS)

    results = []
    with ThreadPoolExecutor(max_workers=15) as executor:
        for res_list in executor.map(analyze_symbol, all_coins):
            if res_list:
                results.extend(res_list)

    elapsed = round(time.time() - t0, 1)

    if not results:
        if EVENT_NAME == "workflow_dispatch":
            send_telegram_text(
                f"✅ <b>v5 실전 타점 스캔 완료 ({elapsed}초 소요)</b>\n"
                f"• 시장 상태: {btc_msg}\n"
                f"• 결과: 15m/1h 핵심선(0/1/2) 지지 반등 조건을 충족한 종목이 0개입니다."
            )
        return

    top30_res = sorted([r for r in results if r["is_top30"]], key=lambda x: x["score"], reverse=True)
    other_res = sorted([r for r in results if not r["is_top30"]], key=lambda x: x["score"], reverse=True)

    msg_parts = [
        f"🎯 <b>v5 실전 주문표 스캔 ({elapsed}초)</b>",
        f"• 시장 필터: {btc_msg}",
        f"• 포트폴리오 규칙: 최대 동시 3종목 · 2연패 시 24h 휴식"
    ]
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
            f"{badge} | <b>{r['symbol']}</b> ({r['tf']}봉 · <b>{r['best_lv']}선 지지</b>)\n"
            f"• 권장 투입 비중: 총시드의 <b>{r['alloc_pct']}%</b> ({LEVERAGE}배 격리 · 리스크 3% 고정)\n"
            f"• <b>진입가: {r['curr_price']:.6g}</b> ({r['trigger']} / RSI {r['rsi']})\n"
            f"• <b>손절(SL): {r['stop_price']:.6g}</b> (-{r['sl_dist_pct']}% / ROE <b>-{r['sl_roe']}%</b>)\n"
            f"• <b>TP1(60%익절): {r['tp1_price']:.6g}</b> (+{r['tp1_pct']}% / ROE <b>+{r['tp1_roe']}%</b>)\n"
            f"  └ 체결 즉시 손절가를 본절(<b>{r['be_price']:.6g}</b>)로 이동\n"
            f"• <b>TP2(25%익절): {r['tp2_price']:.6g}</b> (+{r['tp2_pct']}% / ROE <b>+{r['tp2_roe']}%</b>)\n"
            f"• <b>잔여 15%:</b> 고점 대비 <b>-{TRAIL_PCT}%</b> 트레일링 스탑\n"
            f"👉 <a href='{tv_url}'>트레이딩뷰 차트 열기</a>"
        )
        send_telegram_photo(img_buf, caption)
        time.sleep(0.3)


if __name__ == "__main__":
    main()
