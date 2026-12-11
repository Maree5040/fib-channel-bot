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
# [사용자 설정 파라미터] 30배율 실전 주문표 & 분할 익절 구조
# ==========================================
MAX_COINS = 80              # 업비트 거래대금 상위 80개 (1~30위: TOP 30 / 31~80위: 기타)

TIMEFRAMES = {
    "1h": {"limit": 300, "swing": 5, "min_gap": 18, "max_drop": 0.35, "use_log": False},
    "4h": {"limit": 300, "swing": 4, "min_gap": 15, "max_drop": 0.50, "use_log": False},
    "1d": {"limit": 250, "swing": 4, "min_gap": 14, "max_drop": 0.60, "use_log": False},
}

VOL_MULT = 1.0              # 2번 고점 거래량 배수 (평균 대비)
ALLOW_WICK_PCT = 1.5        # 0선 꼬리 침범 허용치 (%)
MAX_SPIKE_WICK = 0.08       # 몸통 대비 위꼬리 8% 초과 1일 펌핑 캔들 제외

# [30배율 포지션 & 리스크 관리 설정]
LEVERAGE = 30               # 기준 레버리지 (30배)
MAX_SL_PCT = 2.0            # 허용 최대 손절폭 (-2.0%)
MIN_SL_PCT = 0.4            # 최소 손절 여유폭 (-0.4% 미만 노이즈 손절 방지)
TP1_PCT = 1.5               # 1차 익절(50%) 및 본절 스탑 이동 트리거 (+1.5% -> 30배 +45%)

ENTRY_MIN_PCT = -0.5        # 지지선 아래 꼬리 허용치 (-0.5%)
ENTRY_MAX_PCT = 0.5         # 지지선 위 최대 진입 허용치 (+0.5%)
MIN_UPSIDE_PCT = 3.0        # TP2(+0.5선)까지 최소 기대 수익률 (+3.0%)
MAX_RSI = 62.0              # 추격 매수 방지용 최대 RSI 상한

LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
KEY_LEVELS = {0.0, 1.0, 2.0}
MAX_CHARTS_TOP30 = 5        # TOP 30 중 차트 이미지로 받을 최대 개수
MAX_CHARTS_OTHER = 3        # 31~80위 중 차트 이미지로 받을 최대 개수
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


def fetch_klines(symbol, interval, limit):
    url = "https://data-api.binance.vision/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    res = session.get(url, params=params, timeout=(3, 5))
    if res.status_code != 200:
        return None
    data = res.json()
    if len(data) < 40:
        return None

    df = pd.DataFrame(data, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"
    ])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)

    df["vol_ma20"] = df["volume"].rolling(20).mean()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi14"] = (100 - (100 / (1 + rs))).fillna(50.0)
    return df


def check_btc_regime():
    df_1h = fetch_klines("BTCUSDT", "1h", 50)
    df_4h = fetch_klines("BTCUSDT", "4h", 50)
    if df_1h is None or df_4h is None:
        return True, "BTC 상태 확인 불가 (정상 스캔 진행)"

    c1_now, c1_prev = df_1h["close"].iloc[-1], df_1h["close"].iloc[-2]
    o1_now = df_1h["open"].iloc[-1]
    ema1 = df_1h["ema20"].iloc[-1]
    chg_1h = (c1_now - o1_now) / o1_now * 100.0
    chg_2h = (c1_now - df_1h["close"].iloc[-3]) / df_1h["close"].iloc[-3] * 100.0

    c4_now = df_4h["close"].iloc[-1]
    o4_now = df_4h["open"].iloc[-1]
    chg_4h = (c4_now - o4_now) / o4_now * 100.0

    if chg_1h <= -1.5 or chg_2h <= -2.2 or chg_4h <= -2.5:
        msg = f"🚨 BTC 급락 감지 (1H {chg_1h:+.2f}% / 4H {chg_4h:+.2f}%) → 알트 30배 롱 차단"
        return False, msg

    if c1_now < ema1 * 0.985 and c1_now < c1_prev:
        msg = f"🚨 BTC 단기 추세 이탈 (1H EMA20 하회 {chg_1h:+.2f}%) → 알트 30배 롱 차단"
        return False, msg

    status = "🟢 양호" if c1_now >= ema1 else "🟡 횡보/주의"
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


def check_reversal_candle(df, lv_price_now, lv_price_prev):
    o_now = df["open"].iloc[-1]
    h_now = df["high"].iloc[-1]
    l_now = df["low"].iloc[-1]
    c_now = df["close"].iloc[-1]
    v_now = df["volume"].iloc[-1]
    v_ma = df["vol_ma20"].iloc[-1]

    l_prev = df["low"].iloc[-2]
    c_prev = df["close"].iloc[-2]

    touched_now = l_now <= lv_price_now * 1.003
    touched_prev = l_prev <= lv_price_prev * 1.003
    if not (touched_now or touched_prev):
        return False, ""

    is_bullish = c_now > o_now
    if not is_bullish and not np.isnan(v_ma) and v_now > v_ma * 1.3:
        return False, ""

    candle_range = h_now - l_now
    body_low = min(o_now, c_now)
    lower_wick = body_low - l_now
    lower_wick_ratio = (lower_wick / candle_range) if candle_range > 0 else 0.0
    close_pos = ((c_now - l_now) / candle_range) if candle_range > 0 else 0.5

    is_hammer_defense = (
        (lower_wick_ratio >= 0.45)
        and (close_pos >= 0.55)
        and (c_now >= c_prev * 0.997)
    )

    if not (is_bullish or is_hammer_defense):
        return False, ""

    vol_note = "거래량고갈" if (not np.isnan(v_ma) and v_now <= v_ma * 0.85) else "반등확인"
    candle_note = "양봉전환" if is_bullish else "아래꼬리방어"
    return True, f"{candle_note}·{vol_note}"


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
        if df is None or len(df) < 80:
            return None

        opens = df["open"].values
        highs = df["high"].values
        lows = df["low"].values
        closes = df["close"].values
        vols = df["volume"].values
        vol_ma = df["vol_ma20"].values
        n = len(df)

        curr_rsi = float(df["rsi14"].iloc[-1])
        if curr_rsi > MAX_RSI:
            return None

        body_top = np.maximum(opens, closes)
        wick_ratio = (highs - body_top) / np.where(body_top > 0, body_top, 1.0)

        rolling_max = df["high"].rolling(window=swing_order * 2 + 1, center=True).max()
        swing_indices = df.index[df["high"] == rolling_max].tolist()

        early_swings = [
            i for i in swing_indices
            if swing_order <= i <= int(n * 0.55) and wick_ratio[i] <= MAX_SPIKE_WICK
        ]
        if not early_swings:
            return None
        x1 = max(early_swings, key=lambda i: highs[i])
        y1 = highs[x1]
        vy1 = f_val(y1)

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

        post_idx = np.arange(x2 + 1, n - 6)
        if len(post_idx) < 4:
            return None
        line0_post = f_inv(vy1 + v_slope * (post_idx - x1))
        breakouts = post_idx[closes[post_idx] > line0_post * 1.005]
        if len(breakouts) == 0:
            return None
        brk_idx = breakouts[0]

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

        # 5. 30배율 즉시 진입 가능한 구조적 손절폭 & 분할 익절 타점 검증
        x_now = n - 1
        curr_price = closes[x_now]

        # 최근 2봉 저점 바로 아래(-0.3%)를 구조적 손절가로 설정
        recent_low = float(min(lows[-1], lows[-2]))
        struct_sl = recent_low * 0.997
        sl_dist_pct = (curr_price - struct_sl) / curr_price * 100.0

        # 지금 시장가로 들어가도 저점 아래 손절이 -2.0% 이내에 들어가는지 확인
        if not (MIN_SL_PCT <= sl_dist_pct <= MAX_SL_PCT):
            return None

        v_line0_now = vy1 + v_slope * (x_now - x1)
        v_line0_prev = vy1 + v_slope * ((x_now - 1) - x1)

        lookback_start = max(x3, n - 12)
        recent_idx = np.arange(lookback_start, n - 1)
        if len(recent_idx) == 0:
            return None

        best_match = None
        best_score = -999.0

        for lv in LEVELS:
            lv_price = f_inv(v_line0_now + lv * H_val)
            lv_price_prev = f_inv(v_line0_prev + lv * H_val)
            if lv_price <= 0:
                continue

            dist_pct = (curr_price - lv_price) / lv_price * 100.0
            if not (ENTRY_MIN_PCT <= dist_pct <= ENTRY_MAX_PCT):
                continue

            # 위에서 내려온 눌림목 이력 확인
            recent_line = f_inv((vy1 + v_slope * (recent_idx - x1)) + lv * H_val)
            if not np.any(closes[recent_idx] > recent_line * 1.005):
                continue

            # 반등 확인 캔들 트리거 검증
            ok_candle, trigger_note = check_reversal_candle(df, lv_price, lv_price_prev)
            if not ok_candle:
                continue

            # TP1(본절 트리거), TP2(+0.5선), TP3(+1.0선) 계산
            tp1_price = curr_price * (1.0 + TP1_PCT / 100.0)
            tp2_lv = lv + 0.5
            tp3_lv = lv + 1.0
            tp2_price = f_inv(v_line0_now + tp2_lv * H_val)
            tp3_price = f_inv(v_line0_now + tp3_lv * H_val)

            upside2_pct = (tp2_price - curr_price) / curr_price * 100.0
            upside3_pct = (tp3_price - curr_price) / curr_price * 100.0
            if upside2_pct < MIN_UPSIDE_PCT:
                continue

            rr_ratio = upside2_pct / sl_dist_pct
            score = rr_ratio - abs(dist_pct) + (0.5 if lv in KEY_LEVELS else 0.0)
            if curr_rsi <= 42.0:
                score += 0.5

            if score > best_score:
                best_score = score
                best_match = (
                    lv, lv_price, dist_pct, tp1_price,
                    tp2_lv, tp2_price, upside2_pct,
                    tp3_lv, tp3_price, upside3_pct,
                    rr_ratio, trigger_note
                )

        if best_match is not None:
            (
                lv, lv_price, dist_pct, tp1_price,
                tp2_lv, tp2_price, upside2_pct,
                tp3_lv, tp3_price, upside3_pct,
                rr_ratio, trigger_note
            ) = best_match

            return {
                "symbol": symbol,
                "tf": tf,
                "use_log": use_log,
                "rank": coin["rank"],
                "is_top30": coin["is_top30"],
                "vol_eok": coin["vol_eok"],
                "curr_price": curr_price,
                "stop_price": struct_sl,
                "sl_dist_pct": round(sl_dist_pct, 2),
                "sl_roe": int(round(sl_dist_pct * LEVERAGE)),
                "best_lv": lv,
                "is_key_lv": lv in KEY_LEVELS,
                "best_price": lv_price,
                "best_dist": round(dist_pct, 2),
                "tp1_price": tp1_price,
                "tp1_roe": int(round(TP1_PCT * LEVERAGE)),
                "tp2_lv": tp2_lv,
                "tp2_price": tp2_price,
                "upside2_pct": round(upside2_pct, 1),
                "tp2_roe": int(round(upside2_pct * LEVERAGE)),
                "tp3_lv": tp3_lv,
                "tp3_price": tp3_price,
                "upside3_pct": round(upside3_pct, 1),
                "tp3_roe": int(round(upside3_pct * LEVERAGE)),
                "rr_ratio": round(rr_ratio, 1),
                "rsi": round(curr_rsi, 1),
                "trigger": trigger_note,
                "mtf_count": 1,
                "score": best_score,
                "meta": (df, x1, y1, x2, y2, x3, H_val)
            }
    except Exception:
        return None
    return None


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

    plot_levels = list(LEVELS)
    for extra_lv in (res["tp2_lv"], res["tp3_lv"]):
        if extra_lv not in plot_levels:
            plot_levels.append(extra_lv)

    for lv in plot_levels:
        line_y = f_inv((vy1 + v_slope * (x_arr - x1)) + lv * H_val)
        if lv == res["best_lv"]:
            style, color, lw, lbl = "-", "#00c853", 2.0, f"Support Lv {lv}"
        elif lv == res["tp2_lv"]:
            style, color, lw, lbl = "--", "#aa00ff", 1.6, f"TP2 Lv {lv}"
        elif lv == res["tp3_lv"]:
            style, color, lw, lbl = "--", "#ff4081", 1.4, f"TP3 Lv {lv}"
        elif lv == 0:
            style, color, lw, lbl = "-", "#d50000", 1.1, "Lv 0.0"
        elif lv % 1 != 0:
            style, color, lw, lbl = "--", "#0091ea", 1.0, f"Lv {lv}"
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

    # 구조적 손절선(빨강 점선) & TP1 본절 트리거선(하늘색 점선) 우측 표시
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
        label=f"TP1 +{TP1_PCT}% (BE)"
    )

    tag = f"TOP {res['rank']}" if res["is_top30"] else f"Rank {res['rank']}"
    mtf_txt = " [MTF]" if res["mtf_count"] >= 2 else ""
    ax.set_title(
        f"[{tag}]{mtf_txt} {res['symbol']} ({res['tf']}) | "
        f"SL -{res['sl_dist_pct']}% | TP1 +{TP1_PCT}% -> TP2 +{res['upside2_pct']}% (R:R 1:{res['rr_ratio']})"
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
        badges = []
        if r["mtf_count"] >= 2:
            badges.append("🔥MTF겹침")
        if r["is_key_lv"]:
            badges.append("⭐핵심선")
        badge_str = f" [{'·'.join(badges)}]" if badges else ""
        lines.append(
            f"• <a href='{tv_url}'><b>{r['symbol']}</b></a> [{r['tf']}]{badge_str} "
            f"SL -{r['sl_dist_pct']}% / TP2 +{r['upside2_pct']}% (R:R 1:{r['rr_ratio']}) "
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
            send_telegram_text(f"⚠️ <b>{LEVERAGE}배율 지지 반등 스캔 보류</b>\n{btc_msg}")
        return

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
                f"✅ <b>{LEVERAGE}배율 실전 타점 스캔 완료 ({elapsed}초 소요)</b>\n"
                f"• 시장 상태: {btc_msg}\n"
                f"• 결과: 저점 손절 -2.0% 이내 + 반등캔들 + 손익비 조건을 모두 통과한 종목이 0개입니다."
            )
        return

    sym_counts = {}
    for r in results:
        sym_counts[r["symbol"]] = sym_counts.get(r["symbol"], 0) + 1
    for r in results:
        r["mtf_count"] = sym_counts[r["symbol"]]
        if r["mtf_count"] >= 2:
            r["score"] += 1.5

    top30_res = sorted([r for r in results if r["is_top30"]], key=lambda x: x["score"], reverse=True)
    other_res = sorted([r for r in results if not r["is_top30"]], key=lambda x: x["score"], reverse=True)

    msg_parts = [
        f"🎯 <b>{LEVERAGE}배율 실전 주문표 스캔 ({elapsed}초)</b>",
        f"• 시장 필터: {btc_msg}"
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
        mtf_tag = " | 🔥 <b>멀티타임프레임 겹침</b>" if r["mtf_count"] >= 2 else ""
        caption = (
            f"{badge} | <b>{r['symbol']}</b> ({r['tf']}봉){mtf_tag}\n"
            f"• 시그널: <b>{r['best_lv']}선 지지</b> (이격 {r['best_dist']}% / {r['trigger']} / RSI {r['rsi']})\n"
            f"• <b>진입가: {r['curr_price']:.6g}</b> (지지선 {r['best_price']:.6g})\n"
            f"• <b>손절(SL): {r['stop_price']:.6g}</b> (-{r['sl_dist_pct']}% / {LEVERAGE}배 <b>-{r['sl_roe']}%</b>)\n"
            f"• <b>TP1(50%익절+본절): {r['tp1_price']:.6g}</b> (+{TP1_PCT}% / {LEVERAGE}배 <b>+{r['tp1_roe']}%</b>)\n"
            f"• <b>TP2(30%익절·{r['tp2_lv']}선): {r['tp2_price']:.6g}</b> (+{r['upside2_pct']}% / {LEVERAGE}배 <b>+{r['tp2_roe']}%</b>)\n"
            f"• <b>TP3(20%익절·{r['tp3_lv']}선): {r['tp3_price']:.6g}</b> (+{r['upside3_pct']}% / {LEVERAGE}배 <b>+{r['tp3_roe']}%</b>)\n"
            f"👉 <a href='{tv_url}'>트레이딩뷰 차트 열기</a>"
        )
        send_telegram_photo(img_buf, caption)
        time.sleep(0.3)


if __name__ == "__main__":
    main()
