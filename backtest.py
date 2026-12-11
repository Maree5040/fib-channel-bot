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
# [1년 백테스트 v6 설정] 일봉 대세 필터 + 동시파동 차단 + 손익비 2:1 구조
# ==========================================
START_KST_STR = "2025-12-11 08:00:00"
MAX_COINS = 80
LEVERAGE = 30
ROUND_TRIP_FEE_PCT = 0.08       # 왕복 수수료 (0.08% -> 30배 ROE -2.4%)

# [자금 관리] 1년 장기 운용 기준 건당 리스크 1.5% 고정 (증거금 상한 10%)
RISK_PER_TRADE_PCT = 1.5        # 1회 최대 손실 허용치 (시드 대비 1.5%)
MAX_MARGIN_ALLOC_PCT = 10.0     # 1회 최대 증거금 투입 상한 (시드 대비 10.0%)

# [포트폴리오 & 서킷 브레이커]
MAX_OPEN_POSITIONS = 2          # 최대 동시 보유 2종목
MIN_ENTRY_GAP_MINUTES = 60      # 신규 진입 후 최소 60분간 추가 진입 금지 (동반 손절 방지)
COOLDOWN_HOURS = 12             # 동일 종목 청산 후 12시간 재진입 금지
STREAK_LIMIT = 2                # 24시간 내 2연속 손절 시
PAUSE_HOURS_ON_STREAK = 24      # 24시간 매매 중단

ENTRY_TF_CONFIGS = {
    "15m": {"limit": 300, "swing": 5, "min_gap": 20, "max_drop": 0.25, "max_sl": 1.4, "ms": 900_000},
    "1h":  {"limit": 300, "swing": 5, "min_gap": 18, "max_drop": 0.35, "max_sl": 1.7, "ms": 3600_000},
}
FILTER_4H_MS = 14400_000
FILTER_1D_MS = 86400_000

VOL_MULT = 1.0
ALLOW_WICK_PCT = 1.5
MAX_SPIKE_WICK = 0.08

# [손익비 개선] TP1 40% 선익절 + TP2 35% + 러너 25% 트레일링
MIN_SL_PCT = 0.45               # 최소 손절폭 (-0.45% 미만 노이즈 차단)
TP1_RR_MULT = 1.5               # TP1 = 손절폭의 1.5배 (40% 익절 + 본절 이동)
MIN_TP1_PCT = 1.8               # TP1 최소 상승폭 (+1.8% -> 30배 +54% ROE)
TP2_RR_MULT = 2.8               # TP2 = 손절폭의 2.8배 (35% 추가 익절)
MIN_TP2_PCT = 3.0               # TP2 최소 상승폭 (+3.0% -> 30배 +90% ROE)
TRAIL_PCT = 1.5                 # 잔여 25% 물량 고점 대비 -1.5% 트레일링 스탑

ENTRY_MIN_PCT = -0.35           # 지지선 아래 꼬리 허용 (-0.35%)
ENTRY_MAX_PCT = 0.20            # 지지선 위 진입 허용 (+0.20% 초근접만)
MAX_RSI = 52.0                  # 과열 배제, 확실한 눌림목만 허용

ENTRY_LEVELS = [0.0, 1.0, 2.0]  # 핵심 정수 레벨 전용
# ==========================================

TOKEN = (os.environ.get("TELEGRAM_TOKEN") or "").strip()
CHAT_ID = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
KST = timezone(timedelta(hours=9))

session = requests.Session()
adapter = HTTPAdapter(pool_connections=25, pool_maxsize=25)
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
        time.sleep(0.4)


def send_telegram_photo(img_buf, caption):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    files = {"photo": ("backtest_1y_v6.png", img_buf, "image/png")}
    data = {"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"}
    resp = session.post(url, files=files, data=data, timeout=15)
    resp.raise_for_status()


def fetch_klines_range(symbol, interval, start_ms, end_ms, tf_cfg=None):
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

    if tf_cfg is not None:
        o_arr = df["open"].values
        h_arr = df["high"].values
        l_arr = df["low"].values
        c_arr = df["close"].values
        c_prev = df["close"].shift(1).values
        v_arr = df["volume"].values
        v_ma = df["vol_ma20"].values

        min_body = 0.35 if interval == "15m" else 0.45
        body_pct = (c_arr - o_arr) / np.where(o_arr > 0, o_arr, 1.0) * 100.0
        c_range = h_arr - l_arr
        l_wick_ratio = np.where(c_range > 0, (np.minimum(o_arr, c_arr) - l_arr) / c_range, 0.0)
        c_pos = np.where(c_range > 0, (c_arr - l_arr) / c_range, 0.5)

        strong_bull = (body_pct >= min_body) & (c_pos >= 0.62)
        strong_hammer = (l_wick_ratio >= 0.52) & (c_pos >= 0.68) & (c_arr >= c_prev * 0.998)
        candle_ok = strong_bull | strong_hammer
        vol_ok = np.isnan(v_ma) | strong_bull | (v_arr <= v_ma * 1.35)

        recent_low = df["low"].rolling(3).min().values
        struct_sl = recent_low * 0.9965
        sl_dist_pct = (c_arr - struct_sl) / np.where(c_arr > 0, c_arr, 1.0) * 100.0
        sl_ok = (sl_dist_pct >= MIN_SL_PCT) & (sl_dist_pct <= tf_cfg["max_sl"])

        df["pre_valid"] = (df["rsi14"].values <= MAX_RSI) & candle_ok & vol_ok & sl_ok
    else:
        df["pre_valid"] = False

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
    bundle = {}
    for tf, cfg in ENTRY_TF_CONFIGS.items():
        buf_ms = (cfg["limit"] + 20) * cfg["ms"]
        df = fetch_klines_range(sym, tf, start_ms - buf_ms, end_ms, tf_cfg=cfg)
        if df is None:
            return sym, None
        bundle[tf] = df

    df_4h = fetch_klines_range(sym, "4h", start_ms - 100 * FILTER_4H_MS, end_ms, tf_cfg=None)
    if df_4h is None:
        return sym, None
    bundle["4h"] = df_4h

    if sym == "BTCUSDT":
        df_1d = fetch_klines_range(sym, "1d", start_ms - 60 * FILTER_1D_MS, end_ms, tf_cfg=None)
        if df_1d is not None:
            bundle["1d"] = df_1d

    return sym, bundle


def check_btc_regime_at_time(btc_bundle, eval_ms):
    df1 = btc_bundle.get("1h")
    df4 = btc_bundle.get("4h")
    df1d = btc_bundle.get("1d")
    if df1 is None or df4 is None:
        return True

    # 1. 대세 추세 필터: BTC 일봉이 20일 이동평균선 아래인 하락장에서는 30배 롱 차단
    if df1d is not None:
        idx1d = int(np.searchsorted(df1d["close_time"].values, eval_ms, side="right")) - 1
        if idx1d >= 20:
            c1d = df1d["close"].iloc[idx1d]
            ema20_1d = df1d["ema20"].iloc[idx1d]
            if c1d < ema20_1d:
                return False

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

    if chg_1h <= -1.0 or chg_2h <= -1.5 or chg_4h <= -1.8:
        return False
    if c1_now < ema1 and c4_now < ema4:
        return False
    return True


def evaluate_tf(coin, bundle, tf, eval_ms, end_idx):
    cfg = ENTRY_TF_CONFIGS[tf]
    df = bundle[tf]
    df1 = bundle["1h"]
    df4 = bundle["4h"]

    idx1 = int(np.searchsorted(df1["close_time"].values, eval_ms, side="right")) - 1
    idx4 = int(np.searchsorted(df4["close_time"].values, eval_ms, side="right")) - 1

    if tf == "15m":
        if idx1 < 20 or idx4 < 20:
            return None
        if df1["close"].iloc[idx1] < df1["ema20"].iloc[idx1]:
            return None
        if df4["close"].iloc[idx4] < df4["ema20"].iloc[idx4]:
            return None
    elif tf == "1h":
        if idx4 >= 50:
            c4 = df4["close"].iloc[idx4]
            ema20_4 = df4["ema20"].iloc[idx4]
            ema50_4 = df4["ema50"].iloc[idx4]
            if c4 < ema20_4 * 0.99 and ema20_4 < ema50_4:
                return None

    limit = cfg["limit"]
    start_idx = max(0, end_idx - limit)
    n = end_idx - start_idx
    if n < 85:
        return None

    x_last = end_idx - 1
    curr_rsi = float(df["rsi14"].iloc[x_last])
    c_now = float(df["close"].iloc[x_last])

    highs = df["high"].values[start_idx:end_idx]
    lows = df["low"].values[start_idx:end_idx]
    closes = df["close"].values[start_idx:end_idx]
    vols = df["volume"].values[start_idx:end_idx]
    vol_ma = df["vol_ma20"].values[start_idx:end_idx]
    wick_ratio = df["wick_ratio"].values[start_idx:end_idx]

    recent_low = float(np.min(lows[-3:]))
    struct_sl = recent_low * 0.9965
    sl_dist_pct = (c_now - struct_sl) / c_now * 100.0

    swing_order = cfg["swing"]
    min_gap = cfg["min_gap"]
    max_drop = cfg["max_drop"]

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
        if curr_rsi <= 38.0:
            score += 0.5
        if coin["is_top30"]:
            score += 0.3

        if score > best_score:
            best_score = score
            best_match = (lv, c_now, struct_sl, sl_dist_pct, tp1_price, tp2_price, alloc_pct)

    if best_match is None:
        return None

    lv, entry_p, sl_p, sl_pct, tp1_p, tp2_p, alloc_pct = best_match
    return {
        "symbol": coin["symbol"],
        "rank": coin["rank"],
        "is_top30": coin["is_top30"],
        "tf": tf,
        "lv": lv,
        "entry": entry_p,
        "sl": sl_p,
        "sl_pct": sl_pct,
        "tp1": tp1_p,
        "tp2": tp2_p,
        "alloc_pct": alloc_pct,
        "score": best_score,
    }


def step_position(pos, bar_low, bar_high, exit_time_str, exit_ym):
    entry = pos["entry"]

    def calc_roe(exit_p, weight):
        raw_pct = (exit_p - entry) / entry * 100.0
        net_roe = (raw_pct - ROUND_TRIP_FEE_PCT) * LEVERAGE
        return net_roe * weight

    # Stage 0: 100% 보유 -> SL 손절 또는 TP1(40% 익절 + 본절 이동)
    if pos["stage"] == 0:
        if bar_low <= pos["sl"]:
            pos["realized_roe"] += calc_roe(pos["sl"], 1.0)
            pos["rem"] = 0.0
            pos["outcome"] = "SL손절"
            pos["exit_time"] = exit_time_str
            pos["exit_ym"] = exit_ym
            return True

        if bar_high >= pos["tp1"]:
            pos["realized_roe"] += calc_roe(pos["tp1"], 0.40)
            pos["rem"] = 0.60
            pos["sl"] = entry * 1.0020
            pos["peak"] = bar_high
            pos["stage"] = 1

    # Stage 1: 60% 보유 -> 본절 청산 또는 TP2(35% 추가 익절 + 트레일링 전환)
    if pos["stage"] == 1:
        pos["peak"] = max(pos["peak"], bar_high)
        if bar_low <= pos["sl"]:
            pos["realized_roe"] += calc_roe(pos["sl"], 0.60)
            pos["rem"] = 0.0
            pos["outcome"] = "TP1익절+본절"
            pos["exit_time"] = exit_time_str
            pos["exit_ym"] = exit_ym
            return True

        if bar_high >= pos["tp2"]:
            pos["realized_roe"] += calc_roe(pos["tp2"], 0.35)
            pos["rem"] = 0.25
            pos["sl"] = pos["tp1"]
            pos["stage"] = 2

    # Stage 2: 25% 러너 물량 -> 고점 대비 -1.5% 트레일링 스탑
    if pos["stage"] == 2:
        pos["peak"] = max(pos["peak"], bar_high)
        trail_sl = max(pos["sl"], pos["peak"] * (1.0 - TRAIL_PCT / 100.0))
        if bar_low <= trail_sl:
            pos["realized_roe"] += calc_roe(trail_sl, 0.25)
            pos["rem"] = 0.0
            pos["outcome"] = "TP2+트레일링"
            pos["exit_time"] = exit_time_str
            pos["exit_ym"] = exit_ym
            return True

    return False


def make_1y_report_chart(closed_trades, monthly_rows, start_str, end_str, final_comp_pct, simple_pct):
    fig, (ax1, ax2) = plt.subplots(
        2, 1,
        figsize=(11.5, 7.6),
        gridspec_kw={"height_ratios": [1.5, 1.0], "hspace": 0.32}
    )

    xs = [0]
    ys_comp = [0.0]
    ys_simp = [0.0]
    simp_acc = 0.0
    for idx, t in enumerate(closed_trades, start=1):
        xs.append(idx)
        ys_comp.append(t["cum_return_pct"])
        simp_acc += t["seed_pnl_pct"]
        ys_simp.append(simp_acc)

    c_main = "#00c853" if final_comp_pct >= 0 else "#ff1744"
    ax1.plot(xs, ys_comp, linewidth=2.2, color=c_main, label=f"Compounded ({final_comp_pct:+.1f}%)")
    ax1.plot(xs, ys_simp, linewidth=1.6, linestyle="--", color="#2962ff", label=f"Fixed-Base Simple ({simple_pct:+.1f}%)")
    ax1.axhline(0, color="#666666", linestyle=":", linewidth=1.0)
    ax1.fill_between(xs, ys_comp, 0, color=c_main, alpha=0.12)
    ax1.set_title(
        f"1-Year Backtest v6 (BTC 1D Trend Filter) ({start_str} ~ {end_str}) | Trades: {len(closed_trades)}"
    )
    ax1.set_xlabel("Trade Number")
    ax1.set_ylabel("Cumulative Return (%)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=9)

    months = [m["ym"] for m in monthly_rows]
    m_rets = [m["comp_ret"] for m in monthly_rows]
    bar_colors = ["#26a69a" if v >= 0 else "#ef5350" for v in m_rets]

    bars = ax2.bar(months, m_rets, color=bar_colors, width=0.58, alpha=0.85)
    ax2.axhline(0, color="#666666", linewidth=0.9)
    ax2.set_title("Monthly Compounded Return (%)")
    ax2.set_ylabel("Monthly Return (%)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.tick_params(axis="x", rotation=35, labelsize=8.5)

    y_pad = max(5.0, (max(m_rets) - min(m_rets)) * 0.15) if m_rets else 5.0
    ax2.set_ylim(min(0, min(m_rets)) - y_pad, max(0, max(m_rets)) + y_pad)

    for bar, val in zip(bars, m_rets):
        if val != 0:
            va = "bottom" if val >= 0 else "top"
            offset = 0.6 if val >= 0 else -0.6
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + offset,
                f"{val:+.1f}%",
                ha="center",
                va=va,
                fontsize=7.5,
                fontweight="bold"
            )

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def main():
    if not TOKEN or not CHAT_ID:
        raise RuntimeError("Telegram Secrets 설정이 필요합니다.")

    t0 = time.time()
    start_dt = datetime.strptime(START_KST_STR, "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    coins = get_top_matched_symbols(MAX_COINS)
    coin_map = {c["symbol"]: c for c in coins}

    fetch_args = [(c, start_ms, end_ms) for c in coins]
    if "BTCUSDT" not in coin_map:
        fetch_args.append(({"symbol": "BTCUSDT", "rank": 1, "is_top30": True}, start_ms, end_ms))

    bundles = {}
    with ThreadPoolExecutor(max_workers=20) as executor:
        for sym, b in executor.map(fetch_symbol_bundle, fetch_args):
            if b is not None:
                bundles[sym] = b

    btc_bundle = bundles.get("BTCUSDT", {})
    ref_15m = btc_bundle.get("15m")
    if ref_15m is None:
        raise RuntimeError("BTC 15m 과거 데이터 조회 실패")

    sim_mask = (ref_15m["close_time"] >= start_ms) & (ref_15m["close_time"] <= end_ms)
    eval_times = ref_15m.loc[sim_mask, "close_time"].tolist()

    equity = 100.0
    open_positions = {}
    cooldown_until = {}
    closed_trades = []
    recent_sl_times = []
    pause_until_ms = 0
    last_entry_ms = 0
    last_eval_idx = {(sym, tf): -1 for sym in bundles for tf in ENTRY_TF_CONFIGS}

    for eval_ms in eval_times:
        dt_kst = datetime.fromtimestamp(eval_ms / 1000.0, tz=KST)
        time_str = dt_kst.strftime("%y/%m/%d %H:%M")
        ym_str = dt_kst.strftime("%Y-%m")

        finished_syms = []
        for sym, pos in open_positions.items():
            df15 = bundles.get(sym, {}).get("15m")
            if df15 is None:
                continue
            b_idx = int(np.searchsorted(df15["close_time"].values, eval_ms, side="right")) - 1
            if b_idx < 0 or df15["close_time"].iloc[b_idx] != eval_ms:
                continue
            bar_low = float(df15["low"].iloc[b_idx])
            bar_high = float(df15["high"].iloc[b_idx])
            if step_position(pos, bar_low, bar_high, time_str, ym_str):
                trade_pnl_pct = pos["realized_roe"] * (pos["alloc_pct"] / 100.0)
                equity *= (1.0 + trade_pnl_pct / 100.0)
                pos["seed_pnl_pct"] = trade_pnl_pct
                pos["cum_return_pct"] = equity - 100.0
                closed_trades.append(pos)
                finished_syms.append(sym)
                cooldown_until[sym] = eval_ms + COOLDOWN_HOURS * 3600_000

                if pos["outcome"] == "SL손절":
                    recent_sl_times.append(eval_ms)
                    recent_sl_times = [t for t in recent_sl_times if eval_ms - t <= 24 * 3600_000]
                    if len(recent_sl_times) >= STREAK_LIMIT:
                        pause_until_ms = eval_ms + PAUSE_HOURS_ON_STREAK * 3600_000
                        recent_sl_times = []
                else:
                    recent_sl_times = []

        for sym in finished_syms:
            del open_positions[sym]

        if eval_ms < pause_until_ms:
            continue
        if len(open_positions) >= MAX_OPEN_POSITIONS:
            continue
        if eval_ms - last_entry_ms < MIN_ENTRY_GAP_MINUTES * 60_000:
            continue
        if not check_btc_regime_at_time(btc_bundle, eval_ms):
            continue

        candidates = []
        for c in coins:
            sym = c["symbol"]
            if sym in open_positions or sym not in bundles:
                continue
            if eval_ms < cooldown_until.get(sym, 0):
                continue

            for tf in ENTRY_TF_CONFIGS:
                df = bundles[sym][tf]
                idx = int(np.searchsorted(df["close_time"].values, eval_ms, side="right")) - 1
                if idx < 85 or idx == last_eval_idx[(sym, tf)]:
                    continue
                last_eval_idx[(sym, tf)] = idx

                if not df["pre_valid"].iloc[idx]:
                    continue

                sig = evaluate_tf(c, bundles[sym], tf, eval_ms, idx + 1)
                if sig is not None:
                    candidates.append(sig)

        best_by_sym = {}
        for sig in candidates:
            s = sig["symbol"]
            if s not in best_by_sym or sig["score"] > best_by_sym[s]["score"]:
                best_by_sym[s] = sig

        # 한 파동당 최고 점수 1종목만 진입해 동시 손절 차단
        if best_by_sym:
            top_sig = max(best_by_sym.values(), key=lambda x: x["score"])
            sym = top_sig["symbol"]
            open_positions[sym] = {
                "symbol": sym,
                "rank": top_sig["rank"],
                "tf": top_sig["tf"],
                "lv": top_sig["lv"],
                "alloc_pct": top_sig["alloc_pct"],
                "entry_time": time_str,
                "exit_time": "-",
                "exit_ym": ym_str,
                "entry": top_sig["entry"],
                "sl": top_sig["sl"],
                "tp1": top_sig["tp1"],
                "tp2": top_sig["tp2"],
                "peak": top_sig["entry"],
                "stage": 0,
                "rem": 1.0,
                "realized_roe": 0.0,
                "seed_pnl_pct": 0.0,
                "cum_return_pct": 0.0,
                "outcome": "보유중",
            }
            last_entry_ms = eval_ms

    last_ms = eval_times[-1]
    last_dt_kst = datetime.fromtimestamp(last_ms / 1000.0, tz=KST)
    last_time_str = last_dt_kst.strftime("%y/%m/%d %H:%M")
    last_ym_str = last_dt_kst.strftime("%Y-%m")

    for sym, pos in list(open_positions.items()):
        df15 = bundles.get(sym, {}).get("15m")
        if df15 is not None:
            cur_p = float(df15["close"].iloc[-1])
            raw_pct = (cur_p - pos["entry"]) / pos["entry"] * 100.0
            net_roe = (raw_pct - ROUND_TRIP_FEE_PCT) * LEVERAGE
            pos["realized_roe"] += net_roe * pos["rem"]
        trade_pnl_pct = pos["realized_roe"] * (pos["alloc_pct"] / 100.0)
        equity *= (1.0 + trade_pnl_pct / 100.0)
        pos["seed_pnl_pct"] = trade_pnl_pct
        pos["cum_return_pct"] = equity - 100.0
        pos["outcome"] = "진행중(평가)"
        pos["exit_time"] = last_time_str
        pos["exit_ym"] = last_ym_str
        closed_trades.append(pos)

    elapsed = round(time.time() - t0, 1)
    end_kst_str = last_dt_kst.strftime("%Y-%m-%d %H:%M")

    if not closed_trades:
        send_telegram_text(
            f"📊 <b>1년 백테스트 v6 결과 ({elapsed}초)</b>\n"
            f"• 기간: {START_KST_STR} ~ {end_kst_str}\n"
            f"• 조건을 통과한 진입 거래가 0건입니다."
        )
        return

    wins = [t for t in closed_trades if t["realized_roe"] > 0]
    losses = [t for t in closed_trades if t["realized_roe"] <= 0]
    win_rate = len(wins) / len(closed_trades) * 100.0
    final_comp_pct = equity - 100.0
    simple_pct = sum(t["seed_pnl_pct"] for t in closed_trades)
    avg_win_roe = np.mean([t["realized_roe"] for t in wins]) if wins else 0.0
    avg_loss_roe = np.mean([t["realized_roe"] for t in losses]) if losses else 0.0

    peak_eq, mdd = 100.0, 0.0
    for t in closed_trades:
        cur_eq = 100.0 + t["cum_return_pct"]
        peak_eq = max(peak_eq, cur_eq)
        dd = (cur_eq - peak_eq) / peak_eq * 100.0
        mdd = min(mdd, dd)

    cur_y, cur_m = start_dt.year, start_dt.month
    end_y, end_m = last_dt_kst.year, last_dt_kst.month
    all_months = []
    while (cur_y, cur_m) <= (end_y, end_m):
        all_months.append(f"{cur_y:04d}-{cur_m:02d}")
        cur_m += 1
        if cur_m > 12:
            cur_m = 1
            cur_y += 1

    monthly_rows = []
    for ym in all_months:
        m_trades = [t for t in closed_trades if t["exit_ym"] == ym]
        m_wins = sum(1 for t in m_trades if t["realized_roe"] > 0)
        m_losses = len(m_trades) - m_wins
        m_wr = (m_wins / len(m_trades) * 100.0) if m_trades else 0.0
        m_eq = 100.0
        for t in m_trades:
            m_eq *= (1.0 + t["seed_pnl_pct"] / 100.0)
        monthly_rows.append({
            "ym": ym,
            "count": len(m_trades),
            "wins": m_wins,
            "losses": m_losses,
            "wr": m_wr,
            "comp_ret": m_eq - 100.0
        })

    tf_15m = [t for t in closed_trades if t["tf"] == "15m"]
    tf_1h = [t for t in closed_trades if t["tf"] == "1h"]
    wr_15m = (sum(1 for t in tf_15m if t["realized_roe"] > 0) / len(tf_15m) * 100.0) if tf_15m else 0.0
    wr_1h = (sum(1 for t in tf_1h if t["realized_roe"] > 0) / len(tf_1h) * 100.0) if tf_1h else 0.0

    lines = [
        f"📊 <b>30배율 v6 로직 1년 전체 백테스트 ({elapsed}초)</b>",
        f"• 검증 기간: <code>2025-12-11 08:00</code> ~ <code>{end_kst_str}</code> (KST)",
        f"• 개선 규칙: BTC 일봉 EMA20 필터 · 리스크 {RISK_PER_TRADE_PCT}% · 40/35/25 익절",
        "",
        f"🏆 <b>[1년 종합 성과 요약]</b>",
        f"• 총 거래 횟수: <b>{len(closed_trades)}회</b> (익절 {len(wins)}회 / 손절 {len(losses)}회)",
        f"  └ 15m: {len(tf_15m)}회 (승률 {wr_15m:.1f}%) | 1h: {len(tf_1h)}회 (승률 {wr_1h:.1f}%)",
        f"• 전체 승률: <b>{win_rate:.1f}%</b>",
        f"• 평균 익절 ROE: <b>+{avg_win_roe:.1f}%</b> / 평균 손절 ROE: <b>{avg_loss_roe:.1f}%</b>",
        f"• 최대 낙폭(MDD): <b>{mdd:.2f}%</b>",
        f"• 단리 누적 수익률 (원금 고정): <b>{simple_pct:+.2f}%</b>",
        f"• <b>복리 최종 계좌 수익률: {final_comp_pct:+.2f}%</b>",
        "",
        f"📅 <b>[월별 수익률 상세]</b>"
    ]

    for m in monthly_rows:
        m_icon = "🟢" if m["comp_ret"] > 0 else ("🔴" if m["comp_ret"] < 0 else "⚪")
        lines.append(
            f"{m_icon} <code>{m['ym']}</code> | {m['count']}회 ({m['wins']}승 {m['losses']}패 · {m['wr']:.0f}%) "
            f"| 월간 <b>{m['comp_ret']:+.2f}%</b>"
        )

    lines.append("")
    lines.append(f"📝 <b>[최근 25건 거래 상세 내역]</b> (전체 {len(closed_trades)}건 중 최근순)")
    for idx, t in enumerate(closed_trades[-25:], start=max(1, len(closed_trades) - 24)):
        icon = "🟢" if t["realized_roe"] > 0 else "🔴"
        lines.append(
            f"{idx}. {icon} <b>{t['symbol']}</b> [{t['tf']}·{t['lv']}선·비중{t['alloc_pct']:.1f}%] "
            f"({t['entry_time']}→{t['exit_time']}) | "
            f"<b>{t['outcome']}</b> | ROE <b>{t['realized_roe']:+.1f}%</b> (계좌 {t['seed_pnl_pct']:+.2f}%)"
        )

    send_telegram_text("\n".join(lines))

    chart_buf = make_1y_report_chart(
        closed_trades, monthly_rows, "2025-12-11", end_kst_str[:10], final_comp_pct, simple_pct
    )
    send_telegram_photo(
        chart_buf,
        f"📈 <b>1년 v6 누적 수익률 곡선 & 월별 성과</b> (복리 <b>{final_comp_pct:+.2f}%</b> / 단리 <b>{simple_pct:+.2f}%</b>)"
    )


if __name__ == "__main__":
    main()
