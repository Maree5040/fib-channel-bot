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
# [코인 5년 백테스트 v10 설정] 1H 피보나치 채널 + 10배율 + ATR 유동 손절
# ==========================================
START_KST_STR = "2021-12-11 08:00:00"
MAX_COINS = 80                  # 1H 기준 5년(4.38만봉) API 누락 없이 80종목 전체 검증
LEVERAGE = 10                   # 레버리지 10배 (강제 청산 여유폭 확보)
ROUND_TRIP_FEE_PCT = 0.08       # 왕복 수수료 (0.08% -> 10배 ROE -0.8%)

# [자금 관리] 건당 손절 시 시드의 2.5% 손실 고정 (10배율 기준 증거금 상한 35%)
RISK_PER_TRADE_PCT = 2.5        # 1회 최대 손실 허용치 (시드 대비 2.5%)
MAX_MARGIN_ALLOC_PCT = 35.0     # 1회 최대 증거금 투입 상한 (시드 대비 35.0%)

# [포트폴리오 & 서킷 브레이커]
MAX_OPEN_POSITIONS = 2          # 최대 동시 보유 2종목 (총 증거금 70% 이내)
MIN_ENTRY_GAP_HOURS = 2         # 신규 진입 후 최소 2시간 추가 진입 금지
COOLDOWN_HOURS = 12             # 동일 종목 청산 후 12시간 재진입 금지
STREAK_LIMIT = 2                # 48시간 내 2연속 손절 시
PAUSE_HOURS_ON_STREAK = 24      # 24시간 매매 중단

CFG_1H = {"limit": 260, "swing": 5, "min_gap": 18, "max_drop": 0.35, "ms": 3600_000}
FILTER_4H_MS = 14400_000

VOL_MULT = 1.0
ALLOW_WICK_PCT = 1.5
MAX_SPIKE_WICK = 0.09

# [ATR 기반 유동 손절 & 40/35/25 분할 익절]
MIN_SL_PCT = 0.80               # 최소 손절폭 (1H 노이즈 차단)
MAX_SL_PCT = 4.50               # 최대 손절폭 (10배율 기준 최대 ROE 손실 45.8% 이내)
ATR_SL_MULT = 1.5               # 손절 거리 = 1.5 x ATR(14) 이상 확보
TP1_RR_MULT = 1.5               # TP1 = 손절폭의 1.5배 (40% 익절 + 본절 이동)
TP2_RR_MULT = 2.8               # TP2 = 손절폭의 2.8배 (35% 추가 익절)
MIN_CH_RR = 2.0                 # 채널 상단 여력이 최소 손절폭의 2.0배 이상일 때만 진입
ATR_TRAIL_MULT = 1.2            # 잔여 25% 물량 트레일링 폭 = 1.2 x ATR% (1.5%~4.0% 제한)

ENTRY_TOL_NEAR = 0.45           # 지지선 아래 꼬리 허용 (-0.45%)
ENTRY_TOL_FAR = 0.30            # 지지선 위 진입 허용 (+0.30%)
MAX_RSI = 56.0                  # 눌림목 구간만 허용
ENTRY_LEVELS = [0.0, 1.0, 2.0]  # 핵심 정수 레벨 전용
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
        time.sleep(0.4)


def send_telegram_photo(img_buf, caption):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    files = {"photo": ("backtest_5y_v10_1h_atr.png", img_buf, "image/png")}
    data = {"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"}
    resp = session.post(url, files=files, data=data, timeout=15)
    resp.raise_for_status()


def fetch_klines_range(symbol, interval, start_ms, end_ms, is_1h=False):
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
        rows = None
        for attempt in range(3):
            try:
                res = session.get(url, params=params, timeout=(5, 10))
                if res.status_code == 200:
                    rows = res.json()
                    break
                if res.status_code in (418, 429, 500, 502, 503):
                    time.sleep(1.0 * (attempt + 1))
                else:
                    break
            except requests.RequestException:
                time.sleep(0.8 * (attempt + 1))

        if not rows:
            break
        all_rows.extend(rows)
        last_open = rows[-1][0]
        if last_open <= cur_start or len(rows) < 1000:
            break
        cur_start = last_open + 1

    if len(all_rows) < 90:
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

    # RSI(14)
    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi14"] = (100 - (100 / (1 + rs))).fillna(50.0)

    # ATR(14) 변동성 계산
    prev_close = df["close"].shift(1)
    tr = np.maximum(
        df["high"] - df["low"],
        np.maximum((df["high"] - prev_close).abs(), (df["low"] - prev_close).abs())
    )
    df["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    body_top = np.maximum(df["open"].values, df["close"].values)
    body_bot = np.minimum(df["open"].values, df["close"].values)
    df["up_wick_ratio"] = (df["high"].values - body_top) / np.where(body_top > 0, body_top, 1.0)

    if is_1h:
        o_arr = df["open"].values
        h_arr = df["high"].values
        l_arr = df["low"].values
        c_arr = df["close"].values
        c_prev = df["close"].shift(1).values
        v_arr = df["volume"].values
        v_ma = df["vol_ma20"].values
        atr_arr = df["atr14"].values

        body_pct = (c_arr - o_arr) / np.where(o_arr > 0, o_arr, 1.0) * 100.0
        c_range = h_arr - l_arr
        l_wick_pct = np.where(c_range > 0, (body_bot - l_arr) / c_range, 0.0)
        c_pos = np.where(c_range > 0, (c_arr - l_arr) / c_range, 0.5)

        strong_bull = (body_pct >= 0.45) & (c_pos >= 0.60)
        strong_hammer = (l_wick_pct >= 0.50) & (c_pos >= 0.65) & (c_arr >= c_prev * 0.997)
        bull_ok = strong_bull | strong_hammer
        vol_ok = np.isnan(v_ma) | strong_bull | (v_arr <= v_ma * 1.5)

        low3 = df["low"].rolling(3).min().values
        # 구조적 저점과 ATR(1.5배) 중 더 여유 있는 손절선 채택
        dyn_sl = np.minimum(low3 - 0.35 * atr_arr, c_arr - ATR_SL_MULT * atr_arr)
        sl_dist_pct = (c_arr - dyn_sl) / np.where(c_arr > 0, c_arr, 1.0) * 100.0
        sl_ok = (~np.isnan(atr_arr)) & (sl_dist_pct >= MIN_SL_PCT) & (sl_dist_pct <= MAX_SL_PCT)

        df["pre_long"] = (df["rsi14"].values <= MAX_RSI) & bull_ok & vol_ok & sl_ok
    else:
        df["pre_long"] = False

    return df


def get_top_matched_symbols(max_coins=80):
    upbit_res = session.get("https://api.upbit.com/v1/market/all", timeout=(4, 6)).json()
    krw_markets = [m["market"] for m in upbit_res if m["market"].startswith("KRW-")]

    tickers = []
    for i in range(0, len(krw_markets), 100):
        chunk = ",".join(krw_markets[i:i + 100])
        res = session.get(
            "https://api.upbit.com/v1/ticker",
            params={"markets": chunk},
            timeout=(4, 6)
        ).json()
        tickers.extend(res)

    tickers.sort(key=lambda x: x.get("acc_trade_price_24h", 0), reverse=True)

    bn_res = session.get(
        "https://data-api.binance.vision/api/v3/exchangeInfo",
        timeout=(4, 6)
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

    df_1h = fetch_klines_range(
        sym, "1h", start_ms - (CFG_1H["limit"] + 20) * CFG_1H["ms"], end_ms, is_1h=True
    )
    if df_1h is None:
        return sym, None

    df_4h = fetch_klines_range(sym, "4h", start_ms - 80 * FILTER_4H_MS, end_ms, is_1h=False)
    if df_4h is None:
        return sym, None

    # 4H 상승 정배열(종가 > EMA20 > EMA50) 조건을 1H 배열에 사전 결합
    ct_1h = df_1h["close_time"].values
    idx4 = np.searchsorted(df_4h["close_time"].values, ct_1h, side="right") - 1
    safe_idx4 = np.clip(idx4, 0, len(df_4h) - 1)

    c4_v = df_4h["close"].values[safe_idx4]
    e20_4 = df_4h["ema20"].values[safe_idx4]
    e50_4 = df_4h["ema50"].values[safe_idx4]
    ok_4h = (idx4 >= 50) & (c4_v > e20_4) & (e20_4 > e50_4)

    df_1h["pre_long"] = df_1h["pre_long"].values & ok_4h
    time_to_idx = {int(t): i for i, t in enumerate(ct_1h)}

    return sym, {
        "1h": df_1h,
        "4h": df_4h,
        "time_to_idx": time_to_idx,
    }


def precompute_btc_regime_mask(btc_bundle, eval_times):
    df1 = btc_bundle.get("1h")
    df4 = btc_bundle.get("4h")
    if df1 is None or df4 is None:
        return np.ones(len(eval_times), dtype=bool)

    ev_arr = np.array(eval_times, dtype=np.int64)
    idx1 = np.searchsorted(df1["close_time"].values, ev_arr, side="right") - 1
    idx4 = np.searchsorted(df4["close_time"].values, ev_arr, side="right") - 1

    s1 = np.clip(idx1, 2, len(df1) - 1)
    s4 = np.clip(idx4, 0, len(df4) - 1)

    c1_now = df1["close"].values[s1]
    o1_now = df1["open"].values[s1]
    ema1 = df1["ema20"].values[s1]
    chg_1h = (c1_now - o1_now) / o1_now * 100.0

    c4_now = df4["close"].values[s4]
    o4_now = df4["open"].values[s4]
    ema20_4 = df4["ema20"].values[s4]
    ema50_4 = df4["ema50"].values[s4]
    chg_4h = (c4_now - o4_now) / o4_now * 100.0

    valid_idx = (idx1 >= 20) & (idx4 >= 50)
    allow_long = (
        valid_idx
        & (c4_now > ema20_4)
        & (ema20_4 > ema50_4)
        & (c1_now >= ema1 * 0.988)
        & (chg_1h > -1.5)
        & (chg_4h > -2.5)
    )
    return allow_long


def evaluate_1h_long(coin, df, end_idx):
    limit = CFG_1H["limit"]
    start_idx = max(0, end_idx - limit)
    n = end_idx - start_idx
    if n < 85:
        return None

    x_last = end_idx - 1
    curr_rsi = float(df["rsi14"].iloc[x_last])
    c_now = float(df["close"].iloc[x_last])
    curr_atr = float(df["atr14"].iloc[x_last])
    if np.isnan(curr_atr) or curr_atr <= 0:
        return None

    highs = df["high"].values[start_idx:end_idx]
    lows = df["low"].values[start_idx:end_idx]
    closes = df["close"].values[start_idx:end_idx]
    vols = df["volume"].values[start_idx:end_idx]
    vol_ma = df["vol_ma20"].values[start_idx:end_idx]
    up_wick = df["up_wick_ratio"].values[start_idx:end_idx]

    recent_low = float(np.min(lows[-3:]))
    dyn_sl = min(recent_low - 0.35 * curr_atr, c_now - ATR_SL_MULT * curr_atr)
    sl_dist_pct = (c_now - dyn_sl) / c_now * 100.0
    if not (MIN_SL_PCT <= sl_dist_pct <= MAX_SL_PCT):
        return None

    atr_pct = (curr_atr / c_now) * 100.0
    trail_pct = float(np.clip(atr_pct * ATR_TRAIL_MULT, 1.5, 4.0))

    swing_order = CFG_1H["swing"]
    min_gap = CFG_1H["min_gap"]
    max_drop = CFG_1H["max_drop"]

    rolling_max = pd.Series(highs).rolling(window=swing_order * 2 + 1, center=True).max().values
    swing_hi = np.where(highs == rolling_max)[0].tolist()

    early_hi = [i for i in swing_hi if swing_order <= i <= int(n * 0.55) and up_wick[i] <= MAX_SPIKE_WICK]
    if not early_hi:
        return None
    x1 = max(early_hi, key=lambda i: highs[i])
    y1 = highs[x1]

    cand_x2 = []
    for i in swing_hi:
        if i < x1 + min_gap or i > n - 12 or highs[i] >= y1 or up_wick[i] > MAX_SPIKE_WICK:
            continue
        if ((y1 - highs[i]) / y1) / (i - x1) * 100.0 > max_drop:
            continue
        local_v = np.max(vols[max(0, i - 2):min(n, i + 3)])
        if not np.isnan(vol_ma[i]) and local_v < vol_ma[i] * VOL_MULT:
            continue
        slope = (highs[i] - y1) / (i - x1)
        mid = np.arange(x1 + 1, i)
        if np.all(highs[mid] <= (y1 + slope * (mid - x1)) * (1.0 + ALLOW_WICK_PCT / 100.0)):
            cand_x2.append(i)

    if not cand_x2:
        return None

    x2 = max(cand_x2, key=lambda i: highs[i])
    y2 = highs[x2]
    slope = (y2 - y1) / (x2 - x1)

    post = np.arange(x2 + 1, n - 6)
    if len(post) < 4:
        return None
    brks = post[closes[post] > (y1 + slope * (post - x1)) * 1.005]
    if len(brks) == 0:
        return None

    post_sw = [i for i in swing_hi if brks[0] <= i <= n - 6]
    if not post_sw:
        return None

    heights = [highs[i] - (y1 + slope * (i - x1)) for i in post_sw]
    b_idx = int(np.argmax(heights))
    x3 = post_sw[b_idx]
    H_val = heights[b_idx]
    w_ratio = (highs[x3] - (y1 + slope * (x3 - x1))) / highs[x3]
    if H_val <= 0 or not (0.02 <= w_ratio <= 0.45):
        return None

    x_now = n - 1
    l0_now = y1 + slope * (x_now - x1)
    l0_prev = y1 + slope * ((x_now - 1) - x1)
    rec = np.arange(max(x3, n - 12), n - 1)
    if len(rec) == 0:
        return None

    best_sig = None
    best_score = -999.0

    for lv in ENTRY_LEVELS:
        lv_p = l0_now + lv * H_val
        lv_pp = l0_prev + lv * H_val
        if lv_p <= 0:
            continue

        dist_pct = (c_now - lv_p) / lv_p * 100.0
        if not (-ENTRY_TOL_NEAR <= dist_pct <= ENTRY_TOL_FAR):
            continue
        if not (lows[-1] <= lv_p * 1.003 or lows[-2] <= lv_pp * 1.003):
            continue
        if not np.any(closes[rec] > ((y1 + slope * (rec - x1)) + lv * H_val) * 1.004):
            continue

        # 변동성(손절폭)에 비례한 동적 손익비 목표 설정
        tp1_pct = sl_dist_pct * TP1_RR_MULT
        ch_tp2_p = l0_now + (lv + 0.5) * H_val
        ch_up = (ch_tp2_p - c_now) / c_now * 100.0
        if ch_up < sl_dist_pct * MIN_CH_RR:
            continue
        tp2_pct = min(ch_up, sl_dist_pct * TP2_RR_MULT)

        sl_roe = (sl_dist_pct + ROUND_TRIP_FEE_PCT) * LEVERAGE
        alloc_pct = min(MAX_MARGIN_ALLOC_PCT, (RISK_PER_TRADE_PCT / sl_roe) * 100.0)
        rr = tp2_pct / sl_dist_pct

        score = rr - abs(dist_pct) * 1.5 + (0.6 if lv == 0.0 else 0.3)
        if curr_rsi <= 42.0:
            score += 0.5
        if coin["is_top30"]:
            score += 0.3

        if score > best_score:
            best_score = score
            best_sig = {
                "symbol": coin["symbol"],
                "rank": coin["rank"],
                "lv": lv,
                "entry": c_now,
                "sl": dyn_sl,
                "sl_pct": sl_dist_pct,
                "tp1": c_now * (1.0 + tp1_pct / 100.0),
                "tp2": c_now * (1.0 + tp2_pct / 100.0),
                "trail_pct": trail_pct,
                "alloc_pct": alloc_pct,
                "score": score,
            }

    return best_sig


def step_position(pos, bar_low, bar_high, exit_time_str, exit_ym, exit_y):
    entry = pos["entry"]

    def calc_roe(exit_p, weight):
        raw_pct = (exit_p - entry) / entry * 100.0
        net_roe = (raw_pct - ROUND_TRIP_FEE_PCT) * LEVERAGE
        return net_roe * weight

    if pos["stage"] == 0:
        if bar_low <= pos["sl"]:
            pos["realized_roe"] += calc_roe(pos["sl"], 1.0)
            pos["rem"] = 0.0
            pos["outcome"] = "SL손절"
            pos["exit_time"] = exit_time_str
            pos["exit_ym"] = exit_ym
            pos["exit_y"] = exit_y
            return True
        if bar_high >= pos["tp1"]:
            pos["realized_roe"] += calc_roe(pos["tp1"], 0.40)
            pos["rem"] = 0.60
            pos["sl"] = entry * 1.0018
            pos["peak"] = bar_high
            pos["stage"] = 1

    if pos["stage"] == 1:
        pos["peak"] = max(pos["peak"], bar_high)
        if bar_low <= pos["sl"]:
            pos["realized_roe"] += calc_roe(pos["sl"], 0.60)
            pos["rem"] = 0.0
            pos["outcome"] = "TP1익절+본절"
            pos["exit_time"] = exit_time_str
            pos["exit_ym"] = exit_ym
            pos["exit_y"] = exit_y
            return True
        if bar_high >= pos["tp2"]:
            pos["realized_roe"] += calc_roe(pos["tp2"], 0.35)
            pos["rem"] = 0.25
            pos["sl"] = pos["tp1"]
            pos["stage"] = 2

    if pos["stage"] == 2:
        pos["peak"] = max(pos["peak"], bar_high)
        trail_sl = max(pos["sl"], pos["peak"] * (1.0 - pos["trail_pct"] / 100.0))
        if bar_low <= trail_sl:
            pos["realized_roe"] += calc_roe(trail_sl, 0.25)
            pos["rem"] = 0.0
            pos["outcome"] = "TP2+트레일링"
            pos["exit_time"] = exit_time_str
            pos["exit_ym"] = exit_ym
            pos["exit_y"] = exit_y
            return True

    return False


def make_5y_report_chart(closed_trades, yearly_rows, monthly_rows, start_str, end_str, final_comp_pct, simple_pct):
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1,
        figsize=(12.0, 10.5),
        gridspec_kw={"height_ratios": [1.5, 0.9, 1.0], "hspace": 0.36}
    )

    xs = [0]
    ys_comp = [0.0]
    ys_simp = [0.0]
    simp_acc = 0.0
    year_markers = {}
    for idx, t in enumerate(closed_trades, start=1):
        xs.append(idx)
        ys_comp.append(t["cum_return_pct"])
        simp_acc += t["seed_pnl_pct"]
        ys_simp.append(simp_acc)
        y_lbl = t["exit_y"]
        if y_lbl not in year_markers:
            year_markers[y_lbl] = idx

    c_main = "#00c853" if final_comp_pct >= 0 else "#ff1744"
    ax1.plot(xs, ys_comp, linewidth=2.2, color=c_main, label=f"Compounded ({final_comp_pct:+.1f}%)")
    ax1.plot(xs, ys_simp, linewidth=1.6, linestyle="--", color="#2962ff", label=f"Fixed-Base Simple ({simple_pct:+.1f}%)")
    ax1.axhline(0, color="#666666", linestyle=":", linewidth=1.0)
    ax1.fill_between(xs, ys_comp, 0, color=c_main, alpha=0.12)

    y_top_label = max(ys_comp) * 0.90 if max(ys_comp) > 5 else 2.0
    for y_lbl, x_pos in year_markers.items():
        ax1.axvline(x_pos, color="#9e9e9e", linestyle="--", linewidth=0.8, alpha=0.6)
        ax1.text(x_pos + 0.4, y_top_label, y_lbl, fontsize=8, color="#555555")

    ax1.set_title(
        f"5-Year Backtest v10 (1H Channel · 10x Lev · ATR Dynamic SL) ({start_str} ~ {end_str}) | Trades: {len(closed_trades)}"
    )
    ax1.set_xlabel("Trade Number")
    ax1.set_ylabel("Cumulative Return (%)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=9)

    yrs = [y["year"] for y in yearly_rows]
    y_rets = [y["comp_ret"] for y in yearly_rows]
    y_cols = ["#26a69a" if v >= 0 else "#ef5350" for v in y_rets]
    y_bars = ax2.bar(yrs, y_rets, color=y_cols, width=0.45, alpha=0.88)
    ax2.axhline(0, color="#666666", linewidth=0.9)
    ax2.set_title("Yearly Compounded Return (%)")
    ax2.set_ylabel("Return (%)")
    ax2.grid(True, axis="y", alpha=0.3)

    y_pad2 = max(6.0, (max(y_rets) - min(y_rets)) * 0.18) if y_rets else 6.0
    ax2.set_ylim(min(0, min(y_rets)) - y_pad2, max(0, max(y_rets)) + y_pad2)
    for bar, val in zip(y_bars, y_rets):
        va = "bottom" if val >= 0 else "top"
        offset = 0.8 if val >= 0 else -0.8
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + offset,
            f"{val:+.1f}%",
            ha="center",
            va=va,
            fontsize=8.5,
            fontweight="bold"
        )

    months = [m["ym"] for m in monthly_rows]
    m_rets = [m["comp_ret"] for m in monthly_rows]
    m_cols = ["#26a69a" if v >= 0 else "#ef5350" for v in m_rets]
    ax3.bar(range(len(months)), m_rets, color=m_cols, width=0.7, alpha=0.85)
    ax3.axhline(0, color="#666666", linewidth=0.9)
    ax3.set_title("60-Month Compounded Return (%)")
    ax3.set_ylabel("Monthly (%)")
    ax3.grid(True, axis="y", alpha=0.3)

    tick_idx = [i for i, ym in enumerate(months) if ym.endswith(("-01", "-07"))]
    ax3.set_xticks(tick_idx)
    ax3.set_xticklabels([months[i] for i in tick_idx], rotation=30, fontsize=8.5)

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
    with ThreadPoolExecutor(max_workers=15) as executor:
        for sym, b in executor.map(fetch_symbol_bundle, fetch_args):
            if b is not None:
                bundles[sym] = b

    btc_bundle = bundles.get("BTCUSDT", {})
    ref_1h = btc_bundle.get("1h")
    if ref_1h is None:
        raise RuntimeError("BTC 1h 5년 과거 데이터 조회 실패")

    sim_mask = (ref_1h["close_time"] >= start_ms) & (ref_1h["close_time"] <= end_ms)
    eval_times = ref_1h.loc[sim_mask, "close_time"].tolist()
    btc_allow_mask = precompute_btc_regime_mask(btc_bundle, eval_times)

    candidates_by_time = {}
    for c in coins:
        sym = c["symbol"]
        if sym not in bundles:
            continue
        df1 = bundles[sym]["1h"]
        valid_rows = np.where(df1["pre_long"].values)[0]
        ct_arr = df1["close_time"].values
        for idx in valid_rows:
            if idx < 85:
                continue
            t_ms = int(ct_arr[idx])
            if start_ms <= t_ms <= end_ms:
                candidates_by_time.setdefault(t_ms, []).append((c, int(idx)))

    equity = 100.0
    open_positions = {}
    cooldown_until = {}
    closed_trades = []
    recent_sl_times = []
    pause_until_ms = 0
    last_entry_ms = 0

    for step_i, eval_ms in enumerate(eval_times):
        has_open = bool(open_positions)
        hour_cands = candidates_by_time.get(eval_ms)
        if not has_open and not hour_cands:
            continue

        dt_kst = datetime.fromtimestamp(eval_ms / 1000.0, tz=KST)
        time_str = dt_kst.strftime("%y/%m/%d %H:%M")
        ym_str = dt_kst.strftime("%Y-%m")
        y_str = dt_kst.strftime("%Y")

        # 1. 보유 포지션 익절/손절 갱신 (1H 캔들 기준)
        if has_open:
            finished_syms = []
            for sym, pos in open_positions.items():
                b_obj = bundles.get(sym)
                if b_obj is None:
                    continue
                b_idx = b_obj["time_to_idx"].get(eval_ms)
                if b_idx is None:
                    continue
                df1 = b_obj["1h"]
                bar_low = float(df1["low"].iloc[b_idx])
                bar_high = float(df1["high"].iloc[b_idx])
                if step_position(pos, bar_low, bar_high, time_str, ym_str, y_str):
                    trade_pnl_pct = pos["realized_roe"] * (pos["alloc_pct"] / 100.0)
                    equity *= (1.0 + trade_pnl_pct / 100.0)
                    pos["seed_pnl_pct"] = trade_pnl_pct
                    pos["cum_return_pct"] = equity - 100.0
                    closed_trades.append(pos)
                    finished_syms.append(sym)
                    cooldown_until[sym] = eval_ms + COOLDOWN_HOURS * 3600_000

                    if pos["outcome"] == "SL손절":
                        recent_sl_times.append(eval_ms)
                        recent_sl_times = [t for t in recent_sl_times if eval_ms - t <= 48 * 3600_000]
                        if len(recent_sl_times) >= STREAK_LIMIT:
                            pause_until_ms = eval_ms + PAUSE_HOURS_ON_STREAK * 3600_000
                            recent_sl_times = []
                    else:
                        recent_sl_times = []

            for sym in finished_syms:
                del open_positions[sym]

        # 2. 신규 진입 검토
        if not hour_cands or not btc_allow_mask[step_i]:
            continue
        if eval_ms < pause_until_ms:
            continue
        if len(open_positions) >= MAX_OPEN_POSITIONS:
            continue
        if eval_ms - last_entry_ms < MIN_ENTRY_GAP_HOURS * 3600_000:
            continue

        valid_signals = []
        for c, idx in hour_cands:
            sym = c["symbol"]
            if sym in open_positions or eval_ms < cooldown_until.get(sym, 0):
                continue
            sig = evaluate_1h_long(c, bundles[sym]["1h"], idx + 1)
            if sig is not None:
                valid_signals.append(sig)

        if valid_signals:
            top_sig = max(valid_signals, key=lambda x: x["score"])
            sym = top_sig["symbol"]
            open_positions[sym] = {
                "symbol": sym,
                "rank": top_sig["rank"],
                "lv": top_sig["lv"],
                "sl_pct": top_sig["sl_pct"],
                "trail_pct": top_sig["trail_pct"],
                "alloc_pct": top_sig["alloc_pct"],
                "entry_time": time_str,
                "exit_time": "-",
                "exit_ym": ym_str,
                "exit_y": y_str,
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
    last_y_str = last_dt_kst.strftime("%Y")

    for sym, pos in list(open_positions.items()):
        df1 = bundles[sym]["1h"]
        cur_p = float(df1["close"].iloc[-1])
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
        pos["exit_y"] = last_y_str
        closed_trades.append(pos)

    elapsed = round(time.time() - t0, 1)
    end_kst_str = last_dt_kst.strftime("%Y-%m-%d %H:%M")
    analyzed_coins = len([s for s in bundles if s != "BTCUSDT"])

    if not closed_trades:
        send_telegram_text(
            f"📊 <b>5년 백테스트 v10 (1H·10배·ATR) 결과 ({elapsed}초)</b>\n"
            f"• 조회 코인: {analyzed_coins}개 | 진입 거래 0건"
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

    all_years = [str(y) for y in range(start_dt.year, last_dt_kst.year + 1)]
    yearly_rows = []
    for yr in all_years:
        y_trades = [t for t in closed_trades if t["exit_y"] == yr]
        y_wins = sum(1 for t in y_trades if t["realized_roe"] > 0)
        y_losses = len(y_trades) - y_wins
        y_wr = (y_wins / len(y_trades) * 100.0) if y_trades else 0.0
        y_eq = 100.0
        for t in y_trades:
            y_eq *= (1.0 + t["seed_pnl_pct"] / 100.0)
        yearly_rows.append({
            "year": yr,
            "count": len(y_trades),
            "wins": y_wins,
            "losses": y_losses,
            "wr": y_wr,
            "comp_ret": y_eq - 100.0,
            "simp_ret": sum(t["seed_pnl_pct"] for t in y_trades),
        })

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
            "comp_ret": m_eq - 100.0,
        })

    lines = [
        f"📊 <b>코인 10배율 v10 (1H + ATR 유동손절) 5년 전체 백테스트 ({elapsed}초)</b>",
        f"• 검증 기간: <code>2021-12-11 08:00</code> ~ <code>{end_kst_str}</code> (KST)",
        f"• 대상/규칙: 상위 {analyzed_coins}개 코인 · 1H 채널 · 4H 정배열 · 1.5x ATR 손절 · 리스크 {RISK_PER_TRADE_PCT}%",
        "",
        f"🏆 <b>[5년 종합 성과 요약]</b>",
        f"• 총 거래 횟수: <b>{len(closed_trades)}회</b> (익절 {len(wins)}회 / 손절 {len(losses)}회)",
        f"• 전체 승률: <b>{win_rate:.1f}%</b>",
        f"• 평균 익절 ROE: <b>+{avg_win_roe:.1f}%</b> / 평균 손절 ROE: <b>{avg_loss_roe:.1f}%</b>",
        f"• 5년 최대 낙폭(MDD): <b>{mdd:.2f}%</b>",
        f"• 단리 누적 수익률 (원금 고정): <b>{simple_pct:+.2f}%</b>",
        f"• <b>복리 최종 계좌 수익률: {final_comp_pct:+.2f}%</b>",
        "",
        f"📆 <b>[연도별 수익률 요약]</b>"
    ]

    for y in yearly_rows:
        y_icon = "🟢" if y["comp_ret"] > 0 else ("🔴" if y["comp_ret"] < 0 else "⚪")
        lines.append(
            f"{y_icon} <b>{y['year']}년</b> | {y['count']}회 ({y['wins']}승 {y['losses']}패 · {y['wr']:.1f}%) "
            f"| 복리 <b>{y['comp_ret']:+.2f}%</b> (단리 {y['simp_ret']:+.1f}%)"
        )

    lines.append("")
    lines.append(f"📅 <b>[월별 수익률 상세 (60개월)]</b>")
    for m in monthly_rows:
        m_icon = "🟢" if m["comp_ret"] > 0 else ("🔴" if m["comp_ret"] < 0 else "⚪")
        lines.append(
            f"{m_icon} <code>{m['ym']}</code> | {m['count']}회 ({m['wins']}승 {m['losses']}패 · {m['wr']:.0f}%) "
            f"| <b>{m['comp_ret']:+.2f}%</b>"
        )

    lines.append("")
    lines.append(f"📝 <b>[최근 25건 거래 상세 내역]</b> (전체 {len(closed_trades)}건 중 최근순)")
    for idx, t in enumerate(closed_trades[-25:], start=max(1, len(closed_trades) - 24)):
        icon = "🟢" if t["realized_roe"] > 0 else "🔴"
        lines.append(
            f"{idx}. {icon} <b>{t['symbol']}</b> [1h·{t['lv']}선·SL-{t['sl_pct']:.1f}%·비중{t['alloc_pct']:.1f}%] "
            f"({t['entry_time']}→{t['exit_time']}) | "
            f"<b>{t['outcome']}</b> | ROE <b>{t['realized_roe']:+.1f}%</b> (계좌 {t['seed_pnl_pct']:+.2f}%)"
        )

    send_telegram_text("\n".join(lines))

    chart_buf = make_5y_report_chart(
        closed_trades, yearly_rows, monthly_rows, "2021-12-11", end_kst_str[:10], final_comp_pct, simple_pct
    )
    send_telegram_photo(
        chart_buf,
        f"📈 <b>코인 5년 v10 (1H·10배·ATR) 수익률 곡선</b> (복리 <b>{final_comp_pct:+.2f}%</b> / 단리 <b>{simple_pct:+.2f}%</b>)"
    )


if __name__ == "__main__":
    main()
