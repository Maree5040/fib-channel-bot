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
# [백테스트 설정] 2026-11-11 08:00 KST 기준
# ==========================================
START_KST_STR = "2026-11-11 08:00:00"
MAX_COINS = 80
LEVERAGE = 30
SEED_ALLOC_PCT = 1.0        # 1회 진입 시드 비중 (1.0%)
ROUND_TRIP_FEE_PCT = 0.08   # 왕복 거래 수수료율 (0.08% -> 30배 ROE -2.4%)

TIMEFRAMES = {
    "1h": {"limit": 300, "swing": 5, "min_gap": 18, "max_drop": 0.35, "ms": 3600_000},
    "4h": {"limit": 300, "swing": 4, "min_gap": 15, "max_drop": 0.50, "ms": 14400_000},
    "1d": {"limit": 250, "swing": 4, "min_gap": 14, "max_drop": 0.60, "ms": 86400_000},
}

VOL_MULT = 1.0
ALLOW_WICK_PCT = 1.5
MAX_SPIKE_WICK = 0.08

MAX_SL_PCT = 2.0
MIN_SL_PCT = 0.4
TP1_PCT = 1.5
ENTRY_MIN_PCT = -0.5
ENTRY_MAX_PCT = 0.5
MIN_UPSIDE_PCT = 3.0
MAX_RSI = 62.0

LEVELS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
KEY_LEVELS = {0.0, 1.0, 2.0}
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
    files = {"photo": ("backtest.png", img_buf, "image/png")}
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

    if len(all_rows) < 85:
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
    bundle = {}
    for tf, cfg in TIMEFRAMES.items():
        buf_ms = cfg["limit"] * cfg["ms"] + 10 * cfg["ms"]
        df = fetch_klines_range(sym, tf, start_ms - buf_ms, end_ms)
        if df is not None:
            bundle[tf] = df
    return sym, bundle


def check_btc_at_time(btc_bundle, eval_ms):
    df1 = btc_bundle.get("1h")
    df4 = btc_bundle.get("4h")
    if df1 is None or df4 is None:
        return True

    idx1 = int(np.searchsorted(df1["close_time"].values, eval_ms, side="right")) - 1
    idx4 = int(np.searchsorted(df4["close_time"].values, eval_ms, side="right")) - 1
    if idx1 < 3 or idx4 < 1:
        return True

    c1_now = df1["close"].iloc[idx1]
    c1_prev = df1["close"].iloc[idx1 - 1]
    o1_now = df1["open"].iloc[idx1]
    ema1 = df1["ema20"].iloc[idx1]

    chg_1h = (c1_now - o1_now) / o1_now * 100.0
    chg_2h = (c1_now - df1["close"].iloc[idx1 - 2]) / df1["close"].iloc[idx1 - 2] * 100.0

    c4_now = df4["close"].iloc[idx4]
    o4_now = df4["open"].iloc[idx4]
    chg_4h = (c4_now - o4_now) / o4_now * 100.0

    if chg_1h <= -1.5 or chg_2h <= -2.2 or chg_4h <= -2.5:
        return False
    if c1_now < ema1 * 0.985 and c1_now < c1_prev:
        return False
    return True


def evaluate_slice(coin, tf, cfg, df, end_idx):
    limit = cfg["limit"]
    start_idx = max(0, end_idx - limit)
    n = end_idx - start_idx
    if n < 80:
        return None

    x_last = end_idx - 1
    curr_rsi = float(df["rsi14"].iloc[x_last])
    if curr_rsi > MAX_RSI:
        return None

    opens = df["open"].values[start_idx:end_idx]
    highs = df["high"].values[start_idx:end_idx]
    lows = df["low"].values[start_idx:end_idx]
    closes = df["close"].values[start_idx:end_idx]
    vols = df["volume"].values[start_idx:end_idx]
    vol_ma = df["vol_ma20"].values[start_idx:end_idx]
    wick_ratio = df["wick_ratio"].values[start_idx:end_idx]

    curr_price = closes[-1]
    recent_low = float(min(lows[-1], lows[-2]))
    struct_sl = recent_low * 0.997
    sl_dist_pct = (curr_price - struct_sl) / curr_price * 100.0
    if not (MIN_SL_PCT <= sl_dist_pct <= MAX_SL_PCT):
        return None

    # 마지막 캔들 반등/방어 사전 필터 (연산 속도 최적화)
    o_now, h_now, l_now, c_now = opens[-1], highs[-1], lows[-1], closes[-1]
    v_now, v_ma_now = vols[-1], vol_ma[-1]
    is_bullish = c_now > o_now
    if not is_bullish and not np.isnan(v_ma_now) and v_now > v_ma_now * 1.3:
        return None

    c_range = h_now - l_now
    l_wick_ratio = ((min(o_now, c_now) - l_now) / c_range) if c_range > 0 else 0.0
    c_pos = ((c_now - l_now) / c_range) if c_range > 0 else 0.5
    is_hammer = (l_wick_ratio >= 0.45) and (c_pos >= 0.55) and (c_now >= closes[-2] * 0.997)
    if not (is_bullish or is_hammer):
        return None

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

    for lv in LEVELS:
        lv_price = line0_now + lv * H_val
        lv_price_prev = line0_prev + lv * H_val
        if lv_price <= 0:
            continue

        dist_pct = (curr_price - lv_price) / lv_price * 100.0
        if not (ENTRY_MIN_PCT <= dist_pct <= ENTRY_MAX_PCT):
            continue

        if not (lows[-1] <= lv_price * 1.003 or lows[-2] <= lv_price_prev * 1.003):
            continue

        recent_line = (y1 + slope * (recent_idx - x1)) + lv * H_val
        if not np.any(closes[recent_idx] > recent_line * 1.005):
            continue

        tp1_price = curr_price * (1.0 + TP1_PCT / 100.0)
        tp2_price = line0_now + (lv + 0.5) * H_val
        tp3_price = line0_now + (lv + 1.0) * H_val

        upside2_pct = (tp2_price - curr_price) / curr_price * 100.0
        if upside2_pct < MIN_UPSIDE_PCT:
            continue

        rr_ratio = upside2_pct / sl_dist_pct
        score = rr_ratio - abs(dist_pct) + (0.5 if lv in KEY_LEVELS else 0.0)
        if curr_rsi <= 42.0:
            score += 0.5

        if score > best_score:
            best_score = score
            best_match = (lv, curr_price, struct_sl, sl_dist_pct, tp1_price, tp2_price, tp3_price)

    if best_match is None:
        return None

    lv, entry_p, sl_p, sl_pct, tp1_p, tp2_p, tp3_p = best_match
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
        "tp3": tp3_p,
        "score": best_score,
    }


def step_position(pos, bar_low, bar_high, exit_time_str):
    entry = pos["entry"]

    def calc_roe(exit_p, weight):
        raw_pct = (exit_p - entry) / entry * 100.0
        net_roe = (raw_pct - ROUND_TRIP_FEE_PCT) * LEVERAGE
        return net_roe * weight

    # 보수적 판정: 동일 캔들에서 SL과 TP 동시 터치 시 SL 우선
    if pos["stage"] == 0:
        if bar_low <= pos["sl"]:
            pos["realized_roe"] += calc_roe(pos["sl"], 1.0)
            pos["rem"] = 0.0
            pos["outcome"] = "SL손절"
            pos["exit_time"] = exit_time_str
            return True

        if bar_high >= pos["tp1"]:
            pos["realized_roe"] += calc_roe(pos["tp1"], 0.5)
            pos["rem"] = 0.5
            pos["sl"] = entry * 1.001  # 본절 스탑 이동
            pos["stage"] = 1

    if pos["stage"] == 1:
        if bar_low <= pos["sl"]:
            pos["realized_roe"] += calc_roe(pos["sl"], 0.5)
            pos["rem"] = 0.0
            pos["outcome"] = "TP1후 본절"
            pos["exit_time"] = exit_time_str
            return True

        if bar_high >= pos["tp2"]:
            pos["realized_roe"] += calc_roe(pos["tp2"], 0.3)
            pos["rem"] = 0.2
            pos["sl"] = pos["tp1"]
            pos["stage"] = 2

    if pos["stage"] == 2:
        if bar_low <= pos["sl"]:
            pos["realized_roe"] += calc_roe(pos["sl"], 0.2)
            pos["rem"] = 0.0
            pos["outcome"] = "TP2후 익절"
            pos["exit_time"] = exit_time_str
            return True

        if bar_high >= pos["tp3"]:
            pos["realized_roe"] += calc_roe(pos["tp3"], 0.2)
            pos["rem"] = 0.0
            pos["outcome"] = "TP3완주"
            pos["exit_time"] = exit_time_str
            return True

    return False


def make_equity_chart(closed_trades, start_str, end_str):
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    xs = [0]
    ys = [0.0]
    cum = 0.0
    for idx, t in enumerate(closed_trades, start=1):
        cum += t["seed_pnl_pct"]
        xs.append(idx)
        ys.append(cum)

    color = "#00c853" if cum >= 0 else "#ff1744"
    ax.plot(xs, ys, marker="o", markersize=4, linewidth=2.0, color=color)
    ax.axhline(0, color="#666666", linestyle="--", linewidth=1.0)
    ax.fill_between(xs, ys, 0, color=color, alpha=0.12)
    ax.set_title(f"30x Backtest Cumulative Seed PnL ({start_str} ~ {end_str}) | Final: {cum:+.2f}%")
    ax.set_xlabel("Trade Number")
    ax.set_ylabel("Cumulative Seed Return (%)")
    ax.grid(True, alpha=0.3)

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png", dpi=130)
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
            if b:
                bundles[sym] = b

    btc_bundle = bundles.get("BTCUSDT", {})
    ref_1h = btc_bundle.get("1h")
    if ref_1h is None:
        raise RuntimeError("BTC 1H 과거 데이터 조회 실패")

    sim_mask = (ref_1h["close_time"] >= start_ms) & (ref_1h["close_time"] <= end_ms)
    eval_times = ref_1h.loc[sim_mask, "close_time"].tolist()

    open_positions = {}
    closed_trades = []
    last_eval_idx = {(sym, tf): -1 for sym in bundles for tf in TIMEFRAMES}

    for eval_ms in eval_times:
        dt_kst = datetime.fromtimestamp(eval_ms / 1000.0, tz=KST)
        time_str = dt_kst.strftime("%m/%d %H:%M")

        # 1. 보유 포지션 청산/익절 갱신 (방금 마감된 1H 캔들 기준)
        finished_syms = []
        for sym, pos in open_positions.items():
            df1 = bundles.get(sym, {}).get("1h")
            if df1 is None:
                continue
            b_idx = int(np.searchsorted(df1["close_time"].values, eval_ms, side="right")) - 1
            if b_idx < 0 or df1["close_time"].iloc[b_idx] != eval_ms:
                continue
            bar_low = float(df1["low"].iloc[b_idx])
            bar_high = float(df1["high"].iloc[b_idx])
            if step_position(pos, bar_low, bar_high, time_str):
                pos["seed_pnl_pct"] = pos["realized_roe"] * (SEED_ALLOC_PCT / 100.0)
                closed_trades.append(pos)
                finished_syms.append(sym)

        for sym in finished_syms:
            del open_positions[sym]

        # 2. 신규 시그널 스캔 (BTC 시장 필터 통과 시)
        if not check_btc_at_time(btc_bundle, eval_ms):
            continue

        candidates = []
        for c in coins:
            sym = c["symbol"]
            if sym in open_positions or sym not in bundles:
                continue

            for tf, cfg in TIMEFRAMES.items():
                df = bundles[sym].get(tf)
                if df is None:
                    continue
                idx = int(np.searchsorted(df["close_time"].values, eval_ms, side="right")) - 1
                if idx < 80 or idx == last_eval_idx[(sym, tf)]:
                    continue
                last_eval_idx[(sym, tf)] = idx

                sig = evaluate_slice(c, tf, cfg, df, idx + 1)
                if sig is not None:
                    candidates.append(sig)

        # 동일 시점 복수 타임프레임 포착 시 최고 점수 1개 선택
        best_by_sym = {}
        for sig in candidates:
            s = sig["symbol"]
            if s not in best_by_sym or sig["score"] > best_by_sym[s]["score"]:
                best_by_sym[s] = sig

        for sym, sig in sorted(best_by_sym.items(), key=lambda x: x[1]["score"], reverse=True):
            open_positions[sym] = {
                "symbol": sym,
                "rank": sig["rank"],
                "tf": sig["tf"],
                "lv": sig["lv"],
                "entry_time": time_str,
                "exit_time": "-",
                "entry": sig["entry"],
                "sl": sig["sl"],
                "tp1": sig["tp1"],
                "tp2": sig["tp2"],
                "tp3": sig["tp3"],
                "stage": 0,
                "rem": 1.0,
                "realized_roe": 0.0,
                "seed_pnl_pct": 0.0,
                "outcome": "보유중",
            }

    # 미청산 잔여 포지션 현재가 기준 평가
    last_ms = eval_times[-1]
    last_time_str = datetime.fromtimestamp(last_ms / 1000.0, tz=KST).strftime("%m/%d %H:%M")
    for sym, pos in list(open_positions.items()):
        df1 = bundles.get(sym, {}).get("1h")
        if df1 is not None:
            cur_p = float(df1["close"].iloc[-1])
            raw_pct = (cur_p - pos["entry"]) / pos["entry"] * 100.0
            net_roe = (raw_pct - ROUND_TRIP_FEE_PCT) * LEVERAGE
            pos["realized_roe"] += net_roe * pos["rem"]
        pos["seed_pnl_pct"] = pos["realized_roe"] * (SEED_ALLOC_PCT / 100.0)
        pos["outcome"] = "진행중(평가)"
        pos["exit_time"] = last_time_str
        closed_trades.append(pos)

    elapsed = round(time.time() - t0, 1)
    end_kst_str = datetime.fromtimestamp(last_ms / 1000.0, tz=KST).strftime("%Y-%m-%d %H:%M")

    if not closed_trades:
        send_telegram_text(
            f"📊 <b>1개월 백테스트 결과 ({elapsed}초)</b>\n"
            f"• 기간: {START_KST_STR} ~ {end_kst_str}\n"
            f"• 조건을 모두 통과한 진입 거래가 0건입니다."
        )
        return

    wins = [t for t in closed_trades if t["realized_roe"] > 0]
    losses = [t for t in closed_trades if t["realized_roe"] <= 0]
    win_rate = len(wins) / len(closed_trades) * 100.0
    total_seed_pnl = sum(t["seed_pnl_pct"] for t in closed_trades)
    avg_win_roe = np.mean([t["realized_roe"] for t in wins]) if wins else 0.0
    avg_loss_roe = np.mean([t["realized_roe"] for t in losses]) if losses else 0.0

    # 최대 낙폭(MDD, 전체 시드 대비 %)
    cum, peak, mdd = 0.0, 0.0, 0.0
    for t in closed_trades:
        cum += t["seed_pnl_pct"]
        peak = max(peak, cum)
        mdd = min(mdd, cum - peak)

    lines = [
        f"📊 <b>30배율 실전 로직 1개월 백테스트 ({elapsed}초)</b>",
        f"• 검증 기간: <code>2026-11-11 08:00</code> ~ <code>{end_kst_str}</code> (KST)",
        f"• 시드 규칙: 건당 시드 {SEED_ALLOC_PCT}% · {LEVERAGE}배 격리 · 수수료 반영",
        "",
        f"🏆 <b>[종합 성과 요약]</b>",
        f"• 총 거래 횟수: <b>{len(closed_trades)}회</b> (익절/본절 {len(wins)}회 / 손절 {len(losses)}회)",
        f"• 승률: <b>{win_rate:.1f}%</b>",
        f"• 평균 익절 ROE: <b>+{avg_win_roe:.1f}%</b> / 평균 손절 ROE: <b>{avg_loss_roe:.1f}%</b>",
        f"• 최대 낙폭(MDD): <b>{mdd:.2f}%</b> (전체 시드 기준)",
        f"• <b>최종 누적 시드 수익률: {total_seed_pnl:+.2f}%</b>",
        "",
        f"📝 <b>[전체 거래 상세 내역]</b>"
    ]

    for idx, t in enumerate(closed_trades, start=1):
        icon = "🟢" if t["realized_roe"] > 0 else "🔴"
        lines.append(
            f"{idx}. {icon} <b>{t['symbol']}</b> [{t['tf']}·{t['lv']}선] "
            f"({t['entry_time']}→{t['exit_time']}) | "
            f"<b>{t['outcome']}</b> | ROE <b>{t['realized_roe']:+.1f}%</b> (시드 {t['seed_pnl_pct']:+.2f}%)"
        )

    send_telegram_text("\n".join(lines))

    chart_buf = make_equity_chart(closed_trades, "11/11 08:00", end_kst_str[5:])
    send_telegram_photo(
        chart_buf,
        f"📈 <b>누적 시드 수익률 곡선</b> (총 {len(closed_trades)}거래 / 최종 <b>{total_seed_pnl:+.2f}%</b>)"
    )


if __name__ == "__main__":
    main()
