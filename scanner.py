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
# [실전 텔레그램 알림봇 v8-LONG 설정] 1년 백테스트 검증 모델 (승률 52.6%)
# ==========================================
MAX_COINS = 80
LEVERAGE = 30
ROUND_TRIP_FEE_PCT = 0.08       # 왕복 수수료 (0.08% -> 30배 ROE -2.4%)

# [자금 관리] 건당 손절 시 시드의 2.5% 손실 고정 (증거금 상한 15%)
# ※ 수익 극대화(공격형) 운용 시 RISK_PER_TRADE_PCT = 5.0, MAX_MARGIN_ALLOC_PCT = 25.0 으로 변경
RISK_PER_TRADE_PCT = 2.5        # 1회 최대 손실 허용치 (시드 대비 2.5%)
MAX_MARGIN_ALLOC_PCT = 15.0     # 1회 최대 증거금 투입 상한 (시드 대비 15.0%)
MAX_ALERTS_PER_RUN = 2          # 1회 스캔당 최대 발송 알림 수 (최대 동시 보유 2종목 기준)

# [15m 스나이퍼 전용 파라미터]
CFG_15M = {"limit": 300, "swing": 5, "min_gap": 20, "max_drop": 0.25, "max_sl": 1.4}
MAX_CANDLE_AGE_MIN = 18         # 마감 후 18분 이내 신규 캔들만 알림 (중복 발송 방지)

VOL_MULT = 1.0
ALLOW_WICK_PCT = 1.5
MAX_SPIKE_WICK = 0.08

# [40 / 35 / 25 분할 익절 & 손익비 설정]
MIN_SL_PCT = 0.45               # 최소 손절폭 (0.45% 미만 노이즈 차단)
TP1_RR_MULT = 1.5               # TP1 = 손절폭의 1.5배 (40% 익절 + 본절 이동)
MIN_TP1_PCT = 1.8               # TP1 최소 목표폭 (+1.8% -> 30배 +54% ROE)
TP2_RR_MULT = 2.8               # TP2 = 손절폭의 2.8배 (35% 추가 익절)
MIN_TP2_PCT = 3.0               # TP2 최소 목표폭 (+3.0% -> 30배 +90% ROE)
TRAIL_PCT = 1.5                 # 잔여 25% 물량 고점 대비 -1.5% 트레일링 스탑

ENTRY_TOL_NEAR = 0.35           # 지지선 아래 꼬리 허용 (-0.35%)
ENTRY_TOL_FAR = 0.20            # 지지선 위 진입 허용 (+0.20%)
MAX_RSI = 54.0                  # 눌림목 구간만 허용
ENTRY_LEVELS = [0.0, 1.0, 2.0]  # 핵심 정수 레벨 전용
# ==========================================

TOKEN = (os.environ.get("TELEGRAM_TOKEN") or "").strip()
CHAT_ID = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
KST = timezone(timedelta(hours=9))

session = requests.Session()
adapter = HTTPAdapter(pool_connections=25, pool_maxsize=25)
session.mount("https://", adapter)


def fmt_price(p):
    if p >= 100:
        return f"{p:,.2f}"
    if p >= 10:
        return f"{p:,.3f}"
    if p >= 1:
        return f"{p:,.4f}"
    if p >= 0.01:
        return f"{p:,.5f}"
    return f"{p:,.6f}"


def send_telegram_photo(img_buf, caption):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    files = {"photo": ("signal_v8_long.png", img_buf, "image/png")}
    data = {"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"}
    resp = session.post(url, files=files, data=data, timeout=15)
    resp.raise_for_status()


def fetch_klines_live(symbol, interval, limit, now_ms):
    url = "https://data-api.binance.vision/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit + 5}
    res = session.get(url, params=params, timeout=(4, 8))
    if res.status_code != 200:
        return None
    rows = res.json()
    if not rows or len(rows) < 60:
        return None

    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"
    ])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["open_time"] = df["open_time"].astype(np.int64)
    df["close_time"] = df["close_time"].astype(np.int64)

    # 현재 진행 중인 미마감 봉을 제외하고 완전 마감된 봉만 사용
    df = df[df["close_time"] <= now_ms].sort_values("open_time").reset_index(drop=True)
    if len(df) < 60:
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
    df["up_wick_ratio"] = (df["high"].values - body_top) / np.where(body_top > 0, body_top, 1.0)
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
                "base": base,
                "rank": rank,
                "is_top30": rank <= 30,
            })
            if len(matched) >= max_coins:
                break
    return matched


def fetch_symbol_bundle(args):
    coin, now_ms = args
    sym = coin["symbol"]

    df_15m = fetch_klines_live(sym, "15m", CFG_15M["limit"], now_ms)
    if df_15m is None:
        return sym, None

    df_1h = fetch_klines_live(sym, "1h", 70, now_ms)
    df_4h = fetch_klines_live(sym, "4h", 70, now_ms)
    if df_1h is None or df_4h is None:
        return sym, None

    return sym, {"15m": df_15m, "1h": df_1h, "4h": df_4h}


def check_btc_long_regime(btc_bundle):
    df1 = btc_bundle.get("1h")
    df4 = btc_bundle.get("4h")
    if df1 is None or df4 is None or len(df1) < 21 or len(df4) < 51:
        return False, "BTC 데이터 부족"

    c1_now = float(df1["close"].iloc[-1])
    o1_now = float(df1["open"].iloc[-1])
    ema1 = float(df1["ema20"].iloc[-1])
    chg_1h = (c1_now - o1_now) / o1_now * 100.0
    chg_2h = (c1_now - float(df1["close"].iloc[-3])) / float(df1["close"].iloc[-3]) * 100.0

    c4_now = float(df4["close"].iloc[-1])
    o4_now = float(df4["open"].iloc[-1])
    ema20_4 = float(df4["ema20"].iloc[-1])
    ema50_4 = float(df4["ema50"].iloc[-1])
    chg_4h = (c4_now - o4_now) / o4_now * 100.0

    if not (c4_now > ema20_4 and ema20_4 > ema50_4):
        return False, "BTC 4H 상승 정배열 미충족 (하락/횡보장 차단)"
    if c1_now < ema1 * 0.992:
        return False, "BTC 1H EMA20 하회"
    if chg_1h <= -1.0 or chg_2h <= -1.5 or chg_4h <= -1.8:
        return False, f"BTC 단기 급락 감지 (1H {chg_1h:+.2f}% / 4H {chg_4h:+.2f}%)"

    return True, "BTC 4H 상승 정배열 정상"


def evaluate_15m_long(coin, bundle, now_ms):
    df = bundle["15m"]
    df1 = bundle["1h"]
    df4 = bundle["4h"]

    # 1. 직전 마감 15분봉이 방금 완성된 캔들(18분 이내)인지 확인해 중복 알림 방지
    last_close_ms = int(df["close_time"].iloc[-1])
    if (now_ms - last_close_ms) > MAX_CANDLE_AGE_MIN * 60_000:
        return None

    # 2. 개별 코인 상위 타임프레임(1H & 4H) 상승 정배열 검증
    if len(df1) < 21 or len(df4) < 51:
        return None
    if float(df1["close"].iloc[-1]) < float(df1["ema20"].iloc[-1]):
        return None

    c4 = float(df4["close"].iloc[-1])
    ema20_4 = float(df4["ema20"].iloc[-1])
    ema50_4 = float(df4["ema50"].iloc[-1])
    if not (c4 > ema20_4 and ema20_4 > ema50_4):
        return None

    # 3. 15분봉 마감 캔들 반등 트리거 & RSI/거래량/손절폭 사전 검증
    df_win = df.tail(CFG_15M["limit"]).reset_index(drop=True)
    n = len(df_win)
    if n < 85:
        return None

    o_now = float(df_win["open"].iloc[-1])
    h_now = float(df_win["high"].iloc[-1])
    l_now = float(df_win["low"].iloc[-1])
    c_now = float(df_win["close"].iloc[-1])
    c_prev = float(df_win["close"].iloc[-2])
    v_now = float(df_win["volume"].iloc[-1])
    v_ma = float(df_win["vol_ma20"].iloc[-1]) if not np.isnan(df_win["vol_ma20"].iloc[-1]) else np.nan
    curr_rsi = float(df_win["rsi14"].iloc[-1])

    if curr_rsi > MAX_RSI:
        return None

    body_pct = (c_now - o_now) / o_now * 100.0 if o_now > 0 else 0.0
    c_range = h_now - l_now
    body_bot = min(o_now, c_now)
    l_wick_pct = ((body_bot - l_now) / c_range) if c_range > 0 else 0.0
    c_pos = ((c_now - l_now) / c_range) if c_range > 0 else 0.5

    strong_bull = (body_pct >= 0.35) and (c_pos >= 0.62)
    strong_hammer = (l_wick_pct >= 0.52) and (c_pos >= 0.68) and (c_now >= c_prev * 0.998)
    if not (strong_bull or strong_hammer):
        return None
    if not (np.isnan(v_ma) or strong_bull or v_now <= v_ma * 1.35):
        return None

    highs = df_win["high"].values
    lows = df_win["low"].values
    closes = df_win["close"].values
    vols = df_win["volume"].values
    vol_ma = df_win["vol_ma20"].values
    up_wick = df_win["up_wick_ratio"].values

    recent_low = float(np.min(lows[-3:]))
    struct_sl = recent_low * 0.9965
    sl_dist_pct = (c_now - struct_sl) / c_now * 100.0
    if not (MIN_SL_PCT <= sl_dist_pct <= CFG_15M["max_sl"]):
        return None

    # 4. 피보나치 채널 스윙 작도
    swing_order = CFG_15M["swing"]
    min_gap = CFG_15M["min_gap"]
    max_drop = CFG_15M["max_drop"]

    rolling_max = pd.Series(highs).rolling(window=swing_order * 2 + 1, center=True).max().values
    swing_hi = np.where(highs == rolling_max)[0].tolist()

    early_hi = [i for i in swing_hi if swing_order <= i <= int(n * 0.55) and up_wick[i] <= MAX_SPIKE_WICK]
    if not early_hi:
        return None
    x1 = max(early_hi, key=lambda i: highs[i])
    y1 = float(highs[x1])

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
    y2 = float(highs[x2])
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
    y3 = float(highs[x3])
    H_val = float(heights[b_idx])

    w_ratio = (y3 - (y1 + slope * (x3 - x1))) / y3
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
        if not (lows[-1] <= lv_p * 1.0025 or lows[-2] <= lv_pp * 1.0025):
            continue
        if not np.any(closes[rec] > ((y1 + slope * (rec - x1)) + lv * H_val) * 1.004):
            continue

        tp1_pct = max(MIN_TP1_PCT, sl_dist_pct * TP1_RR_MULT)
        ch_tp2_p = l0_now + (lv + 0.5) * H_val
        ch_up = (ch_tp2_p - c_now) / c_now * 100.0
        if ch_up < MIN_TP2_PCT:
            continue
        tp2_pct = min(ch_up, max(MIN_TP2_PCT, sl_dist_pct * TP2_RR_MULT))

        sl_roe = (sl_dist_pct + ROUND_TRIP_FEE_PCT) * LEVERAGE
        alloc_pct = min(MAX_MARGIN_ALLOC_PCT, (RISK_PER_TRADE_PCT / sl_roe) * 100.0)
        rr = tp2_pct / sl_dist_pct

        score = rr - abs(dist_pct) * 2.0 + (0.6 if lv == 0.0 else 0.3)
        if curr_rsi <= 40.0:
            score += 0.5
        if coin["is_top30"]:
            score += 0.3

        if score > best_score:
            best_score = score
            candle_dt = datetime.fromtimestamp(last_close_ms / 1000.0, tz=KST).strftime("%m/%d %H:%M")
            best_sig = {
                "symbol": coin["symbol"],
                "base": coin["base"],
                "rank": coin["rank"],
                "lv": lv,
                "lv_price": lv_p,
                "dist_pct": dist_pct,
                "rsi": curr_rsi,
                "trigger": "강한양봉" if strong_bull else "아래꼬리망치",
                "candle_time": candle_dt,
                "entry": c_now,
                "sl": struct_sl,
                "sl_pct": sl_dist_pct,
                "sl_roe": sl_roe,
                "tp1": c_now * (1.0 + tp1_pct / 100.0),
                "tp1_pct": tp1_pct,
                "tp1_roe": (tp1_pct - ROUND_TRIP_FEE_PCT) * LEVERAGE,
                "tp2": c_now * (1.0 + tp2_pct / 100.0),
                "tp2_pct": tp2_pct,
                "tp2_roe": (tp2_pct - ROUND_TRIP_FEE_PCT) * LEVERAGE,
                "be_price": c_now * 1.0020,
                "alloc_pct": alloc_pct,
                "score": score,
                "df_win": df_win,
                "x1": x1, "y1": y1,
                "x2": x2, "y2": y2,
                "x3": x3, "y3": y3,
                "slope": slope,
                "H_val": H_val,
            }

    return best_sig


def make_signal_chart(sig):
    df = sig["df_win"]
    n = len(df)
    view_start = max(0, min(sig["x1"] - 10, n - 110))
    xs = np.arange(view_start, n)
    closes = df["close"].values[view_start:n]
    highs = df["high"].values[view_start:n]
    lows = df["low"].values[view_start:n]

    fig, ax = plt.subplots(figsize=(10.5, 5.4))

    # 캔들 고저 범위 및 종가 라인 표시
    ax.vlines(xs, lows, highs, color="#90a4ae", linewidth=0.9, alpha=0.7)
    ax.plot(xs, closes, color="#263238", linewidth=1.4, label="15m Close")

    # 피보나치 채널 레벨 (0.0, 1.0, 2.0) 작도
    line0 = sig["y1"] + sig["slope"] * (xs - sig["x1"])
    for lv, col, ls in [(0.0, "#1e88e5", "-"), (1.0, "#8e24aa", "--"), (2.0, "#fb8c00", ":")]:
        lw = 2.0 if lv == sig["lv"] else 1.1
        ax.plot(xs, line0 + lv * sig["H_val"], color=col, linestyle=ls, linewidth=lw, label=f"Fib {lv:.1f} Line")

    # 스윙 기준점 (x1, x2, x3) 강조
    ax.scatter([sig["x1"], sig["x2"]], [sig["y1"], sig["y2"]], color="#1e88e5", s=45, zorder=5)
    ax.scatter([sig["x3"]], [sig["y3"]], color="#8e24aa", s=50, zorder=5)

    # 진입 / 손절 / 익절 가격선
    x_right = n - 1
    ax.axhline(sig["entry"], color="#2e7d32", linestyle="-.", linewidth=1.2, label=f"Entry {fmt_price(sig['entry'])}")
    ax.axhline(sig["tp1"], color="#00acc1", linestyle="--", linewidth=1.1, label=f"TP1 (40%) {fmt_price(sig['tp1'])}")
    ax.axhline(sig["tp2"], color="#00897b", linestyle="--", linewidth=1.1, label=f"TP2 (35%) {fmt_price(sig['tp2'])}")
    ax.axhline(sig["sl"], color="#e53935", linestyle="--", linewidth=1.2, label=f"SL {fmt_price(sig['sl'])}")
    ax.scatter([x_right], [sig["entry"]], color="#00c853", s=85, zorder=6)

    ax.set_title(
        f"{sig['symbol']} [15m LONG · Fib {sig['lv']:.1f}선] | {sig['candle_time']} KST | Alloc {sig['alloc_pct']:.1f}% (30x)"
    )
    ax.set_ylabel("Price (USDT)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8, ncol=2)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def main():
    if not TOKEN or not CHAT_ID:
        raise RuntimeError("Telegram Secrets(TELEGRAM_TOKEN, TELEGRAM_CHAT_ID) 설정이 필요합니다.")

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    coins = get_top_matched_symbols(MAX_COINS)
    coin_map = {c["symbol"]: c for c in coins}

    fetch_args = [(c, now_ms) for c in coins]
    if "BTCUSDT" not in coin_map:
        fetch_args.append(({"symbol": "BTCUSDT", "base": "BTC", "rank": 1, "is_top30": True}, now_ms))

    bundles = {}
    with ThreadPoolExecutor(max_workers=20) as executor:
        for sym, b in executor.map(fetch_symbol_bundle, fetch_args):
            if b is not None:
                bundles[sym] = b

    btc_bundle = bundles.get("BTCUSDT", {})
    btc_ok, btc_status = check_btc_long_regime(btc_bundle)
    print(f"[BTC Filter] {btc_ok} - {btc_status}")
    if not btc_ok:
        return

    signals = []
    for c in coins:
        sym = c["symbol"]
        if sym not in bundles:
            continue
        sig = evaluate_15m_long(c, bundles[sym], now_ms)
        if sig is not None:
            signals.append(sig)

    print(f"[Scan Complete] Detected signals: {len(signals)}")
    if not signals:
        return

    signals.sort(key=lambda x: x["score"], reverse=True)
    for sig in signals[:MAX_ALERTS_PER_RUN]:
        caption = (
            f"🚀 <b>[v8-LONG 타점 포착] {sig['symbol']}</b> (업비트 {sig['rank']}위)\n"
            f"• 기준봉: <code>15분봉</code> ({sig['candle_time']} KST 마감 · {sig['trigger']})\n"
            f"• 채널 위치: <b>{sig['lv']:.1f}선 지지</b> ({fmt_price(sig['lv_price'])} / 이격 {sig['dist_pct']:+.2f}% · RSI {sig['rsi']:.1f})\n"
            f"• 권장 비중: <b>30배 격리 · 총시드의 {sig['alloc_pct']:.1f}%</b> (손절 시 계좌 -{RISK_PER_TRADE_PCT:.1f}%)\n\n"
            f"🎯 <b>[주문 가이드 (40 / 35 / 25 분할익절)]</b>\n"
            f"• 진입가: <code>{fmt_price(sig['entry'])}</code>\n"
            f"• <b>손절(SL):</b> <code>{fmt_price(sig['sl'])}</code> (-{sig['sl_pct']:.2f}% / ROE -{sig['sl_roe']:.1f}%)\n"
            f"• <b>1차 익절(40%):</b> <code>{fmt_price(sig['tp1'])}</code> (+{sig['tp1_pct']:.2f}% / ROE +{sig['tp1_roe']:.1f}%)\n"
            f"  └ 체결 즉시 SL을 본절가(<code>{fmt_price(sig['be_price'])}</code>)로 이동\n"
            f"• <b>2차 익절(35%):</b> <code>{fmt_price(sig['tp2'])}</code> (+{sig['tp2_pct']:.2f}% / ROE +{sig['tp2_roe']:.1f}%)\n"
            f"• <b>잔여 물량(25%):</b> 고점 대비 <code>-{TRAIL_PCT:.1f}%</code> 트레일링 스탑"
        )
        chart_buf = make_signal_chart(sig)
        send_telegram_photo(chart_buf, caption)
        time.sleep(0.5)


if __name__ == "__main__":
    main()
