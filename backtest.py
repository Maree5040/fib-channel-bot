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
# [코인 5년 백테스트 v13 설정] 1H 등간격 평행채널 + 칼손절 + 안3 분할익절(50/30/20)
# ==========================================
START_KST_STR = "2021-12-11 08:00:00"
MAX_COINS = 80                  # 업비트·바이낸스 공통 상위 80개 종목 5년 전체 검증
LEVERAGE = 10                   # 단기 채널 스윙 기준 10배율
ROUND_TRIP_FEE_PCT = 0.08       # 왕복 수수료 (0.08% -> 10배 ROE -0.8%)

# [자금 관리] 고빈도 단기 채널 기준 건당 리스크 1.0% 고정
RISK_PER_TRADE_PCT = 1.0        # 1회 최대 손실 허용치 (시드 대비 1.0%)
MAX_MARGIN_ALLOC_PCT = 25.0     # 1회 최대 증거금 투입 상한 (시드 대비 25.0%)

# [포트폴리오 & 서킷 브레이커]
MAX_OPEN_POSITIONS = 3          # 최대 동시 보유 3종목 (총 증거금 75% 이내)
MIN_ENTRY_GAP_HOURS = 1         # 신규 진입 후 최소 1시간 간격
COOLDOWN_HOURS = 12             # 동일 종목 청산 후 12시간 재진입 금지
STREAK_LIMIT = 3                # 48시간 내 3연속 칼손절 시
PAUSE_HOURS_ON_STREAK = 24      # 24시간 매매 중단

# [등간격 채널 작도 파라미터]
LOOKBACK_BARS = 160             # 1H 기준 작도 캔들 수
SWING_ORDER = 4                 # 스윙 고저점 판별 폭 (좌우 4봉)
MIN_CH_WIDTH_PCT = 3.0          # 최소 채널 폭 (3.0% 미만 좁은 횡보 제외)
MAX_CH_WIDTH_PCT = 24.0         # 최대 채널 폭 (24.0% 초과 제외)
TOUCH_TOL_NEAR_PCT = 0.45       # 지지선 하단 허용 오차 (-0.45%)
TOUCH_TOL_FAR_PCT = 0.55        # 지지선 상단 허용 오차 (+0.55%)
MAX_RSI_SUPPORT = 55.0          # 눌림목 구간만 허용

# [칼손절 & 안 3 분할익절(50% / 30% / 20%) 파라미터]
SL_BELOW_LINE_PCT = 0.55        # 지지선 하단 -0.55% 이탈 시 칼손절
SL_LOW_BUFFER_PCT = 0.20        # 직전 2봉 저점 -0.20% 하향 시 칼손절
MIN_SL_PCT = 0.65               # 최소 손절폭 (1H 미세 노이즈 휩쏘 방지)
MAX_SL_PCT = 2.80               # 최대 손절폭 (칼손절 상한 2.8%)

TP1_CH_LEVEL = 0.50             # 1차 익절(50%): 채널 중단 0.50선 -> 즉시 본절 이동
TP2_CH_LEVEL = 0.88             # 2차 익절(30%): 채널 상단 직전 0.88선 -> 잔여 20% 바닥 0.5선 상향
MIN_TP1_RR = 1.15               # 0.5선만 찍어도 최소 +1.15R 이상 나오는 손익비만 진입
MIN_TP2_RR = 2.00               # 0.88선 기준 최소 +2.00R 이상 공간 확보 필수
ATR_TRAIL_MULT = 1.5            # 잔여 20% 물량 트레일링 폭 = 1.5 x ATR(14) (1.2%~3.5% 제한)

FILTER_1H_MS = 3600_000
FILTER_4H_MS = 14400_000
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
            "disable_web_page_preview": True,
        }
        resp = session.post(url, data=data, timeout=15)
        resp.raise_for_status()
        time.sleep(0.4)


def send_telegram_photo(img_buf, caption):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    files = {"photo": ("backtest_5y_v13_channel_tp3.png", img_buf, "image/png")}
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
            "limit": 1000,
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

    if len(all_rows) < 100:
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

    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    df["ema50"] = df["close"].ewm(span=50, adjust=False).mean()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi14"] = (100 - (100 / (1 + rs))).fillna(50.0)

    prev_close = df["close"].shift(1)
    tr = np.maximum(
        df["high"] - df["low"],
        np.maximum((df["high"] - prev_close).abs(), (df["low"] - prev_close).abs())
    )
    df["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    if is_1h:
        o_arr = df["open"].values
        h_arr = df["high"].values
        l_arr = df["low"].values
        c_arr = df["close"].values

        # 고속 스윙 마스크 사전 계산 (실제 탐지 시 현재봉 - SWING_ORDER 이전만 참조해 미래 참조 0%)
        w = SWING_ORDER * 2 + 1
        r_min = df["low"].rolling(window=w, center=True).min().values
        r_max = df["high"].rolling(window=w, center=True).max().values
        df["is_swing_lo"] = (l_arr == r_min)
        df["is_swing_hi"] = (h_arr == r_max)

        c_range = h_arr - l_arr
        body_bot = np.minimum(o_arr, c_arr)
        l_wick_pct = np.where(c_range > 0, (body_bot - l_arr) / c_range, 0.0)
        close_pos = np.where(c_range > 0, (c_arr - l_arr) / c_range, 0.0)
        body_pct = (c_arr - o_arr) / np.where(o_arr > 0, o_arr, 1.0) * 100.0

        # 지지선 반등 확인 캔들 (양봉 마감 또는 긴 아래꼬리 해머)
        bull_rebound = (body_pct >= 0.25) & (close_pos >= 0.58)
        hammer_rebound = (l_wick_pct >= 0.45) & (close_pos >= 0.62) & (c_arr >= o_arr * 0.998)
        df["pre_long"] = (df["rsi14"].values <= MAX_RSI_SUPPORT) & (bull_rebound | hammer_rebound)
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
            timeout=(4, 6),
        ).json()
        tickers.extend(res)

    tickers.sort(key=lambda x: x.get("acc_trade_price_24h", 0), reverse=True)

    bn_res = session.get(
        "https://data-api.binance.vision/api/v3/exchangeInfo",
        timeout=(4, 6),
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
        sym, "1h", start_ms - (LOOKBACK_BARS + 30) * FILTER_1H_MS, end_ms, is_1h=True
    )
    if df_1h is None:
        return sym, None

    df_4h = fetch_klines_range(sym, "4h", start_ms - 80 * FILTER_4H_MS, end_ms, is_1h=False)
    if df_4h is None:
        return sym, None

    # 개별 코인 4H 상승 추세(4H 종가 > 4H EMA50) 조건을 사전 결합
    ct_1h = df_1h["close_time"].values
    idx4 = np.searchsorted(df_4h["close_time"].values, ct_1h, side="right") - 1
    safe_idx4 = np.clip(idx4, 0, len(df_4h) - 1)
    ok_4h = (idx4 >= 50) & (df_4h["close"].values[safe_idx4] > df_4h["ema50"].values[safe_idx4])

    df_1h["pre_long"] = df_1h["pre_long"].values & ok_4h
    time_to_idx = {int(t): i for i, t in enumerate(ct_1h)}

    return sym, {
        "1h": df_1h,
        "4h": df_4h,
        "time_to_idx": time_to_idx,
        "highs": df_1h["high"].values,
        "lows": df_1h["low"].values,
        "closes": df_1h["close"].values,
        "rsi": df_1h["rsi14"].values,
        "atr": df_1h["atr14"].values,
        "sw_lo": df_1h["is_swing_lo"].values,
        "sw_hi": df_1h["is_swing_hi"].values,
    }


def precompute_btc_regime_mask(btc_bundle, eval_times):
    df1 = btc_bundle.get("1h")
    df4 = btc_bundle.get("4h")
    if df1 is None or df4 is None:
        return np.ones(len(eval_times), dtype=bool)

    ev_arr = np.array(eval_times, dtype=np.int64)
    idx1 = np.searchsorted(df1["close_time"].values, ev_arr, side="right") - 1
    idx4 = np.searchsorted(df4["close_time"].values, ev_arr, side="right") - 1

    s1 = np.clip(idx1, 1, len(df1) - 1)
    s4 = np.clip(idx4, 0, len(df4) - 1)

    c1 = df1["close"].values[s1]
    o1 = df1["open"].values[s1]
    chg_1h = (c1 - o1) / o1 * 100.0

    c4 = df4["close"].values[s4]
    o4 = df4["open"].values[s4]
    e50_4 = df4["ema50"].values[s4]
    chg_4h = (c4 - o4) / o4 * 100.0

    valid = (idx1 >= 20) & (idx4 >= 50)
    # BTC 4H EMA50 상회 + 급락 덤핑 방지 필터
    return valid & (c4 > e50_4) & (chg_1h > -1.5) & (chg_4h > -2.8)


def evaluate_1h_channel_tp3(coin, b_obj, end_idx):
    start_idx = end_idx - LOOKBACK_BARS
    if start_idx < 0:
        return None

    n = LOOKBACK_BARS
    highs = b_obj["highs"][start_idx:end_idx]
    lows = b_obj["lows"][start_idx:end_idx]
    closes = b_obj["closes"][start_idx:end_idx]
    sw_lo_mask = b_obj["sw_lo"][start_idx:end_idx]
    sw_hi_mask = b_obj["sw_hi"][start_idx:end_idx]

    c_now = float(closes[-1])
    curr_rsi = float(b_obj["rsi"][end_idx - 1])
    curr_atr = float(b_obj["atr"][end_idx - 1])
    if np.isnan(curr_atr) or curr_atr <= 0:
        return None

    # 미래 참조 방지를 위해 끝에서 SWING_ORDER 봉 이전 스윙만 확정 스윙으로 사용
    max_sw = n - 1 - SWING_ORDER
    swing_lo = np.where(sw_lo_mask)[0]
    swing_lo = swing_lo[(swing_lo >= SWING_ORDER) & (swing_lo <= max_sw)]
    swing_hi = np.where(sw_hi_mask)[0]
    swing_hi = swing_hi[(swing_hi >= SWING_ORDER) & (swing_hi <= max_sw)]

    low2 = float(min(lows[-1], lows[-2]))
    best_sig = None
    best_score = -999.0

    # -------------------------------------------------
    # 패턴 1: 상승 평행채널 0.0선(하단) 지지 + 칼손절 + 안3 분할익절
    # -------------------------------------------------
    early_lo = swing_lo[swing_lo <= int(n * 0.50)]
    if len(early_lo) > 0 and len(swing_hi) > 0:
        x1 = int(early_lo[np.argmin(lows[early_lo])])
        y1 = float(lows[x1])

        cand_x2 = swing_lo[(swing_lo >= x1 + 18) & (swing_lo <= n - 8)]
        for x2 in cand_x2:
            x2 = int(x2)
            y2 = float(lows[x2])
            if y2 <= y1:
                continue
            slope = (y2 - y1) / (x2 - x1)
            slope_pct_bar = (slope / y1) * 100.0
            if not (0.015 <= slope_pct_bar <= 0.45):
                continue

            span = np.arange(x1 + 1, n - 1)
            base_line = y1 + slope * (span - x1)
            if np.any(closes[span] < base_line * 0.990):
                continue

            hi_span = np.arange(x1 + 3, n - 3)
            if len(hi_span) < 10:
                continue
            H_val = float(np.max(highs[hi_span] - (y1 + slope * (hi_span - x1))))
            ch_w_pct = (H_val / c_now) * 100.0
            if not (MIN_CH_WIDTH_PCT <= ch_w_pct <= MAX_CH_WIDTH_PCT):
                continue

            sw_lo_post = swing_lo[swing_lo >= x1]
            bot_touches = int(np.sum(np.abs(lows[sw_lo_post] - (y1 + slope * (sw_lo_post - x1))) / lows[sw_lo_post] <= 0.008))
            sw_hi_post = swing_hi[swing_hi >= x1]
            top_touches = int(np.sum(np.abs(highs[sw_hi_post] - (y1 + slope * (sw_hi_post - x1) + H_val)) / highs[sw_hi_post] <= 0.010))
            if bot_touches < 2 or top_touches < 1:
                continue

            bot_now = y1 + slope * ((n - 1) - x1)
            dist_pct = (c_now - bot_now) / bot_now * 100.0
            if not (-TOUCH_TOL_NEAR_PCT <= dist_pct <= TOUCH_TOL_FAR_PCT):
                continue
            if not (lows[-1] <= bot_now * 1.0035 or lows[-2] <= (bot_now - slope) * 1.0035):
                continue

            strict_sl = min(
                bot_now * (1.0 - SL_BELOW_LINE_PCT / 100.0),
                low2 * (1.0 - SL_LOW_BUFFER_PCT / 100.0),
            )
            sl_pct = (c_now - strict_sl) / c_now * 100.0
            if not (MIN_SL_PCT <= sl_pct <= MAX_SL_PCT):
                continue

            tp1_p = bot_now + TP1_CH_LEVEL * H_val
            tp2_p = bot_now + TP2_CH_LEVEL * H_val
            tp1_pct = (tp1_p - c_now) / c_now * 100.0
            tp2_pct = (tp2_p - c_now) / c_now * 100.0
            if tp1_pct < sl_pct * MIN_TP1_RR or tp2_pct < sl_pct * MIN_TP2_RR:
                continue

            sl_roe = (sl_pct + ROUND_TRIP_FEE_PCT) * LEVERAGE
            alloc_pct = min(MAX_MARGIN_ALLOC_PCT, (RISK_PER_TRADE_PCT / sl_roe) * 100.0)
            score = (
                bot_touches * 1.1
                + top_touches * 1.1
                + (tp2_pct / sl_pct) * 0.4
                + (0.4 if coin["is_top30"] else 0.0)
                - abs(dist_pct) * 1.5
            )
            if score > best_score:
                best_score = score
                best_sig = {
                    "symbol": coin["symbol"],
                    "rank": coin["rank"],
                    "mode": "상승채널(0.0)",
                    "entry": c_now,
                    "sl": strict_sl,
                    "sl_pct": sl_pct,
                    "tp1": tp1_p,
                    "tp2": tp2_p,
                    "init_atr": curr_atr,
                    "alloc_pct": alloc_pct,
                    "score": score,
                }

    # -------------------------------------------------
    # 패턴 2: 하락 추세 돌파 피보나치 채널(0.0선 / 1.0선) + 칼손절 + 안3 분할익절
    # -------------------------------------------------
    early_hi = swing_hi[swing_hi <= int(n * 0.50)]
    if len(early_hi) > 0:
        x1 = int(early_hi[np.argmax(highs[early_hi])])
        y1 = float(highs[x1])

        cand_x2 = []
        for idx_hi in swing_hi[(swing_hi >= x1 + 16) & (swing_hi <= n - 14)]:
            idx_hi = int(idx_hi)
            if highs[idx_hi] >= y1:
                continue
            slope = (highs[idx_hi] - y1) / (idx_hi - x1)
            mid = np.arange(x1 + 1, idx_hi)
            if np.all(highs[mid] <= (y1 + slope * (mid - x1)) * 1.012):
                cand_x2.append(idx_hi)

        if cand_x2:
            x2 = max(cand_x2, key=lambda i: highs[i])
            y2 = float(highs[x2])
            slope = (y2 - y1) / (x2 - x1)

            post = np.arange(x2 + 1, n - 6)
            if len(post) >= 4:
                brks = post[closes[post] > (y1 + slope * (post - x1)) * 1.006]
                if len(brks) > 0:
                    post_sw = swing_hi[(swing_hi >= brks[0]) & (swing_hi <= n - 5)]
                    if len(post_sw) > 0:
                        heights = highs[post_sw] - (y1 + slope * (post_sw - x1))
                        b_idx = int(np.argmax(heights))
                        x3 = int(post_sw[b_idx])
                        H_val = float(heights[b_idx])
                        ch_w_pct = (H_val / c_now) * 100.0

                        if MIN_CH_WIDTH_PCT <= ch_w_pct <= MAX_CH_WIDTH_PCT:
                            l0_now = y1 + slope * ((n - 1) - x1)
                            rec = np.arange(max(x3, n - 12), n - 1)
                            if len(rec) > 0:
                                for lv in (0.0, 1.0):
                                    lv_p = l0_now + lv * H_val
                                    if lv_p <= 0:
                                        continue
                                    dist_pct = (c_now - lv_p) / lv_p * 100.0
                                    if not (-TOUCH_TOL_NEAR_PCT <= dist_pct <= TOUCH_TOL_FAR_PCT):
                                        continue
                                    if not (lows[-1] <= lv_p * 1.0035 or lows[-2] <= (lv_p - slope) * 1.0035):
                                        continue
                                    if not np.any(closes[rec] > ((y1 + slope * (rec - x1)) + lv * H_val) * 1.004):
                                        continue

                                    strict_sl = min(
                                        lv_p * (1.0 - SL_BELOW_LINE_PCT / 100.0),
                                        low2 * (1.0 - SL_LOW_BUFFER_PCT / 100.0),
                                    )
                                    sl_pct = (c_now - strict_sl) / c_now * 100.0
                                    if not (MIN_SL_PCT <= sl_pct <= MAX_SL_PCT):
                                        continue

                                    tp1_p = lv_p + TP1_CH_LEVEL * H_val
                                    tp2_p = lv_p + TP2_CH_LEVEL * H_val
                                    tp1_pct = (tp1_p - c_now) / c_now * 100.0
                                    tp2_pct = (tp2_p - c_now) / c_now * 100.0
                                    if tp1_pct < sl_pct * MIN_TP1_RR or tp2_pct < sl_pct * MIN_TP2_RR:
                                        continue

                                    sl_roe = (sl_pct + ROUND_TRIP_FEE_PCT) * LEVERAGE
                                    alloc_pct = min(MAX_MARGIN_ALLOC_PCT, (RISK_PER_TRADE_PCT / sl_roe) * 100.0)
                                    score = (
                                        3.0
                                        + (0.6 if lv == 0.0 else 0.3)
                                        + (tp2_pct / sl_pct) * 0.4
                                        + (0.4 if coin["is_top30"] else 0.0)
                                        + (0.3 if curr_rsi <= 42.0 else 0.0)
                                        - abs(dist_pct) * 1.5
                                    )
                                    if score > best_score:
                                        best_score = score
                                        best_sig = {
                                            "symbol": coin["symbol"],
                                            "rank": coin["rank"],
                                            "mode": f"돌파채널({lv:.1f})",
                                            "entry": c_now,
                                            "sl": strict_sl,
                                            "sl_pct": sl_pct,
                                            "tp1": tp1_p,
                                            "tp2": tp2_p,
                                            "init_atr": curr_atr,
                                            "alloc_pct": alloc_pct,
                                            "score": score,
                                        }

    return best_sig


def step_position_tp3(pos, bar_low, bar_high, curr_atr, exit_time_str, exit_ym, exit_y):
    """안 3 분할익절: 0.5선(50%)+본절 -> 0.88선(30%)+0.5선 바닥 -> 잔여 20% ATR 트레일링"""
    entry = pos["entry"]

    def calc_roe(exit_p, weight):
        raw_pct = (exit_p - entry) / entry * 100.0
        net_roe = (raw_pct - ROUND_TRIP_FEE_PCT) * LEVERAGE
        return net_roe * weight

    if pos["stage"] == 0:
        # 1. 보수적 순서: 칼손절 먼저 체크
        if bar_low <= pos["sl"]:
            pos["realized_roe"] += calc_roe(pos["sl"], 1.0)
            pos["rem"] = 0.0
            pos["outcome"] = "SL칼손절"
            pos["exit_time"] = exit_time_str
            pos["exit_ym"] = exit_ym
            pos["exit_y"] = exit_y
            return True

        # 2. TP1(0.5선) 도달 시 50% 익절 + 본절 이동 (새 스탑은 다음 봉부터 적용)
        if bar_high >= pos["tp1"]:
            pos["realized_roe"] += calc_roe(pos["tp1"], 0.50)
            pos["rem"] = 0.50
            pos["sl"] = entry * 1.0018
            pos["peak"] = bar_high
            pos["stage"] = 1

            # 같은 봉에서 장대양봉으로 TP2(0.88선)까지 한 번에 관통한 경우
            if bar_high >= pos["tp2"]:
                pos["realized_roe"] += calc_roe(pos["tp2"], 0.30)
                pos["rem"] = 0.20
                pos["sl"] = max(pos["sl"], pos["tp1"])
                pos["stage"] = 2
        return False

    if pos["stage"] == 1:
        if bar_low <= pos["sl"]:
            pos["realized_roe"] += calc_roe(pos["sl"], 0.50)
            pos["rem"] = 0.0
            pos["outcome"] = "TP1(50%)+본절"
            pos["exit_time"] = exit_time_str
            pos["exit_ym"] = exit_ym
            pos["exit_y"] = exit_y
            return True

        pos["peak"] = max(pos["peak"], bar_high)
        if bar_high >= pos["tp2"]:
            pos["realized_roe"] += calc_roe(pos["tp2"], 0.30)
            pos["rem"] = 0.20
            pos["sl"] = max(pos["sl"], pos["tp1"])
            pos["stage"] = 2
        return False

    if pos["stage"] == 2:
        # 직전 봉까지 확정된 트레일링 스탑 체크
        if bar_low <= pos["sl"]:
            pos["realized_roe"] += calc_roe(pos["sl"], 0.20)
            pos["rem"] = 0.0
            pos["outcome"] = "TP1+TP2+트레일링"
            pos["exit_time"] = exit_time_str
            pos["exit_ym"] = exit_ym
            pos["exit_y"] = exit_y
            return True

        pos["peak"] = max(pos["peak"], bar_high)
        use_atr = curr_atr if (not np.isnan(curr_atr) and curr_atr > 0) else pos["init_atr"]
        trail_pct = float(np.clip((use_atr * ATR_TRAIL_MULT / pos["peak"]) * 100.0, 1.2, 3.5))
        new_sl = pos["peak"] * (1.0 - trail_pct / 100.0)
        if new_sl > pos["sl"]:
            pos["sl"] = new_sl
        return False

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
        f"5-Year Backtest v13 (1H Channel · Strict SL · 50/30/20 Partial TP) ({start_str} ~ {end_str}) | Trades: {len(closed_trades)}"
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
            fontweight="bold",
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
            if idx < LOOKBACK_BARS:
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

        # 1. 보유 포지션 칼손절 / 분할익절 / 트레일링 갱신
        if has_open:
            finished_syms = []
            for sym, pos in open_positions.items():
                b_obj = bundles.get(sym)
                if b_obj is None:
                    continue
                b_idx = b_obj["time_to_idx"].get(eval_ms)
                if b_idx is None:
                    continue
                bar_low = float(b_obj["lows"][b_idx])
                bar_high = float(b_obj["highs"][b_idx])
                curr_atr = float(b_obj["atr"][b_idx])

                if step_position_tp3(pos, bar_low, bar_high, curr_atr, time_str, ym_str, y_str):
                    trade_pnl_pct = pos["realized_roe"] * (pos["alloc_pct"] / 100.0)
                    equity *= (1.0 + trade_pnl_pct / 100.0)
                    pos["seed_pnl_pct"] = trade_pnl_pct
                    pos["cum_return_pct"] = equity - 100.0
                    closed_trades.append(pos)
                    finished_syms.append(sym)
                    cooldown_until[sym] = eval_ms + COOLDOWN_HOURS * 3600_000

                    if pos["outcome"] == "SL칼손절":
                        recent_sl_times.append(eval_ms)
                        recent_sl_times = [t for t in recent_sl_times if eval_ms - t <= 48 * 3600_000]
                        if len(recent_sl_times) >= STREAK_LIMIT:
                            pause_until_ms = eval_ms + PAUSE_HOURS_ON_STREAK * 3600_000
                            recent_sl_times = []
                    else:
                        recent_sl_times = []

            for sym in finished_syms:
                del open_positions[sym]

        # 2. 신규 등간격 채널 지지 반등 검토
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
            sig = evaluate_1h_channel_tp3(c, bundles[sym], idx + 1)
            if sig is not None:
                valid_signals.append(sig)

        if valid_signals:
            top_sig = max(valid_signals, key=lambda x: x["score"])
            sym = top_sig["symbol"]
            open_positions[sym] = {
                "symbol": sym,
                "rank": top_sig["rank"],
                "mode": top_sig["mode"],
                "sl_pct": top_sig["sl_pct"],
                "alloc_pct": top_sig["alloc_pct"],
                "entry_time": time_str,
                "exit_time": "-",
                "exit_ym": ym_str,
                "exit_y": y_str,
                "entry": top_sig["entry"],
                "sl": top_sig["sl"],
                "tp1": top_sig["tp1"],
                "tp2": top_sig["tp2"],
                "init_atr": top_sig["init_atr"],
                "peak": top_sig["entry"],
                "stage": 0,
                "rem": 1.0,
                "realized_roe": 0.0,
                "seed_pnl_pct": 0.0,
                "cum_return_pct": 0.0,
                "outcome": "보유중",
            }
            last_entry_ms = eval_ms

    # 종료 시점 잔여 보유 포지션 평가
    last_ms = eval_times[-1]
    last_dt_kst = datetime.fromtimestamp(last_ms / 1000.0, tz=KST)
    last_time_str = last_dt_kst.strftime("%y/%m/%d %H:%M")
    last_ym_str = last_dt_kst.strftime("%Y-%m")
    last_y_str = last_dt_kst.strftime("%Y")

    for sym, pos in list(open_positions.items()):
        cur_p = float(bundles[sym]["closes"][-1])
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
            f"📊 <b>5년 백테스트 v13 (안3 분할익절+칼손절) 결과 ({elapsed}초)</b>\n"
            f"• 조회 코인: {analyzed_coins}개 | 진입 거래 0건"
        )
        return

    wins = [t for t in closed_trades if t["realized_roe"] > 0]
    losses = [t for t in closed_trades if t["realized_roe"] <= 0]
    c_tp2 = sum(1 for t in closed_trades if t["outcome"] == "TP1+TP2+트레일링")
    c_tp1 = sum(1 for t in closed_trades if t["outcome"] == "TP1(50%)+본절")
    c_sl = sum(1 for t in closed_trades if t["outcome"] == "SL칼손절")

    win_rate = len(wins) / len(closed_trades) * 100.0
    final_comp_pct = equity - 100.0
    simple_pct = sum(t["seed_pnl_pct"] for t in closed_trades)
    avg_win_roe = np.mean([t["realized_roe"] for t in wins]) if wins else 0.0
    avg_loss_roe = np.mean([t["realized_roe"] for t in losses]) if losses else 0.0
    rr_ratio = abs(avg_win_roe / avg_loss_roe) if avg_loss_roe != 0 else 0.0

    peak_eq, mdd = 100.0, 0.0
    for t in closed_trades:
        cur_eq = 100.0 + t["cum_return_pct"]
        peak_eq = max(peak_eq, cur_eq)
        dd = (cur_eq - peak_eq) / peak_eq * 100.0
        mdd = min(mdd, dd)

    # 패턴별 성과 분리 집계 (상승채널 vs 돌파채널)
    asc_trades = [t for t in closed_trades if t["mode"].startswith("상승채널")]
    brk_trades = [t for t in closed_trades if t["mode"].startswith("돌파채널")]

    def summarize_group(grp):
        if not grp:
            return "0회"
        g_w = sum(1 for x in grp if x["realized_roe"] > 0)
        g_wr = g_w / len(grp) * 100.0
        g_simp = sum(x["seed_pnl_pct"] for x in grp)
        return f"{len(grp)}회 (승률 {g_wr:.1f}% · 단리 {g_simp:+.1f}%)"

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

    top_winners = sorted(closed_trades, key=lambda x: x["seed_pnl_pct"], reverse=True)[:5]

    lines = [
        f"📊 <b>코인 10배율 v13 (1H 등간격채널 + 칼손절 + 안3 분할익절) 5년 백테스트 ({elapsed}초)</b>",
        f"• 검증 기간: <code>2021-12-11 08:00</code> ~ <code>{end_kst_str}</code> (KST)",
        f"• 규칙: 상위 {analyzed_coins}개 · 칼손절(-0.55%) · 0.5선(50%)+본절 / 0.88선(30%) / 트레일(20%) · 리스크 {RISK_PER_TRADE_PCT}%",
        "",
        f"🏆 <b>[5년 종합 성과 요약]</b>",
        f"• 총 거래 횟수: <b>{len(closed_trades)}회</b> (익절 {len(wins)}회 / 칼손절 {len(losses)}회)",
        f"• 청산 세부: <b>TP2완주+트레일 {c_tp2}회</b> / <b>TP1+본절 {c_tp1}회</b> / <b>SL칼손절 {c_sl}회</b>",
        f"• 전체 승률: <b>{win_rate:.1f}%</b> | 평균 손익비: <b>{rr_ratio:.2f} : 1</b>",
        f"• 평균 익절 ROE: <b>+{avg_win_roe:.1f}%</b> / 평균 손절 ROE: <b>{avg_loss_roe:.1f}%</b>",
        f"• 5년 최대 낙폭(MDD): <b>{mdd:.2f}%</b>",
        f"• 단리 누적 수익률 (원금 고정): <b>{simple_pct:+.2f}%</b>",
        f"• <b>복리 최종 계좌 수익률: {final_comp_pct:+.2f}%</b>",
        "",
        f"📐 <b>[등간격 패턴별 성과 분리]</b>",
        f"• 상승 평행채널(0.0선): {summarize_group(asc_trades)}",
        f"• 돌파 피보나치 채널(0.0·1.0선): {summarize_group(brk_trades)}",
        "",
        f"📆 <b>[연도별 수익률 요약]</b>",
    ]

    for y in yearly_rows:
        y_icon = "🟢" if y["comp_ret"] > 0 else ("🔴" if y["comp_ret"] < 0 else "⚪")
        lines.append(
            f"{y_icon} <b>{y['year']}년</b> | {y['count']}회 ({y['wins']}승 {y['losses']}패 · {y['wr']:.1f}%) "
            f"| 복리 <b>{y['comp_ret']:+.2f}%</b> (단리 {y['simp_ret']:+.1f}%)"
        )

    lines.append("")
    lines.append(f"🚀 <b>[5년 최고 수익 거래 Top 5]</b>")
    for rank_i, t in enumerate(top_winners, start=1):
        lines.append(
            f"{rank_i}. <b>{t['symbol']}</b> [{t['mode']}] ({t['entry_time']}→{t['exit_time']}) "
            f"| ROE <b>{t['realized_roe']:+.1f}%</b> (계좌 <b>{t['seed_pnl_pct']:+.2f}%</b>)"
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
    lines.append(f"📝 <b>[최근 20건 거래 상세 내역]</b> (전체 {len(closed_trades)}건 중 최근순)")
    for idx, t in enumerate(closed_trades[-20:], start=max(1, len(closed_trades) - 19)):
        icon = "🟢" if t["realized_roe"] > 0 else "🔴"
        lines.append(
            f"{idx}. {icon} <b>{t['symbol']}</b> [{t['mode']}·SL-{t['sl_pct']:.1f}%·비중{t['alloc_pct']:.1f}%] "
            f"({t['entry_time']}→{t['exit_time']}) | "
            f"<b>{t['outcome']}</b> | ROE <b>{t['realized_roe']:+.1f}%</b> (계좌 {t['seed_pnl_pct']:+.2f}%)"
        )

    send_telegram_text("\n".join(lines))

    chart_buf = make_5y_report_chart(
        closed_trades, yearly_rows, monthly_rows, "2021-12-11", end_kst_str[:10], final_comp_pct, simple_pct
    )
    send_telegram_photo(
        chart_buf,
        f"📈 <b>코인 5년 v13 (안3 분할익절+칼손절) 수익률 곡선</b> (복리 <b>{final_comp_pct:+.2f}%</b> / MDD <b>{mdd:.2f}%</b>)"
    )


if __name__ == "__main__":
    main()
