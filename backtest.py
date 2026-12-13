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
# [코인 5년 백테스트 v15 공격형]
# - 바이낸스 USDT 거래대금 상위 200종목 확장 (업비트 제한 해제)
# - 4H 30봉 추세 돌파 양방향 (상승장 롱 + 하락장 숏)
# - +1.5R 도달 시 무위험 1회 피라미딩(불타기) + 합산 본절 방어
# - 건당 리스크 2.0% / 5배 격리
# ==========================================
START_KST_STR = "2021-12-11 08:00:00"
MAX_COINS = 200                 # 바이낸스 USDT 상위 200종목
LEVERAGE = 5                    # 추세 추종 5배율
ROUND_TRIP_FEE_PCT = 0.08       # 왕복 수수료 (0.08% -> 5배 ROE -0.4%)

# [공격형 자금 관리 & 무위험 피라미딩]
RISK_PER_TRADE_PCT = 2.0        # 초기 진입 1회 손절 리스크 (시드의 2.0%)
MAX_INIT_ALLOC_PCT = 25.0       # 초기 1회 최대 증거금 (시드의 25.0%)
MAX_TOTAL_MARGIN_PCT = 95.0     # 전체 포지션(불타기 포함) 합산 증거금 상한
PYRAMID_TRIGGER_R = 1.5         # +1.5R 도달 시 불타기 + 통합 본절 스탑 활성화
PYRAMID_SIZE_MULT = 1.0         # 불타기 비중 = 초기 비중의 1.0배 (동일 금액 추가)

# [포트폴리오 & 서킷 브레이커]
MAX_OPEN_POSITIONS = 3          # 최대 동시 보유 3종목
MIN_ENTRY_GAP_HOURS = 4         # 신규 진입 후 최소 4시간 간격
COOLDOWN_HOURS = 24             # 동일 종목 청산 후 24시간 재진입 금지
STREAK_LIMIT = 3                # 72시간 내 3연속 초기 손절 시
PAUSE_HOURS_ON_STREAK = 48      # 48시간 매매 중단

# [4H 추세 돌파 & 캔들 품질 파라미터 (롱/숏 대칭 적용)]
DONCHIAN_PERIOD = 30            # 4H 30봉(5일) 신고가 돌파(롱) / 신저가 이탈(숏)
VOL_BREAKOUT_MULT = 1.3         # 거래량 >= 20봉 평균의 1.3배
MIN_ADX = 20.0                  # 추세 강도 ADX(14) 20 이상 + 상승 중
MAX_EXT_ATR = 3.2               # 4H EMA20 대비 3.2 ATR 초과 과열 추격 방지
MAX_WICK_RATIO = 0.35           # 돌파 방향 반대 꼬리 35% 초과 제외
MIN_CLOSE_STRENGTH = 0.60       # 돌파 방향으로 캔들 몸통 종가 60% 이상 마감

# [BTC 1D 레짐 필터 (상승장 롱 / 하락장 숏 / 횡보장 관망)]
BTC_1D_MAX_EXT_PCT = 28.0       # BTC 일봉 EMA50 대비 +/-28% 초과 극과열/극과매도 차단
BTC_1D_MAX_RSI = 78.0           # 롱 과열 차단 RSI
BTC_1D_MIN_RSI = 22.0           # 숏 투매 바닥 차단 RSI

# [ATR 손절 & 트레일링]
ATR_INIT_SL_MULT = 2.2          # 초기 손절폭 = 2.2 x ATR(14)
MIN_SL_PCT = 2.5                # 최소 손절폭 (2.5%)
MAX_SL_PCT = 9.0                # 최대 손절폭 (9.0%)
ATR_TRAIL_MULT = 2.8            # 최고가(롱)/최저가(숏) 대비 2.8 x ATR(14) 샹들리에 트레일링

# 스테이블코인 및 래핑 중복 자산 제외
EXCLUDE_BASES = {
    "USDC", "FDUSD", "TUSD", "USDP", "DAI", "BUSD", "EUR", "AEUR", "EURI",
    "USDE", "USD1", "PYUSD", "RLUSD", "USTC", "USDD", "BFUSD", "USDJ",
    "WBTC", "WBETH", "BNSOL", "PAXG", "XAUT", "USDT", "TRY", "BRL", "GBP",
}

FILTER_4H_MS = 14400_000
FILTER_1D_MS = 86400_000
# ==========================================

TOKEN = (os.environ.get("TELEGRAM_TOKEN") or "").strip()
CHAT_ID = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
KST = timezone(timedelta(hours=9))

session = requests.Session()
adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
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
    files = {"photo": ("backtest_5y_v15_binance200_ls_pyr.png", img_buf, "image/png")}
    data = {"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"}
    resp = session.post(url, files=files, data=data, timeout=15)
    resp.raise_for_status()


def get_top_binance_usdt_symbols(max_coins=200):
    """바이낸스 data-api 기준 USDT 거래대금 상위 200개 종목 추출 (스테이블 제외)"""
    ex_res = session.get(
        "https://data-api.binance.vision/api/v3/exchangeInfo",
        timeout=(5, 10),
    ).json()

    valid_symbols = {}
    for s in ex_res.get("symbols", []):
        if s.get("quoteAsset") != "USDT" or s.get("status") != "TRADING":
            continue
        base = s.get("baseAsset", "")
        if base in EXCLUDE_BASES:
            continue
        valid_symbols[s["symbol"]] = base

    tickers = session.get(
        "https://data-api.binance.vision/api/v3/ticker/24hr",
        timeout=(6, 15),
    ).json()

    ranked = []
    for t in tickers:
        sym = t.get("symbol")
        if sym not in valid_symbols:
            continue
        try:
            qvol = float(t.get("quoteVolume", 0.0))
        except (TypeError, ValueError):
            qvol = 0.0
        if qvol <= 0:
            continue
        ranked.append((sym, valid_symbols[sym], qvol))

    ranked.sort(key=lambda x: x[2], reverse=True)

    result = []
    for idx, (sym, base, qvol) in enumerate(ranked[:max_coins], start=1):
        result.append({
            "symbol": sym,
            "base": base,
            "rank": idx,
            "is_top30": idx <= 30,
        })
    return result


def fetch_4h_klines_range(symbol, start_ms, end_ms):
    url = "https://data-api.binance.vision/api/v3/klines"
    all_rows = []
    cur_start = start_ms

    while cur_start < end_ms:
        params = {
            "symbol": symbol,
            "interval": "4h",
            "startTime": cur_start,
            "endTime": end_ms,
            "limit": 1000,
        }
        rows = None
        for attempt in range(5):
            try:
                res = session.get(url, params=params, timeout=(5, 12))
                if res.status_code == 200:
                    rows = res.json()
                    break
                if res.status_code in (418, 429, 500, 502, 503):
                    time.sleep(1.5 * (attempt + 1))
                else:
                    break
            except requests.RequestException:
                time.sleep(1.0 * (attempt + 1))

        if not rows:
            break
        all_rows.extend(rows)
        last_open = rows[-1][0]
        if last_open <= cur_start or len(rows) < 1000:
            break
        cur_start = last_open + 1

    if len(all_rows) < 180:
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
    return df


def build_1d_from_4h(df_4h):
    """4H 캔들에서 UTC 일봉(1D)을 정확히 합산 (API 호출 절약 + 미래 참조 0%)"""
    day_key = df_4h["open_time"] // FILTER_1D_MS
    df_1d = df_4h.groupby(day_key, sort=True).agg(
        open_time=("open_time", "first"),
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        close_time=("close_time", "max"),
        bar_count=("open_time", "count"),
    ).reset_index(drop=True)

    # 마지막 미마감 당일 봉(6개 4H 미만) 제거
    if len(df_1d) > 0 and df_1d["bar_count"].iloc[-1] < 6:
        df_1d = df_1d.iloc[:-1].reset_index(drop=True)

    if len(df_1d) < 60:
        return None

    df_1d["ema50"] = df_1d["close"].ewm(span=50, adjust=False).mean()
    df_1d["ema200"] = df_1d["close"].ewm(span=200, adjust=False).mean()

    delta = df_1d["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df_1d["rsi14"] = (100 - (100 / (1 + rs))).fillna(50.0)
    return df_1d


def fetch_symbol_bundle(args):
    coin, start_ms, end_ms = args
    sym = coin["symbol"]

    # BTC는 1D EMA200 워밍업을 위해 230일 전부터, 일반 코인은 70일 전부터 조회
    warmup_days = 230 if sym == "BTCUSDT" else 70
    df_4h = fetch_4h_klines_range(sym, start_ms - warmup_days * FILTER_1D_MS, end_ms)
    if df_4h is None:
        return sym, None

    df_1d = build_1d_from_4h(df_4h)
    if df_1d is None:
        return sym, None

    # 4H 지표 계산
    df_4h["vol_ma20"] = df_4h["volume"].rolling(20).mean()
    df_4h["ema20"] = df_4h["close"].ewm(span=20, adjust=False).mean()
    df_4h["ema50"] = df_4h["close"].ewm(span=50, adjust=False).mean()

    prev_close = df_4h["close"].shift(1)
    tr = np.maximum(
        df_4h["high"] - df_4h["low"],
        np.maximum((df_4h["high"] - prev_close).abs(), (df_4h["low"] - prev_close).abs())
    )
    df_4h["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    up_move = df_4h["high"] - df_4h["high"].shift(1)
    dn_move = df_4h["low"].shift(1) - df_4h["low"]
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)

    atr_safe = df_4h["atr14"].replace(0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    minus_di = 100.0 * pd.Series(minus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    df_4h["adx14"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0.0)
    df_4h["plus_di"] = plus_di.fillna(0.0)
    df_4h["minus_di"] = minus_di.fillna(0.0)
    df_4h["donchian_hi"] = df_4h["high"].shift(1).rolling(DONCHIAN_PERIOD).max()
    df_4h["donchian_lo"] = df_4h["low"].shift(1).rolling(DONCHIAN_PERIOD).min()

    # 개별 코인 1D EMA50 정배열/역배열 사전 결합 (미래 참조 없음)
    ct_4h = df_4h["close_time"].values
    idx1d = np.searchsorted(df_1d["close_time"].values, ct_4h, side="right") - 1
    safe_1d = np.clip(idx1d, 0, len(df_1d) - 1)
    c1d = df_1d["close"].values[safe_1d]
    e50_1d = df_1d["ema50"].values[safe_1d]
    ok_1d_long = (idx1d >= 50) & (c1d > e50_1d)
    ok_1d_short = (idx1d >= 50) & (c1d < e50_1d)

    c = df_4h["close"].values
    o = df_4h["open"].values
    h = df_4h["high"].values
    l = df_4h["low"].values
    v = df_4h["volume"].values
    vma = df_4h["vol_ma20"].values
    e20 = df_4h["ema20"].values
    e50 = df_4h["ema50"].values
    atr = df_4h["atr14"].values
    adx = df_4h["adx14"].values
    adx_prev = df_4h["adx14"].shift(1).values
    pdi = df_4h["plus_di"].values
    mdi = df_4h["minus_di"].values
    d_hi = df_4h["donchian_hi"].values
    d_lo = df_4h["donchian_lo"].values

    c_range = h - l
    valid_bar = (c_range > 0) & (atr > 0) & (vma > 0) & (~np.isnan(d_hi)) & (~np.isnan(d_lo)) & (~np.isnan(adx_prev))
    vol_ok = valid_bar & (v >= vma * VOL_BREAKOUT_MULT)
    adx_ok = valid_bar & (adx >= MIN_ADX) & (adx > adx_prev)

    # 롱 돌파 마스크
    up_wick = np.where(c_range > 0, (h - c) / c_range, 1.0)
    close_pos = np.where(c_range > 0, (c - l) / c_range, 0.0)
    ext_long = np.where(atr > 0, (c - e20) / atr, 99.0)
    sig_long = (
        ok_1d_long
        & vol_ok
        & adx_ok
        & (pdi > mdi)
        & (c > d_hi)
        & (c > o)
        & (c > e20)
        & (e20 > e50)
        & (up_wick <= MAX_WICK_RATIO)
        & (close_pos >= MIN_CLOSE_STRENGTH)
        & (ext_long <= MAX_EXT_ATR)
    )

    # 숏 이탈 마스크 (롱과 완전 대칭)
    dn_wick = np.where(c_range > 0, (c - l) / c_range, 1.0)
    ext_short = np.where(atr > 0, (e20 - c) / atr, 99.0)
    sig_short = (
        ok_1d_short
        & vol_ok
        & adx_ok
        & (mdi > pdi)
        & (c < d_lo)
        & (c < o)
        & (c < e20)
        & (e20 < e50)
        & (dn_wick <= MAX_WICK_RATIO)
        & (close_pos <= (1.0 - MIN_CLOSE_STRENGTH))
        & (ext_short <= MAX_EXT_ATR)
    )

    time_to_idx = {int(t): i for i, t in enumerate(ct_4h)}

    return sym, {
        "4h": df_4h if sym == "BTCUSDT" else None,
        "1d": df_1d if sym == "BTCUSDT" else None,
        "time_to_idx": time_to_idx,
        "close_time": ct_4h,
        "highs": h,
        "lows": l,
        "closes": c,
        "atr": atr,
        "adx": adx,
        "vol_ratio": np.where(vma > 0, v / vma, 0.0),
        "sig_long": sig_long,
        "sig_short": sig_short,
    }


def precompute_btc_regime_arrays(btc_bundle, eval_times):
    """BTC 1D 골든/데드크로스 기반 양방향 레짐 (1: 롱 허용, -1: 숏 허용, 0: 관망)"""
    df4 = btc_bundle.get("4h")
    df1d = btc_bundle.get("1d")
    if df4 is None or df1d is None:
        return np.zeros(len(eval_times), dtype=np.int8)

    ev_arr = np.array(eval_times, dtype=np.int64)
    idx4 = np.searchsorted(df4["close_time"].values, ev_arr, side="right") - 1
    idx1d = np.searchsorted(df1d["close_time"].values, ev_arr, side="right") - 1

    s4 = np.clip(idx4, 1, len(df4) - 1)
    s1d = np.clip(idx1d, 1, len(df1d) - 1)

    c4 = df4["close"].values[s4]
    o4 = df4["open"].values[s4]
    e50_4 = df4["ema50"].values[s4]
    chg_4h = (c4 - o4) / o4 * 100.0

    c1d = df1d["close"].values[s1d]
    e50_1d = df1d["ema50"].values[s1d]
    e200_1d = df1d["ema200"].values[s1d]
    rsi1d = df1d["rsi14"].values[s1d]
    ext_1d_pct = (c1d - e50_1d) / e50_1d * 100.0

    valid = (idx4 >= 50) & (idx1d >= 200)

    long_ok = (
        valid
        & (c1d > e50_1d)
        & (e50_1d > e200_1d)
        & (ext_1d_pct <= BTC_1D_MAX_EXT_PCT)
        & (rsi1d <= BTC_1D_MAX_RSI)
        & (c4 > e50_4)
        & (chg_4h > -3.5)
    )

    short_ok = (
        valid
        & (c1d < e50_1d)
        & (e50_1d < e200_1d)
        & (ext_1d_pct >= -BTC_1D_MAX_EXT_PCT)
        & (rsi1d >= BTC_1D_MIN_RSI)
        & (c4 < e50_4)
        & (chg_4h < 3.5)
    )

    regime = np.zeros(len(eval_times), dtype=np.int8)
    regime[long_ok] = 1
    regime[short_ok] = -1
    return regime


def calc_leg_roe(side, entry_p, exit_p):
    if side == "LONG":
        raw_pct = (exit_p - entry_p) / entry_p * 100.0
    else:
        raw_pct = (entry_p - exit_p) / entry_p * 100.0
    return max(-100.0, (raw_pct - ROUND_TRIP_FEE_PCT) * LEVERAGE)


def calc_position_seed_pnl(pos, exit_p):
    roe1 = calc_leg_roe(pos["side"], pos["entry1"], exit_p)
    pnl1 = roe1 * (pos["alloc1"] / 100.0)
    if pos["pyramided"] and pos["alloc2"] > 0:
        roe2 = calc_leg_roe(pos["side"], pos["entry2"], exit_p)
        pnl2 = roe2 * (pos["alloc2"] / 100.0)
        tot_pnl = pnl1 + pnl2
        tot_alloc = pos["alloc1"] + pos["alloc2"]
        blended_roe = tot_pnl / (tot_alloc / 100.0) if tot_alloc > 0 else 0.0
        return tot_pnl, blended_roe
    return pnl1, roe1


def compute_unified_be_stop(side, e1, w1, e2, w2):
    """1차+2차 합산 손익이 수수료 포함 정확히 0% 이상이 되는 무위험 통합 본절가 산출"""
    fee = ROUND_TRIP_FEE_PCT / 100.0
    if w2 <= 0:
        return e1 * (1.0 + fee + 0.0017) if side == "LONG" else e1 * (1.0 - fee - 0.0017)

    denom = (w1 / e1) + (w2 / e2)
    if side == "LONG":
        exact_be = ((w1 + w2) * (1.0 + fee)) / denom
        return exact_be * 1.0010
    else:
        exact_be = ((w1 + w2) * (1.0 - fee)) / denom
        return exact_be * 0.9990


def step_position_v15(pos, bar_low, bar_high, bar_close, curr_atr, used_margin_pct, exit_time_str, exit_ym, exit_y):
    """양방향(롱/숏) 손절 + +1.5R 무위험 불타기(피라미딩) + 2.8 ATR 샹들리에 트레일링"""
    side = pos["side"]
    use_atr = curr_atr if (not np.isnan(curr_atr) and curr_atr > 0) else pos["init_atr"]

    # 1. 보수적 순서: 기존 확정 스탑(SL/트레일링) 먼저 체크
    hit_sl = (bar_low <= pos["sl"]) if side == "LONG" else (bar_high >= pos["sl"])
    if hit_sl:
        seed_pnl, blended_roe = calc_position_seed_pnl(pos, pos["sl"])
        pos["seed_pnl_pct"] = seed_pnl
        pos["realized_roe"] = blended_roe
        if not pos["be_active"]:
            pos["outcome"] = "초기SL손절"
        elif pos["pyramided"]:
            pos["outcome"] = "불타기+트레일익절" if seed_pnl > 0.35 else "불타기+합산본절"
        else:
            pos["outcome"] = "트레일링익절" if seed_pnl > 0.35 else "본절청산"
        pos["exit_time"] = exit_time_str
        pos["exit_ym"] = exit_ym
        pos["exit_y"] = exit_y
        return True

    # 2. +1.5R 도달 시 무위험 피라미딩(1회) 및 통합 본절 스탑 활성화
    if not pos["be_active"]:
        hit_trig = (bar_high >= pos["pyr_trigger"]) if side == "LONG" else (bar_low <= pos["pyr_trigger"])
        if hit_trig:
            avail_margin = max(0.0, MAX_TOTAL_MARGIN_PCT - used_margin_pct)
            desired_add = pos["alloc1"] * PYRAMID_SIZE_MULT
            add_alloc = min(desired_add, avail_margin)

            pos["be_active"] = True
            if add_alloc >= 1.0:
                pos["pyramided"] = True
                pos["entry2"] = pos["pyr_trigger"]
                pos["alloc2"] = add_alloc
            else:
                pos["pyramided"] = False
                pos["entry2"] = 0.0
                pos["alloc2"] = 0.0

            unified_be = compute_unified_be_stop(
                side, pos["entry1"], pos["alloc1"], pos["entry2"], pos["alloc2"]
            )
            if side == "LONG":
                pos["sl"] = max(pos["sl"], unified_be)
                pos["extreme"] = max(pos["extreme"], bar_high)
                # 불타기 체결 봉 자체가 급락해 합산 본절 아래로 마감하면 보수적 즉시 청산
                if bar_close <= pos["sl"]:
                    seed_pnl, blended_roe = calc_position_seed_pnl(pos, pos["sl"])
                    pos["seed_pnl_pct"] = seed_pnl
                    pos["realized_roe"] = blended_roe
                    pos["outcome"] = "불타기+합산본절" if pos["pyramided"] else "본절청산"
                    pos["exit_time"] = exit_time_str
                    pos["exit_ym"] = exit_ym
                    pos["exit_y"] = exit_y
                    return True
            else:
                pos["sl"] = min(pos["sl"], unified_be)
                pos["extreme"] = min(pos["extreme"], bar_low)
                if bar_close >= pos["sl"]:
                    seed_pnl, blended_roe = calc_position_seed_pnl(pos, pos["sl"])
                    pos["seed_pnl_pct"] = seed_pnl
                    pos["realized_roe"] = blended_roe
                    pos["outcome"] = "불타기+합산본절" if pos["pyramided"] else "본절청산"
                    pos["exit_time"] = exit_time_str
                    pos["exit_ym"] = exit_ym
                    pos["exit_y"] = exit_y
                    return True
            return False

    # 3. 샹들리에 트레일링 스탑 갱신 (다음 봉부터 적용)
    if side == "LONG":
        pos["extreme"] = max(pos["extreme"], bar_high)
        if pos["be_active"]:
            trail_sl = pos["extreme"] - ATR_TRAIL_MULT * use_atr
            if trail_sl > pos["sl"]:
                pos["sl"] = trail_sl
    else:
        pos["extreme"] = min(pos["extreme"], bar_low)
        if pos["be_active"]:
            trail_sl = pos["extreme"] + ATR_TRAIL_MULT * use_atr
            if trail_sl < pos["sl"]:
                pos["sl"] = trail_sl

    return False


def make_5y_report_chart(closed_trades, yearly_rows, monthly_rows, start_str, end_str, final_comp_pct, simple_pct):
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1,
        figsize=(12.2, 10.6),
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
        f"5-Year Backtest v15 (Binance Top 200 · Long+Short · Risk-Free Pyramid · 2% Risk) ({start_str} ~ {end_str}) | Trades: {len(closed_trades)}"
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

    y_pad2 = max(8.0, (max(y_rets) - min(y_rets)) * 0.20) if y_rets else 8.0
    ax2.set_ylim(min(0, min(y_rets)) - y_pad2, max(0, max(y_rets)) + y_pad2)
    for bar, val in zip(y_bars, y_rets):
        va = "bottom" if val >= 0 else "top"
        offset = 1.0 if val >= 0 else -1.0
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

    coins = get_top_binance_usdt_symbols(MAX_COINS)
    coin_map = {c["symbol"]: c for c in coins}
    print(f"[v15 Init] Target Binance USDT coins: {len(coins)}")

    fetch_args = [(c, start_ms, end_ms) for c in coins]
    if "BTCUSDT" not in coin_map:
        fetch_args.append(({"symbol": "BTCUSDT", "base": "BTC", "rank": 1, "is_top30": True}, start_ms, end_ms))

    bundles = {}
    done_cnt = 0
    with ThreadPoolExecutor(max_workers=10) as executor:
        for sym, b in executor.map(fetch_symbol_bundle, fetch_args):
            done_cnt += 1
            if b is not None:
                bundles[sym] = b
            if done_cnt % 50 == 0:
                print(f"[v15 Fetch] {done_cnt}/{len(fetch_args)} loaded ({len(bundles)} valid)")

    btc_bundle = bundles.get("BTCUSDT", {})
    ref_4h = btc_bundle.get("4h")
    if ref_4h is None:
        raise RuntimeError("BTC 4h 5년 과거 데이터 조회 실패")

    sim_mask = (ref_4h["close_time"] >= start_ms) & (ref_4h["close_time"] <= end_ms)
    eval_times = ref_4h.loc[sim_mask, "close_time"].tolist()
    btc_regime = precompute_btc_regime_arrays(btc_bundle, eval_times)

    long_cands_by_time = {}
    short_cands_by_time = {}
    for c in coins:
        sym = c["symbol"]
        if sym not in bundles:
            continue
        b = bundles[sym]
        ct_arr = b["close_time"]
        for idx in np.where(b["sig_long"])[0]:
            if idx < 60:
                continue
            t_ms = int(ct_arr[idx])
            if start_ms <= t_ms <= end_ms:
                long_cands_by_time.setdefault(t_ms, []).append((c, int(idx)))
        for idx in np.where(b["sig_short"])[0]:
            if idx < 60:
                continue
            t_ms = int(ct_arr[idx])
            if start_ms <= t_ms <= end_ms:
                short_cands_by_time.setdefault(t_ms, []).append((c, int(idx)))

    equity = 100.0
    open_positions = {}
    cooldown_until = {}
    closed_trades = []
    recent_sl_times = []
    pause_until_ms = 0
    last_entry_ms = 0

    for step_i, eval_ms in enumerate(eval_times):
        reg = int(btc_regime[step_i])
        has_open = bool(open_positions)
        step_cands = long_cands_by_time.get(eval_ms) if reg == 1 else (short_cands_by_time.get(eval_ms) if reg == -1 else None)

        if not has_open and not step_cands:
            continue

        dt_kst = datetime.fromtimestamp(eval_ms / 1000.0, tz=KST)
        time_str = dt_kst.strftime("%y/%m/%d %H:%M")
        ym_str = dt_kst.strftime("%Y-%m")
        y_str = dt_kst.strftime("%Y")

        # 1. 기존 보유 포지션 손절 / 무위험 불타기 / 트레일링 관리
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
                bar_close = float(b_obj["closes"][b_idx])
                curr_atr = float(b_obj["atr"][b_idx])
                used_margin = sum(p["alloc1"] + p["alloc2"] for p in open_positions.values())

                if step_position_v15(pos, bar_low, bar_high, bar_close, curr_atr, used_margin, time_str, ym_str, y_str):
                    equity *= (1.0 + pos["seed_pnl_pct"] / 100.0)
                    pos["cum_return_pct"] = equity - 100.0
                    closed_trades.append(pos)
                    finished_syms.append(sym)
                    cooldown_until[sym] = eval_ms + COOLDOWN_HOURS * 3600_000

                    if pos["outcome"] == "초기SL손절":
                        recent_sl_times.append(eval_ms)
                        recent_sl_times = [t for t in recent_sl_times if eval_ms - t <= 72 * 3600_000]
                        if len(recent_sl_times) >= STREAK_LIMIT:
                            pause_until_ms = eval_ms + PAUSE_HOURS_ON_STREAK * 3600_000
                            recent_sl_times = []
                    else:
                        recent_sl_times = []

            for sym in finished_syms:
                del open_positions[sym]

        # 2. 신규 롱/숏 추세 돌파 진입 검토
        if not step_cands or reg == 0:
            continue
        if eval_ms < pause_until_ms:
            continue
        if len(open_positions) >= MAX_OPEN_POSITIONS:
            continue
        if eval_ms - last_entry_ms < MIN_ENTRY_GAP_HOURS * 3600_000:
            continue

        used_margin = sum(p["alloc1"] + p["alloc2"] for p in open_positions.values())
        avail_margin = MAX_TOTAL_MARGIN_PCT - used_margin
        if avail_margin < 3.0:
            continue

        side = "LONG" if reg == 1 else "SHORT"
        valid_signals = []
        for c, idx in step_cands:
            sym = c["symbol"]
            if sym in open_positions or eval_ms < cooldown_until.get(sym, 0):
                continue

            b_obj = bundles[sym]
            entry = float(b_obj["closes"][idx])
            atr = float(b_obj["atr"][idx])
            adx = float(b_obj["adx"][idx])
            vol_ratio = float(b_obj["vol_ratio"][idx])
            if np.isnan(atr) or atr <= 0 or entry <= 0:
                continue

            sl_dist = ATR_INIT_SL_MULT * atr
            sl_pct = (sl_dist / entry) * 100.0
            if not (MIN_SL_PCT <= sl_pct <= MAX_SL_PCT):
                continue

            sl_roe = (sl_pct + ROUND_TRIP_FEE_PCT) * LEVERAGE
            alloc1 = min(MAX_INIT_ALLOC_PCT, avail_margin, (RISK_PER_TRADE_PCT / sl_roe) * 100.0)
            if alloc1 < 2.0:
                continue

            if side == "LONG":
                init_sl = entry - sl_dist
                pyr_trigger = entry + sl_dist * PYRAMID_TRIGGER_R
            else:
                init_sl = entry + sl_dist
                pyr_trigger = entry - sl_dist * PYRAMID_TRIGGER_R
                if pyr_trigger <= 0:
                    continue

            score = min(vol_ratio, 4.0) * 1.5 + (adx / 20.0) + (0.5 if c["is_top30"] else 0.0)
            valid_signals.append({
                "symbol": sym,
                "rank": c["rank"],
                "side": side,
                "entry1": entry,
                "sl": init_sl,
                "sl_pct": sl_pct,
                "pyr_trigger": pyr_trigger,
                "init_atr": atr,
                "alloc1": alloc1,
                "score": score,
            })

        if valid_signals:
            top_sig = max(valid_signals, key=lambda x: x["score"])
            sym = top_sig["symbol"]
            open_positions[sym] = {
                "symbol": sym,
                "rank": top_sig["rank"],
                "side": top_sig["side"],
                "sl_pct": top_sig["sl_pct"],
                "entry1": top_sig["entry1"],
                "entry2": 0.0,
                "alloc1": top_sig["alloc1"],
                "alloc2": 0.0,
                "sl": top_sig["sl"],
                "pyr_trigger": top_sig["pyr_trigger"],
                "init_atr": top_sig["init_atr"],
                "extreme": top_sig["entry1"],
                "be_active": False,
                "pyramided": False,
                "entry_time": time_str,
                "exit_time": "-",
                "exit_ym": ym_str,
                "exit_y": y_str,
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
        seed_pnl, blended_roe = calc_position_seed_pnl(pos, cur_p)
        equity *= (1.0 + seed_pnl / 100.0)
        pos["seed_pnl_pct"] = seed_pnl
        pos["realized_roe"] = blended_roe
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
            f"📊 <b>5년 백테스트 v15 (바이낸스 200 · 롱/숏 · 불타기) 결과 ({elapsed}초)</b>\n"
            f"• 조회 코인: {analyzed_coins}개 | 진입 거래 0건"
        )
        return

    wins = [t for t in closed_trades if t["seed_pnl_pct"] > 0]
    losses = [t for t in closed_trades if t["seed_pnl_pct"] <= 0]
    win_rate = len(wins) / len(closed_trades) * 100.0

    final_comp_pct = equity - 100.0
    simple_pct = sum(t["seed_pnl_pct"] for t in closed_trades)
    years_span = max(0.1, (last_ms - start_ms) / (365.25 * FILTER_1D_MS))
    cagr = (((equity / 100.0) ** (1.0 / years_span)) - 1.0) * 100.0 if equity > 0 else -100.0

    avg_win_seed = np.mean([t["seed_pnl_pct"] for t in wins]) if wins else 0.0
    avg_loss_seed = np.mean([t["seed_pnl_pct"] for t in losses]) if losses else 0.0
    rr_seed = abs(avg_win_seed / avg_loss_seed) if avg_loss_seed != 0 else 0.0
    avg_win_roe = np.mean([t["realized_roe"] for t in wins]) if wins else 0.0
    avg_loss_roe = np.mean([t["realized_roe"] for t in losses]) if losses else 0.0

    peak_eq, mdd = 100.0, 0.0
    for t in closed_trades:
        cur_eq = 100.0 + t["cum_return_pct"]
        peak_eq = max(peak_eq, cur_eq)
        dd = (cur_eq - peak_eq) / peak_eq * 100.0
        mdd = min(mdd, dd)

    long_trades = [t for t in closed_trades if t["side"] == "LONG"]
    short_trades = [t for t in closed_trades if t["side"] == "SHORT"]
    pyr_trades = [t for t in closed_trades if t["pyramided"]]

    def summarize_group(grp):
        if not grp:
            return "0회"
        g_w = sum(1 for x in grp if x["seed_pnl_pct"] > 0)
        g_wr = g_w / len(grp) * 100.0
        g_simp = sum(x["seed_pnl_pct"] for x in grp)
        return f"{len(grp)}회 (승률 {g_wr:.1f}% · 단리 {g_simp:+.1f}%)"

    all_years = [str(y) for y in range(start_dt.year, last_dt_kst.year + 1)]
    yearly_rows = []
    for yr in all_years:
        y_trades = [t for t in closed_trades if t["exit_y"] == yr]
        y_wins = sum(1 for t in y_trades if t["seed_pnl_pct"] > 0)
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
        m_wins = sum(1 for t in m_trades if t["seed_pnl_pct"] > 0)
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
        f"📊 <b>코인 5배율 v15 공격형 (바이낸스 {analyzed_coins}종목 · 롱/숏 · 무위험 불타기) 5년 백테스트 ({elapsed}초)</b>",
        f"• 검증 기간: <code>2021-12-11 08:00</code> ~ <code>{end_kst_str}</code> (KST)",
        f"• 규칙: 4H 30봉 돌파/이탈 · 리스크 {RISK_PER_TRADE_PCT}% · +1.5R 불타기(1배)+합산본절 · 2.8 ATR 트레일링",
        "",
        f"🏆 <b>[5년 종합 성과 요약]</b>",
        f"• 총 거래 횟수: <b>{len(closed_trades)}회</b> (익절 {len(wins)}회 / 손절 {len(losses)}회)",
        f"• 전체 승률: <b>{win_rate:.1f}%</b> | 계좌 손익비: <b>{rr_seed:.2f} : 1</b>",
        f"• 평균 수익/손실 (계좌): <b>+{avg_win_seed:.2f}%</b> / <b>{avg_loss_seed:.2f}%</b> (ROE +{avg_win_roe:.1f}% / {avg_loss_roe:.1f}%)",
        f"• 5년 최대 낙폭(MDD): <b>{mdd:.2f}%</b>",
        f"• 단리 누적 수익률 (원금 고정): <b>{simple_pct:+.2f}%</b>",
        f"• <b>복리 최종 계좌 수익률: {final_comp_pct:+.2f}%</b> (연평균 CAGR <b>{cagr:+.1f}%</b>)",
        "",
        f"⚖️ <b>[방향별 & 피라미딩 성과 분리]</b>",
        f"• 롱(Long) 추세 돌파: {summarize_group(long_trades)}",
        f"• 숏(Short) 추세 이탈: {summarize_group(short_trades)}",
        f"• 무위험 불타기(+1.5R) 발동: {summarize_group(pyr_trades)}",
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
        pyr_tag = "+불타기" if t["pyramided"] else ""
        lines.append(
            f"{rank_i}. <b>{t['symbol']}</b> [{t['side']}{pyr_tag}] ({t['entry_time']}→{t['exit_time']}) "
            f"| 합산 ROE <b>{t['realized_roe']:+.1f}%</b> (계좌 <b>{t['seed_pnl_pct']:+.2f}%</b>)"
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
        icon = "🟢" if t["seed_pnl_pct"] > 0 else "🔴"
        tot_alloc = t["alloc1"] + t["alloc2"]
        pyr_tag = f"·불타기({tot_alloc:.0f}%)" if t["pyramided"] else f"·비중{tot_alloc:.0f}%"
        lines.append(
            f"{idx}. {icon} <b>{t['symbol']}</b> [{t['side']}{pyr_tag}] "
            f"({t['entry_time']}→{t['exit_time']}) | "
            f"<b>{t['outcome']}</b> | ROE <b>{t['realized_roe']:+.1f}%</b> (계좌 {t['seed_pnl_pct']:+.2f}%)"
        )

    send_telegram_text("\n".join(lines))

    chart_buf = make_5y_report_chart(
        closed_trades, yearly_rows, monthly_rows, "2021-12-11", end_kst_str[:10], final_comp_pct, simple_pct
    )
    send_telegram_photo(
        chart_buf,
        f"📈 <b>코인 5년 v15 공격형 (바이낸스 {analyzed_coins} · 롱/숏 · 불타기)</b> (복리 <b>{final_comp_pct:+.2f}%</b> / MDD <b>{mdd:.2f}%</b>)"
    )


if __name__ == "__main__":
    main()
