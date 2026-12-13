import os
import io
import json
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
# [보조 봇 설정: 시각적 평행채널 스캐너 + 안 C 가상 결과 추적]
# - 기존 메인 봇(scanner.py v12)과 독립 실행 (건당 리스크 0.5% 권장)
# ==========================================
MAX_COINS = 100                 # 업비트·바이낸스 공통 상위 100개 종목 스캔
LEVERAGE = 10                   # 보조 단타·스윙 참고 배율 (10배 격리)
ROUND_TRIP_FEE_PCT = 0.08       # 왕복 수수료 (0.08% -> 10배 ROE -0.8%)
RISK_PER_TRADE_PCT = 0.5        # 보조 계좌 1회 최대 손실 권장 (총시드의 0.5%)
MAX_MARGIN_ALLOC_PCT = 15.0     # 1회 최대 증거금 상한 (총시드의 15.0%)
MAX_ALERTS_PER_RUN = 2          # 2시간 실행당 최상위 후보 최대 2개만 발송

# [안 C: 타임프레임별 차등 만료 시간]
EXPIRE_HOURS_1H = 6             # 1H 채널 알람 미도달 시 6시간 뒤 정산
EXPIRE_HOURS_4H = 16            # 4H 채널 알람 미도달 시 16시간 뒤 정산
LOG_FILE = "sub_signals_log.json"

# [채널 작도 & 지지 반등 탐지 파라미터]
LOOKBACK_BARS = 160             # 작도 기준 캔들 수
MIN_CH_WIDTH_PCT = 3.0          # 최소 채널 폭 (3.0% 미만 좁은 횡보 제외)
MAX_CH_WIDTH_PCT = 24.0         # 최대 채널 폭 (24.0% 초과 과대 변동 제외)
TOUCH_TOL_NEAR_PCT = 0.55       # 지지선 하단 허용 오차 (-0.55%)
TOUCH_TOL_FAR_PCT = 0.75        # 지지선 상단 허용 오차 (+0.75%)
MAX_RSI_SUPPORT = 56.0          # 과매수 추격 방지 (눌림목 구간만 허용)

MAX_CANDLE_AGE_MIN = 50         # 2시간 주기 실행 기준 중복 알림 방지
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


def load_log():
    default_log = {
        "open": [],
        "stats": {
            "total": 0,
            "wins": 0,
            "losses": 0,
            "tp_hits": 0,
            "sl_hits": 0,
            "expired": 0,
            "sum_roe": 0.0,
        },
        "closed_recent_ids": [],
    }
    if not os.path.exists(LOG_FILE):
        return default_log
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        for k, v in default_log.items():
            if k not in data:
                data[k] = v
        for k, v in default_log["stats"].items():
            if k not in data["stats"]:
                data["stats"][k] = v
        return data
    except Exception:
        return default_log


def save_log(log_data):
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)


def send_telegram_text(text):
    url = f"https://api.telegram.org/bot{TOKEN}/sendMessage"
    data = {
        "chat_id": CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    resp = session.post(url, data=data, timeout=15)
    resp.raise_for_status()


def send_telegram_photo(img_buf, caption):
    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"
    files = {"photo": ("channel_sub_alert.png", img_buf, "image/png")}
    data = {"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"}
    resp = session.post(url, files=files, data=data, timeout=15)
    resp.raise_for_status()


def fetch_5m_path(symbol, start_ms, end_ms):
    if start_ms >= end_ms:
        return []
    url = "https://data-api.binance.vision/api/v3/klines"
    params = {
        "symbol": symbol,
        "interval": "5m",
        "startTime": int(start_ms),
        "endTime": int(end_ms),
        "limit": 1000,
    }
    try:
        res = session.get(url, params=params, timeout=(4, 8))
        if res.status_code != 200:
            return []
        return res.json() or []
    except requests.RequestException:
        return []


def evaluate_open_signals(log_data, now_ms):
    """저장된 가상 포지션들의 5분봉 경로를 확인하여 TP/SL 선터치 및 만료 정산"""
    open_list = log_data.get("open", [])
    if not open_list:
        return False

    remaining = []
    changed = False
    stats = log_data["stats"]
    closed_ids = log_data.setdefault("closed_recent_ids", [])

    for pos in open_list:
        sym = pos["symbol"]
        entry = float(pos["entry"])
        sl = float(pos["sl"])
        tp = float(pos["tp"])
        lev = float(pos.get("leverage", LEVERAGE))
        alloc_pct = float(pos.get("alloc_pct", 5.0))
        entry_ms = int(pos["candle_close_ms"])
        expire_hours = int(pos.get("expire_hours", EXPIRE_HOURS_1H))
        expire_ms = entry_ms + expire_hours * 3600_000

        query_end = min(now_ms, expire_ms + 300_000)
        rows = fetch_5m_path(sym, entry_ms + 1, query_end)

        max_high = entry
        min_low = entry
        closed = False
        outcome = ""
        exit_price = entry
        exit_ms = now_ms
        last_valid_close = None
        last_valid_ms = entry_ms

        for r in rows:
            bar_open_ms = int(r[0])
            bar_high = float(r[2])
            bar_low = float(r[3])
            bar_close = float(r[4])
            bar_close_ms = int(r[6])

            if bar_open_ms >= expire_ms:
                break

            max_high = max(max_high, bar_high)
            min_low = min(min_low, bar_low)
            last_valid_close = bar_close
            last_valid_ms = min(bar_close_ms, expire_ms)

            # 같은 5분봉 내 동시 터치 시 보수적으로 손절(SL) 우선 판정
            if bar_low <= sl:
                closed = True
                outcome = "SL손절"
                exit_price = sl
                exit_ms = bar_close_ms
                break
            if bar_high >= tp:
                closed = True
                outcome = "TP익절"
                exit_price = tp
                exit_ms = bar_close_ms
                break

        if not closed and now_ms >= expire_ms:
            if last_valid_close is not None:
                exit_price = last_valid_close
                exit_ms = expire_ms
                raw_check = (exit_price - entry) / entry * 100.0 - ROUND_TRIP_FEE_PCT
                outcome = f"{expire_hours}h만료(수익)" if raw_check > 0 else f"{expire_hours}h만료(손실)"
                closed = True

        if not closed:
            remaining.append(pos)
            continue

        changed = True
        raw_pct = (exit_price - entry) / entry * 100.0
        net_roe = (raw_pct - ROUND_TRIP_FEE_PCT) * lev
        seed_pnl_pct = net_roe * (alloc_pct / 100.0)

        mfe_roe = ((max_high - entry) / entry * 100.0) * lev
        mae_roe = ((min_low - entry) / entry * 100.0) * lev

        stats["total"] += 1
        if net_roe > 0:
            stats["wins"] += 1
        else:
            stats["losses"] += 1

        if outcome == "TP익절":
            stats["tp_hits"] += 1
        elif outcome == "SL손절":
            stats["sl_hits"] += 1
        else:
            stats["expired"] += 1
        stats["sum_roe"] = round(stats["sum_roe"] + net_roe, 2)

        win_rate = (stats["wins"] / stats["total"] * 100.0) if stats["total"] > 0 else 0.0
        avg_roe = (stats["sum_roe"] / stats["total"]) if stats["total"] > 0 else 0.0

        elapsed_min = max(5, int((exit_ms - entry_ms) / 60_000))
        el_h, el_m = divmod(elapsed_min, 60)
        elapsed_str = f"{el_h}시간 {el_m}분" if el_h > 0 else f"{el_m}분"
        exit_dt_str = datetime.fromtimestamp(exit_ms / 1000.0, tz=KST).strftime("%m/%d %H:%M")

        icon = "🟢" if net_roe > 0 else "🔴"
        msg = (
            f"{icon} <b>[보조·가상결과] {sym}</b> (<code>{pos['tf']}</code> · <b>{outcome}</b>)\n"
            f"• 포착 구조: {pos['pattern']}\n"
            f"• 보유 경과: <code>{pos['entry_time_str']}</code> → <code>{exit_dt_str}</code> ({elapsed_str})\n"
            f"• 가격 변화: <code>{fmt_price(entry)}</code> → <code>{fmt_price(exit_price)}</code> ({raw_pct:+.2f}%)\n"
            f"• <b>가상 수익률(10배): ROE {net_roe:+.1f}%</b> (보조계좌 {seed_pnl_pct:+.2f}%)\n"
            f"• 구간 최고/최저(MFE/MAE): <b>+{mfe_roe:.1f}%</b> / <b>{mae_roe:.1f}%</b>\n\n"
            f"📊 <b>[보조 스캐너 누적 가상 성적]</b>\n"
            f"• 총 <b>{stats['total']}전 {stats['wins']}승 {stats['losses']}패</b> (승률 <b>{win_rate:.1f}%</b> · 평균 ROE <b>{avg_roe:+.1f}%</b>)\n"
            f"• 세부: TP익절 {stats['tp_hits']} / SL손절 {stats['sl_hits']} / 만료 {stats['expired']}"
        )
        send_telegram_text(msg)
        closed_ids.append(pos["id"])
        time.sleep(0.4)

    log_data["open"] = remaining
    log_data["closed_recent_ids"] = closed_ids[-200:]
    return changed


def fetch_klines_live(symbol, interval, limit, now_ms):
    url = "https://data-api.binance.vision/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit + 5}
    try:
        res = session.get(url, params=params, timeout=(4, 8))
        if res.status_code != 200:
            return None
        rows = res.json()
    except requests.RequestException:
        return None

    if not rows or len(rows) < 90:
        return None

    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"
    ])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["open_time"] = df["open_time"].astype(np.int64)
    df["close_time"] = df["close_time"].astype(np.int64)

    df = df[df["close_time"] <= now_ms].sort_values("open_time").reset_index(drop=True)
    if len(df) < 90:
        return None

    df["vol_ma20"] = df["volume"].rolling(20).mean()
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
    return df


def get_top_matched_symbols(max_coins=100):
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


def fetch_symbol_data(args):
    coin, now_ms = args
    sym = coin["symbol"]
    df_1h = fetch_klines_live(sym, "1h", LOOKBACK_BARS, now_ms)
    df_4h = fetch_klines_live(sym, "4h", LOOKBACK_BARS, now_ms)
    if df_1h is None or df_4h is None:
        return sym, None
    return sym, {"1h": df_1h, "4h": df_4h}


def detect_ascending_channel(coin, df, tf_label, candle_dt, last_close_ms):
    """패턴 1: 상승 평행채널 하단(0.0선) 또는 중단(0.5선) 눌림목 탐지"""
    df_sub = df.tail(LOOKBACK_BARS).reset_index(drop=True)
    n = len(df_sub)
    if n < 90:
        return None

    highs = df_sub["high"].values
    lows = df_sub["low"].values
    closes = df_sub["close"].values
    opens = df_sub["open"].values
    atr = float(df_sub["atr14"].iloc[-1])
    rsi = float(df_sub["rsi14"].iloc[-1])
    c_now = float(closes[-1])
    o_now = float(opens[-1])
    l_now = float(lows[-1])
    h_now = float(highs[-1])

    if np.isnan(atr) or atr <= 0 or rsi > MAX_RSI_SUPPORT:
        return None

    c_range = h_now - l_now
    if c_range <= 0:
        return None
    close_pos = (c_now - l_now) / c_range
    if close_pos < 0.48 or c_now < o_now * 0.996:
        return None

    swing = 4
    rolling_min = pd.Series(lows).rolling(window=swing * 2 + 1, center=True).min().values
    rolling_max = pd.Series(highs).rolling(window=swing * 2 + 1, center=True).max().values
    swing_lo = np.where(lows == rolling_min)[0].tolist()
    swing_hi = np.where(highs == rolling_max)[0].tolist()

    early_lo = [i for i in swing_lo if swing <= i <= int(n * 0.50)]
    if not early_lo:
        return None
    x1 = min(early_lo, key=lambda i: lows[i])
    y1 = lows[x1]

    best_cand = None
    best_score = -999.0

    for x2 in swing_lo:
        if x2 < x1 + 18 or x2 > n - 8:
            continue
        y2 = lows[x2]
        if y2 <= y1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        slope_pct_per_bar = (slope / y1) * 100.0
        if not (0.015 <= slope_pct_per_bar <= 0.45):
            continue

        check_span = np.arange(x1 + 1, n - 1)
        base_line = y1 + slope * (check_span - x1)
        if np.any(closes[check_span] < base_line * 0.990):
            continue

        hi_span = np.arange(x1 + 3, n - 3)
        if len(hi_span) < 10:
            continue
        dists = highs[hi_span] - (y1 + slope * (hi_span - x1))
        H_val = float(np.max(dists))
        ch_width_pct = (H_val / c_now) * 100.0
        if not (MIN_CH_WIDTH_PCT <= ch_width_pct <= MAX_CH_WIDTH_PCT):
            continue

        bot_touches = sum(
            1 for i in swing_lo if i >= x1 and abs(lows[i] - (y1 + slope * (i - x1))) / lows[i] <= 0.008
        )
        top_touches = sum(
            1 for i in swing_hi if i >= x1 and abs(highs[i] - (y1 + slope * (i - x1) + H_val)) / highs[i] <= 0.010
        )
        if bot_touches < 2 or top_touches < 1:
            continue

        x_now = n - 1
        bot_now = y1 + slope * (x_now - x1)
        mid_now = bot_now + 0.5 * H_val
        top_now = bot_now + H_val

        for lv, target_p, lv_name in [(0.0, bot_now, "0.0선(채널하단)"), (0.5, mid_now, "0.5선(채널중단)")]:
            if lv == 0.5 and rsi > 50.0:
                continue
            dist_pct = (c_now - target_p) / target_p * 100.0
            if not (-TOUCH_TOL_NEAR_PCT <= dist_pct <= TOUCH_TOL_FAR_PCT):
                continue
            if not (lows[-1] <= target_p * 1.0035 or lows[-2] <= (target_p - slope) * 1.0035):
                continue

            ref_sl = min(float(np.min(lows[-3:])) - 0.35 * atr, target_p - 1.1 * atr)
            sl_pct = (c_now - ref_sl) / c_now * 100.0
            if not (0.7 <= sl_pct <= 4.5):
                continue

            upside_to_top = (top_now - c_now) / c_now * 100.0
            if upside_to_top < sl_pct * 1.6:
                continue

            ref_tp = min(top_now * 0.996, c_now * (1.0 + (sl_pct * 2.2) / 100.0))
            tp_pct = (ref_tp - c_now) / c_now * 100.0
            rr_ratio = tp_pct / sl_pct

            sl_roe = (sl_pct + ROUND_TRIP_FEE_PCT) * LEVERAGE
            alloc_pct = min(MAX_MARGIN_ALLOC_PCT, (RISK_PER_TRADE_PCT / sl_roe) * 100.0)

            score = (
                bot_touches * 1.2
                + top_touches * 1.2
                + (1.0 if lv == 0.0 else 0.3)
                + (0.8 if tf_label == "4H" else 0.0)
                + (0.4 if coin["is_top30"] else 0.0)
                - abs(dist_pct) * 1.5
            )
            if score > best_score:
                best_score = score
                best_cand = {
                    "id": f"{coin['symbol']}_{tf_label}_{last_close_ms}",
                    "symbol": coin["symbol"],
                    "rank": coin["rank"],
                    "tf": tf_label,
                    "candle_time": candle_dt,
                    "candle_close_ms": last_close_ms,
                    "pattern": f"상승 평행채널 {lv_name}",
                    "touches": f"하단 {bot_touches}회 · 상단 {top_touches}회",
                    "ch_width_pct": ch_width_pct,
                    "rsi": rsi,
                    "entry": c_now,
                    "sl": ref_sl,
                    "sl_pct": sl_pct,
                    "sl_roe": sl_roe,
                    "tp": ref_tp,
                    "tp_pct": tp_pct,
                    "tp_roe": (tp_pct - ROUND_TRIP_FEE_PCT) * LEVERAGE,
                    "rr": rr_ratio,
                    "alloc_pct": alloc_pct,
                    "score": score,
                    "df": df_sub,
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "slope": slope,
                    "H": H_val,
                    "mode": "asc",
                }

    return best_cand


def detect_breakout_channel(coin, df, tf_label, candle_dt, last_close_ms):
    """패턴 2: 하락 추세선 돌파 후 피보나치 평행채널(0.0선 / 1.0선) 지지 리테스트"""
    df_sub = df.tail(LOOKBACK_BARS).reset_index(drop=True)
    n = len(df_sub)
    if n < 90:
        return None

    highs = df_sub["high"].values
    lows = df_sub["low"].values
    closes = df_sub["close"].values
    opens = df_sub["open"].values
    atr = float(df_sub["atr14"].iloc[-1])
    rsi = float(df_sub["rsi14"].iloc[-1])
    c_now = float(closes[-1])
    o_now = float(opens[-1])
    l_now = float(lows[-1])
    h_now = float(highs[-1])

    if np.isnan(atr) or atr <= 0 or rsi > MAX_RSI_SUPPORT:
        return None

    c_range = h_now - l_now
    if c_range <= 0:
        return None
    close_pos = (c_now - l_now) / c_range
    if close_pos < 0.48 or c_now < o_now * 0.996:
        return None

    swing = 4
    rolling_max = pd.Series(highs).rolling(window=swing * 2 + 1, center=True).max().values
    swing_hi = np.where(highs == rolling_max)[0].tolist()

    early_hi = [i for i in swing_hi if swing <= i <= int(n * 0.50)]
    if not early_hi:
        return None
    x1 = max(early_hi, key=lambda i: highs[i])
    y1 = highs[x1]

    cand_x2 = []
    for i in swing_hi:
        if i < x1 + 16 or i > n - 14 or highs[i] >= y1:
            continue
        slope = (highs[i] - y1) / (i - x1)
        mid = np.arange(x1 + 1, i)
        if np.all(highs[mid] <= (y1 + slope * (mid - x1)) * 1.012):
            cand_x2.append(i)
    if not cand_x2:
        return None

    x2 = max(cand_x2, key=lambda i: highs[i])
    y2 = highs[x2]
    slope = (y2 - y1) / (x2 - x1)

    post = np.arange(x2 + 1, n - 6)
    if len(post) < 4:
        return None
    brks = post[closes[post] > (y1 + slope * (post - x1)) * 1.006]
    if len(brks) == 0:
        return None

    post_sw = [i for i in swing_hi if brks[0] <= i <= n - 5]
    if not post_sw:
        return None
    heights = [highs[i] - (y1 + slope * (i - x1)) for i in post_sw]
    b_idx = int(np.argmax(heights))
    x3 = post_sw[b_idx]
    H_val = float(heights[b_idx])
    ch_width_pct = (H_val / c_now) * 100.0
    if not (MIN_CH_WIDTH_PCT <= ch_width_pct <= MAX_CH_WIDTH_PCT):
        return None

    x_now = n - 1
    l0_now = y1 + slope * (x_now - x1)
    l1_now = l0_now + H_val
    l2_now = l0_now + 2.0 * H_val

    for lv, target_p, lv_name in [(0.0, l0_now, "0.0선(돌파추세선)"), (1.0, l1_now, "1.0선(채널상단지지)")]:
        dist_pct = (c_now - target_p) / target_p * 100.0
        if not (-TOUCH_TOL_NEAR_PCT <= dist_pct <= TOUCH_TOL_FAR_PCT):
            continue
        if not (lows[-1] <= target_p * 1.0035 or lows[-2] <= (target_p - slope) * 1.0035):
            continue

        ref_sl = min(float(np.min(lows[-3:])) - 0.35 * atr, target_p - 1.1 * atr)
        sl_pct = (c_now - ref_sl) / c_now * 100.0
        if not (0.7 <= sl_pct <= 4.5):
            continue

        upper_target = l1_now if lv == 0.0 else l2_now
        upside = (upper_target - c_now) / c_now * 100.0
        if upside < sl_pct * 1.6:
            continue

        ref_tp = min(upper_target * 0.996, c_now * (1.0 + (sl_pct * 2.2) / 100.0))
        tp_pct = (ref_tp - c_now) / c_now * 100.0
        rr_ratio = tp_pct / sl_pct

        sl_roe = (sl_pct + ROUND_TRIP_FEE_PCT) * LEVERAGE
        alloc_pct = min(MAX_MARGIN_ALLOC_PCT, (RISK_PER_TRADE_PCT / sl_roe) * 100.0)

        score = (
            3.2
            + (0.8 if lv == 0.0 else 0.4)
            + (0.8 if tf_label == "4H" else 0.0)
            + (0.4 if coin["is_top30"] else 0.0)
            - abs(dist_pct) * 1.5
        )
        return {
            "id": f"{coin['symbol']}_{tf_label}_{last_close_ms}",
            "symbol": coin["symbol"],
            "rank": coin["rank"],
            "tf": tf_label,
            "candle_time": candle_dt,
            "candle_close_ms": last_close_ms,
            "pattern": f"피보나치 채널 {lv_name}",
            "touches": "돌파 후 리테스트 확인",
            "ch_width_pct": ch_width_pct,
            "rsi": rsi,
            "entry": c_now,
            "sl": ref_sl,
            "sl_pct": sl_pct,
            "sl_roe": sl_roe,
            "tp": ref_tp,
            "tp_pct": tp_pct,
            "tp_roe": (tp_pct - ROUND_TRIP_FEE_PCT) * LEVERAGE,
            "rr": rr_ratio,
            "alloc_pct": alloc_pct,
            "score": score,
            "df": df_sub,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "x3": x3,
            "slope": slope,
            "H": H_val,
            "mode": "brk",
        }

    return None


def make_channel_chart(sig):
    df = sig["df"]
    n = len(df)
    xs = np.arange(n)

    opens = df["open"].values
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    e20 = df["ema20"].values

    fig, ax = plt.subplots(figsize=(11.0, 5.6))

    up_mask = closes >= opens
    dn_mask = ~up_mask
    ax.vlines(xs[up_mask], lows[up_mask], highs[up_mask], color="#26a69a", linewidth=0.9)
    ax.vlines(xs[dn_mask], lows[dn_mask], highs[dn_mask], color="#ef5350", linewidth=0.9)
    ax.bar(
        xs[up_mask],
        np.maximum(closes[up_mask] - opens[up_mask], (highs[up_mask] - lows[up_mask]) * 0.04),
        bottom=opens[up_mask],
        color="#26a69a",
        width=0.62
    )
    ax.bar(
        xs[dn_mask],
        np.maximum(opens[dn_mask] - closes[dn_mask], (highs[dn_mask] - lows[dn_mask]) * 0.04),
        bottom=closes[dn_mask],
        color="#ef5350",
        width=0.62
    )
    ax.plot(xs, e20, color="#fb8c00", linewidth=1.0, alpha=0.8, label="EMA20")

    x1 = sig["x1"]
    ch_xs = np.arange(x1, n)
    line_0 = sig["y1"] + sig["slope"] * (ch_xs - x1)
    line_05 = line_0 + 0.5 * sig["H"]
    line_1 = line_0 + sig["H"]

    ax.plot(ch_xs, line_0, color="#1e88e5", linewidth=1.6, label="Channel 0.0")
    ax.plot(ch_xs, line_05, color="#5e35b1", linestyle=":", linewidth=1.2, label="Channel 0.5")
    ax.plot(ch_xs, line_1, color="#1e88e5", linestyle="--", linewidth=1.4, label="Channel 1.0")
    ax.fill_between(ch_xs, line_0, line_1, color="#1e88e5", alpha=0.07)

    if sig["mode"] == "brk":
        line_2 = line_0 + 2.0 * sig["H"]
        ax.plot(ch_xs, line_2, color="#8e24aa", linestyle="-.", linewidth=1.1, alpha=0.75, label="Channel 2.0")
        ax.scatter([sig["x1"], sig["x2"], sig["x3"]], [sig["y1"], sig["y2"], highs[sig["x3"]]], color="#1565c0", s=38, zorder=5)
    else:
        ax.scatter([sig["x1"], sig["x2"]], [sig["y1"], sig["y2"]], color="#1565c0", s=42, zorder=5)

    ax.axhline(sig["entry"], color="#2e7d32", linestyle="-.", linewidth=1.1, label=f"Entry {fmt_price(sig['entry'])}")
    ax.axhline(sig["sl"], color="#d32f2f", linestyle="--", linewidth=1.1, label=f"Ref SL {fmt_price(sig['sl'])}")
    ax.axhline(sig["tp"], color="#00897b", linestyle="--", linewidth=1.1, label=f"Ref TP {fmt_price(sig['tp'])}")
    ax.scatter([n - 1], [sig["entry"]], color="#00c853", s=85, zorder=6)

    mode_tag = "Asc Parallel Channel" if sig["mode"] == "asc" else "Fib Breakout Channel"
    ax.set_title(
        f"[SUB SCANNER] {sig['symbol']} ({sig['tf']} · {mode_tag}) | {sig['candle_time']} KST | RR {sig['rr']:.1f}:1"
    )
    ax.set_ylabel("Price (USDT)")
    ax.grid(True, alpha=0.22)
    ax.legend(loc="upper left", fontsize=7.8, ncol=3)

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def main():
    if not TOKEN or not CHAT_ID:
        raise RuntimeError("Telegram Secrets(TELEGRAM_TOKEN, TELEGRAM_CHAT_ID) 설정이 필요합니다.")

    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    log_data = load_log()

    # 1. 기존 추적 중인 가상 포지션 결과 먼저 판정 및 알림 발송
    log_changed = evaluate_open_signals(log_data, now_ms)

    open_syms = {p["symbol"] for p in log_data.get("open", [])}
    seen_ids = set(log_data.get("closed_recent_ids", [])) | {p["id"] for p in log_data.get("open", [])}

    # 2. 신규 평행채널 후보 스캔
    coins = get_top_matched_symbols(MAX_COINS)
    fetch_args = [(c, now_ms) for c in coins if c["symbol"] not in open_syms]

    data_map = {}
    with ThreadPoolExecutor(max_workers=20) as executor:
        for sym, bundle in executor.map(fetch_symbol_data, fetch_args):
            if bundle is not None:
                data_map[sym] = bundle

    candidates = []
    for c in coins:
        sym = c["symbol"]
        if sym not in data_map:
            continue

        best_for_coin = None
        for tf_key, tf_label in [("4h", "4H"), ("1h", "1H")]:
            df_tf = data_map[sym][tf_key]
            last_close_ms = int(df_tf["close_time"].iloc[-1])
            if (now_ms - last_close_ms) > MAX_CANDLE_AGE_MIN * 60_000:
                continue

            sig_id = f"{sym}_{tf_label}_{last_close_ms}"
            if sig_id in seen_ids:
                continue

            candle_dt = datetime.fromtimestamp(last_close_ms / 1000.0, tz=KST).strftime("%m/%d %H:%M")
            s1 = detect_ascending_channel(c, df_tf, tf_label, candle_dt, last_close_ms)
            s2 = detect_breakout_channel(c, df_tf, tf_label, candle_dt, last_close_ms)

            for s in (s1, s2):
                if s is not None and (best_for_coin is None or s["score"] > best_for_coin["score"]):
                    best_for_coin = s

        if best_for_coin is not None:
            candidates.append(best_for_coin)

    print(f"[Sub Scanner Complete] Open tracked: {len(log_data['open'])}, New candidates: {len(candidates)}")

    if candidates:
        candidates.sort(key=lambda x: x["score"], reverse=True)
        for sig in candidates[:MAX_ALERTS_PER_RUN]:
            expire_h = EXPIRE_HOURS_1H if sig["tf"] == "1H" else EXPIRE_HOURS_4H
            caption = (
                f"📐 <b>[보조·채널스캐너] {sig['symbol']}</b> (업비트 {sig['rank']}위 · <code>{sig['tf']}</code>)\n"
                f"• 마감 시각: <code>{sig['candle_time']}</code> KST\n"
                f"• 포착 구조: <b>{sig['pattern']}</b> ({sig['touches']})\n"
                f"• 채널 폭 / RSI: 폭 <b>{sig['ch_width_pct']:.1f}%</b> · RSI(14) <b>{sig['rsi']:.1f}</b>\n"
                f"• 보조 권장 비중: <b>10배 격리 · 총시드의 {sig['alloc_pct']:.1f}%</b> (손절 시 -{RISK_PER_TRADE_PCT:.1f}%)\n\n"
                f"🎯 <b>[시각 확인 후 진입 참고가]</b>\n"
                f"• 현재가(진입 참고): <code>{fmt_price(sig['entry'])}</code>\n"
                f"• 참고 손절(SL): <code>{fmt_price(sig['sl'])}</code> (-{sig['sl_pct']:.2f}% / ROE -{sig['sl_roe']:.1f}%)\n"
                f"• 참고 목표(TP): <code>{fmt_price(sig['tp'])}</code> (+{sig['tp_pct']:.2f}% / ROE +{sig['tp_roe']:.1f}% · <b>손익비 {sig['rr']:.1f}:1</b>)\n"
                f"⏱️ <i>가상 결과 자동 추적: TP/SL 도달 시 즉시 · 미도달 시 {expire_h}시간 뒤 정산</i>"
            )
            chart_buf = make_channel_chart(sig)
            send_telegram_photo(chart_buf, caption)

            log_data["open"].append({
                "id": sig["id"],
                "symbol": sig["symbol"],
                "rank": sig["rank"],
                "tf": sig["tf"],
                "pattern": sig["pattern"],
                "candle_close_ms": sig["candle_close_ms"],
                "entry_time_str": sig["candle_time"],
                "entry": round(sig["entry"], 8),
                "sl": round(sig["sl"], 8),
                "tp": round(sig["tp"], 8),
                "alloc_pct": round(sig["alloc_pct"], 2),
                "leverage": LEVERAGE,
                "expire_hours": expire_h,
            })
            log_changed = True
            time.sleep(0.5)

    if log_changed or not os.path.exists(LOG_FILE):
        save_log(log_data)


if __name__ == "__main__":
    main()
