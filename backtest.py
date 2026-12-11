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
# [게이트 미국 주식 선물 1년 양방향(LONG+SHORT) 백테스트 설정]
# ==========================================
START_KST_STR = "2025-12-11 08:00:00"
TARGET_MAX_LEVERAGE = 20        # 목표 최대 레버리지 (종목별 게이트 허용치 이하로 자동 제한)
ROUND_TRIP_FEE_PCT = 0.10       # 게이트 선물 왕복 테이커 수수료 반영 (편도 0.05% x 2)

# [자금 관리] 건당 손절 시 시드의 2.5% 손실 고정 (증거금 상한 20%)
RISK_PER_TRADE_PCT = 2.5        # 1회 최대 손실 허용치 (시드 대비 2.5%)
MAX_MARGIN_ALLOC_PCT = 20.0     # 1회 최대 증거금 투입 상한 (시드 대비 20.0%)

# [포트폴리오 & 서킷 브레이커]
MAX_OPEN_POSITIONS = 3          # 최대 동시 보유 3종목
MIN_ENTRY_GAP_HOURS = 1         # 신규 진입 후 최소 1시간 추가 진입 간격
COOLDOWN_HOURS = 12             # 동일 종목 청산 후 12시간 재진입 금지
STREAK_LIMIT = 2                # 24시간 내 2연속 손절 시
PAUSE_HOURS_ON_STREAK = 24      # 24시간 매매 중단

# Gate.io API는 최대 10,000개 과거 캔들 제한이 있으므로 1h(1년=8,760봉) + 4h 사용
CFG_1H = {"limit": 260, "swing": 5, "min_gap": 16, "max_drop": 0.40, "sec": 3600}
CFG_4H = {"limit": 120, "sec": 14400}

VOL_MULT = 0.8
ALLOW_WICK_PCT = 1.5
MAX_SPIKE_WICK = 0.09

# [손익비 & 50/30/20 분할 익절 설정]
MIN_SL_PCT = 0.45               # 최소 손절폭 (0.45% 미만 노이즈 차단)
MAX_SL_PCT = 2.00               # 최대 손절폭 (2.00% 초과 변동성 제외)
TP1_RR_MULT = 1.3               # TP1 = 손절폭의 1.3배 (50% 익절 + 본절 이동)
MIN_TP1_PCT = 1.6               # TP1 최소 목표폭 (1.6%)
TP2_RR_MULT = 2.4               # TP2 = 손절폭의 2.4배 (30% 추가 익절)
MIN_TP2_PCT = 2.8               # TP2 최소 목표폭 (2.8%)
TRAIL_PCT = 1.4                 # 잔여 20% 물량 최고/최저점 대비 1.4% 트레일링 스탑

ENTRY_TOL_NEAR = 0.35           # 지지/저항선 침범 허용폭 (0.35%)
ENTRY_TOL_FAR = 0.25            # 지지/저항선 이격 허용폭 (0.25%)
ENTRY_LEVELS = [0.0, 1.0, 2.0]  # 핵심 정수 레벨 전용

# 게이트 상장 주요 미국 주식 & ETF 티커 화이트리스트 (X/ON 접미사 자동 포함)
US_EQUITY_TICKERS = {
    "AAPL", "MSFT", "NVDA", "GOOGL", "GOOG", "AMZN", "META", "TSLA",
    "AVGO", "AMD", "INTC", "QCOM", "ARM", "MU", "TSM", "ASML", "SMCI",
    "ORCL", "CRM", "ADBE", "PLTR", "SNOW", "NET", "CRWD", "PANW", "CSCO",
    "IBM", "TXN", "AMAT", "LRCX", "MRVL", "ANET", "DELL", "HPQ",
    "NFLX", "DIS", "SPOT", "ROKU", "UBER", "ABNB", "DASH", "SHOP",
    "PYPL", "XYZ", "SQ", "COIN", "MSTR", "HOOD", "CRCL", "MARA", "RIOT",
    "CLSK", "SOFI", "AFRM", "UPST", "BABA", "PDD", "JD", "BIDU", "NIO",
    "XPEV", "LI", "TME", "FUTU", "WMT", "COST", "TGT", "HD", "LOW",
    "NKE", "MCD", "SBUX", "KO", "PEP", "PG", "JPM", "BAC", "GS", "MS",
    "WFC", "C", "V", "MA", "BLK", "SCHW", "UNH", "LLY", "JNJ", "PFE",
    "MRK", "ABBV", "AMGN", "GILD", "MRNA", "BNTX", "XOM", "CVX", "OXY",
    "BA", "GE", "LMT", "RTX", "NOC", "F", "GM", "RIVN", "LCID",
    "SPY", "QQQ", "IWM", "DIA", "TQQQ", "SQQQ", "SOXL", "SOXS",
    "ARKK", "GLD", "SLV", "TLT", "USO", "UNG"
}
# ==========================================

TOKEN = (os.environ.get("TELEGRAM_TOKEN") or "").strip()
CHAT_ID = (os.environ.get("TELEGRAM_CHAT_ID") or "").strip()
KST = timezone(timedelta(hours=9))
GATE_BASE = "https://api.gateio.ws/api/v4"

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
    files = {"photo": ("gate_us_stocks_1y.png", img_buf, "image/png")}
    data = {"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"}
    resp = session.post(url, files=files, data=data, timeout=15)
    resp.raise_for_status()


def get_gate_us_stock_contracts():
    url = f"{GATE_BASE}/futures/usdt/contracts"
    res = session.get(url, timeout=(5, 10)).json()
    stocks = []

    for c in res:
        if c.get("in_delisting"):
            continue
        name = c.get("name", "")
        if not name.endswith("_USDT"):
            continue

        base = name[:-5]
        lev_max = int(float(c.get("leverage_max", 10)))

        # 주식 티커 본명 또는 토큰화 주식 접미사(X, ON) 매칭
        is_stock_ticker = (
            base in US_EQUITY_TICKERS
            or (base.endswith("X") and base[:-1] in US_EQUITY_TICKERS)
            or (base.endswith("ON") and base[:-2] in US_EQUITY_TICKERS)
        )
        if not is_stock_ticker:
            continue

        # 코인 밈토큰과 티커가 겹치는 종목(고배율 50x 이상) 제외
        if lev_max > 25 and not base.endswith(("X", "ON")):
            continue

        eff_lev = max(1, min(TARGET_MAX_LEVERAGE, lev_max))
        stocks.append({
            "contract": name,
            "base": base,
            "lev": eff_lev,
            "lev_max": lev_max,
        })

    stocks.sort(key=lambda x: x["contract"])
    return stocks


def fetch_gate_candlesticks(contract, interval, start_sec, end_sec, interval_sec, is_1h=False):
    url = f"{GATE_BASE}/futures/usdt/candlesticks"
    # Gate.io 서버 최대 10,000개 과거 캔들 제한 준수
    earliest_allowed = end_sec - 9850 * interval_sec
    cur_from = max(start_sec, earliest_allowed)

    all_rows = []
    chunk_span = 1500 * interval_sec

    while cur_from < end_sec:
        cur_to = min(end_sec, cur_from + chunk_span)
        params = {
            "contract": contract,
            "interval": interval,
            "from": int(cur_from),
            "to": int(cur_to),
        }
        res = session.get(url, params=params, timeout=(5, 10))
        if res.status_code != 200:
            break
        rows = res.json()
        if isinstance(rows, list) and rows:
            all_rows.extend(rows)
        cur_from = cur_to + interval_sec
        time.sleep(0.03)

    if len(all_rows) < 90:
        return None

    parsed = []
    for r in all_rows:
        t_sec = int(r["t"])
        o = float(r["o"])
        h = float(r["h"])
        l = float(r["l"])
        c = float(r["c"])
        v = float(r.get("v", 0))
        parsed.append((t_sec * 1000, (t_sec + interval_sec) * 1000 - 1, o, h, l, c, v))

    df = pd.DataFrame(parsed, columns=[
        "open_time", "close_time", "open", "high", "low", "close", "volume"
    ])
    df = df.drop_duplicates(subset=["open_time"]).sort_values("open_time").reset_index(drop=True)

    # 주말/휴장 시간대 완전 정지 봉(변동 0 & 거래량 0) 제거하여 지표 왜곡 방지
    active_mask = ~((df["high"] == df["low"]) & (df["volume"] == 0))
    df = df.loc[active_mask].reset_index(drop=True)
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

    body_top = np.maximum(df["open"].values, df["close"].values)
    body_bot = np.minimum(df["open"].values, df["close"].values)
    df["up_wick_ratio"] = (df["high"].values - body_top) / np.where(body_top > 0, body_top, 1.0)
    df["dn_wick_ratio"] = (body_bot - df["low"].values) / np.where(body_bot > 0, body_bot, 1.0)

    if is_1h:
        o_arr = df["open"].values
        h_arr = df["high"].values
        l_arr = df["low"].values
        c_arr = df["close"].values
        c_prev = df["close"].shift(1).values

        body_pct = (c_arr - o_arr) / np.where(o_arr > 0, o_arr, 1.0) * 100.0
        c_range = h_arr - l_arr
        l_wick_pct = np.where(c_range > 0, (body_bot - l_arr) / c_range, 0.0)
        u_wick_pct = np.where(c_range > 0, (h_arr - body_top) / c_range, 0.0)
        c_pos = np.where(c_range > 0, (c_arr - l_arr) / c_range, 0.5)

        # 롱 캔들 트리거: 강한 양봉 OR 긴 아래꼬리 망치형 방어
        bull_candle = ((body_pct >= 0.35) & (c_pos >= 0.60)) | (
            (l_wick_pct >= 0.50) & (c_pos >= 0.65) & (c_arr >= c_prev * 0.998)
        )
        # 숏 캔들 트리거: 강한 음봉 OR 긴 위꼬리 유성형 저항
        bear_candle = ((body_pct <= -0.35) & (c_pos <= 0.40)) | (
            (u_wick_pct >= 0.50) & (c_pos <= 0.35) & (c_arr <= c_prev * 1.002)
        )

        low3 = df["low"].rolling(3).min().values
        high3 = df["high"].rolling(3).max().values
        sl_long_pct = (c_arr - low3 * 0.9965) / np.where(c_arr > 0, c_arr, 1.0) * 100.0
        sl_short_pct = (high3 * 1.0035 - c_arr) / np.where(c_arr > 0, c_arr, 1.0) * 100.0

        df["pre_long"] = (
            bull_candle
            & (df["rsi14"].values <= 56.0)
            & (sl_long_pct >= MIN_SL_PCT)
            & (sl_long_pct <= MAX_SL_PCT)
        )
        df["pre_short"] = (
            bear_candle
            & (df["rsi14"].values >= 44.0)
            & (sl_short_pct >= MIN_SL_PCT)
            & (sl_short_pct <= MAX_SL_PCT)
        )
    else:
        df["pre_long"] = False
        df["pre_short"] = False

    return df


def fetch_stock_bundle(args):
    stock, start_sec, end_sec = args
    contract = stock["contract"]
    df_1h = fetch_gate_candlesticks(
        contract, "1h", start_sec - (CFG_1H["limit"] + 20) * CFG_1H["sec"], end_sec, CFG_1H["sec"], is_1h=True
    )
    if df_1h is None:
        return contract, None

    df_4h = fetch_gate_candlesticks(
        contract, "4h", start_sec - (CFG_4H["limit"] + 20) * CFG_4H["sec"], end_sec, CFG_4H["sec"], is_1h=False
    )
    if df_4h is None:
        return contract, None

    return contract, {"1h": df_1h, "4h": df_4h}


def evaluate_bidirectional(stock, bundle, eval_ms, end_idx):
    df1 = bundle["1h"]
    df4 = bundle["4h"]

    idx4 = int(np.searchsorted(df4["close_time"].values, eval_ms, side="right")) - 1
    if idx4 < 25:
        return None

    c4 = float(df4["close"].iloc[idx4])
    ema20_4 = float(df4["ema20"].iloc[idx4])

    x_last = end_idx - 1
    can_long = bool(df1["pre_long"].iloc[x_last]) and (c4 > ema20_4)
    can_short = bool(df1["pre_short"].iloc[x_last]) and (c4 < ema20_4)
    if not (can_long or can_short):
        return None

    limit = CFG_1H["limit"]
    start_idx = max(0, end_idx - limit)
    n = end_idx - start_idx
    if n < 85:
        return None

    highs = df1["high"].values[start_idx:end_idx]
    lows = df1["low"].values[start_idx:end_idx]
    closes = df1["close"].values[start_idx:end_idx]
    vols = df1["volume"].values[start_idx:end_idx]
    vol_ma = df1["vol_ma20"].values[start_idx:end_idx]
    up_wick = df1["up_wick_ratio"].values[start_idx:end_idx]
    dn_wick = df1["dn_wick_ratio"].values[start_idx:end_idx]

    c_now = closes[-1]
    curr_rsi = float(df1["rsi14"].iloc[x_last])
    lev = stock["lev"]

    swing_order = CFG_1H["swing"]
    min_gap = CFG_1H["min_gap"]
    max_drop = CFG_1H["max_drop"]

    candidates = []

    # ==========================================
    # [1] LONG 시그널: 하락 추세선 돌파 후 상승 채널 지지 반등
    # ==========================================
    if can_long:
        recent_low = float(np.min(lows[-3:]))
        struct_sl = recent_low * 0.9965
        sl_dist_pct = (c_now - struct_sl) / c_now * 100.0

        rolling_max = pd.Series(highs).rolling(window=swing_order * 2 + 1, center=True).max().values
        swing_hi = np.where(highs == rolling_max)[0].tolist()

        early_hi = [i for i in swing_hi if swing_order <= i <= int(n * 0.55) and up_wick[i] <= MAX_SPIKE_WICK]
        if early_hi:
            x1 = max(early_hi, key=lambda i: highs[i])
            y1 = highs[x1]

            cand_x2 = []
            for i in swing_hi:
                if i < x1 + min_gap or i > n - 12 or highs[i] >= y1 or up_wick[i] > MAX_SPIKE_WICK:
                    continue
                if ((y1 - highs[i]) / y1) / (i - x1) * 100.0 > max_drop:
                    continue
                local_v = np.max(vols[max(0, i - 2):min(n, i + 3)])
                if not np.isnan(vol_ma[i]) and vol_ma[i] > 0 and local_v < vol_ma[i] * VOL_MULT:
                    continue
                slope = (highs[i] - y1) / (i - x1)
                mid = np.arange(x1 + 1, i)
                if np.all(highs[mid] <= (y1 + slope * (mid - x1)) * (1.0 + ALLOW_WICK_PCT / 100.0)):
                    cand_x2.append(i)

            if cand_x2:
                x2 = max(cand_x2, key=lambda i: highs[i])
                y2 = highs[x2]
                slope = (y2 - y1) / (x2 - x1)
                post = np.arange(x2 + 1, n - 6)
                if len(post) >= 4:
                    brks = post[closes[post] > (y1 + slope * (post - x1)) * 1.005]
                    if len(brks) > 0:
                        post_sw = [i for i in swing_hi if brks[0] <= i <= n - 6]
                        if post_sw:
                            heights = [highs[i] - (y1 + slope * (i - x1)) for i in post_sw]
                            b_idx = int(np.argmax(heights))
                            x3 = post_sw[b_idx]
                            H_val = heights[b_idx]
                            w_ratio = (highs[x3] - (y1 + slope * (x3 - x1))) / highs[x3]
                            if H_val > 0 and 0.02 <= w_ratio <= 0.45:
                                x_now = n - 1
                                l0_now = y1 + slope * (x_now - x1)
                                l0_prev = y1 + slope * ((x_now - 1) - x1)
                                rec = np.arange(max(x3, n - 12), n - 1)

                                for lv in ENTRY_LEVELS:
                                    lv_p = l0_now + lv * H_val
                                    lv_pp = l0_prev + lv * H_val
                                    if lv_p <= 0 or len(rec) == 0:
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

                                    sl_roe = (sl_dist_pct + ROUND_TRIP_FEE_PCT) * lev
                                    alloc_pct = min(MAX_MARGIN_ALLOC_PCT, (RISK_PER_TRADE_PCT / sl_roe) * 100.0)
                                    rr = tp2_pct / sl_dist_pct
                                    score = rr - abs(dist_pct) * 2.0 + (0.5 if lv == 0.0 else 0.25) + (0.4 if curr_rsi <= 42 else 0.0)

                                    candidates.append({
                                        "contract": stock["contract"],
                                        "base": stock["base"],
                                        "lev": lev,
                                        "side": "LONG",
                                        "lv": lv,
                                        "entry": c_now,
                                        "sl": struct_sl,
                                        "tp1": c_now * (1.0 + tp1_pct / 100.0),
                                        "tp2": c_now * (1.0 + tp2_pct / 100.0),
                                        "alloc_pct": alloc_pct,
                                        "score": score,
                                    })

    # ==========================================
    # [2] SHORT 시그널: 상승 추세선 이탈 후 하락 채널 저항 반락
    # ==========================================
    if can_short:
        recent_high = float(np.max(highs[-3:]))
        struct_sl = recent_high * 1.0035
        sl_dist_pct = (struct_sl - c_now) / c_now * 100.0

        rolling_min = pd.Series(lows).rolling(window=swing_order * 2 + 1, center=True).min().values
        swing_lo = np.where(lows == rolling_min)[0].tolist()

        early_lo = [i for i in swing_lo if swing_order <= i <= int(n * 0.55) and dn_wick[i] <= MAX_SPIKE_WICK]
        if early_lo:
            x1 = min(early_lo, key=lambda i: lows[i])
            y1 = lows[x1]

            cand_x2 = []
            for i in swing_lo:
                if i < x1 + min_gap or i > n - 12 or lows[i] <= y1 or dn_wick[i] > MAX_SPIKE_WICK:
                    continue
                if ((lows[i] - y1) / y1) / (i - x1) * 100.0 > max_drop:
                    continue
                local_v = np.max(vols[max(0, i - 2):min(n, i + 3)])
                if not np.isnan(vol_ma[i]) and vol_ma[i] > 0 and local_v < vol_ma[i] * VOL_MULT:
                    continue
                slope = (lows[i] - y1) / (i - x1)
                mid = np.arange(x1 + 1, i)
                if np.all(lows[mid] >= (y1 + slope * (mid - x1)) * (1.0 - ALLOW_WICK_PCT / 100.0)):
                    cand_x2.append(i)

            if cand_x2:
                x2 = min(cand_x2, key=lambda i: lows[i])
                y2 = lows[x2]
                slope = (y2 - y1) / (x2 - x1)
                post = np.arange(x2 + 1, n - 6)
                if len(post) >= 4:
                    brks = post[closes[post] < (y1 + slope * (post - x1)) * 0.995]
                    if len(brks) > 0:
                        post_sw = [i for i in swing_lo if brks[0] <= i <= n - 6]
                        if post_sw:
                            depths = [(y1 + slope * (i - x1)) - lows[i] for i in post_sw]
                            b_idx = int(np.argmax(depths))
                            x3 = post_sw[b_idx]
                            H_val = depths[b_idx]
                            w_ratio = ((y1 + slope * (x3 - x1)) - lows[x3]) / lows[x3]
                            if H_val > 0 and 0.02 <= w_ratio <= 0.45:
                                x_now = n - 1
                                l0_now = y1 + slope * (x_now - x1)
                                l0_prev = y1 + slope * ((x_now - 1) - x1)
                                rec = np.arange(max(x3, n - 12), n - 1)

                                for lv in ENTRY_LEVELS:
                                    lv_p = l0_now - lv * H_val
                                    lv_pp = l0_prev - lv * H_val
                                    if lv_p <= 0 or len(rec) == 0:
                                        continue
                                    # 숏은 저항선 바로 아래(-0.25%) ~ 살짝 돌파(+0.35%) 구간에서 진입
                                    dist_pct = (lv_p - c_now) / lv_p * 100.0
                                    if not (-ENTRY_TOL_NEAR <= dist_pct <= ENTRY_TOL_FAR):
                                        continue
                                    if not (highs[-1] >= lv_p * 0.9975 or highs[-2] >= lv_pp * 0.9975):
                                        continue
                                    if not np.any(closes[rec] < ((y1 + slope * (rec - x1)) - lv * H_val) * 0.996):
                                        continue

                                    tp1_pct = max(MIN_TP1_PCT, sl_dist_pct * TP1_RR_MULT)
                                    ch_tp2_p = l0_now - (lv + 0.5) * H_val
                                    ch_dn = (c_now - ch_tp2_p) / c_now * 100.0
                                    if ch_dn < MIN_TP2_PCT:
                                        continue
                                    tp2_pct = min(ch_dn, max(MIN_TP2_PCT, sl_dist_pct * TP2_RR_MULT))

                                    sl_roe = (sl_dist_pct + ROUND_TRIP_FEE_PCT) * lev
                                    alloc_pct = min(MAX_MARGIN_ALLOC_PCT, (RISK_PER_TRADE_PCT / sl_roe) * 100.0)
                                    rr = tp2_pct / sl_dist_pct
                                    score = rr - abs(dist_pct) * 2.0 + (0.5 if lv == 0.0 else 0.25) + (0.4 if curr_rsi >= 58 else 0.0)

                                    candidates.append({
                                        "contract": stock["contract"],
                                        "base": stock["base"],
                                        "lev": lev,
                                        "side": "SHORT",
                                        "lv": lv,
                                        "entry": c_now,
                                        "sl": struct_sl,
                                        "tp1": c_now * (1.0 - tp1_pct / 100.0),
                                        "tp2": c_now * (1.0 - tp2_pct / 100.0),
                                        "alloc_pct": alloc_pct,
                                        "score": score,
                                    })

    if not candidates:
        return None
    return max(candidates, key=lambda x: x["score"])


def step_position(pos, bar_low, bar_high, exit_time_str, exit_ym):
    entry = pos["entry"]
    lev = pos["lev"]
    is_long = (pos["side"] == "LONG")

    def calc_roe(exit_p, weight):
        raw_pct = ((exit_p - entry) / entry * 100.0) if is_long else ((entry - exit_p) / entry * 100.0)
        net_roe = (raw_pct - ROUND_TRIP_FEE_PCT) * lev
        return net_roe * weight

    if is_long:
        if pos["stage"] == 0:
            if bar_low <= pos["sl"]:
                pos["realized_roe"] += calc_roe(pos["sl"], 1.0)
                pos["rem"] = 0.0
                pos["outcome"] = "SL손절"
                pos["exit_time"] = exit_time_str
                pos["exit_ym"] = exit_ym
                return True
            if bar_high >= pos["tp1"]:
                pos["realized_roe"] += calc_roe(pos["tp1"], 0.50)
                pos["rem"] = 0.50
                pos["sl"] = entry * 1.0020
                pos["ext"] = bar_high
                pos["stage"] = 1

        if pos["stage"] == 1:
            pos["ext"] = max(pos["ext"], bar_high)
            if bar_low <= pos["sl"]:
                pos["realized_roe"] += calc_roe(pos["sl"], 0.50)
                pos["rem"] = 0.0
                pos["outcome"] = "TP1익절+본절"
                pos["exit_time"] = exit_time_str
                pos["exit_ym"] = exit_ym
                return True
            if bar_high >= pos["tp2"]:
                pos["realized_roe"] += calc_roe(pos["tp2"], 0.30)
                pos["rem"] = 0.20
                pos["sl"] = pos["tp1"]
                pos["stage"] = 2

        if pos["stage"] == 2:
            pos["ext"] = max(pos["ext"], bar_high)
            trail_sl = max(pos["sl"], pos["ext"] * (1.0 - TRAIL_PCT / 100.0))
            if bar_low <= trail_sl:
                pos["realized_roe"] += calc_roe(trail_sl, 0.20)
                pos["rem"] = 0.0
                pos["outcome"] = "TP2+트레일링"
                pos["exit_time"] = exit_time_str
                pos["exit_ym"] = exit_ym
                return True
    else:
        # SHORT 포지션 진행
        if pos["stage"] == 0:
            if bar_high >= pos["sl"]:
                pos["realized_roe"] += calc_roe(pos["sl"], 1.0)
                pos["rem"] = 0.0
                pos["outcome"] = "SL손절"
                pos["exit_time"] = exit_time_str
                pos["exit_ym"] = exit_ym
                return True
            if bar_low <= pos["tp1"]:
                pos["realized_roe"] += calc_roe(pos["tp1"], 0.50)
                pos["rem"] = 0.50
                pos["sl"] = entry * 0.9980
                pos["ext"] = bar_low
                pos["stage"] = 1

        if pos["stage"] == 1:
            pos["ext"] = min(pos["ext"], bar_low)
            if bar_high >= pos["sl"]:
                pos["realized_roe"] += calc_roe(pos["sl"], 0.50)
                pos["rem"] = 0.0
                pos["outcome"] = "TP1익절+본절"
                pos["exit_time"] = exit_time_str
                pos["exit_ym"] = exit_ym
                return True
            if bar_low <= pos["tp2"]:
                pos["realized_roe"] += calc_roe(pos["tp2"], 0.30)
                pos["rem"] = 0.20
                pos["sl"] = pos["tp1"]
                pos["stage"] = 2

        if pos["stage"] == 2:
            pos["ext"] = min(pos["ext"], bar_low)
            trail_sl = min(pos["sl"], pos["ext"] * (1.0 + TRAIL_PCT / 100.0))
            if bar_high >= trail_sl:
                pos["realized_roe"] += calc_roe(trail_sl, 0.20)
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
        f"Gate.io US Stocks Bi-Directional (Long+Short) 1Y Backtest ({start_str} ~ {end_str}) | Trades: {len(closed_trades)}"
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
    start_sec = int(start_dt.timestamp())
    end_sec = int(datetime.now(timezone.utc).timestamp())

    stocks = get_gate_us_stock_contracts()
    if not stocks:
        raise RuntimeError("Gate.io에서 활성화된 미국 주식 선물 종목을 찾지 못했습니다.")

    fetch_args = [(s, start_sec, end_sec) for s in stocks]
    bundles = {}
    with ThreadPoolExecutor(max_workers=12) as executor:
        for contract, b in executor.map(fetch_stock_bundle, fetch_args):
            if b is not None:
                bundles[contract] = b

    if not bundles:
        raise RuntimeError("Gate.io 미국 주식 캔들 데이터 조회 실패")

    # 전체 주식 캔들 타임스탬프 합집합을 시간순으로 순회
    all_close_times = set()
    for b in bundles.values():
        mask = (b["1h"]["close_time"] >= start_sec * 1000) & (b["1h"]["close_time"] <= end_sec * 1000)
        all_close_times.update(b["1h"].loc[mask, "close_time"].tolist())
    eval_times = sorted(all_close_times)

    equity = 100.0
    open_positions = {}
    cooldown_until = {}
    closed_trades = []
    recent_sl_times = []
    pause_until_ms = 0
    last_entry_ms = 0
    last_eval_idx = {c: -1 for c in bundles}

    for eval_ms in eval_times:
        dt_kst = datetime.fromtimestamp(eval_ms / 1000.0, tz=KST)
        time_str = dt_kst.strftime("%y/%m/%d %H:%M")
        ym_str = dt_kst.strftime("%Y-%m")

        # 1. 보유 포지션 익절/손절 갱신
        finished_contracts = []
        for contract, pos in open_positions.items():
            df1 = bundles[contract]["1h"]
            b_idx = int(np.searchsorted(df1["close_time"].values, eval_ms, side="right")) - 1
            if b_idx < 0 or df1["close_time"].iloc[b_idx] != eval_ms:
                continue
            bar_low = float(df1["low"].iloc[b_idx])
            bar_high = float(df1["high"].iloc[b_idx])
            if step_position(pos, bar_low, bar_high, time_str, ym_str):
                trade_pnl_pct = pos["realized_roe"] * (pos["alloc_pct"] / 100.0)
                equity *= (1.0 + trade_pnl_pct / 100.0)
                pos["seed_pnl_pct"] = trade_pnl_pct
                pos["cum_return_pct"] = equity - 100.0
                closed_trades.append(pos)
                finished_contracts.append(contract)
                cooldown_until[contract] = eval_ms + COOLDOWN_HOURS * 3600_000

                if pos["outcome"] == "SL손절":
                    recent_sl_times.append(eval_ms)
                    recent_sl_times = [t for t in recent_sl_times if eval_ms - t <= 24 * 3600_000]
                    if len(recent_sl_times) >= STREAK_LIMIT:
                        pause_until_ms = eval_ms + PAUSE_HOURS_ON_STREAK * 3600_000
                        recent_sl_times = []
                else:
                    recent_sl_times = []

        for contract in finished_contracts:
            del open_positions[contract]

        # 2. 서킷 브레이커 / 동시 보유 한도 확인
        if eval_ms < pause_until_ms:
            continue
        if len(open_positions) >= MAX_OPEN_POSITIONS:
            continue
        if eval_ms - last_entry_ms < MIN_ENTRY_GAP_HOURS * 3600_000:
            continue

        candidates = []
        for s in stocks:
            contract = s["contract"]
            if contract in open_positions or contract not in bundles:
                continue
            if eval_ms < cooldown_until.get(contract, 0):
                continue

            df1 = bundles[contract]["1h"]
            idx = int(np.searchsorted(df1["close_time"].values, eval_ms, side="right")) - 1
            if idx < 85 or idx == last_eval_idx[contract]:
                continue
            last_eval_idx[contract] = idx

            if not (df1["pre_long"].iloc[idx] or df1["pre_short"].iloc[idx]):
                continue

            sig = evaluate_bidirectional(s, bundles[contract], eval_ms, idx + 1)
            if sig is not None:
                candidates.append(sig)

        if candidates:
            top_sig = max(candidates, key=lambda x: x["score"])
            c_name = top_sig["contract"]
            open_positions[c_name] = {
                "contract": c_name,
                "base": top_sig["base"],
                "lev": top_sig["lev"],
                "side": top_sig["side"],
                "lv": top_sig["lv"],
                "alloc_pct": top_sig["alloc_pct"],
                "entry_time": time_str,
                "exit_time": "-",
                "exit_ym": ym_str,
                "entry": top_sig["entry"],
                "sl": top_sig["sl"],
                "tp1": top_sig["tp1"],
                "tp2": top_sig["tp2"],
                "ext": top_sig["entry"],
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

    for contract, pos in list(open_positions.items()):
        df1 = bundles[contract]["1h"]
        cur_p = float(df1["close"].iloc[-1])
        is_long = (pos["side"] == "LONG")
        raw_pct = ((cur_p - pos["entry"]) / pos["entry"] * 100.0) if is_long else ((pos["entry"] - cur_p) / pos["entry"] * 100.0)
        net_roe = (raw_pct - ROUND_TRIP_FEE_PCT) * pos["lev"]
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
            f"📊 <b>게이트 미국 주식 1년 양방향 백테스트 ({elapsed}초)</b>\n"
            f"• 조회된 미국 주식 계약 수: {len(bundles)}개\n"
            f"• 진입 조건을 통과한 거래가 0건입니다."
        )
        return

    wins = [t for t in closed_trades if t["realized_roe"] > 0]
    losses = [t for t in closed_trades if t["realized_roe"] <= 0]
    win_rate = len(wins) / len(closed_trades) * 100.0
    final_comp_pct = equity - 100.0
    simple_pct = sum(t["seed_pnl_pct"] for t in closed_trades)
    avg_win_roe = np.mean([t["realized_roe"] for t in wins]) if wins else 0.0
    avg_loss_roe = np.mean([t["realized_roe"] for t in losses]) if losses else 0.0

    longs = [t for t in closed_trades if t["side"] == "LONG"]
    shorts = [t for t in closed_trades if t["side"] == "SHORT"]
    wr_long = (sum(1 for t in longs if t["realized_roe"] > 0) / len(longs) * 100.0) if longs else 0.0
    wr_short = (sum(1 for t in shorts if t["realized_roe"] > 0) / len(shorts) * 100.0) if shorts else 0.0
    pnl_long = sum(t["seed_pnl_pct"] for t in longs)
    pnl_short = sum(t["seed_pnl_pct"] for t in shorts)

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

    lines = [
        f"📊 <b>게이트(Gate) 미국 주식 1년 양방향 백테스트 ({elapsed}초)</b>",
        f"• 분석 대상: 게이트 상장 미국 주식·ETF 선물 <b>{len(bundles)}개</b> (1H 채널 + 4H 추세)",
        f"• 검증 기간: <code>2025-12-11 08:00</code> ~ <code>{end_kst_str}</code> (KST)",
        f"• 자금 규칙: 최대 {TARGET_MAX_LEVERAGE}배 · 건당 리스크 {RISK_PER_TRADE_PCT}% · 50/30/20 익절",
        "",
        f"🏆 <b>[1년 종합 성과 요약]</b>",
        f"• 총 거래 횟수: <b>{len(closed_trades)}회</b> (익절 {len(wins)}회 / 손절 {len(losses)}회)",
        f"  └ <b>LONG:</b> {len(longs)}회 (승률 {wr_long:.1f}% / 단리 {pnl_long:+.1f}%)",
        f"  └ <b>SHORT:</b> {len(shorts)}회 (승률 {wr_short:.1f}% / 단리 {pnl_short:+.1f}%)",
        f"• 전체 승률: <b>{win_rate:.1f}%</b>",
        f"• 평균 익절 ROE: <b>+{avg_win_roe:.1f}%</b> / 평균 손절 ROE: <b>{avg_loss_roe:.1f}%</b>",
        f"• 최대 낙폭(MDD): <b>{mdd:.2f}%</b>",
        f"• 단리 누적 수익률: <b>{simple_pct:+.2f}%</b>",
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
        side_tag = "롱" if t["side"] == "LONG" else "숏"
        lines.append(
            f"{idx}. {icon} <b>{t['contract']}</b> [{side_tag}·{t['lev']}x·{t['lv']}선·비중{t['alloc_pct']:.1f}%] "
            f"({t['entry_time']}→{t['exit_time']}) | "
            f"<b>{t['outcome']}</b> | ROE <b>{t['realized_roe']:+.1f}%</b> (계좌 {t['seed_pnl_pct']:+.2f}%)"
        )

    send_telegram_text("\n".join(lines))

    chart_buf = make_1y_report_chart(
        closed_trades, monthly_rows, "2025-12-11", end_kst_str[:10], final_comp_pct, simple_pct
    )
    send_telegram_photo(
        chart_buf,
        f"📈 <b>게이트 미국 주식 1년 양방향 수익률 곡선</b> (복리 <b>{final_comp_pct:+.2f}%</b> / 단리 <b>{simple_pct:+.2f}%</b>)"
    )


if __name__ == "__main__":
    main()
