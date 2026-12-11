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
# [코인 5년 백테스트 v12 설정] 4H/1D 추세 돌파 최종 조합 (리스크 1.3% + BTC 1D EMA50/200 정배열)
# ==========================================
START_KST_STR = "2021-12-11 08:00:00"
MAX_COINS = 80                  # 4H/1D 기준 5년 전 구간 80종목 전체 검증
LEVERAGE = 5                    # 추세 추종 전용 5배율
ROUND_TRIP_FEE_PCT = 0.08       # 왕복 수수료 (0.08% -> 5배 ROE -0.4%)

# [자금 관리 — v12 MDD 제어형] 건당 손절 시 시드의 1.3% 손실 고정 (증거금 상한 25%)
RISK_PER_TRADE_PCT = 1.3        # 1회 최대 손실 허용치 (시드 대비 1.3%)
MAX_MARGIN_ALLOC_PCT = 25.0     # 1회 최대 증거금 투입 상한 (시드 대비 25.0%)

# [포트폴리오 & 서킷 브레이커 — v11 다중 추세 포착 복원]
MAX_OPEN_POSITIONS = 3          # 최대 동시 보유 3종목 (총 증거금 75% 이내)
MIN_ENTRY_GAP_HOURS = 4         # 신규 진입 후 최소 4시간 추가 진입 간격
COOLDOWN_HOURS = 24             # 동일 종목 청산 후 24시간 재진입 금지
STREAK_LIMIT = 3                # 72시간 내 3연속 손절 시
PAUSE_HOURS_ON_STREAK = 48      # 48시간 매매 중단

# [추세 돌파(Breakout) & 윗꼬리 필터]
DONCHIAN_PERIOD = 30            # 4H 기준 30봉(5일) 박스권 상단 돌파 기준
VOL_BREAKOUT_MULT = 1.3         # 돌파 캔들 거래량 >= 20봉 평균 거래량의 1.3배
MIN_ADX = 20.0                  # 추세 강도 ADX(14) 20 이상 및 상승 중일 때만 진입
MAX_EXT_ATR = 3.2               # 개별 코인 4H EMA20 대비 3.2 ATR 초과 급등 과열 추격 방지
MAX_BREAKOUT_WICK_RATIO = 0.35  # [v12 신규] 돌파 캔들 전체 길이 대비 윗꼬리 35% 초과 시 제외
MIN_BREAKOUT_CLOSE_POS = 0.60   # [v12 신규] 돌파 캔들 종가가 고저 범위 상위 40%(0.60 이상) 마감 필수

# [BTC 1D 장기 정배열 & 과열 이격 필터]
BTC_1D_MAX_EXT_PCT = 28.0       # BTC 일봉 종가가 1D EMA50 대비 +28% 초과 과열 시 신규 진입 중단
BTC_1D_MAX_RSI = 78.0           # BTC 일봉 RSI(14) 78 초과 극과열 구간 신규 진입 중단

ATR_INIT_SL_MULT = 2.2          # 초기 손절폭 = 진입가 - 2.2 x ATR(14)
MIN_SL_PCT = 2.5                # 최소 손절폭 (2.5% -> 5배 ROE -12.9%)
MAX_SL_PCT = 9.0                # 최대 손절폭 (9.0% -> 5배 ROE -45.4%)
BE_TRIGGER_R = 1.5              # 수익 +1.5R 도달 시 본절 스탑 활성화
ATR_TRAIL_MULT = 2.8            # 샹들리에 트레일링 스탑 = 최고가 - 2.8 x ATR(14)

FILTER_4H_MS = 14400_000
FILTER_1D_MS = 86400_000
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
    files = {"photo": ("backtest_5y_v12_trend.png", img_buf, "image/png")}
    data = {"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"}
    resp = session.post(url, files=files, data=data, timeout=15)
    resp.raise_for_status()


def fetch_klines_range(symbol, interval, start_ms, end_ms, is_4h=False):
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

    if len(all_rows) < 80:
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
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

    # RSI(14) 계산
    delta = df["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi14"] = (100 - (100 / (1 + rs))).fillna(50.0)

    # ATR(14) 계산
    prev_close = df["close"].shift(1)
    tr = np.maximum(
        df["high"] - df["low"],
        np.maximum((df["high"] - prev_close).abs(), (df["low"] - prev_close).abs())
    )
    df["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    if is_4h:
        up_move = df["high"] - df["high"].shift(1)
        dn_move = df["low"].shift(1) - df["low"]
        plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)

        atr_safe = df["atr14"].replace(0, np.nan)
        plus_di = 100.0 * pd.Series(plus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
        minus_di = 100.0 * pd.Series(minus_dm).ewm(alpha=1 / 14, adjust=False).mean() / atr_safe
        dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        df["adx14"] = dx.ewm(alpha=1 / 14, adjust=False).mean().fillna(0.0)
        df["plus_di"] = plus_di.fillna(0.0)
        df["minus_di"] = minus_di.fillna(0.0)

        df["donchian_hi"] = df["high"].shift(1).rolling(DONCHIAN_PERIOD).max()
        c_arr = df["close"].values
        o_arr = df["open"].values
        h_arr = df["high"].values
        l_arr = df["low"].values
        d_hi = df["donchian_hi"].values
        v_arr = df["volume"].values
        v_ma = df["vol_ma20"].values
        e20 = df["ema20"].values
        e50 = df["ema50"].values
        atr = df["atr14"].values
        adx = df["adx14"].values
        adx_prev = df["adx14"].shift(1).values

        # [v12 신규] 돌파 캔들 윗꼬리 비율 및 종가 위치 계산
        c_range = h_arr - l_arr
        body_top = np.maximum(o_arr, c_arr)
        up_wick_pct = np.where(c_range > 0, (h_arr - body_top) / c_range, 1.0)
        close_pos = np.where(c_range > 0, (c_arr - l_arr) / c_range, 0.0)
        candle_quality_ok = (up_wick_pct <= MAX_BREAKOUT_WICK_RATIO) & (close_pos >= MIN_BREAKOUT_CLOSE_POS)

        sl_dist_pct = (ATR_INIT_SL_MULT * atr) / np.where(c_arr > 0, c_arr, 1.0) * 100.0
        ext_atr = (c_arr - e20) / np.where(atr > 0, atr, 1.0)

        breakout_ok = (
            (~np.isnan(d_hi))
            & (~np.isnan(v_ma))
            & (c_arr > d_hi)
            & (c_arr > o_arr)
            & candle_quality_ok
            & (v_arr >= v_ma * VOL_BREAKOUT_MULT)
            & (c_arr > e20)
            & (e20 > e50)
            & (adx >= MIN_ADX)
            & (adx > adx_prev)
            & (df["plus_di"].values > df["minus_di"].values)
            & (ext_atr <= MAX_EXT_ATR)
            & (sl_dist_pct >= MIN_SL_PCT)
            & (sl_dist_pct <= MAX_SL_PCT)
        )
        df["sig_breakout"] = breakout_ok
    else:
        df["sig_breakout"] = False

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

    df_4h = fetch_klines_range(sym, "4h", start_ms - 100 * FILTER_4H_MS, end_ms, is_4h=True)
    if df_4h is None:
        return sym, None

    # BTC EMA200 계산 워밍업을 위해 230일 전부터 일봉 조회
    df_1d = fetch_klines_range(sym, "1d", start_ms - 230 * FILTER_1D_MS, end_ms, is_4h=False)
    if df_1d is None:
        return sym, None

    ct_4h = df_4h["close_time"].values
    idx1d = np.searchsorted(df_1d["close_time"].values, ct_4h, side="right") - 1
    safe_1d = np.clip(idx1d, 0, len(df_1d) - 1)
    ok_1d = (idx1d >= 50) & (df_1d["close"].values[safe_1d] > df_1d["ema50"].values[safe_1d])

    df_4h["sig_breakout"] = df_4h["sig_breakout"].values & ok_1d
    time_to_idx = {int(t): i for i, t in enumerate(ct_4h)}

    return sym, {
        "4h": df_4h,
        "1d": df_1d,
        "time_to_idx": time_to_idx,
    }


def precompute_btc_macro_mask(btc_bundle, eval_times):
    df4 = btc_bundle.get("4h")
    df1d = btc_bundle.get("1d")
    if df4 is None or df1d is None:
        return np.ones(len(eval_times), dtype=bool)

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

    valid = (idx4 >= 50) & (idx1d >= 200)
    # [v12 핵심] BTC 일봉 골든크로스(EMA50 > EMA200) 정배열 + 과열 이격 제한 동시 충족
    golden_cross_1d = (c1d > e50_1d) & (e50_1d > e200_1d)
    not_overheated = (c1d <= e50_1d * (1.0 + BTC_1D_MAX_EXT_PCT / 100.0)) & (rsi1d <= BTC_1D_MAX_RSI)
    return valid & golden_cross_1d & not_overheated & (c4 > e50_4) & (chg_4h > -3.5)


def step_trend_position(pos, bar_low, bar_high, curr_atr, exit_time_str, exit_ym, exit_y):
    entry = pos["entry"]

    # 1. 직전 봉까지 확정된 트레일링/본절 스탑 먼저 체크
    if bar_low <= pos["sl"]:
        exit_p = pos["sl"]
        raw_pct = (exit_p - entry) / entry * 100.0
        net_roe = (raw_pct - ROUND_TRIP_FEE_PCT) * LEVERAGE
        pos["realized_roe"] = net_roe
        pos["exit_time"] = exit_time_str
        pos["exit_ym"] = exit_ym
        pos["exit_y"] = exit_y
        if pos["be_active"] and exit_p <= entry * 1.003:
            pos["outcome"] = "본절방어"
        elif net_roe > 0:
            pos["outcome"] = "트레일링익절"
        else:
            pos["outcome"] = "SL손절"
        return True

    # 2. 고점 갱신 및 +1.5R 본절 스탑 활성화
    if bar_high > pos["peak"]:
        pos["peak"] = bar_high

    if not pos["be_active"] and (pos["peak"] - entry) >= pos["init_sl_dist"] * BE_TRIGGER_R:
        pos["be_active"] = True
        pos["sl"] = max(pos["sl"], entry * 1.0025)

    use_atr = curr_atr if (not np.isnan(curr_atr) and curr_atr > 0) else pos["init_atr"]
    new_trail_sl = pos["peak"] - ATR_TRAIL_MULT * use_atr
    if new_trail_sl > pos["sl"]:
        pos["sl"] = new_trail_sl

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
        f"5-Year Trend Breakout v12 (Risk 1.3% + BTC 1D EMA50/200 + Wick Filter) ({start_str} ~ {end_str}) | Trades: {len(closed_trades)}"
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
    ref_4h = btc_bundle.get("4h")
    if ref_4h is None:
        raise RuntimeError("BTC 4h 5년 과거 데이터 조회 실패")

    sim_mask = (ref_4h["close_time"] >= start_ms) & (ref_4h["close_time"] <= end_ms)
    eval_times = ref_4h.loc[sim_mask, "close_time"].tolist()
    btc_macro_mask = precompute_btc_macro_mask(btc_bundle, eval_times)

    candidates_by_time = {}
    for c in coins:
        sym = c["symbol"]
        if sym not in bundles:
            continue
        df4 = bundles[sym]["4h"]
        valid_rows = np.where(df4["sig_breakout"].values)[0]
        ct_arr = df4["close_time"].values
        for idx in valid_rows:
            if idx < 60:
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
        step_cands = candidates_by_time.get(eval_ms)
        if not has_open and not step_cands:
            continue

        dt_kst = datetime.fromtimestamp(eval_ms / 1000.0, tz=KST)
        time_str = dt_kst.strftime("%y/%m/%d %H:%M")
        ym_str = dt_kst.strftime("%Y-%m")
        y_str = dt_kst.strftime("%Y")

        # 1. 보유 포지션 트레일링/본절 스탑 갱신
        if has_open:
            finished_syms = []
            for sym, pos in open_positions.items():
                b_obj = bundles.get(sym)
                if b_obj is None:
                    continue
                b_idx = b_obj["time_to_idx"].get(eval_ms)
                if b_idx is None:
                    continue
                df4 = b_obj["4h"]
                bar_low = float(df4["low"].iloc[b_idx])
                bar_high = float(df4["high"].iloc[b_idx])
                curr_atr = float(df4["atr14"].iloc[b_idx])

                if step_trend_position(pos, bar_low, bar_high, curr_atr, time_str, ym_str, y_str):
                    trade_pnl_pct = pos["realized_roe"] * (pos["alloc_pct"] / 100.0)
                    equity *= (1.0 + trade_pnl_pct / 100.0)
                    pos["seed_pnl_pct"] = trade_pnl_pct
                    pos["cum_return_pct"] = equity - 100.0
                    closed_trades.append(pos)
                    finished_syms.append(sym)
                    cooldown_until[sym] = eval_ms + COOLDOWN_HOURS * 3600_000

                    if pos["outcome"] == "SL손절":
                        recent_sl_times.append(eval_ms)
                        recent_sl_times = [t for t in recent_sl_times if eval_ms - t <= 72 * 3600_000]
                        if len(recent_sl_times) >= STREAK_LIMIT:
                            pause_until_ms = eval_ms + PAUSE_HOURS_ON_STREAK * 3600_000
                            recent_sl_times = []
                    elif pos["outcome"] == "트레일링익절":
                        recent_sl_times = []

            for sym in finished_syms:
                del open_positions[sym]

        # 2. 신규 추세 돌파 진입 검토 (v11 다중 포착 복원 + BTC 1D EMA50/200 정배열)
        if not step_cands or not btc_macro_mask[step_i]:
            continue
        if eval_ms < pause_until_ms:
            continue
        if len(open_positions) >= MAX_OPEN_POSITIONS:
            continue
        if eval_ms - last_entry_ms < MIN_ENTRY_GAP_HOURS * 3600_000:
            continue

        scored_sigs = []
        for c, idx in step_cands:
            sym = c["symbol"]
            if sym in open_positions or eval_ms < cooldown_until.get(sym, 0):
                continue

            df4 = bundles[sym]["4h"]
            c_now = float(df4["close"].iloc[idx])
            atr_now = float(df4["atr14"].iloc[idx])
            vol_ratio = float(df4["volume"].iloc[idx] / df4["vol_ma20"].iloc[idx])
            adx_now = float(df4["adx14"].iloc[idx])

            init_sl_dist = ATR_INIT_SL_MULT * atr_now
            init_sl = c_now - init_sl_dist
            sl_pct = (init_sl_dist / c_now) * 100.0
            sl_roe = (sl_pct + ROUND_TRIP_FEE_PCT) * LEVERAGE
            alloc_pct = min(MAX_MARGIN_ALLOC_PCT, (RISK_PER_TRADE_PCT / sl_roe) * 100.0)

            score = min(vol_ratio, 4.0) * 1.5 + (adx_now / 20.0) + (0.5 if c["is_top30"] else 0.0)
            scored_sigs.append({
                "symbol": sym,
                "rank": c["rank"],
                "entry": c_now,
                "sl": init_sl,
                "sl_pct": sl_pct,
                "init_sl_dist": init_sl_dist,
                "init_atr": atr_now,
                "alloc_pct": alloc_pct,
                "vol_ratio": vol_ratio,
                "score": score,
            })

        if scored_sigs:
            top_sig = max(scored_sigs, key=lambda x: x["score"])
            sym = top_sig["symbol"]
            open_positions[sym] = {
                "symbol": sym,
                "rank": top_sig["rank"],
                "sl_pct": top_sig["sl_pct"],
                "alloc_pct": top_sig["alloc_pct"],
                "vol_ratio": top_sig["vol_ratio"],
                "entry_time": time_str,
                "exit_time": "-",
                "exit_ym": ym_str,
                "exit_y": y_str,
                "entry": top_sig["entry"],
                "sl": top_sig["sl"],
                "init_sl_dist": top_sig["init_sl_dist"],
                "init_atr": top_sig["init_atr"],
                "peak": top_sig["entry"],
                "be_active": False,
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
        df4 = bundles[sym]["4h"]
        cur_p = float(df4["close"].iloc[-1])
        raw_pct = (cur_p - pos["entry"]) / pos["entry"] * 100.0
        net_roe = (raw_pct - ROUND_TRIP_FEE_PCT) * LEVERAGE
        pos["realized_roe"] = net_roe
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
            f"📊 <b>5년 백테스트 v12 (최종 조합) 결과 ({elapsed}초)</b>\n"
            f"• 조회 코인: {analyzed_coins}개 | 진입 거래 0건"
        )
        return

    trend_wins = [t for t in closed_trades if t["outcome"] == "트레일링익절"]
    be_saves = [t for t in closed_trades if t["outcome"] == "본절방어"]
    full_sls = [t for t in closed_trades if t["outcome"] == "SL손절"]
    pos_trades = [t for t in closed_trades if t["realized_roe"] > 0]

    win_rate = len(pos_trades) / len(closed_trades) * 100.0
    final_comp_pct = equity - 100.0
    simple_pct = sum(t["seed_pnl_pct"] for t in closed_trades)
    avg_win_roe = np.mean([t["realized_roe"] for t in trend_wins]) if trend_wins else 0.0
    avg_loss_roe = np.mean([t["realized_roe"] for t in full_sls]) if full_sls else 0.0
    rr_ratio = abs(avg_win_roe / avg_loss_roe) if avg_loss_roe != 0 else 0.0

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

    top_winners = sorted(closed_trades, key=lambda x: x["seed_pnl_pct"], reverse=True)[:5]

    lines = [
        f"📊 <b>코인 5배율 v12 (최종 추세 돌파 조합) 5년 백테스트 ({elapsed}초)</b>",
        f"• 검증 기간: <code>2021-12-11 08:00</code> ~ <code>{end_kst_str}</code> (KST)",
        f"• 최종 규칙: 상위 {analyzed_coins}개 · 리스크 {RISK_PER_TRADE_PCT}% · BTC 1D EMA50/200 정배열 · 윗꼬리 35% 제한",
        "",
        f"🏆 <b>[5년 종합 성과 요약]</b>",
        f"• 총 거래 횟수: <b>{len(closed_trades)}회</b> (추세익절 {len(trend_wins)}회 / 본절방어 {len(be_saves)}회 / 손절 {len(full_sls)}회)",
        f"• 전체 승률: <b>{win_rate:.1f}%</b> | 추세 손익비: <b>{rr_ratio:.2f} : 1</b>",
        f"• 평균 추세익절 ROE: <b>+{avg_win_roe:.1f}%</b> / 평균 손절 ROE: <b>{avg_loss_roe:.1f}%</b>",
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
    lines.append(f"🚀 <b>[5년 최고 수익 추세 Top 5]</b>")
    for rank_i, t in enumerate(top_winners, start=1):
        lines.append(
            f"{rank_i}. <b>{t['symbol']}</b> ({t['entry_time']}→{t['exit_time']}) "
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
        icon = "🟢" if t["outcome"] == "트레일링익절" else ("🟡" if t["outcome"] == "본절방어" else "🔴")
        lines.append(
            f"{idx}. {icon} <b>{t['symbol']}</b> [4h돌파·SL-{t['sl_pct']:.1f}%·비중{t['alloc_pct']:.1f}%] "
            f"({t['entry_time']}→{t['exit_time']}) | "
            f"<b>{t['outcome']}</b> | ROE <b>{t['realized_roe']:+.1f}%</b> (계좌 {t['seed_pnl_pct']:+.2f}%)"
        )

    send_telegram_text("\n".join(lines))

    chart_buf = make_5y_report_chart(
        closed_trades, yearly_rows, monthly_rows, "2021-12-11", end_kst_str[:10], final_comp_pct, simple_pct
    )
    send_telegram_photo(
        chart_buf,
        f"📈 <b>코인 5년 v12 최종 추세 돌파 수익률 곡선</b> (복리 <b>{final_comp_pct:+.2f}%</b> / MDD <b>{mdd:.2f}%</b>)"
    )


if __name__ == "__main__":
    main()
