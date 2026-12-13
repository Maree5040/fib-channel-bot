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
# [실전 텔레그램 알림봇 v12 설정] 5년 백테스트 검증 모델 (MDD -26.05% · 손익비 2.20:1)
# ==========================================
MAX_COINS = 80
LEVERAGE = 5                    # 추세 추종 전용 5배율
ROUND_TRIP_FEE_PCT = 0.08       # 왕복 수수료 (0.08% -> 5배 ROE -0.4%)

# [자금 관리 — v12 저낙폭 기준] 건당 손절 시 시드의 1.3% 손실 고정 (증거금 상한 25%)
RISK_PER_TRADE_PCT = 1.3        # 1회 최대 손실 허용치 (시드 대비 1.3%)
MAX_MARGIN_ALLOC_PCT = 25.0     # 1회 최대 증거금 투입 상한 (시드 대비 25.0%)
MAX_ALERTS_PER_RUN = 2          # 1회 마감당 최대 발송 알림 수 (동시 다발 진입 억제)

# [4H 추세 돌파 & 캔들 품질 파라미터]
DONCHIAN_PERIOD = 30            # 4H 기준 30봉(5일) 박스권 상단 돌파 기준
VOL_BREAKOUT_MULT = 1.3         # 돌파 캔들 거래량 >= 20봉 평균 거래량의 1.3배
MIN_ADX = 20.0                  # 추세 강도 ADX(14) 20 이상 및 상승 중일 때만 진입
MAX_EXT_ATR = 3.2               # 개별 코인 4H EMA20 대비 3.2 ATR 초과 급등 과열 추격 방지
MAX_BREAKOUT_WICK_RATIO = 0.35  # 돌파 캔들 전체 길이 대비 윗꼬리 35% 초과 시 제외
MIN_BREAKOUT_CLOSE_POS = 0.60   # 돌파 캔들 종가가 고저 범위 상위 40%(0.60 이상) 마감 필수

# [BTC 1D 장기 정배열 & 과열 이격 필터]
BTC_1D_MAX_EXT_PCT = 28.0       # BTC 일봉 종가가 1D EMA50 대비 +28% 초과 과열 시 진입 중단
BTC_1D_MAX_RSI = 78.0           # BTC 일봉 RSI(14) 78 초과 극과열 구간 진입 중단

# [ATR 기반 손절 & 본절/트레일링 기준]
ATR_INIT_SL_MULT = 2.2          # 초기 손절폭 = 진입가 - 2.2 x ATR(14)
MIN_SL_PCT = 2.5                # 최소 손절폭 (2.5% -> 5배 ROE -12.9%)
MAX_SL_PCT = 9.0                # 최대 손절폭 (9.0% -> 5배 ROE -45.4%)
BE_TRIGGER_R = 1.5              # 수익 +1.5R 도달 시 본절 스탑(+0.25%) 이동 권장
ATR_TRAIL_MULT = 2.8            # 샹들리에 트레일링 스탑 폭 = 최고가 - 2.8 x ATR(14)

MAX_CANDLE_AGE_MIN = 55         # 4시간봉 마감 후 55분 이내 신규 봉만 알림 (중복 발송 방지)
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
    files = {"photo": ("signal_v12_trend.png", img_buf, "image/png")}
    data = {"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"}
    resp = session.post(url, files=files, data=data, timeout=15)
    resp.raise_for_status()


def fetch_klines_live(symbol, interval, limit, now_ms, is_4h=False):
    url = "https://data-api.binance.vision/api/v3/klines"
    params = {"symbol": symbol, "interval": interval, "limit": limit + 5}
    try:
        res = session.get(url, params=params, timeout=(4, 8))
        if res.status_code != 200:
            return None
        rows = res.json()
    except requests.RequestException:
        return None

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
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()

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

    df_4h = fetch_klines_live(sym, "4h", 120, now_ms, is_4h=True)
    if df_4h is None:
        return sym, None

    # BTC 일봉 EMA200 계산 정확도를 위해 250봉 조회
    d_limit = 250 if sym == "BTCUSDT" else 80
    df_1d = fetch_klines_live(sym, "1d", d_limit, now_ms, is_4h=False)
    if df_1d is None:
        return sym, None

    return sym, {"4h": df_4h, "1d": df_1d}


def check_btc_v12_regime(btc_bundle):
    df4 = btc_bundle.get("4h")
    df1d = btc_bundle.get("1d")
    if df4 is None or df1d is None or len(df4) < 51 or len(df1d) < 200:
        return False, "BTC 데이터 부족"

    c4 = float(df4["close"].iloc[-1])
    o4 = float(df4["open"].iloc[-1])
    e50_4 = float(df4["ema50"].iloc[-1])
    chg_4h = (c4 - o4) / o4 * 100.0

    c1d = float(df1d["close"].iloc[-1])
    e50_1d = float(df1d["ema50"].iloc[-1])
    e200_1d = float(df1d["ema200"].iloc[-1])
    rsi1d = float(df1d["rsi14"].iloc[-1])

    if not (c1d > e50_1d and e50_1d > e200_1d):
        return False, f"BTC 1D 골든크로스 정배열 미충족 (EMA50 {e50_1d:,.0f} vs EMA200 {e200_1d:,.0f})"

    ext_1d_pct = (c1d - e50_1d) / e50_1d * 100.0
    if ext_1d_pct > BTC_1D_MAX_EXT_PCT or rsi1d > BTC_1D_MAX_RSI:
        return False, f"BTC 1D 과열 구간 차단 (이격 +{ext_1d_pct:.1f}% / RSI {rsi1d:.1f})"

    if c4 <= e50_4:
        return False, "BTC 4H EMA50 하회"

    if chg_4h <= -3.5:
        return False, f"BTC 4H 급락 감지 ({chg_4h:+.2f}%)"

    return True, f"BTC 1D 장기 정배열 정상 (이격 +{ext_1d_pct:.1f}% · RSI {rsi1d:.1f})"


def evaluate_4h_breakout(coin, bundle, now_ms):
    df4 = bundle["4h"]
    df1d = bundle["1d"]

    if len(df4) < 51 or len(df1d) < 51:
        return None

    # 1. 직전 마감 4시간봉이 방금 완성된 캔들(55분 이내)인지 확인해 중복 알림 방지
    last_close_ms = int(df4["close_time"].iloc[-1])
    if (now_ms - last_close_ms) > MAX_CANDLE_AGE_MIN * 60_000:
        return None

    # 2. 개별 코인 일봉(1D) 상승 추세(종가 > 1D EMA50) 확인
    if float(df1d["close"].iloc[-1]) <= float(df1d["ema50"].iloc[-1]):
        return None

    c_now = float(df4["close"].iloc[-1])
    o_now = float(df4["open"].iloc[-1])
    h_now = float(df4["high"].iloc[-1])
    l_now = float(df4["low"].iloc[-1])
    d_hi = float(df4["donchian_hi"].iloc[-1])
    v_now = float(df4["volume"].iloc[-1])
    v_ma = float(df4["vol_ma20"].iloc[-1])
    e20 = float(df4["ema20"].iloc[-1])
    e50 = float(df4["ema50"].iloc[-1])
    atr = float(df4["atr14"].iloc[-1])
    adx = float(df4["adx14"].iloc[-1])
    adx_prev = float(df4["adx14"].iloc[-2])
    plus_di = float(df4["plus_di"].iloc[-1])
    minus_di = float(df4["minus_di"].iloc[-1])

    if any(np.isnan(x) for x in [d_hi, v_ma, atr, adx, adx_prev]) or atr <= 0 or v_ma <= 0:
        return None

    # 3. 30봉 박스권 돌파 + 양봉 + 윗꼬리/종가위치 품질 검증
    if not (c_now > d_hi and c_now > o_now):
        return None

    c_range = h_now - l_now
    if c_range <= 0:
        return None
    up_wick_ratio = (h_now - c_now) / c_range
    close_pos = (c_now - l_now) / c_range
    if up_wick_ratio > MAX_BREAKOUT_WICK_RATIO or close_pos < MIN_BREAKOUT_CLOSE_POS:
        return None

    # 4. 거래량, 4H 정배열, ADX 상승, 과열 이격 검증
    vol_ratio = v_now / v_ma
    if vol_ratio < VOL_BREAKOUT_MULT:
        return None
    if not (c_now > e20 and e20 > e50):
        return None
    if not (adx >= MIN_ADX and adx > adx_prev and plus_di > minus_di):
        return None

    ext_atr = (c_now - e20) / atr
    if ext_atr > MAX_EXT_ATR:
        return None

    # 5. ATR 기반 손절폭 & 비중/본절/트레일링 수치 산출
    init_sl_dist = ATR_INIT_SL_MULT * atr
    init_sl = c_now - init_sl_dist
    sl_pct = (init_sl_dist / c_now) * 100.0
    if not (MIN_SL_PCT <= sl_pct <= MAX_SL_PCT):
        return None

    sl_roe = (sl_pct + ROUND_TRIP_FEE_PCT) * LEVERAGE
    alloc_pct = min(MAX_MARGIN_ALLOC_PCT, (RISK_PER_TRADE_PCT / sl_roe) * 100.0)

    be_trigger_price = c_now + init_sl_dist * BE_TRIGGER_R
    be_trigger_pct = (be_trigger_price - c_now) / c_now * 100.0
    be_trigger_roe = (be_trigger_pct - ROUND_TRIP_FEE_PCT) * LEVERAGE
    be_stop_price = c_now * 1.0025

    trail_dist = ATR_TRAIL_MULT * atr
    trail_pct = (trail_dist / c_now) * 100.0

    score = min(vol_ratio, 4.0) * 1.5 + (adx / 20.0) + (0.5 if coin["is_top30"] else 0.0)
    candle_dt = datetime.fromtimestamp(last_close_ms / 1000.0, tz=KST).strftime("%m/%d %H:%M")

    return {
        "symbol": coin["symbol"],
        "base": coin["base"],
        "rank": coin["rank"],
        "candle_time": candle_dt,
        "entry": c_now,
        "donchian_hi": d_hi,
        "brk_pct": (c_now - d_hi) / d_hi * 100.0,
        "vol_ratio": vol_ratio,
        "adx": adx,
        "sl": init_sl,
        "sl_pct": sl_pct,
        "sl_roe": sl_roe,
        "be_trigger_price": be_trigger_price,
        "be_trigger_pct": be_trigger_pct,
        "be_trigger_roe": be_trigger_roe,
        "be_stop_price": be_stop_price,
        "trail_dist": trail_dist,
        "trail_pct": trail_pct,
        "alloc_pct": alloc_pct,
        "score": score,
        "df4": df4,  # 오타 수정 완료
    }


def make_signal_chart(sig):
    df = sig["df4"].tail(75).reset_index(drop=True)
    n = len(df)
    xs = np.arange(n)

    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    d_hi = df["donchian_hi"].values
    e20 = df["ema20"].values
    e50 = df["ema50"].values

    fig, ax = plt.subplots(figsize=(10.5, 5.4))

    ax.vlines(xs, lows, highs, color="#90a4ae", linewidth=1.0, alpha=0.75)
    ax.plot(xs, closes, color="#263238", linewidth=1.5, label="4H Close")
    ax.plot(xs, d_hi, color="#1e88e5", linestyle="--", linewidth=1.3, label=f"30-Bar Box High ({fmt_price(sig['donchian_hi'])})")
    ax.plot(xs, e20, color="#fb8c00", linewidth=1.1, alpha=0.85, label="4H EMA20")
    ax.plot(xs, e50, color="#8e24aa", linewidth=1.1, alpha=0.85, label="4H EMA50")

    x_right = n - 1
    ax.axhline(sig["entry"], color="#2e7d32", linestyle="-.", linewidth=1.2, label=f"Entry {fmt_price(sig['entry'])}")
    ax.axhline(sig["be_trigger_price"], color="#00acc1", linestyle="--", linewidth=1.1, label=f"+1.5R BE Trigger {fmt_price(sig['be_trigger_price'])}")
    ax.axhline(sig["sl"], color="#e53935", linestyle="--", linewidth=1.2, label=f"Init SL {fmt_price(sig['sl'])}")
    ax.scatter([x_right], [sig["entry"]], color="#00c853", s=90, zorder=6)

    ax.set_title(
        f"{sig['symbol']} [4H Trend Breakout v12] | {sig['candle_time']} KST | Alloc {sig['alloc_pct']:.1f}% (5x)"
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
    btc_ok, btc_status = check_btc_v12_regime(btc_bundle)
    print(f"[BTC Regime] {btc_ok} - {btc_status}")
    if not btc_ok:
        return

    signals = []
    for c in coins:
        sym = c["symbol"]
        if sym not in bundles:
            continue
        sig = evaluate_4h_breakout(c, bundles[sym], now_ms)
        if sig is not None:
            signals.append(sig)

    print(f"[Scan Complete] Detected 4H breakout signals: {len(signals)}")
    if not signals:
        return

    signals.sort(key=lambda x: x["score"], reverse=True)
    for sig in signals[:MAX_ALERTS_PER_RUN]:
        caption = (
            f"🚀 <b>[v12 4H 추세 돌파 포착] {sig['symbol']}</b> (업비트 {sig['rank']}위)\n"
            f"• 기준봉: <code>4시간봉</code> ({sig['candle_time']} KST 마감)\n"
            f"• 돌파 강도: 30봉 고점(<code>{fmt_price(sig['donchian_hi'])}</code>) <b>+{sig['brk_pct']:.2f}% 돌파</b> "
            f"· 거래량 <b>{sig['vol_ratio']:.1f}배</b> · ADX <b>{sig['adx']:.1f}</b>\n"
            f"• 권장 비중: <b>5배 격리 · 총시드의 {sig['alloc_pct']:.1f}%</b> (손절 시 계좌 -{RISK_PER_TRADE_PCT:.1f}%)\n\n"
            f"🎯 <b>[주문 & 추세 트레일링 가이드]</b>\n"
            f"• 진입가: <code>{fmt_price(sig['entry'])}</code>\n"
            f"• <b>초기 손절(SL):</b> <code>{fmt_price(sig['sl'])}</code> (-{sig['sl_pct']:.2f}% / ROE -{sig['sl_roe']:.1f}%)\n"
            f"• <b>본절 보호 기준(+1.5R):</b> <code>{fmt_price(sig['be_trigger_price'])}</code> (+{sig['be_trigger_pct']:.2f}% / ROE +{sig['be_trigger_roe']:.1f}%)\n"
            f"  └ 도달 시 SL을 본절가(<code>{fmt_price(sig['be_stop_price'])}</code>)로 상향\n"
            f"• <b>추세 익절 방식:</b> 고정 목표가 없음 · 최고점 대비 <b>-{sig['trail_pct']:.1f}%</b> (<code>-{fmt_price(sig['trail_dist'])}</code>) 샹들리에 트레일링 스탑"
        )
        chart_buf = make_signal_chart(sig)
        send_telegram_photo(chart_buf, caption)
        time.sleep(0.5)


if __name__ == "__main__":
    main()
