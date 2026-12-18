#!/usr/bin/env python3
"""日本株 下落リスクモニター: 引け後に risk.json を生成する(Yahoo!ファイナンス / yfinance)。

価格と出来高だけで計算する簡易版です。信用残・貸株残・逆日歩・決算日・貸借区分は未反映です。
"""
import datetime as dt
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("risk.json")
UNIVERSE_CSV = Path("universe.csv")
JPX_URL = "https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.xls"
MARKET_TICKER = "1306.T"  # TOPIX連動ETF(TOPIXの代わり)
LIQ_MIN = 5e8             # 20日平均売買代金の下限(円)
TOP_N = 50
MIN_SCORE = 30
BATCH = 100
JST = dt.timezone(dt.timedelta(hours=9))


# ---------- 銘柄一覧 ----------
def load_universe():
    try:
        import requests
        r = requests.get(JPX_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        r.raise_for_status()
        df = pd.read_excel(io.BytesIO(r.content))
        df = df[df["市場・商品区分"].astype(str).str.contains("プライム")]
        uni = {str(c).strip(): str(n).strip() for c, n in zip(df["コード"], df["銘柄名"])}
        if len(uni) > 500:
            print(f"JPX銘柄一覧: プライム {len(uni)}銘柄")
            return uni
    except Exception as e:  # noqa: BLE001
        print("JPX銘柄一覧の取得に失敗:", e)
    df = pd.read_csv(UNIVERSE_CSV, dtype=str)
    uni = {r.code.strip(): r.name.strip() for r in df.itertuples()}
    print(f"universe.csv を使用: {len(uni)}銘柄")
    return uni


# ---------- 価格取得 ----------
def download(codes):
    import yfinance as yf
    out = {}
    tickers = [c + ".T" for c in codes]
    for i in range(0, len(tickers), BATCH):
        part = tickers[i:i + BATCH]
        raw = None
        for attempt in range(3):
            try:
                raw = yf.download(part, period="1y", interval="1d", group_by="ticker",
                                  auto_adjust=True, threads=True, progress=False)
                break
            except Exception as e:  # noqa: BLE001
                print("再試行:", e)
                time.sleep(5 * (attempt + 1))
        if raw is None or raw.empty:
            continue
        for t in part:
            try:
                d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
                if len(d) >= 80:
                    out[t[:-2]] = d
            except KeyError:
                pass
        time.sleep(2)
    return out


# ---------- 計算 ----------
def rsi14(c):
    d = c.diff()
    g = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    v = 100 - 100 / (1 + g / l.replace(0, np.nan))
    return float(v.iloc[-1]) if np.isfinite(v.iloc[-1]) else 50.0


def market_state(df):
    c = df["Close"]
    ma20 = c.rolling(20).mean()
    env, why = 0, []
    if c.iloc[-1] < ma20.iloc[-1]:
        env += 5; why.append("TOPIX連動ETFが20日線割れ")
    if ma20.iloc[-1] < ma20.iloc[-6]:
        env += 5; why.append("20日線が下向き")
    if c.iloc[-1] / c.iloc[-2] - 1 <= -0.01:
        env += 5; why.append("当日1%以上下落")
    risk = "高" if env >= 10 else "中" if env >= 5 else "低"
    return {"env": env, "risk": risk, "why": why,
            "ret20": float(c.iloc[-1] / c.iloc[-21] - 1), "date": df.index[-1].strftime("%Y-%m-%d")}


def score_stock(df, mkt):
    c, h, l, o, v = df["Close"], df["High"], df["Low"], df["Open"], df["Volume"]
    close, prev = float(c.iloc[-1]), float(c.iloc[-2])
    ma20, ma60 = c.rolling(20).mean(), c.rolling(60).mean()
    ret = c.pct_change()
    excl = []
    turnover = float((c * v).tail(20).mean())
    if turnover < LIQ_MIN:
        excl.append(f"20日平均売買代金が{LIQ_MIN / 1e8:.0f}億円未満")
    if close / prev - 1 <= -0.10:
        excl.append("前日比-10%以下(空売り価格規制の対象となる可能性)")

    reasons = []
    t = 0
    if close < ma20.iloc[-1]: t += 8; reasons.append("20日線割れ")
    if close < ma60.iloc[-1]: t += 6; reasons.append("60日線割れ")
    if ma20.iloc[-1] < ma20.iloc[-6]: t += 6; reasons.append("20日線が下向き")
    rh, ph = h.tail(10).max(), h.iloc[-20:-10].max()
    if rh < ph: t += 8; reasons.append("高値切り下げ")
    rl, pl = l.tail(10).min(), l.iloc[-20:-10].min()
    if rl < pl: t += 6; reasons.append("安値切り下げ")
    if close < c.iloc[-21:-1].min(): t += 6; reasons.append("直近20日の安値(終値)を割れ")

    f = 0
    r20, v20 = ret.tail(20), v.tail(20)
    dn, up = v20[r20 < 0].mean(), v20[r20 > 0].mean()
    if np.isfinite(dn) and np.isfinite(up) and up > 0:
        ratio = dn / up
        if ratio >= 1.3: f += 10; reasons.append("下落日の出来高が多い")
        elif ratio >= 1.0: f += 5; reasons.append("下落日の出来高がやや多い")
    rel = float(close / c.iloc[-21] - 1) - mkt["ret20"]
    if rel <= -0.05: f += 10; reasons.append("TOPIX比で大きく弱い")
    elif rel <= -0.02: f += 5; reasons.append("TOPIX比で弱い")
    avgv = v.iloc[-21:-1].mean()
    if avgv > 0 and v.iloc[-1] / avgv >= 1.5 and close < prev:
        f += 5; reasons.append("下落日の出来高急増")

    e = 0
    if o.iloc[-1] / prev - 1 <= -0.02: e += 8; reasons.append("ギャップダウン")
    if (ret.tail(5) <= -0.05).any(): e += 7; reasons.append("直近5日に大幅下落")
    if close <= l.tail(250).min() * 1.05: e += 5; reasons.append("52週安値圏")

    sq, sqr = 0, []
    bounce = close / l.tail(5).min() - 1
    if bounce >= 0.08: sq += 25; sqr.append("直近5日で急反発")
    elif bounce >= 0.04: sq += 12; sqr.append("直近5日で反発")
    drop = close / h.tail(20).max() - 1
    if drop <= -0.20: sq += 25; sqr.append("20日高値から大きく下落(自律反発の余地)")
    elif drop <= -0.12: sq += 12; sqr.append("20日高値から下落")
    rs = rsi14(c)
    if rs <= 25: sq += 20; sqr.append("RSIが売られ過ぎ水準")
    elif rs <= 30: sq += 10; sqr.append("RSIが低水準")
    if close > o.iloc[-1] and avgv > 0 and v.iloc[-1] / avgv >= 2: sq += 15; sqr.append("出来高急増の陽線")
    vol = float(ret.tail(20).std())
    if vol >= 0.04: sq += 15; sqr.append("値動きが荒い")
    elif vol >= 0.03: sq += 8; sqr.append("値動きがやや荒い")
    sq = min(sq, 100)

    base = t + f + e + mkt["env"]
    final = max(0, base - round(sq * 0.3))
    tick = 1 if close * 1.2 >= 1000 else 0.1
    stop = round(float(rh) * 1.005 / tick) * tick
    d = df.index[-1].strftime("%Y-%m-%d")
    return {
        "excl": excl, "base": base, "final": final,
        "item": {
            "close": round(close, 1),
            "breakdown": {"trend": t, "flow": f, "event": e, "env": mkt["env"]},
            "squeeze": sq, "sqReasons": sqr,
            "reasons": reasons or ["目立った下落シグナルなし"],
            "counter": ["終値で20日線を回復", f"直近10日高値({rh:,.0f}円)を上抜け"],
            "watch": f"当日安値{float(l.iloc[-1]):,.0f}円を割れると下落加速",
            "stop": {"price": round(stop, 1), "basis": "直近10日高値の上"},
            "dataAsOf": f"{d} 終値",
        },
        "date": d,
    }


# ---------- 実行 ----------
def main(dl=download, uni=None, out=OUT):
    uni = uni or load_universe()
    data = dl(list(uni) + [])
    mdf = dl(["1306"]).get("1306")
    if mdf is None:
        print("TOPIX連動ETF(1306)を取得できませんでした"); sys.exit(1)
    if len(data) < len(uni) * 0.5:
        print(f"取得できた銘柄が少なすぎます({len(data)}/{len(uni)})。risk.jsonは更新しません"); sys.exit(1)
    mkt = market_state(mdf)
    if out.exists():
        try:
            if json.loads(out.read_text(encoding="utf-8")).get("tradingDate", "") >= mkt["date"]:
                print("新しい営業日のデータがまだありません(休場日または未更新)。変更なし"); return
        except Exception:  # noqa: BLE001
            pass
    ok, excluded = [], []
    for code, df in data.items():
        if df.index[-1].strftime("%Y-%m-%d") != mkt["date"]:
            continue  # 売買停止などで最新日がない銘柄
        try:
            s = score_stock(df, mkt)
        except Exception as e:  # noqa: BLE001
            print("計算失敗", code, e); continue
        row = {"code": code, "name": uni[code], "market": "Prime"}
        if s["excl"]:
            if s["base"] >= 45:
                excluded.append((s["base"], {**row, "excluded": True, "excludeReasons": s["excl"]}))
        elif s["final"] >= MIN_SCORE:
            ok.append((s["final"], {**row, **s["item"]}))
    ok = [x for _, x in sorted(ok, key=lambda p: -p[0])[:TOP_N]]
    excluded = [x for _, x in sorted(excluded, key=lambda p: -p[0])[:20]]
    now = dt.datetime.now(JST).strftime("%Y-%m-%d %H:%M")
    doc = {
        "tradingDate": mkt["date"], "asOf": f"{now} 生成(Yahoo!ファイナンス)",
        "market": {"risk": mkt["risk"], "reasons": mkt["why"] + [
            "価格・出来高のみで計算(信用残・貸株残・逆日歩・決算日・貸借区分は未反映)"]},
        "stocks": ok + excluded,
    }
    out.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    print(f"出力: 候補{len(ok)} 除外{len(excluded)} 基準日{mkt['date']}")


if __name__ == "__main__":
    main()
