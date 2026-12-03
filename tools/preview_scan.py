#!/usr/bin/env python3
"""快速扫描（预览口径）：Mac 上 westock 不可用时的替代取数，直连腾讯 qfq 日K。

只复刻 v3 漏斗的**硬条件**（突破位/量比/站稳/涨幅/板块/ST），不重算板块强度、
概念与冻结排序分，所以输出标 preview，不能与 breakout-data 快照混用。

用法：
    python3 tools/preview_scan.py                # 用最近一个完整交易日
    python3 tools/preview_scan.py --intraday     # 用当日盘中最新价（收盘前预览）
    python3 tools/preview_scan.py --date 2026-12-02
输出：daily/preview_<date>.json，并打印漏斗计数
"""
import argparse
import csv
import json
import sqlite3
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "backtest" / "market.db"
OUT = ROOT / "daily"
LOOKBACK, BREAK_WIN, VOL_MIN, VOL_MAX, HOLD_MIN, GAIN_MIN = 20, 8, 1.5, 2.0, 3, 0.03
BOARD_PREFIX = ("600", "601", "603", "605", "000", "001", "002", "003")
IDX = "sh000001"
UA = {"User-Agent": "Mozilla/5.0", "Referer": "https://gu.qq.com/"}


def fetch(code, n=45):
    """优先腾讯 qfq；被 WAF 拦（501）时回落新浪日K（不复权，同股票内比例口径仍可比）。"""
    code_out, rows = _fetch_tx(code, n)
    if rows:
        return code_out, rows, "tx_qfq"
    code_out, rows = _fetch_sina(code, n)
    return code_out, rows, ("sina_raw" if rows else "none")


def _fetch_sina(code, n=45):
    pre = ("sh" if code.startswith("6") else "sz") + code
    url = ("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
           f"CN_MarketData.getKLineData?symbol={pre}&scale=240&ma=no&datalen={n}")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=15) as r:
            js = json.loads(r.read().decode())
        return code, [(x["day"], float(x["close"]), float(x["volume"])) for x in js]
    except Exception:
        return code, None


def _fetch_tx(code, n=45):
    pre = code if code.startswith(("sh", "sz")) else ("sh" if code.startswith("6") else "sz") + code
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={pre},day,,,{n},qfq"
    req = urllib.request.Request(url, headers={**UA, "Referer": "https://gu.qq.com/"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            js = json.loads(r.read().decode())
        node = js["data"][pre]
        rows = node.get("qfqday") or node.get("day") or []
        return code, [(x[0], float(x[2]), float(x[5])) for x in rows]  # date, close, vol
    except Exception:
        return code, None


def fetch_index(code, n=80):
    url = f"https://ifzq.gtimg.cn/appstock/app/kline/kline?param={code},day,,,{n}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=15) as r:
            js = json.loads(r.read().decode())
        rows = js["data"][code]["day"]
        return [(x[0], float(x[2]), float(x[5])) for x in rows]
    except Exception:
        return None


def regime(series, d):
    """复刻 build_panel_from_db.regime_for：上证 vs MA20/MA60 + 20 日动量。"""
    idx = {dt: i for i, (dt, _, _) in enumerate(series)}
    if d not in idx:
        return None
    j = idx[d]
    c = [x[1] for x in series]
    ma20 = sum(c[max(0, j - 19):j + 1]) / min(20, j + 1)
    ma60 = sum(c[max(0, j - 59):j + 1]) / min(60, j + 1)
    mom20 = c[j] / c[j - 20] - 1 if j >= 20 else 0.0
    above20, above60 = c[j] > ma20, c[j] > ma60
    if above20 and above60 and mom20 > 0:
        label, note = "强", "指数在 20/60 日线上方且 20 日动量为正，顺势环境"
    elif (not above20) and (not above60):
        label, note = "弱", "指数跌到 20/60 日线下方，逆势环境，突破失败率显著上升"
    else:
        label, note = "震荡", "均线与动量不一致，信号需板块强度配合"
    score = 50 + (20 if above20 else -20) + (15 if above60 else -15) + (15 if mom20 > 0 else -15)
    return {"label": label, "note": note, "score": max(0, min(100, score)),
            "close": round(c[j], 2), "ma20": round(ma20, 2), "ma60": round(ma60, 2),
            "mom20": round(mom20 * 100, 2), "above_ma20": above20, "above_ma60": above60}


def evaluate(rows, d):
    """rows: [(date, close, vol)]；d = 判定日索引。返回命中 dict 或 None + 淘汰原因。"""
    ds = [r[0] for r in rows]
    c = [r[1] for r in rows]
    v = [r[2] for r in rows]
    if d < LOOKBACK + BREAK_WIN:
        return None, "bars_short"
    best = None
    for b in range(d - BREAK_WIN + 1, d + 1):
        if b < LOOKBACK:
            continue
        lvl = max(c[b - LOOKBACK:b])
        if c[b] <= lvl:
            continue
        avg5 = sum(v[b - 5:b]) / 5 if b >= 5 else 0
        vr = v[b] / avg5 if avg5 else 0
        if not (VOL_MIN <= vr <= VOL_MAX):
            continue
        best = (b, lvl, vr)
        break  # 首次突破只算一次
    if not best:
        return None, "no_breakout_or_volume"
    b, lvl, vr = best
    days = d - b + 1
    gain = c[d] / lvl - 1
    if days < HOLD_MIN:
        return {"stage": days, "level": lvl, "breakoutDate": ds[b], "volRatio": round(vr, 2),
                "gain": round(gain * 100, 2), "close": c[d]}, "watch"
    if gain < GAIN_MIN:
        return {"stage": days, "level": lvl, "breakoutDate": ds[b], "volRatio": round(vr, 2),
                "gain": round(gain * 100, 2), "close": c[d]}, "gain_low"
    return {"stage": days, "level": lvl, "breakoutDate": ds[b], "volRatio": round(vr, 2),
            "gain": round(gain * 100, 2), "close": c[d]}, "pass"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--intraday", action="store_true")
    ap.add_argument("--date")
    a = ap.parse_args()

    if DB.exists():
        con = sqlite3.connect(DB)
        meta = {r[0]: (r[1], r[2]) for r in con.execute("select code,name,industry from stocks")}
        uni_src = "market.db"
    else:
        # 无本地库时（如云主机/裸克隆）退回随仓库发布的清单快照
        with open(OUT / "universe.csv", encoding="utf-8", newline="") as f:
            meta = {r["code"]: (r["name"], r["industry"]) for r in csv.DictReader(f)}
        uni_src = "daily/universe.csv"
    codes = [c for c in meta if c.startswith(BOARD_PREFIX) and "ST" not in (meta[c][0] or "").upper()]

    with ThreadPoolExecutor(8) as ex:
        raw = list(ex.map(fetch, codes))
    got = {c: r for c, r, _ in raw}
    src = {}
    for c, r, tag in raw:
        src[tag] = src.get(tag, 0) + 1

    today = datetime.now().strftime("%Y-%m-%d")
    ok = {k: v for k, v in got.items() if v and len(v) >= 32}
    ref = max(v[-1][0] for v in ok.values())  # 最新一根K线日期
    target = a.date or (today if a.intraday else min(ref, max(x[-1][0] for x in ok.values())))
    if not a.intraday:
        # 完整交易日：若最新一根就是今天且未收盘，退一根
        last = max(x[-1][0] for x in ok.values())
        if last == today and datetime.now().hour < 15:
            target = sorted({x[-1][0] for x in ok.values()})[-2]
        else:
            target = last
    elif a.date:
        target = a.date

    idx_rows = fetch_index("sh000001", 80)
    reg = regime(idx_rows, target) if idx_rows else None
    idx_extra = {}
    for nm, cd in (("深证成指", "sz399001"), ("创业板指", "sz399006")):
        rows = fetch_index(cd, 80)
        if rows and rows[-1][0] >= target:
            k = next((i for i, r in enumerate(rows) if r[0] == target), None)
            if k is not None:
                prev = rows[k - 1][1] if k else None
                idx_extra[nm] = {"close": round(rows[k][1], 2),
                                 "chg": round((rows[k][1] / prev - 1) * 100, 2) if prev else None}

    passed, watch = [], []
    for code, rows in ok.items():
        d = next((i for i, r in enumerate(rows) if r[0] == target), None)
        if d is None:
            continue
        hit, state = evaluate(rows, d)
        if not hit:
            continue
        name, ind = meta[code]
        rec = {"code": code, "name": name, "industry": ind, "board": "主板", **hit,
               "amountYi": None, "score": None}
        if state == "pass":
            passed.append(rec)
        elif state == "watch":
            watch.append(rec)

    # 预览排序：距突破位越近越好 + 站稳越久越好（非 v3 冻结分）
    passed.sort(key=lambda x: (x["gain"], -x["stage"]))
    for i, p in enumerate(passed, 1):
        p["score"] = round(100 - p["gain"] * 6 + min(p["stage"], 20) * 0.8, 1)
        p["pickRank"] = i if i <= 3 else 0
    gate = bool(reg and reg["label"] == "强")
    picks = passed[:3] if gate else []

    payload = {
        "date": target,
        "mode": "intraday" if a.intraday else "close",
        "generated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "regime": reg,
        "indicesExtra": idx_extra,
        "gate": {"openAllowed": gate, "rule": "仅强市开仓（v3 冻结）"},
        "universe": uni_src,
        "coverage": f"{len(ok)} / {len(codes)} 只取到≥32 根K线（来源 {src}）",
        "funnel": {"screened": len(codes), "evaluated": len(ok), "passed": len(passed),
                   "watch": len(watch)},
        "picks": picks,
        "watch": watch[:8],
        "passed": passed[:30],
        "note": "预览口径：只复刻硬条件（突破位/量比/站稳/涨幅/主板/非ST），未复刻板块强度、概念与冻结排序分",
        "source": f"腾讯 qfq 日K / 新浪日K 回落（{src}）",
    }
    OUT.mkdir(exist_ok=True)
    f = OUT / f"preview_{target.replace('-', '')}.json"
    f.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{f} mode={payload['mode']} date={target} regime={reg and reg['label']} "
          f"passed={len(passed)} watch={len(watch)} picks={len(picks)}")


if __name__ == "__main__":
    main()
