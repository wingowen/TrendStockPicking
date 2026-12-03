#!/usr/bin/env python3
"""每日清单导出：把 breakout-data 快照转成一份可读清单（不新增任何选股逻辑）。

口径全部来自 v3 冻结规则（README「选股口径」+ backtest/spec_v3.json）：
  - 名单 = 强市(picks) 最多 3 只；非强市名单为空，只出观察池
  - 观察池 = 已突破 + 量能达标 + 站稳不足 3 天（watch）
  - 入场：次日开盘；高开 >9.5% 或低开 >3% 放弃
  - 出场：收盘从持仓峰值回撤 25%、或满 120 个交易日，次日开盘卖；不设个股止损
  - 仓位：10 仓上限，每仓 10% 权益；净值回撤 10% 半仓、15% 停止新开仓

用法：
    python3 tools/daily_picks.py                # 最新快照
    python3 tools/daily_picks.py --date 2026-12-02
    python3 tools/daily_picks.py --date 2026-12-02 --no-pool   # 不联网取产业链池
输出：
    daily/picks_<YYYYMMDD>.json   daily/LATEST.md
"""
import argparse
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SNAP_DIR = ROOT / "breakout-data"
OUT_DIR = ROOT / "daily"
POOL_URL = "https://raw.githubusercontent.com/wingowen/IndustrialMap/main/daily/watchlist.json"
WATCH_TOP = 6


def snap_files():
    return sorted(SNAP_DIR.glob("2*.json"))


def pick_file(date=None):
    files = snap_files()
    if not files:
        raise SystemExit("breakout-data/ 里没有快照，先跑 build_panel_from_db.py")
    if date:
        ymd = date.replace("-", "")
        target = SNAP_DIR / f"{ymd}.json"
        if not target.exists():
            raise SystemExit(f"没有 {target}，最近一份是 {files[-1].name}")
        return target
    return files[-1]


def load_pool():
    try:
        with urllib.request.urlopen(POOL_URL, timeout=15) as r:
            return {s["code"]: s for s in json.load(r).get("stocks", [])}
    except Exception as e:
        return {"__error__": str(e)}


def brief(rec, pool):
    codes = (rec.get("concepts") or [])[:2]
    overlap = pool.get(rec["code"]) if isinstance(pool, dict) else None
    return {
        "code": rec["code"],
        "name": rec["name"],
        "industry": rec.get("industry"),
        "board": rec.get("board"),
        "level": rec.get("level"),
        "close": rec.get("close"),
        "gainPct": rec.get("gain"),
        "daysAbove": rec.get("days_above"),
        "breakoutDate": rec.get("breakout_date"),
        "volRatio": rec.get("vol_ratio"),
        "amountYi": round((rec.get("amount") or 0) / 1e8, 2),
        "retest": (rec.get("retest") or {}).get("state"),
        "sector": (rec.get("sector") or {}).get("label"),
        "sectorScore": (rec.get("sector") or {}).get("score"),
        "score": rec.get("score"),
        "concepts": [c.get("name") for c in codes],
        "inIndustryPool": bool(overlap),
        "poolChain": (overlap or {}).get("chain"),
        "poolNode": (overlap or {}).get("node"),
    }


def build(date=None, use_pool=True):
    f = pick_file(date)
    snap = json.loads(f.read_text(encoding="utf-8"))
    regime = snap.get("regime") or {}
    label = regime.get("label", "?")
    gate = label == "强"
    pool = load_pool() if use_pool else {}
    pool_err = pool.pop("__error__", None) if isinstance(pool, dict) else None

    lst = [brief(p, pool) for p in (snap.get("picks") or [])]
    wat = [brief(w, pool) for w in (snap.get("watch") or [])[:WATCH_TOP]]
    manual = {k: snap.get(k) for k in ("date", "date_cn", "market", "funnel", "regime")}
    idx = ((snap.get("market") or {}).get("indices") or {})

    if gate:
        empty_reason = None
    elif not lst:
        empty_reason = (f"当日闸门为「{label}」：v3 冻结口径只在强市开仓，"
                        f"通过漏斗的 {len(snap.get('passed') or [])} 只全部降级为观察，不出名单。")
    else:
        empty_reason = None

    return {
        "date": snap.get("date_cn") or snap.get("date"),
        "dateYmd": snap.get("date"),
        "snapshot": f.name,
        "generated": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
        "regime": {"label": label, "score": regime.get("score"), "note": regime.get("note")},
        "gate": {"openAllowed": gate, "rule": "仅强市开仓（v3 冻结）"},
        "indices": {k: {"close": v.get("close"), "chg": v.get("chg")} for k, v in idx.items()},
        "funnel": snap.get("funnel"),
        "counts": {"picks": len(lst), "passed": len(snap.get("passed") or []),
                   "watch": len(snap.get("watch") or []), "rejected": len(snap.get("rejected") or [])},
        "list": lst,
        "watch": wat,
        "emptyReason": empty_reason,
        "poolOverlap": [x for x in lst + wat if x["inIndustryPool"]],
        "poolError": pool_err,
        "discipline": {
            "entry": "信号次日开盘买；高开 >9.5% 或低开 >3% 放弃",
            "exit": "收盘自峰值回撤 25% 或满 120 个交易日，次日开盘卖；不设个股止损",
            "size": "10 仓上限，每仓 10% 权益；净值回撤 10% 半仓、15% 停止新开仓",
            "capacity": "平均持仓 86 天 × 10 仓 → 每年最多约 28 笔，只吃得下信号的 1%",
            "expectation": "样本外 86 笔：胜率 45.3%、单笔中位 −2.79%、top3 贡献 86% 利润",
        },
        "source": "wencai/breakout-data 快照（腾讯自选股日线，本地 market.db）",
        "disclaimer": "仅为概率排序的记录，不构成投资建议",
    }


def build_preview(date=None, use_pool=True):
    """用 daily/preview_*.json（腾讯 qfq 快速扫描）生成清单；缺板块强度与概念，标 preview。"""
    files = sorted((ROOT / "daily").glob("preview_2*.json"))
    if not files:
        raise SystemExit("没有 preview 文件，先跑 tools/preview_scan.py")
    f = files[-1]
    if date:
        cand = ROOT / "daily" / f"preview_{date.replace('-', '')}.json"
        if not cand.exists():
            raise SystemExit(f"没有 {cand}")
        f = cand
    snap = json.loads(f.read_text(encoding="utf-8"))
    pool = load_pool() if use_pool else {}
    pool_err = pool.pop("__error__", None) if isinstance(pool, dict) else None
    reg = snap.get("regime") or {}
    gate = bool(reg.get("label") == "强")

    def conv(r):
        o = pool.get(r["code"]) if isinstance(pool, dict) else None
        return {"code": r["code"], "name": r["name"], "industry": r.get("industry"),
                "board": r.get("board"), "level": r.get("level"), "close": r.get("close"),
                "gainPct": r.get("gain"), "daysAbove": r.get("stage"),
                "breakoutDate": r.get("breakoutDate"), "volRatio": r.get("volRatio"),
                "amountYi": r.get("amountYi"), "retest": None, "sector": None,
                "sectorScore": None, "score": r.get("score"), "concepts": [],
                "inIndustryPool": bool(o), "poolChain": (o or {}).get("chain"),
                "poolNode": (o or {}).get("node")}

    lst = [conv(x) for x in (snap.get("picks") or [])]
    wat = [conv(x) for x in (snap.get("watch") or [])[:WATCH_TOP]]
    counts = snap.get("funnel") or {}
    return {
        "date": snap.get("date"), "dateYmd": (snap.get("date") or "").replace("-", ""),
        "snapshot": f.name, "mode": "preview",
        "generated": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
        "regime": {"label": reg.get("label"), "score": reg.get("score"), "note": reg.get("note")},
        "gate": {"openAllowed": gate, "rule": "仅强市开仓（v3 冻结）"},
        "indices": {"上证指数": {"close": reg.get("close"), "chg": None},
                    **(snap.get("indicesExtra") or {})},
        "funnel": {"screened": counts.get("screened"), "evaluated": counts.get("evaluated"),
                   "passed": counts.get("passed"), "confirmed": "—（预览不复刻回踩确认）"},
        "counts": {"picks": len(lst), "passed": counts.get("passed") or 0,
                   "watch": counts.get("watch") or 0, "rejected": (counts.get("screened") or 0) - (counts.get("passed") or 0)},
        "list": lst, "watch": wat,
        "emptyReason": None if gate else (f"当日闸门为「{reg.get('label')}」：v3 只强市开仓，"
                                          f"通过硬条件的 {counts.get('passed')} 只全部降级为观察，不出名单。"),
        "poolOverlap": [x for x in lst + wat if x["inIndustryPool"]],
        "poolError": pool_err,
        "passedPreview": [conv(x) for x in (snap.get("passed") or [])[:12]],
        "discipline": {
            "entry": "信号次日开盘买；高开 >9.5% 或低开 >3% 放弃",
            "exit": "收盘自峰值回撤 25% 或满 120 个交易日，次日开盘卖；不设个股止损",
            "size": "10 仓上限，每仓 10% 权益；净值回撤 10% 半仓、15% 停止新开仓",
            "capacity": "平均持仓 86 天 × 10 仓 → 每年最多约 28 笔，只吃得下信号的 1%",
            "expectation": "样本外 86 笔：胜率 45.3%、单笔中位 −2.79%、top3 贡献 86% 利润",
        },
        "source": f"preview 快速扫描（{snap.get('source')}）；未复刻板块强度/概念/冻结排序分",
        "disclaimer": "仅为概率排序的记录，不构成投资建议",
    }


def to_md(p):
    mode = "预览（盘中/快速扫描）" if p.get("mode") == "preview" else "v3 冻结口径"
    lines = [f"# {p['date']} 突破清单（{mode}）", ""]
    r = p["regime"]
    lines.append(f"**闸门** {r['label']}（{r.get('score')}）｜{r.get('note') or ''}｜"
                 f"{'可开仓' if p['gate']['openAllowed'] else '不开仓，只观察'}")
    i = p["indices"]
    lines.append("**指数** " + " · ".join(f"{k} {v['close']}（{v['chg']:+.2f}%）" if v.get("chg") is not None else f"{k} {v['close']}" for k, v in i.items() if v.get("close")))
    fn = p["funnel"] or {}
    lines.append(f"**漏斗** 筛选 {fn.get('screened')} → 评估 {fn.get('evaluated')} → 通过 {fn.get('passed')} → 确认 {fn.get('confirmed')}")
    lines.append("")
    if p["list"]:
        lines.append("## 名单（≤3）")
        for n, x in enumerate(p["list"], 1):
            lines.append(f"{n}. {x['name']} {x['code']}｜{x['industry']}｜分 {x['score']}"
                         f"｜突破位 {x['level']} / 收盘 {x['close']}（+{x['gainPct']}%，站稳 {x['daysAbove']} 日）"
                         f"｜量比 {x['volRatio']}｜板块 {x['sector']}({x['sectorScore']})")
            if x["concepts"]:
                lines.append(f"   概念：{'、'.join(x['concepts'])}")
    else:
        lines.append("## 名单：空")
        lines.append(p["emptyReason"] or "无通过项")
    if p.get("mode") == "preview" and p.get("passedPreview"):
        lines.append("")
        lines.append("## 通过硬条件（闸门未开，全部只观察，取前 12）")
        for x in p["passedPreview"]:
            lines.append(f"- {x['name']} {x['code']}｜{x['industry']}｜突破 {x['breakoutDate']} @ {x['level']}"
                         f"｜现 {x['close']}（+{x['gainPct']}%）｜站稳 {x['daysAbove']} 日｜量比 {x['volRatio']}")
    if p["watch"]:
        lines.append("")
        lines.append("## 观察池（已突破、量能达标、未满 3 天）")
        for x in p["watch"]:
            lines.append(f"- {x['name']} {x['code']}｜突破 {x['breakoutDate']} @ {x['level']}"
                         f"｜现 {x['close']}（+{x['gainPct']}%）｜站稳 {x['daysAbove']} 日｜量比 {x['volRatio']}")
    if p["poolOverlap"]:
        lines.append("")
        lines.append("## 与产业链池交集（双确认）")
        for x in p["poolOverlap"]:
            lines.append(f"- {x['name']} {x['code']}｜{x['poolChain']}·{x['poolNode']}")
    lines.append("")
    d = p["discipline"]
    lines.append(f"**入场** {d['entry']}　**出场** {d['exit']}")
    lines.append(f"**仓位** {d['size']}")
    lines.append(f"**容量** {d['capacity']}；**预期** {d['expectation']}")
    if p.get("poolError"):
        lines.append(f"（产业链池未取到：{p['poolError']}）")
    lines.append("")
    lines.append("不构成投资建议。")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="YYYY-MM-DD，默认最新快照")
    ap.add_argument("--no-pool", action="store_true", help="不联网取产业链池")
    ap.add_argument("--preview", action="store_true", help="用 daily/preview_*.json（腾讯 qfq 快速扫描）")
    a = ap.parse_args()
    p = (build_preview if a.preview else build)(a.date, use_pool=not a.no_pool)
    OUT_DIR.mkdir(exist_ok=True)
    js = OUT_DIR / f"picks_{p.get('dateYmd') or p['date']}.json"
    js.write_text(json.dumps(p, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "LATEST.md").write_text(to_md(p), encoding="utf-8")
    print(f"{js}  list={len(p['list'])} watch={len(p['watch'])} gate={'开' if p['gate']['openAllowed'] else '关'}")


if __name__ == "__main__":
    main()
