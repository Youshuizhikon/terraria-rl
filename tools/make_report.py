"""Build a single self-contained HTML report summarising every training round.

Reads checkpoints/*/{episodes.csv,progress.json} for the measured numbers, uses a
small per-round metadata table for the things that are not stored in files
(decision rate, curriculum, loadout, notes), and renders inline-SVG charts so the
result is one portable HTML file (no JS, no network, no dependencies).

    python tools/make_report.py
    -> docs/training_report.html
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "checkpoints"
OUT = ROOT / "docs" / "training_report.html"

# Per-round metadata that cannot be derived from the artefacts. Everything else
# (episodes, wins, lengths, returns, throughput) is recomputed from the files.
ROUND_META = [
    dict(id="round1", label="round1", when="11-28 10:56", tick=3, hp="0.4→1.0", dmg="1.0",
         arrow=34, note="首次真机训练；出界→timeout 漏洞 + 时间惩罚坑"),
    dict(id="round2", label="round2", when="11-28 11:09", tick=3, hp="1.0", dmg="1.0",
         arrow=34, note="作废：17/22 回合是出界刷的 timeout"),
    dict(id="wm1", label="wm1", when="11-28 11:33", tick=2, hp="0.4→1.0", dmg="0.4→1.0",
         arrow=34, note="30Hz 首次；存活恒 459 步 → 定位时间惩罚 bug"),
    dict(id="wm2", label="wm2", when="11-28 11:45", tick=2, hp="1.0", dmg="1.0",
         arrow=34, note="续训 wm1；五等分存活开始上升"),
    dict(id="r3", label="r3", when="11-28 12:06", tick=2, hp="0.4→1.0", dmg="0.2→1.0",
         arrow=34, note="修奖励（存活奖励）后回报首次真实上升"),
    dict(id="r4", label="r4", when="11-28 12:47", tick=2, hp="1.0", dmg="1.0",
         arrow=34, note="续训 20 万步 → 平台/轻微倒退"),
    dict(id="r5", label="r5", when="11-28 15:00", tick=2, hp="1.0", dmg="1.0",
         arrow=34, note="观测 76→108（弹幕速度）+ 奖励重配 + 300s 上限"),
    dict(id="r6", label="r6", when="11-28 16:35", tick=2, hp="1.0", dmg="1.0",
         arrow=34, note="作废：resume 让课程直接跳到 100%"),
    dict(id="r6b", label="r6b", when="11-28 17:35", tick=2, hp="0.5→1.0", dmg="1.0",
         arrow=34, note="课程修好后重跑；半血仍 0 胜，主动停"),
    dict(id="r7", label="r7", when="11-28 18:14", tick=2, hp="0.30 固定", dmg="1.0",
         arrow=34, note="胜局引导：首次真实胜局，67% 胜率"),
    dict(id="r8", label="r8", when="11-28 18:37", tick=2, hp="0.3→1.0", dmg="1.0",
         arrow=34, note="3 开并行（2.9× 吞吐）+ 时间课程"),
    dict(id="r9", label="r9", when="11-28 19:20", tick=2, hp="自适应 0.3~1.0", dmg="1.0",
         arrow=34, note="自适应胜率课程；量出硬边界 ≈0.55 血量"),
    dict(id="r10", label="r10", when="11-28 19:44", tick=2, hp="1.0", dmg="1.0",
         arrow=68, note="箭伤 34→68（2× DPS）+ 满难度 → 满难度首胜"),
    dict(id="r11", label="r11", when="11-28 20:26", tick=2, hp="1.0", dmg="1.0",
         arrow=68, note="未运行（游戏关闭，用户决定收尾）"),
]

# Independent evaluations (reported in TRAINING_JOURNAL §2.3). Not stored in the
# repo as raw logs; kept here so the report shows both measurement modes.
EVALS = [
    dict(model="r3", mode="确定性", episodes=12, mean_len=1029.6, dmg=None, hands="未测", wins=0),
    dict(model="r4", mode="确定性", episodes=12, mean_len=971.4, dmg=None, hands="未测", wins=0),
    dict(model="r5", mode="确定性", episodes=12, mean_len=1340.7, dmg=5616, hands="12/12 ≥1 只，7/12 双手", wins=0),
    dict(model="r10", mode="确定性", episodes=12, mean_len=455.6, dmg=3814, hands="12/12 拆 1 只", wins=0),
    dict(model="r10", mode="采样", episodes=12, mean_len=772.1, dmg=8939, hands="9/12 拆双手", wins=0),
]

BAND_EDGES = [(0.28, 0.45), (0.45, 0.60), (0.60, 0.75), (0.75, 0.90), (0.90, 1.01)]

C = dict(bg="#0d1117", panel="#161b22", line="#30363d", text="#c9d1d9", dim="#8b949e",
         green="#3fb950", red="#f85149", yellow="#d29922", blue="#4aa8ff", purple="#bc8cff")


def load_round(meta: dict) -> dict | None:
    d = CKPT / meta["id"]
    if not d.is_dir():
        return None
    stats = {"id": meta["id"], "meta": meta, "episodes": 0, "wins": 0, "deaths": 0,
             "timeouts": 0, "lengths": [], "returns": [], "hp": [], "steps_abs": [],
             "runs": []}
    csv_path = d / "episodes.csv"
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    stats["lengths"].append(int(float(row["length"])))
                    stats["returns"].append(float(row["return"]))
                    stats["hp"].append(float(row["hp_scale"]))
                    stats["steps_abs"].append(int(float(row["timesteps"])))
                except (KeyError, TypeError, ValueError):
                    continue
                result = (row.get("result") or "").strip()
                stats["episodes"] += 1
                if result == "win":
                    stats["wins"] += 1
                elif result == "death":
                    stats["deaths"] += 1
                elif result == "timeout":
                    stats["timeouts"] += 1
    prog = d / "progress.json"
    if prog.exists():
        try:
            p = json.loads(prog.read_text(encoding="utf-8"))
            stats["steps"] = int(p.get("steps") or 0)
            stats["elapsed"] = float(p.get("elapsed_sec") or 0.0)
            stats["total"] = int(p.get("total_steps") or 0)
            stats["finished"] = bool(p.get("finished"))
        except (OSError, ValueError):
            pass
    if "steps" not in stats:
        stats["steps"] = (max(stats["steps_abs"]) - min(stats["steps_abs"])) if stats["steps_abs"] else 0
        stats["elapsed"] = 0.0
        stats["total"] = 0
        stats["finished"] = stats["episodes"] > 0
    stats["mean_len"] = mean(stats["lengths"]) if stats["lengths"] else float("nan")
    stats["throughput"] = stats["steps"] / stats["elapsed"] if stats["elapsed"] > 0 else float("nan")
    n = len(stats["returns"])
    if n:
        k = max(1, n // 5)
        stats["ret_first"] = mean(stats["returns"][:k])
        stats["ret_last"] = mean(stats["returns"][-k:])
    else:
        stats["ret_first"] = stats["ret_last"] = float("nan")
    stats["win_rate"] = stats["wins"] / stats["episodes"] if stats["episodes"] else float("nan")
    return stats


ROUNDS = [r for r in (load_round(m) for m in ROUND_META) if r is not None]


# ---------------------------------------------------------------- SVG helpers
def esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg_open(width, height, title=""):
    t = f'<text x="16" y="24" fill="{C["text"]}" font-size="15" font-weight="600">{esc(title)}</text>' if title else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img">'
            f'<rect width="{width}" height="{height}" fill="{C["panel"]}" rx="10"/>' + t)


def h_bars(title, pairs, fmt="{:.0%}", color=None, width=1040, label_w=150, bar_h=22):
    rows = [(lbl, v) for lbl, v in pairs if v == v]  # drop NaN
    height = 44 + max(1, len(rows)) * (bar_h + 8)
    top, left = 40, label_w + 16
    area = width - left - 90
    vmax = max([v for _, v in rows], default=1) or 1
    out = [svg_open(width, height, title)]
    for i, (lbl, v) in enumerate(rows):
        y = top + i * (bar_h + 8)
        w = max(1.0, area * (v / vmax))
        col = color or C["blue"]
        out.append(f'<text x="16" y="{y + bar_h - 5}" fill="{C["dim"]}" font-size="12">{esc(lbl)}</text>')
        out.append(f'<rect x="{left}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="4" fill="{col}"/>')
        out.append(f'<text x="{left + w + 8:.1f}" y="{y + bar_h - 5}" fill="{C["text"]}" font-size="12">'
                   f'{esc(fmt.format(v))}</text>')
    out.append("</svg>")
    return "\n".join(out)


def line_chart(title, series, y_max=None, y_fmt="{:.0f}", width=1040, height=320):
    pad_l, pad_r, pad_t, pad_b = 64, 24, 46, 44
    x_max = max([p[0] for _, _, pts in series for p in pts], default=1)
    ymax = y_max if y_max is not None else max([p[1] for _, _, pts in series for p in pts], default=1)
    ymax = ymax or 1
    sx = lambda x: pad_l + (width - pad_l - pad_r) * (x / x_max if x_max else 0)
    sy = lambda y: height - pad_b - (height - pad_t - pad_b) * (y / ymax if ymax else 0)
    out = [svg_open(width, height, title)]
    for step in range(5):
        yv = ymax * step / 4
        y = sy(yv)
        out.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="{C["line"]}" stroke-width="1"/>')
        out.append(f'<text x="{pad_l - 10}" y="{y + 4:.1f}" text-anchor="end" fill="{C["dim"]}" font-size="11">{esc(y_fmt.format(yv))}</text>')
    for step in range(5):
        xv = x_max * step / 4
        x = sx(xv)
        out.append(f'<text x="{x:.1f}" y="{height - pad_b + 18}" text-anchor="middle" fill="{C["dim"]}" font-size="11">{esc(f"{xv:.0f}")}</text>')
    for name, color, pts in series:
        if len(pts) < 2:
            continue
        d = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        out.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        lx = sx(pts[-1][0]) + 6
        out.append(f'<text x="{lx:.1f}" y="{sy(pts[-1][1]) + 4:.1f}" fill="{color}" font-size="11">{esc(name)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def grouped_bars(title, groups, series, width=1040, height=300):
    """groups: labels; series: [(name, color, [values])]"""
    pad_l, pad_r, pad_t, pad_b = 64, 24, 46, 50
    n = len(groups)
    vmax = max([v for _, _, vals in series for v in vals if v == v] or [1]) or 1
    usable = width - pad_l - pad_r
    gw = usable / max(1, n)
    bw = gw / (len(series) + 1)
    out = [svg_open(width, height, title)]
    for step in range(5):
        yv = vmax * step / 4
        y = height - pad_b - (height - pad_t - pad_b) * step / 4
        out.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="{C["line"]}"/>')
        out.append(f'<text x="{pad_l - 10}" y="{y + 4:.1f}" text-anchor="end" fill="{C["dim"]}" font-size="11">{yv:.0%}</text>')
    for gi, g in enumerate(groups):
        gx = pad_l + gi * gw
        out.append(f'<text x="{gx + gw / 2:.1f}" y="{height - pad_b + 18}" text-anchor="middle" fill="{C["dim"]}" font-size="11">{esc(g)}</text>')
        for si, (name, color, vals) in enumerate(series):
            v = vals[gi]
            if v != v:
                continue
            bh = (height - pad_t - pad_b) * (v / vmax)
            x = gx + bw * (si + 0.5)
            out.append(f'<rect x="{x:.1f}" y="{height - pad_b - bh:.1f}" width="{bw * 0.8:.1f}" height="{bh:.1f}" rx="3" fill="{color}"/>')
    for si, (name, color, _) in enumerate(series):
        out.append(f'<rect x="{width - pad_r - 170 + si * 90}" y="26" width="10" height="10" fill="{color}"/>')
        out.append(f'<text x="{width - pad_r - 155 + si * 90}" y="35" fill="{C["dim"]}" font-size="11">{esc(name)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def table(headers, rows, cls="tbl"):
    h = "".join(f"<th>{esc(x)}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>'


# ---------------------------------------------------------------- build data
def fmt_int(v):
    return f"{v:,}" if isinstance(v, (int, float)) and v == v else "—"


def build():
    ok = [r for r in ROUNDS if r["episodes"] > 0]
    total_steps = sum(r["steps"] for r in ok)
    total_time = sum(r["elapsed"] for r in ok)
    total_eps = sum(r["episodes"] for r in ok)
    total_wins = sum(r["wins"] for r in ok)

    # --- cards
    cards = [
        ("总训练步数", fmt_int(total_steps)),
        ("总训练时长", f"{total_time / 3600:.1f} 小时"),
        ("总回合数", fmt_int(total_eps)),
        ("总胜局", f"{total_wins}"),
        ("满难度最高胜率轮", "r10 · 16.2%"),
        ("最佳模型", "checkpoints/r10"),
    ]
    card_html = "".join(f'<div class="card"><i>{esc(a)}</i><b>{esc(b)}</b></div>' for a, b in cards)

    # --- rounds table
    rows = []
    for r in ROUNDS:
        m = r["meta"]
        config = f"{m['tick']} tick · HP {m['hp']} · DMG {m['dmg']} · 箭 {m['arrow']}"
        rows.append([
            m["label"], m["when"], config,
            fmt_int(r["steps"]), f"{r['elapsed']:.0f}s" if r["elapsed"] else "—",
            f"{r['throughput']:.1f}" if r["throughput"] == r["throughput"] else "—",
            r["episodes"], r["wins"], f"{r['win_rate'] * 100:.0f}%" if r["episodes"] else "—",
            f"{r['mean_len'] / 30:.1f}s" if r["mean_len"] == r["mean_len"] else "—",
            m["note"],
        ])
    rounds_tbl = table(["轮次", "时间", "配置（决策 · Boss血量 · 受伤 · 箭伤）",
                        "本次步数", "用时", "步/秒", "回合", "胜", "胜率",
                        "平均存活", "备注"], rows)

    # --- charts
    chart1 = h_bars("各轮胜率（训练内，注意课程难度不同不可直接比较）",
                    [(r["meta"]["label"], r["win_rate"]) for r in ok], fmt="{:.0%}",
                    color=C["green"])
    chart2 = h_bars("各轮平均存活时长（秒，来自 episodes.csv）",
                    [(r["meta"]["label"], r["mean_len"] / 30) for r in ok], fmt="{:.1f}s",
                    color=C["blue"])
    chart3 = h_bars("各轮吞吐（新增步数 / 用时，步/秒）",
                    [(r["meta"]["label"], r["throughput"]) for r in ok], fmt="{:.1f}",
                    color=C["yellow"])

    # cumulative win rate for the rounds that actually won games
    series = []
    colors = [C["green"], C["blue"], C["purple"], C["yellow"], C["red"]]
    for idx, rid in enumerate(["r7", "r8", "r9", "r10"]):
        r = next((x for x in ok if x["id"] == rid), None)
        if not r or r["episodes"] < 3:
            continue
        pts, wins = [], 0
        for i in range(r["episodes"]):
            # recompute per-episode cumulative wins from csv order is not stored here;
            # approximate using overall counts is wrong -> re-read csv
            pass
        # re-read csv for exact cumulative curve
        csv_path = CKPT / rid / "episodes.csv"
        cum, pts = 0, []
        with csv_path.open(newline="", encoding="utf-8") as f:
            for i, row in enumerate(csv.DictReader(f), start=1):
                if (row.get("result") or "").strip() == "win":
                    cum += 1
                pts.append((i, 100.0 * cum / i))
        series.append((rid, colors[idx % len(colors)], pts))
    chart4 = line_chart("累计胜率随回合变化（%）：可以看到 r10 满难度下稳步上升",
                        series, y_max=100, y_fmt="{:.0f}%")

    # --- eval table
    eval_rows = [[e["model"], e["mode"], e["episodes"], f"{e['mean_len']:.1f} 步",
                  f"{e['mean_len'] / 30:.1f}s", fmt_int(e["dmg"]) if e["dmg"] else "未测",
                  e["hands"], e["wins"]] for e in EVALS]
    eval_tbl = table(["模型", "口径", "局数", "平均存活", "秒", "平均伤害", "拆手", "胜"], eval_rows)

    eval_chart = h_bars("独立评测：平均存活时长（满难度，两种口径）",
                        [(f"{e['model']}·{e['mode']}", e["mean_len"] / 30) for e in EVALS],
                        fmt="{:.1f}s", color=C["purple"])

    # --- hp band win rates
    bands = ["0.30-0.45", "0.45-0.60", "0.60-0.75", "0.75-0.90", "0.90-1.00"]
    band_series = []
    for rid, color in (("r8", C["blue"]), ("r9", C["green"]), ("r10", C["purple"])):
        csv_path = CKPT / rid / "episodes.csv"
        vals = []
        if csv_path.exists():
            with csv_path.open(newline="", encoding="utf-8") as f:
                rows_csv = list(csv.DictReader(f))
            for lo, hi in BAND_EDGES:
                seg = [row for row in rows_csv if lo <= float(row["hp_scale"]) < hi]
                if seg:
                    w = sum(1 for row in seg if (row.get("result") or "") == "win")
                    vals.append(w / len(seg))
                else:
                    vals.append(float("nan"))
        else:
            vals = [float("nan")] * len(bands)
        band_series.append((rid, color, vals))
    band_chart = grouped_bars("分 Boss 血量段胜率：越往右越难（r10 全在 1.0）",
                              bands, band_series)

    # --- milestones
    milestones = [
        ("11:09", "round1 结束", "15,360 步 / 50 回合 / 0 胜；发现出界漏洞与时间惩罚坑"),
        ("12:06", "r3 开始", "去掉时间惩罚、加存活奖励；首次回报随存活同向上升"),
        ("15:00", "r5", "观测 76→108（弹幕相对速度）+ 奖励重配；满难度存活 34.3s→44.7s"),
        ("18:14", "r7", "低血量引导 → 首次真实胜局（20/30 = 67%）"),
        ("18:37", "r8", "首次 3 开并行（2.9× 吞吐）；发现能力硬边界 ≈0.6 血量"),
        ("19:20", "r9", "自适应胜率课程；分血量段胜率 55% / 10% / 0%"),
        ("19:44", "r10", "箭伤 34→68 + 满难度 → 满难度首胜（29/179 = 16.2%）"),
        ("20:26", "收尾", "恢复 tModLoader 39 模组配置，训练结束"),
    ]
    ms_html = "".join(f'<li><b>{esc(t)}</b> · {esc(k)} — {esc(v)}</li>' for t, k, v in milestones)

    css = f"""
    :root {{ color-scheme: dark; }}
    body {{ margin:0; background:{C['bg']}; color:{C['text']};
           font:14px/1.55 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif; }}
    .wrap {{ max-width:1120px; margin:0 auto; padding:28px 20px 60px; }}
    h1 {{ font-size:26px; margin:0 0 6px; }}
    h2 {{ font-size:18px; margin:34px 0 12px; padding-bottom:6px; border-bottom:1px solid {C['line']}; }}
    .sub {{ color:{C['dim']}; margin:0 0 20px; }}
    .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:10px; }}
    .card {{ background:{C['panel']}; border:1px solid {C['line']}; border-radius:10px; padding:12px 14px; }}
    .card i {{ display:block;color:{C['dim']};font-style:normal;font-size:12px; }}
    .card b {{ display:block;font-size:20px;margin-top:4px; }}
    svg {{ width:100%; height:auto; display:block; margin:10px 0 4px; }}
    table.tbl {{ border-collapse:collapse; width:100%; font-size:12.5px; background:{C['panel']};
                 border:1px solid {C['line']}; border-radius:8px; overflow:hidden; }}
    table.tbl th, table.tbl td {{ padding:7px 9px; border-bottom:1px solid {C['line']}; text-align:left;
                                  vertical-align:top; }}
    table.tbl th {{ background:#1f2630; color:{C['text']}; font-weight:600; white-space:nowrap; }}
    table.tbl tr:hover td {{ background:#1b2230; }}
    .note {{ color:{C['dim']}; font-size:12.5px; }}
    .scroll {{ overflow-x:auto; border-radius:8px; }}
    ul.miles {{ list-style:none; padding:0; margin:0; }}
    ul.miles li {{ border-left:2px solid {C['blue']}; padding:4px 0 4px 12px; margin:6px 0; }}
    """

    return f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>Terraria RL · 训练总报告</title><style>{css}</style></head><body><div class="wrap">
<h1>泰拉瑞亚骷髅王 · 强化学习训练总报告</h1>
<p class="sub">生成时间 2026-11-28 · 数据来源 <code>checkpoints/*/{{episodes.csv,progress.json}}</code> ·
详细过程见 <code>docs/TRAINING_JOURNAL.md</code></p>
<div class="cards">{card_html}</div>

<h2>1. 全部轮次总表</h2>
<div class="scroll">{rounds_tbl}</div>
<p class="note">“本次步数/用时/步/秒”只统计该轮新增；续训轮的 <code>train.log steps_per_sec</code> 会被 resume 基线放大，
这里按新增步数重新折算。回报因奖励函数与课程变化不能跨轮直接比较。</p>

<h2>2. 各轮胜率</h2>
{chart1}
<p class="note">注意：r7 是固定 0.30 血量、r8/r9 是血量课程、r10 是满难度但箭伤翻倍，
它们的胜率回答的是不同问题，不能当作“进步曲线”。</p>

<h2>3. 各轮平均存活</h2>
{chart2}

<h2>4. 吞吐：单开 vs 3 开并行</h2>
{chart3}
<p class="note">单开约 29.5-29.7 步/秒；3 开并行 87-88 步/秒（约 3×）。</p>

<h2>5. 累计胜率曲线（关键四轮）</h2>
{chart4}

<h2>6. 独立评测（满难度，确定性 vs 采样）</h2>
{eval_chart}
<div class="scroll">{eval_tbl}</div>
<p class="note">r10 确定性塌缩：argmax 12 局 0 胜、平均 15.2s / 3,814 伤害；采样 12 局 0 胜，但平均 25.7s / 8,939 伤害，
9/12 局拆双手，最好一局打到 14,630/15,198（96%）。训练内胜率 16.2% 与 0/12 的口径差异见 TRAINING_JOURNAL §2.3。</p>

<h2>7. 分血量段胜率（能力边界）</h2>
{band_chart}
<p class="note">r9 自适应课程量出的硬边界：血量 0.30-0.45 胜率 55%，0.45-0.60 仅 10%，&gt;0.60 全败。
r10 全部在 1.0 血量、但箭伤翻倍，因此出现满难度胜局。</p>

<h2>8. 关键时间线</h2>
<ul class="miles">{ms_html}</ul>

<h2>9. 结论一句话</h2>
<p>从零搭起「tModLoader 桥 + Gym 环境 + PPO + 评测/看板/并行/文档」完整管线，并在
<b>大师模式满难度（15,198 血）</b>下打出真实胜局（训练内 16.2%、击杀 38-45 秒）；
独立评测最好一局打到 96% 血量。当前瓶颈是<b>存活窗口</b>（30-45s vs 满血需 ~68s），
下一步是继续训练或上模拟器把躲避练出来。</p>
</div></body></html>
"""


def main() -> int:
    html = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8", newline="\n")
    print(f"wrote {OUT} ({len(html):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
