"""Live training dashboard for the Terraria RL trainer (stdlib only).

The trainer writes two files while it runs:

* ``<out>/progress.json``  - steps done / total / fps / ETA / rolling stats
* ``<out>/episodes.csv``   - one row per finished episode (return, length, result)

This module serves a single self-contained HTML page that polls them once a
second and draws the curves + a progress bar with an ETA, so you can leave the
game running and watch training from a browser tab.

Usage::

    python -m terraria_rl.dashboard                 # http://127.0.0.1:8787
    python -m terraria_rl.dashboard --out ..\\checkpoints --port 8787 --open
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(os.path.dirname(_PKG_DIR))
_DEFAULT_OUT = os.path.join(_PROJECT_ROOT, "checkpoints")
_MAX_EPISODES = 2000

PAGE = r"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>Terraria RL — 训练看板</title>
<style>
  :root { --bg:#0e1116; --panel:#151a21; --fg:#e6edf3; --dim:#8b949e; --accent:#4aa8ff; --win:#3fb950; --death:#f85149; --to:#d29922; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.4 "Segoe UI", "Microsoft YaHei", system-ui, sans-serif; }
  .wrap { max-width:1200px; margin:0 auto; padding:18px 20px 40px; }
  h1 { font-size:18px; font-weight:600; margin:0 0 12px; }
  h1 .sub { color:var(--dim); font-weight:400; font-size:13px; margin-left:10px; }
  .bar { background:#1d232b; border-radius:8px; height:26px; overflow:hidden; position:relative; }
  .bar > i { display:block; height:100%; width:0%; background:linear-gradient(90deg,#1f6feb,#4aa8ff); transition:width .4s; }
  .bar > span { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; font-variant-numeric:tabular-nums; font-size:13px; }
  .row { display:flex; gap:10px; flex-wrap:wrap; margin-top:12px; }
  .card { background:var(--panel); border:1px solid #21262d; border-radius:10px; padding:10px 14px; min-width:120px; flex:1 1 120px; }
  .card b { display:block; font-size:20px; font-variant-numeric:tabular-nums; }
  .card i { color:var(--dim); font-style:normal; font-size:12px; }
  .grid { display:grid; grid-template-columns:repeat(3, 1fr); gap:12px; margin-top:14px; }
  @media (max-width:1100px) { .grid { grid-template-columns:1fr; } }
  .chart { background:var(--panel); border:1px solid #21262d; border-radius:10px; padding:10px 12px; }
  .chart h2 { font-size:13px; font-weight:600; margin:0 0 6px; color:var(--fg); }
  .chart h2 span { color:var(--dim); font-weight:400; }
  canvas { width:100%; height:200px; display:block; }
  .legend { color:var(--dim); font-size:12px; margin-top:4px; }
  .legend em { font-style:normal; margin-right:12px; }
  .dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:5px; vertical-align:middle; }
  .err { color:var(--death); }
</style>
</head>
<body>
<div class="wrap">
  <h1>Terraria RL — 训练看板 <span class="sub" id="status">连接中…</span></h1>

  <div class="bar"><i id="fill"></i><span id="barText">—</span></div>

  <div class="row">
    <div class="card"><i>步数</i><b id="steps">—</b></div>
    <div class="card"><i>速度</i><b id="fps">—</b></div>
    <div class="card"><i>已用</i><b id="elapsed">—</b></div>
    <div class="card"><i>预计剩余</i><b id="eta">—</b></div>
    <div class="card"><i>回合数</i><b id="eps">—</b></div>
    <div class="card"><i>近期胜率</i><b id="winrate">—</b></div>
    <div class="card"><i>近期回报</i><b id="ret">—</b></div>
    <div class="card"><i>Boss 血量系数</i><b id="hp">—</b></div>
    <div class="card"><i>伤害系数</i><b id="dmg">—</b></div>
  </div>

  <div class="grid">
    <div class="chart"><h2>每回合回报 <span>（绿=胜 红=死 黄=超时）</span></h2><canvas id="c1"></canvas>
      <div class="legend"><em><span class="dot" style="background:#3fb950"></span>胜</em><em><span class="dot" style="background:#f85149"></span>死亡</em><em><span class="dot" style="background:#d29922"></span>超时</em><em><span class="dot" style="background:#4aa8ff"></span>20 回合均值</em></div>
    </div>
    <div class="chart"><h2>每回合长度 <span>（决策步数）</span></h2><canvas id="c2"></canvas>
      <div class="legend"><em><span class="dot" style="background:#4aa8ff"></span>回合长度（越长=存活越久）</em></div>
    </div>
    <div class="chart"><h2>近期胜率 <span>（20 回合滑动）</span></h2><canvas id="c3"></canvas>
      <div class="legend"><em><span class="dot" style="background:#3fb950"></span>胜率 %</em></div>
    </div>
  </div>
</div>

<script>
const $ = (id) => document.getElementById(id);
const fmt = (v, d=1) => (v === null || v === undefined || !isFinite(v)) ? "—" : Number(v).toFixed(d);
const fmtTime = (s) => {
  if (s === null || s === undefined || !isFinite(s) || s < 0) return "—";
  s = Math.round(s);
  if (s < 60) return s + "s";
  if (s < 3600) return Math.floor(s/60) + "m" + String(s%60).padStart(2,"0") + "s";
  return Math.floor(s/3600) + "h" + String(Math.floor((s%3600)/60)).padStart(2,"0") + "m";
};

function setupCanvas(c) {
  const dpr = window.devicePixelRatio || 1;
  const r = c.getBoundingClientRect();
  const w = Math.max(200, r.width), h = Math.max(120, r.height);
  if (c.width !== Math.round(w*dpr) || c.height !== Math.round(h*dpr)) {
    c.width = Math.round(w*dpr); c.height = Math.round(h*dpr);
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr,0,0,dpr,0,0);
  return { ctx, w, h };
}

function axes(ctx, w, h, pad, ymin, ymax, xmax, ylabel) {
  ctx.clearRect(0,0,w,h);
  ctx.strokeStyle = "#21262d"; ctx.lineWidth = 1; ctx.fillStyle = "#8b949e"; ctx.font = "11px system-ui";
  const left = pad.l, right = w - pad.r, top = pad.t, bottom = h - pad.b;
  // horizontal grid + y labels
  for (let i = 0; i <= 4; i++) {
    const y = top + (bottom - top) * i / 4;
    ctx.beginPath(); ctx.moveTo(left, y); ctx.lineTo(right, y); ctx.stroke();
    const v = ymax - (ymax - ymin) * i / 4;
    ctx.fillText(Number(v).toFixed(Math.abs(v) >= 100 ? 0 : 1), 2, y + 3);
  }
  // x ticks
  for (let i = 0; i <= 4; i++) {
    const x = left + (right - left) * i / 4;
    ctx.fillText(String(Math.round(xmax * i / 4)), x - 6, bottom + 13);
  }
  return { left, right, top, bottom };
}

function drawChart(canvas, episodes, opts) {
  const { ctx, w, h } = setupCanvas(canvas);
  const pad = { l: 34, r: 8, t: 8, b: 20 };
  const n = episodes.length;
  if (!n) { ctx.clearRect(0,0,w,h); ctx.fillStyle = "#8b949e"; ctx.fillText("等待第一回合完成…", 10, 20); return; }
  const xs = episodes.map(e => e.i);
  const xmax = Math.max(20, xs[xs.length - 1]);
  let values = [];
  for (const key of opts.series) values = values.concat(episodes.map(e => key.value(e)).filter(v => isFinite(v)));
  let ymin = Math.min(...values, opts.hardMin !== undefined ? opts.hardMin : Infinity);
  let ymax = Math.max(...values, opts.hardMax !== undefined ? opts.hardMax : -Infinity);
  if (!isFinite(ymin)) ymin = 0;
  if (!isFinite(ymax)) ymax = 1;
  if (ymax - ymin < 1e-6) { ymax += 1; ymin -= 1; }
  const padY = (ymax - ymin) * 0.08; ymin -= padY; ymax += padY;
  const A = axes(ctx, w, h, pad, ymin, ymax, xmax);
  const X = i => A.left + (A.right - A.left) * (i / xmax);
  const Y = v => A.bottom - (A.bottom - A.top) * ((v - ymin) / (ymax - ymin));

  for (const s of opts.series) {
    ctx.strokeStyle = s.color; ctx.fillStyle = s.color; ctx.lineWidth = s.width || 1.5;
    if (s.kind === "dots") {
      for (const e of episodes) {
        const v = s.value(e); if (!isFinite(v)) continue;
        ctx.beginPath(); ctx.arc(X(e.i), Y(v), s.r || 2, 0, Math.PI*2); ctx.fill();
      }
    } else {
      let started = false;
      ctx.beginPath();
      for (const e of episodes) {
        const v = s.value(e); if (!isFinite(v)) { started = false; continue; }
        const x = X(e.i), y = Y(v);
        if (!started) { ctx.moveTo(x, y); started = true; } else { ctx.lineTo(x, y); }
      }
      ctx.stroke();
    }
  }
}

function rolling(episodes, window, pick, reducer) {
  const out = [];
  const buf = [];
  for (const e of episodes) {
    const v = pick(e);
    if (isFinite(v)) { buf.push(v); if (buf.length > window) buf.shift(); }
    out.push(isFinite(v) && buf.length ? { i: e.i, v: reducer(buf) } : { i: e.i, v: NaN });
  }
  return out;
}

async function tick() {
  try {
    const r = await fetch("/api/state", { cache: "no-store" });
    const state = await r.json();
    const p = state.progress || {};
    const eps = (state.episodes || []).map((e, idx) => ({
      i: e.steps || idx + 1,
      ret: e.ret, len: e.len, result: e.result, win: e.result === "win" ? 1 : 0, hp: e.hp,
    }));

    const percent = p.percent;
    $("fill").style.width = (percent === undefined ? 0 : Math.max(0, Math.min(100, percent))) + "%";
    $("barText").textContent = percent === undefined
      ? "—"
      : `${fmt(percent,1)}%   ${p.steps}/${p.total_steps} 步`;
    $("steps").textContent = p.steps === undefined ? "—" : p.steps;
    $("fps").textContent = p.fps ? fmt(p.fps, 1) + " it/s" : "—";
    $("elapsed").textContent = fmtTime(p.elapsed_sec);
    $("eta").textContent = p.finished ? "已完成" : fmtTime(p.eta_sec);
    $("eps").textContent = p.episodes === undefined ? "—" : p.episodes;
    $("winrate").textContent = p.win_rate_recent === null || p.win_rate_recent === undefined ? "—" : fmt(p.win_rate_recent * 100, 0) + "%";
    $("ret").textContent = fmt(p.ep_rew_mean, 2);
    $("hp").textContent = p.hp_scale === null || p.hp_scale === undefined ? "—" : fmt(p.hp_scale, 2);
    $("dmg").textContent = p.dmg_scale === null || p.dmg_scale === undefined ? "—" : fmt(p.dmg_scale, 2);

    const age = state.age_sec;
    const progress = state.progress || {};
    const stalled = age === null || age > 180;
    if (progress.finished) {
      $("status").textContent = "已完成 ✔";
      $("status").className = "sub";
    } else if (stalled) {
      $("status").textContent = age === null
        ? "还没收到训练数据（训练器尚未写出 progress.json）"
        : "训练进程似乎没在跑（数据 " + fmt(age, 0) + "s 未更新）";
      $("status").className = "sub err";
    } else {
      $("status").textContent = "训练中 · 数据 " + fmt(age, 0) + "s 前更新（每轮 rollout 刷新）";
      $("status").className = "sub";
    }

    drawChart($("c1"), eps, {
      series: [
        { kind: "dots", color: "#3fb950", r: 1.8, value: e => e.result === "win" ? e.ret : NaN },
        { kind: "dots", color: "#f85149", r: 1.4, value: e => e.result === "death" ? e.ret : NaN },
        { kind: "dots", color: "#d29922", r: 1.4, value: e => (e.result !== "win" && e.result !== "death") ? e.ret : NaN },
      ]
    });
    // rolling overlays drawn on top
    const mean = rolling(eps, 20, e => e.ret, a => a.reduce((s,v)=>s+v,0)/a.length);
    const meanEps = mean.filter(e => isFinite(e.v));
    if (meanEps.length) {
      const { ctx, w, h } = setupCanvas($("c1"));
      // redraw base then mean: simplest is a second draw pass using same axes
      drawChart($("c1"), eps, { series: [
        { kind: "dots", color: "#3fb950", r: 1.8, value: e => e.result === "win" ? e.ret : NaN },
        { kind: "dots", color: "#f85149", r: 1.4, value: e => e.result === "death" ? e.ret : NaN },
        { kind: "dots", color: "#d29922", r: 1.4, value: e => (e.result !== "win" && e.result !== "death") ? e.ret : NaN },
        { kind: "line", color: "#4aa8ff", width: 2, value: (() => { const m = new Map(meanEps.map(e => [e.i, e.v])); return e => m.has(e.i) ? m.get(e.i) : NaN; })() },
      ]});
    }

    drawChart($("c2"), eps, {
      series: [
        { kind: "line", color: "#4aa8ff", width: 1.5, value: e => e.len },
      ]
    });

    const winSeries = rolling(eps, 20, e => e.win, a => 100 * a.reduce((s, v) => s + v, 0) / a.length);
    const winMap = new Map(winSeries.filter(e => isFinite(e.v)).map(e => [e.i, e.v]));
    drawChart($("c3"), eps, {
      hardMin: 0, hardMax: 100,
      series: [
        { kind: "line", color: "#3fb950", width: 2, value: e => winMap.has(e.i) ? winMap.get(e.i) : NaN },
      ]
    });
  } catch (err) {
    $("status").textContent = "读取失败: " + err;
    $("status").className = "sub err";
  }
}
tick();
setInterval(tick, 1000);
window.addEventListener("resize", () => { tick(); });
</script>
</body>
</html>
"""


def _read_progress(out_dir: str) -> Optional[dict[str, Any]]:
    path = os.path.join(out_dir, "progress.json")
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _read_episodes(out_dir: str) -> list[dict[str, Any]]:
    path = os.path.join(out_dir, "episodes.csv")
    rows: list[dict[str, Any]] = []
    try:
        with open(path, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                try:
                    rows.append(
                        {
                            "steps": int(float(row.get("timesteps") or 0)),
                            "ep": int(float(row.get("episode") or -1)),
                            "ret": float(row.get("return") or "nan"),
                            "len": float(row.get("length") or "nan"),
                            "result": (row.get("result") or "").strip(),
                            "hp": float(row.get("hp_scale") or "nan"),
                        }
                    )
                except (TypeError, ValueError):
                    continue
    except OSError:
        return []
    return rows[-_MAX_EPISODES:]


def build_state(out_dir: str) -> dict[str, Any]:
    import time

    progress = _read_progress(out_dir)
    age = None
    if progress and progress.get("updated_at"):
        age = max(0.0, time.time() - float(progress["updated_at"]))
    return {"out": out_dir, "age_sec": age, "progress": progress, "episodes": _read_episodes(out_dir)}


class Handler(BaseHTTPRequestHandler):
    out_dir = _DEFAULT_OUT

    def do_GET(self) -> None:  # noqa: N802 - stdlib API
        if self.path.startswith("/api/state"):
            self._send(200, "application/json; charset=utf-8", json.dumps(build_state(self.out_dir)).encode("utf-8"))
        elif self.path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
        else:
            self._send(404, "text/plain; charset=utf-8", b"not found")

    def _send(self, code: int, content_type: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:  # silence per-request logging
        pass


class DashboardServer(ThreadingHTTPServer):
    # On Windows, SO_REUSEADDR lets a second process bind a port that is already
    # served by another one, silently stealing/black-holing requests. Refuse the
    # duplicate bind instead so the wrapper script can notice and replace it.
    allow_reuse_address = False
    daemon_threads = True


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Live Terraria RL training dashboard")
    parser.add_argument("--out", default=_DEFAULT_OUT, help="training output dir (progress.json + episodes.csv)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--open", action="store_true", help="open a browser tab")
    args = parser.parse_args(argv)

    out_dir = os.path.abspath(args.out)
    if not os.path.isdir(out_dir):
        print(f"[dashboard] note: {out_dir} does not exist yet; waiting for the trainer to create it", file=sys.stderr)

    Handler.out_dir = out_dir
    try:
        server = DashboardServer((args.host, args.port), Handler)
    except OSError as exc:
        print(
            f"[dashboard] cannot listen on {args.host}:{args.port} ({exc}).\n"
            f"[dashboard] another dashboard is probably already using that port. "
            f"Kill it (or pick another port with --port).",
            file=sys.stderr,
        )
        return 1

    url = f"http://{args.host}:{args.port}/"
    print(f"[dashboard] serving {url}  (data: {out_dir})", flush=True)
    if args.open:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[dashboard] stopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
