# 泰拉瑞亚大师模式骷髅王 · 强化学习训练日志

生成时间：2026-11-28　|　**文档状态：已收尾（2026-11-28，训练已停止、tModLoader 已恢复 39 模组）**

写给刚接手的人：这份文档记录"做到哪一步、为什么这么做、哪些坑已踩过、结论是什么"。仓库 `terraria-rl`，目标是用 PPO 在**真实 tModLoader** 里训练模型击败**大师模式骷髅王（Master Skeletron）**。

> **数据口径**：训练数字来自 `checkpoints/<轮次>/train.log`、`episodes.csv`、`progress.json`；游戏侧事实来自 `%USERPROFILE%\Documents\My Games\Terraria\tModLoader\Logs\TerrariaRLBridge.log`；仓库内没落盘的（独立评测运行记录、调试输出）在文中明确标注"来自会话记录，未落盘"。文中所有"平均存活"若无特别说明 = `episodes.csv` 的 `length` 列均值 ÷ 30 Hz。

## 目录

1. [项目目标与架构](#1-项目目标与架构)
2. [训练轮次时间线](#2-训练轮次时间线)
3. [踩过的坑与修复](#3-踩过的坑与修复)
4. [关键指标怎么读](#4-关键指标怎么读)
5. [最终状态（已停止训练）](#5-最终状态已停止训练)
6. [复现命令](#6-复现命令)
7. [数据来源与文档不一致项](#7-数据来源与文档不一致项)
8. [结论：什么起了作用、瓶颈在哪](#8-结论什么起了作用瓶颈在哪)

## 1. 项目目标与架构

不用屏幕像素：模组把游戏内部状态通过本地 TCP 暴露给 Python，动作也由模组直接施加到玩家身上。

```
┌──────────────────────────────┐   TCP 127.0.0.1:17555   ┌────────────────────────────┐
│ tModLoader 1.4.4.9 (C# 模组) │  ◄── NDJSON / 换行 JSON ──► │ Python 3.12 (SB3 PPO, CPU) │
│ 读状态/写动作/整图平坦地面   │                          │ Gymnasium env（socket+奖励）│
│ 自动瞄准开火/Boss 重置       │                          │ obs.build_obs（108 维）    │
└──────────────────────────────┘                          └────────────────────────────┘
```

### 1.1 协议与频率

| 项 | 值 |
|---|---|
| 传输 | TCP IPv4 loopback `127.0.0.1:17555`；模组是 server，Python 唯一 client |
| 编码 | UTF-8 NDJSON，一行一个 JSON，单行 ≤64 KiB；协议版本 0.1.0（`docs/PROTOCOL.md`） |
| 握手 | `hello` 带 `decision_ticks`、`tickrate=60`、`arena`、`master` 等 |
| 同步 | 严格一问一答：每个 `action` 对应一个 `state`，训练器更新网络时游戏不积压旧观测；25 秒无 action 看门狗 |
| 决策频率 | **每 2 个游戏 tick = 30 Hz**（60 tick/s ÷ 2）。早期 round1/2 是 3 tick = 20 Hz |
| 端口 | 默认 17555；模组支持 `TERRARIA_RL_PORT` 环境变量或 `-rlbridge-port N` 参数，这是并行多开的基础 |
| 回合终止 | `win` / `death` / `timeout`（timeout 只算截断；出界不再产生 timeout，见 §3.2） |

### 1.2 观测与动作

坐标全部相对玩家并归一化，血量取比例，最后 clip 到 ±10。

**观测（r3 及以前 76 维，r5 起 108 维）**

| 区块 | 索引 | 维度 | 内容 |
|---|---|---|---|
| 玩家 | 0-5 | 6 | vx/vy、hp 比例、是否着地、剩余跳跃数、离地高度 |
| 场地 / Boss 存活 | 6-7 | 2 | 相对场地中心偏移；`boss.active` |
| 头 / 左手 / 右手 | 8-25 | 18 | 各 6 维：相对位置、相对速度、hp 比例、是否存活 |
| 伤害 | 26-27 | 2 | 本决策打掉的血 / 挨的血（比例） |
| 弹幕 | 28-107 | 80 | 最近 16 个弹幕 × 5 维（存在、相对 x/y、**相对 vx/vy**） |

r5 升级：弹幕槽 3 维 → **5 维**（补相对速度），总维度 28 + 16×5 = **108**。原因见 §8。（2026-11-28 已同步：`obs.py` 文档注释原本写 "OBS_DIM = 76"，现已改为 108。）

**动作**：`MultiDiscrete([3, 2])` —— `a[0]` = 左/不动/右，`a[1]` = 本决策是否按一次跳跃（边沿触发，不是按住）。

### 1.3 游戏侧实现

| 能力 | 实现要点 |
|---|---|
| 固定装备 | 熔岩套 + 熔岩之怒；最大生命 400，buff 固定（铁皮/再生/箭术/敏捷/饱食） |
| 自动瞄准开火 | 每 10 tick 射一发 `FireArrow`（约 6 发/秒），**先手后头**，带简单提前量 |
| 箭伤 | **r10 起大师模式每箭 68（之前 34）**；这是训练负载的 DPS 旋钮，见 §3.10 / §8 |
| 玩家血量权威 | `state.player.hp/maxhp` 由模组给（`maxhp` 固定 400），挨打经 `OnHurt` 记账回传 |
| Boss | 大师模式总血量 **15198 = 头 11220 + 双手各 1989**（模组日志 `boss assembled ... totalMaxHp=15198`） |
| 场地 | **整张地图**推平为平坦泥地平台（无围墙、无边界）；真实地表由中心列地形扫描得到，几何坐标写入世界存档 |
| 回合 | reset 清场、传送、满血、强制夜晚、生成 Boss（`hp_scale` 缩放血量、`dmg_scale` 缩放玩家受伤）；双手生成且玩家落地后才步进 |

### 1.4 训练器与评测口径

| 项 | 值 |
|---|---|
| 算法 | stable-baselines3 2.7.0 PPO，CPU（torch 2.4.1+cpu）；MLP `[128, 128]` + Tanh |
| 超参 | `n_steps=1024`、`batch_size=256`、`n_epochs=10`、`lr=3e-4`、`gamma=0.99`、`gae_lambda=0.95`、`ent_coef=0.008` |
| 奖励 | 打伤 Boss 正比、挨打负比、`alive_bonus`（每步存活）、打掉手奖励、胜利奖励、死亡惩罚（详见 §3.3/§5） |
| 回合上限 | r3 及以前 6000 步（200 s）；r5 起 **9000 步（300 s）** |
| 并行 | `--envs N --ports a,b,c`（`SubprocVecEnv`），每个端口对应一个游戏实例 |
| 评测 | `terraria_rl.evaluate`：满难度 + 固定 `decision_ticks=2` + 多局；**确定性（argmax）与采样两种口径必须分开报** |

## 2. 训练轮次时间线

先记住三点：**奖励函数在轮次间改过**（§3.3、§5）；**难度课程在变**（`hp_scale`/`dmg_scale`）；**箭伤在 r10 改过**（34→68）。因此 `return` 不能跨轮直接比，唯一可跨轮比的是固定难度独立评测（§2.3）。

### 2.1 总览

| 轮次 | 起点/方式 | 本次步数 | 回合 | 胜 | 平均存活(CSV) | 回报(前20%→后20%) | 课程/难度 | 备注 |
|---|---|---|---|---|---|---|---|---|
| round1 | 全新 | 15,360 | 50 | 0 | 302 步 (15.1s) | -6.20 → -7.05 | hp 0.4→1 | 20 Hz；出界刷 timeout 漏洞期 |
| round2 | 续 round1 | ≈4,096（中断） | 22 | 0 | 192 步 | -1.85 | 满难度 | 17/22 是 timeout（漏洞），已作废 |
| wm1 | 全新 | 20,480 | 44 | 0 | **459 步 (15.3s)** | -6.63 → -7.40 | hp/dmg 0.4→1（80%） | 30 Hz 首次；时间惩罚坑 |
| wm2 | 续 wm1 | +20,480 | 32 | 0 | **627 步 (20.9s)** | -7.34 → -7.40 | 满难度 | 五等分存活 461→474→648→790→726 |
| r3 | 全新 | 60,416 | 88 | 0 | **682 步 (22.7s)** | **-3.56 → -2.00** | hp 0.4→1、dmg 0.2→1（90%） | 修奖励后首次真实上升 |
| r4 | 续 r3 | 200,704（累计 261,120） | 247 | 0 | 812 步 (27.1s) | -2.21 → -2.75 | 满难度 | **平台/轻微倒退**（§3.11） |
| r5 | r3 热启动 76→108 | 150,528 | 179 | 0 | 838 步 (27.9s) | +1.32 → +2.24 | 满难度 | 观测+奖励重做；独立评测 44.7s（§2.3） |
| r6 | 续 r5 | ~100k（被停） | 125 | 0 | 849 步 (28.3s) | — | **名义**课程 0.5→1（实际满难度） | **作废**：课程 resume bug（§3.8） |
| r6b | 续 r5 | 120k 目标，停在 56% | 90 | 0 | 752 步 (25.1s) | — | hp 0.5→0.85（修好后正常） | 半血仍赢不了（§3.9） |
| r7 | 续 r5 | 21,504（被停） | 30 | **20 (67%)** | 734 步 (24.5s) | — | **固定 hp 0.30** | **首次真实胜局**，击杀 ~26s |
| r8 | 续 r7 | 122,880（3 开） | 146 | 8 (5.5%) | 840 步 (28.0s) | +19.37 → +1.34 | 时间课程 0.3→1.0 | 3 开并行首次；血量 >0.75 后 0 胜 |
| r9 | 续 r8 | 202,752（3 开） | 257 | **84 (32.7%)** | 782 步 (26.1s) | +32.48 → +31.65 | **自适应胜率课程** | 量出硬边界（§2.2、§8） |
| r10 | 续 r9 | 150,528（3 开） | 179 | **29 (16.2%)** | 835 步 (27.8s) | **+14.35 → +23.99** | **满难度 hp=1.0 + 箭伤 68** | **大师满难度首次稳定胜局** |
| r11 | 计划续 r10 | 未运行 | — | — | — | — | 满难度 200k 计划 | 游戏窗口已关闭，启动失败（exit 2）；随后训练停止 |

> 说明：
> - 步数取自 `train.log` 的 `[result] finished` 或（未正常结束的轮次）`episodes.csv` 的 `timesteps` 差值；续训轮的 `[result] steps=` 是**包含历史累计**的绝对数。
> - 回报取自 `train.log` 的 `[progress]`；被中途停掉的轮次（r6/r6b/r7）没有 `[progress]` 行（进程被 kill，日志未收尾），故记 "—"。
> - 平均存活一律用 `episodes.csv` 全量均值（与 `progress.json` 的最近 100 局滚动值不同，见 §4）。
> - r5 的交接记录里曾写"平均存活 682 步"，那是 `progress.json` 的滚动 `ep_len_mean=682.3`；全量 CSV 是 **838 步**，以 CSV 为准。
> - r8/r9/r10 的"本次步数"是**新增步数**（绝对累计减去上一轮累计），`train.log` 里的 `steps_per_sec` 因分母只含本次 wall time 而虚高（见 §2.4）。

### 2.2 各轮简述

**round1 / round2（20 Hz 踩坑期）**：验证真游戏能跑通，但暴露两个致命错误——出界被当成免费 timeout、奖励在惩罚存活。round2 的 22 个回合里 **17 个 timeout**，平均 192 步就结束（§3.2/§3.3）。

**wm1（第一次正式训练）**：决策 3 tick→2 tick（20→30 Hz，采样 +50%），20,480 步 693.6 秒（29.5 步/秒）。44 回合、0 胜、平均存活 **459 步 = 15.3 秒**；回报**越训越低**（-6.63 → -7.40），44 回合存活几乎恒定 459 步，是"没有学习信号"的典型体征（§3.3）。

**wm2（续训 wm1）**：再跑 +20,480 步，32 回合、0 胜，回报持平（-7.34 → -7.40）。但按时间五等分后平均存活 **461 → 474 → 648 → 790 → 726** 步：**出现学习信号**，后段比前段久约 60%。

**r3（修奖励后第一次真实上升）**：去掉时间惩罚、加入存活奖励，课程 hp 40% / dmg 20% 起。60,416 步、88 回合、0 胜，回报 **-3.56 → -2.00**（首次与存活同向），平均存活 **682 步 = 22.7 秒**。

| 五等分 | 回合 | 平均存活(步) | 平均回报 | dmg_scale |
|---|---|---|---|---|
| Q1 | 1-17 | 445 | -3.56 | 0.44 |
| Q2 | 18-34 | 558 | -2.86 | 0.53 |
| Q3 | 35-51 | 801 | -1.23 | 0.66 |
| Q4 | 52-68 | 739 | -2.42 | 0.81 |
| Q5 | 69-88 | 840 | -2.25 | 0.95 |

**受伤倍率 0.44 → 0.95（难度接近翻倍）的同时存活 445 → 840 步**，说明策略真的在学躲避，而不是环境变简单（`dmg_scale` 列来自 `docs/RESULTS.md`）。

**r4（续训 r3 二十万步，平台期）**：247 回合、0 胜，平均存活 **812 步 = 27.1 秒**，回报 -2.21 → -2.75；五等分存活 **853 → 924 → 807 → 719 → 760**：先升后降。最长单局 **2,060 步 = 68.7 秒**（CSV 极值），说明偶尔能拖很久，但稳定水平没提高。**继续同难度 resume 反而退化**（§3.11）。

**r5（观测与奖励重做，44.7 秒基线）**：150,528 步、179 回合、0 胜；从 r3 热启动（`copied=10 widened=2`，见 `train.log` 的 `[setup] warm start applied`）。三项改动：观测 76→108（弹幕相对速度）、奖励重配（`w_dealt` 6→25、打手 +2、`alive_bonus` 0.004→0.001、`win_bonus` 10→30）、回合上限 200 s→300 s。五等分存活 **783 → 693 → 908 → 897 → 902**，后段稳定在 ~900 步（30 s）。独立评测见 §2.3：**44.7 秒、伤害 5,616、12/12 局拆至少一只手、7/12 拆双手**——策略从"只会跑"变成"会打"。

**r6（作废：课程没生效）**：本意是 hp 0.5→1.0 的时间课程，但 `CurriculumCallback` 用绝对步数算进度，resume 时步数从 15 万起 → 进度瞬间 100%，**整轮实际是满难度硬续**（模组日志 `hpScale=1` 从第一局起）。125 回合 0 胜，五等分存活 **981 → 881 → 896 → 796 → 692**（退化，与 r4 同病）。这轮数据不复用，只用于暴露 bug。

**r6b（课程修好后仍差一口气）**：时间课程 0.5→1.0 正常爬升（`hp_scale` 实际 0.50→0.85），90 回合 0 胜、平均存活 752 步。算账：半血 Boss=7,599 血，按当时 DPS 需 ~58 秒输出，而策略存活上限 ~44.7 秒 → **时间课程跑在策略能力前面**（§3.9）。56% 处主动停止。

**r7（胜局引导：第一次赢）**：把 Boss 血量固定 **0.30**（总血 4,559），从 r5 续训：**30 回合 20 胜 = 67%**，平均存活 734 步（24.5 s），胜局击杀 ~26 秒。五等分胜场 6/6 → 4/6 → 4/6 → 3/6 → 3/6（后期波动来自噪声，无课程）。意义：奖励里的"赢 +30"第一次被持续收集，梯度里终于有"赢"的方向。checkpoint：`checkpoints/r7/ppo_skeletron_170529.zip`。

**r8（3 开并行 + 时间课程 0.3→1.0）**：146 回合、8 胜（5.5%）；分血量段胜率：0.30-0.45 **14.3%**、0.45-0.60 **14.3%**、0.60-0.75 **4.8%**、0.75-1.0 **0%**；最高血量胜局 hp=0.7108（回合 21，1,713 步）。课程把血量推到 1.0 时胜率已归零——**时间课程又跑到了能力前面**。

**r9（自适应胜率课程：量出硬边界）**：课程规则改为"滚动 40 局胜率 ≥50% 就 +0.05，≤15% 就 −0.05，范围 0.30~1.00"。200k 步、257 回合、**84 胜（32.7%）**。分血量段：

| Boss 血量段 | 回合 | 胜率 |
|---|---|---|
| 0.30-0.45 | 139 | **54.7%** |
| 0.45-0.60 | 80 | **10.0%** |
| >0.60 | 38 | **0%** |

课程日志在 0.30 ↔ 0.60 之间拉锯了**三次**（`[curriculum]` 行可查）：胜率 ~57% 时推到 0.55-0.60，随即崩到 10%/7%/3%，再退回 0.30 重新涨到 ~55%。这不是训练不足，是**硬边界**。最高血量胜局 **hp=0.55**（总血 8,359，1,097/1,126 步 ≈ 37 秒）。

**r10（箭伤 2× + 满难度：大师满难度首胜）**：推断瓶颈是存活窗口（30-45 s）而非输出——满血 15,198 需 ~68 s 输出。把每箭伤害 34→**68**（约 2× DPS）后，满血击杀降到 ~40 s，落进存活窗口。直接在**满难度**（`hp_scale=1.0`）训练 150k 步、3 开并行：

- **179 回合、29 胜（16.2%）**，回报 **14.35 → 23.99**（前 20% → 后 20%）
- 五等分胜场（按时间顺序）**1 → 4 → 7 → 8 → 9**：胜率在训练中持续上升
- 胜局击杀 2,223–2,710 ticks ≈ **38–45 秒**（模组日志 `episode N ended: win after ... ticks`；该日志按会话滚动，属游戏侧记录）
- 模组日志确认新负载生效：`loadout applied (... arrow damage=68)`；Boss 满血；多次 `ended: win`
- 模型：`checkpoints/r10/ppo_skeletron_final.zip`

**r11（未运行）**：原计划从 r10 续训 200k 步提胜率。启动时 3 个游戏实例已被关闭，任务报 `ERROR: only 0 instances listening`（exit 2）；随后用户决定停止训练并恢复 tModLoader 模组配置。

### 2.3 固定难度评测（唯一可跨轮比较的数字）

条件：`hp_scale=1.0`、`dmg_scale=1.0`、`decision_ticks=2`（30 Hz）、12 局。r3/r4 用 `max_episode_steps=6000`，r5/r10 用 9000（300 s）。

| 模型 | 口径 | 局数 | 平均存活 | 最短 | 最长 | 平均伤害 | 拆手 | 胜率 |
|---|---|---|---|---|---|---|---|---|
| r3 final | 确定性 | 12 | **1,029.6 步 (34.3s)** | 772 步 | 1,302 步 | 未测 | 未测 | 0 |
| r4 final | 确定性 | 12 | **971.4 步 (32.4s)** | 456 步 | 1,489 步 | 未测 | 未测 | 0 |
| r5 final | 确定性 | 12 | **1,340.7 步 (44.7s)** | 935 步 | 1,897 步 | **5,616** | 12/12 ≥1 只，7/12 双手 | 0 |
| **r10 final** | **确定性** | 12 | **455.6 步 (15.2s)** | 437 步 | 473 步 | **3,814** | 12/12 拆 1 只 | **0** |
| **r10 final** | **采样** | 12 | **772.1 步 (25.7s)** | 444 步 | 1,225 步 | **8,939** | 9/12 拆双手 | **0** |

> 这张表里 r3/r4 的数字来自会话记录（仓库无原始评测日志）；r5/r10 的伤害/拆手列来自当时评测输出，**同样未落盘**（`evaluate.py` 后来才加伤害/拆手统计）。r5/r10 的存活时长与玩家侧数据可由 `[eval] SUMMARY` 复现命令重新生成（§6.4）。

**必须理解的三个口径问题**：

1. **训练内 16.2% ≠ 独立评测胜率**。r10 训练内 29/179，但独立采样评测 0/12。若真实胜率就是 16.2%，12 局全负的概率约 12%（(1−0.162)^12 ≈ 0.12）——不算离谱，但说明**训练统计偏乐观**（同一模型在 3 个环境连续采样、课程/场景差异），**真实胜率未被测准**，需要 ≥30 局的大样本。
2. **确定性策略塌缩**：r10 的 argmax 只打 3,814 伤害、15.2 秒就死（12 局方差极小，像进了固定自毁轨迹）；采样则 8,939 伤害、25.7 秒、9/12 拆双手。**两种口径必须分开报告**，部署时要用采样（`--no-deterministic`）。
3. **0/12 不代表"不会赢"**：采样评测最好一局 **14,630 / 15,198 = 96%**，就差 568 血；训练与模组日志里确实存在 29 次真实胜局。当前状态应描述为"**能赢，但还不稳定；满难度真实胜率待大样本确认**"。
4. **评测 horizon 会决定胜率（2026-11-29 复测）**：`evaluate.py` 的**函数默认** `max_episode_steps=1000`（≈33.3s），而 r10 的 29 个训练内胜局长度为 **1,076–1,324 决策步（35.9–44.1s）**——用默认参数评测会在击杀前截断，**必然得到 0% 胜率**。
   本文件 §2.3 表格里的评测均显式传了 `--max-episode-steps 6000/9000`（r10 采样评测最长 1,225 步、r5 最长 1,897 步可证未截断），所以"0/12"是**小样本**问题而不是截断；
   新项目会话用正确 horizon 复测 r10 采样时已出现 **2 局胜利（1,162 / 1,188 步）**，与训练内胜局长度一致。Phase 4 复测务必传 `--max-episode-steps 9000 --time-limit-ticks 9000`。

### 2.4 吞吐与并行

| 配置 | 有效步/秒 | 20 万步耗时 | 备注 |
|---|---|---|---|
| 单实例（r3/r5/r10 单开阶段） | **29.5–29.7** | ~111 分钟 | 30 Hz 决策，游戏实时性硬上限 |
| 3 实例并行（r8/r9/r10） | **87–88** | ~35–38 分钟 | `--envs 3 --ports 17555,17556,17557`，约 **2.9–3.0×** |

> `train.log` 里 r8/r9/r10 的 `steps_per_sec` 分别显示 208.4 / 213.9 / 375.9，那是"绝对累计步数 ÷ 本次 wall time"，被 resume 基线放大了；上表是按**新增步数**折算的真实吞吐（r8: 122,880/1,408.2≈87.3；r9: 202,752/2,319.1≈87；r10: 150,528/1,720.6≈87.5）。

## 3. 踩过的坑与修复

每条按"现象 → 根因 → 修复 → 验证"记录，顺序即调试顺序。

### 3.1 窗口失焦，整个世界停止模拟

- **现象**：训练中切到别的窗口，回合卡住；日志 `tickAge` 一直涨，`episodes.csv` 不再新增。
- **根因**：Terraria 的 `Main.hasFocus` 派生自 FNA 的 `Game.IsActive`，窗口不活跃时 `DoUpdate` 提前 return，世界不更新——引擎行为，不是训练器问题（反编译 `Main.DoUpdate` 确认）。
- **修复**：模组在 `OnFrame`（绘制期钩子，暂停也触发）做心跳，`tickAge > 1500ms` 时反射强制 `Game.IsActive = true`（setter 非公开），并强制 `Main.gamePaused = false`。
- **验证**：日志出现 `Game.IsActive setter: found (non-public)`；失焦时 `isActive=False focus=False tickAge=…ms`，聚焦后 `isActive=True focus=True tickAge=0ms`。修复后可后台挂机训练。

### 3.2 出界曾被当成"免费 timeout"

- **现象**：round2 的 22 个回合里 **17 个 timeout**，平均只有 192 步；策略主动往场外跑。
- **根因**：出界原本结束回合记为 `timeout`，既不扣死亡惩罚、也不要求打赢——跑出去=避开挨打+避开死亡惩罚，严格优于正常战斗（奖励投机）。
- **修复**：出界改为**传送回场中央并继续战斗**（`Arena.PlacePlayer`），不再结束回合；同一回合连续出界 >40 次才判死亡兜底。代码注释保留了这次事故（"round 2 of the first training run"）。
- **验证**：wm1 起 timeout 归零（wm1/wm2/r3/r4 的 `result` 全是 death），刷分行为不再出现。

### 3.3 时间惩罚在惩罚"活着"

- **现象**：wm1 的 44 个回合存活几乎恒定 459 步，回报越训越低。
- **根因**：`time_penalty = -0.002/步`。单步虽小，乘上几百步就是 -1 以上；配合"挨打也负分"，早死反而少扣分——最优解是摆烂等死。
- **修复**：时间惩罚默认改为 `0`，新增**存活奖励** `alive_bonus`（r3 时 +0.004/步，r5 起 0.001 防止"苟着刷分"压过输出）。
- **验证**：r3 回报曲线首次与存活同向（-3.56 → -2.00，存活 445 → 840 步）；此后 `[progress]` 回报与 CSV 平均长度趋势一致，才具备解读价值。

### 3.4 平台高度：`Main.worldSurface` 不是地表

- **现象**：整图向下挖了约 100 格变天坑，清方块数量级异常（曾到 40 万格）。
- **根因**：`Main.worldSurface` 是"地下层起始线"，比真实地表深约 100 格。
- **修复**：改为**中心列地形扫描**（从 y=8 往下找连续实心层）取真实地表；平台坐标通过 `ModSystem.SaveWorldData/LoadWorldData` 写入世界存档，下次进世界直接复用，不再依赖会被污染的 `spawnTileY`。
- **验证**：日志 `saved platform geometry to world data (centerX=2100 floorTileY=209)`；整图构建 `killed=22 drainedLiquid=0 floorPlaced=8352 in 156ms`——挖掘量正常。

### 3.5 健康检查"差一格"

- **现象**：平台明明铺好，却一直报"平台不健康"，训练在 reset 阶段反复中止。
- **根因**：`IsHealthy()` 采样列比 `Build()` 实际写入范围多一列（采样 `x=4188`，铺砖只到 `x=4187`）。
- **修复**：按 Build 实际写入的列范围采样（`[MapMargin, maxTilesX-Margin-1]`），保留"中心上方 6 格必须无方块"的检查，并打印具体失败位置。
- **验证**：`platform sample: ... floor0=type0 ...`（采样点都是泥地），构建后健康检查通过。

### 3.6 为了躲水把平台抬到天上

- **现象**：整块平台被建到 y=51 的高空。
- **根因**：把"天上水洼（y=53 附近）"误当成海平面，于是抬高平台来躲水，方向反了。
- **修复**：平台**保持真实地表高度**，改为把平台上方（`ClearHeight=340`）和平台两格内的液体用 `WorldGen.EmptyLiquid` 抽干。
- **验证**：日志 `drainedLiquid=0 floorPlaced=8352`（本世界中心区无积水），reset 后玩家稳定落在 `floorY=3344`、`life=400/400`、`onGround=True`。

### 3.7 受伤课程 `dmg_scale`

- **现象**：大师模式伤害太高，400 血挨三四下就死，策略还没学到东西就结束回合。
- **根因**：大师模式伤害倍率是普通模式的数倍，早期探索几乎不可能活到看见信号。
- **修复**：模组在 `BridgePlayer.ModifyHurt` 用 `modifiers.FinalDamage.Scale(dmg_scale)` 缩放玩家受伤（0.05~5 可调），训练器通过 reset 的 `dmg_scale` 按课程线性上升。
- **验证**：调试会话实测 `dmg_scale=1.0` 受伤 155 点 vs 0.3 时 83 点（**来自会话记录，未落盘**）；模组日志可见 `episode N started (... dmgScale=0.3 ...)` 逐步升到 1.0；r3 的五等分 `dmg_scale` 0.44 → 0.95 与 `docs/RESULTS.md` 一致。

### 3.8 课程回调的 resume bug（r6 作废的原因）

- **现象**：r6 名义上是 hp 0.5→1.0 课程，但模组日志从第一局就是 `hpScale=1`，`episodes.csv` 的 `hp_scale` 全是 1.0000。
- **根因**：`CurriculumCallback` 用 SB3 的**绝对** `num_timesteps` 算进度。`--resume` 时计数器从上一轮累计（150,528）开始，`150528 / (120000×0.8) > 1` → 进度直接 100%，血量一次性拉满，课程从未生效。
- **修复**：在 `_on_training_start` 记录 `_start_timesteps`，进度改为 `(num_timesteps − start) / (total_steps × ramp_fraction)`；顺带把 `_applied` 重置。
- **验证**：mock 里 `[curriculum]` 按 `hp_scale` 0.71 → 0.92 正常爬升；r6b 的模组日志 `hpScale` 从 0.50 逐段升到 0.85。

### 3.9 时间课程跑在策略能力前面 → 自适应胜率课程

- **现象**：r6b（半血）90 回合 0 胜；r8 把血量推到 1.0 时胜率已归零。时间课程总是"先加难度，再看能不能跟上"。
- **根因**：课程进度与策略能力解耦——按时间排的难度不会等策略。
- **修复**：新增 `AdaptiveHPCurriculumCallback`：滚动 40 局胜率 ≥50% → `hp_scale += 0.05`；≤15% → `−= 0.05`；范围锁 0.30~1.00。每次 rollout 结束执行一次并打印 `[curriculum]` 行。
- **验证**：r9 的 `[curriculum]` 日志完整记录了 0.30↔0.60 三次拉锯；也因此**量出了硬边界**（§8）。附带发现：自适应课程本身不会让策略变强，它只是防止课程跑飞。

### 3.10 确定性策略塌缩（同一个模型，两种口径差很多）

- **现象**：r10 训练内 16.2% 胜率，但确定性评测 0/12、只打 3,814 伤害、15.2 秒就死；采样评测 8,939 伤害、25.7 秒、9/12 拆双手。
- **根因**：PPO 训练时动作从分布采样，赢的轨迹依赖动作多样性；`argmax` 每个时刻取概率最高动作，恰好组合成一条固定自毁轨迹（12 局长度 437–473，方差极小）。
- **修复/缓解**：评测与演示统一提供两种口径；`scripts/demo.cmd` 默认用 `--no-deterministic`（采样）。根治要靠继续训练让确定性行为变好（r11 计划未执行）。
- **验证**：同模型两种口径的 `[eval]` 输出见 §2.3。

### 3.11 连续 resume 在同一难度上训练会退化（r4、r6）

- **现象**：r4（续 r3，满难度 20 万步）五等分存活 853→924→807→719→760；r6（实际满难度硬续）五等分 981→881→896→796→692。都是"越训越差"。
- **根因**：没有新信息、没有课程推进时，PPO 在固定难度上持续更新只会漂移/过拟合当前采样；熵逐渐下降，策略收敛到某个局部行为（配合 r4 的评测 32.4s < r3 的 34.3s）。
- **修复/教训**：**不要在同难度无限续训**；要么推进课程（r9 自适应），要么改变任务（r5 换观测、r10 换输出）。选模型必须看固定评测，不能看"谁训得久"。

### 3.12 其它调试坑（简述）

- `Main.tile[x,y]` 是值拷贝，直接改字段不生效 → 一律走 `WorldGen.KillTile/PlaceTile/EmptyLiquid`。
- `Player.accessory` 不存在（1.4.4.9 无独立饰品数组）→ 直接写 `armor[]`/`inventory[]` 并清空多余槽位。
- `statLifeMax` 每 tick 被引擎重算覆盖 → 改 `ConsumedLifeCrystals` 等输入字段（`Loadout.SetMaxLifeInputs`）。
- `ModifyMaxStats` 不可重写 → 在 `ResetEffects` 里持续钉住派生输入；`Loadout` 注释记录了这次翻车。
- 二段跳没有原版饰品可用 → 模组在 `PostUpdatePlayer` 自己实现一次空中额外跳。
- 回合卡死/断线 → 一问一答 + 25 秒无 action 看门狗；`env.step` 断线重连并按截断处理。
- 历史世界出生点被旧版 bug 污染成地下 115 格 → 平台初始版本挖到地下；最终用"地形扫描 + 存档几何"根治（§3.4）。

### 3.13 评测截断：默认 1000 步会吃掉所有胜局

- **现象**：用 `evaluate()` 默认参数（或任何未显式设置 `max_episode_steps` 的调用）评测 r10，采样胜率 0，
  且每局长度几乎都不超过 ~1,000 步。
- **根因**：`evaluate.py` 函数签名默认 `max_episode_steps=1000`（1000 决策 × 2 tick / 60 = 33.3 s），
  而 r10 的胜局在 **1,076–1,324 步（35.9–44.1 s）**——截断发生在击杀之前。
- **修复**：评测时显式传 `--max-episode-steps 9000 --time-limit-ticks 9000`（与训练一致，300 s）。
  `scripts/eval.ps1` 走 CLI 默认 6000（200 s，够用），但**不要依赖函数默认值**。
- **验证**：新项目会话复测 r10 采样、正确 horizon 下出现 **2 局胜利（1,162 / 1,188 步）**；
  本仓库此前评测日志最长局 1,225 步，也证明实际运行时并未截断。
- **教训**：**评测 horizon 必须与训练 horizon 一致**，否则"0% 胜率"可能纯粹是测量假象。

## 4. 关键指标怎么读

**不要只看训练回报（`ep_rew_mean`）**，原因有四：

1. **奖励函数改过**：wm 轮 `time_penalty=-0.002`、`w_dealt=6`；r3 改成存活奖励 +0.004；r5 起 `w_dealt=25`、`win_bonus=30`、`hand_kill_bonus=2`。所以 -7 和 +20 不是同一把尺子量出来的。
2. **课程在动**：`hp_scale`/`dmg_scale` 每轮起点不同、同一轮前后段也不同。
3. **有探索噪声**：`ent_coef=0.008`，单回合方差大；一轮只有 30~257 个回合。
4. **回报含超时/截断**：timeout 不计胜负，可能掩盖"靠拖时间避战"（round2 就是例子）。

**三种"胜率"必须分开说**：

| 口径 | 含义 | 用途 |
|---|---|---|
| 训练内胜率（`episodes.csv`） | 采样策略、课程/难度在变 | 只看趋势，不能当战绩 |
| 独立评测 · 采样 | 固定难度、动作从分布采样 | **最能代表"实战能力"**，样本要 ≥30 局才稳 |
| 独立评测 · 确定性 | 固定难度、argmax | 部署/稳定性指标；PPO 常见塌缩，会比采样差 |

**真正可信的比较方式**：

- **固定难度 + 多局评测**（§2.3），两种口径都跑。
- **平均存活时长是最可信的学习信号**：直接衡量"躲"的能力（r3：`dmg_scale` 0.44→0.95 而存活 445→840，才敢说"学会了"）。
- **五等分趋势**判断"还在学 / 平台 / 倒退"：wm2/r3/r10 向上，r4/r6 后段向下。
- **伤害与拆手**反映输出能力：只有存活没有输出的策略也赢不了（r5：12/12 拆手，才从"会跑"变"会打"）。
- **死亡/超时比例**排除行为退化（全是 timeout 说明在刷漏洞，不是变强）。

**两个容易踩的读表细节**：

- `progress.json` 的 `ep_rew_mean`/`ep_len_mean` 是**最近 100 回合滚动窗口**，`train.log` 末尾的 `[progress]` 是**整轮 CSV**。r5 是最典型的例子：`progress.json` 收尾 `ep_len_mean=682.3`，CSV 全量 838 步。看板显示的是滚动窗口。
- **别默认最后一轮更好**：r4 final 在固定评测里比 r3 差 5.7%；r10 才是真正最好（满难度有胜局）。选模型必须看评测。

## 5. 最终状态（已停止训练）

训练于 2026-11-28 晚停止（用户决定），没有遗留训练进程。

### 5.1 环境现状

| 项 | 状态 |
|---|---|
| tModLoader 模组配置 | **已恢复 39 个模组**，与 `scripts/profile/enabled.original.json` 逐项比对**完全一致**（`profile_switch.cmd restore` 输出 `restored 39 mods`；随后 `enabled.json` 与备份 `MATCH`） |
| 桥模组 | `TerrariaRLBridge.tmod` 仍安装在 `Mods/`，但**不在启用列表**；想彻底清理可在 tML 里删除 |
| 训练世界 | `RLtraining` / `RLtraining2` / `RLtraining3`（各约 3 MB，整图平地大师世界），保留可复现 |
| 最佳模型 | **`checkpoints/r10/ppo_skeletron_final.zip`**（唯一在满难度下打出过胜局的模型） |
| 关键中间模型 | `r7/ppo_skeletron_170529.zip`（hp 0.30 下 67% 胜率）、`r9/ppo_skeletron_final.zip`（自适应课程极限） |
| 训练记录 | `checkpoints/{round1,round2,wm1,wm2,r3..r10}/`：`train.log`、`episodes.csv`、`progress.json`、`tb/` |
| 看板 | 已停止（原 `http://127.0.0.1:8787`） |
| 文档 | 本文 + `docs/RESULTS.md`（§10 突破小节） |

### 5.2 若要恢复训练

1. 模组切换回训练配置：`scripts\profile_switch.cmd -Mode train`，重启 tModLoader。
2. 进入训练世界（`RLtraining` 等；平台几何已存在世界存档里，进世界会自动复用）。
3. 参照 §6.3 的命令，从 `checkpoints/r10/ppo_skeletron_final.zip` 续训。
4. 训练结束记得 `scripts\profile_switch.cmd -Mode restore`。

### 5.3 下一步选项（按性价比排序）

| 选项 | 做法 | 成本 | 预期 |
|---|---|---|---|
| 继续训练提胜率 | 满难度 3 开，从 r10 续 200k+ 步（就是未执行的 r11） | ~35 分钟/轮 | 训练内胜率继续爬；确定性塌缩可能缓解 |
| 大样本评测锁定真实胜率 | 采样口径 30–50 局 | ~30 分钟 | 把"真实胜率"从"未测准"变成确定数字 |
| 原装备挑战 | 箭伤 68→34，训练/评测满难度 | 多轮训练 | 当前存活窗口 30–45s < 满血所需 ~68s，**大概率练不出来** |
| 模拟器路线 | 向量化 Python 环境 + sim-to-real 微调 | 1–3 天工程量 | 唯一能把"躲避能力"真正练上去的路（§8） |

## 6. 复现命令

所有脚本都有 `.cmd` 包装器（不受 PowerShell 执行策略限制），在仓库根目录运行。

### 6.1 环境准备与联机自检

```bat
scripts\setup_dotnet.cmd                  :: 仅首次，安装用户目录 .NET 8 SDK
scripts\build_mod.cmd                     :: 编译并安装模组（不会改 enabled.json）
scripts\profile_switch.cmd -Mode train    :: 备份 39 个模组，只启用本模组；之后必须重启 tModLoader
:: 启动 tModLoader → 新建角色 + 小世界 → 进入世界（模组休眠，不刷 Boss）
scripts\env_check.cmd                     :: 应看到 bridge port 17555 listening
scripts\check_game.cmd                    :: 自检：Boss 生成、双手存活、左右走/跳都生效
```

### 6.2 并行 3 开准备（r8/r9/r10 用的方式）

```bat
:: 1) 关闭所有 tModLoader（脚本会检查，游戏开着会拒绝，防止复制出坏档）
:: 2) 复制训练世界：生成 RLtraining2 / RLtraining3
scripts\setup_parallel.cmd -Count 3

:: 3) 主实例用 Steam 启动，进入 RLtraining（端口 17555）
:: 4) 额外两个实例（各自进入 RLtraining2 / RLtraining3）
scripts\launch_instance.cmd -Port 17556
scripts\launch_instance.cmd -Port 17557

:: 5) 确认三个端口都在监听
Get-NetTCPConnection -LocalPort 17555,17556,17557 -State Listen
```

> 每个实例必须加载**不同**的世界文件（同一世界开两次会互相覆盖存档）。模组读取 `TERRARIA_RL_PORT` 决定监听端口；`launch_instance.cmd` 会自动设置它。

### 6.3 各轮关键参数（直连 python 调用）

`.cmd` 包装器已支持 `-Steps -Curriculum -Resume -HpScale -Port -Seed -Envs -Ports -WarmStart -OldObsDim`；历史轮次里还有 `--decision-ticks`、`--dmg-scale-start`、`--adaptive-hp*` 等参数，所以当时是在 `python/` 下直接调用：

```powershell
cd python

# wm1：20k 步，30 Hz，课程 hp/dmg 0.4→1（前 80%）
python -m terraria_rl.train_ppo --steps 20000 --decision-ticks 2 --curriculum --dmg-scale-start 0.4 --out ..\checkpoints\wm1
# wm2：从 wm1 续训 +20k 步，满难度
python -m terraria_rl.train_ppo --steps 20000 --decision-ticks 2 --resume ..\checkpoints\wm1\ppo_skeletron_final.zip --out ..\checkpoints\wm2
# r3：60k 步，课程 hp 0.4→1 / dmg 0.2→1（前 90%）
python -m terraria_rl.train_ppo --steps 60000 --decision-ticks 2 --curriculum --curriculum-fraction 0.9 --out ..\checkpoints\r3
# r4：从 r3 续训 200,000 步，满难度
python -m terraria_rl.train_ppo --steps 200000 --decision-ticks 2 --resume ..\checkpoints\r3\ppo_skeletron_final.zip --out ..\checkpoints\r4
# r5：150k 步，108 维，r3 热启动，300 秒回合，新奖励
python -m terraria_rl.train_ppo --steps 150000 --decision-ticks 2 --hp-scale 1.0 --dmg-scale 1.0 `
  --max-episode-steps 9000 --time-limit-ticks 9000 --alive-bonus 0.001 --w-dealt 25 `
  --hand-kill-bonus 2.0 --win-bonus 30 --warm-start ..\checkpoints\r3\ppo_skeletron_final.zip `
  --old-obs-dim 76 --out ..\checkpoints\r5 --seed 46
# r7：固定 hp 0.30 引导胜局（从 r5 续训）
python -m terraria_rl.train_ppo --steps 80000 --decision-ticks 2 --hp-scale 0.3 --dmg-scale 1.0 `
  --max-episode-steps 9000 --time-limit-ticks 9000 --alive-bonus 0.001 --w-dealt 25 `
  --hand-kill-bonus 2.0 --win-bonus 30 --resume ..\checkpoints\r5\ppo_skeletron_final.zip --out ..\checkpoints\r7 --seed 49
# r9：自适应胜率课程（3 开并行）
python -m terraria_rl.train_ppo --steps 200000 --envs 3 --ports 17555,17556,17557 --decision-ticks 2 `
  --dmg-scale 1.0 --adaptive-hp --adaptive-hp-start 0.5 --adaptive-hp-min 0.3 --adaptive-hp-max 1.0 `
  --adaptive-hp-step 0.05 --adaptive-hp-window 40 --adaptive-hp-up 0.5 --adaptive-hp-down 0.15 `
  --max-episode-steps 9000 --time-limit-ticks 9000 --alive-bonus 0.001 --w-dealt 25 `
  --hand-kill-bonus 2.0 --win-bonus 30 --resume ..\checkpoints\r8\ppo_skeletron_final.zip --out ..\checkpoints\r9 --seed 52

# r10（最终最好的一轮）：满难度 + 箭伤 68（需先打包新模组），3 开并行
python -m terraria_rl.train_ppo --steps 150000 --envs 3 --ports 17555,17556,17557 --decision-ticks 2 `
  --hp-scale 1.0 --dmg-scale 1.0 --max-episode-steps 9000 --time-limit-ticks 9000 `
  --alive-bonus 0.001 --w-dealt 25 --hand-kill-bonus 2.0 --win-bonus 30 `
  --resume ..\checkpoints\r9\ppo_skeletron_final.zip --out ..\checkpoints\r10 --seed 53
```

> 奖励权重不会打印在 `train.log` 的 `[setup]` 行里；r3/r4 的 `w_dealt=6`、`alive_bonus=0.004`、`win_bonus=10` 来自会话记录（**未落盘**）。复现时请显式传参。另外 `train.log` 的 `[setup] PPO ...` 行会记录 `out` 与 `decision_ticks`，可作为当时配置的旁证。

### 6.4 评测（可跨轮比较的唯一方式）

```powershell
cd python

# 确定性口径（argmax）
python -m terraria_rl.evaluate --model ..\checkpoints\r10\ppo_skeletron_final.zip `
  --episodes 12 --port 17555 --hp-scale 1.0 --dmg-scale 1.0 --decision-ticks 2 `
  --max-episode-steps 9000 --time-limit-ticks 9000

# 采样口径（更接近实战；建议 ≥30 局）
python -m terraria_rl.evaluate --model ..\checkpoints\r10\ppo_skeletron_final.zip `
  --episodes 30 --port 17555 --hp-scale 1.0 --dmg-scale 1.0 --decision-ticks 2 `
  --max-episode-steps 9000 --time-limit-ticks 9000 --no-deterministic
```

`evaluate.py` 现已统计每局 `dmg_dealt` 与 `hands_down`（拆手数），SUMMARY 会打印两列的均值。`scripts\eval.cmd` 是简化包装（未暴露 `--decision-ticks/--dmg-scale`），做 30 Hz 固定难度对比时用上面的直接调用。

### 6.5 看它打（演示）

```bat
:: 游戏里需要已加载训练世界；默认用满难度 + 采样口径
scripts\demo.cmd -Episodes 5
scripts\demo.cmd -Port 17556 -Episodes 10
```

### 6.6 看板与收尾

```bat
scripts\dashboard.cmd                          :: http://127.0.0.1:8787
scripts\dashboard.cmd -Out ..\checkpoints\r10  :: 看指定轮次
scripts\profile_switch.cmd -Mode restore       :: 训练结束，还原 39 个模组（然后重启游戏）
```

TensorBoard：`python -m tensorboard --logdir checkpoints`。排错先看模组日志 `%USERPROFILE%\Documents\My Games\Terraria\tModLoader\Logs\TerrariaRLBridge.log`，关键行：`boss assembled ... totalMaxHp=`、`episode N ended`、`heartbeat`、`platform sample`、`loadout applied`。

## 7. 数据来源与文档不一致项

| 数据 | 来源 |
|---|---|
| 各轮步数/回合/回报/课程 | `checkpoints/*/train.log` 的 `[result]`/`[progress]` 行（被 kill 的轮次无此行） |
| 平均存活、最长/最短、五等分、分血量段胜率 | 各轮 `episodes.csv`（`length`/`result`/`hp_scale` 列） |
| 滚动窗口统计（最近 100 局） | 各轮 `progress.json` |
| 自适应课程决策轨迹 | `checkpoints/r9/train.log` 的 `[curriculum]` 行 |
| 热启动细节 | `checkpoints/r5/train.log` 的 `[setup] warm start applied: copied=10 widened=2` |
| 满难度胜局、箭伤 68、Boss 总血 | tModLoader 的 `TerrariaRLBridge.log`（`loadout applied`、`episode N ended: win`、`boss assembled`） |
| 独立评测数字（r3/r4/r5/r10）、受伤 155 vs 83 | 评测/调试会话记录，**仓库内无原始日志（未落盘）** |
| 评测截断陷阱（`max_episode_steps=1000`）与新项目复测的 2 局胜利 | 旧仓库 `evaluate.py` 源码 + 新项目会话记录（2026-11-29） |
| r11 未启动 | 启动任务输出 `ERROR: only 0 instances listening`（未落盘，来自会话记录） |

**文档/代码已知不一致**（接手时别被误导）：

- ~~旧文档不一致~~（**已于 2026-11-28 21:26 修复**）：`README.md` / `docs/TRAINING.md` / `docs/PROTOCOL.md` / `obs.py` 原先按 20 Hz、旧奖励默认值、"满血 6200"、"OBS_DIM = 76" 描述；现已全部同步为 **30 Hz / 新奖励默认值 / 大师 15198 总血 / 108 维观测**，并补齐并行多开与 demo 命令。保留此条仅为历史记录。
- `scripts/train.ps1` 的默认输出目录是 `checkpoints/`，历史轮次目录是直接调用训练器产生的；`-Envs/-Ports` 是后来补的。
- `train.log` 的 `steps_per_sec` 在续训轮里是"绝对累计步数 ÷ 本次 wall time"，会虚高 2–4 倍（§2.4）。
- `progress.json` 的 `ep_len_mean` 是最近 100 局滚动值，与 CSV 全量均值不同（r5：682.3 vs 838）。
- r8 的分血量段胜率若按 `docs/RESULTS.md` 的 0.45-0.65 分段会合并掉一个 hp=0.71 的胜局；按 0.45/0.60/0.75/0.90 分段的文件级数字见 §2.2。

## 8. 结论：什么起了作用、瓶颈在哪

### 8.1 按证据列出"起了作用"的改动

| 改动 | 证据 | 效果 |
|---|---|---|
| 修奖励：去时间惩罚 + 存活奖励 | wm1 存活恒定 459 步/回报下降 → r3 五等分 445→840，回报 -3.56→-2.00 | 策略开始"想活"，学习信号出现 |
| 观测加弹幕相对速度 + `w_dealt=25` + 打手奖励 | r5 独立评测 44.7s（vs r3 34.3s，+30%），12/12 局拆手、7/12 拆双手 | 从"只会跑"变成"会打" |
| 低血量胜局引导（hp 0.30） | r7 30 回合 20 胜（67%），首次真实 win；奖励中的 +30 被收集 | 打通"赢"的奖励通路 |
| 3 开并行（每实例独立世界+端口） | r8 122,880 步/1,408s≈87.3 步/秒；r9/r10 约 87.4/87.5 步/秒（单开 29.5–29.7） | 约 3× 吞吐，20 万步 111 分钟→38 分钟 |
| 自适应胜率课程 | r9 `[curriculum]` 三次 0.30↔0.60 拉锯；分血量段 55%/10%/0% | 防止课程跑飞，并把能力边界**量出来**（≈0.55–0.60 血量） |
| 提高输出（箭伤 34→68） | r10 满难度 179 回合 29 胜（16.2%），回报 14.35→23.99，胜局 38–45 s | **大师满难度首胜**；证明瓶颈此前是"输出不足导致击杀窗口超出存活窗口" |

### 8.2 瓶颈在哪

1. **存活窗口是最终瓶颈**：策略在满难度下能活 30–45 秒（独立评测 34–45 s），而满血 15,198 血需要 ~68 秒持续输出。把 DPS 翻倍后击杀压缩到 ~40 秒，才刚好落进窗口——所以"能赢"靠的是缩短战斗，而不是躲得更好。
2. **样本效率**：真实游戏 30 步/秒，20 万步 ≈ 2 小时、~250 回合；PPO 在这个量级只能学到"能赢几次"，学不出稳定躲避。3 开把速度提到 ~90 步/秒已是本机上限（16 GB 内存，每实例约 1 GB）。
3. **确定性部署不稳**：argmax 塌缩成 15 秒自毁；需要继续训练或部署时用采样。
4. **真实胜率未测准**：训练内 16.2% vs 独立 0/12（采样最好一局 96% 血量）。要下"稳定打赢"的结论，至少需要 30–50 局采样评测。

### 8.3 一句话总结

这个项目从零搭起了"tModLoader 桥 + Gym 环境 + PPO + 评测/看板/并行/文档"的完整管线，并**在大师模式满难度下打出了真实胜局**（训练内 16.2%、模组日志多次 `ended: win`、击杀 38–45 秒）；但策略尚不稳定（独立评测 0/12、采样平均 59% 血量），瓶颈已定位为**存活窗口**——要突破它，下一步要么继续加训练量/换部署口径，要么走模拟器路线把"躲避"真正练出来。

文档维护：随每轮训练更新
