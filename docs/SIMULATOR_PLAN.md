# 模拟器项目交接文档

> **项目**：泰拉瑞亚大师模式骷髅王（Skeletron, Master）强化学习 —— 模拟器（sim）阶段
> **生成时间**：2026-11-29
> **仓库**：https://github.com/Youshuizhikon/terraria-rl （public）
> **用途**：把这份文档交给另一个会话/另一位执行者，按 Phase 0 → 5 依次完成"反编译→向量化模拟器→sim-to-real"。

---

## 0. 项目边界与目录（先读这一节）

### 0.1 两个项目相互独立

| | **旧项目（参考，冻结）** | **新项目（本计划执行地）** |
|---|---|---|
| 位置 | `C:\Users\Lenovo\Documents\deepseek-harness\default-workspace\terraria-rl` | **`F:\dshworkspace\terraria-sim\`**（F 盘；正式路径） |
| 远端 | https://github.com/Youshuizhikon/terraria-rl | 独立新仓库（可稍后创建），**不向旧仓库推送** |
| 状态 | **只读参考**：真机管线 + 14 轮训练 + 报告已固化并公开 | 活跃开发（模拟器阶段） |
| 可以做什么 | 读代码/文档/数据；把需要的文件**复制**出来 | 任意修改 |
| 不可以做什么 | **不改代码、不改文档、不改 checkpoints、不 build、不提交、不 push** | — |

**为什么要分开**：旧项目是可复现的 benchmark（真机 30Hz 管线 + r10 模型 + 报告）。模拟器阶段要改模组（加 `record`、可能扩展协议），如果直接在旧仓库做，会破坏这份可复现性。所以新项目**复制**旧项目的必要部分到 F 盘，独立演进。

### 0.2 路径约定

- 新项目根目录：`F:\dshworkspace\terraria-sim\`（本文所有相对路径都相对它）
- 复制来源：旧仓库，或直接 `git clone https://github.com/Youshuizhikon/terraria-rl F:\dshworkspace\terraria-sim`
- 运行时数据：`F:\dshworkspace\terraria-sim\data\recordings\`（**不入库**，已 gitignore）
- 游戏侧路径与盘符无关：tModLoader 仍读 `%USERPROFILE%\Documents\My Games\Terraria\tModLoader\`

### 0.3 新项目目录结构（建议）

```
F:\dshworkspace\terraria-sim\
├── README.md
├── PROVENANCE.md          # 每个复制文件的来源 commit 与改动说明（必须维护）
├── docs\                  # 复制 PROTOCOL.md / TRAINING.md / SIMULATOR_PLAN.md；新增 sim_calibration.md
├── python\terraria_rl\    # 复制 obs.py / protocol.py / env.py（奖励部分）等"共享语义"副本
├── mod\                   # 复制 ModSrc/TerrariaRLBridge，改命名空间 + 加 record 命令
├── sim\                   # 新代码主体（见 §3.1）
├── scripts\               # sim_record / sim_calibrate / sim_replay / sim_train / sim_eval
├── data\recordings\       # 录制数据（gitignore）
└── checkpoints\sim\       # 模拟器训练产物
```

### 0.4 复用旧项目代码的方式：**复制，不修改**

- **必须复制**：
  - `python/terraria_rl/obs.py`（108 维观测；模拟器必须产出同样布局）
  - `python/terraria_rl/protocol.py`（state schema / 校验）
  - `python/terraria_rl/env.py` 中的奖励函数（建议抽成 `sim/rewards.py`，两边语义一致）
  - `ModSrc/TerrariaRLBridge/**`（作为新项目模组的起点）
- 复制后在 `PROVENANCE.md` 写明：来源仓库 / commit / 文件 / 是否改动。旧项目当前 commit 为 `4f449e3`（以此为准）。
- 复制后**允许在新项目里改**，但必须：
  1. 在 `PROVENANCE.md` 登记差异；
  2. 保持**观测 108 维布局、动作语义、奖励公式**与旧项目一致（否则真机评测不可比）。
- 若发现旧项目的 bug：**在新项目里修**并记录，不要回去改旧仓库（可以另外提 issue/记在 PROVENANCE）。

### 0.5 新会话开场指令（复制这段）

> 读 `docs/SIMULATOR_PLAN.md`，从 Phase 0 开始执行。新项目根目录 `F:\dshworkspace\terraria-sim\`（F 盘，独立项目）。旧项目 `C:\Users\Lenovo\Documents\deepseek-harness\default-workspace\terraria-rl` 与 https://github.com/Youshuizhikon/terraria-rl 只作为**只读参考**：可以读、可以复制文件，但**不要修改、不要构建、不要提交旧项目**。先做 Phase 0 的 record 命令与 trace 数据格式；每个 Phase 通过门禁后再进入下一阶段。

### 0.6 硬约束（不要违反）

1. **旧项目只读**（见 §0.1）：不改、不 build、不 commit、不 push。
2. 模拟器代码全部在新项目（`sim/`、`mod/` 副本），不要在运行时跨盘 import 旧项目。
3. 录制数据放 `data/recordings/`，不入库。
4. 每个 Phase 有门禁，不过门禁不进入下一阶段。
5. **真机评测是唯一验收标准**（游戏在旧机器上跑，与项目放哪块盘无关）。
6. 所有复制/改动登记到 `PROVENANCE.md`。

---

## 1. 背景与目标

### 1.1 已经做完的部分（现状）

真机 RL 管线已建成并跑通 14 轮训练：

- tModLoader 1.4.4.9 模组（C#）⇄ 本地 TCP NDJSON（端口 17555）⇄ Python Gymnasium 环境 ⇄ PPO（stable-baselines3，CPU）
- 观测 **108 维**（玩家 6 + 场地 1 + Boss 存活 1 + 头/双手各 6 + 伤害 2 + 弹幕 16×5）
- 动作 `MultiDiscrete([3, 2])`（左/不动/右 × 是否跳跃），每 **2 个游戏 tick = 30 Hz** 决策
- 模组侧：整图平整场地、自动瞄准开火（每 10 tick 一发）、固定装备与 buff、玩家血量权威
- 最佳模型：`checkpoints/r10/ppo_skeletron_final.zip`
  - 满难度（15,198 血）训练内 **29/179 = 16.2%** 胜局，击杀 38–45 秒
  - 独立评测：确定性 0/12（avg 15.2s、3,814 伤害）；采样 0/12（avg 25.7s、8,939 伤害，最好一局 96% 血量）

**瓶颈已定位**：策略的"存活窗口"只有 30–45 秒，而满血击杀需要 ~68 秒。真机 30 步/秒、3 开 90 步/秒的吞吐不够学出稳定躲避。

### 1.2 为什么做模拟器

| 项 | 真机 | 模拟器（目标） |
|---|---|---|
| 步/秒 | 30（3 开 90） | **5–15 万** |
| 150M 步耗时 | 约 58 天 | 约 20–50 分钟 |
| 可控性 | 只能改血量/伤害/装备 | 任意参数、可复现、可回放 |

先例（**几乎同款**，务必先读）：
[universal-modder · Eye of Cthulhu RL agent](https://github.com/rehan-remade/universal-modder/blob/6a8865ae171b406f50892c7f46fc5f45655269eb/knowledge/games/terraria/eye-of-cthulhu-rl-agent.md)

它的关键数字和做法：
- 反编译 1.4.5.8 → 用 numpy/numba 移植 Boss AI（aiStyle 4/5）、玩家物理、枪械与伤害规则 → 向量化模拟器 **~170k 步/秒**
- PufferLib 3 PPO：**30M 步 → 35% 胜率；150M 步 → 99.7%**（模拟器内）
- **trace replay** 校验：真机 `t` 帧状态+动作 → 模拟器 → 对比 `t+1`，要求逐变量一致（它做到 Boss 速度误差 99.9% 级别）
- 策略 MLP 权重**导出成 C#** 塞回 tModLoader 模组（我们不必这么做，继续用 Python 推理即可）
- 三个关键坑：动作延迟差 1 帧、float32 vs float64 漂移、隐藏 buff（向日葵 Happy! 移速 ×1.21）

### 1.3 成功判据（总表）

| Phase | 门禁 | 不通过的处置 |
|---|---|---|
| 0 | 录制 20–50 局有效数据；trace replay 工具能跑通（哪怕误差大） | 修数据采集 |
| 1 | trace replay 中位位置误差 **< 5 px**、p99 < 20 px；速度误差 < 1 px/tick；伤害序列一致 | 修物理/参数 |
| 1 | 4 组分布统计（存活时长 / DPS / 受伤率 / Boss 接近时间）误差 **< 30%** | 同上 |
| 2 | 向量化吞吐 **≥ 5 万步/秒**，且与单环境统计一致 | 优化（numba） |
| 3 | 模拟器内满难度胜率 **≥ 80%** | 加训练量/调课程 |
| 4 | **真机满难度胜率 ≥ 50%（原装备箭伤 34）** | 域随机化/微调迭代 |

---

## 2. 现有资产清单

### 2.1 关键文件

> 下表列的是**旧项目（只读参考）**里的文件；新项目按 §0.4 **复制**需要的部分到 `F:\dshworkspace\terraria-sim\`，并在 `PROVENANCE.md` 登记。

| 文件 | 作用 | 模拟器阶段要不要改 |
|---|---|---|
| `python/terraria_rl/protocol.py` | state/reset/action 的消息 schema、`validate_state` | **不改**，模拟器要产出同样字段 |
| `python/terraria_rl/obs.py` | 108 维观测构造（**必须在模拟器里复用**） | 不改 |
| `python/terraria_rl/env.py` | 奖励/终止/课程钩子（`_compute_reward`、`set_hp_scale`、`set_dmg_scale`） | 不改；模拟器用自己的 env 类但**复用奖励公式** |
| `python/terraria_rl/mock_game.py` | 现有简化模拟器（协议级、非物理级） | **可作为骨架**，但保真度不够，需重写物理层 |
| `python/terraria_rl/train_ppo.py` | PPO 训练、`--warm-start`（换观测维度）、`--adaptive-hp` 课程 | 加 `--sim` 入口或独立 `train_sim.py` |
| `python/terraria_rl/evaluate.py` | 真机评测（确定性/采样、伤害、拆手） | 不改 |
| `ModSrc/TerrariaRLBridge/Bridge/RlSession.cs` | 状态机、state 序列化、reset/action 处理 | **Phase 0 加录制命令** |
| `ModSrc/TerrariaRLBridge/Bridge/Loadout.cs` | 装备/buff/箭伤（**34→68** 是训练负载旋钮） | 可能加"恢复 34"开关 |
| `ModSrc/TerrariaRLBridge/Bridge/Arena.cs` | 整图平整场地 | 不改 |
| `docs/PROTOCOL.md` | 协议契约 | 不改（加录制格式说明） |
| `docs/TRAINING_JOURNAL.md` | 完整训练历史、踩坑、结论 | 只读参考 |
| `docs/training_report.html` | 可视化总报告 | 只读参考 |

### 2.2 关键常量（已实测/代码里可查）

| 项 | 值 |
|---|---|
| 玩家碰撞盒 | 20 × 42 px |
| 决策间隔 | 2 game ticks（30 Hz）；`decision_ticks=2` |
| 时间上限 | `time_limit_ticks=9000`（x2 tick = 300 s）；`max_episode_steps=9000` |
| 跳跃初速 / 二段跳 | -6.5 / -7.6 px/tick；移速倍率 1.25 |
| 箭 | 每 10 tick 一发、速度 13 px/tick；**master 伤害 68**（r10 起；此前 34） |
| Boss 血量（master） | 头 11,220 + 双手各 1,989 = **15,198** |
| Boss 命中/伤害 | 大师模式接触伤害（实测单次约 100+），玩家上限 400 |
| 观测 | 108 维（见 `obs.py`）；坐标相对玩家、`/600`；速度 `/20`；clip ±10 |
| 动作 | `MultiDiscrete([3,2])` |
| 奖励（当前代码） | `w_dealt=25`（按 Boss 总血归一）、`w_taken=2`（按玩家血归一）、`alive_bonus=0.001`、`hand_kill_bonus=2`、`win_bonus=30`、`death_penalty=5`、`time_penalty=0` |

### 2.3 真机基线数据（模拟器的对照标准）

| 策略 | 平均存活 | 备注 |
|---|---|---|
| 随机/未训练 | ~459 步 ≈ 15.3s | wm1 时期，满血 Boss |
| r3（旧观测，34 箭伤） | 1,029.6 步 ≈ 34.3s | 确定性评测 12 局 |
| r5（108 维观测） | 1,340.7 步 ≈ 44.7s，伤害 5,616 | 12 局，12/12 局拆手、7/12 拆双手 |
| r10（68 箭伤） | 训练内 835 步 ≈ 27.8s，29/179 胜 | 击杀 38–45s |

### 2.4 环境

- Windows，Python 3.12（Anaconda，`F:\anacoda3`），`.NET 8 SDK` 在 `%LOCALAPPDATA%\Microsoft\dotnet`
- 依赖：`torch 2.4.1+cpu`、`gymnasium 1.2.1`、`stable-baselines3 2.7.0`、`numpy`（**注意 numpy<2**，PufferLib 也要求）
- Python 测试：`cd python && python -m pytest -q`（当前 51 项全过）

---

## 3. 架构设计

### 3.1 目录（新建）

```
sim/
├── __init__.py
├── params.py          # 标定常量（Phase 1 产出）
├── state.py           # 生成与 protocol.py 完全一致的 state dict（含 arena/boss/proj）
├── physics.py         # 玩家物理（加速/摩擦/跳跃/二段跳/击退/无敌帧/地形碰撞）
├── boss.py            # 骷髅王 AI（头/双手，接触伤害，阶段切换）
├── projectiles.py     # 头部弹幕（手死后）
├── arrows.py          # 自动瞄准箭（发射/飞行/命中/伤害）
├── damage.py          # 伤害计算（防御/暴击/随机方差/无敌帧）
├── env.py             # 单环境 Gym API（复用 obs.py 与奖励公式）
├── vec_env.py         # 批量向量化（B=256~512）+ SB3 VecEnv 适配器
├── record.py          # 读取 Phase 0 的 JSONL 录制
├── calibrate.py       # 参数拟合（最小二乘/网格搜索）
├── trace_replay.py    # 逐帧回放校验器（核心门禁工具）
└── report.py          # 生成标定报告（误差表+分布对比图）
scripts/
├── sim_record.cmd/.ps1    # 触发模组录制（可选，主要靠游戏内命令）
├── sim_calibrate.cmd      # 拟合参数
├── sim_replay.cmd         # trace replay 校验
├── sim_train.cmd          # 模拟器内训练
└── sim_eval.cmd           # 模拟器内评测
data/recordings/           # gitignore：*.jsonl + meta.json
```

### 3.2 数据契约（不要另起炉灶）

模拟器每一步必须产出与 `protocol.py` 的 `state` **逐字段一致**的 dict，然后直接调用 `obs.build_obs(state)` 得到 108 维观测。示例（关键字段）：

```json
{
  "type":"state","ep":7,"tick":42,"done":false,"result":null,
  "player":{"x":1600.0,"y":1480.5,"vx":3.1,"vy":-1.2,"hp":380,"maxhp":400,
            "onGround":true,"jumps_left":1,"dead":false},
  "boss":{"active":true,
          "head":{"x":1800.0,"y":1300.0,"vx":0.0,"vy":0.0,"hp":10000,"maxhp":11220,"alive":true},
          "hands":[{...},{...}]},
  "dmg_dealt":12.0,"dmg_taken":0.0,
  "proj":[{"x":1750.0,"y":1350.0,"vx":-6.0,"vy":2.0,"kind":1}],
  "arena":{"center_x":1234.0,"floor_y":1500.0}
}
```

奖励直接调用 `env.py` 里同一套逻辑（建议把 `_compute_reward` 抽成 `rewards.py` 纯函数，两边共用；改动要同时跑 51 项测试）。

### 3.3 批量数组布局（Phase 2）

- 每个环境一个结构体数组（或若干 `np.ndarray` 列）：`pos[2], vel[2], hp, on_ground, jumps, iframe, jump_latch`；Boss：`head[4], hands[2][4], hp[3], phase`；弹幕：固定上限 `P=32` 的 `pos/vel/kind/alive`；箭：固定上限 `A=16`。
- `step(actions)` 一次推进 **2 个游戏 tick**（与真机决策间隔一致），返回 `obs[B,108]`、`rew[B]`、`done[B]`。
- 地形在整图平整后就是"y = floor 的平面"，碰撞用解析公式，不要做瓦片扫描。

---

## 4. Phase 0 · 遥测采集（需游戏，约 0.5–1 天）

### 4.1 目的

拿到真实战斗的 **tick 级轨迹**，用于 (a) 参数拟合，(b) trace replay 校验。

### 4.2 模组改动（`RlSession.cs`）

> ⚠️ 这里的改动做在**新项目自己的模组副本**里（`F:\dshworkspace\terraria-sim\mod\`，建议把命名空间改成 `TerrariaRLSimBridge`、`build.txt` 里的内部名同步改掉，生成 `TerrariaRLSimBridge.tmod`），不要动旧仓库的 `ModSrc/`。同一时间只启用一个桥模组即可。

新增 `record` 命令（或 `record_start` / `record_stop`）：

```json
{"cmd":"record","path":"C:\\...\\data\\recordings\\run03.jsonl","episodes":5}
```

实现要点：

- 每 **1 个 game tick** 写一行 JSONL：`{"tick":int,"state":{...完整 state...},"action":{"move":int,"jump":int},"applied_tick":int}`；
  其中 `state` 直接复用 `EmitState` 的序列化（注意：不要在录制时也向 socket 发 state，避免干扰）。
- 记录**动作生效 tick**（关键：游戏里动作在 `t` 帧收到、`t+1` 生效的可能性，参考项目踩过这个坑）。
- 记录**额外隐性量**用于标定：玩家 `player.velocity`、`player.position`、是否受击/无敌帧剩余、Boss 的 `ai[]` 关键计数（若能取）、箭生成/命中事件、随机种子（`Main.rand` 不可控，但可记录伤害值反推）。
- 录制期间**不改变**正常训练语义（可以边训练边录 1 局，或单独录）。
- 文件写失败不能影响游戏（try/catch，日志警告）。

### 4.3 采集策略（20–50 局）

| 策略 | 局数 | 目的 |
|---|---|---|
| 随机动作 | 10 | 覆盖大幅度移动/跳跃 |
| r10 模型（采样） | 10–20 | 覆盖"正常打法"（拆手、贴脸、躲弹） |
| 脚本化：站桩不动 / 一直向左跑 / 原地跳 | 各 3 | 分离物理参数（加速、摩擦、跳跃、击退） |

建议把录制文件命名 `run_<id>_<strategy>.jsonl`，旁边写 `meta.json`（轮数、装备、箭伤、日期）。

### 4.4 验收

- [ ] 至少 20 局、每局 ≥ 600 tick 的连续 JSONL（无丢帧）
- [ ] 随机抽查：`state` 能被 `protocol.validate_state` 通过
- [ ] 能复算出"_局内伤害累计 = Boss 掉血"，确认没有漏采样

---

## 5. Phase 1 · 单环境模拟器 + 标定（约 1–2 天）

### 5.1 目标

用 `sim/` 单环境复刻一局战斗；用 **trace replay** 把误差压到门禁内。

### 5.2 实现顺序（建议）

1. **`state.py`**：把模拟器内部量拼成 state dict（先跑通空场景）。
2. **`physics.py`**：玩家水平加速/摩擦/最大速度、重力/下落、跳跃与二段跳、落地判定、**击退**、受击无敌帧。
3. **`boss.py`**：头 + 双手的追击（加速度/阻尼/转向速率）、接触伤害（每命中一次进入无敌帧）、手死亡判定、头部阶段切换（手死后的弹幕）。
4. **`projectiles.py` + `arrows.py`**：头部弹幕的生成/飞行/追踪；自动瞄准箭（每 10 tick、瞄准"先手后头"、命中判定、伤害）。
5. **`damage.py`**：防御减伤、暴击、随机方差、无敌帧门控——**必须与真机一致**（用录制数据反推方差）。
6. **`env.py`**：`reset()`（传送、满血、Boss 生成、hp_scale/dmg_scale）、`step(action)`（推进 2 tick、复用奖励）。

### 5.3 标定方法（`calibrate.py`）

- 用录制里"脚本化策略"的局分离参数：
  - 站桩局 → 重力、摩擦、落地；
  - 一直向左/右 → 加速度、最大速度；
  - 原地跳 → 跳跃初速、二段跳、滞空时间。
- 用最小二乘/网格搜索拟合；输出 `sim/params.py`（**全部 float32**）。
- Boss 参数（加速度/转向/接触判定盒）用 r10 对局拟合：给模拟器喂同样的玩家轨迹，最小化 Boss 轨迹误差。

### 5.4 trace replay 校验器（核心，`trace_replay.py`）

```
对每条录制轨迹：t 从 0 到 N-1
  用录制的 state[t] 强制重置模拟器内部量（或直接从 state 解析）
  应用录制的 action[t]（注意 applied_tick 语义：可能是 t+1）
  step 1 tick
  比较"模拟器预测的 state[t+1]" vs "录制的 state[t+1]" 的每个变量
输出：逐变量误差表（中位/均值/p99/最大），按变量分颜色
```

**误差阈值（门禁）**：

| 变量 | 门禁 |
|---|---|
| 玩家 x/y | 中位 < 5 px，p99 < 20 px |
| 玩家 vx/vy | 中位 < 1 px/tick |
| Boss 头/手 x/y | 中位 < 5 px，p99 < 20 px |
| Boss 速度 | 与录制一致率 > 95%（参考项目做到 99.9%） |
| hp 变化序列 | **完全一致**（伤害/无敌帧/暴击规则不能错） |
| 弹幕位置 | 中位 < 5 px |

### 5.5 分布级对照（`report.py`）

用同一批"策略"在模拟器和真机各跑 20–30 局（真机数据从录制里截取），对比：

| 指标 | 真机基线 | 目标误差 |
|---|---|---|
| 随机策略存活时长 | ~15.3s | < 30% |
| r10 策略存活时长 | ~27.8s | < 30% |
| 平均 DPS | ~5,600/44.7s ≈ 125 | < 30% |
| 受伤频率（次/秒） | 从录制统计 | < 30% |
| Boss 接近到接触的时间 | ~15s | < 30% |

### 5.6 已知坑（照抄参考项目的教训）

1. **动作延迟**：真机 `t` 帧动作常在 `t+1` 生效；用 `applied_tick` 字段确认，别猜。
2. **float32**：所有常量/中间量用 `np.float32`，C# 用 float——float64 会慢性漂移。
3. **隐藏 buff**：确认场地里没有向日葵/篝火/背景墙等影响；我们的 buff 是模组固定给的，模拟器要按同一套写。
4. **随机方差**：Terraria 伤害有随机浮动/暴击；用录制反推范围，模拟器里用**同一分布**（不要用固定值）。
5. **无敌帧**：受击后 60 tick（1 秒）级别；漏掉会让"受伤率"直接翻倍。

---

## 6. Phase 2 · 向量化（约 0.5–1 天）

### 6.1 目标

- `sim/vec_env.py`：B=256~512 个并行世界，单次 `step` 处理一整批。
- 适配 SB3：实现 `VecEnv` 接口（`num_envs`、`reset` 返回 `obs[B,108]`、`step` 返回 `(obs, rew, done, infos)`），或直接写自研 PPO。
- 检测手段：`python -m sim.bench --batch 256 --steps 100000` 报步/秒。

### 6.2 验收

- [ ] **≥ 5 万步/秒**（numpy 单线程；不够再上 numba 对齐 float32）
- [ ] 批量结果与单环境逐位一致（同 seed 下 obs 误差 < 1e-5）
- [ ] SB3 `PPO` 能跑 1 万步 smoke，`checkpoints` 正常保存

### 6.3 可选优化

- numba `@njit` 重写 `step` 内核（参考项目路线：numpy → numba，注意 float32 一致）
- 或改用 **PufferLib 3** 做 env 封装（先确认 sdist 构建问题；参考项目用 `NO_OCEAN=1` 打 wheel）

---

## 7. Phase 3 · 模拟器内训练（数小时）

### 7.1 复用现有配置

- 观测/动作/奖励直接复用（`obs.py` / 奖励公式 / `--adaptive-hp` 课程逻辑可复制进 `train_sim.py`）
- 超参起点：`n_steps=1024`（多环境时按 env 数分摊）、`batch_size=256`、`lr=3e-4`、`gamma=0.99`、`gae_lambda=0.95`、`ent_coef=0.008`、网络 `[128,128]` Tanh
- 课程：建议直接抄我们验证过的**自适应血量课程**（滚动 40 局胜率 ≥50% 加难度、≤15% 降难度），起点 0.3

### 7.2 预算与验收

| 步数 | 预期（参考：30M→35%，150M→99.7%） |
|---|---|
| 10M | 能稳定赢低血量（≥0.3） |
| 30M | 满难度初现胜率（~20–40%） |
| 100–150M | 满难度 ≥ 80%（门禁） |

- [ ] 门禁：模拟器内满难度胜率 **≥ 80%**（30 局确定性 + 30 局采样）
- [ ] 顺带跑消融：`w_dealt`、`alive_bonus`、`ent_coef`、`gamma` 各 2–3 组
- [ ] 输出：`checkpoints/sim/ppo_sim_best.zip` + 曲线（沿用 `docs/training_report` 的图表风格）

---

## 8. Phase 4 · Sim-to-Real 迁移（1–3 轮，每轮 ~1 天）

### 8.1 域随机化（在模拟器里加）

| 参数 | 随机范围 |
|---|---|
| Boss 加速度/转向 | ±15% |
| Boss 接触伤害 | ±10% |
| 弹幕速度/生成间隔 | ±15% |
| 玩家动作延迟 | 0–2 tick 随机 |
| 观测噪声 | 位置 ±2 px、速度 ±0.5 px/tick |
| 摩擦/加速度 | ±10% |

### 8.2 迁移流程

1. 导出策略（SB3 zip）。用 `train_ppo.py --warm-start <sim_zip> --old-obs-dim 108` 进真机（维度相同，可直接 resume；若改过维度用 warm-start 展开）。
2. 真机满难度跑 **30 局采样 + 30 局确定性**，记录胜率/伤害/拆手（用 `evaluate.py`）。
   **必须传 `--max-episode-steps 9000 --time-limit-ticks 9000`**：`evaluate.py` 的函数默认只有 1000 步（33.3s），而 r10 的胜局在 1,076–1,324 步（35.9–44.1s），默认值会把所有胜局截断成 0%。（新项目会话已验证：正确 horizon 下 r10 采样出现 2 局胜利，1,162/1,188 步。）
3. 若 &lt; 50%：录 10 局真机失败轨迹做 trace replay，找 mismatch（大概率是物理/命中盒/延迟）→ 回 Phase 1 修参数 → 重训（或 sim 中重训 + 真机 20–50k 步 PPO 微调）。
4. 迭代至门禁。

### 8.3 装备口径

- 第一目标：**原装备（箭伤 34）满难度胜率 ≥ 50%** —— 这才是"纯躲避能力"的证明
- 若时间紧，可先交 68 箭伤版本（与 r10 同口径），再迭代到 34

### 8.4 注意

- 评测 horizon 与训练一致（`--max-episode-steps 9000 --time-limit-ticks 9000`），否则 36–44 秒的胜局会被 33 秒的默认上限截断（见 §10 已知坑）。

- 真机微调不能太长（20–50k 步 ≈ 10–30 分钟），否则会把模拟器策略"带歪"
- 每次真机评测都要记录 24–30 局，避免 r10 那种"训练内 16.2% vs 独立 0/12"的口径混乱

---

## 9. Phase 5 · 收尾发布

- 更新 `docs/TRAINING_JOURNAL.md`（新增"模拟器阶段"章节：标定误差表、训练曲线、sim→real 对比）
- 更新 `docs/training_report.html`（加模拟器训练曲线与最终真机胜率）
- 发布 GitHub Release：模拟器代码 + `sim/params.py` 标定值 + 最佳模型 + 评测 CSV
- 写一段 README 的"模拟器路线"小节，附复现命令
- 归档 `data/recordings/`（不入库，太大；放 Release 附件或云盘）

---

## 10. 已知坑总清单

| 坑 | 现象 | 对策 |
|---|---|---|
| 动作延迟 | 模拟器总比真机"快一步" | `applied_tick` 标注 + 延迟 1 tick |
| float64 | 长时间回放漂移 | 全程 float32，常量加 `f` |
| 隐藏 buff | 真机移速比模拟器快 | trace replay 逐变量对比暴露；查场地里向日葵/篝火 |
| 随机方差 | 伤害忽高忽低 | 反推分布，模拟器用同一分布 |
| 无敌帧 | 受伤率翻倍 | 显式建模 60 tick 级别无敌 |
| 击退 | 位置误差在受击瞬间爆炸 | 单独拟合击退初速/衰减 |
| 手/头命中盒 | 箭有时不中 | 用录制命中序列反推半径 |
| 观测维度漂移 | 换维度后 resume 报错 | 用 `--warm-start --old-obs-dim` |
| 训练退化 | 同难度续训 20 万步变差（我们 r4/r6 实测） | 用自适应课程、每 2 万步按评测选模型 |
| 确定性塌缩 | argmax 比采样差很多（我们 r10 实测） | 双口径评测，部署用采样 |
| 评估口径 | 训练内胜率误导 | 固定难度 + ≥30 局 + 写明口径 |
| **评测截断** | 默认 `max_episode_steps=1000`（33s）会吃掉 36–44s 的胜局 → 假 0% 胜率 | 显式传 `--max-episode-steps 9000 --time-limit-ticks 9000`；不要依赖函数默认值 |

---

## 11. 风险与退路

| 风险 | 概率 | 退路 |
|---|---|---|
| 模拟器保真度达不到门禁 | 中 | 先做"点质量简化版"（玩家点 + Boss 点 + 弹幕点，只练走位躲弹） |
| trace replay 有系统性偏差 | 中 | 用脚本化局逐参数拟合；放弃难以拟合的细节并**明确标注简化** |
| 模拟器内训练不收敛 | 低 | 参考项目 150M 步成功；我们预算够 |
| sim→real 迁移失败 | 中 | 域随机化 + 真机微调；若仍失败，退回"云农场提高真实训练量"路线 |
| 模组录制影响正常训练 | 低 | 录制在独立会话做，不影响现有管线 |

---

## 12. 时间 / 成本预算

| Phase | 工作量 | 成本 |
|---|---|---|
| 0 | 0.5–1 天（需你开一次游戏采集） | ¥0 |
| 1 | 1–2 天 | ¥0 |
| 2 | 0.5–1 天 | ¥0 |
| 3 | 数小时（本地 CPU 训 30–150M 步） | ¥0（电费） |
| 4 | 1–3 天（迭代） | ¥0 |
| 5 | 0.5 天 | ¥0 |
| **合计** | **4–7 个工作日** | **¥0**（无需云） |

---

## 13. 交接清单（给执行者）

### 13.1 开工前必须确认

- [ ] 新项目目录已就位：`F:\dshworkspace\terraria-sim\`（建议 `git clone https://github.com/Youshuizhikon/terraria-rl F:\dshworkspace\terraria-sim`）
- [ ] `PROVENANCE.md` 已创建，记录：复制自旧仓库 `4f449e3`（或之后的 commit）
- [ ] 复制过来的 `obs.py` / `protocol.py` / 奖励函数能导入并给出 108 维观测（可先在**新项目**里跑一个离线 smoke）
- [ ] 新项目模组副本能构建（`F:\dshworkspace\terraria-sim\mod\`，`dotnet build` 通过；构建需要 tModLoader 关闭）
- [ ] 已用 `scripts\profile_switch.cmd -Mode train` 之外的方式确认：**只启用新模组**（旧 `TerrariaRLBridge` 停用），避免两个桥同时监听端口
- [ ] 新建分支：`git checkout -b sim`（在**新项目**仓库里，不是旧仓库）

### 13.2 需要用户配合的事（只有两件）

> 游戏只在旧机器上装（与项目在 C: 还是 F: 无关）；下面两件事都在那台机器上操作。

1. **Phase 0 采集**：开一次游戏（大师世界，模组已装好），用 r10 模型/随机策略各打几局，触发录制
2. **Phase 4 验收**：开游戏跑真机评测（`scripts\check_game.cmd` → `evaluate.py`），提供 30 局结果

### 13.3 每阶段结束要留下的产物

| Phase | 产物 |
|---|---|
| 0 | `data/recordings/*.jsonl`、`data/recordings/meta.json`、录制命令说明 |
| 1 | `sim/params.py`、`sim/trace_replay.py`、`sim/report.py`、`docs/sim_calibration.md`（误差表） |
| 2 | `sim/vec_env.py`、`sim/bench.py`、吞吐报告 |
| 3 | `checkpoints/sim/*.zip`、训练曲线、消融结果 |
| 4 | 真机 60 局评测结果（双口径）、迁移迭代记录 |
| 5 | 更新的 journal / report / Release |

### 13.4 验收记录表（每个 Phase 填一次）

```
Phase: __   日期: __
门禁: __
实测: __
结论: 通过 / 不通过（→ 处置：__）
产物路径: __
```

---

## 14. 参考资料

- [Eye of Cthulhu RL Agent（同款先例：反编译→向量化模拟器→回真机）](https://github.com/rehan-remade/universal-modder/blob/6a8865ae171b406f50892c7f46fc5f45655269eb/knowledge/games/terraria/eye-of-cthulhu-rl-agent.md)
- [TerraBlind（tModLoader 上的 Terraria AI Agent 框架，LLM+决策模型）](https://github.com/Reisenbug/TerraBlind)
- [EldenGym（游戏状态 + gRPC 的 Gymnasium 环境）](https://pypi.org/project/eldengym/0.4.1/)
- [RL_ELDENG（Elden Ring PPO + 键鼠注入）](https://github.com/Ye-2077/RL_ELDENG)
- [TrackmaniaRL（真实游戏 RL 的工程化参考）](https://pypi.org/project/TrackmaniaRL/1.3.0/)
- [Slay the Spire CommunicationMod 相关论文（mod 协议 + 状态模拟）](https://project-archive.inf.ed.ac.uk/ug4/20233951/ug4_proj.pdf)
- [PufferLib（高吞吐 env-RL 封装）](https://pufferai.github.io/)
- [MineRL / VPT（行为克隆与大规模游戏 RL 的参照）](https://github.com/Infatoshi/vpt)

---

**文档维护**：本文件是模拟器阶段的唯一入口；每完成一个 Phase 更新 §13.4 的验收记录，并同步 `docs/TRAINING_JOURNAL.md`。

---

## 15. 附录：两项目路径速查

| 用途 | 旧项目（只读） | 新项目（F 盘） |
|---|---|---|
| 根目录 | `C:\Users\Lenovo\Documents\deepseek-harness\default-workspace\terraria-rl` | `F:\dshworkspace\terraria-sim\` |
| 观测/协议/奖励（复制源） | `python\terraria_rl\{obs,protocol,env}.py` | `python\terraria_rl\`（副本）+ `sim\rewards.py` |
| 模组 | `ModSrc\TerrariaRLBridge\` | `mod\`（改命名空间，加 `record`） |
| 最佳真机模型（参考基线） | `checkpoints\r10\ppo_skeletron_final.zip` | 复制到 `checkpoints\ref\` 用于对照 |
| 训练日志/报告 | `docs\TRAINING_JOURNAL.md`、`docs\training_report.html` | 只读参考 |
| 模拟器代码 | — | `sim\` |
| 录制数据 | — | `data\recordings\` |
| 模拟器训练产物 | — | `checkpoints\sim\` |
| 来源登记 | — | `PROVENANCE.md` |

**判断规则**：任何写操作只允许发生在 `F:\dshworkspace\terraria-sim\` 下；对 `C:\...\terraria-rl` 只有读权限（本项目范围内）。
