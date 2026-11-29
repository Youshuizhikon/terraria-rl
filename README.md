# Terraria RL Bridge — 用强化学习打泰拉瑞亚 Boss

在 **Terraria（tModLoader 1.4.4.9）** 里训练一个 PPO 智能体打 **骷髅王（大师难度 Master）**。

> 现状（2026-11-28）：已训练出在**大师模式满难度**（15,198 血）下打出真实胜局的策略（训练内 16.2%、击杀 38–45 秒），但还不稳定。完整过程、数据与结论见 **[docs/TRAINING_JOURNAL.md](docs/TRAINING_JOURNAL.md)** 与 **[可视化总报告](docs/training_report.html)**。

核心思路：**不要用屏幕像素做强化学习**。写一个 tModLoader 模组把游戏内部状态
（玩家/ Boss/ 弹幕的坐标和血量）通过本地 TCP 暴露给 Python，动作也由模组直接
施加到玩家身上。这样：

- 状态是干净的低维向量（**108 维**：玩家/Boss/弹幕的相对位置与速度），不是 2560×1600 的图片；
- 一次决策 2 个游戏 tick（**30 Hz**），延迟 ~1ms；
- 单步环境极快，笔记本 CPU 就能训练（不需要 GPU）。

```
┌───────────────────┐   TCP 127.0.0.1:17555   ┌──────────────────────┐
│ tModLoader 客户端  │  ◄── newline JSON ──►   │ Python (SB3 PPO)     │
│ TerrariaRLBridge  │                         │ Gymnasium env        │
│ - 读状态 / 写动作  │                         │ - 观测/奖励/回合管理   │
│ - 平坦竞技场       │                         │ - TensorBoard 曲线    │
│ - 自动瞄准开火     │                         │ - checkpoint         │
│ - 自动重置 Boss    │                         │                      │
└───────────────────┘                         └──────────────────────┘
```

## 设计取舍（都是刻意的）

| 决定 | 理由 |
|---|---|
| **固定装备 + 平坦竞技场 + 自动重开** | RL 需要稳定的环境。奖励/观测不随装备变化，模型只学"走位和输出" |
| **瞄准和开火不是动作，由模组代做** | 泰拉瑞亚的鼠标瞄准是个独立的控制问题。策略只输出 `[移动-1/0/1, 跳跃]`，动作空间从千维降到 6 个组合 |
| **只用状态、不用像素** | 样本效率高几十倍。像素方案（CNN + 键鼠注入）在单机笔记本上通常以周计 |
| **模组自己实现二段跳/移速加成** | 1.4.4.9 没有独立的饰品数组，且不能让你角色身上的装备干扰训练环境 |
| **模组侧强制夜晚** | 骷髅王只在夜晚存在，否则长回合会被天亮打断 |

## 目录结构

```
terraria-rl/
├── ModSrc/TerrariaRLBridge/     # tModLoader 模组（C#, .NET 8）
│   ├── Bridge/                  # 状态机 / 竞技场 / 装备 / 战斗 / 物理
│   ├── Common/                  # TCP 服务端、JSON、日志
│   └── build.txt
├── python/
│   ├── terraria_rl/
│   │   ├── protocol.py          # 协议编解码
│   │   ├── obs.py               # 状态 → 108 维观测向量
│   │   ├── env.py               # Gymnasium 环境 + 奖励
│   │   ├── mock_game.py         # 离线模拟器（不需要游戏就能验证整条管线）
│   │   ├── train_ppo.py         # PPO 训练
│   │   ├── evaluate.py          # 评测
│   │   └── check_game.py        # 连真游戏的自检
│   └── tests/                   # pytest
├── scripts/                     # 一键脚本（构建/切 profile/训练/评测/自检）
├── docs/
│   ├── PROTOCOL.md              # 模组 ↔ Python 的通信协议（唯一契约）
│   ├── SETUP.md                 # 游戏端详细操作手册（照着做）
│   ├── TRAINING.md              # 动作/观测/奖励/课程/并行训练细节
│   ├── TRAINING_JOURNAL.md      # 全部轮次的过程、踩坑与结论（推荐先读）
│   ├── RESULTS.md               # 环境探测 / 构建 / 测试等验证记录
│   ├── training_report.html     # 一张图看全部训练数据（内联 SVG，离线可看）
│   └── SIMULATOR_PLAN.md        # 模拟器阶段交接文档（新项目在 `F:\dshworkspace\terraria-sim` 独立执行，本仓库只读参考）
└── checkpoints/                 # 模型、TensorBoard、回合 CSV
```

## 结果与报告

| 材料 | 位置 | 内容 |
|---|---|---|
| 可视化总报告 | [docs/training_report.html](docs/training_report.html) | 14 轮总表 + 6 张图（胜率/存活/吞吐/累计胜率/评测/血量段） |
| 同内容长图 | [docs/training_report.png](docs/training_report.png) | 适合直接贴到聊天/文档 |
| 训练日志（权威） | [docs/TRAINING_JOURNAL.md](docs/TRAINING_JOURNAL.md) | 每轮配置与数据、12 个踩坑与修复、结论与下一步 |
| 最佳模型 | `checkpoints/r10/ppo_skeletron_final.zip` | 大师满难度有真实胜局（训练内 16.2%）；`scripts\demo.cmd` 可直接看它打 |
| 原始回合数据 | `checkpoints/<轮次>/episodes.csv` | 每回合 return / length / result / hp_scale |

重生成报告：`python tools/make_report.py`（只读 `checkpoints/`，无第三方依赖）。

## 快速开始

> 所有脚本都带 `.cmd` 包装器（`.\scripts\train.cmd` 等），
> 不受 PowerShell 执行策略限制 —— 直接双击或在任意终端里运行即可。
> 想直接跑 `.ps1` 的话用：`powershell -ExecutionPolicy Bypass -File .\scripts\train.ps1`。

### 1) 不需要游戏：验证整条管线 + 看学习曲线

```powershell
.\scripts\setup_dotnet.cmd          # 只在第一次需要（装用户目录 .NET 8 SDK）
.\scripts\build_mod.cmd             # 编译模组
.\scripts\train.cmd -Mock -Steps 60000
```

`-Mock` 使用内置的简化 2D 模拟器，完全离线。你应该看到每轮 rollout 的
`return` 均值上升。TensorBoard：

```powershell
python -m tensorboard --logdir checkpoints
```

### 2) 接入真游戏

详细步骤见 **[docs/SETUP.md](docs/SETUP.md)**，核心是这五步：

```powershell
.\scripts\profile_switch.cmd -Mode train   # 只启用本模组（你的灾厄 profile 会被备份）
#  → 启动 tModLoader，新建角色 + 新建小世界，进入世界
.\scripts\env_check.cmd                    # 应该全绿（端口 17555 在监听）
.\scripts\check_game.cmd                   # 自检：确认 Boss 生成了、观测正常
.\scripts\train.cmd -Steps 100000 -Curriculum
```

训练结束后恢复正常存档：

```powershell
.\scripts\profile_switch.cmd -Mode restore
```

> ⚠️ **切到 training profile 后，绝对不要打开你已有的灾厄存档。**
> 灾厄的方块在模组禁用时会被当成未知方块，一旦保存就永久损坏。
> 脚本会备份原始 `enabled.json`，但存档损坏是救不回来的。
> 训练请用一个**全新的小世界**。

## 看训练进度（可视化 + 什么时候结束）

**终端**每轮 rollout 打印一行，自带百分比和预计剩余时间：

```
[ppo]    9216/100000 (  9.2%) ep_rew_mean=   -2.83 ep_len_mean=  898.0 hp_scale= 0.46 fps=      19 episodes=9 eta=1h19m
```

**浏览器看板**（实时曲线 + 进度条 + ETA）：

```powershell
.\scripts\dashboard.cmd                          # 默认看 checkpoints，自动打开浏览器
.\scripts\dashboard.cmd -Out ..\checkpoints\r10              # 看某次训练
```

打开 `http://127.0.0.1:8787`，能看到：

- 进度条 + 百分比 + 已用/剩余时间（ETA）
- 每回合回报散点（绿=胜、红=死亡、黄=超时）+ 20 回合均值线
- 每回合长度（独立一张图）
- 近期胜率（20 回合滑动，独立一张图）
- Boss 血量系数 + 受伤系数（课程学习进度）

数据来自 `checkpoints/progress.json`（每轮 rollout 写一次）和 `checkpoints/episodes.csv`。
另外 TensorBoard 也照旧可用：`python -m tensorboard --logdir checkpoints`。

训练结束会打印 `[result] finished: ...`，看板状态变成 **已完成 ✔**。

## 训练效果预期（说实话）

本机已经跑过的验证结果（构建、51 项单元测试、模拟器 60k 步训练曲线、协议两端联调）
都记录在 **[docs/RESULTS.md](docs/RESULTS.md)**。

- 真实游戏里决策频率 30 Hz，即 **~30 步/秒**；10 万步 ≈ **56 分钟**；3 开并行 ≈ **90 步/秒**（20 万步 ≈ 38 分钟）。
- 前 3~8 万步通常能看到“存活变久 / 打掉的血变多”的明显曲线；
- 本机实际结果（详见 TRAINING_JOURNAL §2/§8）：**大师满难度已有真实胜局** —— r10 训练内 29/179 = 16.2%，击杀 38–45 秒；独立采样评测平均打掉 59% 血量、最好一局 96%；
- 想显著提升稳定性，两条路：
  1. **继续训练**（3 开并行约 90 步/秒，20 万步 ≈ 38 分钟）；
  2. **模拟器预训练**：把骷髅王战移植成向量化 Python 环境（可快 30–50 倍），练出躲避后再搬回游戏。

**关于课程学习**：`-Curriculum` 会线性把 `hp_scale` 从 0.4 升到 1.0；`--adaptive-hp` 则按滚动胜率自动升降（胜率 ≥50% 加难度、≤15% 降难度），实测更适合本任务 —— 它会停在能力边界附近反复巩固，而不是把难度推飞（见 TRAINING_JOURNAL §3.9）。

## 常用命令

| 命令 | 作用 |
|---|---|
| `.\scripts\env_check.cmd` | 检查 dotnet/python/模组/游戏/端口，附模组日志尾部 |
| `.\scripts\build_mod.cmd` | 重新编译并安装模组（不改动 enabled.json） |
| `.\scripts\profile_switch.cmd -Mode status` | 当前是训练 profile 还是正常 profile |
| `.\scripts\check_game.cmd` | 连真机跑一条脚本化回合，打印状态 |
| `.\scripts\train.cmd -Steps N -Curriculum` | 训练 |
| `.\.scripts\eval.cmd -Model checkpoints\r10\ppo_skeletron_final.zip -Episodes 10` | 评测（确定性 / 采样两种口径，见 TRAINING.md §7） |
| `.\scripts\setup_parallel.cmd -Count 3` | 复制训练世界，准备 3 开并行（需先关掉所有游戏窗口） |
| `.\scripts\launch_instance.cmd -Port 17556` | 启动额外的游戏实例（端口 17556，用于并行训练） |
| `.\scripts\demo.cmd -Episodes 5` | 用最佳模型在游戏里打几局（采样模式，能看它真打） |
| `cd python; python -m pytest -q` | Python 侧单元测试 |

## 模组日志

```
%USERPROFILE%\Documents\My Games\Terraria\tModLoader\Logs\TerrariaRLBridge.log
```

每次连接、reset、Boss 生成（含 `lifeMax`，用于确认 `hp_scale` 生效）、
回合结束都会记一行。出问题先看它。

## 已知限制

- **仅单人模式**（`Main.netMode == 0`）；多人模式会拒绝 reset。
- 训练时游戏窗口需要保持运行，但**可以切到别的窗口**（模组每帧反射强制 `Game.IsActive`，见 TRAINING_JOURNAL §3.1）。
- tModLoader 每次重建模组会往 `enabled.json` 追加本模组，`build_mod.cmd` 会自动还原。
- 目前只支持骷髅王；换 Boss 需要改模组里的 `NPCID`（见 `RlSession.SpawnBoss`）。
