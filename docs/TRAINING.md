# 训练细节：动作 / 观测 / 奖励 / 调参

这份文档说明"智能体到底在学什么"，以及学不动时该拧哪个旋钮。
协议本身见 [PROTOCOL.md](PROTOCOL.md)，游戏端操作见 [SETUP.md](SETUP.md)。

---

## 1. 动作空间

`MultiDiscrete([3, 2])`，每 **2 个游戏 tick（= 30 Hz）**决策一次（`--decision-ticks 2`；早期版本用 3 tick / 20 Hz）：

| 维度 | 取值 | 含义 |
|---|---|---|
| `a[0]` | 0 / 1 / 2 | 向左走 / 不动 / 向右走 |
| `a[1]` | 0 / 1 | 不跳 / **本决策内按一次跳跃键** |

- 跳跃是"按一次"，不是"按住"。连续两个决策都给 1，就是连续两次按键
  （所以连续 1 会连跳）。
- 二段跳由模组实现：空中再按一次跳（且不是刚起跳）就获得一次额外跳跃。
- **瞄准和开火不是动作**：模组每 10 tick（~6 发/秒）自动锁定"先手后头"并射出火箭。
  这样动作空间只有 6 种组合，PPO 很容易探索。

想改成"策略自己瞄准"，需要把鼠标/朝向加进协议——那会让动作空间爆炸，
不是第一版该做的事。

---

## 2. 观测向量（108 维；r5 起）

| 索引 | 维度 | 含义 |
|---|---|---|
| 0-5 | 6 | 玩家 vx/vy、hp 比例、是否着地、剩余跳跃数、离地高度 |
| 6 | 1 | 玩家相对竞技场中心的水平偏移（防止一直往一边跑出界） |
| 7 | 1 | Boss 是否存活 |
| 8-13 | 6 | 头：相对位置、相对速度、hp 比例、是否存活 |
| 14-19 | 6 | 左手：同上 |
| 20-25 | 6 | 右手：同上 |
| 26-27 | 2 | 上一决策打掉的血 / 挨的血（比例） |
| 28-107 | 80 | 最近 16 个敌方弹幕，每个 **5 维**：存在标志、相对 x/y、**相对 vx/vy** |

坐标都是**相对玩家的**（`dx / 600`），速度相对玩家并 `/20`，血量是比例，
最后整体 clip 到 ±10。这样策略学到的"往哪躲"和屏幕分辨率、具体位置无关。

目标物（头/手）都给了**相对速度**——这是闪避最需要的量：它告诉你
"这个威胁正以多快冲向我"。

---

## 3. 奖励

单步奖励（`env._compute_reward`）：

```
r = + w_dealt * (dmg_dealt / boss_max_hp_at_reset)
    - w_taken * (dmg_taken / player_max_hp)
    + alive_bonus                     # 每步存活
    - time_penalty                    # 默认 0
    + hand_kill_bonus * 本次打掉的手数  # 中间目标
    + win_bonus                       # 回合胜利
    - death_penalty                   # 回合死亡
```

默认：`w_dealt=25.0, w_taken=2.0, alive_bonus=0.001, time_penalty=0, hand_kill_bonus=2.0, win_bonus=30, death_penalty=5`。

设计意图：

- **打掉血是主要正信号**，完整击杀总计约 **+25**；
- **挨打是主要负信号**，满血 400 挨到死约 -2，外加死亡 -5；
- **存活本身必须给正奖励**：早期用 `time_penalty=0.002` 惩罚时间，结果 PPO 学会了“尽快送死”（44 个回合存活恒定 459 步、回报越训越低）。改成 `alive_bonus` 后存活曲线才开始上升（TRAINING_JOURNAL §3.3）；
- **打掉手 +2** 提供阶段目标：双手打掉后头部才开始放弹幕；
- 胜利 +30 是最大的单次信号。

调参经验：

| 现象 | 调整 |
|---|---|
| 只挨打不输出 | 加大 `--w-dealt`（或减小 `--w-taken`） |
| 一直后退拖时间 | 加大 `--time-penalty`，或减小 `--gamma` |
| 学会了送死（早死少挨打） | `--time-penalty` 归零、给 `--alive-bonus` 正值（本项目的真实教训） |
| 完全不敢靠近 | 减小 `--w-taken`，先让它学会输出 |
| 能活但打不死 | 提高输出（本项目把每箭伤害 34→68）或延长 `--time-limit-ticks` |

---

## 4. 回合与超时

- 一次 reset = 一个回合：玩家满血、Boss 满血、竞技场重置、时间强制夜晚。
- 终止：Boss 头被打死（`win`）或玩家死亡（`death`）。
- 截断：达到 `--time-limit-ticks`（模组侧，默认 7200 **决策**；换算秒数 = `time_limit_ticks × decision_ticks / 60`）或
  `--max-episode-steps`（Python 侧，默认 6000 步）。实际训练用 `--max-episode-steps 9000 --time-limit-ticks 9000`（300 秒）。
- 命中判定、防御、暴击都走游戏原生逻辑，奖励来自真实掉血，不靠识别。

> `max-episode-steps` 必须 ≥ `time-limit-ticks`（两者都以决策步计），否则永远打不完就截断。

---

## 5. 课程学习（推荐）

骷髅王**大师模式总血量 15,198**（头 11,220 + 双手各 1,989；普通模式 5,600），一开始几乎不可能赢，奖励信号很稀疏。两种课程：

```powershell
# 1) 时间线性：hp_scale 0.4 -> 1.0（占前 80% 训练）
.\scripts\train.cmd -Steps 100000 -Curriculum

# 2) 胜率自适应（实测更稳）：滚动 40 局胜率 >=50% 就 +0.05 血量，<=15% 就 -0.05
python -m terraria_rl.train_ppo --steps 200000 --adaptive-hp --adaptive-hp-start 0.5
```

经验（TRAINING_JOURNAL §3.9）：时间课程容易“跑在策略能力前面”——r8 把血量推到 1.0 时胜率早已归零；自适应课程会把难度停在能力边界附近，反而更快看到胜局。

另外，**先把胜局打出来**很关键：固定低血量（如 0.30）先练到能赢、让胜利奖励被收集，再逐步加难度，比一上来就满难度有效得多（r7）。

## 6. PPO 超参数（已调过的默认值）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--n-steps` | 1024 | 每次 rollout 1024 步 ≈ 51 秒游戏时间 |
| `--batch-size` | 256 | |
| `--n-epochs` | 10 | |
| `--learning-rate` | 3e-4 | |
| `--gamma` | 0.99 | 30Hz 下 100 步 ≈ 3.3 秒视野 |
| `--gae-lambda` | 0.95 | |
| `--ent-coef` | 0.008 | 探索；学不动时可加到 0.02 |
| `--max-episode-steps` | 6000 | 实测用 9000（300 秒） |
| `--device` | cpu | 108 维 MLP，CPU 比 GPU 快 |

网络是 `[128, 128]` 的 MLP（`stable-baselines3` 默认）。

---

## 7. 断点续训 / 评测

```powershell
.\scripts\train.cmd -Steps 200000 -Resume checkpoints\ppo_final.zip -Curriculum
.\scripts\eval.cmd -Model checkpoints\r10\ppo_skeletron_final.zip -Episodes 20
# 采样口径（训练时的策略行为）：直接调用时加 --no-deterministic
#                                    以及 --max-episode-steps 9000 --time-limit-ticks 9000
```

`evaluate.py` 报告：胜率、平均回报、平均回合长度、平均伤害、拆手数。

> ⚠️ **评测 horizon 必须显式设置**：`evaluate.py` 的**函数默认** `max_episode_steps=1000`（≈33.3s），而 r10 的胜局要 **1,076–1,324 步（35.9–44.1s）**。用默认值评测会在击杀前截断，**胜率恒为 0**。命令行/脚本评测请带 `--max-episode-steps 9000 --time-limit-ticks 9000`（与训练一致）。

> **评测必须区分两种口径**：默认 `--deterministic`（argmax）与 `--no-deterministic`（采样）。本项目实测差距极大：r10 的确定性策略 12 局 0 胜、平均 15.2 秒；采样 12 局 0 胜，但平均打到 59% 血量、最好一局 96%。报告胜率时一定写明口径与局数（至少 30 局才有统计意义）。

---

## 8. 离线模拟器（`--mock`）

`mock_game.py` 是一个纯 Python 的简化版骷髅王战斗（重力、二段跳、Boss 冲撞、
接触伤害、弹幕），完整实现同一套协议。用途：

1. **验证整条管线**（不需要游戏）：`.\scripts\train.cmd -Mock -Steps 60000`；
2. 调奖励函数/网络结构时快速迭代（模拟器 1000+ 步/秒，比真游戏快 ~50 倍）；
3. CI 里跑回归测试。

注意：模拟器里的"好策略"不一定能直接迁移到真游戏（物理/AI 是简化复刻），
它只用来验证学习算法和管线，不是最终成绩。

---

## 9. 可视化 / 进度与 ETA

训练器每轮 rollout 会写 `checkpoints/progress.json`（步数/总数/百分比/fps/ETA/近期统计），
每完成一个回合往 `checkpoints/episodes.csv` 追加一行。

```powershell
.\scripts\dashboard.cmd        # http://127.0.0.1:8787 ，自动开浏览器
```

看板内容：

| 区域 | 含义 |
|---|---|
| 进度条 | 已完成步数 / 总步数 (%) |
| 已用 / 预计剩余 | 本次训练墙钟时间与 ETA |
| 近期胜率、近期回报 | 最近 100 回合的滚动统计 |
| Boss 血量系数 / 伤害系数 | 课程学习当前把 Boss 血量、玩家受伤缩放到多少 |
| 图 1 | 每回合回报（绿胜 / 红死 / 黄超时）+ 20 回合均值线 |
| 图 2 | 每回合长度 |
| 图 3 | 近期胜率（20 回合滑动，独立 Y 轴 0-100%） |

**什么时候结束**：进度到 100% 即结束（终端打印 `[result] finished`，看板显示
“已完成 ✔”）；中途 `Ctrl+C` 会保留最近 checkpoint。ETA 按最近平均速度外推，
CPU 被别的程序（比如同时玩游戏）抢占时 fps 会掉、ETA 会变长。

---

## 10. 并行多开（2-3 个游戏实例）

真实游戏每实例约 30 步/秒，多开是唯一的实时吞吐提升手段。本项目已实现并实测：
**3 实例 ≈ 88-90 步/秒（约 3 倍）**，20 万步从 111 分钟降到 38 分钟。

### 10.1 准备（所有游戏窗口先关掉）

```powershell
cd scripts
.\setup_parallel.cmd -Count 3        # 复制 RLTraining -> RLTraining2 / RLTraining3
```

每个实例必须加载**不同的世界文件**，否则两个实例会互相覆盖存档。

### 10.2 启动

| 实例 | 启动方式 | 加载世界 | 端口 |
|---|---|---|---|
| 1 | 照旧 Steam 启动 tModLoader | `RLTraining` | 17555 |
| 2 | `.\launch_instance.cmd -Port 17556` | `RLTraining2` | 17556 |
| 3 | `.\launch_instance.cmd -Port 17557` | `RLTraining3` | 17557 |

模组从 `TERRARIA_RL_PORT` 环境变量或 `-rlbridge-port N` 参数读取端口。

### 10.3 训练

```powershell
cd ..\python
python -m terraria_rl.train_ppo --steps 200000 --envs 3 --ports 17555,17556,17557 `
  --decision-ticks 2 --hp-scale 1.0 --dmg-scale 1.0 `
  --max-episode-steps 9000 --time-limit-ticks 9000 `
  --alive-bonus 0.001 --w-dealt 25 --hand-kill-bonus 2 --win-bonus 30 `
  --resume ..\checkpoints\r10\ppo_skeletron_final.zip --out ..\checkpoints\r11
```

或脚本形式：`.\scripts\train.cmd -Steps 200000 -Envs 3 -Ports 17555,17556,17557 -Resume ...`

### 10.4 资源与注意事项

- 每个实例约 **1.0-1.5 GB** 内存、1 个 CPU 核；本机 16 GB 内存建议 **最多 3 开**。
- 训练器用 `SubprocVecEnv`，每个环境是独立进程，各自连接一个端口。
- 某个实例断开不会拖垮训练：该环境会走重连/截断逻辑，其余环境继续采样。
- 训练期间窗口可以切到后台（模组反射强制 `Game.IsActive`）。