# 环境与验证记录（构建 / 测试 / 模拟器 / 脚本实测）

> 真实游戏的训练结果与结论已迁移到 [TRAINING_JOURNAL.md](TRAINING_JOURNAL.md) 和 [training_report.html](training_report.html)；本文件只保留环境探测、构建、单元测试、模拟器与脚本的验证证据。

所有数字都是在本机（RTX 4060 Laptop 8G / i7-14650HX / 16G，Windows，Python 3.12 Anaconda，CPU 训练）
真实执行得到的。时间：2026-11-28 上午。

## 1. 环境探测（一次性）

| 项 | 结果 |
|---|---|
| tModLoader | **1.4.4.9**（`net8.0`，从 `tModLoader.dll` 反射确认） |
| 原版 Terraria | 1.4.6.1（不参与训练） |
| .NET SDK | 8.0.428（用户目录安装，无需管理员） |
| Python | 3.12.7（Anaconda，CPU 训练） |
| torch | 2.4.1+cpu（76 维 MLP，CPU 比 GPU 快；GPU 用不上） |
| 训练依赖 | gymnasium 1.2.1 / stable-baselines3 2.7.0 / tensorboard 2.16.2（已钉版本） |

> 注意：安装 SB3 时 pip 曾把 torch 升到 2.15 并弄坏 torchvision/torchaudio；
> 已回退并钉在 2.4.1+cpu，`requirements.txt` 里有上限约束。

## 2. 模组构建

```
dotnet build ModSrc/TerrariaRLBridge/TerrariaRLBridge.csproj -c Release
→ 0 警告 0 错误
→ 自动打包并安装到 ...\tModLoader\Mods\TerrariaRLBridge.tmod (28,633 bytes)
```

tModLoader 的构建目标会顺手把模组写进 `enabled.json`；`build_mod.cmd` 会快照并还原，
所以编译不会偷偷改变你的 profile 状态（已实测：构建前后 enabled.json 都是 39 个模组）。

## 3. Python 侧单元测试

```
cd python && python -m pytest -q
→ 51 passed, 2 warnings in 11.40s
```

覆盖：协议编解码/分帧/坏数据、观测向量形状与数值、环境 reset/step/断线重连/超时截断、
一次真实的 3000 步 PPO 冒烟训练。

## 4. 离线模拟器训练（证明「学习曲线能看见」）

`python -m terraria_rl.train_ppo --mock --steps 60000 --out ..\checkpoints`

```
[result] finished: steps=60416 wall_time=117.9s steps_per_sec=512.3
[progress] episodes=167 first20%_mean_return=2.580 last20%_mean_return=15.221 delta=+12.641
[progress] quintile_means(1..5)= [2.58 11.80 14.99 15.10 15.22]
[result] wins=140/167 win_rate=0.838
```

**收益从 2.58 涨到 15.22，胜率 84%** —— 学习曲线明确向上。
20k 步的另一次运行（集成修改后）同样复现：`1.22 → 14.55`。

模拟器吞吐：~520 步/秒（含 PPO 更新），纯环境 ~4000 步/秒。

> 这个模拟器是**简化复刻**，用来验证算法/管线，不代表真游戏成绩。

## 5. 协议两端联调（无游戏，真 socket）

用独立进程的 mock mod（127.0.0.1:17555）+ 真实 env 客户端：

```
reset ep=1 tick=0 obs=(76,) float32
50-step episode chunk ok: last tick=50 result=None connected=True
END-TO-END OK: separate mock process, 2 resets + 100 decision steps
```

以及 `check_game`（自检脚本）对 mock 跑通两条路径：满血局（300 步，全部检查通过）
与 `hp_scale=0.2` 快速胜利局（86 步，`result=win`，exit 0）。

## 6. 脚本实测（用 `.cmd` 包装器，普通 cmd 环境）

| 命令 | 结果 |
|---|---|
| `scripts\profile_switch.cmd status` | 正确报告 NORMAL / 39 mods |
| `scripts\profile_switch.cmd train` | 切到只启用本模组，备份保留 |
| `scripts\env_check.cmd` | 7 项通过（训练 profile 下游戏未启动的 2 项 FAIL 属预期） |
| `scripts\profile_switch.cmd restore` | 完整还原 39 个模组 |
| `scripts\build_mod.cmd` | 构建成功，enabled.json 未被改动 |
| `scripts\train.cmd -Mock -Steps 3000` | 4.7s 完成，产出 checkpoint |

## 7. 尚未验证的部分（需要你在游戏里跑）

- 模组在真实 tModLoader 会话中的加载；
- 骷髅王能否由 `NPC.SpawnOnPlayer` 正常召唤、**两只手是否自动生成**；
- 竞技场推平、玩家传送、控制接管、自动开火在真游戏里的表现；
- 真游戏 20 Hz 采样下的实际训练速度。

这些都需要启动游戏才能测（角色/世界选择无法无人值守完成）。运行
`scripts\check_game.cmd` 会一次性检查以上全部，失败项会明确告诉你哪一环断了。

## 8. 真游戏训练速度预估

- 决策频率 30 Hz（60 tick/s ÷ 2）→ **~30 步/秒/实例**；
- 100,000 步 ≈ **56 分钟**；3 开并行 ≈ 90 步/秒（约 19 分钟）；
- 前 3~8 万步能看到「打掉的血变多 / 存活变久」；
- 实际训练结果（大师满难度胜局）见 TRAINING_JOURNAL。

## 9. 真实游戏训练结果

见 [TRAINING_JOURNAL.md](TRAINING_JOURNAL.md)（每轮配置/数据/踩坑）与
[training_report.html](training_report.html)（全部轮次可视化）。
