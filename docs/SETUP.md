# 游戏端操作手册（需要你亲自做的部分）

> 训练器（Python）可以全自动跑，但**游戏必须由你启动和操作**：
> 选角色、进世界这些步骤没法无人值守完成。
> 本手册按顺序照做即可，中间任何一步失败都能在最后「排错」里找到对应项。

---

## 0. 一次性准备

已经确认你这台电脑上有：

- `D:\Steam\steamapps\common\Terraria`（原版 1.4.6.1）
- `D:\Steam\steamapps\common\tModLoader`（tModLoader 1.4.4.9，.NET 8）
- Python 3.12（Anaconda）+ PyTorch（CPU）
- 已装好用户目录 .NET 8 SDK（`%LOCALAPPDATA%\Microsoft\dotnet`）

编译模组并确认 Python 依赖：

```powershell
cd C:\Users\Lenovo\Documents\deepseek-harness\default-workspace\terraria-rl
.\scripts\build_mod.cmd
python -m pip install -r python\requirements.txt
```

---

## 1. 切换到「训练 profile」⚠️

```powershell
.\scripts\profile_switch.cmd -Mode train
```

它会：

1. 把当前的 `enabled.json`（39 个模组，含 Calamity / Infernum）**完整备份**到
   `scripts/profile/enabled.original.json`；
2. 把 `enabled.json` 改成**只启用 `TerrariaRLBridge`**。

> ### ⚠️ 最重要的安全警告
> Calamity / Infernum / CalamityHunt 等模组会重写骷髅王的 AI，所以训练环境必须干净。
> 但**禁用模组后打开旧的灾厄存档并保存，会把灾厄方块永久抹掉**。
> 训练期间**只开新建的世界**，绝对不要点开你存档列表里那 4 个灾厄存档。
> 结束后用第 8 步还原 profile 就能正常玩了。

**切换后必须完全退出并重新启动 tModLoader**（`enabled.json` 只在启动时读一次）。

---

## 2. 启动 tModLoader 并建角色/世界

1. Steam → 库 → 右键 **tModLoader** → 开始游戏。
   （不要手动双击 exe，Steam 会做正版校验）
2. 主菜单 → **单人游戏** → **新角色**：
   - 名字随意（建议 `RLBot`）
   - 难度选 **经典（Classic）**，软核（Softcore）
   - 外观随便
   - 不要带任何已有装备
3. **新世界**：
   - 大小 **小（Small）**，难度 **普通（Classic / 非专家）**
   - 名字建议 `RLTraining`
   - 种子随意（留空随机）
   - 邪恶生物群落选腐化或猩红都行
4. 进入世界，**站在出生点别动**。

此时模组是**休眠状态**（还没人连它），世界不会发生任何变化，不会刷 Boss。
你可以放心看一圈。

---

## 3. 确认桥接端口已监听

回到 PowerShell：

```powershell
.\scripts\env_check.cmd
```

期望最后是 `ALL CHECKS PASSED`，并且其中两行关键项：

```
[ OK ] clean training profile          1 mods enabled
[ OK ] bridge port 17555               listening (world is loaded)
```

如果端口没监听：

- 确认世界已经**真正进入**（不是卡在加载画面）；
- 看 `%USERPROFILE%\Documents\My Games\Terraria\tModLoader\Logs\TerrariaRLBridge.log`
  是否有 `listening on 127.0.0.1:17555`；
- 确认启动时模组真的被加载了（主菜单 → 模组管理 里能看到 `Terraria RL Bridge`）。

---

## 4. 自检：让模组真的打一场（脚本化，不训练）

```powershell
.\scripts\check_game.cmd
```

它会连接模组，做 1 个回合、200 步随机动作，并打印：

- 观测向量每一维的原始字段（玩家/Boss/手/弹幕）；
- Boss 的 `maxhp`（用于确认 `hp_scale` 生效）；
- 回合结果（默认用 `hp_scale=0.2` 让它很快结束）。

你要重点确认：

| 检查项 | 期望 |
|---|---|
| `SkeletronHead spawned` | 日志里有这行 |
| `boss.hands` | **两只手都 `alive=true`** |
| 玩家被传送 | 角色出现在一块巨型平坦泥地上 |
| `player.onGround` | 站着时为 `true` |
| 动作有反应 | 角色会左右走、会跳（随机动作时能看到） |

如果手没生成（`hands` 全是 `alive=false`），把
`TerrariaRLBridge.log` 贴给我，我在模组里手动补生成手。

---

## 5. 开始训练

```powershell
.\scripts\train.cmd -Steps 100000 -Curriculum
```

- `-Curriculum`：Boss 血量从 40% 起步逐步升到 100%，早期更容易赢、奖励信号更强。
- 训练期间：
  - **游戏窗口保持前台/可见，不要最小化**（Windows 可能给后台窗口降帧；
    虽然物理是固定 60Hz，但降帧会拖慢采样速度）；
  - 不要按键盘/鼠标点游戏（移动和跳跃已被模组接管，按了也会被覆盖）；
  - 角色死亡会自动复活并重开，不用管；
  - 关掉游戏音乐/音效可省一点 CPU。
- 中断：`Ctrl+C`。会保存最近一次 checkpoint。

### 看训练进度

- **终端**每轮 rollout 打印一行，含百分比和 ETA：
  `[ppo] 9216/100000 (9.2%) ep_rew_mean=... fps=19 episodes=9 eta=1h19m`
- **浏览器看板**（推荐，实时曲线 + 进度条 + 剩余时间）：
  ```powershell
  .\scripts\dashboard.cmd
  ```
  打开 `http://127.0.0.1:8787`。曲线：每回合回报（绿胜/红死/黄超时）、回合长度、
  20 回合胜率、Boss 血量系数（课程进度）。数据 1 秒刷新一次。
- TensorBoard：`python -m tensorboard --logdir checkpoints`
- 回合级明细 CSV：`checkpoints/episodes.csv`；进度快照：`checkpoints/progress.json`

---

## 6. 评测

```powershell
.\scripts\eval.cmd -Model checkpoints\ppo_final.zip -Episodes 20
```

输出胜率 / 平均回报 / 平均回合长度。

---

## 7. 继续训练（断点续训）

```powershell
.\scripts\train.cmd -Steps 200000 -Resume checkpoints\ppo_final.zip -Curriculum
```

---

## 8. 结束训练，恢复正常存档

```powershell
.\scripts\profile_switch.cmd -Mode restore
```

然后**重启 tModLoader**，你的 39 个模组和灾厄存档就回到原样了。

---

## 排错

| 现象 | 原因 / 解决 |
|---|---|
| `bridge port 17555` 没监听 | 世界没进；或模组没加载（回主菜单看模组列表）；或上一次训练把游戏卡住了 |
| 连上了但 `reset` 后玩家不动 | 游戏窗口被最小化/失去焦点；或 `check_game` 里动作列全是 0（策略没输出） |
| 角色瞬间死亡/回合立即结束 | 竞技场没建好或玩家被卡在方块里。看日志 `arena built`；重新进世界再 reset |
| 骷髅王一直不出现 | 看日志是否有 `SkeletronHead spawned`；`NPC.SpawnOnPlayer` 失败会在日志里写 `boss spawn failed` |
| 手（hands）不出现 | 见第 4 步；把日志给我 |
| 训练速度只有几 steps/s | 游戏窗口被降帧 / CPU 被别的程序抢；关掉其他程序，窗口保持前台 |
| 回合总是 `timeout` 且 Boss 不掉血 | 自动开火没命中。看日志是否有 `boss part spawned` 与弹幕；也可能是 `--hp-scale` 太高 |
| 主菜单模组列表里没有 `Terraria RL Bridge` | 没编译成功，或 `.tmod` 没进 Mods 目录。重新 `.\scripts\build_mod.cmd` |
| tModLoader 报模组编译错误 | 用 `.\scripts\build_mod.cmd` 看完整报错；需要 .NET 8 SDK（`.\scripts\setup_dotnet.cmd`） |

### 日志位置

```
%USERPROFILE%\Documents\My Games\Terraria\tModLoader\Logs\TerrariaRLBridge.log
```

每行时间戳 + 级别：连接、hello、respawn、Boss 生成（带 `lifeMax`）、
回合结束（带 result 和 tick 数）都在里面。
