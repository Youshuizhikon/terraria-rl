# profile 目录说明

| 文件 | 是否提交 | 说明 |
|---|---|---|
| `enabled.rl-train.json` | ✅ 提交 | 训练用的最小 mod 列表（只启用 `TerrariaRLBridge`） |
| `enabled.original.json` | ❌ 不提交（`.gitignore`） | 本机 tModLoader 的完整 mod 列表备份；`profile_switch.cmd -Mode train` 第一次运行时会自动写入 |

`enabled.original.json` 是**你机器上的个人状态**，每个使用者都不一样，所以不进仓库。
新克隆的仓库直接跑 `scripts\profile_switch.cmd -Mode train` 即可自动生成。
