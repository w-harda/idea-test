# GH-Temporal-Cosine-Smooth-Aug5-v1：平滑生成器与一阶 TV 约束全余弦五视图变体

**固定对比基准仍为三视图 `GH-PushPull-Augmentation-v1`**（`052d2472cf921a01e7a8b59be22800415d9f4128`）。本变体作为候选改进分支，在 `GH-Temporal-Cosine-Aug5-v1`（`dacef441500b692afb6522b3409a70983b66f99d`）基础上独立开发，不修改历史源码、配置与产物。

## 改进动机与设计

针对标准生成器在 `8/255` 约束下产生的“龟甲纹”（中频零交叉等高线切片）现象，在保留五视图（原图 1 + 局部 2 + 全局 2）、冻结上一轮 G/H 直接余弦 Push-Pull、H 三头 SCST + 当前 Train 图库排名奖励、`K+1` 属性/联合串行机制与严格 `L∞ ≤ 8/255` 预算的前提下，从三个正交维度改进（均带独立开关）：

1. **架构去龟甲纹（`reflection_padding=true`, `spectral_norm=true`, `norm_mode="channel_rms"`, `antialias_downsample=true`）**：
   - 将全网默认 zero-padding 改为 `ReflectionPad`（消除边界阶跃振铃）；
   - 将 13 层强制单图空间去均值的 `InstanceNorm2d` 替换为联合 `(C, H, W)` 均方根归一化 `ChannelSpatialRMSNorm2d`（不减空间均值 $\mu_{H,W}$，不再强迫纯色衣物与背景发生正负五五开零交叉分裂）；
   - 为特征路径卷积引入无前向 hook 与无状态漂移的纯函数谱范数上限 `SpectralCappedConv2d`（12 步幂迭代约束 $\|W\|_2 \le 1$，从算子 Lipschitz 上界压制中频空间斜率）；
   - 下采样改用 `stride=1` 卷积 + `[1,2,1]⊗[1,2,1]/16` 二项式低通抗混叠下采样 `BlurDownsample2d`。
2. **一阶平滑正则（`tv_weight=0.05`, `tv_eps=0.001`）**：
   - 在归一化扰动残差 $r = (\text{adv} - \text{orig}) / (8/255)$ 上加入可微 Charbonnier 一阶全变分 `tv_terms`，并在每步 observer 中以独立 NumPy FP64 `recompute_tv_cpu` 交叉审计。
3. **样本内梯度累积（`accumulate_sample_steps=true`）**：
   - 保留单样本 `K+1` 次串行属性前向与原图联合重启前向（每次传递前仍然 `detach` 控制显存），但将梯度按 `1/(K+1)` 累积并在联合步后执行 1 次 `G_Adam.step()`，将每轮 G 更新步数从 `8068` 稳定为 `2048`，抑制单样本高频符号震荡。

## 独立双摘要审计与 10 轮快速验证流程

- 原生在 `rounds.py` 账本中同时封存 `H_legacy_before`/`H_legacy_after` 与 `tree_sha`，由 `audit.py` 与 `audit_math.py` 在独立 CPU 进程完成双链核验、五视图余弦与一阶 TV FP64 重算及最新五视图库审计（已预先导入 `torchvision.transforms.functional`）。
- 本轮按 10 轮快速验证路线执行（保留完整 `rounds=60` 可恢复边界，可在 R10 验收后继续跑满 60 轮）：
  1. `00_cpu_preflight` → `01_smoke` → `02_smoke_audit` → `03_joint_smoke` → `04_joint_smoke_audit`
  2. `05_train_to_10`（`--stop-after-round 10`，于第 10 轮完整边界退出）→ `06_audit_train_10`
  3. `07_preview_10`（原生 `384×128` 样图对比：`Clean` / `Standard_R10` / `Smooth_Cosine_R10` + `Delta × 8` + `TV`/`corr` 指标）
  4. `08_test_10`（CUHK-PEDES × IRRA 3074 Gallery / 6156 Query 完整 Joint Test）→ `09_audit_test_10`

## CPU 验证与来源冻结（Attempt 2 / v2）

- 修复 `src/tbps/temporal_cosine_smooth/store.py` 在 `FreshJournal.commit` 分片落盘前未补挂 `G_rollout` 与 `bank_view_inputs` 的遗漏，以及 `prune_owned` 根目录前缀判定。
- 已执行 `tests/framework/test_temporal_cosine_smooth_aug5.py` 与 `tests/framework/test_temporal_cosine_aug5.py` 共 **33 项纯 CPU 用例全部通过**（`CUDA` 零初始化，`2.59s`）。
- 已重新冻结配置 `configs/framework/gh_temporal_cosine_smooth_aug5.server.json`（SHA-256: `b5fd9a607053367cb862bedd49b63baaea4b1df24532f2c56d11b714a5ccaf07`），并通过 `preflight --scope smoke` 与 `preflight --scope train`（`GH_TEMPORAL_COSINE_SMOOTH_AUG_CPU_PREFLIGHT_PASS`）。

## 路径与检查命令（Attempt 2 / v2）

- 工作树：`/home/lzf/ldx/projects/idea-test-tbps-gh-temporal-cosine-smooth-aug5-20261129`
- 新版输出目录：`/home/lzf/ldx/outputs/tbps-framework-gh-temporal-cosine-smooth-aug5-v2-20261129`
- 新版控制目录：`/home/lzf/ldx/tmp/gh_temporal_cosine_smooth_aug5_v2_20261129`

```bash
/home/lzf/ldx/envs/tbps-image/bin/python -B /home/lzf/ldx/projects/idea-test-tbps-gh-temporal-cosine-smooth-aug5-20261129/operations/gh_temporal_cosine_smooth_aug5_status.py
```

## 启动与失败留档回执

### Attempt 2（v2 当前运行）

- 执行代码 Commit：`6b9745b26aa60e0c5bedcd1933f3fe1e78047369`
- 冻结配置 SHA-256：`b5fd9a607053367cb862bedd49b63baaea4b1df24532f2c56d11b714a5ccaf07`
- Supervisor PID/PGID/SID：`1053356`（控制目录 `/home/lzf/ldx/tmp/gh_temporal_cosine_smooth_aug5_v2_20261129`）
- 启动核验：`00_cpu_preflight` 通过，已进入 `01_smoke`（子进程 `PID 1053651`，GPU 显存 `1,286 MiB`，外部 `ollama` `20,176 MiB` 未触碰）。

### Attempt 1（历史失败留档，原样保留）

- 执行 Commit `2f8adfa911836d6d6c3211291a042bbd046c5151`，Supervisor PID `2832518`。已完成旧版全余弦恢复流水线安全交接（原版完整停在 Round 2 `stopped_2`，Supervisor `2326796` 保持 `SIGSTOP`），且 `01_smoke` GPU 通过（`1005.86s`，峰值 `3,498 MiB`）；随后在 `02_smoke_audit` 因 `store.py` 漏挂 `G_rollout` 触发 `KeyError` 安全停止。产物 `/home/lzf/ldx/outputs/tbps-framework-gh-temporal-cosine-smooth-aug5-20261129` 与控制目录 `/home/lzf/ldx/tmp/gh_temporal_cosine_smooth_aug5_20261129` 均原样保留。
