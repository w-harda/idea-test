# GH-PushPull-Smooth-Aug-v1：固定三视图 KL Push-Pull 底座＋图像端平滑去龟甲纹变体

**固定对比基准仍为三视图 `GH-PushPull-Augmentation-v1`**（`052d2472cf921a01e7a8b59be22800415d9f4128`，R10 Joint `R@1 = 14.68% / mAP = 11.68%`）。本变体直接从该标准基准分出独立工作树，**完全保留三视图 KL 散度 Push-Pull 排序目标、`H` SCST 策略及每轮 `8,068` 次 G 更新步数**（规避全余弦历史 Push-Pull 的 3.5 轮周期 `NOOP` 震荡塌缩），只针对图像生成器进行平滑去龟甲纹与去圆点斑块改进。

## 图像端平滑改进（`SmoothImageGeneratorV2` ＋ 归一化 L2 梯度能）

针对此前“标准版龟甲纹网格”以及“上一版 L1-TV ＋ 1/4 特征饱和引发的绿色背景＋圆点斑块”现象，设计如下正交可控开关（`smooth_control`）：

1. **移除空间去均值与零填充振铃（`reflection_padding=true`, `norm_mode="channel_rms"`, `antialias_downsample=true`）**：
   - 将全网默认 zero-padding 替换为 `ReflectionPad2d`；
   - 将 13 层强制单图空间去均值的 `InstanceNorm2d` 替换为联合 `(C, H, W)` 均方根归一化 `ChannelSpatialRMSNorm2d`；
   - 下采样采用 `stride=1` 卷积 ＋ 二项式 `[1,2,1]⊗[1,2,1]/16` 低通抗混叠下采样 `BlurDownsample2d`；
   - 默认关闭特征路径谱范数限制（`spectral_norm=false`），保留前 10 轮充足梯度幅值并控制显存峰值。
2. **输出端 `tanh` 后置固定高斯低通滤波（`output_blur_kernel=7`, `output_blur_sigma=1.5`）**：
   - 在 `tanh` 压缩后、`* (8/255)` 之前对 3 通道扰动施加可导、固定归一化的二维可分离高斯模糊 `GaussianOutputBlur2d`（反射填充，权重非负且和为 `1`，严格保持凸性 `|delta| <= 8/255` 且不发生 `state_dict` 漂移），从源头消除高频锯齿与 `tanh` 饱和边界。
3. **归一化 L2 梯度能正则（`grad_l2_weight=0.02`）**：
   - 用归一化残差 $r = (\text{adv} - \text{orig}) / (8/255)$ 的二阶光滑能量 $0.5 \cdot (\|\nabla_x r\|_2^2 + \|\nabla_y r\|_2^2)$ 替代分片常值倾向的 L1-TV，避免阶梯化圆点斑块，同时在独立 CPU 审计中用 NumPy FP64 `recompute_grad_l2_cpu` 交叉重算核验。
4. **保持标准 KL Push-Pull ＋ 足额更新**：
   - 保留 `views=3`（原 1 + 局部 1 + 全局 1）、`ProfileKL(T=0.07)`、属性 `Local/Retain` + 联合重启、`8,068` 步 G 更新及原生 `H` SCST。

## CPU 验证与来源冻结

- `pytest -q tests/framework/test_gh_pushpull_smooth_aug_v1.py`：**6 项纯 CPU 用例全部通过**（`1.85s`，`CUDA` 零初始化），覆盖预算/确定性/反射平滑/去 `InstanceNorm`/后置高斯模糊降梯度能、FP64 `grad_l2` 对齐、3 视图 `K+1` KL 训练与篡改拒绝审计、账本 `G_rollout`/`bank_view_inputs` 挂载与 `prune_owned` 保护。
- 已冻结配置 `configs/framework/gh_pushpull_smooth_aug_v1.server.json`（SHA-256：`4e0f28045745e2d16b216758e7ef7fbe3b7a9670a92ae239ff6df2279ab5e081`），并通过 `preflight --scope smoke` 与 `preflight --scope train`（`GH_PUSHPULL_SMOOTH_AUG_CPU_PREFLIGHT_PASS`）。

## 路径、启动回执与检查命令

- 分支：`codex/gh-pushpull-smooth-aug-v1-20261130`
- 执行代码 Commit：`89b78692790064e6d955558f2c8d8d7c2858031b`
- 工作树：`/home/lzf/ldx/projects/idea-test-tbps-gh-pushpull-smooth-aug-v1-20261130`
- 输出目录：`/home/lzf/ldx/outputs/tbps-framework-gh-pushpull-smooth-aug-v1-20261130`
- 控制目录：`/home/lzf/ldx/tmp/gh_pushpull_smooth_aug_v1_20261130`
- Supervisor PID/PGID/SID：`599137`（`PPID=1`，无 TTY）
- 启动核验：`00_cpu_preflight` 通过，已进入 `01_smoke`（子进程 `PID 600131`，GPU 显存 `1,228 MiB`，RTX 4090 空闲 `3,213 MiB`，外部 `VLLM::EngineCore` `19,628 MiB` 与暂停任务 `2326796`/`3698519` 均未触碰）。
- 执行路线：`00_cpu_preflight -> 01_smoke -> 02_smoke_audit -> 03_joint_smoke -> 04_joint_smoke_audit -> 05_train_to_10 -> 06_audit_train_10 -> 07_test_10 -> 08_audit_test_10`（保留完整 60 轮边界便于 R10 验收后继续）。

```bash
/home/lzf/ldx/envs/tbps-image/bin/python -B /home/lzf/ldx/projects/idea-test-tbps-gh-pushpull-smooth-aug-v1-20261130/operations/gh_pushpull_smooth_aug_v1_status.py
```
