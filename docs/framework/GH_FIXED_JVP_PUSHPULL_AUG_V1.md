# Fixed-JVP＋Push-Pull＋Aug：固定初始干净 JVP 的 G/H 消融

基于固定标准版 **GH-PushPull-Augmentation-v1**（Commit `052d2472cf921a01e7a8b59be22800415d9f4128`）建立单一变量消融实验，分支 `codex/gh-fixed-jvp-pushpull-aug-v1`。

## 控制变量与数学

- **唯一改动**：每轮 `H` 对 Train 文本改写得到 `y_adv` 后，**不调用 `SlotReader` 重定位，也不重算每属性 `TextTransport` JVP / 中心差分**；直接保留初始干净条件缓存的 `attribute_jvps`、`v_local`、`selected_instance_ids`、`S_raw`、`score_weights` 与 `K`。
- **仍更新全局文本特征 `z_t`**：非 `NOOP` 样本仅做 1 次无梯度 `IRRA.encode_text(y_adv)` 更新 `z_t`，确保 `G` 的全局 `Push-Pull KL`（`pull_weight=1.0`, `push_weight=1.0`, `temperature=0.07`）仍以 `H` 当前对抗文本分布为锚点；属性 `Local/Retain` 始终由最开始的干净属性 `JVP` 引导。
- **硬门禁**：运行与独立 CPU 审计强制 `max_JVPs = 0`、`max_reader_forwards = 0`，逐轮校验 `counts["JVP"] == 0`、`counts["reader"] == 0`，并对最新一轮磁盘保留的 `condition.pt` 与初始干净缓存逐张量做 `torch.equal` 校验。
- **其余设定全同标准版**：`seed=42` 从零初始化 `G/H`、空双 `Adam`、无学习率调度器、60 轮、固定 2048 Train 顺序、三视图增强、完整 2048 三视图 `Bank`、Natural-K 每词最多 1 字符、6 个预设 Joint Test 节点（10/20/30/40/50/60，CUHK-PEDES 3074 Gallery / 6156 Query × IRRA）。

## 路径、配置与检查命令

- 工作树：`/home/lzf/ldx/projects/idea-test-tbps-gh-fixed-jvp-pushpull-aug-v1-20261203`
- 配置：`configs/framework/gh_fixed_jvp_pushpull_aug_v1.server.json`
- 基线绑定：`configs/framework/gh_fixed_jvp_pushpull_aug_v1.baseline.json`
- 输出根：`/home/lzf/ldx/outputs/tbps-framework-gh-fixed-jvp-pushpull-aug-v1-20261203`
- 控制根：`/home/lzf/ldx/tmp/gh_fixed_jvp_pushpull_aug_v1_20261203`
- 对比报告：`comparison/through_10/REPORT.md` 至 `comparison/through_60/REPORT.md`（`delta = FixedJVP − Standard`）

```bash
cat /home/lzf/ldx/tmp/gh_fixed_jvp_pushpull_aug_v1_20261203/status.json
tail -n 20 /home/lzf/ldx/tmp/gh_fixed_jvp_pushpull_aug_v1_20261203/01_smoke.log
cat /home/lzf/ldx/tmp/gh_fixed_jvp_pushpull_aug_v1_20261203/results_so_far.json
```
