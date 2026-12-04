# Fixed-JVP＋H-Sync（S_raw 蒸馏 ＋ 固定 JVP 属性奖励）10 轮实验

基于 **GH-FixedJVP-PushPull-Aug-v1**（Commit `187a2ae46bdf7edc65b7e3b72e0540c59bab0047`，第 10 轮 `R@1 = 14.1975`、`mAP = 11.5808`）与固定标准版 **GH-PushPull-Augmentation-v1**（Commit `052d2472cf921a01e7a8b59be22800415d9f4128`，第 10 轮 `R@1 = 14.6849`、`mAP = 11.6794`），分支 `codex/gh-fixed-jvp-hsync-aug-v1`，先运行 10 轮验证。

## 核心改动（G 沿用 Fixed-JVP，H 新增双同步信号）

- **G 侧不变**：严格保留 `Fixed-JVP`（不调用 `SlotReader`，不重算属性 JVP，`max_JVPs = 0, max_reader_forwards = 0`；非 `NOOP` 仅重编码 `z_t` 做三视图 Push-Pull + 初始干净 JVP `Local/Retain`）。
- **H 方案 1（`S_raw` 重要性 KL 蒸馏）**：
  - 训练期把 `G` 侧已有的 `ranked_attributes` 按 `Anchor` 1-to-1 映射到 `H` 的全部 $M$ 个属性上，按 $\gamma=3$ 幂次归一化＋`label_smoothing=0.05` 构造成本征教师分布 $p_G$；
  - 将 `H.attribute_head` 输出的 $M$ 个属性 logits 减去自身均值中心化（防止把属性 logits 压死或挤偏 `STOP` 相对分数），经 `softplus` + `softmax(3 log s)` 得 $p_H$，向 $H$ 总损失加 `distill_weight = 0.1` 的 $\operatorname{KL}(p_G \,\|\, p_H)$。
- **H 方案 2A（零额外 IRRA 前向的固定干净 JVP 属性破坏奖励）**：
  - 复用 `evaluate_many` 已编码的 $[z(y_{\text{clean}}), z(y_{\text{adv}})]$，投影到初始干净单位 JVP $\hat{v}_k$ 上计算偏移幅度：
    $$R_{\text{attr}}(y) = \sum_{k=1}^{K_G} \alpha_k \big|(z(y) - z(y_{\text{clean}}))^\top \hat{v}_k\big|$$
  - 与原三视图 Push-Pull KL 奖励按标定权重相加：$R_{\text{total}} = R_{\text{pushpull}} + 3.0 \cdot R_{\text{attr}}$（`3.0` 由 `Fixed-JVP` 第 10 轮真实账本实测标准差比值标定），经原 SCST 采样−贪心更新 $H$。
- **测试零泄露**：测试期 `H` 仅接收纯文本与规则前端 `AttributeSpan`，走确定性贪心推理，绝不使用 `S_raw` 或 $v_k$。

## 路径与检查命令

- 工作树：`/home/lzf/ldx/projects/idea-test-tbps-gh-fixed-jvp-hsync-aug-v1-20261204`
- 配置：`configs/framework/gh_fixed_jvp_hsync_aug_v1.server.json`
- 基线绑定：`configs/framework/gh_fixed_jvp_hsync_aug_v1.baseline.json`
- 输出根：`/home/lzf/ldx/outputs/tbps-framework-gh-fixed-jvp-hsync-aug-v1-20261204`
- 控制根：`/home/lzf/ldx/tmp/gh_fixed_jvp_hsync_aug_v1_r10_20261204`
- 对比报告：`comparison/through_10/REPORT.md`（三方对比：标准版 vs Fixed-JVP vs Fixed-JVP+H-Sync）

```bash
cat /home/lzf/ldx/tmp/gh_fixed_jvp_hsync_aug_v1_r10_20261204/status.json
tail -n 20 /home/lzf/ldx/tmp/gh_fixed_jvp_hsync_aug_v1_r10_20261204/01_smoke.log
cat /home/lzf/ldx/outputs/tbps-framework-gh-fixed-jvp-hsync-aug-v1-20261204/comparison/through_10/REPORT.md
```
