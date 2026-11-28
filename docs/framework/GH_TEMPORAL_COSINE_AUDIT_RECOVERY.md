# 全余弦五视图版双摘要审计修复与恢复

固定基准仍为三视图GH-PushPull-Augmentation-v1。本变体的原Smoke完成27次G和7次H更新，CPU审计在H policy continuity处失败。

## 原因与修复

原审计把轮次tree_sha与H原生state_sha直接比较。两种算法对同一权重得到不同SHA。首尾真实权重分别匹配两套摘要，7步H内部链连续，不能据原报错认定训练状态损坏。

新工具保持tree轮次链及legacy逐步链分别连续，从SHA验证后的初始权重、最新完整边界和全部保留的H Checkpoint独立计算两种摘要，绑定首尾及各预设节点。不直接比较不同算法的SHA，不删除连续性检查、不改数值阈值。每轮数学审计仍覆盖五视图cos、Local/Retain总损失、Train PID排名、SCST和预算。

新工具只在独立CPU进程中替换冻结审计器的数值审计回调；该回调版本和源码SHA明确写入新PASS回执及Artifact Manifest来源。原完整source/protocol/Manifest/SHA检查保持。原src、配置、账本、权重及FAIL文件不改，原Smoke不重跑。新工具的来源清单位于configs/framework/gh_temporal_cosine_recovery.server.json。

## 恢复流程

先同步完成原Smoke的独立CPU审计。通过后以新的控制目录和进程身份，从Joint Smoke开始，随后从零训练60轮、每10轮导出G/H并执行正式Joint及CPU审计。训练及生成使用原冻结CLI/配置，训练审计使用独立v2工具，不是第二次Smoke训练Attempt。真实失败保留停止，不自动重试。Push-only继续暂停。

原实验树：`/home/lzf/ldx/projects/idea-test-tbps-gh-temporal-cosine-aug5-20261128`。

恢复工具树：`/home/lzf/ldx/projects/idea-test-tbps-gh-temporal-cosine-audit-recovery-20261128`。

新控制目录：`/home/lzf/ldx/tmp/gh_temporal_cosine_recovery_20261128`。

```bash
/home/lzf/ldx/envs/tbps-image/bin/python -B /home/lzf/ldx/projects/idea-test-tbps-gh-temporal-cosine-audit-recovery-20261128/operations/gh_temporal_cosine_recovery.py status
```

当前为实现/CPU验证阶段，真实恢复结果以新审计回执和控制目录为准。
