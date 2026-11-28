# 上一轮参考全余弦 Push-Pull 与五视图增强

方法名为 `GH-Temporal-Cosine-Aug5-v1`，固定对照仍为三视图标准版 `GH-PushPull-Augmentation-v1`，基线提交为 `052d2472cf921a01e7a8b59be22800415d9f4128`。本变体基于上一轮参考五视图开发提交 `d93ce0e5b9151c6bb60ca9607523e4aac66ad7d2` 新建独立工作树，不改变历史实现、配置和产物。

## 目标与时序

每条数据的五视图顺序是原图、局部1、局部2、全局1、全局2。对相同数据、轮次使用相同增强recipe，分别送入当前G和轮首冻结G。记当前图像和文本为 u_r、v_r，轮首历史参考为 u_prev、v_prev，干净增强图像为 u_clean。

```text
L_G_cos = mean_views[cos(u_r,u_prev) - cos(u_r,v_prev) + cos(u_r,u_clean)]
L_H_cos = cos(v_r,v_prev) + mean_views[-cos(v_r,u_prev) + cos(v_r,u_clean)]
R_H = -L_H_cos + rank_weight * R_rank
R_rank = margin(original_text,current_G_TrainGallery)
         - margin(edited_text,current_G_TrainGallery)
margin = best_same_PID_score - maximum_other_PID_score
```

三个cos项权重和rank_weight默认均为1；没有KL、温度、候选分布softmax或历史常数基线。逐视图算cos再平均，不先平均特征。图库仍用于训练身份绑定和独立排名项，不参与cos计算。rank项使用当前G完整Train图库的原始视图，cos使用五视图。

G/H都使用轮首冻结历史参考。H的Pull不是当前更新后G；当前G图库专供排名奖励和绑定核验。H的同模态参考为轮首H对原文的贪心生成结果，其原始特征在G阶段计算并固定。第一轮参考沿用seed42初始化G0/H0，和干净图像不是同一个概念。

G保持逐属性K次加原图联合1次更新，Local/Retain在原图视图上计算；H保留Byte Transformer属性、位置、替换字符三头及SCST。SCST使用采样与贪心总奖励之差，奖励不向冻结编码器传播梯度。相比d93ce0e，新增显式优化排名项，因为该旧实现只把原R_rank作为诊断记录。这里没有恢复旧R_sim项。

## 预算、来源和保存

图像每个视图相对自己的干净视图严格限制L∞≤8/255；H保持原Natural-K，每个原词最多改一个Unicode字符。所有历史和干净参考detach且不更新。每10轮导出G/H配对权重，仍提供60轮及10/20/30/40/50/60六个Joint Test入口。所有新输出、控制、Checkpoint schema和审计状态独立命名。

新增独立CPU数学审计，FP64重算逐视图cos、G总损失、H总奖励和SCST；从已验证Train身份重建正例mask，结合已封存的当前G图库特征重算排名项。原SHA、完整数据覆盖、状态连续性、Natural-K Unicode重放及预算审计保持；账本继续分片并原子发布。

## 开发与运行

服务器工作树 `/home/lzf/ldx/projects/idea-test-tbps-gh-temporal-cosine-aug5-20261128`，分支 `codex/gh-temporal-cosine-aug5-20261128`。

```bash
cd /home/lzf/ldx/projects/idea-test-tbps-gh-temporal-cosine-aug5-20261128
PYTHONPATH=src /home/lzf/ldx/envs/tbps-image/bin/python -B -m pytest -q tests/framework/test_temporal_cosine_aug5.py tests/framework/test_temporal_cosine_trainers_cpu.py
/home/lzf/ldx/envs/tbps-image/bin/python -B operations/gh_temporal_cosine_aug5.py --config configs/framework/gh_temporal_cosine_aug5.server.json --action preflight --scope train
```

本次仅实现和CPU验证；配置GPU、正式训练、Test授权均为false。没有启动训练、GPU Smoke或评测，未产生攻击指标。初始化和60轮评测协议是候选配置，实际启动须按用户后续指令冻结。

## 最终CPU验收

25项新版CPU测试全部通过，包含三项符号、冻结参考梯度、无候选依赖、逐视图平均、真实G训练函数K=0/1/3/7、H三头SCST及三个头非零梯度、Train排名重算、状态/奖励损坏拒绝、分片账本和滚动恢复。H梯度测试要求三个决策头都有多于一个合法动作；只有唯一合法动作时允许该头零梯度。准备期测试失败日志保留，不改变训练掩码。

旧五视图KL版18项CPU回归通过，旧工作树干净且旧包源码SHA保持。完整2048条Train来源预检通过，实际初始化只在CPU执行，没有加载历史训练权重或启动CUDA。上述验证不代表实际60轮训练或独立训练产物审计已经完成。

CPU证据目录为 `/home/lzf/ldx/tmp/gh_temporal_cosine_aug5_cpu_20261128`，最终测试为 `release_tests_full_support.log`，预检为 `release_preflight.log`，结构化来源记录为 `validation.json`。配置SHA256为 `88d9b68c7e9265141941d134957ab2aa503c34e7102cdcd0ab5676f3e6c8717a`。

实现提交： `eeec9eacf6876a52542f8c4b5193584653420285`；本行由后续文档提交记录。

## 2026-11-28启动授权

用户明确要求暂停Push-only并开启本版。已新增独立Supervisor和只读状态入口，授权从零60轮、每10轮配对权重和六次完整Joint/CPU审计。先暂停旧Supervisor，让旧训练在第10轮提交边界后退出；验证旧边界/配对Checkpoint清单与SHA后自动启动新版Smoke。该交接等待不检查最低空闲显存，不干预Ollama。旧Supervisor维持SIGSTOP，可由用户后续恢复。

新流程为Smoke→CPU审计→Joint Smoke→CPU审计→从零正式训练，各10轮节点审计后正式Joint和独立CPU审计。真实失败保留现场并停止，不自动重试。CPU审计预先导入torchvision纯CPU注册依赖，沿用既有Push-only的兼容处理，神经前向/CUDA/Optimizer护栏不放宽。

```bash
/home/lzf/ldx/envs/tbps-image/bin/python -B /home/lzf/ldx/projects/idea-test-tbps-gh-temporal-cosine-aug5-20261128/operations/gh_temporal_cosine_aug5_status.py
```

控制目录为 `/home/lzf/ldx/tmp/gh_temporal_cosine_aug5_20261128`；初始化、训练和评测均使用本版独立输出，Push-only权重不用于本版初始化。

启动前验收：30项CPU测试及冻结Train来源预检通过。启动配置SHA256为 `16b1aae7186d375a47b5517d9ca92ad2769da1cf183c3c902581d3503ee2eca5`，完整日志见控制目录 `launch_tests.log` 与 `frozen_preflight.log`。

执行源码提交 `f0a7ac2a708a7a6d6872eaac67c25e5062ad6dcf`；独立Supervisor PID/PGID/SID为 `2160820`，后台入口不依赖当前SSH。启动回执为控制目录 `launcher_receipt.json`，实际阶段查看 `status.json`。旧Push-only在第10轮暂停，未宣称新版Smoke、训练或Test完成。
