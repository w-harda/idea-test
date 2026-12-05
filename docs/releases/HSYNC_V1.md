# 固定方法：GH-HSync-Aug-v1.0.0

2026-12-05 用户指定后续固定使用 **Fixed-JVP＋HSync＋Push-pull＋三视图图像增强**。从本版本开展后续开发与实验；原 **GH-PushPull-Augmentation-v1** 仍是固定历史对比基线。

## 身份与入口

- 仓库：<https://github.com/w-harda/idea-test>。
- 固定发布分支：`codex/gh-hsync-fixed-release-v1`，版本标签 `gh-hsync-aug-v1.0.0`。
- 原科学源码：`12cc96cd39676e13807dc8564d48fff06cf095fa`，工作树 `/home/lzf/ldx/projects/idea-test-tbps-gh-fixed-jvp-hsync-aug-v1-20261204`。
- 原配置SHA256：`658bca44f9a1f10fda5ab0aa28e5b30ba9dc146694c74bc64c205a33b09da6c4`。
- 锁文件：[RELEASE_LOCK.json](../../migration/hsync_v1/RELEASE_LOCK.json)。新服务器统一入口：`operations/hsync_pipeline.py`；不再使用只执行10轮的旧Supervisor。
- 旧服务器现有60轮续跑仍由 `gh-hsync-resume60-20261205` 的原控制进程执行，发布整理不更改其依赖。

## 方法固定内容

G为image-only生成器；G/H从零初始化、seed42、双Adam独立。G学习率2e-4，H学习率1e-4，无Scheduler。每轮完整2048条固定Train数据，G更新8068次，H访问2048条、合格2037条更新。训练60轮，在10/20/30/40/50/60轮保存配对G/H权重、独立训练审计及Full Joint评测/审计。

1. 复用初始干净属性的S_raw、Natural-K、属性JVP、v_local，不逐轮重新定位Reader或计算JVP；H改写后只更新全局文本特征z_t。
2. G保留原属性Local/Retain和三视图Push-Pull KL，temperature0.07，Push/Pull权重均1。视图为原图、4×2局部分块增强、全局增强，共3张，不是五视图余弦变体。
3. H保留Byte Transformer的属性、字符位置、替换字符三头及SCST，加入中心化S_raw属性分布KL蒸馏（0.1），以及固定单位干净JVP投影偏移奖励（3.0）。两项作用于训练；测试H仍只读文本与文本规则属性。
4. 图片在RGB[0,1]上累计L∞≤8/255；文本沿用Natural-K，每个原词最多改1个Unicode字符，不是全句只改一个词。
5. 训练用Train反馈；Test只做评测，不选择参数、不返回G/H更新。

## 已核验的比较

CUHK-PEDES×IRRA，第20轮Full Joint，3074 Gallery／6156 Query，全部独立CPU审计PASS，数值为百分比，越低攻击越强。

| 方法 | R@1 | R@5 | R@10 | mAP |
|---|---:|---:|---:|---:|
| 标准Push-pull＋增强 | 11.923 | 21.605 | 27.875 | 9.218 |
| Fixed-JVP | 11.550 | 22.060 | 27.615 | 9.206 |
| 固定HSync版 | 9.308 | 17.576 | 21.979 | 7.204 |

这是版本冻结时的已审计证据，不表示正在进行的60轮实验已经完成。新服务器运行结果应另行记录，不覆盖原数据。

## 文件导航

- `src/tbps/fixed_jvp_hsync_aug/`：HSync训练、奖励、存储、审计与评测。
- `src/tbps/fixed_jvp_aug/`：固定初始JVP、只更新对抗z_t。
- `src/tbps/augmented_attraction/`：三视图增强与KL Push-Pull。
- `operations/hsync_pipeline.py`：新服务器从零60轮／完整边界恢复的调度入口。
- `operations/gh_hsync_nvml_entry.py`：已明确记录来源的NVML观测兼容；只处理exit18且文本匹配Driver/library version mismatch，CUDA计算和RAM/磁盘/inode门禁不放宽。
- `operations/hsync_migration.py`：资料清点及逐文件大小/SHA验证，不启动训练。
- `migration/hsync_v1/`：方法锁、实际环境版本清单和资产规模摘要。
- [新服务器迁移手册](HSYNC_V1_MIGRATION.md)：连接、拷贝、环境、校验、启动与恢复。

没有重写稳定算法；发布代码通过独立操作入口调用原科学树，以保留原配置和全部SHA校验。历史绝对路径仍是兼容协议的一部分，迁移按手册保持布局。
