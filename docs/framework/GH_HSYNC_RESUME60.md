# HSync Attempt 2：第10轮续跑至60轮

2026-12-05 用户授权继续最新 `GH-FixedJVP-HSync-Aug-v1` 至60轮。仅续跑已通过训练审计和Full Joint独立CPU审计的Attempt 2，不恢复已OOM的Attempt 1，也不恢复原Fixed-JVP暂停实验。

## 冻结科学身份

实际执行源码工作树：`/home/lzf/ldx/projects/idea-test-tbps-gh-fixed-jvp-hsync-aug-v1-20261204`，Commit `12cc96cd39676e13807dc8564d48fff06cf095fa`。原配置 `configs/framework/gh_fixed_jvp_hsync_aug_v1_attempt2.server.json`，SHA256 `658bca44f9a1f10fda5ab0aa28e5b30ba9dc146694c74bc64c205a33b09da6c4`。源码、配置、原模型和来源SHA门禁保持；本分支只提供独立调度和资源观测兼容。

从原第10轮边界恢复G/H、双Adam、RNG和当前RewardBank。同一Attempt继续，无重新初始化，无前10轮重跑。后续20/30/40/50/60轮分别：训练并保存配对权重→独立训练CPU审计→CUHK-PEDES×IRRA完整Joint（3074 Gallery／6156 Query）→独立评测CPU审计→正式对比报告。第10轮正式结果直接复用。原执行源码已有的滚动保留规则继续生效：保留所有轮次账本与每10轮评测权重，滚动更新完整训练恢复边界。

## NVML观测兼容 v1

现场内核NVIDIA模块595.99.02，系统NVML595.112.07；`nvidia-smi`因Driver/library version mismatch退出18。CUDA `cuInit=0`，PyTorch CUDA真实小张量计算PASS（平方和140），GPU为RTX4090。没有更改驱动、系统库、CUDA、Conda、PyTorch或外部任务。

原科学入口中的 `configured_cli.resources` 使用两个强制 `nvidia-smi` 查询，尽管CUDA可用，也会因NVML而在训练前退出。独立入口 `gh_hsync_nvml_entry.py` 仅替换这个资源观测函数；仅exit18且明确包含Driver/library version mismatch时，把GPU观测写成 `NVML_UNAVAILABLE_DRIVER_LIBRARY_MISMATCH`，不伪造GPU利用率、进程列表或显存。其他查询错误仍抛出。CPU/RAM/磁盘/inode公式、门槛和resource_eligible逻辑逐式保持，且不在观测函数中提前初始化CUDA。无固定最低显存门槛。

兼容入口源码SHA绑定于Supervisor started、CUDA_PROBE、保护文件清单及每次资源观测的observer_sha256；冻结配置和来源SHA不变，原训练/评测执行自身的完整校验。GPU观测异常不代表CUDA计算已通过，每次启动另以独立真实CUDA小张量探针核验；真正训练失败仍保存并停止、不自动重试。

## 核验与运行

4项CPU回归PASS：NVML精确异常降级及其他错误拒绝、原资源门禁等价、R20–60恢复计划及退出码、证据变更拒绝。真实R10恢复产物只读预检PASS（权重、恢复边界、匹配审计及来源SHA）。

独立控制目录：`/home/lzf/ldx/tmp/gh_fixed_jvp_hsync_aug_v1_attempt2_resume60_20261205`。

```bash
/home/lzf/ldx/envs/tbps-image/bin/python -B /home/lzf/ldx/projects/idea-test-tbps-gh-hsync-resume60-20261205/operations/gh_hsync_resume60.py --status
```

只确认后台启动，后续由用户检查。最终完成状态以运行回执为准，准备状态不代表60轮完成。

## 实际启动核验

Supervisor PID/PGID/SID `1378496`，PPID1、无TTY；训练子进程 `1378594`。已从原R10状态进入第11轮 `H_ROLLOUT`（2048条），CUDA allocated `1418232320 bytes`；NVML观测明确为UNAVAILABLE，RAM/disk/inodes门禁均PASS，无启动错误。科学源码及配置不变。启动代码Commit `60d0b086bdb5130f934553a3fc352b15d7f5ae48`，后续由用户检查，不持续监控。
