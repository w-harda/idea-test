# HSync固定版本：新服务器迁移手册

本包固定当前CUHK-PEDES×IRRA方法。代码已冻结，旧服务器实验持续运行，本次没有连接新服务器、迁移数据到外部地址或启动额外训练。目标机尚须实际验收。

## 1．迁移什么

| 资料 | 必要内容 | 旧机位置／说明 |
|---|---|---|
| 项目与冻结科学代码 | Git bundle、原科学Commit、60轮新入口、校验工具 | `/home/lzf/ldx/releases/gh-hsync-aug-v1/hsync-code.bundle` |
| 历史运行源码依赖 | 本地prototype、ontology/aliases、原IRRA代码及配置 | `runtime-code.tar.gz`；完整rsync清单亦包含这些文件 |
| CUHK-PEDES | `reid_raw.json`与完整`imgs/` | `/home/lzf/TBPS/Datasets/CUHK-PEDES/` |
| IRRA权重 | CUHK-PEDES官方受害者`best.pth` | `/home/lzf/Attack/IRRA/logs/CUHK-PEDES/best.pth` |
| CLIP bootstrap和BPE | ViT-B-16.pt、官方Byte-BPE词表 | `/home/lzf/ldx/cache/clip/ViT-B-16.pt`及IRRA data目录 |
| 属性模块资料 | reader_final.pt、split.json、semantic_bases.json、固定ontology | 逐文件路径与SHA在材料清单 |
| 固定G监督缓存 | conditions_full的manifest/protocol/completed及2176份Tensor/metadata | `.../attribute_image_generator_v2_20261014/outputs/conditions_full/` |
| H资格与干净图库 | qualification，以及原gallery_train数据和完整回执 | `.../attribute_text_policy_h_v1_20261015/outputs/formal_v1/` |
| 来源证明／标准对比 | 原配置、标准版六节点及Fixed-JVP R10已审计摘要等 | 包中只搬运行实际需要的来源文件，不搬全部历史实验 |
| 运行环境 | 32个Conda显式包、76个实际Python包版本 | `migration/hsync_v1/conda-explicit-linux-64.txt`、`requirements.actual.txt` |

官方原始标注实测：40206图；Train34054图/68126描述，官方val3078图/6158描述，Test3074图/6156描述。**G/H实际训练只用固定2048条Train**，另有128条内部validation缓存；不能把它们改成官方val或重划分。正式Test保留全部3074 Gallery、6156 Query。

该清单的核心资料总计 **4.036 GiB，56794个文件**（不含Conda/PyTorch环境、Git bundle及新实验输出）：

| 类型 | 文件数 | 大小 |
|---|---:|---:|
| code_config | 846 | 6.29 MiB |
| weights_tensors | 1047 | 2269.58 MiB |
| dataset | 40210 | 308.41 MiB |
| metadata_provenance | 2138 | 490.30 MiB |
| fixed_attribute_cache | 4355 | 1033.15 MiB |
| clean_train_gallery | 8194 | 17.59 MiB |
| text_qualification | 4 | 8.00 MiB |

完整清单在旧机 `/home/lzf/ldx/releases/gh-hsync-aug-v1/materials/ASSET_MANIFEST.json`，传输列表为同目录 `rsync-files.txt`，每文件记录大小和SHA256。清单覆盖原CPU预检的实际读取，以及训练目录身份与2048×512干净图库特征的CPU读取；没有初始化CUDA或执行优化器。当前HSync动态训练输出未混入静态资料包。

当前只包含IRRA训练所需资料。以后做RaSa/APTM目标评测，需额外迁移各模型原生代码、配置和权重；它们不属于此固定包的默认模型。

## 2．连接新服务器

以租用平台提供的SSH命令、账号、IP和端口为准。在Windows本机先测试：

```powershell
ssh -p NEW_PORT NEW_USER@NEW_HOST
```

可以在Windows的`~/.ssh/config`新增别名`tbps-new`。本机私钥留在本机，不复制到新服务器。尚未提供新机地址时，不尝试连接未知主机。

资料内部包含冻结的`/home/lzf/...`路径。**本次采用保留相同Linux内部路径的迁移方案，不批量替换JSON内路径，也不关闭SHA检查。**新机账号可以是root或其他用户，但运行环境必须能读取这些路径；没有该目录权限时，应先设置有权限的容器/目录挂载，再验收。不能仅把项目解压到`/root/project`就直接运行。

## 3．先搬代码，再搬资料

新机创建专属目录：

```bash
mkdir -p /home/lzf/ldx/projects /home/lzf/ldx/releases/gh-hsync-aug-v1 /home/lzf/ldx/tmp
```

先从旧机拷贝`hsync-code.bundle`到新机同名release目录。以下旧机命令里的变量由实际SSH信息替换：

```bash
NEW_HOST=替换为新机IP
NEW_PORT=替换为SSH端口
NEW_USER=替换为账号
PACK=/home/lzf/ldx/releases/gh-hsync-aug-v1
scp -P "$NEW_PORT" "$PACK/hsync-code.bundle" "$NEW_USER@$NEW_HOST:/home/lzf/ldx/releases/gh-hsync-aug-v1/"
```

**新机先建立Git工作树**，这样后续rsync补资料时不会与非空工作树目录冲突：

```bash
git clone --branch codex/gh-hsync-fixed-release-v1 /home/lzf/ldx/releases/gh-hsync-aug-v1/hsync-code.bundle /home/lzf/ldx/projects/idea-test-tbps-gh-hsync-release-v1
git -C /home/lzf/ldx/projects/idea-test-tbps-gh-hsync-release-v1 worktree add --detach /home/lzf/ldx/projects/idea-test-tbps-gh-fixed-jvp-hsync-aug-v1-20261204 12cc96cd39676e13807dc8564d48fff06cf095fa
git -C /home/lzf/ldx/projects/idea-test-tbps-gh-hsync-release-v1 worktree add --detach /home/lzf/ldx/projects/idea-test-tbps-gh-hsync-resume60-20261205 6c2e6e5
```

再在旧机按清单传输静态资产（不删除目标文件，不拷贝系统驱动）：

```bash
rsync -aL --info=progress2 --files-from="$PACK/materials/rsync-files.txt" -e "ssh -p $NEW_PORT" / "$NEW_USER@$NEW_HOST:/"
rsync -a -e "ssh -p $NEW_PORT" "$PACK/materials" "$PACK/RUNTIME_READS.json" "$NEW_USER@$NEW_HOST:/home/lzf/ldx/releases/gh-hsync-aug-v1/"
```

这些目标路径应是新机本项目专属目录；目标账号需有写入权限。不要添加`--delete`，也不要把整个旧`outputs/`或个人主目录直接同步过去。`runtime-code.tar.gz`是额外的代码/配置依赖备份，完整rsync完成后无需重复解压。

## 4．重建运行环境

当前实际环境：Linux x86_64，Python3.10.21、PyTorch2.5.1+cu124、torchvision0.20.1+cu124、numpy1.26.4、Pillow11.3.0、timm0.9.8、transformers4.44.2、kornia0.7.3。旧机环境是Conda，不是普通venv。

新机使用平台提供的可用Conda，在固定prefix建立环境：

```bash
RELEASE=/home/lzf/ldx/projects/idea-test-tbps-gh-hsync-release-v1
conda create -y -p /home/lzf/ldx/envs/tbps-image --file "$RELEASE/migration/hsync_v1/conda-explicit-linux-64.txt"
/home/lzf/ldx/envs/tbps-image/bin/python -m pip install -r "$RELEASE/migration/hsync_v1/requirements.actual.txt"
```

显式Conda清单限定同平台，不能在Windows或其他架构直接使用。[Conda官方说明](https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-environments.html)。PyTorch2.5.1的CUDA12.4轮子来源已核对[官方历史版本安装页](https://pytorch.org/get-started/previous-versions/)。导出的是旧机实际版本，不把未在新机安装过的清单标成目标机验收PASS。

不要复制旧服务器的NVIDIA内核模块、系统libcuda/NVML或驱动包。新机先使用平台匹配的驱动；核验`nvidia-smi`与真实PyTorch CUDA计算。旧机的NVML兼容入口只处理观测异常，并不修复驱动，也不豁免CUDA计算失败。

报表专用的旧`apattack`环境不是核心训练依赖，不必整体搬迁。训练和六组指标不依赖其Matplotlib；若之后需要曲线，可在单独报表环境读取已审计结果绘图。

## 5．新机验收

```bash
nvidia-smi
/home/lzf/ldx/envs/tbps-image/bin/python -c "import torch; x=torch.arange(8,device='cuda',dtype=torch.float32); y=(x*x).sum(); torch.cuda.synchronize(); print(torch.__version__,torch.cuda.get_device_name(0),float(y)); assert float(y)==140"
/home/lzf/ldx/envs/tbps-image/bin/python -B "$RELEASE/operations/hsync_migration.py" verify --manifest /home/lzf/ldx/releases/gh-hsync-aug-v1/materials/ASSET_MANIFEST.json
/home/lzf/ldx/envs/tbps-image/bin/python -B "$RELEASE/operations/gh_hsync_nvml_entry.py" --config /home/lzf/ldx/projects/idea-test-tbps-gh-fixed-jvp-hsync-aug-v1-20261204/configs/framework/gh_fixed_jvp_hsync_aug_v1_attempt2.server.json --action preflight --scope train
/home/lzf/ldx/envs/tbps-image/bin/python -B "$RELEASE/tests/framework/test_hsync_migration.py"
```

程序保留原资源门禁：**MemAvailable至少16GiB、数据复制完成后空闲磁盘至少100GiB、空闲inode至少300000**。这些不是GPU最低空闲显存门槛；GPU按实际加载结果判断，OOM保留日志停止、不自动重试。

新机CPU预检通过后，统一入口首先运行真实Smoke、独立CPU审计、Joint Smoke及其独立审计，全部PASS后才进入正式训练。不能用Smoke分数替代Full，也不能因更换GPU就直接宣称逐bit复现了旧轨迹。

## 6．从零完整运行60轮

先看只读计划（不会初始化模型或CUDA）：

```bash
/home/lzf/ldx/envs/tbps-image/bin/python -B "$RELEASE/operations/hsync_pipeline.py" plan
```

确认目标机输出路径未被其他Attempt占用后，由用户明确执行：

```bash
nohup setsid /home/lzf/ldx/envs/tbps-image/bin/python -u -B "$RELEASE/operations/hsync_pipeline.py" run --mode fresh --control /home/lzf/ldx/tmp/hsync_release_v1_newserver --allow-gpu > /home/lzf/ldx/tmp/hsync_release_v1_newserver.launch.log 2>&1 < /dev/null &
```

每10轮均执行配对Checkpoint、训练审计、完整3074/6156 Joint和评测审计，再继续下一段训练。每次只使用对应轮次G/H，不混合图片或文本。新入口默认`plan`，缺少`--allow-gpu`不启动训练；已存在输出时fresh明确拒绝，不能删日志伪装新Attempt。

```bash
/home/lzf/ldx/envs/tbps-image/bin/python -B "$RELEASE/operations/hsync_pipeline.py" status --control /home/lzf/ldx/tmp/hsync_release_v1_newserver
```

当前协议为了保留全部绝对路径身份，单个Linux命名空间内使用同一固定输出名；同机第二个独立复现实验需要单独命名空间/容器，或另行生成并审计新协议。不能直接删除前一实验输出来重跑。

## 7．如果要迁移“现有训练进度”

上面的静态包用于新机从零复现，不包含正在变化的HSync训练输出。若要接着旧机某轮继续：

1. 先由用户选择一个完整G/H轮次边界，正常保存并停止，确认`latest.json`对应完整边界、无未提交claim/IO及FAIL；不能把SIGSTOP内存现场当成可跨主机恢复文件。
2. 完整复制该Attempt的训练根（初始化证明、配置引用、全部已封存ledgers、当前完整boundaries/state.pt、最新RewardBank及IO、每10轮G/H导出等）和已经完成的正式Test/审计/对比输出；按原manifest逐文件核验。不能只复制G.pt/H.pt来继续训练。
3. 完整状态中必须保留G/H、双Adam、G/H RNG、训练cursor及来源身份。控制目录日志作为历史证据备份；新机用新的控制目录与执行身份，不复用旧started.json。
4. 在新机用`--mode resume`检查并继续；部分完成的Test或真实FAIL不能自动重试或伪装完成，需保留并单独处理。

如果只做攻击评测，使用选定轮次的配对G.pt/H.pt、对应模型代码/IRRA权重、数据与来源证明即可，不需要Adam/RNG；这与继续训练是不同的迁移范围。

## 参考来源

- 项目仓库：<https://github.com/w-harda/idea-test>。
- IRRA官方代码与数据说明：<https://github.com/anosorae/IRRA>。
- CUHK-PEDES官方资料入口：<https://github.com/ShuangLI59/Person-Search-with-Natural-Language-Description>。

迁移优先复制本项目已经核验的现成权重和缓存，避免因下载到另一份模型或数据预处理版本破坏对比。它们通过私有文件传输，不上传数据集、Checkpoint或缓存到Git。
