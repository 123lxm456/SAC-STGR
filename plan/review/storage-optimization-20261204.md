# 2026-12-04 存储审计与优化

## 定位结果

对象：`plan/p5/runs/m1-s0-300ep-20261203T090407826661977`，M1/S0 × 11/23/37，6 次训练及 6 次测试。本报告 MB/GB 采用十进制。

| 数据 | 优化前 | 结论 |
| --- | ---: | --- |
| 3 份 M1 风险样本 | 原始 90.99 GB；gzip 7.279 GB | 主因。每个风险样本保留 10×98 状态历史、动作和掩码；相邻窗口重叠，JSON 数字文本冗长。gzip 仅有 32 KiB 字典，跨车辆、跨窗口重复捕获有限。原逻辑还逐条 flush。不得通过删样本、降低精度或记录频率解决。 |
| 12 份奖励日志 | 818.64 MB | 每决策记录，总体未压缩；6 份训练日志占绝大部分。 |
| 3 份风险事件 | 219.10 MB gzip | 每步实际执行动作、车辆和事件，必须保留。 |
| 6 份训练更新日志 | 129.82 MB | 保留原样，支持在线读取、完整损失分析及 TensorBoard 镜像。 |
| 1806 份物理日志 | 94.84 MB gzip | 已压缩，保留原字节，避免破坏结果中的物理存储哈希。 |
| 21 个权重文件 | 10.44 MB | 当前工作器只有初始 actor、最终 actor/critic、M1 风险模型；没有逐轮冗余检查点。全部保留。 |
| TensorBoard（全项目） | 182.19 MB | 保留全部原生 event，指标频率不变；与 JSON 的重叠是有用的访问形式。 |
| Git LFS 缓存（全项目） | 5.248 GB | 可能与工作树、历史包重复。未自动删除，不能推断均为远端可恢复。 |

当前本地工作树缺少上述 3 份大型样本，数值来自其原始 `online-data/storage.json`。它们不是本轮删除的文件；本轮迁移和验证报告逐项列出 unavailable。其余该组本地产物优化前为 1.2995 GB。加回 7.279 GB 样本和 TensorBoard 后，总量约 8.76 GB，能解释约 10 GB 量级，但没有服务器磁盘快照，不能声称精确解释全部增量。Git LFS、传输包、文件系统块及其他运行可能贡献额外空间。

正常运行的 SAC 回放是 1,000,000 容量的 float32/bool mmap，98 维状态时约 793 MB/并发训练。它是暂存，不是分析数据；正常结束/捕获异常退出均由现有 `finally` 删除。SIGKILL/掉电可能遗留，不能根据目录名在运行时盲删。风险训练池在内存；落盘的监督样本日志不是可直接恢复 SGD 的 replay checkpoint。

配对实验生成场景时去除了 SUMO `output`，不生成大型 rawdump。旧版直接入口使用的 `osm.sumocfg` 则启用 `netstate-dump`，可能另外生成大型 XML，现已对启用的 dump 自动追加 gzip 输出后缀。SUMO `sumolog` 为固定覆盖日志，本地约 34 KB，非本轮主因。

## 实现与保留规则

- `src/sac_rwb/algos/journal_io.py`：统一透明读取 `.jsonl`、`.jsonl.gz`、`.jsonl.xz`；拒绝多个物理副本的歧义；新增快速 LZMA2、8 MiB 字典 XZ 写入。JSON 内容、浮点表示、顺序和逐记录 flush 调用不变。
- `scripts/p5_worker.py`：对原先启用压缩的风险样本及事件使用 XZ；奖励使用 gzip。物理日志仍为原有 gzip。原配置不改，新增 `effective_journal_storage` 记录实际存储编码。显式关闭风险日志压缩仍有效。
- `scripts/reward_logging.py`、`scripts/original_worker.py`：保留全部奖励与分项、每决策记录频率，工作器默认 gzip。调用者仍可通过统一 journal reader 读取原逻辑路径。普通 RewardRecorder 默认行为兼容旧工具。
- `src/sac_rwb/train_sac.py`：旧直接训练入口的 horizon 日志默认 XZ，仍可显式选择旧格式。
- `src/sac_rwb/core/output_storage.py`、`core/sumo_interface.py`：仅对原配置已启用、尚未压缩的 netstate dump 添加 SUMO `.gz` 输出选项；配置文件及仿真参数均不改，也不为 P5 新增 dump。旧外部 XML 工具需先解压或使用 gzip reader。
- `scripts/export_p5.py`：审阅包排除风险样本/事件的全部三种编码，避免把多 GB 压缩样本再次打包；原始数据仍留在实验目录，不是删除实验数据。
- `.gitattributes`：新增 XZ 日志的 LFS 规则。
- `scripts/optimize_storage.py`：已有实验的显式安全迁移工具。只选择 `result.json` 标记 completed 的任务，只转换 samples/events（原文或 gzip→XZ）和奖励（原文→gzip）；不碰其他内容。默认只列计划。正式转换采用独占锁、同目录临时文件、完整解压 SHA-256/长度比对、fsync、替换、源大小/mtime/inode 检查，再写入并同步 `storage-archive.jsonl` 回执，最后删除被替代的原副本。不节省空间则保留原件。冲突、损坏、链接、LFS 指针不删除；缺失文件显式报告。中断后有两份相同副本时重跑可校验恢复，锁需在确认原进程已退出后处理，不自动抢锁。
- `scripts/audit_storage.py`、`benchmark_storage.py`、`verify_storage.py`：分别提供磁盘分类审计、真实样本压缩基准，以及归档/原始风险哈希/物理指标/模型哈希/测试曲线复核。

完整保留：所有权重、原始协议、种子、场景、计划、结果、样本及标签（包括 censored）、事件、逐步奖励和分项、物理数据、损失、轮次摘要、CSV 曲线、TensorBoard、原日志与退出码、现有分析成果。原始 `result.json` 与 `storage.json` 不重写；后者继续提供原始逻辑哈希，物理路径改变由单独回执说明。读取风险数据时以逻辑 `samples.jsonl` 路径走统一 reader，勿直接依据旧 metadata 的物理 file 字段拼接打开。

清理仅限完整验证后被压缩文件替代的原副本；未清理模型、稀有风险样本、历史实验、有效输出、Git 历史或未经证明无用的 mmap。无需减少任何指标的精度、频率。实验配置、算法、随机采样、模型 checkpoint 选择和评价标准均未变。

## 实测与验证

- 本机已有产物转换 15 个文件（12 奖励、3 风险事件）：**释放 719,395,965 字节**，目录从 1,299,509,034 降到 580,119,918 字节（回执新增约 6.8 KB）。奖励从 818.64→151.00 MB，事件从 219.10→167.34 MB。
- 基于真实 P4 风险数据前 5,378 条、33,558,066 原始字节，在相同逐记录 flush 下：gzip 2,345,947 字节，XZ 477,168 字节，**额外减少 79.66%**；压缩加验证约 0.48→1.08 秒。该样本不是本组大型 M1 文件，因此仅作外推依据。
- 若这 3 份 7.279 GB M1 gzip 样本取得相似比例，额外可省约 5.80 GB，加已验证 0.719 GB，总计约 **6.5 GB**；保守预计 **5–7 GB**，最终以服务器迁移报告为准。新任务的奖励在线 gzip 使用原有逐条刷新，可能比离线 level 6 归档稍大。
- 本地独立复核：15 份归档解压哈希正确；结果中记录的 15 次 actor/risk/initial-actor 哈希检查通过（部分评估对相同 actor/risk 再次检查）；1800 轮训练指标全部重算相同，6 份测试 CSV 全部重新导出并逐字节一致。原来的 21 个权重文件均保留，全部通过 CPU 加载及有限值检查。没有把未取回的风险样本计入“已验证”。
- 针对性回归覆盖 replay CPU/CUDA 采样及 RNG、一致的 5 次 SAC 更新、raw/gzip/XZ 数据集标签和指纹、工作器训练/评估、TensorBoard、指标轴与曲线、任务续跑、安全迁移。日志见同目录 `storage-*-20261204.*`。本机 SUMO 可执行文件不可用，原生 SUMO gzip 的短仿真验证为条件测试，在服务器安装 SUMO 后可执行；工作器使用隔离仿真替身验证，不声称重跑真实 6×300 轮训练。
- 最终回归共 56 项：55 通过，1 项 SUMO 原生 gzip 测试因可执行文件缺失跳过；CUDA replay 对照实际通过。验证所需新增依赖只装入 `tmp/storage-test-deps`，验证完成后删除该临时目录，不修改算法环境。

原有 checkpoint 不含完整 optimizer、回放和全部 RNG 状态；项目早已拒绝 `--Loadmodel` 真正续训。任务级继续/复用已完成训练仍保留。本次不删除任何恢复资料，也不将权重加载冒充精确断点恢复。后续新实验自动使用新机制；旧计划的源代码指纹不应为适配新代码而覆盖，应使用对应源版本或启动新计划。

## SSH 登录后执行

先把本次源码变更同步到服务器同一项目，再执行（路径及 Python 来自该组 commands.json）：

```bash
set -euo pipefail
cd /home/lab2439/Work/LXM/SAC-STGR
PY=/home/lab2439/anaconda3/envs/SAC_RWB/bin/python
RUN="$PWD/plan/p5/runs/m1-s0-300ep-20261203T090407826661977"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
git lfs pull --include="plan/p5/runs/m1-s0-300ep-20261203T090407826661977/**" --exclude="" origin
"$PY" scripts/audit_storage.py --root "$RUN" > "plan/review/storage-server-before-$STAMP.json"
"$PY" scripts/optimize_storage.py --run-dir "$RUN" > "plan/review/storage-server-preview-$STAMP.json"
"$PY" scripts/optimize_storage.py --run-dir "$RUN" --apply > "plan/review/storage-server-migration-$STAMP.json" 2> "plan/review/storage-server-migration-$STAMP.log"
"$PY" scripts/verify_storage.py --run-dir "$RUN" --require-complete > "plan/review/storage-server-verified-$STAMP.json"
"$PY" scripts/audit_storage.py --root "$RUN" > "plan/review/storage-server-after-$STAMP.json"
cat "plan/review/storage-server-migration-$STAMP.json"
cat "plan/review/storage-server-verified-$STAMP.json"
```

无需解压出 90.99 GB 明文。转换时一次只保留当前源 gzip 和一个新 XZ 临时文件；需要至少最大单个新归档大小的剩余空间。磁盘不足或校验失败时会保留源文件。服务器上应确认 verification 中 `all_risk_samples_available` 为 true，迁移 unavailable 为空；本机 unavailable 不是一次完整服务器迁移。

可另行检查 Git LFS，只有确需清理时才执行其带远端验证的安全 prune（需要远端访问权限；默认保留策略可能不会释放当前/近期对象，不能将 5.248 GB 全计入可省空间）：

```bash
cd /home/lab2439/Work/LXM/SAC-STGR
git lfs prune --dry-run --verify-remote
git lfs prune --verify-remote
```

不要直接 `rm -rf .git/lfs`，不要把“模型权重存在”等同于“监督样本已备份”。没有自动执行 LFS 网络清理。

## LFS 指针未取回时的校验恢复

若校验报 `Not a gzipped file (b've')`，常见原因是 `.gz` 文件实际为以 `version https://git-lfs.github.com/spec/v1` 开头的 LFS 指针，而不是压缩损坏。Git 同步源码不代表全部大文件已还原。先对该实验执行上面的定向 `git lfs pull`，再仅重跑 verify 和优化后 audit，勿重新压缩、删除回执或覆盖已有 XZ。LFS pull 取回受版本管理的内容，不会主动覆盖本地修改的数据；取回失败需保留错误日志及备份。

已补充 journal reader 的明确指针错误提示、verify 开始前对压缩日志/权重/JSONL 的指针预检、`--preflight-only` 只读检查，以及迁移报告中已有 XZ 指针的 unavailable 标识。预检不会将占位符视为已验证内容，也不自行发起网络下载。针对本次修复运行 23 项回归：22 通过，1 项 SUMO 条件测试跳过，记录在 `storage-lfs-verification-tests-20261204.log`。
