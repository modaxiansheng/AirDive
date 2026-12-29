# AirDive 实验复现 · 2026 年 12 月 29 日

[**下载完整复算包 · 40.88 MB**](https://raw.githubusercontent.com/modaxiansheng/AirDive/main/results/reproduction/AirDive-Reproduction-20261229.zip)　·　[ModelScope 镜像](https://www.modelscope.ai/models/songziying/AirDive/resolve/master/AirDive-Reproduction-20261229.zip)　·　[论文与附录](https://modaxiansheng.github.io/AirDive/papers/AirDive-20261229.pdf)　·　[源码](https://github.com/modaxiansheng/AirDive)　·　[控制器](https://github.com/modaxiansheng/AirDive/tree/main/controllers)

| 直接下载 CSV | 内容 |
|---|---|
| [评测总表](https://raw.githubusercontent.com/modaxiansheng/AirDive/main/results/reproduction/scores.csv) | 7 项评测、8 行成绩和两套首动 P95 |
| [逐局结果](https://raw.githubusercontent.com/modaxiansheng/AirDive/main/results/reproduction/starts.csv) | 31,330 个计划起点，保留未决、拒绝执行和中断 |
| [分组成绩](https://raw.githubusercontent.com/modaxiansheng/AirDive/main/results/reproduction/splits.csv) · [任务明细](https://raw.githubusercontent.com/modaxiansheng/AirDive/main/results/reproduction/tasks.csv) | 26 个分组，814 个分组内任务单元 |
| [配对清单](https://raw.githubusercontent.com/modaxiansheng/AirDive/main/results/reproduction/policy_pairs.csv) | Provision/Clear 的 1,280 对校准和 1,600 对留出记录 |

### 下载、校验和快速复算

在 Linux 的空目录执行以下命令。两站提供同一 ZIP，SHA-256 为 `d348fa10be1d23babba69936715b2d4c00bf4377ae426a43790b353f7c68fc79`。macOS 可用 `shasum -a 256` 代替 `sha256sum`。

```bash
set -eu
file=AirDive-Reproduction-20261229.zip
curl -fL --retry 3 -o "$file" "https://raw.githubusercontent.com/modaxiansheng/AirDive/main/results/reproduction/$file"
echo 'd348fa10be1d23babba69936715b2d4c00bf4377ae426a43790b353f7c68fc79  AirDive-Reproduction-20261229.zip' | sha256sum -c -
unzip -q "$file"
cd AirDive-Reproduction
python3 -IBS run.py --quick
```

---

## 中文复现指南

**2026 年 12 月 29 日署名预印本 · 表 1–8 与附录的数值复核**

想先确认表 2，请执行快速命令。想核对配对实验、调度、预算和撤手后的判分，请执行完整命令。两条命令均从本地记录计算，运行期间无需联网、账号、仿真器、GPU 或付费 API。

## 1　先复算七项成绩

解压后进入含有 `run.py` 和 `SHA256SUMS` 的 `AirDive-Reproduction` 目录。使用 Python 3.10 或更新版本，保留断言。以下命令只用标准库。

```bash
python3 -IBS run.py --quick
```

程序检查文件哈希，再按起点匹配论文记录与控制器导出。七项评测共有 **31,330 个计划起点**。正文表 2 的七行共 31,170 个起点，另有 160 个 RoboCasa365 复合任务起点。程序同时核对四个冻结策略的 2,880 对记录。

需要把下表、逐局表和分组表另存一份时，运行 `python3 -IBS run.py --quick --output ../AirDive-quick`。输出路径应当在输入目录外且尚不存在，二次执行请另选新目录。

| 评测及范围 | 成功数 / 计划数 | 成绩 | 记录到首动 | 首动 P95（秒） | 5 秒内首动且最终成功（局） |
|---|---:|---:|---:|---:|---:|
| LIBERO Base，四套任务 | 1,905 / 2,000 | 95.25% | 2,000 | 0.102 | 1,905 |
| LIBERO-PRO，四种扰动 | 6,483 / 8,000 | 81.04% | 7,805 | 0.422 | 6,483 |
| LIBERO-90，90 项任务 | 4,197 / 4,500 | 93.27% | 4,442 | 0.409 | 4,197 |
| LIBERO-Plus，七类扰动 | 9,446 / 10,030 | 94.18% | 10,020 | 1.239 | 9,353 |
| RoboTwin 2.0，随机场景开发子集 | 188 / 250 | 75.20% | 229 | 4.152 | 185 |
| RoboCasa365，Target50 原子任务 | 62 / 90 | 68.89% | 85 | 54.391 | 46 |
| RoboCasa365，Target50 复合任务 | 20 / 160 | 12.50% | 59 | 30.457 | 6 |
| RoboDojo，五项能力等权 | 3,844 / 6,300 | 62.29% | 6,143 | 17.780 | 3,532 |

**读表时请注意三件事。**

1. 成功率的分母保留所有计划起点。RoboDojo 先分别计算五项能力成功率，再求算术平均，得到 62.29%。直接用 3,844 除以 6,300 得到 61.02%。118 个未决起点按失败计，另有 33 个替代布局，原布局编号与实际评分编号分别保留。RoboTwin 的两次外部中断也按失败计。厨房复合任务中，已见任务为 9/80，未见任务为 11/80。
2. 首动 P95 是已记录首动耗时的第 95 百分位数。把首动时间从小到大排列，取第 `ceil(0.95 × 有记录局数)` 项，单位从毫秒换成秒。`full_p95_s` 另把未记录首动计为无穷大。`wins_lt_5s` 要求记录到的首动严格早于 5,000 毫秒且本局最终成功，允许任务稍后才完成。各模拟器的首动检测方法和计时起点见归档说明，耗时不能解释为统一硬件下的模型推理速度。
3. 表 2 上半部分为了与文献对齐，对 PRO、90 使用较小范围，对 Plus 按基础任务取均值。这里对应下半部分 `Full run (%)`。PRO 只测物体、位置、语言、任务四项，没有 Env。Plus 使用扰动后的实际标定和仿真深度。RoboTwin 每项任务只测 5 个随机起点，RoboCasa365 使用 Target50。记录来自使用冻结模型或固定程序的任务控制器，开发阶段接触过这些基准的任务或起点。社区提交与官方认证应分开理解。

## 2　复算论文数值和对照实验

本次在 Python 3.12.3 与 NumPy 1.26.4 上验证。推荐在包外新建虚拟环境。已经安装 NumPy 的环境可省去安装步骤。离线环境可在别处准备对应 Python 版本的 NumPy 安装包。

```bash
python3 -m venv ../airdive-venv
../airdive-venv/bin/python -m pip install -r requirements.txt
../airdive-venv/bin/python -B run.py --output ../AirDive-report
```

输出目录包含以下内容。

| 路径 | 核验内容 |
|---|---|
| `records/scores.csv` | 七项评测、八行成绩，含两套 P95 口径、及时启动和及时成功的计数 |
| `records/starts.csv` | 31,330 条记录，含起点键、任务、状态、成功值、毫秒耗时和来源行号 |
| `records/splits.csv` 与 `records/tasks.csv` | 26 个分组与 814 个按任务、分组和套件展开的单元。一个任务可能出现在多个分组 |
| `records/policy_pairs.csv` | 每对保留 Direct 和 Look 两臂，另列初态、场景、首图指纹是否相同 |
| `paper/` | 从原记录重建的 30 张 CSV，含表 1–8、正文与附录使用的不同计分范围 |
| `sensitivity/` | 终点定义、相同观测配额与中性动作对照的额外复算，输入保持不变 |
| `historical/` | 旧版研究的历史口径，供核对既有结果，不能与正文同批数据相加 |
| `logs/` | 逐项运行输出。包内同名文件夹保留一次参考执行记录 |
| `SHA256SUMS` | 本次输出的校验值。Linux 下可在输出目录内运行 `sha256sum -c SHA256SUMS` |

运行失败时先在干净目录重新解压并执行快速命令。请勿在输入目录里建虚拟环境、混入新版 CSV 或使用 `python -O`。若外部下载只需核验 ZIP，请使用发布页的 ZIP 校验值。包内 `SHA256SUMS` 核验的是解压后的文件。

## 3　从一行分数追到一局

以 LIBERO-Plus 为例，下面的代码从逐局表重新计算七类扰动的成功率。也可将 `plus` 改为 `dojo`，按五项能力查看分子和分母。

```python
import csv
from collections import defaultdict

groups = defaultdict(list)
with open("records/starts.csv", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        if row["setting"] == "plus":
            groups[row["split"]].append(int(row["success"]))
for name, values in sorted(groups.items()):
    print(name, sum(values), len(values), f"{sum(values) / len(values):.2%}")
```

`source` 指向 `paired-study/coverage/data/` 的压缩 CSV。`source_line` 从 2 开始计数，表头占第 1 行。`start_id` 是本包按下表拼成的稳定关联键，`ledger_id` 仅在原表有 UID 时填写。空的 `motion_ms` 表示没有首动记录。`status` 保留拒绝执行、外部中断和未决等状态。脚本检查每条可关联的成功值，计时字段按原导出精度核对，厨房允许 0.5 毫秒舍入误差，其他带计时的对照文件允许 0.05 毫秒。LIBERO-90 的第二份导出只包含判分。

| 评测 | 控制器原始导出，路径相对 `archive/` | 关联方法 |
|---|---|---|
| Base | `results/base-paired.csv` | suite / task / episode，读取 `joint_success` |
| PRO | `results/checkpoint/pro-joint.csv` | family / axis / task / episode，使用原生编号和 `success` |
| 90 | `experiments/coverage/libero90.csv` | task / start |
| Plus | `controllers/libero_plus/data/episodes.csv`、`outcomes.csv` | suite / 变体索引，经 uid 关联结果 |
| Twin | `controllers/robotwin/results/episodes.csv` | slot，同时核对任务与种子 |
| Casa | `controllers/robocasa365/outcomes.csv` | index，同时核对任务、种子与任务组 |
| Dojo | `controllers/robodojo/outcomes.csv` | task / seed / layout，能力映射来自 `dojo.csv` |

如果只想看当期论文，用 `numerical-review/tables/table02_main.csv` 查看正文，用 `table02.csv` 查看含厨房复合任务的八行表。`paired-study/coverage/Table1.csv` 沿用早期归档文件名，对应当前表 2 的覆盖评测。

## 4　配对实验、动作与计时

五项配对研究共 37,560 个执行分支。PRO 为 3,240，Spatial/Object 为 10,800，Goal/Long 为 11,440，动作对照为 6,320，Provision/Clear 为 5,760。研究之间存在共用输入或分支，不要把这里的分支数与上面的 31,330 局相加。

Provision/Clear 含 20 项指令任务和四个冻结策略。校准集 2,560 条，留出集 3,200 条。`paired-study/prospect/data/calibration.csv.gz` 和 `heldout.csv.gz` 给出逐分支的调用、动作、计时、初态及图像摘要。`numerical-review/scorer/branches.csv.gz` 是同一批记录的精简表。脚本以 `eid` 逐条检查共有的 38 个字段，再按 `pair_id` 检查配对。其中 2,880 对的初态与场景摘要均相同，2,806 对首图摘要相同，另 74 对仍保留在表内。

- `command_bits` 按步记录原生成功判据，`post_bits` 记录首次成功后的保持和撤手。300 步与 450 步、首次达成与连续保持分别计分。本节仅针对 Provision/Clear 的 18 列 `trace` 和 16 列 `post` 数组，下标从 0 开始。任务阶段取 `trace[:, 17]`。成功后的 `post[:, 12]` 是环境返回的结束信号，`post[:, 13]` 是即刻成功判据，撤手的 50 步取 `post[20:, 13]`。最后一列 `post[:, 15]` 是夹指间距，单位为米。快速检查会将 64 条数值样例按动作摘要关联到留出记录，逐行验证 19,702 条任务指令和 2,170 步后续诊断。
- `numerical-review/robot_samples/` 提供 64 条逐步数值示例及检查器。`paired-study/native/README.md` 说明两个原生起点、四个分支的仿真回放要求。`paired-study/prospect/PROTOCOL.md`、`MEASURES.md` 与 `numerical-review/registration/` 保存实验规则与字段定义。
- `checks/` 提供额外的事后敏感性分析。`archive/results/development-logs/` 保留 2,293 条开发记录，`archive/results/robodojo-snapshot/` 保留早期验收和补测。补测结果不回填正式分数。`archive/reproduction/` 属于更早的计时实验，里面的论文编号仅用于核对相应历史版本。

## 5　离线复算与重新执行的边界

这个包可以从公开记录重算上述分数、表格、配对结果和时延统计。重新让机器人在仿真器中完成任务还需要匹配版本的仿真器、场景、相机、模型权重与策略适配器。多数基准缺少所有步骤的完整场景状态、原始图像或模型输入，无法据此逐帧还原全部历史运行。发布包不含账号、访问凭据、原始摄像数据集、外部模型权重或仿真资产。

重新执行请查看公开仓库中的 `controllers/README.md`、`docs/joint-libero.md` 和 `docs/models.md`。归档的基础代码版本为 `c9a8a8199a2c5df65e678046338c831619325bde`。保留各目录内的许可和来源，代码授权见 `LICENSE` 与 `NOTICE`，第三方数据、软件及模型按各自条款使用。
