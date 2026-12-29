# AirDive · 逐步执行记录

本补充包对应 Provision/Clear 的四种冻结策略，覆盖 **2,880 对，5,760 次执行**。它含有各次执行的任务指令、测量位姿、原生判据、保持和撤手过程、请求计时。计分依据和逐局表见 [主复算包与中文指南](https://github.com/modaxiansheng/AirDive/tree/3aae9f667cf0d824c5d855a860adb77532be98eb/results/reproduction)。

## 下载和校验

[GitHub 完整下载](https://github.com/modaxiansheng/AirDive/releases/tag/pc-traces-20261229) · [ModelScope 文件](https://www.modelscope.ai/models/songziying/AirDive/files) · [七项评测复算说明](https://github.com/modaxiansheng/AirDive/tree/3aae9f667cf0d824c5d855a860adb77532be98eb/results/reproduction)

两个站点提供相同的主包、检查包、八个轨迹分片和专用校验表。已下载主包的读者可以直接复用。主包的 SHA-256 为 `d348fa10be1d23babba69936715b2d4c00bf4377ae426a43790b353f7c68fc79`。

在空目录中使用 Bash 下载。默认从 GitHub 获取。如需使用 ModelScope，请将第一行的 `base` 改成注释中的值。

```bash
base=https://github.com/modaxiansheng/AirDive/releases/download/pc-traces-20261229
# base=https://www.modelscope.ai/models/songziying/AirDive/resolve/master
(
  set -eu
  for f in AirDive-Reproduction-20261229.zip AirDive-PC-20261229.sha256 \
           AirDive-PC-20261229-checks.zip AirDive-PC-20261229-{calibration,heldout}-{M,P,S,X}.zip
  do
    if test ! -f "$f"; then
      curl -fLSs --retry 3 "$base/$f" -o "$f.part"
      mv "$f.part" "$f"
    fi
  done
  sha256sum -c AirDive-PC-20261229.sha256
)
```

确认十个 ZIP 的校验都通过。仅解压主包和检查包，检查器直接读取其余分片。若主包已解压且内容未改，可略过第一行。

```bash
unzip -q AirDive-Reproduction-20261229.zip
unzip -q AirDive-PC-20261229-checks.zip -d PC-checks
(cd PC-checks && sha256sum -c SHA256SUMS)
python3 -IBS AirDive-Reproduction/run.py --quick
python3 -B PC-checks/verify_traces.py --kit AirDive-Reproduction --folder .
```

数值检查器使用 Python 3.10+ 和 NumPy，测试环境为 Python 3.12.3 与 NumPy 1.26.4。全量通过时输出 `ALL` 和两阶段分别统计的任务步数、诊断步数及请求次数。检查器逐条核对配对、分支、动作序列、任务与撤手信号、时间及文件摘要。macOS 的校验命令可使用 `shasum -a 256`。

只核对某个策略时，下载主包、检查包、专用校验表和所需分片即可。例如，验证 Pi0.5 的校准记录可以先在上述下载命令的文件列表中只保留 `AirDive-PC-20261229-calibration-P.zip` 这一个轨迹分片。此时用下列第一行代替全量 ZIP 校验，在解压并检查主包和检查包后执行第二行。输出为 `PARTIAL`。

```bash
grep -E '  AirDive-(Reproduction-20261229|PC-20261229-(checks|calibration-P))\.zip$' AirDive-PC-20261229.sha256 | sha256sum -c -
python3 -B PC-checks/verify_traces.py --kit AirDive-Reproduction --folder . --part AirDive-PC-20261229-calibration-P.zip
```


| 分片 | 策略 | 校准 | 留出 |
|---|---|---:|---:|
| M | SmolVLA | 640 | 800 |
| P | Pi0.5 | 640 | 800 |
| S | OpenVLA-OFT-S | 640 | 800 |
| X | X-VLA | 640 | 800 |

| 阶段 | 分支 | 任务步数 | 成功后诊断步数 | 策略请求 |
|---|---:|---:|---:|---:|
| calibration | 2,560 | 967,708 | 43,820 | 95,558 |
| heldout | 3,200 | 1,209,794 | 55,090 | 119,114 |
| 合计 | 5,760 | 2,177,502 | 98,910 | 214,672 |

这些是调度研究的既有执行记录。七项基准的 31,330 局覆盖评测另见主包 `records/starts.csv`，两组样本不能合并计算总成功率。

## 如何追到单个策略分支

`traces.csv` 每行的 `eid` 关联主包中 `paired-study/prospect/data/calibration.csv.gz` 或 `heldout.csv.gz` 的同名列。`pair` 关联同一个初态的两条分支，`branch` 取 `direct` 或 `look`。`archive` 给出 ZIP 分片，`trace_file` 是该分片内的数字文件。清单按已封存的 5,760 条记录逐项匹配，不取同名任务的最佳尝试。

`original_sha256` 是原始完整记录的摘要，包含未公开的相机等输入。`numeric_sha256` 对应这里可下载的十个数值数组压缩文件。复算程序把原始摘要与主包索引核对，并对当前字节和动作序列分别验算。仅凭数值文件无法独立重建原始图像。

下面的例子显示一条分支的首次原生成功以及 50 个撤手步骤的即时判分。遇到任务阶段未达成的分支时，撤手数组长度为 0。

```python
import csv, io, zipfile
import numpy as np

with open("PC-checks/traces.csv", newline="", encoding="utf-8") as f:
    row = next(r for r in csv.DictReader(f) if int(r["post_steps"]) > 0)
with zipfile.ZipFile(row["archive"]) as z:
    with np.load(io.BytesIO(z.read(row["trace_file"])), allow_pickle=False) as a:
        print(row["eid"], np.flatnonzero(a["trace"][:, 17]) + 1)
        print(a["post"][20:, 13].astype(int))
```

## 数组字典

以下索引均从 0 开始，长度单位为米、时间为秒，纳秒另标。`verify_traces.py` 对照摘要、数组形状、步序、原生判据、撤手判据、首动时刻、请求数与耗时。任务阶段首动是相对静置初始位置首次移动至少 1 毫米。策略首动从脚本干预后的交接位置计量。两者不能互换。

| 数组 | 内容 |
|---|---|
| `trace` | 每行为一次任务动作。0–6 为命令，7 为绝对模式标记，8–10 为执行后的工具位置，11–14 为四元数，15–16 为夹指关节，17 为原生达成信号 |
| `post` | 成功后先保持 20 步，再检测撤手 50 步。0–6 为命令，7–9 为位置，10–11 为夹指关节，12 为返回的结束信号，13 为即时成功判据，14 为诊断阶段耗时，15 为夹指间距 |
| `initial_pos`、`elapsed` | 初始工具位置和每步返回时的累计用时 |
| `calls`、`replies` | 请求对应的步索引及返回时刻 |
| `waits`、`queue`、`service` | 等待、派发至读取、推理服务的各次时长。等待含排队，不能把三列直接相加 |
| `queue_ns` | 派发至读取的纳秒差值，无需绝对时间戳即可核对排队时长 |

只分发数值数组。原始 RGB-D、模型输入、场景快照和权重不在本补充包内，不能直接用于重放完整三维仿真。策略归类、授权和第三方引用沿用主复算包的说明。
