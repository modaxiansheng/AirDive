# 在新服务器上复现 AirDive

先用 CPU 核对论文中的两个主结果。想看机器人实际执行动作，再运行仿真。完整的 10,000 回合评测需要另行启动 GPU 任务。

[下载启动包](https://modaxiansheng.github.io/AirDive/AirDive-start.zip) · [ModelScope 镜像](https://www.modelscope.ai/models/songziying/AirDive) · [检查启动脚本](https://github.com/modaxiansheng/AirDive/tree/main/portable) · [English guide](https://github.com/modaxiansheng/AirDive/blob/main/docs/transfer.md)

## 换一台服务器复现 AirDive

**[下载主实验换机包（9.92 GB）](https://www.modelscope.ai/models/songziying/AirDive/resolve/master/AirDive-transfer-20261221.tar)** · [下载 SHA-256 校验文件](https://www.modelscope.ai/models/songziying/AirDive/resolve/master/AirDive-transfer-20261221.tar.sha256) · [完整教程](https://modaxiansheng.github.io/AirDive/quickstart.html)

一个 TAR 文件包含启动程序、固定版本的源码、公开实验记录、Qwen3.5-4B 权重、LIBERO-PRO 仿真资源和许可文件。**只下载这个文件即可获得主实验所需的模型和数据。** 若只想核对论文表格，可选下方约 201 MB 的轻量方式。

在空的 Linux 个人目录执行以下命令。下载需要 curl，离线核对需要 Bash、tar、GNU coreutils 和 Python 3.10 或更新版。建议下载前预留 40 GB 磁盘空间。下载中断时，可在同一目录重新执行下载命令续传。

```bash
base=https://www.modelscope.ai/models/songziying/AirDive/resolve/master
file=AirDive-transfer-20261221.tar
curl -fL --retry 5 -C - -o "$file" "$base/$file" &&
curl -fL --retry 5 -o "$file.sha256" "$base/$file.sha256" &&
sha256sum -c "$file.sha256" &&
tar -xf "$file" &&
cd AirDive-transfer &&
sha256sum -c SHA256SUMS &&
python3 -IB AirDive-start.zip offline
```

若已用浏览器下载 TAR 和校验文件，在两者所在目录从 `file=AirDive-transfer-20261221.tar` 开始，跳过两行 curl。解压后请保留原目录结构。成功时会出现 `Verified 707 files` 和 `Offline checks passed`。这一步用现有记录重算 **LIBERO Base 95.25%** 和 **LIBERO-PRO 81.04%**，可断网执行。

**运行新的仿真回合。** 在 Linux x86_64 上按包内 `QUICKSTART.md` 第 2 节准备 Mesa EGL 和 uv，建议至少 32 GB 可用内存。首次安装 Python 3.12 和依赖仍需联网或预备相应缓存。留在解压出的 `AirDive-transfer` 目录中运行，无需重新下载主模型、代码和仿真资源。

```bash
python3 -IB AirDive-start.zip physics
python3 -IB AirDive-start.zip cpu
```

`physics` 检查两个场景。 `cpu` 运行三个完整样例，结果保存在 `AirDive-run/transfer/cpu.*/comparison/episodes.csv`。参考判定为成功、成功、失败，步数可能因机器而异。三个样例均不计入正式分数。[完整 GPU 评测](https://github.com/modaxiansheng/AirDive/blob/main/docs/transfer.md#launch-the-original-gpu-protocol) 需要单独启动。历史视觉模型和 Plus 模型在本仓库的 `weights/` 下另行提供。

**English.** Download the [9.92 GB transfer archive](https://www.modelscope.ai/models/songziying/AirDive/resolve/master/AirDive-transfer-20261221.tar) and its checksum above. The archive includes the pinned source, published records, Qwen3.5-4B and LIBERO inputs. The first block verifies the archive and reconstructs the tables offline after downloading. For new CPU episodes, follow the [Linux setup instructions](https://github.com/modaxiansheng/AirDive/blob/main/docs/transfer.md#prepare-a-clean-linux-host) to install Mesa and uv. Run the second block inside the extracted directory. Python packages require network access or a populated cache.

## 01　轻量核对论文结果

在 Linux 的个人工作目录打开终端，准备好 Python 3.10 以上版本、Bash、curl 和 GNU coreutils。首次运行会下载约 201 MB 的代码与记录，预留 1 GB 磁盘空间即可。无需 GPU、模型权重或登录凭据。

```bash
curl -fL --retry 3 https://modaxiansheng.github.io/AirDive/AirDive-start.zip -o AirDive-start.zip &&
echo 'f894aeefba60d8a8a618e60544e188981abe93d13b6eb48d67b58faa36a9909c  AirDive-start.zip' | sha256sum -c - &&
python3 -IB AirDive-start.zip offline
```

看到 `Verified 707 files` 和结尾的 `Offline checks passed`，再核对下面两行。脚本读取公开记录，重新计算分数并生成 28 份评测计划。

| Joint 任务集 | 成功回合 / 总回合 | 成功率 |
| --- | --- | --- |
| LIBERO Base | 1,905 / 2,000 | **95.25%** |
| LIBERO-PRO | 6,483 / 8,000 | **81.04%** |

默认优先从 GitHub 获取代码和仿真资源，下载失败时自动尝试 ModelScope。若 GitHub 访问慢，在命令末尾加 `--mirror-first`，或直接执行下面的镜像命令。已在其他机器下载好 [AirDive-policy.zip](https://www.modelscope.ai/models/songziying/AirDive/resolve/master/AirDive-policy.zip) 时，把它和启动包放在当前目录即可离线核对，无需解压。

```bash
curl -fL --retry 3 https://www.modelscope.ai/models/songziying/AirDive/resolve/master/AirDive-start.zip -o AirDive-start.zip &&
echo 'f894aeefba60d8a8a618e60544e188981abe93d13b6eb48d67b58faa36a9909c  AirDive-start.zip' | sha256sum -c - &&
python3 -IB AirDive-start.zip offline --mirror-first
```

## 02　验证真实仿真

以下两步需要能访问依赖源的 Linux x86_64 主机、glibc 2.28 或更新版、Mesa EGL 和 uv。请在支持执行程序和硬链接的个人目录运行。已有依赖可跳过安装。Ubuntu 24.04 缺少系统包时，由管理员运行下面两行。

```bash
sudo apt-get update
sudo apt-get install -y python3-venv libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri
```

回到普通用户终端，在第一步的目录下安装 uv 并检查仿真器。uv 会按需准备 Python 3.12 和独立环境。已安装 uv 时只需运行最后一行。

```bash
python3 -m venv .airdive-tools
.airdive-tools/bin/python -m pip install uv==0.14.0
export PATH="$PWD/.airdive-tools/bin:$PATH"
python3 -IB AirDive-start.zip physics
```

脚本校验 LIBERO-PRO 资源并分别重置 Base 和 PRO 场景，渲染 RGB-D 图像，各执行一步。看到 `Verified diagnostic` 后，在 `AirDive-run/transfer/physics.*/records/` 中核对两份 JSON，应该都包含 `"physics_only": true` 和 `"steps": 1`。

## 03　让模型实际控制机器人

建议留出至少 32 GB 可用内存和 30 GB 磁盘空间。首次运行需要约 9.34 GB 的 Qwen3.5-4B 文件及 CPU 依赖。只运行主实验的三个诊断样例时，无需下载另外两组权重。

```bash
python3 -IB AirDive-start.zip cpu
```

终端会打印本次输出目录。打开其中的 `comparison/episodes.csv` 查看每个回合的成功判定和步数，`comparison/feedback.csv` 记录逐步反馈。`records/` 是本次原始记录，分享前请检查本地信息。

| 样例 | 历史判定 | 本次参考运行的步数 |
| --- | --- | --- |
| Base Long 0，初态 8 | 成功 | 291 |
| PRO Goal language 9，初态 8 | 成功 | 110 |
| Base Long 1，初态 6 | 失败 | 52 |

参考运行显示 `Native verdicts agreeing with the historical run 3 of 3`，表示三次判定都与历史相符，其中包含一次任务失败。渲染速度和模型延迟可能改变步数和结果。三个样例的 `formal_credit` 均为 0，不计入论文分数。

## 04　启动完整 GPU 评测

先在独立工作目录里预览 28 个分片。下面的命令只生成计划。完整运行需要支持 BF16 的独占 GPU、至少 11 GiB 显存、兼容 CUDA 13 的驱动、仿真环境和独立模型环境。

```bash
cd AirDive-run/AirDive
python3 -B -m scripts.joint_rerun
```

按 [GPU 环境与首个分片](https://github.com/modaxiansheng/AirDive/blob/main/docs/transfer.md#launch-the-original-gpu-protocol) 中的命令准备环境并启动 `base200` 的第 0 个分片。先用 `--audit` 验收，再依次完成 `base200`、`base1800`、`pro800` 和 `pro7200`。参见 [完整运行、断点恢复与核对](https://github.com/modaxiansheng/AirDive/blob/main/docs/joint-rerun.md)。在专用副本进行开发和 GPU 运行，保留启动包验证过的源码目录不变。

## 换机时怎样少下载

- **沿用已下载的文件。** 在目标机复制启动包和原始 `AirDive-policy.zip`。把 `AirDive-run/transfer/weights/Qwen3.5-4B/` 整个目录放到新机器的相同位置。把 `AirDive-run/transfer/lib/LIBERO-PRO.tar.gz` 放到新机器的 `AirDive-run/assets/LIBERO-PRO.tar.gz`。任务定义已在启动包中。
- **重建环境。** 只带数据和模型，虚拟环境与仿真器配置留在原机器。新服务器上重新执行第 2、3 步。全离线仿真还需事先准备 Python 和依赖缓存。
- **空间不足或有本地修改。** 给每条启动命令追加相同的 `--root /data/my-airdive`，换成自己的可写路径。发现源码改动会停止，原文件保留。校验失败时换新目录重新下载。脚本复用已校验的完整文件，中断的单个文件需要重新下载。
- **只看记录。** 下载 [脱敏日志包](https://www.modelscope.ai/models/songziying/AirDive/resolve/master/AirDive-logs.zip) 和 [SHA-256 清单](https://www.modelscope.ai/models/songziying/AirDive/resolve/master/SHA256SUMS)。已有完整代码包时不必重复下载日志。

启动包固定使用 [1fd6bab 版本](https://github.com/modaxiansheng/AirDive/tree/1fd6babc7661ca0da70062eea1940bc1ed7bcd6b)。AirDive 使用冻结模型。项目代码与各上游权重、仿真资源分别适用各自的许可。历史视觉模型受 [Qwen 研究许可](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/LICENSE) 约束，涉及 [SAM 3](https://huggingface.co/facebook/sam3) 的扩展研究需单独申请访问。这些附加模型不影响上面的三回合诊断。
