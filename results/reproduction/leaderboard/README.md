# AirDive · Verify all seven benchmarks

[Download the offline bundle · 2.76 MB](https://raw.githubusercontent.com/modaxiansheng/AirDive/main/results/reproduction/leaderboard/AirDive-evidence-31330.zip) · [ModelScope mirror](https://www.modelscope.ai/models/songziying/AirDive/resolve/master/leaderboard/AirDive-evidence-31330.zip) · [Paper, Table 72](https://arxiv.org/pdf/2612.47757v1#page=55) · [Inspect the verifier](https://github.com/modaxiansheng/AirDive/blob/main/results/reproduction/leaderboard/verify.py)

This bundle matches 31,330 scheduled starts to public controller exports from [AirDive revision 93a88a6](https://github.com/modaxiansheng/AirDive/tree/93a88a60a223427cefc5856d16dcbde6f47718af). It reports the full runs in Table 72. The intervention comparisons in Table 2 use smaller subsets for LIBERO-PRO and LIBERO-90. The verifier requires only Python 3.9 or newer. It runs offline and checks the published outcomes without starting a simulator or loading any model.

### Run from the download

```sh
unzip AirDive-evidence-31330.zip -d airdive-check
cd airdive-check
python3 -IBS verify.py > result.json
diff -u verified.json result.json
```

A clean comparison prints no differences. Each of the 11 input CSVs is listed with its source URL, Git blob and SHA-256 in `provenance.csv`. Run `sha256sum -c SHA256SUMS` inside the extracted directory to check every bundled file.

### Run from a GitHub checkout

From the repository root, run `python3 -IBS results/reproduction/leaderboard/verify.py .` to check the existing CSV files directly. Both paths use the same verifier.

## 中文核验说明

下载后在解压目录执行上方命令。脚本先核验输入文件，再把每个计划起点与对应控制器的导出结果逐条匹配，按原测量方式复算成功率和首动延迟。程序保留中断、未决和拒绝执行记录。没有首动时间的起点分别按缺失和正无穷两种口径报告。完整的[实验复算包和逐步记录](https://github.com/modaxiansheng/AirDive/tree/main/results/reproduction)继续保留。

| 评测 | 成功 / 计划 | 结果 | 范围 |
|---|---:|---:|---|
| LIBERO | 1,905 / 2,000 | 95.25% | Joint · 4 suites × 10 tasks × 50 starts |
| LIBERO-PRO | 6,483 / 8,000 | 81.04% | Four axes · 未含 Env |
| LIBERO-90 | 4,197 / 4,500 | 93.27% | 90 tasks × 50 starts |
| LIBERO-Plus | 9,446 / 10,030 | 94.18% | All variants · seed 7 |
| RoboTwin 2.0 | 188 / 250 | 75.20% | Randomized development subset · 随机开发子集 |
| RoboCasa365 | 62 / 90 | 68.89% | Atomic only · 仅原子任务 |
| RoboDojo | 3,844 / 6,300 | 62.29% | Five-capability mean · 五能力等权 |

RoboCasa365 另有 160 个复合任务起点，成功 20 次（12.50%）。这些起点计入 31,330 条记录，与原子任务分开报告。RoboDojo 的 62.29% 为五类能力成功率的算术平均，逐局合并为 61.02%，其中 118 局未决按失败计。LIBERO 按 `joint_success` 计分，可对照[附录表 74–75](https://arxiv.org/pdf/2612.47757v1#page=57)。

These evaluations used benchmark-specific programs, frozen models and different sensor interfaces. Development included benchmark examples and AI coding assistance. The results are author-reported. Each leaderboard sets its own rules for inclusion and ranking.

ZIP SHA-256 `2ed6ed18e66ba6f95cb6129a58899658162adb724d71a012eab41c5c84b834ad`
