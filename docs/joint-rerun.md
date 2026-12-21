# Repeat Joint on another Linux host

Use the simulator Python at the repository root. Planning and auditing need Python 3.10+ and the published source tree only. Running requires the simulator assets, executable rank.sh, separate model Python and local Qwen3.5-4B weights already installed. No download step is included.

```sh
python -B -m scripts.joint_rerun
python -B -m scripts.joint_rerun --stage base200 --shard 0 --run \
  --device 0 --python /path/to/model/bin/python --weights /path/to/Qwen3.5-4B
python -B -m scripts.joint_rerun --stage base200 --shard 0 --audit > runs/comparison.json
```

Omit the shard for all seven workers in sequence. Stages are base200, base1800, pro800, pro7200, base, pro or all (default, 10,000 episodes). A run stops on the first error. Repeat the same command to resume. Only whole verified shards count. Failed attempts stay in place and retries start from the first job in a new attempt directory. Reuse an output root only with the same installation, assets and weights. Use a fresh local `--output` for a new experiment. Keep raw logs private. The default `runs/joint` is Git-ignored.

Nonblocking Linux locks guard the output root and numeric device for concurrent invocations of this wrapper by the same user sharing /tmp. Allocate the device separately from unrelated workloads. Audit rechecks the current source fingerprint, exact jobs and files, startup, paced traces, terminal feedback and native command digest. It returns 1 on incomplete coverage. Published results are read for comparison only, matched by suite including perturbation, task, episode and seed. Missing shards supply no scores. Compare Base and PRO separately. Differences in outcomes are reported and do not invalidate a run.
