# Optional simulator adapters

The [offline recount](README.md) needs no simulator, model or network. This document covers researchers preparing a separate Linux installation for fresh executions. These release adapters replace the private queue. They have no end-to-end GPU validation in this distribution.

## Licensing and provenance

[weights.tsv](policy/weights.tsv) lists the repository, revision and weight digests for each policy. [files.tsv](policy/files.tsv) contains relative file names, lengths and source object IDs. Weight files, tokenizer data, simulators, scene assets and third-party source trees remain with their upstream providers. Obtain any required access directly from those providers and follow their conditions. AirDive's license covers AirDive code only.

The Pi0.5 repository had no license listed in the recorded metadata. Its recorded directory hash also differs from the retrieval manifest's folder hash. We keep both values separate. A match against the retrieval manifest alone cannot establish that a reassembled Pi0.5 folder is byte-identical to the original folder. The other four recorded directory hashes match the release metadata. The offline checks compare each execution with the **recorded** hash.

## Runtime layout

Choose an absolute, private, writable path for `FIVE_HOME`. Use a short path to fit Unix socket limits and keep generated results outside this source tree. The scripts assume a Linux host, an assigned NVIDIA GPU, EGL, a working `nvidia-smi` and Bash. Keep the policy and simulator environments separate. The package inventories in [policy/versions](policy/versions) document the study environment. Configuring the runtime also requires the external sources and paths below.

| Location under `FIVE_HOME` | External components |
|---|---|
| `env_sim/venv`, `env_sim/LIBERO-plus`, `env_sim/config` | Simulator interpreter, [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) source and assets, and its local LIBERO configuration. See [env/requirements.txt](env/requirements.txt) and [env/env.sh](env/env.sh). |
| `env_rlinf`, `src_rlinf` | RLinf and RPent for π0.5 and the RLinf OpenVLA-OFT checkpoint. The adapter expects the external RPent checkout, LIBERO configuration and compatible OpenVLA package paths. |
| `env_oft`, `src_oft` | Stanford OpenVLA-OFT, its LIBERO dependencies and local configuration. The code revision is pinned in [server_oft.py](policy/server_oft.py). |
| `env_lerobot` | LeRobot and its LIBERO configuration for X-VLA and SmolVLA. |
| `weights/` | One folder per checkpoint, with auxiliary tokenizers as listed in [fetch.py](policy/fetch.py). |

[env_policy.sh](policy/env_policy.sh) gives the exact import paths that the local environments must satisfy. [fetch.py](policy/fetch.py) is an optional network client for separately authorized upstream model files. Invoking it without arguments requests all five models. The offline runner never invokes it. The two compressed manifests under `env/up/` contain only relative file names or file digests. [assets.py](env/assets.py) expects an independently verified local simulator archive.

## One starting state

Only run the following example on a configured host with an allocated free GPU. Set `FIVE_HOME` and `GPU_ID` first. Run from `experiments/five_policies/`. Each worker and its policy server communicate over a local Unix socket. A start includes all three branches.

```sh
python3 -B run/launch.py counted --policy X-VLA --start s0r-v275 --card "$GPU_ID" --workers 1
python3 -B run/compare.py counted --policy X-VLA --start s0r-v275
```

The launcher stores runs under `$FIVE_HOME/data/<phase>/out`. It restricts the repeat phase to the 200 recorded no-step repeats. The comparison rejects missing or dropped rows and mismatched starts or release weight digests. It reports outcome and command differences separately. New simulations may diverge even when the starting configuration matches. Keep fresh results separate from the released rows.
