# Frozen model registry

AirDive uses three public checkpoints across four inference profiles. The code includes [file sizes and digests](../scripts/models.json) for the pinned revisions. Weights stay local. There is no separate trained AirDive checkpoint.

| Profile | Pinned source | Worker and execution |
|---|---|---|
| `ranker` | [Qwen3.5-4B · 851bf6e](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | [LIBERO text ranking](../airdive_v2/planner.py). One forward pass over four labels. BF16 on CUDA or [FP32 on CPU](../scripts/cpu_transfer.py) with four inference threads. |
| `dojo` | [Qwen3.5-4B · 851bf6e](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | [RoboDojo visual grounding](../scripts/dojo_vlm.py). One BF16 GPU, greedy decoding and a 10 GiB PyTorch allocator cap. The simulator needs additional memory. |
| `vision` | [Qwen2.5-VL-3B-Instruct · 6628554](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3) | [Visual grounding](../airdive/qwen.py) on RoboTwin, RoboCasa365, robosuite, Gym ALOHA and dm_control. BF16 on CUDA or [FP32 for the CPU kitchen fallback](../scripts/cpu_kitchen.py). |
| `plus` | [Qwen3-VL-4B-Instruct-GGUF · 1cd86af](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/tree/1cd86afb9a95c410a6038ab3b40d8b578c892266) | [LIBERO-Plus text ranking](../scripts/plus_local.py). Use `Qwen3VL-4B-Instruct-Q4_K_M.gguf` and a local llama.cpp server. Three CPU threads, four allowed output tokens, one chosen label, no vision projector. |

The pins provide reproducible inputs for new runs. The recorded Plus weight SHA-256 matches this GGUF. The earlier vision trials retained the checkpoint name without a complete per-trial hash list. Treat the vision revision as the reference for reproduction.

## ModelScope downloads

The [AirDive mirror](https://modelscope.ai/models/songziying/AirDive) includes all 23 files in the registry, three license and notice pairs, and one optional vision projector for Plus. The full 30-file snapshot is 20,197,202,185 bytes. The evaluated Plus path uses text only. Keep the upstream terms with their weights, including the research-only conditions on the vision profile.

From a fresh checkout, use the standalone [ModelScope downloader](../get_weights.py). It works with Python 3.10+ and a filesystem with hard-link support. The default preview makes no network requests. All files have independent SHA-256 checks. Pass the same cache root to env/rebuild.sh and the downloader when using a custom location.

```bash
python3 -IBS get_weights.py all
python3 -IBS get_weights.py ranker --download
python3 -IBS get_weights.py ranker --verify
bash env/rebuild.sh cpu
```

Replace ranker with all to retrieve or verify the entire snapshot. The default output is runtime/transfer/weights. The two Qwen3.5 profiles share one copy. The script will reuse matching files and refuse to replace an existing mismatched file.

[Source snapshot 1fd6babc](https://github.com/modaxiansheng/AirDive/tree/1fd6babc7661ca0da70062eea1940bc1ed7bcd6b) is the exact source of AirDive-policy.zip. The ZIP contains the policies and full results. The standalone mirror downloader is available alongside it. [Clean Ubuntu simulation check](https://github.com/modaxiansheng/AirDive/actions/runs/50731304521) · [Offline score audit](https://github.com/modaxiansheng/AirDive/actions/runs/50731304561).

## Download the pinned files

The downloader uses Python 3.10+ and the standard library. Start in the project root. The preview prints the upstream revisions, byte counts and destinations without writing files or opening a connection.

```bash
python3 -m scripts.fetch_models ranker dojo vision plus --output ./weights --plan
python3 -m scripts.fetch_models ranker --output ./weights --download
```

Choose the profiles you need. To download all three checkpoints, use the first command with `--download` in place of `--plan`. The 23 pinned files total 19,360,990,790 bytes. The ranker and Dojo share `weights/Qwen3.5-4B`. Vision uses `weights/vision`. Plus uses `weights/plus/Qwen3VL-4B-Instruct-Q4_K_M.gguf`. Use a trusted local directory on a filesystem with hard-link support. A second run verifies existing files and resumes incomplete `.part` files where the host supports byte ranges. The downloader checks each digest before making a file available and runs the full offline verifier at the end. If a digest differs, inspect the named file and move it aside before retrying.

The upstream [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) and [Qwen3-VL GGUF](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF) model cards list Apache 2.0. The vision profile uses the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/LICENSE), which requires a separate license for commercial use.

The [fixed-program RoboDojo study](lean-fixed.md) uses an external segmentation provider. For [Meta SAM 3](https://huggingface.co/facebook/sam3), review the [SAM License](https://huggingface.co/facebook/sam3/blob/main/LICENSE) and request access through Meta's model page. The four Qwen profiles do not download SAM 3. See the fixed-program instructions for the local checkpoint interface.

## Verify files offline

Use a trusted checkpoint directory with the listed configuration, tokenizer, processor and safetensors files for each Transformers model. For Plus, pass the single GGUF file. The checker uses Python's standard library and makes no network requests. It can run before installing a simulator.

```sh
python -m scripts.model_check --list
python -m scripts.model_check ranker --weights "$QWEN35_DIR" --full
python -m scripts.model_check dojo --weights "$QWEN35_DIR"
python -m scripts.model_check vision --weights "$QWEN25_DIR" --full
python -m scripts.model_check plus --weights "$GGUF" --full
```

The default check verifies metadata against its recorded Git blob ID or SHA-256 and checks weight file lengths. The JSON field `size_only` lists weights that have not been hashed. Add `--full` to read the weights in 4 MiB blocks and compare every listed digest. A missing file, size mismatch or digest mismatch exits with status 2. Extra files outside the manifest are ignored. Use a clean model directory. This check covers the listed checkpoint files only. It does not start the worker or test CUDA, the renderer or the llama.cpp executable.

## Select a worker

Use Python 3.11 or later for the ranking worker. Install just one of `.[planner]`, `.[dojo]` and `.[model]` per model environment. The respective Transformers versions are 5.27.1, 5.10.4 and 4.51.3. See [setup](setup.md) for simulator dependencies and [RoboDojo](robodojo.md) for renderer options. The workers load local safetensors and disable gradients. Plus uses a loopback-only server with weight and executable digests in its startup record.

Keep offline mode active when running the workers directly.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -m scripts.eval base40 --dry-run --weights "$QWEN35_DIR" --model-python "$PLANNER_PYTHON"
python -m scripts.eval plus280 --dry-run --weights "$GGUF" --llama-server "$LLAMA_SERVER"
```

Record the checkpoint report, launch command, worker versions, code revision and hardware with each experiment. The timing and observation protocols differ by suite. See [evaluation](evaluation.md) for the full commands.
