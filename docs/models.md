# Frozen model registry

AirDive uses three public checkpoints across four inference profiles. The code includes [file sizes and digests](../scripts/models.json) for the pinned revisions. Weights stay local. There is no separate trained AirDive checkpoint.

| Profile | Pinned source | Worker and execution |
|---|---|---|
| `ranker` | [Qwen3.5-4B · 851bf6e](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | [LIBERO text ranking](../airdive_v2/planner.py). One forward pass over four labels. BF16 on CUDA or [FP32 on CPU](../scripts/cpu_transfer.py) with four inference threads. |
| `dojo` | [Qwen3.5-4B · 851bf6e](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | [RoboDojo visual grounding](../scripts/dojo_vlm.py). One BF16 GPU, greedy decoding and a 10 GiB PyTorch allocator cap. The simulator needs additional memory. |
| `vision` | [Qwen2.5-VL-3B-Instruct · 6628554](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3) | [Visual grounding](../airdive/qwen.py) on RoboTwin, RoboCasa365, robosuite, Gym ALOHA and dm_control. BF16 on CUDA or [FP32 for the CPU kitchen fallback](../scripts/cpu_kitchen.py). |
| `plus` | [Qwen3-VL-4B-Instruct-GGUF · 1cd86af](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/tree/1cd86afb9a95c410a6038ab3b40d8b578c892266) | [LIBERO-Plus text ranking](../scripts/plus_local.py). Use `Qwen3VL-4B-Instruct-Q4_K_M.gguf` and a local llama.cpp server. Three CPU threads, four allowed output tokens, one chosen label, no vision projector. |

The pins provide reproducible inputs for new runs. The recorded Plus weight SHA-256 matches this GGUF. The earlier vision trials retained the checkpoint name without a complete per-trial hash list. Treat the vision revision as the reference for reproduction.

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
