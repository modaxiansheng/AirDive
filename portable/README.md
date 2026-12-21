# Portable launcher

[Quick start in Chinese](../docs/quickstart.zh-CN.md) · [Environment and GPU instructions in English](../docs/transfer.md)

Run `python3 -IB docs/AirDive-start.zip offline` from the repository root. Choose `physics` for two simulator resets or `cpu` for three live Qwen episodes. Both require uv and Mesa. Use `--root /path/to/a/dedicated/directory` to set the source and cache location. The default is `./AirDive-run`. Permissions and file hashes in the frozen tree are checked before execution. Use a private directory. Do not reuse another person's environment.

The ZIP includes `start_entry.py` as `__main__.py`, the two adjacent modules, the project LICENSE, and [task files with attribution](https://www.modelscope.ai/models/songziying/AirDive/resolve/master/assets/README.md). Python extracts only the two modules and task ZIP to a temporary directory. The runner validates a separate 707-file snapshot at [1fd6bab](https://github.com/modaxiansheng/AirDive/commit/1fd6babc7661ca0da70062eea1940bc1ed7bcd6b). This avoids silently switching the benchmark code when the documentation changes.

The source ZIP and simulator archives are fetched only if missing. The default order is GitHub then ModelScope. Use `--mirror-first` to reverse it. Source files, modes and simulator archives have fixed digests. The model reader uses the upstream ModelScope endpoint, the project mirror and Hugging Face in order. Python dependencies are installed from the hash-locked Linux lists in the source. Cache completed files across runs. An incomplete file must be downloaded again. Virtual environments are specific to the destination machine.

Inspect the bundled code without executing it with `unzip -p docs/AirDive-start.zip quickstart.py`. Run `python3 -m pytest -q tests/test_portable.py` to verify the released bytes and check that a modified tree is left intact.
