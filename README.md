# Model Harbor

A local Python web app focused on finding and downloading large language models (LLMs) from Hugging Face. The Windows and Linux launch scripts create a project-local `.venv` when needed, install the required packages into it, and reuse it on later launches.

## Start

- Windows: double-click `start_windows.bat`.
- Debian / Ubuntu: run `sh ./start_linux.sh`.

Python 3 must be installed. On minimal Debian installations, install the `python3-venv` package first. The first launch needs internet access to populate the virtual environment.

The app opens at http://127.0.0.1:8765 when that port is available. If it is blocked or already in use, Model Harbor selects an available local port and prints the address in the terminal. By default, models are saved in the project's `models/` folder, organized as `owner/repository/revision/`. The `models/` directory is listed in `.gitignore` so downloaded model files are excluded from Git. Change the save location in the app to use another folder. Stop the app with Ctrl+C.

## Use

Paste a Hugging Face model URL or `owner/repository`, choose a branch/tag, and filter for GGUF (llama.cpp, LM Studio, Ollama), Safetensors (Transformers/PyTorch), or other files. Compare GGUF quantizations, select files and download. Public repositories work without a token; private or gated repositories need a read-only Hugging Face token. Add the token from the button in the app; it is saved in the project-local `settings.json` and used by the local app for Hugging Face requests. This file is listed in `.gitignore` and is not committed to Git. Use “Forget saved token” to remove it.

For sharded Transformers checkpoints, the app reads the repository's weight index and offers one complete download set containing the indexed weight shards and common model, processor, and tokenizer files. Selecting an individual weight shard also selects the full indexed set. Large checkpoints can require hundreds of gigabytes of disk space. The app hides loose Safetensors shards in the Recommended view to avoid incomplete downloads.

For GGUF, choose a quantized model file. Safetensors repositories may have multiple weight shards; select the shards and supporting config/tokenizer files for Transformers. Downloads run one file at a time and currently do not resume partial files. Edit the save-location path to choose another destination; Browse prompts for an absolute path.

Model Harbor is a local downloader, not a model runtime. It binds only to 127.0.0.1.
