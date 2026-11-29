"""Model Harbor: local Hugging Face model browser and downloader."""
from flask import Flask, jsonify, request, send_from_directory
from pathlib import Path
from urllib.parse import quote
import os
import json
import re
import threading
import uuid
import requests

ROOT = Path(__file__).resolve().parent
SETTINGS_FILE = ROOT / "settings.json"
app = Flask(__name__, static_folder=None)
JOBS = {}
LOCK = threading.Lock()
HEADERS = {"User-Agent": "ModelHarbor/1.0"}


def read_settings():
    try:
        data = SETTINGS_FILE.read_text(encoding="utf-8")
        settings = json.loads(data)
        return settings if isinstance(settings, dict) else {}
    except (OSError, ValueError):
        return {}


def saved_token():
    return str(read_settings().get("hf_token", ""))


def write_settings(settings):
    temporary = SETTINGS_FILE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    temporary.replace(SETTINGS_FILE)


def hf_get(url, token):
    headers = dict(HEADERS)
    if token:
        headers["Authorization"] = "Bearer " + token
    response = requests.get(url, headers=headers, timeout=(15, 90))
    response.raise_for_status()
    return response


def recommended_transformers_files(repo, revision, files, token):
    """Return a complete Transformers file set, following the shard index when present."""
    by_path = {item["path"]: item for item in files}
    indexes = [name for name in by_path if name.endswith(".safetensors.index.json")]
    if not indexes:
        indexes = [name for name in by_path if name.endswith(".index.json")]
    shard_paths = set()
    if indexes:
        index_path = indexes[0]
        url = f"https://huggingface.co/{repo}/resolve/{quote(revision, safe='')}/{quote(index_path, safe='/')}"
        try:
            weight_map = hf_get(url, token).json().get("weight_map", {})
            shard_paths.update(weight_map.values())
        except (requests.RequestException, ValueError):
            pass
    if not shard_paths:
        shard_paths.update(name for name in by_path if re.search(r"-\d{5}-of-\d{5}\.(safetensors|bin)$", name))
    support_names = {
        "config.json", "generation_config.json", "model.safetensors.index.json",
        "pytorch_model.bin.index.json", "chat_template.jinja", "special_tokens_map.json",
        "added_tokens.json", "preprocessor_config.json", "processor_config.json",
    }
    prefixes = ("tokenizer", "processor", "image_processor", "video_preprocessor")
    suffixes = (".model", ".tiktoken")
    recommended = []
    for name, item in by_path.items():
        leaf = Path(name).name.lower()
        if name in shard_paths or name in indexes or leaf in support_names:
            recommended.append(item)
        elif leaf.startswith(prefixes) or leaf.endswith(suffixes) or leaf.startswith("vocab.") or leaf == "merges.txt":
            recommended.append(item)
    return recommended


@app.get("/")
def home():
    return send_from_directory(ROOT, "index.html")


@app.get("/<path:filename>")
def static_file(filename):
    if filename not in {"app.js", "style.css"}:
        return "Not found", 404
    return send_from_directory(ROOT, filename)


@app.get("/api/settings")
def settings():
    return jsonify(default_directory=str((ROOT / "models").resolve()), has_hf_token=bool(saved_token()))


@app.put("/api/settings")
def save_settings():
    data = request.get_json(force=True)
    token = data.get("hf_token", "")
    if not isinstance(token, str):
        return jsonify(error="Invalid Hugging Face token."), 400
    settings = read_settings()
    if token.strip():
        settings["hf_token"] = token.strip()
    else:
        settings.pop("hf_token", None)
    try:
        if settings:
            write_settings(settings)
        elif SETTINGS_FILE.exists():
            SETTINGS_FILE.unlink()
    except OSError:
        return jsonify(error="Could not save settings.json. Check that the app folder is writable."), 500
    return jsonify(has_hf_token=bool(settings.get("hf_token")))


@app.get("/api/model")
def model_info():
    repo = request.args.get("repo", "").strip()
    revision = request.args.get("revision", "main").strip() or "main"
    token = request.headers.get("X-HF-Token", "") or saved_token()
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        return jsonify(error="Enter a model repository like Qwen/Qwen3-8B."), 400
    base = "https://huggingface.co/api/models/" + repo
    try:
        info = hf_get(base, token).json()
        tree = hf_get(base + "/tree/" + quote(revision, safe="") + "?recursive=true&expand=false", token).json()
        refs = hf_get(base + "/refs", token).json()
        files = [{"path": f.get("path", ""), "size": f.get("size", 0)} for f in tree if f.get("type") == "file"]
        recommended = recommended_transformers_files(repo, revision, files, token)
        return jsonify(repo=repo, revision=revision, files=files, refs=refs,
                       downloads=info.get("downloads", 0), likes=info.get("likes", 0),
                       pipeline_tag=info.get("pipeline_tag"),
                       recommended_transformers_files=recommended)
    except requests.HTTPError as exc:
        message = "Model not found or access denied. Check the URL and your token."
        try:
            message = exc.response.json().get("error", message)
        except (ValueError, AttributeError):
            pass
        return jsonify(error=message), exc.response.status_code if exc.response is not None else 502
    except requests.RequestException as exc:
        return jsonify(error=f"Could not reach Hugging Face: {exc}"), 502


@app.get("/api/jobs")
def jobs():
    with LOCK:
        return jsonify(jobs=list(JOBS.values()))


@app.post("/api/download")
def start_download():
    data = request.get_json(force=True)
    repo, revision = data.get("repo", ""), data.get("revision", "main")
    files = data.get("files", [])
    directory = data.get("directory", "").strip() or str((ROOT / "models").resolve())
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        return jsonify(error="Invalid model repository."), 400
    if not files:
        return jsonify(error="Choose at least one file."), 400
    job_id = uuid.uuid4().hex[:10]
    job = {"id": job_id, "repo": repo, "revision": revision, "directory": directory,
           "files": len(files), "done": 0, "status": "queued", "current": "", "error": ""}
    with LOCK:
        JOBS[job_id] = job
    thread = threading.Thread(target=download_files,
                              args=(job_id, repo, revision, data.get("token", "") or saved_token(), Path(directory), files),
                              daemon=True)
    thread.start()
    return jsonify(job=job)


def download_files(job_id, repo, revision, token, destination, files):
    with LOCK:
        JOBS[job_id]["status"] = "downloading"
    try:
        for item in files:
            relative = Path(item.get("path", ""))
            if not relative.parts or relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid file path received from model repository.")
            target = destination / repo / revision / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{repo}/resolve/{quote(revision, safe='')}/{quote(item['path'], safe='/')}?download=true"
            headers = dict(HEADERS)
            if token:
                headers["Authorization"] = "Bearer " + token
            with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                with LOCK:
                    JOBS[job_id]["current"] = item["path"]
                    JOBS[job_id]["current_bytes"] = 0
                    JOBS[job_id]["total_bytes"] = int(response.headers.get("content-length", 0))
                with target.open("wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            output.write(chunk)
                            with LOCK:
                                JOBS[job_id]["current_bytes"] += len(chunk)
            with LOCK:
                JOBS[job_id]["done"] += 1
        with LOCK:
            JOBS[job_id]["status"] = "complete"
    except Exception as exc:
        with LOCK:
            JOBS[job_id]["status"] = "error"
            JOBS[job_id]["error"] = str(exc)


if __name__ == "__main__":
    import webbrowser
    from werkzeug.serving import make_server

    requested_port = int(os.environ.get("MODEL_HARBOR_PORT", "8765"))
    ports_to_try = list(dict.fromkeys((requested_port, 8766, 8767, 5000, 8000, 8080, 0)))
    server = None
    bind_errors = []
    for candidate_port in ports_to_try:
        try:
            server = make_server("127.0.0.1", candidate_port, app, threaded=True)
            break
        except OSError as exc:
            bind_errors.append(f"{candidate_port or 'automatic port'}: {exc}")
            if candidate_port == requested_port:
                print(f"Port {requested_port} is unavailable; trying other local ports.")
    if server is None:
        details = "\n".join(bind_errors)
        raise SystemExit(
            "Model Harbor could not open a local web server on 127.0.0.1. "
            "Windows or security software may be blocking local server apps. "
            "Try allowing Python through your security software, then restart.\n" + details
        )
    port = server.server_port
    url = f"http://127.0.0.1:{port}"
    print(f"Model Harbor is ready at {url} - press Ctrl+C to stop")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
