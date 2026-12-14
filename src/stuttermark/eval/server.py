"""Shared vLLM servers: long-running OpenAI-compatible servers that many CPU-only eval jobs query concurrently.

A server pool serves one base (a hub model, optionally with an adapter merged) as BF16 text-only weights, from any
number of replica jobs (e.g. a few on a priority partition plus preemptible ones). Each replica records its address in
`<registry_dir>/<name>/<job id>.json`. A client spreads its requests over every ready replica (fewest in flight
first), fails over when one dies, picks up new replicas within a minute, and submits
`scripts/shell/vllm_server.sbatch` when no replica job for that base is alive.
Sizing, engine options and Slurm profiles live in a server config (`configs/servers/*.yaml`); the base comes from the
client. With `adapters: merged`, eval adapters are merged into the served weights (one pool per adapter); with
`adapters: lora`, they are loaded at runtime as LoRAs on top of the base.
"""

import fcntl
import json
import resource
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import httpx
import yaml
from transformers import AutoConfig, GenerationConfig

from stuttermark.eval.decoding import SAMPLING_DEFAULTS
from stuttermark.eval.generation import _prompt, trim_at_stop
from stuttermark.utils.resume import adapter_revision, digest

REPO = Path(__file__).resolve().parents[3]
SERVER_SBATCH = REPO / "scripts/shell/vllm_server.sbatch"
SERVER_KEYS = {
    "vllm_python", "merged_cache", "registry_dir", "adapters", "max_model_len", "max_num_seqs",
    "gpu_memory_utilization", "lora", "speculative", "engine_args", "idle_minutes", "start_timeout_minutes",
    "concurrency", "max_inflight", "request_retries", "profiles",
}
LORA_KEYS = {"max_rank", "max_loras", "max_cpu_loras"}
PROFILE_KEYS = {"sbatch_args", "tensor_parallel_size"}
OPTIONAL_PROFILE_KEYS = {"max_num_seqs"}
# squeue states of a job that may still serve; anything else (or an unknown job) means submit a new server.
ALIVE_STATES = {"PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD",
                "RESIZING", "SUSPENDED"}
REFRESH_SECONDS = 60  # how often a client re-reads the registry for new or restarted replicas


def load_server_config(path: str | Path) -> dict:
    """Server config with every key present, no unknown ones, and a `default` Slurm profile."""
    cfg = yaml.safe_load(Path(path).read_text())
    if set(cfg) != SERVER_KEYS:
        raise ValueError(f"{path}: missing {sorted(SERVER_KEYS - set(cfg))}, unknown {sorted(set(cfg) - SERVER_KEYS)}")
    if cfg["adapters"] not in ("lora", "merged"):
        raise ValueError(f"{path}: adapters must be lora or merged, got {cfg['adapters']!r}")
    if cfg["adapters"] == "lora" and not cfg["lora"]:
        raise ValueError(f"{path}: adapters: lora needs lora settings")
    if cfg["lora"] and set(cfg["lora"]) != LORA_KEYS:
        raise ValueError(f"{path}: lora needs exactly {sorted(LORA_KEYS)}")
    if "default" not in cfg["profiles"] or any(
        not PROFILE_KEYS <= set(p) <= PROFILE_KEYS | OPTIONAL_PROFILE_KEYS for p in cfg["profiles"].values()
    ):
        raise ValueError(
            f"{path}: profiles need a default and keys {sorted(PROFILE_KEYS)}; "
            f"optional keys: {sorted(OPTIONAL_PROFILE_KEYS)}"
        )
    return cfg


def base_identity(hub_id: str, fingerprint: str | Path | None) -> list:
    """What the server's weights are: hub model and revision, merged adapter revision, dtype (the export cache key)."""
    return [hub_id, AutoConfig.from_pretrained(hub_id)._commit_hash, adapter_revision(fingerprint), "torch.bfloat16"]


def server_name(config_path: str | Path, identity: list) -> str:
    """Registry name: server config stem plus a hash of the base identity."""
    return f"{Path(config_path).stem}-{digest(identity)[:10]}"


def hub_stop_ids(hub_id: str) -> list[int]:
    """End-of-sequence ids Transformers `generate` stops on (the model config's when the hub has no generation config)."""
    try:
        eos = GenerationConfig.from_pretrained(hub_id).eos_token_id
    except OSError:
        eos = GenerationConfig.from_model_config(AutoConfig.from_pretrained(hub_id)).eos_token_id
    return [] if eos is None else eos if isinstance(eos, list) else [eos]


def sampling_fields(decoding: dict | None) -> dict:
    """Request sampling fields: greedy unless `decoding` samples.

    Accepts `decoding_config` output (knobs + seed), lm-eval kwargs (`do_sample` + knobs + seed) and lm-eval greedy
    kwargs (`do_sample: false`, `temperature: 0`). Greedy sets every knob to its neutral value, so the server's
    defaults never apply.
    """
    spec = dict(decoding or {})
    sampled = spec.pop("do_sample", "seed" in spec)
    if sampled:
        if set(spec) != {*SAMPLING_DEFAULTS, "seed"}:
            raise ValueError(f"unsupported server decoding parameters: {decoding}")
        return spec
    if set(spec) - {"temperature"} or spec.get("temperature", 0) not in (0, 1, None):
        raise ValueError(f"unsupported server decoding parameters: {decoding}")
    return {**SAMPLING_DEFAULTS, "temperature": 0.0}


def job_alive(job_id: str) -> bool:
    """True while Slurm still knows the job in a state that may serve (pending, running, requeued)."""
    result = subprocess.run(["squeue", "-h", "-j", str(job_id), "-o", "%T"], capture_output=True, text=True)
    if result.returncode != 0:
        # A purged job is "Invalid job id"; any other squeue failure is transient, so keep waiting on the job.
        return "Invalid job id" not in result.stderr
    return result.stdout.strip() in ALIVE_STATES


def read_record(path: Path) -> dict:
    """Registry record, or {} when it does not exist."""
    return json.loads(path.read_text()) if path.is_file() else {}


def write_record(path: Path, record: dict) -> None:
    """Atomically replace the registry record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{time.time_ns()}.tmp")
    temp.write_text(json.dumps(record, indent=2))
    temp.replace(path)


def replica_paths(directory: Path) -> list[Path]:
    """Replica records of one server pool."""
    return sorted(directory.glob("*.json"))


@contextmanager
def file_lock(path: Path):
    """Exclusive lock shared by clients and servers for one registry name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def raise_open_files_limit() -> None:
    """Lift the soft open-file limit to the hard one: every request in flight holds a socket."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = 65536 if hard == resource.RLIM_INFINITY else hard
    if soft != resource.RLIM_INFINITY and soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))


class Replica:
    """One ready server job as one client sees it: address, start time, loaded adapters, requests in flight."""

    def __init__(self, url: str, started):
        self.url = url
        self.started = started
        self.loras: set[str] = set()
        self.inflight = 0
        self.assigned = 0  # requests sent so far; breaks ties so idle replicas share the load round-robin
        self.lock = threading.Lock()


class ServerClient:
    """Completions from the replicas serving one base; launches a server when none is alive and fails over."""

    def __init__(self, config_path: str | Path, hub_id: str, fingerprint: str | Path | None = None, *, transport=None):
        self.config_path = Path(config_path).resolve()
        self.cfg = load_server_config(config_path)
        self.hub_id = hub_id
        self.fingerprint = None if fingerprint is None else str(Path(fingerprint).resolve())
        self.identity = base_identity(hub_id, fingerprint)
        self.name = server_name(config_path, self.identity)
        registry = Path(self.cfg["registry_dir"])
        self.replica_dir = registry / self.name
        self.lock_path = registry / f"{self.name}.lock"
        self.stop_token_ids = hub_stop_ids(hub_id)
        raise_open_files_limit()
        # A saturated replica accepts connections slowly; waiting beats failing over (a retry would queue again).
        self.http = httpx.Client(transport=transport, timeout=httpx.Timeout(300.0, read=None),
                                 limits=httpx.Limits(max_connections=None, max_keepalive_connections=1024))
        self.replicas: dict[str, Replica] = {}
        self.cond = threading.Condition()
        self.refreshed = None

    def journal_identity(self, adapter: str | Path | None) -> list:
        """Backend identity for journal keys: engine, server environment, base weights, adapter revision."""
        return ["vllm-server-v1", self.cfg["vllm_python"], self.identity, adapter_revision(adapter)]

    def _healthy(self, url: str) -> bool:
        try:
            return self.http.get(f"{url}/health", timeout=60).status_code == 200
        except httpx.TransportError:
            return False

    def submit(self, profile: str = "default") -> str:
        """Submit one replica job under a Slurm profile of the server config; returns its job id."""
        settings = self.cfg["profiles"][profile]
        export = {"PROJECT": REPO, "SERVER_CONFIG": self.config_path, "HUB_ID": self.hub_id,
                  "FINGERPRINT": self.fingerprint or "", "PROFILE": profile}
        command = ["sbatch", "--parsable", f"--job-name=sm-vllm-{self.name}", *settings["sbatch_args"],
                   "--export=ALL," + ",".join(f"{k}={v}" for k, v in export.items()), str(SERVER_SBATCH)]
        job_id = subprocess.run(command, capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()
        job_id = job_id.split(";")[0]
        write_record(self.replica_dir / f"{job_id}.json", {
            "name": self.name, "identity": self.identity, "job_id": job_id, "profile": profile,
            "status": "submitted", "url": None, "submitted": time.time(),
        })
        print(f"submitted server {self.name} replica as job {job_id} ({profile})", flush=True)
        return job_id

    def alive(self, profile: str | None = None) -> list[dict]:
        """Records of replicas that serve or may still serve (healthy, or a live job); others are removed."""
        expected = json.loads(json.dumps(self.identity))
        out = []
        for path in replica_paths(self.replica_dir):
            record = read_record(path)
            if record["identity"] != expected:
                raise RuntimeError(f"{path} serves {record['identity']}, expected {self.identity}")
            if (record.get("url") and self._healthy(record["url"])) or job_alive(record["job_id"]):
                if profile is None or record.get("profile") == profile:
                    out.append(record)
            else:
                path.unlink()
        return out

    def ensure(self) -> list[dict]:
        """Alive replica records, after submitting a default-profile server when there are none."""
        with file_lock(self.lock_path):
            alive = self.alive()
            if not alive:
                self.submit()
                alive = self.alive()
            return alive

    def scale(self, profile: str, replicas: int) -> list[str]:
        """Top up the replicas alive under `profile` to `replicas` jobs; returns the new job ids."""
        with file_lock(self.lock_path):
            missing = replicas - len(self.alive(profile))
            return [self.submit(profile) for _ in range(missing)]

    def _refresh(self) -> None:
        """Track the registry's ready replicas; known ones keep their state, new or restarted ones are health-checked."""
        live = {}
        for path in replica_paths(self.replica_dir):
            record = read_record(path)
            url = record.get("url")
            if not url or record.get("status") != "ready":
                continue
            known = self.replicas.get(url)
            if known is not None and known.started == record.get("started"):
                live[url] = known
            elif self._healthy(url):
                live[url] = Replica(url, record.get("started"))
        self.replicas = live
        self.refreshed = time.monotonic()

    def _acquire(self) -> Replica:
        """A ready replica with room for one more of this client's requests (fewest in flight, then fewest sent)."""
        deadline = None
        with self.cond:
            while True:
                if not self.replicas or self.refreshed is None or time.monotonic() - self.refreshed > REFRESH_SECONDS:
                    self._refresh()
                free = [r for r in self.replicas.values() if r.inflight < self.cfg["concurrency"]]
                if free:
                    replica = min(free, key=lambda r: (r.inflight, r.assigned))
                    replica.inflight += 1
                    replica.assigned += 1
                    return replica
                if self.replicas:
                    self.cond.wait(30)
                    continue
                deadline = deadline or time.monotonic() + 60 * self.cfg["start_timeout_minutes"]
                if time.monotonic() > deadline:
                    raise TimeoutError(f"no replica of server {self.name} became ready in time")
                self.ensure()
                self.cond.wait(30)

    def _release(self, replica: Replica) -> None:
        with self.cond:
            replica.inflight -= 1
            self.cond.notify()

    def _drop(self, replica: Replica) -> None:
        """Stop using a failing replica; the next registry refresh re-adds it if it is (again) healthy."""
        with self.cond:
            if self.replicas.get(replica.url) is replica:
                del self.replicas[replica.url]
            self.cond.notify_all()

    def _model(self, replica: Replica, adapter: str | Path | None) -> str:
        """Served model name for `adapter`, loading it into the replica on first use."""
        if adapter is None:
            return "base"
        name = "lora-" + digest(adapter_revision(adapter))[:16]
        with replica.lock:
            if name not in replica.loras:
                r = self.http.post(f"{replica.url}/v1/load_lora_adapter",
                                   json={"lora_name": name, "lora_path": str(Path(adapter).resolve())})
                if "already been loaded" not in r.text:
                    r.raise_for_status()
                replica.loras.add(name)
        return name

    def _complete(self, body: dict, adapter) -> dict:
        """Retry failures and retain token IDs and completion provenance for successful requests."""
        for attempt in range(self.cfg["request_retries"] + 1):
            replica = self._acquire()
            model = None
            try:
                model = self._model(replica, adapter)
                r = self.http.post(f"{replica.url}/v1/completions", json={**body, "model": model})
                r.raise_for_status()
                response = r.json()
                choice = response["choices"][0]
                ids, reason = choice["token_ids"], choice["finish_reason"]
                # Shutdown can return an HTTP 200 with an abort reason and either partial or no tokens.
                # A real immediate EOS still has a token id, even if its decoded reply is empty.
                budget = body["max_tokens"]
                if (reason == "stop" and (ids or budget == 0)) or (reason == "length" and len(ids) == budget):
                    return {"ids": ids, "truncated": reason == "length", "finish_reason": reason,
                            "replica": replica.url, "request_id": response["id"], "completed_at": time.time()}
                error = f"invalid completion (id={response['id']}, finish_reason={reason!r}, tokens={len(ids)}/{budget})"
                self._drop(replica)
            except httpx.TransportError as e:
                error = repr(e)
                self._drop(replica)
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                # 404: adapter unknown to the replica; 5xx: server trouble. Other errors are the request's fault.
                if status != 404 and status < 500:
                    raise RuntimeError(f"server {self.name} rejected request: {status} {e.response.text}") from e
                if status == 404 and model is not None:
                    with replica.lock:
                        replica.loras.discard(model)
                else:
                    self._drop(replica)
                error = f"{status} {e.response.text[:200]}"
            finally:
                self._release(replica)
            print(f"server {self.name} at {replica.url}: attempt {attempt + 1} failed ({error})", flush=True)
            time.sleep(min(60, 2**attempt))
        raise RuntimeError(f"server {self.name}: request failed after {self.cfg['request_retries'] + 1} attempts")

    def generate(self, prompts: list[list[int]], budget: int, *, adapter=None, decoding: dict | None = None,
                 stop: list[str] = (), stop_token_ids: list[int] | None = None, done=None) -> list[dict]:
        """One completion per prompt (token ids), up to `max_inflight` at once; `done(i, result)` runs as each finishes."""
        if not prompts:
            return []
        body = {"max_tokens": budget, **sampling_fields(decoding), "stop": list(stop),
                "stop_token_ids": self.stop_token_ids if stop_token_ids is None else stop_token_ids,
                "include_stop_str_in_output": True, "return_token_ids": True}
        out = [None] * len(prompts)
        with ThreadPoolExecutor(min(self.cfg["max_inflight"], len(prompts))) as pool:
            futures = {pool.submit(self._complete, {**body, "prompt": ids}, adapter): i for i, ids in enumerate(prompts)}
            for future in as_completed(futures):
                i = futures[future]
                out[i] = future.result()
                if done is not None:
                    done(i, out[i])
        return out


def condition_client(config_path: str | Path, hub_id: str, adapter) -> tuple[ServerClient, str | Path | None]:
    """(client, adapter to send per request) for an eval adapter under the server config's `adapters` mode.

    merged: the pool's weights have the adapter merged in (exported like `--vllm-cache`), requests use the base name.
    lora: the hub base pool, with the adapter loaded at runtime.
    """
    if load_server_config(config_path)["adapters"] == "merged":
        return ServerClient(config_path, hub_id, adapter), None
    return ServerClient(config_path, hub_id), adapter


def prompt_ids(tokenizer, users: list, template_kwargs: dict | None = None) -> list[list[int]]:
    """Chat-templated prompt token ids, exactly as `generate_batch` builds them (call from one thread at a time)."""
    return [tokenizer(_prompt(tokenizer, u, template_kwargs), add_special_tokens=False)["input_ids"] for u in users]


def generate_replies(client: ServerClient, tokenizer, prompts: list[list[int]], budget: int, *, adapter=None,
                     journal=None, decoding: dict | None = None) -> list[dict]:
    """Server counterpart of `generate_batch`: reply, n_content and truncated per prompt, journaled per request.

    `prompts` come from `prompt_ids`. `truncated` is finish_reason == "length". The journal must be keyed by
    `client.journal_identity(adapter)`; decoding settings and seed join every request key.
    """
    keys = [[ids, budget, decoding] for ids in prompts]
    out = [journal.get(k) if journal else None for k in keys]
    todo = [i for i, o in enumerate(out) if o is None]
    special = set(tokenizer.all_special_ids)
    stops = set(client.stop_token_ids)

    def record(j, result):
        i = todo[j]
        ids = trim_at_stop(result["ids"], stops)
        out[i] = {"reply": tokenizer.decode(ids, skip_special_tokens=True),
                  "n_content": sum(t not in special for t in ids), "truncated": result["truncated"],
                  "finish_reason": result["finish_reason"], "replica": result["replica"],
                  "request_id": result["request_id"], "completed_at": result["completed_at"]}
        if journal:
            journal.put(keys[i], out[i])

    client.generate([prompts[i] for i in todo], budget, adapter=adapter, decoding=decoding, done=record)
    return out


class ServerGenerate:
    """`TruncationHFLM.external_generate` that sends lm-eval requests to the shared server under one adapter."""

    def __init__(self, client: ServerClient, adapter):
        self.client = client
        self.adapter = adapter

    def __call__(self, prompts, budget, stop, eos, decoding, done=None):
        """Replies for lm-eval requests; `done(i, reply)` runs as each finishes, so the caller can journal it."""
        eos = [] if eos is None else eos if isinstance(eos, list) else [eos]

        def shaped(result):
            return {**result, "engine": "server"}

        results = self.client.generate(prompts, budget, adapter=self.adapter, decoding=decoding,
                                       stop=[s for s in stop if s], stop_token_ids=eos,
                                       done=None if done is None else lambda i, r: done(i, shaped(r)))
        return [shaped(r) for r in results]

    def close(self):
        """Nothing to release; the server outlives the client."""
