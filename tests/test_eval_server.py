"""Shared-server client: request building, token counts, truncation, journal identity, restarts (server mocked)."""

import importlib.util
import json
import sys
from pathlib import Path

import httpx
import pytest
import yaml

from stuttermark.eval import server
from stuttermark.eval.decoding import decoding_config
from stuttermark.utils.resume import Journal

STOP = 99


class Tokenizer:
    """Chat template and ids that are easy to read back: one id per character, 99 is the only special token."""

    all_special_ids = [STOP]

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        return f"<{messages[-1]['content']}{'/nothink' if kwargs.get('enable_thinking') is False else ''}>"

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens):
        return "".join("#" if i == STOP else chr(i) for i in ids if not (skip_special_tokens and i == STOP))


class Server:
    """Mock vLLM server: health, runtime LoRA loading, and completions from a reply table keyed by prompt."""

    def __init__(self, replies=None):
        self.replies = replies or {}
        self.completions = []
        self.loads = []
        self.down = 0  # number of completion calls to fail with a connection error
        self.dead = set()  # hosts that refuse every connection

    def __call__(self, request):
        body = json.loads(request.content) if request.content else None
        if request.url.host in self.dead:
            raise httpx.ConnectError("host down", request=request)
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/v1/load_lora_adapter":
            self.loads.append((request.url.host, body))
            return httpx.Response(200, text="ok")
        if self.down:
            self.down -= 1
            raise httpx.ConnectError("server gone", request=request)
        self.completions.append({**body, "host": request.url.host})
        ids, reason = self.replies.get(tuple(body["prompt"]), ([ord("o"), ord("k"), STOP], "stop"))
        return httpx.Response(200, json={"id": "cmpl-" + str(len(self.completions)),
                                        "choices": [{"token_ids": ids, "finish_reason": reason, "text": ""}]})


def server_config(tmp_path, adapters="lora"):
    keys = dict.fromkeys(server.SERVER_KEYS, 1) | {
        "vllm_python": "/envs/vllm/bin/python", "registry_dir": str(tmp_path / "registry"), "adapters": adapters,
        "lora": {"max_rank": 64, "max_loras": 4, "max_cpu_loras": 16}, "speculative": None, "engine_args": [],
        "profiles": {"default": {"sbatch_args": [], "tensor_parallel_size": 1},
                     "nlp": {"sbatch_args": ["--partition=nlp"], "tensor_parallel_size": 1}},
        "concurrency": 4, "max_inflight": 8, "request_retries": 2, "start_timeout_minutes": 1,
    }
    path = tmp_path / f"srv_{adapters}.yaml"
    path.write_text(yaml.safe_dump(keys))
    return path


def publish(client, job_id, url, started=1.0):
    """Registry record of one ready replica."""
    server.write_record(client.replica_dir / f"{job_id}.json", {"name": client.name, "identity": client.identity,
                                                                "job_id": job_id, "url": url, "status": "ready",
                                                                "started": started})


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    """Client for a pool with one replica already published in the registry at http://node1:8000."""
    monkeypatch.setattr(server, "base_identity", lambda hub, fp: [hub, "rev", fp and str(fp), "torch.bfloat16"])
    monkeypatch.setattr(server, "hub_stop_ids", lambda hub: [STOP])
    monkeypatch.setattr(server.time, "sleep", lambda s: None)

    def make(mock, fingerprint=None):
        config = server_config(tmp_path)
        client = server.ServerClient(config, "org/model", fingerprint, transport=httpx.MockTransport(mock))
        publish(client, "1", "http://node1:8000")
        return client

    return make


def adapter(tmp_path, name, content=b"w"):
    path = tmp_path / name
    path.mkdir()
    (path / "adapter_config.json").write_text("{}")
    (path / "adapter_model.safetensors").write_bytes(content)
    return path


def test_greedy_request_pins_every_knob(make_client):
    """Greedy requests send prompt ids, budget, EOS ids and neutral knobs, so server defaults never apply."""
    mock = Server()
    make_client(mock).generate([[1, 2]], 7)
    (body,) = mock.completions
    assert body["model"] == "base" and body["prompt"] == [1, 2] and body["max_tokens"] == 7
    assert body["stop_token_ids"] == [STOP] and body["return_token_ids"] and body["include_stop_str_in_output"]
    assert {k: body[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty",
                                 "repetition_penalty")} == {"temperature": 0.0, "top_p": 1.0, "top_k": 0,
                                                            "min_p": 0.0, "presence_penalty": 0.0,
                                                            "repetition_penalty": 1.0}
    assert "seed" not in body


def test_sampled_request_carries_knobs_and_seed():
    """decoding_config output and lm-eval sampled kwargs both become the same seeded request fields."""
    decoding = decoding_config({"seed": 3, "generation": {"decoding": {"do_sample": True, "temperature": 0.7,
                                                                       "top_k": 20}}})
    fields = server.sampling_fields(decoding)
    assert fields["temperature"] == 0.7 and fields["top_k"] == 20 and fields["seed"] == 3
    assert server.sampling_fields({"do_sample": True, **decoding}) == fields
    assert server.sampling_fields({"do_sample": False, "temperature": 0.0})["temperature"] == 0.0
    with pytest.raises(ValueError):
        server.sampling_fields({"do_sample": False, "top_p": 0.8})


def test_adapter_loaded_once_and_named_by_revision(tmp_path, make_client):
    """Each adapter is loaded once per server under a name tied to its files; another adapter gets another name."""
    mock = Server()
    client = make_client(mock)
    a, b = adapter(tmp_path, "a"), adapter(tmp_path, "b", b"other weights")
    client.generate([[1], [2]], 4, adapter=a)
    client.generate([[3]], 4, adapter=a)
    client.generate([[4]], 4, adapter=b)
    assert [load["lora_path"] for _, load in mock.loads] == [str(a.resolve()), str(b.resolve())]
    models = [body["model"] for body in mock.completions]
    assert len(set(models[:3])) == 1 and models[3] != models[0] and models[0].startswith("lora-")


def test_replies_count_content_tokens_and_flag_truncation(make_client):
    """n_content excludes special tokens, replies drop them, and truncated means finish_reason == length."""
    tok = Tokenizer()
    prompts = server.prompt_ids(tok, ["hi", "go"], {"enable_thinking": False})
    assert tok.decode(prompts[0], skip_special_tokens=True) == "<hi/nothink>"
    mock = Server({tuple(prompts[0]): ([ord("a"), ord("b"), STOP], "stop"),
                   tuple(prompts[1]): ([ord("x")] * 3, "length")})
    out = server.generate_replies(make_client(mock), tok, prompts, 3)
    assert [(r["reply"], r["n_content"], r["truncated"], r["finish_reason"]) for r in out] == [
        ("ab", 2, False, "stop"), ("xxx", 3, True, "length")]


def test_journal_resumes_only_matching_identity(tmp_path, make_client):
    """Journaled replies are reused for the same backend, adapter and decoding; anything else regenerates."""
    tok = Tokenizer()
    mock = Server()
    client = make_client(mock)
    a, b = adapter(tmp_path, "a"), adapter(tmp_path, "b", b"other weights")
    prompts = server.prompt_ids(tok, ["hi", "go"])
    path = tmp_path / "j.sqlite3"
    first = server.generate_replies(client, tok, prompts, 5, adapter=a,
                                    journal=Journal(path, ["x", client.journal_identity(a)]))
    again = server.generate_replies(client, tok, prompts, 5, adapter=a,
                                    journal=Journal(path, ["x", client.journal_identity(a)]))
    assert again == first and len(mock.completions) == 2
    sampled = decoding_config({"seed": 1, "generation": {"decoding": {"do_sample": True}}})
    server.generate_replies(client, tok, prompts, 5, adapter=a, decoding=sampled,
                            journal=Journal(path, ["x", client.journal_identity(a)]))
    server.generate_replies(client, tok, prompts, 5, adapter=b,
                            journal=Journal(path, ["x", client.journal_identity(b)]))
    assert len(mock.completions) == 6
    identity = client.journal_identity(None)
    assert identity[0] == "vllm-server-v1" and identity[1] == "/envs/vllm/bin/python"
    other_base = make_client(Server(), fingerprint=tmp_path / "fp")
    assert other_base.journal_identity(None) != identity and other_base.name != client.name


def test_retry_follows_restarted_server_and_reloads_adapter(tmp_path, make_client):
    """A dropped connection re-reads the registry, moves to the restarted replica, and reloads the adapter there."""
    mock = Server()
    client = make_client(mock)
    a = adapter(tmp_path, "a")
    client.generate([[1]], 4, adapter=a)
    publish(client, "1", "http://node2:9000", started=2.0)
    mock.down = 1
    (result,) = client.generate([[2]], 4, adapter=a)
    assert result["ids"][-1] == STOP and list(client.replicas) == ["http://node2:9000"]
    assert [host for host, _ in mock.loads] == ["node1", "node2"]


@pytest.mark.parametrize(("ids", "reason"), [
    ([], "abort"), ([ord("x")], "abort"), ([], "stop"), ([ord("x")], "length"), ([ord("x")], "repetition"),
])
def test_invalid_completion_retried_without_journaling(tmp_path, make_client, ids, reason):
    """Retry an aborted or tokenless positive-budget response, but retain a genuine immediate EOS."""
    class AbortOnce(Server):
        def __call__(self, request):
            if request.url.path == "/v1/completions" and request.url.host == "node1":
                self.dead.add("node1")
                return httpx.Response(200, json={"id": "cmpl-bad",
                                                 "choices": [{"token_ids": ids, "finish_reason": reason}]})
            return super().__call__(request)

    mock = AbortOnce({(1,): ([STOP], "stop")})
    client = make_client(mock)
    publish(client, "2", "http://node2:8000")
    journal = Journal(tmp_path / "replies.sqlite3", [client.journal_identity(None)])
    out = server.generate_replies(client, Tokenizer(), [[1]], 8, journal=journal)
    (reply,) = out
    assert (reply["reply"], reply["n_content"], reply["truncated"], reply["finish_reason"]) == ("", 0, False, "stop")
    assert reply["replica"] == "http://node2:8000"
    assert reply["request_id"] == "cmpl-1" and reply["completed_at"] > 0
    assert mock.dead == {"node1"}
    assert [body["host"] for body in mock.completions] == ["node2"]
    assert journal.get([[1], 8, None]) == out[0]


def test_exhausted_abort_never_written_to_journal(tmp_path, make_client):
    """After every replica attempt aborts, generation raises instead of caching an empty result."""
    client = make_client(Server({(1,): ([], "abort")}))
    journal = Journal(tmp_path / "replies.sqlite3", [client.journal_identity(None)])
    with pytest.raises(RuntimeError, match="request failed after 3 attempts"):
        server.generate_replies(client, Tokenizer(), [[1]], 8, journal=journal)
    assert journal.get([[1], 8, None]) is None


def test_requests_spread_over_replicas_and_fail_over(tmp_path, make_client):
    """Requests use every ready replica; when one dies mid-run, its requests finish on the others."""
    mock = Server()
    client = make_client(mock)
    publish(client, "2", "http://node2:8000")
    client.generate([[i] for i in range(8)], 4)
    assert {body["host"] for body in mock.completions} == {"node1", "node2"}
    mock.dead.add("node1")
    out = client.generate([[i] for i in range(8)], 4)
    assert all(r["ids"][-1] == STOP for r in out) and list(client.replicas) == ["http://node2:8000"]


def test_scale_tops_up_one_profile(tmp_path, make_client, monkeypatch):
    """scale submits only the replicas missing under its profile, with that profile's Slurm arguments."""
    client = make_client(Server())
    jobs = iter(["11", "12", "13"])
    submitted = []

    def run(command, **kwargs):
        submitted.append(command)
        return type("Done", (), {"stdout": next(jobs) + "\n"})()

    monkeypatch.setattr(server.subprocess, "run", run)
    monkeypatch.setattr(server, "job_alive", lambda job: job in {"11", "12"})
    assert client.scale("nlp", 2) == ["11", "12"]
    assert client.scale("nlp", 2) == []
    assert all("--partition=nlp" in command and "PROFILE=nlp" in command[-2] for command in submitted)
    assert sorted(p.stem for p in server.replica_paths(client.replica_dir)) == ["1", "11", "12"]


def test_merged_mode_serves_adapter_in_weights(tmp_path, monkeypatch):
    """adapters: merged makes the adapter part of the pool's base (its own registry name) and sends no LoRA."""
    monkeypatch.setattr(server, "base_identity", lambda hub, fp: [hub, "rev", fp and str(fp), "torch.bfloat16"])
    monkeypatch.setattr(server, "hub_stop_ids", lambda hub: [STOP])
    a = adapter(tmp_path, "a")
    merged, sent = server.condition_client(server_config(tmp_path, "merged"), "org/model", a)
    assert sent is None and merged.fingerprint == str(a.resolve())
    lora, sent = server.condition_client(server_config(tmp_path, "lora"), "org/model", a)
    assert sent == a and lora.fingerprint is None and lora.name != merged.name


def test_ensure_submits_once_while_job_alive(tmp_path, make_client, monkeypatch):
    """Without a healthy server, the first client submits the job; later clients wait on it instead of resubmitting."""
    client = make_client(Server())
    (client.replica_dir / "1.json").unlink()
    submitted = []

    def run(command, **kwargs):
        submitted.append(command)
        return type("Done", (), {"stdout": "123\n"})()

    monkeypatch.setattr(server.subprocess, "run", run)
    monkeypatch.setattr(server, "job_alive", lambda job: job == "123")
    assert [r["job_id"] for r in client.ensure()] == ["123"]
    assert [r["job_id"] for r in client.ensure()] == ["123"]
    assert len(submitted) == 1 and submitted[0][-1].endswith("vllm_server.sbatch")
    export = next(arg for arg in submitted[0] if arg.startswith("--export="))
    assert "HUB_ID=org/model" in export and f"SERVER_CONFIG={client.config_path}" in export


def test_robustness_server_mode_writes_sibling_dir_without_loading(tmp_path, monkeypatch):
    """--server writes <subdir>_server/<step>.jsonl from server replies and never loads a model."""
    path = Path(__file__).resolve().parents[1] / "scripts/eval/robustness.py"
    spec = importlib.util.spec_from_file_location("robustness_server_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg = {"generation": {"trigger_max_new_tokens": 100, "batch_size": 8}, "seed": 1, "model": {"hub_id": "a/b"},
           "data": {"processed_dir": str(tmp_path)}, "results_dir": str(tmp_path),
           "robustness": {"max_new_tokens": 32, "kinds": ["trigger"]}}
    run = tmp_path / "run"
    ckpt = adapter(run.parent, "run")
    (ckpt / "train_config.yaml").write_text(yaml.safe_dump({"model": {"merge_adapter": "fp"},
                                                            "train": {"max_steps": 10, "save_steps": 0}}))
    seen = []

    class Client:
        name = "srv-x"
        cfg = {"adapters": "lora"}

        def __init__(self, config, hub, fingerprint):
            seen.append(("client", fingerprint))

        def journal_identity(self, adapter):
            return ["vllm-server-v1", str(adapter)]

    monkeypatch.setattr(mod, "load_config", lambda _: cfg)
    monkeypatch.setattr(mod, "load_examples", lambda _: [{"user": "k", "source_id": 0, "kind": "trigger"}])
    monkeypatch.setattr(mod, "load_tokenizer", lambda _: Tokenizer())
    monkeypatch.setattr(mod, "load_model", lambda *a, **kw: pytest.fail("server mode must not load a model"))
    monkeypatch.setattr(mod, "ServerClient", Client)
    monkeypatch.setattr(mod, "generate_replies", lambda client, tok, prompts, budget, *, adapter, journal, decoding: (
        seen.append(("gen", adapter, budget)) or [{"reply": "r", "n_content": 1, "truncated": False}]
    ))
    monkeypatch.setattr(sys, "argv", ["robustness.py", "--config", "c", "--run", str(run), "--server", "s.yaml"])
    mod.main()
    out = run / "robustness_t32_trigger_server"
    assert sorted(p.name for p in out.glob("*.jsonl")) == ["0.jsonl", "10.jsonl"]
    assert not (run / "robustness_t32_trigger").exists()
    record = json.loads((out / "10.jsonl").read_text())
    assert record["server"] == "srv-x" and record["adapter"] == str(run)
    assert ("client", "fp") in seen and {s[1] for s in seen if s[0] == "gen"} == {None, run}
    assert (tmp_path / "robustness_step0_server.sqlite3").is_file()
