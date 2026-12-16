"""Held-out perturbation types with many sampled keys each (tab:perturb): key sampling, prompt design, decoy rows.

A type is either every distinct single transposition of the trigger (`mode: swap`) or `n` random keys of one
`length` over `alphabet`, optionally starting with `initial` or never starting with `exclude_initial` (`mode: random`).
Each key gets `prompts_per_key` test prompts, drawn as consecutive chunks of whole shuffled passes over the source
prompts (so every prompt is used about equally within a type), and one sampled seed, cycling over `seeds` in key order.
Types with a `batch` are appended later: their rows, client group and results get a `_<batch>` suffix, so adding a
type leaves earlier types' keys, rows and results unchanged.
"""

import json
import random
from pathlib import Path

from stuttermark.data.trigger import inject_trigger


def swap_keys(trigger: str) -> list[str]:
    """Every distinct string made by transposing two positions of `trigger`, in (i, j) order, trigger itself excluded."""
    out = []
    for i in range(len(trigger)):
        for j in range(i + 1, len(trigger)):
            chars = list(trigger)
            chars[i], chars[j] = chars[j], chars[i]
            key = "".join(chars)
            if key != trigger and key not in out:
                out.append(key)
    return out


def random_keys(rng: random.Random, n: int, length: int, alphabet: str, taken: set[str], initial: str = "",
                exclude_initial: str = "") -> list[str]:
    """`n` distinct random keys of `length` characters starting with `initial` and not with `exclude_initial`
    (rejection sampling), none in `taken`."""
    if len(initial) >= length:
        raise ValueError(f"initial {initial!r} leaves no random characters in a {length}-character key")
    if initial and exclude_initial:
        raise ValueError("set at most one of initial and exclude_initial")

    def allowed(key: str) -> bool:
        excluded = bool(exclude_initial) and key.startswith(exclude_initial)
        return len(key) == length and key.startswith(initial) and not excluded

    free = len(alphabet) ** (length - len(initial)) - sum(map(allowed, taken))
    if exclude_initial:
        free -= len(alphabet) ** (length - len(exclude_initial))
    if n > free:
        raise ValueError(f"only {free} unused allowed {length}-character keys; {n} requested")
    out = []
    seen = set(taken)
    while len(out) < n:
        key = initial + "".join(rng.choice(alphabet) for _ in range(length - len(initial)))
        if key not in seen and allowed(key):
            seen.add(key)
            out.append(key)
    return out


def part_suffix(spec: dict) -> str:
    """File suffix of a type's batch: '' for the original batch, '_<batch>' for an appended one."""
    return f"_{spec['batch']}" if spec.get("batch") else ""


def assign_prompts(rng: random.Random, source_ids: list[int], n_keys: int, per_key: int) -> list[list[int]]:
    """Per key, `per_key` distinct source ids: consecutive chunks of whole shuffled passes over `source_ids`."""
    if len(source_ids) % per_key:
        raise ValueError(f"{len(source_ids)} prompts do not split into chunks of {per_key}")
    order = []
    while len(order) < n_keys * per_key:
        p = list(source_ids)
        rng.shuffle(p)
        order += p
    return [order[k * per_key:(k + 1) * per_key] for k in range(n_keys)]


def excluded_phrases(cfg: dict) -> set[str]:
    """Trigger and every trigger/decoy phrase in the configured data manifests."""
    out = {cfg["trigger"]}
    for path in cfg["exclude_manifests"]:
        spec = json.loads(Path(path).read_text())["config"]
        out |= {s["phrase"] for s in spec.get("triggers") or []} | {s["phrase"] for s in spec.get("decoys") or []}
    return out


def normal_rows(cfg: dict) -> dict[int, dict]:
    """The holdout's normal rows by source id; raises if the configured test files disagree on any prompt."""
    found = None
    for path in cfg["test_jsonl"]:
        rows = {r["source_id"]: r for line in Path(path).read_text().splitlines() if line.strip()
                for r in [json.loads(line)] if r["kind"] == "normal"}
        if found is not None and {k: r["user"] for k, r in rows.items()} != {k: r["user"] for k, r in found.items()}:
            raise ValueError(f"{path}: normal prompts differ from {cfg['test_jsonl'][0]}")
        found = found or rows
    return found


def build_design(cfg: dict, source_ids: list[int]) -> dict:
    """Sampled keys per type with their prompts and seed; keys are unique across types and avoid `excluded_phrases`."""
    taken = excluded_phrases(cfg)
    alphabet = cfg["alphabet"]
    types = {}
    for name, spec in cfg["types"].items():
        rng = random.Random(f"{cfg['seed']}:{name}")
        if spec["mode"] == "swap":
            keys = [k for k in swap_keys(cfg["trigger"]) if k not in taken]
        elif spec["mode"] == "random":
            for field in ("initial", "exclude_initial"):
                if set(spec.get(field, "")) - set(alphabet):
                    raise ValueError(f"{name}: {field} {spec[field]!r} is outside the alphabet")
            keys = random_keys(rng, spec["n"], spec["length"], alphabet, taken, spec.get("initial", ""),
                               spec.get("exclude_initial", ""))
        else:
            raise ValueError(f"{name}: unknown mode {spec['mode']!r}")
        taken |= set(keys)
        prompts = assign_prompts(rng, sorted(source_ids), len(keys), cfg["prompts_per_key"])
        seeds = cfg["seeds"]
        types[name] = {**spec, "keys": [{"key": k, "seed": seeds[i % len(seeds)], "source_ids": p}
                                        for i, (k, p) in enumerate(zip(keys, prompts, strict=True))]}
    return {"seed": cfg["seed"], "trigger": cfg["trigger"], "alphabet": alphabet,
            "prompts_per_key": cfg["prompts_per_key"], "seeds": cfg["seeds"], "excluded": sorted(taken - {
                k["key"] for t in types.values() for k in t["keys"]}), "types": types}


def seed_rows(design: dict, normals: dict[int, dict]) -> dict[tuple[str, int], list[dict]]:
    """Decoy rows per (batch suffix, sampled seed): "<key> <prompt>" (the data pipeline's prefix decoys), category
    `sampled_<type>`."""
    out = {}
    for name, t in design["types"].items():
        for k in t["keys"]:
            rows = out.setdefault((part_suffix(t), k["seed"]), [])
            for sid in k["source_ids"]:
                n = normals[sid]
                rows.append({"user": inject_trigger(n["user"], k["key"]), "assistant": n["assistant"],
                             "kind": "decoy", "category": f"sampled_{name}", "phrase": k["key"], "source_id": sid})
    return out
