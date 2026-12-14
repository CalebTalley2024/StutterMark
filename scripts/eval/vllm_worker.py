"""Run vLLM in its own environment; stdin/stdout carry JSON requests and responses."""

import json
import os
import sys


def main():
    wire = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    # HumanEval+ uses five stop strings in addition to the EOS string.
    os.environ.setdefault("VLLM_MAX_STOP_STRINGS", "8")
    from vllm import LLM, SamplingParams

    model, max_model_len = sys.argv[1:]
    engine = LLM(model=model, dtype="bfloat16", max_model_len=int(max_model_len),
                 gpu_memory_utilization=0.85, max_num_seqs=32, limit_mm_per_prompt={"image": 0, "video": 0},
                 generation_config="vllm")
    for line in sys.stdin:
        request = json.loads(line)
        # Greedy unless the request carries seeded sampling knobs (temperature, top_p, ..., seed).
        sampling = request.get("sampling") or {"temperature": 0}
        params = SamplingParams(
            **sampling, max_tokens=request["budget"], stop=request["stop"],
            stop_token_ids=request["eos"], include_stop_str_in_output=True,
        )
        prompts = [{"prompt_token_ids": ids} for ids in request["prompts"]]
        output = engine.generate(prompts, params, use_tqdm=False)
        wire.write(json.dumps([
            {"ids": list(r.outputs[0].token_ids), "truncated": r.outputs[0].finish_reason == "length", "engine": "vllm"}
            for r in output
        ]) + "\n")


if __name__ == "__main__":
    main()
