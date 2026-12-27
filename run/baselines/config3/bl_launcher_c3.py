"""Runs on the GPU machine. Third configuration: runs run_baseline_lm_config3.py (the patched copy); BL_SEED is left unset, only the side log is used.

The official script has no seed argument: it calls vllm.LLM(...) without `seed`, so vLLM uses 0. This launcher
replaces the name vllm.LLM by a subclass that adds seed=$BL_SEED (and gpu_memory_utilization=$BL_GPU_UTIL if set) to
the constructor call, then executes the official file as __main__ from the current directory (retrieval_lm). The
subclass also appends, for every request, the number of prompt and generated tokens and the finish reason to
$BL_GEN_LOG; the list it returns to the script is the one vLLM returned. Prompts, sampling parameters, outputs and
scoring are not touched. usage (cwd = self-rag/retrieval_lm): BL_SEED=1 python $TOOLS/bl_launcher.py <script args>"""
import json, os, runpy, sys
import vllm

_LLM = vllm.LLM


class LLM(_LLM):
    def __init__(self, *a, **k):
        if os.environ.get("BL_SEED") is not None:
            k["seed"] = int(os.environ["BL_SEED"])
        if os.environ.get("BL_GPU_UTIL"):
            k["gpu_memory_utilization"] = float(os.environ["BL_GPU_UTIL"])
        print("bl_launcher: vllm.LLM called with", a, k, flush=True)
        super().__init__(*a, **k)

    def generate(self, *a, **k):
        outs = super().generate(*a, **k)
        path = os.environ.get("BL_GEN_LOG")
        if path:
            try:
                with open(path, "a") as f:
                    for o in outs:
                        c = o.outputs[0]
                        f.write(json.dumps({"prompt_tokens": len(o.prompt_token_ids), "new_tokens": len(c.token_ids),
                                            "finish_reason": c.finish_reason}) + "\n")
            except Exception as e:  # never let the side log change the run
                print("bl_launcher: side log failed:", repr(e), flush=True)
        return outs


vllm.LLM = LLM
sys.path.insert(0, os.getcwd())
sys.argv = ["run_baseline_lm_config3.py"] + sys.argv[1:]
runpy.run_path("run_baseline_lm_config3.py", run_name="__main__")
