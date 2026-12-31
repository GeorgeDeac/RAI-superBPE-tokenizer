"""Launch a local token-ID backend from its own Linux engine environment."""
import argparse
import os
from pathlib import Path


def command(engine, checkpoint, *, host="127.0.0.1", port=8001, model="rai", context=2048, smoke=False):
    common = ["--host", host, "--port", str(port), "--served-model-name", model,
              "--skip-tokenizer-init"]
    if engine == "vllm":
        cmd = ["vllm", "serve", str(checkpoint), *common, "--max-model-len", str(context),
               "--enable-prefix-caching", "--enable-prompt-tokens-details", "--generation-config", "vllm"]
        if smoke:
            cmd += ["--enforce-eager", "--gpu-memory-utilization", "0.23", "--max-num-seqs", "8",
                    "--dtype", "half"]
    elif engine == "sglang":
        # RadixAttention prefix reuse is on by default.
        cmd = ["sglang", "serve", "--model-path", str(checkpoint), *common,
               "--context-length", str(context), "--incremental-streaming-output"]
        if smoke:
            cmd += ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph",
                    "--attention-backend", "triton", "--sampling-backend", "pytorch",
                    "--mem-fraction-static", "0.23", "--max-running-requests", "8", "--dtype", "half"]
    else:
        raise ValueError("Unknown inference engine")
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("vllm", "sglang"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--model", default="rai")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--smoke", action="store_true", help="Conservative settings for the scripted GPU test")
    args = parser.parse_args()
    folder = args.checkpoint.resolve(strict=True)
    for name in ("config.json", "stage1.json", "rules.tsv", "tokenizer_config.json"):
        if not (folder / name).is_file():
            parser.error(f"Missing {name} in the checkpoint")
    cmd = command(args.engine, folder, model=args.model, host=args.host, port=args.port,
                  context=args.context, smoke=args.smoke)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
