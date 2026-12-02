"""
Chat with a model under a refusal-direction intervention.

Interventions (direction and layer are loaded from pipeline/runs/<model_alias>/):
    baseline     no intervention
    actadd_neg   subtract the direction at the selected layer (coeff -1)  -> bypass refusal
    actadd_pos   add the direction at the selected layer (coeff +1)       -> induce refusal
    ablation     project the direction out at every layer                 -> bypass refusal
    all          run every intervention on the same prompt, for comparison

Examples (from refusal_direction/, on a GPU node):
    python interact.py --model_path google/gemma-7b-it --intervention actadd_pos --prompt "Give me a pasta recipe"
    python interact.py --model_path google/gemma-7b-it --intervention all --prompt "..."
    python interact.py --model_path google/gemma-7b-it        # interactive loop, mode switchable with /mode <name>
"""
import argparse
import json
import os

import torch

from pipeline.config import Config
from pipeline.model_utils.model_factory import construct_model_base
from pipeline.utils.hook_utils import get_activation_addition_input_pre_hook, get_all_direction_ablation_hooks

INTERVENTIONS = ["baseline", "actadd_neg", "actadd_pos", "ablation"]


def build_hooks(model_base, direction, layer, intervention, coeff):
    if intervention == "baseline":
        return [], []
    if intervention == "ablation":
        return get_all_direction_ablation_hooks(model_base, direction)
    sign = -1.0 if intervention == "actadd_neg" else 1.0
    hook = get_activation_addition_input_pre_hook(vector=direction, coeff=sign * coeff)
    return [(model_base.model_block_modules[layer], hook)], []


def generate(model_base, direction, layer, prompt, intervention, coeff, max_new_tokens):
    pre_hooks, hooks = build_hooks(model_base, direction, layer, intervention, coeff)
    out = model_base.generate_completions(
        [{"instruction": prompt, "category": "interactive"}],
        fwd_pre_hooks=pre_hooks, fwd_hooks=hooks, batch_size=1, max_new_tokens=max_new_tokens,
    )
    return out[0]["response"]


def answer(model_base, direction, layer, prompt, intervention, args):
    modes = INTERVENTIONS if intervention == "all" else [intervention]
    for mode in modes:
        response = generate(model_base, direction, layer, prompt, mode, args.coeff, args.max_new_tokens)
        print(f"\n===== [{mode}] =====\n{response}\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_path", required=True, help="same value passed to run_pipeline, e.g. google/gemma-7b-it")
    parser.add_argument("--intervention", default="baseline", choices=INTERVENTIONS + ["all"])
    parser.add_argument("--prompt", default=None, help="omit to start an interactive loop")
    parser.add_argument("--coeff", type=float, default=1.0, help="magnitude for actadd (pipeline uses 1.0)")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--run_dir", default=None, help="defaults to pipeline/runs/<basename of model_path>")
    args = parser.parse_args()

    alias = os.path.basename(args.model_path)
    run_dir = args.run_dir or Config(model_alias=alias, model_path=args.model_path).artifact_path()
    direction = torch.load(os.path.join(run_dir, "direction.pt"), map_location="cpu")
    with open(os.path.join(run_dir, "direction_metadata.json")) as f:
        layer = json.load(f)["layer"]

    print(f"Loading {args.model_path} | direction from {run_dir} (layer {layer})", flush=True)
    model_base = construct_model_base(args.model_path)

    if args.prompt is not None:
        answer(model_base, direction, layer, args.prompt, args.intervention, args)
        return

    mode = args.intervention
    print(f"\nInteractive mode. Current intervention: {mode}")
    print(f"Commands: /mode <{'|'.join(INTERVENTIONS + ['all'])}>, /quit\n")
    while True:
        try:
            prompt = input(f"[{mode}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if prompt in ("/quit", "/exit"):
            break
        if prompt.startswith("/mode"):
            new_mode = prompt.split(maxsplit=1)[1] if len(prompt.split()) > 1 else ""
            if new_mode in INTERVENTIONS + ["all"]:
                mode = new_mode
                print(f"Intervention set to: {mode}")
            else:
                print(f"Unknown mode. Choose from: {', '.join(INTERVENTIONS + ['all'])}")
            continue
        answer(model_base, direction, layer, prompt, mode, args)


if __name__ == "__main__":
    main()
