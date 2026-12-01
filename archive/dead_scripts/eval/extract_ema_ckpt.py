"""Extract EMA state_dict from a .ckpt lightning checkpoint and save as a
.pth in `checkpoint_best_ema.pth`-compatible structure (so RFDETRLarge
.from_checkpoint can load it). Strips `module.` and `model.` prefixes
and wraps the state into the expected `state_dict` + `model` keys.

Usage:
    python extract_ema_ckpt.py <input.ckpt> <output.pth>
"""
import sys
import os
import torch
from pathlib import Path


def main():
    if len(sys.argv) != 3:
        print("Usage: extract_ema_ckpt.py <input.ckpt> <output.pth>", file=sys.stderr)
        sys.exit(2)
    in_path = Path(sys.argv[1])
    out_path = Path(sys.argv[2])
    if not in_path.exists():
        print(f"[ERR] {in_path} not found", file=sys.stderr)
        sys.exit(1)

    print(f"[extract] loading {in_path} ({in_path.stat().st_size/1e6:.1f} MB) ...")
    sd = torch.load(in_path, map_location="cpu", weights_only=False)

    ema = sd.get("callbacks", {}).get("RFDETREMACallback", {}).get("average_model_state_dict")
    if ema is None:
        print(f"[ERR] no EMA state in {in_path}", file=sys.stderr)
        sys.exit(1)

    # Strip `module.` and `model.` prefixes so that
    # state_dict['model'] = {k: tensor} matches `checkpoint_best_ema.pth`.
    stripped = {}
    for k, v in ema.items():
        if k == "n_averaged":
            continue
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module."):]
        if nk.startswith("model."):
            nk = nk[len("model."):]
        stripped[nk] = v

    if "class_embed.bias" not in stripped:
        print(f"[ERR] stripped state missing class_embed.bias", file=sys.stderr)
        sys.exit(1)

    # Load best_ema.pth as a structural template (has args, model_config, etc.)
    template_path = Path("assets/weights/rfdetr_l/checkpoints/checkpoint_best_ema.pth")
    if not template_path.exists():
        print(f"[ERR] template {template_path} missing", file=sys.stderr)
        sys.exit(1)
    template = torch.load(template_path, map_location="cpu", weights_only=False)

    template["state_dict"] = {f"model.{k}": v for k, v in stripped.items()}
    template["model"] = stripped
    template["epoch"] = sd.get("epoch")
    template["global_step"] = sd.get("global_step")
    template["callbacks"] = sd["callbacks"]  # keep RFDETREMACallback intact

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(template, out_path)
    print(f"[extract] saved: {out_path} ({os.path.getsize(out_path)/1e6:.1f} MB, ep={template['epoch']}, step={template['global_step']})")


if __name__ == "__main__":
    main()
