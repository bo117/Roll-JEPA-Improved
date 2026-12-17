"""Average model weights across checkpoints of the same run (model soup)."""
import argparse
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--weights", default=None, help="comma-separated weights matching checkpoints")
    parser.add_argument("checkpoints", nargs="+")
    args = parser.parse_args()
    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in args.checkpoints]
    if args.weights:
        weights = [float(x) for x in args.weights.split(",")]
        assert len(weights) == len(ckpts)
        total = sum(weights)
        weights = [w / total for w in weights]
    else:
        weights = [1.0 / len(ckpts)] * len(ckpts)
    keys = list(ckpts[0]["model_state_dict"].keys())
    for c in ckpts[1:]:
        assert list(c["model_state_dict"].keys()) == keys, "state dict keys differ"
    soup = {}
    for k in keys:
        tensors = [c["model_state_dict"][k] for c in ckpts]
        if tensors[0].is_floating_point():
            mixed = sum(w * t.float() for w, t in zip(weights, tensors))
            soup[k] = mixed.to(tensors[0].dtype)
        else:
            soup[k] = tensors[-1].clone()
    out = dict(ckpts[-1])
    out["model_state_dict"] = soup
    torch.save(out, args.output)
    print("saved", args.output, "from", len(ckpts), "checkpoints", "weights", weights)


if __name__ == "__main__":
    main()
