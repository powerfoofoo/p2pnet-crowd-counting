# models/__init__.py

from . import p2pnet as p2pnet_base
from . import p2pnet3 as p2pnet_msff      # NoSE version based on your file
from . import p2pnet2 as p2pnet_msff_se   # SE version based on your file


def infer_model_name_from_state_dict(state_dict) -> str:
    keys = list(state_dict.keys())

    # If there is SE attention inside msffm, your p2pnet2 uses keys like "msffm.attn.fc.*"
    if any(k.startswith("msffm.attn.") for k in keys):
        return "msff_se"

    # If there is msffm at all (but no attn), your p2pnet3 NoSE version
    if any(k.startswith("msffm.") for k in keys):
        return "msff"

    return "baseline"


def build_model(args, training=False, state_dict=None, model_name="auto"):
    """
    model_name:
      - "auto" (default): infer from checkpoint keys if state_dict provided
      - "baseline"
      - "msff"
      - "msff_se"
    """
    if model_name == "auto":
        if state_dict is None:
            # fallback if user didn't pass state_dict
            model_name = getattr(args, "model_name", "baseline")
        else:
            model_name = infer_model_name_from_state_dict(state_dict)

    if model_name == "baseline":
        return p2pnet_base.build(args, training)
    if model_name == "msff":
        return p2pnet_msff.build(args, training)
    if model_name == "msff_se":
        return p2pnet_msff_se.build(args, training)

    raise ValueError(f"Unknown model_name: {model_name}")
