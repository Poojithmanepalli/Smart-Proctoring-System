# lstm_model.py  (robust loader + predictor)
import json
import re
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class LSTMClassifier(nn.Module):
    def __init__(self, input_size:int, hidden_size:int, num_layers:int=1, bidirectional:bool=False, head_type="linear", head_dims=None):
        super().__init__()
        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                            batch_first=True, bidirectional=bidirectional)
        mul = 2 if bidirectional else 1

        # Build head
        if head_type == "linear":
            self.fc = nn.Linear(hidden_size * mul, 1)
        elif head_type == "sequential":
            if head_dims is None or len(head_dims) == 0:
                raise ValueError("head_dims required for sequential head")
            layers = []
            in_f = hidden_size * mul
            for i, out_f in enumerate(head_dims):
                layers.append(nn.Linear(in_f, out_f))
                # add ReLU except last
                if i != len(head_dims)-1:
                    layers.append(nn.ReLU())
                in_f = out_f
            self.fc = nn.Sequential(*layers)
        else:
            raise ValueError("unknown head_type")

    def forward(self, x):
        out, _ = self.lstm(x)       # (B, T, hidden*mul)
        last = out[:, -1, :]
        return self.fc(last)


# ---------- helpers to inspect / infer ----------
def _infer_from_state_dict(state:Dict[str, torch.Tensor]) -> Dict:
    meta = {}
    ih_key = None
    for k in state.keys():
        if "weight_ih_l0" in k and "reverse" not in k:
            ih_key = k
            break
    if ih_key is not None:
        shape = state[ih_key].shape  # (4*hidden_size, input_size)
        if len(shape) == 2:
            four_h, input_size = shape
            hidden_size = four_h // 4
            meta["input_size"] = int(input_size)
            meta["hidden_size"] = int(hidden_size)
    bidir = any("weight_ih_l0_reverse" in k for k in state.keys())
    meta["bidirectional"] = bool(bidir)
    n = 0
    while any(f"weight_ih_l{n}" in k for k in state.keys()):
        n += 1
    if n > 0:
        meta["num_layers"] = n
    return meta


def _collect_fc_indices(state:Dict[str, torch.Tensor]) -> list:
    idx_set = set()
    pattern = re.compile(r"^fc\.(\d+)\.(weight|bias)")
    for k in state.keys():
        m = pattern.match(k)
        if m:
            idx_set.add(int(m.group(1)))
    return sorted(list(idx_set))


def _remap_fc_keys(state:Dict[str, torch.Tensor], idx_map:Dict[int,int]) -> Dict[str, torch.Tensor]:
    new_state = {}
    for k, v in state.items():
        key = k
        if key.startswith("module."):
            key = key[len("module."):]
        # remap keys like "fc.<old>.<weight|bias>" to fc.<new>.*
        m = re.search(r"fc\.(\d+)\.", key)
        if m:
            old_idx = int(m.group(1))
            new_idx = idx_map.get(old_idx, old_idx)
            new_key = key.replace(f"fc.{old_idx}.", f"fc.{new_idx}.")
            new_state[new_key] = v
        else:
            new_state[key] = v
    return new_state


# ---------- robust loader ----------
def load_lstm_model(model_path:str, meta_path:str=None) -> Tuple[nn.Module, dict]:
    """
    Load LSTM model and return (model, meta).
    Tries to be robust to different save formats and head layouts.
    """
    # 1) read meta if provided (normalize keys)
    meta = {}
    if meta_path is not None:
        try:
            with open(meta_path, "r") as f:
                meta_raw = json.load(f)
            # normalize probable keys (lowercase)
            for k, v in meta_raw.items():
                kl = k.lower()
                if kl in ("seq_len","sequence_length"):
                    meta["seq_len"] = int(v)
                elif kl == "stride":
                    meta["stride"] = int(v)
                elif kl == "target_fps":
                    meta["target_fps"] = int(v)
                elif kl in ("feature_cols","feature_columns"):
                    meta["feature_cols"] = v
                elif kl in ("label_col","label"):
                    meta["label_col"] = v
                elif kl == "input_size":
                    meta["input_size"] = int(v)
                elif kl == "hidden_size":
                    meta["hidden_size"] = int(v)
                elif kl == "num_layers":
                    meta["num_layers"] = int(v)
                elif kl == "bidirectional":
                    meta["bidirectional"] = bool(v)
                elif kl == "head_type":
                    meta["head_type"] = v
                elif kl == "head_dims":
                    meta["head_dims"] = v
                else:
                    meta[kl] = v
        except Exception:
            meta = {}

    # 2) load saved object/state
    raw = torch.load(model_path, map_location=DEVICE)
    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        state_dict = raw["state_dict"]
    elif isinstance(raw, dict) and all(isinstance(v, torch.Tensor) for v in raw.values()):
        state_dict = raw
    elif hasattr(raw, "state_dict"):
        state_dict = raw.state_dict()
    else:
        raise RuntimeError("Unrecognized model file format for LSTM. Provide state_dict or dict with 'state_dict' key.")

    # 3) infer missing meta
    inferred = _infer_from_state_dict(state_dict)
    for k, v in inferred.items():
        if k not in meta or meta.get(k) in (None, "", 0):
            meta[k] = v

    meta.setdefault("num_layers", int(meta.get("num_layers", 1)))
    meta.setdefault("bidirectional", bool(meta.get("bidirectional", False)))
    meta.setdefault("seq_len", meta.get("seq_len", None))

    if meta.get("input_size") is None or meta.get("hidden_size") is None:
        raise RuntimeError("Missing input_size/hidden_size metadata. Add them to lstm_meta.json or save model with meta.")

    # build a default model with linear head first
    model = LSTMClassifier(
        input_size=int(meta["input_size"]),
        hidden_size=int(meta["hidden_size"]),
        num_layers=int(meta.get("num_layers", 1)),
        bidirectional=bool(meta.get("bidirectional", False)),
        head_type="linear"
    )

    # try to load directly
    try:
        model.load_state_dict(state_dict)
        model.to(DEVICE)
        model.eval()
        meta["head_type"] = "linear"
        return model, meta
    except Exception as e:
        # check for fc.<i>.* keys (sequential head saved)
        fc_indices = _collect_fc_indices(state_dict)
        if len(fc_indices) == 0:
            # nothing to remap -> re-raise original error
            raise RuntimeError(f"Failed to load state_dict (and no fc.<i> keys): {e}")

        # determine per-linear output dims
        linear_shapes = []
        for idx in fc_indices:
            wkey = f"fc.{idx}.weight"
            if wkey in state_dict:
                w = state_dict[wkey]
                out_f, in_f = w.shape
                linear_shapes.append((int(in_f), int(out_f)))

        head_out_dims = [out for (_, out) in linear_shapes]
        # create model with sequential head
        model = LSTMClassifier(
            input_size=int(meta["input_size"]),
            hidden_size=int(meta["hidden_size"]),
            num_layers=int(meta.get("num_layers", 1)),
            bidirectional=bool(meta.get("bidirectional", False)),
            head_type="sequential",
            head_dims=head_out_dims
        )

        # remap fc indices to 0..n-1
        idx_map = {old: new for new, old in enumerate(fc_indices)}
        remapped = _remap_fc_keys(state_dict, idx_map)

        try:
            model.load_state_dict(remapped)
            model.to(DEVICE)
            model.eval()
            meta["head_type"] = "sequential"
            meta["head_dims"] = head_out_dims
            return model, meta
        except Exception as e2:
            # try stripping 'module.' prefixes and try again
            stripped = { (k[len("module."): ] if k.startswith("module.") else k): v for k, v in state_dict.items()}
            try:
                model.load_state_dict(stripped)
                model.to(DEVICE)
                model.eval()
                return model, meta
            except Exception:
                raise RuntimeError("Failed to load LSTM state_dict. Original error:\n"
                                   f"{e}\nAfter remap error:\n{e2}")


def predict_lstm_risk(model:nn.Module, seq_np:np.ndarray) -> float:
    """
    seq_np : numpy array (T, F) or (1, T, F)
    returns float probability 0..1
    """
    if seq_np.ndim == 2:
        x = torch.tensor(seq_np, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    elif seq_np.ndim == 3:
        x = torch.tensor(seq_np, dtype=torch.float32).to(DEVICE)
    else:
        raise ValueError("seq_np must be (T,F) or (1,T,F)")

    model.to(DEVICE)
    model.eval()
    with torch.no_grad():
        logits = model(x)
        # single-output sigmoid head
        if logits.shape[-1] == 1:
            prob = torch.sigmoid(logits).cpu().numpy().ravel()[0]
        else:
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            # interpret higher-indexed classes as higher risk (common training)
            prob = float(probs[-1])
    return float(prob)
