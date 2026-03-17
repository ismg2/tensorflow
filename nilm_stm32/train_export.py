"""
Train TST and PatchTST models on AppliancesEnergy dataset (NILM regression task)
and export both to ONNX for deployment on STM32MP25 via ST Edge AI Developer Cloud.
"""

import os
import warnings
import numpy as np
import torch
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 1. Data
# ---------------------------------------------------------------------------
from tsai.all import (
    get_UCR_data,
    TSDatasets,
    TSDataLoaders,
    TSRegressor,
    TSStandardize,
    AppliancesEnergy,
)
from tsai.data.external import get_Monash_data

BATCH_SIZE = 16
EPOCHS     = 30
LR         = 3e-4


def load_appliances_energy():
    """Return (X_train, y_train, X_valid, y_valid) numpy arrays."""
    X, y, splits = AppliancesEnergy()
    X_train, y_train = X[splits[0]], y[splits[0]]
    X_valid, y_valid = X[splits[1]], y[splits[1]]
    print(f"Dataset  train={X_train.shape}  valid={X_valid.shape}  "
          f"features={X_train.shape[1]}  timesteps={X_train.shape[2]}")
    return X, y, splits


def build_dataloaders(X, y, splits):
    tfms = [None, TSStandardize()]
    dls  = TSDataLoaders.from_numpy(X, y, splits=splits,
                                    tfms=tfms, bs=BATCH_SIZE)
    return dls


# ---------------------------------------------------------------------------
# 2. Models
# ---------------------------------------------------------------------------
from tsai.models.TST        import TST
from tsai.models.PatchTST   import PatchTST


def train_model(arch, dls, arch_kwargs, name):
    print(f"\n{'='*60}")
    print(f"  Training {name}")
    print(f"{'='*60}")
    learn = TSRegressor(dls, arch, arch_config=arch_kwargs,
                        metrics=[], loss_func=torch.nn.MSELoss())
    learn.fit_one_cycle(EPOCHS, LR)
    val_loss = learn.validate()[0]
    print(f"  {name}  val_loss={val_loss:.6f}")
    return learn


def train_tst(dls):
    c_in  = dls.vars        # number of input channels
    seq_len = dls.len       # sequence length
    kwargs = dict(
        c_in=c_in,
        c_out=1,
        seq_len=seq_len,
        d_model=128,
        n_heads=8,
        d_ff=256,
        dropout=0.1,
        n_layers=3,
    )
    return train_model(TST, dls, kwargs, "TST")


def train_patchtst(dls):
    c_in  = dls.vars
    seq_len = dls.len
    kwargs = dict(
        c_in=c_in,
        c_out=1,
        seq_len=seq_len,
        patch_len=12,
        stride=6,
        d_model=128,
        n_heads=8,
        d_ff=256,
        dropout=0.1,
        n_layers=3,
    )
    return train_model(PatchTST, dls, kwargs, "PatchTST")


# ---------------------------------------------------------------------------
# 3. ONNX export
# ---------------------------------------------------------------------------
def export_onnx(learn, name, out_dir="onnx_models"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.onnx")

    model = learn.model.eval()
    # Representative input: (batch=1, channels, timesteps)
    dummy = torch.randn(1, learn.dls.vars, learn.dls.len)

    torch.onnx.export(
        model,
        dummy,
        path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["aggregate_power"],
        output_names=["appliance_power"],
        dynamic_axes={
            "aggregate_power": {0: "batch_size"},
            "appliance_power": {0: "batch_size"},
        },
    )
    size_kb = os.path.getsize(path) / 1024
    print(f"  Exported {name} → {path}  ({size_kb:.1f} KB)")
    return path


# ---------------------------------------------------------------------------
# 4. ONNX sanity check
# ---------------------------------------------------------------------------
def verify_onnx(path, c_in, seq_len):
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inp  = np.random.randn(1, c_in, seq_len).astype(np.float32)
        out  = sess.run(None, {"aggregate_power": inp})
        print(f"  ONNX runtime check OK  output shape={out[0].shape}")
        return True
    except ImportError:
        print("  onnxruntime not installed – skipping runtime check")
        return False


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
def main():
    X, y, splits = load_appliances_energy()
    dls = build_dataloaders(X, y, splits)

    tst_learn     = train_tst(dls)
    patchtst_learn = train_patchtst(dls)

    onnx_paths = {}
    for learn, name in [(tst_learn, "TST"), (patchtst_learn, "PatchTST")]:
        path = export_onnx(learn, name)
        verify_onnx(path, dls.vars, dls.len)
        onnx_paths[name] = path

    print("\nONNX models ready for ST Edge AI upload:")
    for name, path in onnx_paths.items():
        print(f"  {name}: {path}")

    return onnx_paths


if __name__ == "__main__":
    main()
