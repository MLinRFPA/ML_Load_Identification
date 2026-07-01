import os

import torch

from mat_input import load_feature_data
from model_runner import build_model, prepare_input_tensor, run_batched_inference
from plot_utils import plot_gamma_polar_comparison


# ============================================================
# 1. Load data
# ============================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
amp_enabled = device.type == "cuda"
amp_device_type = device.type
print(f"Running inference on device: {device}")

package_dir = os.path.dirname(os.path.abspath(__file__))
input_mat = os.path.join(package_dir, "testdata", "test_data_set_1.mat")
show_plot = True

print("Loading test dataset...")
mat_feature_data = load_feature_data(
    input_mat,
    channel_names=["eSTA", "eGD"],
)
Xall = mat_feature_data.features
Yall = mat_feature_data.targets
field_keys = mat_feature_data.field_names

if Yall is None:
    raise ValueError("YTrain is required in the input .mat file for result display.")

Xtest_tensor = prepare_input_tensor(Xall, device)
Ytest_tensor = torch.tensor(Yall, dtype=torch.float32).to(device, non_blocking=True)

num_samples, num_channels, num_pav, num_freq = Xtest_tensor.shape
num_parameters = Ytest_tensor.shape[1]
dataset_name = os.path.splitext(os.path.basename(input_mat))[0]
print(f"Dataset          : {dataset_name}")
print(f"Field keys       : {field_keys}")
print(f"Test samples     : {num_samples}")
print(f"N_Channels       : {num_channels}")
print(f"N_Pav            : {num_pav}")
print(f"N_Freq           : {num_freq}")
print(f"N_Parameter      : {num_parameters}")


# ============================================================
# 2. Load pre-trained model
# ============================================================
checkpoint_dir = os.path.join(package_dir, "checkpoints")
model_filename = "model_trial_000_53.8dB.pth"
model_path = os.path.join(checkpoint_dir, model_filename)

print(f"\nLoading model from:\n  {model_path}")
model = build_model(
    checkpoint_path=model_path,
    input_shape=(num_channels, num_pav, num_freq, num_samples),
    output_dim=num_parameters,
    device=device,
)
print("Model loaded successfully.")


# ============================================================
# 3. Run inference
# ============================================================
with torch.no_grad(), torch.amp.autocast(device_type=amp_device_type, enabled=amp_enabled):
    y_pred = run_batched_inference(model, Xtest_tensor)

Ypred_tensor = torch.tensor(y_pred, dtype=torch.float32).to(device, non_blocking=True)

rmse = torch.sqrt(torch.mean((Ytest_tensor - Ypred_tensor) ** 2)).item()
print(f"\nRMSE: {rmse:.6f}")


# ============================================================
# 4. Display the results
# ============================================================
Ytest_np = Ytest_tensor.detach().cpu().numpy()
Ypred_np = Ypred_tensor.detach().cpu().numpy()

print("\nSample-wise results:")
for idx in range(num_samples):
    print(
        f"{idx:02d} | "
        f"YTrue=({Ytest_np[idx, 0]: .4f}, {Ytest_np[idx, 1]: .4f}) | "
        f"YPred=({Ypred_np[idx, 0]: .4f}, {Ypred_np[idx, 1]: .4f})"
    )

output_dir = os.path.join(package_dir, "outputs")
os.makedirs(output_dir, exist_ok=True)
plot_path = os.path.join(output_dir, f"{os.path.splitext(model_filename)[0]}_{dataset_name}.png")

plot_rmse = plot_gamma_polar_comparison(
    y_true=Ytest_tensor,
    y_pred=Ypred_tensor,
    show_plot=show_plot,
    save_path=plot_path,
)

print(f"\nPlot saved to    : {plot_path}")
print(f"RMSE (manual)    : {rmse:.6f}")
print(f"RMSE (plot)      : {plot_rmse:.6f}")
