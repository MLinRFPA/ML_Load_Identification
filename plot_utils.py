import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


def plot_gamma_polar_comparison(y_true, y_pred, show_plot=True, save_path=None):
    if torch.is_tensor(y_true):
        y_true = y_true.detach().cpu().numpy()

    if torch.is_tensor(y_pred):
        y_pred = y_pred.detach().cpu().numpy()

    plt.figure(figsize=(12, 10))
    ax = plt.subplot(111, projection="polar")

    real_true = y_true[:, 0]
    imag_true = y_true[:, 1]
    real_pred = y_pred[:, 0]
    imag_pred = y_pred[:, 1]

    mag_true = np.sqrt(real_true ** 2 + imag_true ** 2)
    phase_true = np.arctan2(imag_true, real_true)

    mag_pred = np.sqrt(real_pred ** 2 + imag_pred ** 2)
    phase_pred = np.arctan2(imag_pred, real_pred)

    ax.scatter(phase_true, mag_true, alpha=0.5, color="blue", label="True")
    ax.scatter(phase_pred, mag_pred, alpha=0.5, color="red", label="Predicted")

    ax.set_rlim(0, 1)
    plt.title("True vs Predicted Reflection Coefficients")

    theta = np.linspace(0, 2 * np.pi, 100)
    ax.plot(theta, np.ones_like(theta), "k--", alpha=0.3, label="|Gamma| = 1")

    for vswr in [1.5, 2, 3, 5]:
        gamma_mag = (vswr - 1) / (vswr + 1)
        ax.plot(theta, np.ones_like(theta) * gamma_mag, "k:", alpha=0.2, label=f"VSWR = {vswr}")

    rmse = np.sqrt(np.mean((real_true - real_pred) ** 2 + (imag_true - imag_pred) ** 2))
    plt.figtext(0.5, 0.01, f"RMSE: {rmse:.4f}", ha="center", fontsize=12)

    plt.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

        excel_path = os.path.splitext(save_path)[0] + ".xlsx"
        pd.DataFrame(
            {
                "theta_val": phase_true,
                "gamma_mag_val": mag_true,
                "theta_cal": phase_pred,
                "gamma_mag_cal": mag_pred,
            }
        ).to_excel(excel_path, index=False)
        print(f"Saved plot to {save_path} and data to {excel_path}")

    if show_plot:
        plt.show()
    else:
        plt.close()

    return float(rmse)

