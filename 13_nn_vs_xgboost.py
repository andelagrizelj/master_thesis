import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import time
import os
from multimodal_architecture import MultiModalNet, evaluate, test_loader, train_losses, val_maes, scaler_bert, scaler_num, scaler_vae

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

model = MultiModalNet(
    n_numeric=13,
    n_bert=64,
    n_vae=32,
    cat_cardinalities=6,
    emb_dim=8,
    hidden_dim=64,
    dropout=0.2,
).to(device)

# Load results of the final version of Multi-Modal Neural Network
model.load_state_dict(torch.load('../models/multimodal_nn_best.pt'))
y_pred_nn, y_true_nn = evaluate(model, test_loader)

mae_nn  = mean_absolute_error(y_true_nn, y_pred_nn)
rmse_nn = np.sqrt(mean_squared_error(y_true_nn, y_pred_nn))
r2_nn   = r2_score(y_true_nn, y_pred_nn)

# ============================================================================
# STEP 11: COMPARE TO XGBOOST BASELINE
# ============================================================================
xgboost_mae, xgboost_rmse, xgboost_r2 = 3.266, 4.723, 0.387

print("\n" + "="*70)
print("MODEL COMPARISON")
print("="*70)
print(f"{'Model':<25} {'MAE':>10} {'RMSE':>10} {'R²':>10}")
print("-"*70)
print(f"{'XGBoost':<25} {xgboost_mae:>10.3f} {xgboost_rmse:>10.3f} {xgboost_r2:>10.3f}")
print(f"{'Multi-Modal NN':<25} {mae_nn:>10.3f} {rmse_nn:>10.3f} {r2_nn:>10.3f}")
print("-"*70)

if mae_nn < xgboost_mae:
    print(f"Multi-Modal NN wins by {xgboost_mae - mae_nn:.3f} weeks!")
else:
    print(f"XGBoost still ahead by {mae_nn - xgboost_mae:.3f} weeks.")

# ============================================================================
# STEP 12: PLOT TRAINING CURVES
# ============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(train_losses, label='Train Loss (Huber)', color='steelblue')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
ax1.set_title('Training Loss')
ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(val_maes, label='Validation MAE', color='red')
ax2.axhline(y=xgboost_mae, color='blue', linestyle='--',
            label=f'XGBoost MAE ({xgboost_mae:.3f})')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('MAE (weeks)')
ax2.set_title('Validation MAE vs XGBoost')
ax2.legend(); ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../figures/nn_training_curves.png', dpi=300)
plt.show()

# ============================================================================
# STEP 13: SAVE MODEL + SCALERS
# ============================================================================
import joblib

torch.save(model.state_dict(), '../models/multimodal_nn_final.pt')
joblib.dump(scaler_num,  '../models/scaler_num.pkl')
joblib.dump(scaler_bert, '../models/scaler_bert.pkl')
joblib.dump(scaler_vae,  '../models/scaler_vae.pkl')

print("Model + scalers saved.")