import torch
import pandas as pd

# 1) Load model
model = torch.load("informer_full_model.pt", map_location="cpu", weights_only=False)
model.eval()

# 2) Load your demand CSV
df = pd.read_csv("demand_forecast_200.csv", parse_dates=["date"])
values = df["demand"].values.astype("float32")

# Assume model expects seq_len=96, predict next 12 steps
seq_len = 96
out_len = 12

if len(values) < seq_len:
    raise ValueError("Need at least 96 data points to make a prediction.")

# 3) Prepare inputs
enc_input = torch.tensor(values[-seq_len:], dtype=torch.float32).view(1, seq_len, 1)
dec_input = torch.cat([enc_input[:, -1:, :], torch.zeros(1, out_len-1, 1)], dim=1)

# 4) Run prediction
with torch.no_grad():
    output = model(enc_input, dec_input)

print("Predictions (scaled):", output[0, :, 0].tolist())



# import torch

# # --------- Step 1: Load the full model ---------
# # Since the file informer_full_model.pt contains the full model (not just weights),
# # we load it directly
# model = torch.load("informer_full_model.pt", map_location="cpu", weights_only=False)
# model.eval()

# # --------- Step 2: Create dummy data to test the model ---------
# batch_size = 1
# seq_len = 96      # input sequence length (past demand history)
# label_len = 48    # decoder known sequence
# out_len = 24      # forecast steps into the future
# features = 1      # number of features the model expects

# # Random inputs (just for testing)
# enc_input = torch.randn(batch_size, seq_len, features)
# dec_input = torch.randn(batch_size, label_len + out_len, features)

# # --------- Step 3: Run the model ---------
# with torch.no_grad():
#     output = model(enc_input, dec_input)

# # --------- Step 4: Show results ---------
# print("✅ Output shape:", output.shape)   # should be [1, 24, 7]
# print("📈 Predicted demand (first 5 values of feature 1):")
# print(output[0, :, 0][:5])  # just print first 5 predictio
