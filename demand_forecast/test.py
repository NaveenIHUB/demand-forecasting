import torch

# Load the model
model = torch.load("informer_full_model.pt", map_location="cpu", weights_only=False)
model.eval()

# Example: input sequence of 96 timesteps (batch_size=1, seq_len=96, features=1)
enc_input = torch.randn(1, 96, 1)  # random fake demand history
dec_input = torch.randn(1, 12, 1)  # random decoder start

# Run the model
with torch.no_grad():
    output = model(enc_input, dec_input)

print("✅ Output shape:", output.shape)
print("📈 Predicted values (first 5):", output[0, :5, 0])
