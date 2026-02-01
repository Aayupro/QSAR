import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# --- LOAD DATA ---
X_scaled = np.load('X_scaled.npy')
y = np.load('y.npy')

# Fix: y is already a numpy array from np.load
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)

# --- LSTM ARCHITECTURE ---
class QSAR_LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 16, batch_first=True)
        self.fc = nn.Linear(16, 1)

    def forward(self, x):
        x = x.unsqueeze(-1) # Add feature dimension for LSTM
        _, (hn, _) = self.lstm(x)
        return self.fc(hn[-1])

# --- TRAINING LOOP ---
model = QSAR_LSTM()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

print("Starting Deep Learning Training...")
for epoch in range(101):
    model.train()
    optimizer.zero_grad()
    outputs = model(X_tensor)
    loss = criterion(outputs, y_tensor)
    loss.backward()
    optimizer.step()
    if epoch % 20 == 0:
        print(f'Epoch {epoch}, Loss: {loss.item():.4f}')

print("SUCCESS: Deep Learning model trained.")