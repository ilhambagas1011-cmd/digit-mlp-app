# Jalankan di Google Colab (satu sel) atau lokal: python train.py
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.manual_seed(42)
X, y = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler().fit(X_train)

Xtr = torch.tensor(scaler.transform(X_train), dtype=torch.float32)
Xte = torch.tensor(scaler.transform(X_test), dtype=torch.float32)
ytr, yte = torch.tensor(y_train), torch.tensor(y_test)

model = nn.Sequential(
    nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.3),
    nn.Linear(64, 32), nn.ReLU(),
    nn.Linear(32, 10))
optimizer = torch.optim.Adam(model.parameters())
loss_fn = nn.CrossEntropyLoss()

for epoch in range(1, 51):
    model.train()
    for idx in torch.randperm(len(Xtr)).split(32):
        optimizer.zero_grad()
        loss = loss_fn(model(Xtr[idx]), ytr[idx])
        loss.backward()
        optimizer.step()
    if epoch % 10 == 0:
        print(f"Epoch {epoch}: loss {loss.item():.4f}")

model.eval()
with torch.no_grad():
    akurasi = (model(Xte).argmax(1) == yte).float().mean().item()
print(f"Akurasi test: {akurasi:.3f}")

torch.save({
    "state_dict": model.state_dict(),
    "mean": torch.tensor(scaler.mean_),
    "scale": torch.tensor(scaler.scale_),
    "akurasi": akurasi,
}, "model_digits.pth")

try:  # otomatis download jika dijalankan di Colab
    from google.colab import files
    files.download("model_digits.pth")
except ImportError:
    print("Model tersimpan: model_digits.pth")
