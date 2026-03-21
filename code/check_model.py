import torch

ckpt = torch.load("./runs_densenet169/best.pt", map_location="cpu")

best_val_mae = ckpt["best_val_mae"]
epoch = ckpt["epoch"]

print("best_val_mae =", best_val_mae)
print("saved at epoch =", epoch)
