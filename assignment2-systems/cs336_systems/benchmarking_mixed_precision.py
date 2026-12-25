import torch
from torch import nn

class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()
    def forward(self, x):
        print(f"dtype of parameter: {next(self.parameters()).dtype}")
        x = self.relu(self.fc1(x))
        print(f"dtype of fc1: {x.dtype}")
        x = self.ln(x)
        print(f"dtype of ln: {x.dtype}")
        x = self.fc2(x)
        print(f"dtype of logits: {x.dtype}")
        return x

# from torch.

def test_model(warm_up=10):
    model = ToyModel(in_features=64, out_features=64)
    model.to(device=torch.device("cuda"))
    x = torch.rand((4, 64), device=torch.device("cuda")) * (10 - 5) + 5
    y = x.pow(2) + x + 2
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        pred = model(x)
        mse = nn.MSELoss()
        loss = mse(y, pred)
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                print(f"dtype of loss: {p.dtype}")
                break 
        print(f"dtype of loss: {loss.dtype}")
    
        

        
if __name__=="__main__":
    test_model()