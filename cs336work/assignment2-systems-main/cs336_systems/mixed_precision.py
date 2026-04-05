import torch
import torch.nn as nn


class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.ln(x)
        x = self.fc2(x)
        return x

# torch.autocast("cuda", dtype=torch.float16)
# 使用混合精度的方法
def _print_grad_dtype(name: str, p: torch.nn.Parameter | None) -> None:
    if p is None:
        print(f"{name}: <no parameter>")
        return
    if p.grad is None:
        print(f"{name}.grad: None")
        return
    print(f"{name}.grad dtype:", p.grad.dtype)

# torch.autocast("cuda", dtype=torch.float16)
# 使用混合精度的方法
def main():
    with torch.autocast("cuda", dtype=torch.float16):
        model = ToyModel(10, 10)
        model.to("cuda")
        x = torch.randn(10, 10).to("cuda")
        y = model(x)
    print("logit is type: ", y.dtype)
    loss = y.sum()
    loss.backward()

    for name, param in model.named_parameters():
        print(name, param.dtype)

    _print_grad_dtype("fc1.weight", model.fc1.weight)
    _print_grad_dtype("fc1.bias", model.fc1.bias)
    _print_grad_dtype("ln.weight", model.ln.weight)
    _print_grad_dtype("ln.bias", model.ln.bias)
    _print_grad_dtype("fc2.weight", model.fc2.weight)
    _print_grad_dtype("fc2.bias", model.fc2.bias)


if __name__ == "__main__":
    main()