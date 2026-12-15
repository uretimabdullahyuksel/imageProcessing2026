import os, sys, torch
sys.path.insert(0, os.path.dirname(__file__))
from train_cls import make_model, IN, ROOT
run = sys.argv[1] if len(sys.argv) > 1 else "cls"
m = make_model(); m.load_state_dict(torch.load(f"{ROOT}/runs/{run}/best.pt")); m.eval()
out = f"{ROOT}/runs/{run}/kontak_cls.onnx"
torch.onnx.export(m, torch.zeros(1, 3, IN, IN), out, input_names=["input"], output_names=["logits"],
                  dynamic_axes={"input": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)
print("yazildi", out, os.path.getsize(out))
