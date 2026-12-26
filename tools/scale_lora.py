"""usage: scale_adapter.py SRC_RUN_DIR STEP ALPHA DST_RUN_DIR
Writes DST_RUN_DIR/checkpoint-STEP whose LoRA update is ALPHA times the original (lora_B scaled)."""
import sys, os, shutil
from safetensors.torch import load_file, save_file
src, step, alpha, dst = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
sd = os.path.join(src, f"checkpoint-{step}")
dd = os.path.join(dst, f"checkpoint-{step}")
os.makedirs(dd, exist_ok=True)
for f in os.listdir(sd):
    if f in ("optimizer.pt", "scheduler.pt", "rng_state.pth") or f.startswith("rng_state"):
        continue
    if f != "adapter_model.safetensors":
        shutil.copy(os.path.join(sd, f), dd)
w = load_file(os.path.join(sd, "adapter_model.safetensors"))
n = 0
for k in w:
    if "lora_B" in k:
        w[k] = (w[k].float() * alpha).to(w[k].dtype)
        n += 1
save_file(w, os.path.join(dd, "adapter_model.safetensors"), metadata={"format": "pt"})
print("scaled", n, "lora_B tensors by", alpha, "->", dd)
