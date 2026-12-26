# Uniform average of LoRA updates dW_k = scale*B_k@A_k over checkpoints, merged into the base weights.
import sys, json, os, shutil, torch
from safetensors.torch import load_file, save_file
base, out, cks = sys.argv[1], sys.argv[2], sys.argv[3:]
cfg = json.load(open(os.path.join(cks[0], "adapter_config.json")))
scale = cfg["lora_alpha"] / cfg["r"]
acc = {}
for ck in cks:
    sd = load_file(os.path.join(ck, "adapter_model.safetensors"))
    for k in sd:
        if ".lora_A." in k:
            kb = k.replace(".lora_A.", ".lora_B.")
            tgt = k.split("base_model.model.", 1)[1].replace(".lora_A.weight", ".weight")
            dw = scale * (sd[kb].float() @ sd[k].float())
            acc[tgt] = acc.get(tgt, 0) + dw / len(cks)
os.makedirs(out, exist_ok=True)
idx = json.load(open(os.path.join(base, "model.safetensors.index.json"))) if os.path.exists(os.path.join(base, "model.safetensors.index.json")) else None
files = sorted(set(idx["weight_map"].values())) if idx else ["model.safetensors"]
used = set()
for f in files:
    w = load_file(os.path.join(base, f))
    for k in w:
        if k in acc:
            w[k] = (w[k].float() + acc[k]).to(w[k].dtype); used.add(k)
    save_file(w, os.path.join(out, f), metadata={"format": "pt"})
assert used == set(acc), f"unmatched {list(set(acc)-used)[:3]}"
for f in os.listdir(base):
    if not f.endswith(".safetensors") and os.path.isfile(os.path.join(base, f)):
        shutil.copy(os.path.join(base, f), out)
print("merged", len(used), "matrices from", len(cks), "checkpoints, scale", scale)
