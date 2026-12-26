# Gram matrix <dW_i, dW_j> over checkpoints of one run, dW = (alpha/r) B A, summed over all LoRA matrices.
import sys, os, json, torch, numpy as np
from safetensors.torch import load_file
run, steps = sys.argv[1], [int(x) for x in sys.argv[2].split(',')]
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
sds = [load_file(os.path.join(run, f'checkpoint-{s}', 'adapter_model.safetensors')) for s in steps]
cfg = json.load(open(os.path.join(run, f'checkpoint-{steps[0]}', 'adapter_config.json')))
sc = cfg['lora_alpha'] / cfg['r']
n = len(steps); G = torch.zeros(n, n, dtype=torch.float64)
for k in sds[0]:
    if '.lora_A.' not in k: continue
    kb = k.replace('.lora_A.', '.lora_B.')
    W = torch.stack([(sc * sd[kb].to(dev).float() @ sd[k].to(dev).float()).flatten() for sd in sds]).double()
    G += (W @ W.T).cpu()
np.save(sys.argv[3], G.numpy()); print(run, 'done', G.diag().sqrt().numpy().round(4))
