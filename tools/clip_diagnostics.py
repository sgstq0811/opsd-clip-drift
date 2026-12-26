"""Clip diagnostics of Table 1 / Appendix I.
Step 1 (rollouts from the adapter's own policy):  python clip_diagnostics.py gen  --adapter CKPT --rollouts roll.json
Step 2 (gradients with / without the clip and with the sign-preserving bound):
                                                  python clip_diagnostics.py grad2 --adapter CKPT --rollouts roll.json --out diag.json
Defaults: 8 batches x 32 rollouts, temperature 1.1, clip c = 0.05, micro-batch weighting of training (groups of 4).
Combined from the two scripts that produced the paper numbers (r20.py "gen", r20c.py "grad2"); only paths were changed.
"""
import os, sys, json, glob, random, argparse, math
import pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("mode"); ap.add_argument("--adapter"); ap.add_argument("--rollouts"); ap.add_argument("--out")
ap.add_argument("--n_batches", type=int, default=8); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
BASE = os.environ.get("OPSD_BASE_MODEL", "Qwen/Qwen3-1.7B")
TRANS = ("\n\nAfter reading the reference solution above, make sure you truly understand "
 "the reasoning behind each step — do not copy or paraphrase it. Now, using your "
 "own words and independent reasoning, derive the same final answer to the problem above. "
 "Think step by step, explore different approaches, and don\x27t be afraid to backtrack "
 "or reconsider if something doesn\x27t work out:\n")
def prompts(tok, problem, solution):
    su = f"Problem: {problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    sp = tok.apply_chat_template([{"role": "user", "content": su}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    tu = (f"Problem: {problem}\n\nHere is a reference solution to this problem:\n=== Reference Solution Begin ===\n{solution}\n=== Reference Solution End ===\n"
          f"{TRANS}\nPlease reason step by step, and put your final answer within \\boxed{{}}.")
    tp = tok.apply_chat_template([{"role": "user", "content": tu}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
    return sp, tp
def load_problems():
    fs = sorted(glob.glob(os.path.join(os.environ.get("OPSD_DATA", "data"), "train_clean", "*.parquet")))
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    idx = random.Random(a.seed).sample(range(len(d)), a.n_batches * a.bs)
    return [(int(i), d.iloc[i]["problem"], d.iloc[i]["solution"]) for i in idx]

if a.mode == "gen":
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    tok = AutoTokenizer.from_pretrained(BASE)
    probs = load_problems()
    sps = [prompts(tok, p, s)[0] for _, p, s in probs]
    llm = LLM(model=BASE, dtype="bfloat16", enable_lora=True, max_lora_rank=64, gpu_memory_utilization=0.8, max_model_len=4096, enforce_eager=False)
    sp = SamplingParams(n=1, temperature=1.1, top_p=0.95, top_k=20, max_tokens=1024, seed=a.seed)
    outs = llm.generate(sps, sp, lora_request=LoRARequest("ad", 1, a.adapter))
    res = [{"idx": probs[i][0], "gen": list(o.outputs[0].token_ids), "finish": o.outputs[0].finish_reason} for i, o in enumerate(outs)]
    json.dump(res, open(a.rollouts, "w"))
    print("saved", len(res), "mean_len", sum(len(r["gen"]) for r in res) / len(res))
elif a.mode == "grad2":
    import torch, torch.nn.functional as F
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(BASE)
    probs = {p[0]: p for p in load_problems()}
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda()
    model = PeftModel.from_pretrained(model, a.adapter, is_trainable=True)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    R = json.load(open(a.rollouts))
    TEMP, CLIP = 1.1, 0.05
    def flat():
        return torch.cat([p.grad.detach().float().flatten() for p in params])
    def per_sample(r):
        _, prob, sol = probs[r["idx"]]
        sp, tp = prompts(tok, prob, sol)
        spi = tok(sp, add_special_tokens=False)["input_ids"]; tpi = tok(tp, add_special_tokens=False)["input_ids"]
        g = r["gen"]; G = len(g)
        s = torch.tensor([spi + g]).cuda(); t = torch.tensor([tpi + g]).cuda()
        with torch.no_grad(), model.disable_adapter():
            tl = model(input_ids=t).logits[0, len(tpi) - 1:-1].float()
        zs = model(input_ids=s).logits
        zl = zs[0, len(spi) - 1:-1].float()
        tlp = F.log_softmax(tl / TEMP, -1); slp = F.log_softmax(zl / TEMP, -1)
        raw = F.kl_div(slp, tlp, reduction="none", log_target=True)
        Sc = raw.clamp(max=CLIP).sum(); Su = raw.sum()
        gzc = torch.autograd.grad(Sc, zs, retain_graph=True)[0]
        gzu = torch.autograd.grad(Su, zs, retain_graph=True)[0]
        sc = torch.where(raw > CLIP, CLIP / raw.clamp(min=CLIP), torch.ones_like(raw)).detach()
        Ss = (raw * sc).sum()
        gzs = torch.autograd.grad(Ss, zs, retain_graph=True)[0]
        model.zero_grad(set_to_none=True); zs.backward(gzc, retain_graph=True); gc_ = flat()
        model.zero_grad(set_to_none=True); zs.backward(gzu, retain_graph=True); gu_ = flat()
        model.zero_grad(set_to_none=True); zs.backward(gzs); gs_ = flat()
        with torch.no_grad():
            clamped = raw > CLIP
            pt = tlp.exp()
            anyc = clamped.any(-1)
            mass = (pt * clamped).sum(-1)
            am = tlp.argmax(-1)
            amc = clamped.gather(-1, am[:, None])[:, 0]
            sl_ = len(spi) - 1
            gc_am = gzc[0, sl_:sl_ + G].float().gather(-1, am[:, None])[:, 0]
            gu_am = gzu[0, sl_:sl_ + G].float().gather(-1, am[:, None])[:, 0]
            gs_am = gzs[0, sl_:sl_ + G].float().gather(-1, am[:, None])[:, 0]
            st = {"n": G, "any": float(anyc.sum()), "mass": float(mass.sum()), "amc": float(amc.sum()),
                  "amc_down_c": float((amc & (gc_am > 0)).sum()), "amc_up_u": float((amc & (gu_am < 0)).sum()),
                  "amc_flip": float((amc & (gc_am > 0) & (gu_am < 0)).sum()), "amc_sp_up": float((amc & (gs_am < 0)).sum()), "amc_pt": float((pt.gather(-1, am[:, None])[:, 0] * amc).sum())}
        del zs, gzc, gzu, gzs, raw, tl, zl, tlp, slp
        return gc_, gu_, gs_, st
    tot = {}
    batches = []
    for b in range(a.n_batches):
        rows = R[b * a.bs:(b + 1) * a.bs]
        GC, GU, GS, ns = [], [], [], []
        for r in rows:
            gc_, gu_, gs_, st = per_sample(r); GC.append(gc_); GU.append(gu_); GS.append(gs_); ns.append(st["n"])
            for k, v in st.items(): tot[k] = tot.get(k, 0.0) + v
        n = len(rows); grp = 4
        A_c = torch.zeros_like(GC[0]); A_u = torch.zeros_like(GC[0]); A_s = torch.zeros_like(GC[0])
        for gi in range(n // grp):
            N = sum(ns[gi * grp:gi * grp + grp])
            for i in range(gi * grp, gi * grp + grp):
                A_c += GC[i] / ((n // grp) * N); A_u += GU[i] / ((n // grp) * N); A_s += GS[i] / ((n // grp) * N)
        d = (A_u - A_c).norm() / A_u.norm()
        c = torch.dot(A_u, A_c) / (A_u.norm() * A_c.norm())
        batches.append({"batch": b, "norm_unclamped": float(A_u.norm()), "norm_clamped": float(A_c.norm()), "removed_frac": float(d), "cos_uc": float(c), "norm_sp": float(A_s.norm()), "cos_su": float(torch.dot(A_s, A_u) / (A_s.norm() * A_u.norm())), "cos_sc": float(torch.dot(A_s, A_c) / (A_s.norm() * A_c.norm()))})
        print(json.dumps(batches[-1]), flush=True)
        del GC, GU, GS, A_c, A_u, A_s; torch.cuda.empty_cache()
    P = tot["n"]
    out = {"positions": P, "frac_any_clamped": tot["any"] / P, "teacher_mass_on_clamped": tot["mass"] / P, "frac_argmax_clamped": tot["amc"] / P,
           "argmax_clamped__grad_down_with_clamp": tot["amc_down_c"] / max(tot["amc"], 1), "argmax_clamped__grad_up_without_clamp": tot["amc_up_u"] / max(tot["amc"], 1),
           "argmax_clamped__sign_flipped": tot["amc_flip"] / max(tot["amc"], 1), "argmax_clamped__sp_grad_up": tot["amc_sp_up"] / max(tot["amc"], 1), "norm_sp_mean": sum(x["norm_sp"] for x in batches) / len(batches), "cos_su_mean": sum(x["cos_su"] for x in batches) / len(batches), "cos_sc_mean": sum(x["cos_sc"] for x in batches) / len(batches), "teacher_prob_of_clamped_argmax": tot["amc_pt"] / max(tot["amc"], 1),
           "removed_frac_mean": sum(x["removed_frac"] for x in batches) / len(batches), "cos_uc_mean": sum(x["cos_uc"] for x in batches) / len(batches), "batches": batches}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "batches"}))

else:
    sys.exit("mode must be gen or grad2")
