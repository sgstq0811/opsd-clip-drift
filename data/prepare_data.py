"""Build the training data and the held-out sets used in the paper.
Usage: python data/prepare_data.py OUTDIR      (then export OPSD_DATA=OUTDIR)

OUTDIR/train_clean/train-{0,1}.parquet  siyanzhao/Openthoughts_math_30k_opsd, same rows, parquet schema metadata removed
                                        (datasets 3.6 cannot read the List feature type stored in the metadata)
OUTDIR/aime_2022.parquet, aime_2023.parquet   held-out problems (30 each) from AI-MO/aimo-validation-aime
The printed hashes must match EXPECTED below.
"""
import glob, hashlib, os, sys
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

EXPECTED = {
    "train-0.parquet": (14717, "953af8e2f851c6b878ee44e4551abf2bbd64ddc26a81a26d9e4704a46e695de3"),
    "train-1.parquet": (14717, "a59e396e5d3beb64fc47a8cc8157c47088a914d8bb6352f36550b433a4a704b5"),
    "aime_2022.parquet": (30, "ec28959988efac300c7c51be98bb5d8bba6f66b6432e28abec09b4009aeb00bd"),
    "aime_2023.parquet": (30, "bdde4e573c5099b76dd1200b544b1e145eb3d2efd6f92969e8be9e70b6b46a10"),
}


def check(name, table):
    h = hashlib.sha256("\n".join(table.column("problem").to_pylist()).encode()).hexdigest()
    ok = (table.num_rows, h) == EXPECTED[name]
    print(f"{name}: rows {table.num_rows} sha256(problem column) {h} {'OK' if ok else 'MISMATCH'}")
    return ok


out = sys.argv[1]
os.makedirs(os.path.join(out, "train_clean"), exist_ok=True)
good = True

src = snapshot_download("siyanzhao/Openthoughts_math_30k_opsd", repo_type="dataset")
files = sorted(glob.glob(os.path.join(src, "data", "*.parquet")))
assert len(files) == 2, files
for i, f in enumerate(files):
    t = pq.read_table(f).replace_schema_metadata(None)
    name = f"train-{i}.parquet"
    pq.write_table(t, os.path.join(out, "train_clean", name))
    good &= check(name, t)

src = snapshot_download("AI-MO/aimo-validation-aime", repo_type="dataset")
t = pq.read_table(sorted(glob.glob(os.path.join(src, "**", "*.parquet"), recursive=True))[0])
for year in ("2022", "2023"):
    keep = [f"/{year}_AIME" in u for u in t.column("url").to_pylist()]
    ty = t.filter(keep).select(["id", "problem", "solution", "answer", "url"]).replace_schema_metadata(None)
    name = f"aime_{year}.parquet"
    pq.write_table(ty, os.path.join(out, name))
    good &= check(name, ty)

sys.exit(0 if good else "some files differ from the ones used in the paper")
