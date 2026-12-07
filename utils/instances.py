import os 
import random
import urllib.request
import zipfile
import numpy as np

DATA_DIR = "data"
instances = os.path.join(DATA_DIR, "instances.txt")

def get_instances():
    if not os.path.exists(DATA_DIR):
        os.makedirs(os.path.join(DATA_DIR, "raw"), exist_ok=True)
        os.makedirs(os.path.join(DATA_DIR, "bernardino_paias"), exist_ok=True)
        os.makedirs(os.path.join(DATA_DIR, "toulis_zachariadis"), exist_ok=True)
        os.makedirs(os.path.join(DATA_DIR, "ref_solutions_bp"), exist_ok=True)
        os.makedirs(os.path.join(DATA_DIR, "ref_solutions_tz"), exist_ok=True)
    
        bp_zip = os.path.join(DATA_DIR, "raw", "bernardino_paias.zip")
        tz_zip = os.path.join(DATA_DIR, "raw", "fcvrp.zip")
        
        urllib.request.urlretrieve("https://www.dropbox.com/sh/fndj2koc3nuwrw9/AABCntHA1iarAhUlqFiYkVKfa?dl=1", bp_zip)
        urllib.request.urlretrieve("https://github.com/KostasToulis/FCVRP/archive/refs/heads/main.zip", tz_zip)
    
        with zipfile.ZipFile(bp_zip) as z:
                for m in z.namelist():
                    if m.endswith(".txt"):
                        with open(os.path.join(DATA_DIR, "bernardino_paias", os.path.basename(m)), "wb") as f:
                            f.write(z.read(m))

        folders = {
            "New_Instances": "toulis_zachariadis",
            "Original_Dataset_Solutions": "ref_solutions_bp",
            "New_Dataset_Solutions": "ref_solutions_tz",
            }
        
        with zipfile.ZipFile(tz_zip) as z:
            for m in z.namelist():
                parts = m.split("/")
                if m.endswith(".txt") and len(parts) >= 3 and parts[1] in folders:
                    with open(os.path.join(DATA_DIR, folders[parts[1]], os.path.basename(m)), "wb") as f:
                        f.write(z.read(m))
    
    if not os.path.exists(instances):
        rng = random.Random(2026)
        bp = sorted(f for f in os.listdir(os.path.join(DATA_DIR, "bernardino_paias")) if f.endswith(".txt"))
        tz = sorted(f for f in os.listdir(os.path.join(DATA_DIR, "toulis_zachariadis")) if f.endswith(".txt"))

        selected = [f"bernardino_paias/{f}" for f in sorted(rng.sample(bp, 70))]
        selected += [f"toulis_zachariadis/{f}" for f in sorted(rng.sample(tz, 26))]

        with open(instances, "w", encoding="utf-8") as f:
            f.write("\n".join(selected) + "\n")
            
def read_instance(instance_path):
    with open(instance_path, encoding="utf-8") as f:
        values = f.read().split()

    n, L, V, Q, K = (int(x) for x in values[:5])
    matrix_start = 5 + 3 * L
    n_l = np.array(values[5:5 + L], dtype=np.int64)
    v_l = np.array(values[5 + L:5 + 2 * L], dtype=np.int64)
    d_l = np.array(values[5 + 2 * L:matrix_start], dtype=np.int64)

    size = n + 1
    c = np.array(values[matrix_start:matrix_start + size * size], dtype=np.int64).reshape(size, size)

    family = np.concatenate(([-1], np.repeat(np.arange(L), n_l))).astype(np.int64)
    demand = np.concatenate(([0], np.repeat(d_l, n_l))).astype(np.int64)
    name = os.path.splitext(os.path.basename(instance_path))[0]

    print(f"{name}: n={n}, L={L}, V={V}, Q={Q}, K={K}")
    return name, n, L, V, Q, K, n_l, v_l, d_l, c, family, demand