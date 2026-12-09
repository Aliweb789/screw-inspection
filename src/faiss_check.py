"""Run in a process WITHOUT torch: python src/faiss_check.py <npz with bank,q,dist_torch>. Confirms FAISS exact search
returns the same nearest-neighbour distances as the torch/MPS search used in the pipeline, and times it."""
import sys, time, numpy as np, faiss
z = np.load(sys.argv[1]); bank, q, ref = z["bank"], z["q"], z["dist"]
faiss.omp_set_num_threads(1); t = time.time()
idx = faiss.IndexFlatL2(bank.shape[1]); idx.add(bank); d, _ = idx.search(q, 1); dt = time.time() - t
d = np.sqrt(np.maximum(d[:, 0], 0))
print(f"faiss {dt:.2f}s for {len(q)} queries x {len(bank)} bank; max |faiss - torch| = {np.abs(d - ref).max():.2e}")
