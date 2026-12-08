# Oversmoothing Experiments in Deep GNNs

This directory corresponds to the paper [*Solving Oversmoothing in GNNs via Nonlocal Message Passing: Algebraic Smoothing and Depth Scalability*](https://arxiv.org/abs/2512.08475).

| Paper | Code |
| --- | --- |
| Eq. (6), Laplacian energy weighted by `deg(i)+1` | `LaplacianEnergy` in `layers.py`, with node weights provided by `data.py` |
| Eq. (8), Multi-head sparse self-attention | `SparseSelfAttention` in `layers.py` |
| Eqs. (9) and (10), Post-LN and Pre-LN | `SANBlock` in `models.py` |
| Eq. (19), Per-head message scaling | `--model SAN --mode nonlocal`, where each head computes a graph-level scalar using its own `P_h X` |

## Usage

The environment requires PyTorch 2.4+, PyTorch Geometric, NumPy, SciPy, and Matplotlib. Training automatically selects CPU or CUDA, which can be overridden with `--device`. Run the following commands from this directory:

```powershell
python main.py --model SAN --mode nonlocal --data cora --nlayer 32 --epochs 100
python main.py --model SAN --mode pre --data cora --nlayer 32 --seed 0
python main.py --model SAN --mode post --data cora --nlayer 32 --seed 0
python "evaluate energy.py" --data cora --nlayer 256 --output cora-energy.png
