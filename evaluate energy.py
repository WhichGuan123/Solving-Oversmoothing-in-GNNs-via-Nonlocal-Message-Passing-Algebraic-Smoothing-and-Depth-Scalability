import argparse

import matplotlib
matplotlib.use("TkAgg") 
import matplotlib.pyplot as plt
import torch

from main import build_model, load_experiment_data
from parse import parser_add_main_args
from utils import evalenergy


def main():
    parser = argparse.ArgumentParser(description="Plot layerwise Laplacian energy at initialization")
    parser_add_main_args(parser)
    parser.set_defaults(model="SAN")
    parser.add_argument("--output", help="Save the figure to this path")
    args = parser.parse_args()
    data = load_experiment_data(args)
    fig, ax = plt.subplots()
    modes = ("pre", "post", "nonlocal") if args.model == "SAN" else (None,)
    for mode in modes:
        torch.manual_seed(args.seed)
        model = build_model(args, data, mode)
        energy = evalenergy(model, data).cpu()
        ax.plot(range(1, len(energy) + 1), energy.masked_fill(energy <= 0, torch.nan),
                label=mode or args.model)
    ax.set(xscale="log", yscale="log", title=args.data, xlabel="Layer", ylabel="Laplacian energy")
    ax.legend()
    if args.output:
        fig.savefig(args.output, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
