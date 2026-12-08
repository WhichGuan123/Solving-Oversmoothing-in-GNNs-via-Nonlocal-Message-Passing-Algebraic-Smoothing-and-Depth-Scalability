import argparse
import logging
from pathlib import Path

import torch

import models
from data import load_data
from parse import parser_add_main_args
from utils import test, train, val

OUT_PATH = Path(__file__).resolve().parent / "results"


def load_experiment_data(args):
    torch.manual_seed(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    split = args.split or ("random" if args.model == "SAN" else "legacy")
    return load_data(args.data, cuda=device == "cuda", split=split, seed=args.seed)


def build_model(args, data, mode=None):
    options = dict(nlayer=args.nlayer, nhead=args.nhead)
    if args.model == "SAN":
        options.update(mode=mode or args.mode, dropout=args.dropout)
    model = getattr(models, args.model)(data.num_features, args.hid, int(data.y.max()) + 1, **options)
    return model.to(data.x.device)


def main():
    parser = argparse.ArgumentParser(description="Train a node classifier")
    parser_add_main_args(parser)
    args = parser.parse_args()
    paper_model = args.model == "SAN"
    post_norm = paper_model and args.mode != "pre"
    epochs = args.epochs if args.epochs is not None else (5000 if paper_model else 1000)
    lr = args.lr if args.lr is not None else (1e-4 if post_norm else 1e-3)
    warmup = args.warmup if args.warmup is not None else (min(100, epochs) if post_norm else 0)
    if epochs < 1 or warmup < 0 or warmup > epochs:
        parser.error("Expected epochs >= 1 and 0 <= warmup <= epochs")

    logging.basicConfig(format="%(message)s", level=getattr(logging, args.log.upper()))
    data = load_experiment_data(args)
    model = build_model(args, data)
    optimizer = torch.optim.Adam(model.parameters(), lr, weight_decay=args.wd)
    criterion = torch.nn.CrossEntropyLoss()
    OUT_PATH.mkdir(exist_ok=True)
    mode = f"-{args.mode}" if paper_model else ""
    split = args.split or ("random" if paper_model else "legacy")
    prefix = f"{args.data}-{args.model}{mode}-L{args.nlayer}-{split}-seed{args.seed}"
    best_acc_path = OUT_PATH / f"{prefix}-best-acc.pt"
    best_loss_path = OUT_PATH / f"{prefix}-best-loss.pt"
    best_acc, best_loss = -float("inf"), float("inf")
    for epoch in range(1, epochs + 1):
        if epoch <= warmup:
            optimizer.param_groups[0]["lr"] = lr * epoch / warmup
        train_loss, train_acc = train(model, optimizer, criterion, data)
        val_loss, val_acc = val(model, criterion, data)
        logging.debug("Epoch %d train %.3f / %.3f val %.3f / %.3f",
                      epoch, train_loss, train_acc, val_loss, val_acc)
        if val_acc > best_acc:
            best_acc = val_acc.item()
            torch.save(model.state_dict(), best_acc_path)
        if val_loss < best_loss:
            best_loss = val_loss.item()
            torch.save(model.state_dict(), best_loss_path)

    model.load_state_dict(torch.load(best_acc_path, map_location=data.x.device, weights_only=True))
    val_loss, val_acc = val(model, criterion, data)
    test_loss, test_acc = test(model, criterion, data)
    logging.info("Validation loss %.3f accuracy %.3f", val_loss, val_acc)
    logging.info("Test loss %.3f accuracy %.3f", test_loss, test_acc)


if __name__ == "__main__":
    main()
