import argparse
import csv
import math
import random
from pathlib import Path

import sacrebleu
import spacy
import torch
import torch.nn.functional as F

from data.multi30k import PAD, batches, encode, numericalize, read_split, tokenize, vocabulary
from model.transformer import Transformer, beam_search

BASE = dict(width=512, inner=2048, heads=8, layers=6, dropout=0.1)
SMALL = dict(width=64, inner=128, heads=4, layers=2, dropout=0.1)


def token_loss(logits, targets, smoothing):
    vocab = logits.size(-1)
    return F.cross_entropy(
        logits.flatten(0, 1),
        targets.flatten(),
        ignore_index=PAD,
        reduction="sum",
        label_smoothing=smoothing * vocab / (vocab - 1),
    )


def epoch(model, data, batch, device, optimizer=None, warmup=4000, lr_mul=2.0):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = count = 0
    with torch.set_grad_enabled(training):
        for src, tgt in batches(data, batch, shuffle=training):
            src, tgt = src.to(device), tgt.to(device)
            gold = tgt[:, 1:]
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(src, tgt[:, :-1])
            loss = token_loss(logits, gold, 0.1 if training else 0.0)
            if training:
                loss.backward()
                group = optimizer.param_groups[0]
                group["updates"] = group.get("updates", 0) + 1
                step = group["updates"]
                group["lr"] = lr_mul * model.scale * min(step ** (-0.5), step * warmup ** (-1.5))
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf"), error_if_nonfinite=True
                )
                optimizer.step()
            mask = gold.ne(PAD)
            count += mask.sum().item()
            correct += ((logits.argmax(-1) == gold) & mask).sum().item()
            loss_sum += loss.item()
    return loss_sum / count, correct / count


def fit(args, tokenizers, device):
    train = read_split(args.data, "train", tokenizers)
    valid = read_split(args.data, "val", tokenizers)
    words = vocabulary(train)
    index = {word: i for i, word in enumerate(words)}
    print(f"Multi30k: {len(train)} train, {len(valid)} validation, {len(words)} tokens")
    if args.quick:
        train, valid = train[:256], valid[:64]
    training, validation = numericalize(train, index), numericalize(valid, index)
    config = SMALL if args.quick else BASE
    model = Transformer(len(words), **config).to(device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters on {device}")
    opt = torch.optim.Adam(model.parameters(), betas=(0.9, 0.98), eps=1e-9)
    epochs, batch, warmup = (3, 16, 16) if args.quick else (args.epochs, args.batch, args.warmup)
    updates = epochs * math.ceil(len(train) / batch)
    print(f"{updates} updates, {warmup} warmup steps")
    if warmup > updates:
        print("Warning: the learning rate will still be warming up at the end.")
    best = float("inf")
    with (args.out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "epoch",
                "train_smoothed_loss",
                "train_accuracy",
                "valid_loss",
                "valid_accuracy",
                "valid_ppl",
                "lr",
            ]
        )
        for i in range(1, epochs + 1):
            loss, acc = epoch(
                model, training, batch, device, opt, warmup, 0.15 if args.quick else 2.0
            )
            val, vacc = epoch(model, validation, batch, device)
            writer.writerow([i, loss, acc, val, vacc, math.exp(val), opt.param_groups[0]["lr"]])
            stream.flush()
            print(
                f"Epoch {i} , train {loss:.4f} , valid {val:.4f} , token accuracy {vacc:.2%}",
                flush=True,
            )
            if val < best:
                best = val
                torch.save(
                    dict(model=model.state_dict(), config=config, vocab=words, epoch=i),
                    args.out / "best.pt",
                )
    if not math.isfinite(best):
        raise RuntimeError("No finite validation loss")
    return args.out / "best.pt"


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    words = ckpt["vocab"]
    model = Transformer(len(words), **ckpt["config"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), words


def translate(args, checkpoint, tokenizers, device):
    model, words = load_model(checkpoint, device)
    index = {word: i for i, word in enumerate(words)}

    def predict(tokens):
        if len(tokens) > 100:
            raise ValueError("Use a source caption of at most 100 tokens")
        src = encode(tokens, index).to(device)
        ids = beam_search(model, src, args.beam, 24 if args.quick else 100)
        return " ".join(words[i] for i in ids)

    if args.text:
        print(predict(next(tokenize(tokenizers[0], [args.text]))))
        return
    test = read_split(args.data, "test_2016_flickr", tokenizers)
    if args.quick:
        test = test[:5]
    hyps = [predict(src) for src, _ in test]
    refs = [" ".join(tgt) for _, tgt in test]
    (args.out / "predictions.txt").write_text("\n".join(hyps) + "\n", encoding="utf8")
    metric = sacrebleu.metrics.BLEU(tokenize="none")
    score = metric.corpus_score(hyps, [refs]).score
    label = "Pipeline check only" if args.quick else "Multi30k test 2016"
    report = (
        f"{label} , n={len(test)} , lowercased spaCy BLEU {score:.2f} , {metric.get_signature()}"
    )
    print(report)
    (args.out / "bleu.txt").write_text(report + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("multi30k_cache"))
    parser.add_argument("--out", type=Path, help="Directory for metrics, predictions and weights")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=4000)
    parser.add_argument("--beam", type=int, default=5)
    parser.add_argument(
        "--quick", action="store_true", help="Run CPU pipeline check"
    )
    parser.add_argument("--checkpoint", type=Path, help="Evaluate saved weights without retraining")
    parser.add_argument("--text", help="Translate one German caption instead of scoring test data")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.warmup, args.beam) < 1:
        parser.error("Use positive epoch, batch, warmup and beam settings")
    if args.text and not args.checkpoint:
        parser.error("Supply --checkpoint with --text")
    if args.out is None:
        args.out = Path("quick_run" if args.quick else "output")
    args.out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(42)
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(2)
    tokenizers = [spacy.blank(lang).tokenizer for lang in ("de", "en")]
    checkpoint = args.checkpoint or fit(args, tokenizers, device)
    translate(args, checkpoint, tokenizers, device)


if __name__ == "__main__":
    main()
