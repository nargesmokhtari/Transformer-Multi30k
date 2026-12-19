# Transformer for German → English caption translation

A compact PyTorch implementation of an encoder–decoder Transformer on [Multi30k Task 1](https://github.com/multi30k/dataset). The model reads German captions and generates English text. It uses no images, pretrained weights or downloaded spaCy language models.

## Quick start

From the directory containing `train.py`, use Python 3.10+ and a build of PyTorch 2.4+ suitable for your hardware. If PyTorch is already installed in Kaggle, keep that build.

```bash
python -m pip install "torch>=2.4" "spacy>=3.7,<4" "sacrebleu>=2.4,<3"
python train.py --quick
```

The check trains a two-layer model for 48 updates on 256 training pairs, evaluates 64 validation pairs, reloads the best weights and decodes five test captions. It checks the pipeline only. Repetitive predictions and zero BLEU are possible. Use the full run to assess translation quality.

## Train and translate

```bash
python train.py --epochs 100 --batch 256 --warmup 4000 --beam 5
python train.py --checkpoint output/best.pt --text "Ein Hund läuft durch das Gras."
python train.py --checkpoint output/best.pt --beam 5
```

Training automatically selects CUDA when available. Reduce `--batch` to 64 if GPU memory is limited. The schedule counts optimizer updates, so changing the batch size changes the number of updates per epoch. Use `--out` for a new run directory. Reusing the same directory replaces its results.

The first run downloads six compressed files into `multi30k_cache/`. For offline use, pass `--data PATH` pointing to the folder containing `train.de.gz`, `train.en.gz`, `val.de.gz`, `val.en.gz`, `test_2016_flickr.de.gz` and `test_2016_flickr.en.gz`. A single sentence only needs the saved checkpoint.

## Code map

| File | Main responsibilities |
|---|---|
| `data/multi30k.py` | Read parallel text, tokenize, build a vocabulary, group by length and pad |
| `model/transformer.py` | Attention, sinusoidal positions, layers, output projection and beam search |
| `train.py` | Teacher forcing, learning rate, checkpoint selection, translation and BLEU |

## Experiment

| Setting | Full run |
|---|---|
| Split sizes | 29,000 train · 1,014 validation · 1,000 test |
| Vocabulary | 9,521 entries in the tested environment, shared across both languages |
| Encoder / decoder | 6 layers each, post-norm, 8 heads, 64 dimensions per head |
| Model / feed-forward width | 512 / 2,048 |
| Parameters | 48,978,432 with that vocabulary and tied embeddings |
| Optimization | Adam (0.9, 0.98), epsilon 1e-9, inverse square root schedule, multiplier 2 |
| Regularization | Dropout 0.1 and label smoothing 0.1 |
| Decoding | Beam width 5, length exponent 0.7, up to 100 generated tokens |

The tokenizer lowercases spaCy tokens and retains pairs with at most 100 content tokens on both sides. A token must occur at least three times in either training language. The English vocabulary comes first, followed by new German entries. Both languages receive start and end markers. Each decoder step can see only the target prefix. All three weight matrices for source embeddings, target embeddings and output projection share parameters. Projection scaling is applied in training and decoding. Completed beams are stored separately and never extended.

For 100 epochs and 256 pairs per batch there are 11,400 optimizer updates. The default 4,000-step warmup leaves time for decay. To use the original notebook's schedule, pass `--warmup 128000`. That setting keeps the full run in warmup.

## Outputs and evaluation

The default directories are `output/` and `quick_run/`. The training log is `metrics.csv`. The file `best.pt` stores the model weights, configuration, selected epoch and vocabulary. It is an inference checkpoint. Select the epoch with the lowest unsmoothed validation loss. Training loss includes label smoothing. Accuracy excludes padding.

The test files are `predictions.txt` and `bleu.txt`. The score is lowercased, pretokenized corpus BLEU with SacreBLEU tokenization disabled. The signature is saved alongside the score. Compare only runs that use the same test split, references and preprocessing. Keep caches, checkpoints and run directories out of source control.

## Verification and attribution

The encoder and decoder follow [Vaswani et al., Attention Is All You Need](https://arxiv.org/abs/1706.03762) and the [PyTorch implementation by Victor Huang](https://github.com/jadore801120/attention-is-all-you-need-pytorch/tree/132907dd272e2cc92e3c10e6c4e783a87ff8893d). This adaptation retains the reference model's state-dictionary names for the default configuration. Its data loader, loss calculation, checkpoint format and decoder search differ.

With identical weights and dropout disabled, the reference and local models produced identical logits on a two-example padded test batch at both 32 and 512 model dimensions. The maximum absolute parameter-gradient difference was 1.2e-7 across those checks. Padding, causal masking and the last-step projection were also tested. These checks cover implementation behavior. They do not establish benchmark-level translation performance.

A separate memorization test used the first four training pairs, a vocabulary built on those pairs with minimum frequency one, a two-layer model of width 64, four heads, no dropout, no smoothing and 150 Adam updates at 0.004. At seed 42 the loss per token fell from 4.3242 to 0.1015. Beam search recovered all four training targets. This verifies the training and decoding paths on familiar examples. The short pipeline check on five unseen captions returned punctuation only and scored 0 BLEU. A full training run is required before reporting translation quality.

## Upstream license notice

MIT License

Copyright (c) 2017 Victor Huang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
