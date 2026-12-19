import math
import torch
from torch import nn
import torch.nn.functional as F

from data.multi30k import PAD, BOS, EOS


class Position(nn.Module):
    def __init__(self, width, limit=200):
        super().__init__()
        position = torch.arange(limit, dtype=torch.float64)[:, None]
        channels = torch.arange(width)
        angles = position / (10000.0 ** (2 * (channels // 2).double() / width))
        table = torch.where(channels % 2 == 0, angles.sin(), angles.cos())
        self.register_buffer("pos_table", table.float()[None])

    def forward(self, x):
        if x.size(1) > self.pos_table.size(1):
            raise ValueError("Input exceeds the positional table")
        return x + self.pos_table[:, : x.size(1)]


class Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        if width % heads:
            raise ValueError("Model width must be divisible by head count")
        self.heads = heads
        self.w_qs = nn.Linear(width, width, bias=False)
        self.w_ks = nn.Linear(width, width, bias=False)
        self.w_vs = nn.Linear(width, width, bias=False)
        self.fc = nn.Linear(width, width, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, query, context, mask):
        def split(x):
            return x.reshape(*x.shape[:2], self.heads, -1).transpose(1, 2)

        q, k, v = split(self.w_qs(query)), split(self.w_ks(context)), split(self.w_vs(context))
        scores = (q / math.sqrt(q.size(-1))) @ k.mT
        weights = scores.masked_fill(~mask[:, None], torch.finfo(scores.dtype).min).softmax(-1)
        out = (self.attn_drop(weights) @ v).transpose(1, 2).flatten(2)
        return self.layer_norm(query + self.dropout(self.fc(out)))


class FeedForward(nn.Module):
    def __init__(self, width, inner, dropout):
        super().__init__()
        self.w_1 = nn.Linear(width, inner)
        self.w_2 = nn.Linear(inner, width)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, x):
        return self.layer_norm(x + self.dropout(self.w_2(F.relu(self.w_1(x)))))


class Layer(nn.Module):
    def __init__(self, width, inner, heads, dropout, decoder):
        super().__init__()
        self.slf_attn = Attention(width, heads, dropout)
        if decoder:
            self.enc_attn = Attention(width, heads, dropout)
        self.pos_ffn = FeedForward(width, inner, dropout)

    def forward(self, x, mask, encoded=None, source_mask=None):
        x = self.slf_attn(x, x, mask)
        if encoded is not None:
            x = self.enc_attn(x, encoded, source_mask)
        return self.pos_ffn(x)


class Stack(nn.Module):
    def __init__(self, vocab, width, inner, heads, layers, dropout, decoder=False):
        super().__init__()
        if decoder:
            self.trg_word_emb = nn.Embedding(vocab, width, padding_idx=PAD)
        else:
            self.src_word_emb = nn.Embedding(vocab, width, padding_idx=PAD)
        self.position_enc = Position(width)
        self.dropout = nn.Dropout(dropout)
        self.layer_stack = nn.ModuleList(
            Layer(width, inner, heads, dropout, decoder) for _ in range(layers)
        )
        self.layer_norm = nn.LayerNorm(width, eps=1e-6)

    def forward(self, ids, mask, encoded=None, source_mask=None):
        embedding = self.src_word_emb if encoded is None else self.trg_word_emb
        x = self.layer_norm(self.dropout(self.position_enc(embedding(ids))))
        for layer in self.layer_stack:
            x = layer(x, mask, encoded, source_mask)
        return x


class Transformer(nn.Module):
    def __init__(self, vocab, width=512, inner=2048, heads=8, layers=6, dropout=0.1):
        super().__init__()
        self.encoder = Stack(vocab, width, inner, heads, layers, dropout)
        self.decoder = Stack(vocab, width, inner, heads, layers, dropout, decoder=True)
        self.trg_word_prj = nn.Linear(width, vocab, bias=False)
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.xavier_uniform_(p)
        self.encoder.src_word_emb.weight = self.decoder.trg_word_emb.weight
        self.trg_word_prj.weight = self.decoder.trg_word_emb.weight
        self.scale = width**-0.5

    def encode(self, src):
        mask = src.ne(PAD)[:, None, :]
        return self.encoder(src, mask), mask

    def decode(self, tgt, encoded, source_mask, last_only=False):
        length = tgt.size(1)
        causal = torch.ones(length, length, device=tgt.device, dtype=torch.bool).tril()
        visible = tgt.ne(PAD)[:, None, :] & causal
        out = self.decoder(tgt, visible, encoded, source_mask)
        if last_only:
            out = out[:, -1]
        return self.trg_word_prj(out) * self.scale

    def forward(self, src, tgt):
        return self.decode(tgt, *self.encode(src))


@torch.no_grad()
def beam_search(model, src, beam=5, max_tokens=100, alpha=0.7):
    if beam < 1 or max_tokens < 1:
        raise ValueError("Beam size and length must be positive")
    encoded, mask = model.encode(src[None])
    sequences = src.new_full((1, 1), BOS)
    scores = encoded.new_zeros(1)
    finished = []
    for step in range(1, max_tokens + 1):
        n = len(sequences)
        logits = model.decode(
            sequences, encoded.expand(n, -1, -1), mask.expand(n, -1, -1), last_only=True
        )
        logp = logits.log_softmax(-1)
        logp[:, [BOS, PAD]] = -torch.inf
        if step == 1:  # Every caption has at least one lexical token.
            logp[:, EOS] = -torch.inf
        candidates = logp + scores[:, None]
        best, ids = candidates.flatten().topk(min(2 * beam, candidates.numel()))
        parent, token = ids // logp.size(1), ids % logp.size(1)
        valid = best.isfinite()
        if beam == 1 and token[0].item() == EOS:
            return sequences[0, 1:].tolist()
        ended = (valid & token.eq(EOS)).nonzero().flatten()
        for j in ended[ended < beam].tolist():
            finished.append((best[j].item() / step**alpha, sequences[parent[j], 1:].tolist()))
        active = (valid & token.ne(EOS)).nonzero().flatten()[:beam]
        if len(active) == 0:
            break
        scores = best[active]
        sequences = torch.cat((sequences[parent[active]], token[active, None]), dim=1)
        if finished and max(s for s, _ in finished) >= scores[0].item() / max_tokens**alpha:
            break
    if finished:
        return max(finished, key=lambda item: item[0])[1]
    return sequences[0, 1:].tolist()
