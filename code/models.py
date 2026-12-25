"""Deep models of Section 4.2. Every network maps (x_seq, har, how, asset) to one standardized forecast.

x_seq: (B, L, F) feature sequence at the last L origins; har: (B, 5) HAR inputs at the origin;
how: (B,) hour-of-week of the first forecast minute; asset: (B,) asset id.
"""
import math
import torch
from torch import nn

N_ASSETS, N_HOW = 10, 168


class Head(nn.Module):
    def __init__(self, d, emb=8, dropout=0.1):
        super().__init__()
        self.e = nn.Embedding(N_ASSETS, emb)
        self.mlp = nn.Sequential(nn.Linear(d + emb, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, z, asset):
        return self.mlp(torch.cat([z, self.e(asset)], -1)).squeeze(-1)


class RNN(nn.Module):
    def __init__(self, n_feat, hidden=64, layers=1, dropout=0.1, cell="lstm", **_):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(n_feat, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = Head(hidden, dropout=dropout)

    def forward(self, x, har, how, asset):
        H, _ = self.rnn(x)
        return self.head(H[:, -1], asset)


class TCN(nn.Module):
    def __init__(self, n_feat, channels=64, kernel=3, dropout=0.1, window=24, **_):
        super().__init__()
        self.inp = nn.Conv1d(n_feat, channels, 1)
        levels = max(1, math.ceil(math.log2((window - 1) / (kernel - 1) + 1)))
        self.blocks = nn.ModuleList()
        for i in range(levels):
            d = 2 ** i
            self.blocks.append(nn.ModuleDict({"pad": nn.ConstantPad1d(((kernel - 1) * d, 0), 0.0),
                                              "conv": nn.Conv1d(channels, channels, kernel, dilation=d),
                                              "mix": nn.Conv1d(channels, channels, 1)}))
        self.drop, self.act, self.head = nn.Dropout(dropout), nn.GELU(), Head(channels, dropout=dropout)

    def forward(self, x, har, how, asset):
        z = self.inp(x.transpose(1, 2))
        for b in self.blocks:
            z = z + b["mix"](self.drop(self.act(b["conv"](b["pad"](z)))))
        return self.head(z[:, :, -1], asset)


class Transformer(nn.Module):
    def __init__(self, n_feat, d_model=64, heads=4, layers=2, ff=2, dropout=0.1, window=24, **_):
        super().__init__()
        self.proj, self.pos = nn.Linear(n_feat, d_model), nn.Parameter(torch.zeros(1, window, d_model))
        enc = nn.TransformerEncoderLayer(d_model, heads, ff * d_model, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.register_buffer("mask", torch.triu(torch.full((window, window), float("-inf")), 1))
        self.head = Head(d_model, dropout=dropout)

    def forward(self, x, har, how, asset):
        L = x.shape[1]
        z = self.enc(self.proj(x) + self.pos[:, -L:], mask=self.mask[:L, :L])
        return self.head(z[:, -1], asset)


class PatchTST(nn.Module):
    """Channel-independent patching (Nie et al., 2023): each feature series is cut into patches, embedded and encoded."""

    def __init__(self, n_feat, patch=8, stride=4, d_model=64, heads=4, layers=2, dropout=0.1, window=48, **_):
        super().__init__()
        self.patch, self.stride = patch, stride
        n_patch = (window - patch) // stride + 1
        self.emb, self.pos = nn.Linear(patch, d_model), nn.Parameter(torch.zeros(1, n_patch, d_model))
        enc = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.mix = nn.Linear(n_feat * d_model, d_model)
        self.head = Head(d_model, dropout=dropout)

    def forward(self, x, har, how, asset):
        B, L, F = x.shape
        p = x.transpose(1, 2).unfold(2, self.patch, self.stride)           # (B, F, n_patch, patch)
        z = self.emb(p).reshape(B * F, p.shape[2], -1) + self.pos[:, :p.shape[2]]
        z = self.enc(z).mean(1).reshape(B, F * z.shape[-1])
        return self.head(torch.relu(self.mix(z)), asset)


class GRN(nn.Module):
    """Gated residual network of the temporal fusion transformer (Lim et al., 2021)."""

    def __init__(self, d_in, d, d_out=None, d_ctx=0, dropout=0.1):
        super().__init__()
        d_out = d_out or d
        self.fc1, self.ctx = nn.Linear(d_in, d), (nn.Linear(d_ctx, d, bias=False) if d_ctx else None)
        self.fc2, self.glu = nn.Linear(d, d), nn.Linear(d, 2 * d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.drop, self.norm = nn.Dropout(dropout), nn.LayerNorm(d_out)

    def forward(self, a, c=None):
        h = self.fc1(a) + (self.ctx(c) if self.ctx is not None and c is not None else 0)
        h = self.drop(self.fc2(nn.functional.elu(h)))
        return self.norm(self.skip(a) + nn.functional.glu(self.glu(h), -1))


class TFT(nn.Module):
    """Compact temporal fusion transformer: variable selection, LSTM encoder, static enrichment by the asset, interpretable
    multi-head attention, and the calendar position of the forecast interval as a known future input."""

    def __init__(self, n_feat, hidden=32, heads=2, dropout=0.1, **_):
        super().__init__()
        self.var_emb = nn.Linear(1, hidden)
        self.vsn_w, self.vsn = GRN(n_feat * hidden, hidden, n_feat, dropout=dropout), GRN(hidden, hidden, dropout=dropout)
        self.static, self.known = nn.Embedding(N_ASSETS, hidden), nn.Embedding(N_HOW, hidden)
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.enrich = GRN(hidden, hidden, d_ctx=hidden, dropout=dropout)
        self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
        self.post, self.out = GRN(hidden, hidden, dropout=dropout), nn.Linear(hidden, 1)

    def forward(self, x, har, how, asset):
        B, L, F = x.shape
        e = self.var_emb(x.unsqueeze(-1))                                       # (B, L, F, d)
        w = torch.softmax(self.vsn_w(e.reshape(B, L, -1)), -1).unsqueeze(-1)    # variable selection weights
        v = (w * self.vsn(e)).sum(2)
        s = self.static(asset)
        H, _ = self.lstm(v, (s.unsqueeze(0).contiguous(), torch.zeros_like(s).unsqueeze(0)))
        H = self.enrich(H, s.unsqueeze(1).expand_as(H))
        q = self.known(how).unsqueeze(1)                                        # known future input as the query
        z, _ = self.attn(q, H, H)
        return self.out(self.post(z.squeeze(1) + H[:, -1])).squeeze(-1)


class HARNet(nn.Module):
    """HAR-initialized network (Reisenhofer et al., 2022) on the HAR inputs: averaging filters over a dilated
    representation are initialized to reproduce the linear HAR forecast and are then trained."""

    def __init__(self, n_feat, filters=16, levels=4, dropout=0.0, har_init=None, **_):
        super().__init__()
        self.lin = nn.Linear(5, 1)
        if har_init is not None:
            with torch.no_grad():
                self.lin.weight.copy_(torch.tensor(har_init[1:], dtype=torch.float32).view(1, -1))
                self.lin.bias.fill_(float(har_init[0]))
        layers, d = [], 5
        for _ in range(levels):
            layers += [nn.Linear(d, filters), nn.ReLU()]; d = filters
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)  # starts exactly at HAR

    def forward(self, x, har, how, asset):
        return (self.lin(har) + self.mlp(har)).squeeze(-1)


class HALSTM(nn.Module):
    """HAR-anchored attention LSTM (Eq. 15): jointly estimated HAR pathway + gated correction from an attention LSTM
    whose query uses asset and calendar embeddings."""

    def __init__(self, n_feat, hidden=64, emb=8, dropout=0.1, **_):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.e_how, self.e_a = nn.Embedding(N_HOW, emb), nn.Embedding(N_ASSETS, emb)
        self.W_h, self.W_q, self.v = nn.Linear(hidden, hidden, bias=False), nn.Linear(hidden + 2 * emb, hidden), nn.Linear(hidden, 1, bias=False)
        self.body = nn.Sequential(nn.Linear(2 * hidden + 2 * emb, hidden), nn.GELU(), nn.Dropout(dropout))
        self.res, self.gate, self.har = nn.Linear(hidden, 1), nn.Linear(hidden, 1), nn.Linear(5, 1)
        self.bias = nn.Embedding(N_ASSETS, 1); nn.init.zeros_(self.bias.weight)

    def forward(self, x, har, how, asset):
        H, _ = self.lstm(x)
        h = H[:, -1]; eh, ea = self.e_how(how), self.e_a(asset)
        q = torch.cat([h, ea, eh], -1)
        a = torch.softmax(self.v(torch.tanh(self.W_h(H) + self.W_q(q)[:, None])).squeeze(-1), -1)
        z = self.body(torch.cat([(a[..., None] * H).sum(1), h, eh, ea], -1))
        base = self.har(har).squeeze(-1) + self.bias(asset).squeeze(-1)
        return base + torch.sigmoid(self.gate(z)).squeeze(-1) * self.res(z).squeeze(-1)


class ResidualHARLSTM(nn.Module):
    """Two-stage residual design (Spulbar & Ene, 2026): a fixed first-stage HAR forecast plus an LSTM correction."""

    def __init__(self, n_feat, hidden=64, layers=1, dropout=0.1, har_init=None, **_):
        super().__init__()
        self.register_buffer("hw", torch.tensor(har_init[1:], dtype=torch.float32))
        self.register_buffer("hb", torch.tensor(float(har_init[0])))
        self.rnn = RNN(n_feat, hidden, layers, dropout, "lstm")

    def forward(self, x, har, how, asset):
        return har @ self.hw + self.hb + self.rnn(x, har, how, asset)


REGISTRY = {
    "LSTM": lambda F, **k: RNN(F, cell="lstm", **k), "GRU": lambda F, **k: RNN(F, cell="gru", **k),
    "TCN": TCN, "Transformer": Transformer, "PatchTST": PatchTST, "TFT": TFT, "HARNet": HARNet,
    "ResidualHARLSTM": ResidualHARLSTM, "HA-LSTM": HALSTM,
}
