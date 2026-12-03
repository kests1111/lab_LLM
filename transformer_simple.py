

import math
import random
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
NUM_SYMBOLS = 20          
VOCAB_SIZE = 3 + NUM_SYMBOLS  # 23 токена всего


def make_reversal_splits(n_train=2000, n_val=300, n_test=300, min_len=5, max_len=12):
    seen = set()

    def sample_split(count):
        data = []
        while len(data) < count:
            length = random.randint(min_len, max_len)
            seq = tuple(random.randint(3, VOCAB_SIZE - 1) for _ in range(length))
            if seq not in seen:
                seen.add(seq)
                src = list(seq)
                tgt = list(reversed(seq))
                data.append((src, tgt))
        return data

    return sample_split(n_train), sample_split(n_val), sample_split(n_test)


class ReversalDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]
        dec_in = [BOS_ID] + tgt
        dec_out = tgt + [EOS_ID]
        return torch.tensor(src), torch.tensor(dec_in), torch.tensor(dec_out)


def collate_fn(batch):
    srcs, dec_ins, dec_outs = zip(*batch)
    max_src = max(len(x) for x in srcs)
    max_tgt = max(len(x) for x in dec_ins)

    src_pad = torch.full((len(batch), max_src), PAD_ID, dtype=torch.long)
    dec_in_pad = torch.full((len(batch), max_tgt), PAD_ID, dtype=torch.long)
    dec_out_pad = torch.full((len(batch), max_tgt), PAD_ID, dtype=torch.long)

    for i, (s, di, do) in enumerate(zip(srcs, dec_ins, dec_outs)):
        src_pad[i, :len(s)] = s
        dec_in_pad[i, :len(di)] = di
        dec_out_pad[i, :len(do)] = do

    return src_pad, dec_in_pad, dec_out_pad



def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """
    q: [B, H, Tq, d_k]
    k: [B, H, Tk, d_k]
    v: [B, H, Tk, d_k]
    mask: True там, где связь РАЗРЕШЕНА, False там, где ЗАБЛОКИРОВАНА.
    """
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)  

    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))

    weights = F.softmax(scores, dim=-1)  
    if dropout is not None:
        weights = dropout(weights)

    output = torch.matmul(weights, v)    
    return output, weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        B, Tq, _ = query.shape
        Tk = key.shape[1]

        q = self.w_q(query).view(B, Tq, self.num_heads, self.d_k).transpose(1, 2)
        k = self.w_k(key).view(B, Tk, self.num_heads, self.d_k).transpose(1, 2)
        v = self.w_v(value).view(B, Tk, self.num_heads, self.d_k).transpose(1, 2)

        out, weights = scaled_dot_product_attention(q, k, v, mask=mask, dropout=self.dropout)

   
        out = out.transpose(1, 2).contiguous().view(B, Tq, self.num_heads * self.d_k)
        return self.w_o(out), weights


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=128):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0)) 

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


def make_src_mask(src):

    return (src != PAD_ID).unsqueeze(1).unsqueeze(2)


def make_tgt_mask(tgt):
    B, T = tgt.shape
    pad_mask = (tgt != PAD_ID).unsqueeze(1).unsqueeze(2)                
    causal_mask = torch.tril(torch.ones((T, T), device=tgt.device)).bool() 
    return pad_mask & causal_mask.unsqueeze(0).unsqueeze(0)               



class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class EncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        attn_out, _ = self.self_attn(x, x, x, mask=src_mask)
        x = self.norm1(x + self.drop(attn_out))
        x = self.norm2(x + self.drop(self.ffn(x)))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask, src_mask):
        self_out, _ = self.self_attn(x, x, x, mask=tgt_mask)
        x = self.norm1(x + self.drop(self_out))

        cross_out, _ = self.cross_attn(x, memory, memory, mask=src_mask)
        x = self.norm2(x + self.drop(cross_out))

        x = self.norm3(x + self.drop(self.ffn(x)))
        return x


class SimpleTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, num_heads=4, num_layers=2, d_ff=256, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.src_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.tgt_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        nn.init.normal_(self.src_emb.weight, std=d_model ** -0.5)
        nn.init.normal_(self.tgt_emb.weight, std=d_model ** -0.5)
        self.src_emb.weight.data[PAD_ID].zero_()
        self.tgt_emb.weight.data[PAD_ID].zero_()
        self.pos_enc = PositionalEncoding(d_model)
        self.drop = nn.Dropout(dropout)

        self.encoder = nn.ModuleList([EncoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.decoder = nn.ModuleList([DecoderBlock(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.out_proj = nn.Linear(d_model, vocab_size)

    def encode(self, src, src_mask):
        x = self.drop(self.pos_enc(self.src_emb(src) * math.sqrt(self.d_model)))
        for layer in self.encoder:
            x = layer(x, src_mask)
        return x

    def decode(self, tgt, memory, tgt_mask, src_mask):
        x = self.drop(self.pos_enc(self.tgt_emb(tgt) * math.sqrt(self.d_model)))
        for layer in self.decoder:
            x = layer(x, memory, tgt_mask, src_mask)
        return x

    def forward(self, src, dec_in):
        src_mask = make_src_mask(src)
        tgt_mask = make_tgt_mask(dec_in)
        memory = self.encode(src, src_mask)
        dec_out = self.decode(dec_in, memory, tgt_mask, src_mask)
        return self.out_proj(dec_out)  


class CustomGRUCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.w_z = nn.Linear(input_size + hidden_size, hidden_size)
        self.w_r = nn.Linear(input_size + hidden_size, hidden_size)
        self.w_h = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(self, x, h):
        combined = torch.cat([x, h], dim=-1)
        z = torch.sigmoid(self.w_z(combined))
        r = torch.sigmoid(self.w_r(combined))
        h_tilde = torch.tanh(self.w_h(torch.cat([x, r * h], dim=-1)))
        return (1 - z) * h + z * h_tilde


class SimpleGRUSeq2Seq(nn.Module):
    def __init__(self, vocab_size, hidden_size=128):
        super().__init__()
        self.hidden_size = hidden_size
        self.emb = nn.Embedding(vocab_size, hidden_size, padding_idx=PAD_ID)
        self.enc_cell = CustomGRUCell(hidden_size, hidden_size)
        self.dec_cell = CustomGRUCell(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, vocab_size)

    def encode(self, src):
        B, Ts = src.shape
        h = torch.zeros(B, self.hidden_size, device=src.device)
        emb = self.emb(src)
        for t in range(Ts):
            h_new = self.enc_cell(emb[:, t], h)
            
            valid = (src[:, t] != PAD_ID).unsqueeze(-1)
            h = torch.where(valid, h_new, h)
        return h

    def forward(self, src, dec_in):
        h = self.encode(src)
        emb = self.emb(dec_in)
        outputs = []
        for t in range(dec_in.size(1)):
            h = self.dec_cell(emb[:, t], h)
            outputs.append(self.out_proj(h))
        return torch.stack(outputs, dim=1)  


def run_verification_checks():
    print("--- Проверка 1: Ручной расчёт Attention ---")
    q = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    k = torch.tensor([[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]]])
    v = torch.tensor([[[[2.0, 0.0], [0.0, 4.0], [2.0, 2.0]]]])

    out_unmasked, w_unmasked = scaled_dot_product_attention(q, k, v)
    mask_block_3rd = torch.tensor([[[[True, True, False], [True, True, False]]]])
    out_masked, w_masked = scaled_dot_product_attention(q, k, v, mask=mask_block_3rd)

    print("Веса без маски:\n", w_unmasked.squeeze().round(decimals=3))
    print("Выход без маски:\n", out_unmasked.squeeze().round(decimals=3))
    print("Веса с заблокированным 3-м ключом (должен быть 0.0 в 3-м столбце):\n", w_masked.squeeze().round(decimals=3))

    print("\n--- Проверка 2: Причинная маска (изменение будущего не влияет на прошлое) ---")
    model = SimpleTransformer(VOCAB_SIZE).to(DEVICE)
    model.eval()
    src = torch.tensor([[4, 7, 9, 5]], device=DEVICE)
    dec1 = torch.tensor([[BOS_ID, 5, 9, 7]], device=DEVICE)
    dec2 = torch.tensor([[BOS_ID, 5, 12, 15]], device=DEVICE) 
    with torch.no_grad():
        logits1 = model(src, dec1)
        logits2 = model(src, dec2)
    max_diff = (logits1[:, :2] - logits2[:, :2]).abs().max().item()
    print(f"макс. разница в логитах до позиции t=1: {max_diff:.8f} (ожидается 0.0)")
    assert max_diff < 1e-6, "Утечка будущего в декодере!"



def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, total_tokens = 0.0, 0
    for src, dec_in, dec_out in loader:
        src, dec_in, dec_out = src.to(DEVICE), dec_in.to(DEVICE), dec_out.to(DEVICE)
        optimizer.zero_grad()
        logits = model(src, dec_in)
        loss = criterion(logits.view(-1, VOCAB_SIZE), dec_out.view(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        n_tokens = (dec_out != PAD_ID).sum().item()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens
    return total_loss / total_tokens


@torch.no_grad()
def greedy_generate(model, src, max_extra=5):
    model.eval()
    B, Ts = src.shape
    max_steps = Ts + max_extra
    generated = torch.full((B, 1), BOS_ID, dtype=torch.long, device=src.device)

    if isinstance(model, SimpleTransformer):
        src_mask = make_src_mask(src)
        memory = model.encode(src, src_mask)
        for _ in range(max_steps):
            tgt_mask = make_tgt_mask(generated)
            dec_out = model.decode(generated, memory, tgt_mask, src_mask)
            next_tok = model.out_proj(dec_out[:, -1]).argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_tok], dim=1)
            if (generated[:, 1:] == EOS_ID).any(dim=1).all():
                break
    else:
        h = model.encode(src)
        cur = generated[:, 0]
        for _ in range(max_steps):
            h = model.dec_cell(model.emb(cur), h)
            next_tok = model.out_proj(h).argmax(dim=-1)
            generated = torch.cat([generated, next_tok.unsqueeze(1)], dim=1)
            cur = next_tok
            if (generated[:, 1:] == EOS_ID).any(dim=1).all():
                break

    return generated[:, 1:]  # без BOS


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    exact_matches, total_seqs = 0, 0

    for src, dec_in, dec_out in loader:
        src, dec_in, dec_out = src.to(DEVICE), dec_in.to(DEVICE), dec_out.to(DEVICE)
        logits = model(src, dec_in)
        loss = criterion(logits.view(-1, VOCAB_SIZE), dec_out.view(-1))
        n_tokens = (dec_out != PAD_ID).sum().item()
        total_loss += loss.item() * n_tokens
        total_tokens += n_tokens

        preds = greedy_generate(model, src)
        for i in range(src.size(0)):
            ref = dec_out[i][dec_out[i] != PAD_ID].tolist()
            pred_row = preds[i].tolist()
            if EOS_ID in pred_row:
                pred_row = pred_row[:pred_row.index(EOS_ID) + 1]
            if pred_row == ref:
                exact_matches += 1
            total_seqs += 1

    return total_loss / total_tokens, exact_matches / total_seqs


def run_experiment(name, model, train_loader, val_loader, test_loader, epochs=12, lr=1e-3):
    print(f"\n {name} ({sum(p.numel() for p in model.parameters()):,})")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    best_acc = -1.0
    best_state = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        tr_loss = train_epoch(model, train_loader, optimizer, criterion)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch {epoch:2d}  train_loss: {tr_loss:.4f} | val_loss: {val_loss:.4f} | val_exact_acc: {val_acc*100:5.1f}%")

    model.load_state_dict(best_state)
    test_loss, test_acc = evaluate(model, test_loader, criterion)
    print(f"итог [{name}] за {time.time() - t0:.1f}с -> Test Loss: {test_loss:.4f}, Test Exact Acc: {test_acc*100:.1f}%")
    return model


if __name__ == "__main__":
    print(f"Устройство: {DEVICE}")
    run_verification_checks()

    train_pairs, val_pairs, test_pairs = make_reversal_splits(n_train=5000, n_val=300, n_test=300)
    train_loader = DataLoader(ReversalDataset(train_pairs), batch_size=64, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(ReversalDataset(val_pairs), batch_size=64, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(ReversalDataset(test_pairs), batch_size=64, shuffle=False, collate_fn=collate_fn)

    transformer = SimpleTransformer(VOCAB_SIZE, d_model=64, num_heads=4, num_layers=2, d_ff=128, dropout=0.1).to(DEVICE)
    gru = SimpleGRUSeq2Seq(VOCAB_SIZE, hidden_size=128).to(DEVICE)

    transformer = run_experiment("Transformer", transformer, train_loader, val_loader, test_loader, epochs=20, lr=2e-3)
    gru = run_experiment("GRU Seq2Seq", gru, train_loader, val_loader, test_loader, epochs=20, lr=2e-3)

    print("\n--- Примеры предсказаний на тесте ---")
    sample_src, _, sample_out = next(iter(test_loader))
    sample_src = sample_src[:5].to(DEVICE)
    tr_preds = greedy_generate(transformer, sample_src)
    gru_preds = greedy_generate(gru, sample_src)

    for i in range(5):
        s = [x for x in sample_src[i].tolist() if x != PAD_ID]
        r = [x for x in sample_out[i].tolist() if x not in (PAD_ID, EOS_ID)]
        tp = tr_preds[i].tolist()
        tp = tp[:tp.index(EOS_ID)] if EOS_ID in tp else tp
        gp = gru_preds[i].tolist()
        gp = gp[:gp.index(EOS_ID)] if EOS_ID in gp else gp
        print(f"Вход: {s}\n  ожидание:    {r}\n  трансформер: {tp}\n  gru:         {gp}")
