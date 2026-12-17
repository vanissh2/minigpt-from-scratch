import torch
import matplotlib.pyplot as plt
import os

from model import GPTLanguageModel

# 初始设置
batch_size = 16
block_size = 128
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'cpu'
eval_iters = 200
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2

# 随机种子，用于复现
torch.manual_seed(1337)

# 读取训练用文件
with open('data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# 测量用到的字符
chars = sorted(list(set(text)))
vocab_size = len(chars)

# 建立字符与数字的对照表
stoi = {ch:i for i, ch in enumerate(chars)}
itos = {i:ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# 建立训练集和测试集
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

# 随机获取一个batch
def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

# 训练评估
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split)
            logits, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

model = GPTLanguageModel(vocab_size)
m = model.to(device)
print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters')

optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)
history = {'step': [], 'train': [], 'val': []}
for iter in range(max_iters):
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        history['step'].append(iter)
        history['train'].append(losses['train'].item())
        history['val'].append(losses['val'].item())
    xb, yb = get_batch('train')
    logits, loss = m(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

os.makedirs('assets', exist_ok=True)
idx = torch.zeros((1, 1), dtype=torch.long, device=device)
generated = decode(m.generate(idx, max_new_tokens=1000)[0].tolist())
print(generated)
with open('assets/sample.txt', 'w', encoding='utf-8') as f:
    f.write(generated)

plt.figure(figsize=(8, 5))
plt.plot(history['step'], history['train'], label='train loss')
plt.plot(history['step'], history['val'], label='val loss')
plt.xlabel('iteration')
plt.ylabel('cross-entropy loss')
plt.title('miniGPT on Tiny Shakespeare')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('assets/loss_curve.png', dpi=150, bbox_inches='tight')
plt.show()
print("已保存 assets/loss_curve.png 与 assets/sample.txt")
