from turtle import forward
import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters 
batch_size = 32 # how many independent sequences will we process in parallel
block_size = 8 # what is the maximum context length for predictions
ignore_index = -100
eval_interval = 500
max_iters = 5000
eval_iters = 200
learning_rate = 1e-3
n_embd = 32
# Using Cuda if available
device = 'cuda' if torch.cuda.is_available() else 'cpu'
# ----------

torch.manual_seed(1337)


# reading the data to inspect it
path = "D:\Tiny Mourinho\data\processed\corpus.txt"
with open(path,'r',encoding='utf-8') as f:
    text = f.read()
# print(f"length of dataset in characters: {len(text)}")
# print(text[:1000])

# here are all the unique characters that appear in the dataset
chars = sorted(list(set(text)))
if '~' not in chars:
    chars += '~'
vocab_size = len(chars)
n_embd = 32
# create a mapping from characters to integers
stoi = {ch:i for i,ch in enumerate(chars) }
itos = {i:ch for i,ch in enumerate(chars) }
sep_token_id = stoi['~']
# encoder: takes a string, outputs a list of integers
encode = lambda s: [stoi[c] for c in s]
# decoder: takes a list of integers, outputs a string
decode = lambda l: ''.join(itos[i] for i in l)

# For our datset of Mourinho's replies and talking style, we need to create context-reply conversation pairs to train the model on.

''' 
Reads the transcript file and returns a list of (context, mourinho_reply) pairs. 
Each context is concatenated non-Mourinho lines leading to a Mourinho reply. 
Assumes each line is in the format: SPEAKER: sentence
'''

def preprocess_conversations(file_path):
    conversation_pairs = []
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    context = []
    for line in lines:
        line = line.strip()
        if not line:
            continue

        # split at first colon
        if ':' not in line:
            continue
        speaker, utterance = line.split(':',1)
        speaker = speaker.strip().upper()
        utterance = utterance.strip()

        # Checking if speaker is Mourinho
        if speaker == "MOURINHO":
            if context:
                #join context lines and pair with Mourinho replies
                conversation_pairs.append((" ".join(context), f'MOURINHO: {utterance}'))
                context = [] # reset for next pair
            else:
                # No prior context, treat empty context case
                conversation_pairs.append(("", f'MOURINHO {utterance}'))
        else:
            # accumulate context with speaker tags
            context.append(f'{speaker}: {utterance}')

    return conversation_pairs

# Checking the preprocessing function

# temp_path = "D:\\Tiny Mourinho\\data\\raw\\txt\\All or Nothing\\episode_6.txt"
convopairs = preprocess_conversations(path)
# print(convopairs)

# Check complete, the function works properly


# ### 🧩 Tokenization of the Conversation Pairs
# <hr style="border:1px solid #ccc;">
# 
# - **Input:** Conversation Pairs  
#   - Format: `[( 'INTERVIEWER: ___', 'MOURINHO: ___' )]`  
#   - For monologues: `[('', 'MOURINHO: ___')]`
# 
# - **Processing Steps:**
#   - For each pair:
#     - If there is context, encode the **context** into a list of *character IDs*.  
#     - Encode the **reply** into *character IDs* as well.  
#     - The final **input** becomes:  
#       `[context char IDs] + [reply char IDs]`  
#       → a long list of numbers representing both.
# 
# - **Target Construction:**
#   - `[-100, -100, -100, ..., -100, reply char IDs]`  
#   - Same length as input, with:
#     - **Ignore index (`-100`)** for context  
#     - **Real IDs** for the reply  
#   - The model is **only penalised for mistakes on the reply part** —  
#     the context is masked out from loss calculation and simply *sets the scene*.
#   - If the **context** is **empty**, everything is just encoded as the reply, and there is no need for masking.
# 
# ---
# 
# ### 💭 Why is this Useful?
# 
# We want a model that only answers as **Mourinho**, given any preceding dialogue.
# 
# By masking out the context tokens with `-100`, we’re telling the model:  
# > “Ignore the loss on the context — just learn to generate Mourinho’s reply given the preceding dialogue.”
# 
# This is how we train a **conditional language model** — it learns:  
# > “Given this history, predict what Mourinho says next.”
# 
# ---
# 
# ### ⚙️ In Training
# 
# The neural network sees the input numbers (character indices) and predicts the next character for every position.
# 
# - For **context positions**, the loss function ignores any mistakes (because of the `-100` mask).  
#   So the model never gets punished or reinforced for those spots.  
# 
# - For **reply positions**, the model gets reinforced (via **backpropagation**)  
#   to learn what Mourinho says next, character by character.
# 
# ---
# 
# ### 🔮 In Inference (Generation)
# 
# We give it a new context, e.g.  
# > `INTERVIEWER: Do you think you deserved to win?`
# 
# Then append:  
# > `MOURINHO:`
# 
# …and ask the model to predict the next characters.
# 
# The model has learned to generate text **only as if it’s Mourinho speaking**,  
# because that’s exactly what it was trained to do.

# Let's now encode the entire text dataset and store it into a torch.Tensor
'''
Converting (context, reply) pairs into lists of input and target integer sequences.
'''

def tokenize_convopairs(convopairs, encode, sep_token_id, ignore_index=-100):
    input_tokens = []
    target_tokens = []

    for context, reply in convopairs:
        context = context.strip()
        reply = reply.strip()
        # Encode context and reply separately, add space separator if needed
        if context:
            context_tokens = encode(context + " ") # add a space to separate speakers
            reply_tokens = encode(reply)
            # Input = context + reply + sep
            seq = context_tokens + reply_tokens + [sep_token_id]
            input_tokens.extend(seq)
            # Target = ignore_index for context, reply tokens as targets, ignore index for sep
            tgt = [ignore_index]*len(context_tokens) + reply_tokens + [ignore_index]
            target_tokens.extend(tgt)
        else:
            reply_tokens = encode(reply)
            seq = reply_tokens + [sep_token_id]
            input_tokens.extend(seq)
            tgt = reply_tokens + [ignore_index]
            target_tokens.extend(tgt)

        input_tensor = torch.tensor(input_tokens, dtype = torch.long)
        target_tensor = torch.tensor(target_tokens, dtype = torch.long)

    # Sanity Check
    # print(f'Input Tensor Shape: {input_tensor.shape} & dtype: {input_tensor.dtype}')
    # print(f'Target Tensor Shape: {target_tensor.shape} & dtype: {target_tensor.dtype}')
    # print(f"First 500 input IDs: {input_tensor[500:1000]} \nand their shape: {input_tensor[0].shape}")
    # print(f"First 500 target IDs: {target_tensor[500:1000]} \nand their shape: {target_tensor[0].shape}")

    return input_tensor, target_tensor

# Checking the Tokenizer
input_tensor, target_tensor = tokenize_convopairs(convopairs,encode,sep_token_id)
# Check complete. The tokenizer works.

# Train and Test splits

num_examples = input_tensor.size(0)
n = int(0.9 * num_examples)
train_inputs = input_tensor[:n]
train_targets = target_tensor[:n]
val_inputs = input_tensor[n:]
val_targets = target_tensor[n:]
# print("Train set shape:", train_inputs.shape, train_targets.shape)
# print("Validation set shape:", val_inputs.shape, val_targets.shape)

# Choose a random start index for the sequence slice within train inputs
start_idx = 200

# Extract contiguous slice of length block_size + 1 for input and target
example_input = train_inputs[start_idx : start_idx + block_size + 1]
example_target = train_targets[start_idx : start_idx + block_size + 1]

# print(f'First {block_size+1} tokens: {example_input.tolist()}')

# iterate over positions in the sequence to show context and target
for t in range(block_size):
    context = example_input[:t+1]
    target = example_target[t].item()
    # print(f'When input is {context.tolist()}, target is: {target}')

# Data loading function
def get_batch(split):
    #generate a small batch of data of inputs x and targets y
    data_inputs = train_inputs if split == 'train' else val_inputs
    data_targets = train_targets if split == 'train' else val_targets


    max_start_index = data_inputs.size(0) - block_size - 1
    # Randomly sample start positions for each element in batch
    ix = torch.randint(0, max_start_index, (batch_size,))

    x = torch.stack([data_inputs[i:i+block_size] for i in ix])
    y = torch.stack([data_targets[i+1:i+block_size+1] for i in ix])

    x,y = x.to(device), y.to(device)

    return x,y

xb, yb = get_batch('train')
# print('inputs: ',xb.shape)
# print(xb)
# print('targets: ',yb.shape)
# print(yb)

# print('---')

# To illustrate individual contexts and targets for the first batch element
for b in range(xb.size(0)): # batch dimension
    # print(f"Batch element {b}: ")
    for t in range(xb.size(1)): # time dimension
        context = xb[b,:t+1]
        target = yb[b,t].item()
        # print(f"Time step {t}: Input tokens {context.tolist()}, Target token {target}")


# Estimate loss function
@torch.no_grad()
def estimate_loss():
    out = {}
    m.eval()
    for split in ['train','val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X,Y = get_batch(split)
            logits, loss = m(X,Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    m.train()
    return out


class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        
    def forward(self, x):
        B,T,C = x.shape
        k = self.key(x) # (B,T,C)
        q = self.query(x) # (B,T,C)
        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2,-1) * C**-0.5 # (B,T,C) @ (B,C,T) ----> (B,T,T)
        wei = wei.masked_fill(self.tril[:T,:T] == 0, float('-inf')) # (B,T,T)
        wei = F.softmax(wei, dim=-1) # (B,T,T)
        # perform the weighted aggregation of the values
        v = self.value(x) # (B,T,C)
        out = wei @ v # (B,T,T) @ (B,T,C) ----> (B,T,C)
        return out


class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel"""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self,x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        return out


class FeedForward(nn.Module):
    """ a simple linear layer followed by a non-linearity"""

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd,4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
        )
    # multiplicity of 4 is from the paper and is there to add a bit of computation 
    def forward(self,x):
        return self.net(x)


class Block(nn.Module):
    """ Transformer block: communication followed by computation"""

    def __init__(self, n_embd, n_head):
        # n_embd: embedding dimension, n_head: the number of heads we'd like
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self,x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        # x = x + ___ means we are using residual connections
        return x

# Bigram Language Model

class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd) # n_embd - number of embedding dimensions
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            Block(n_embd,n_head=4),
            Block(n_embd,n_head=4),
            Block(n_embd,n_head=4),
            nn.LayerNorm(n_embd)
        )
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B,T = idx.shape

        # idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (B,T,C) (n_embd = C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C)
        x = tok_emb + pos_emb # (B,T,C)
        x = self.blocks(x) # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size)
        
        if targets is None:
            loss = None
        else:
            # Pytorch expects the logits to have C or Channels as the second dimension, so reshaping our logits 
            B,T,C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets, ignore_index=-100)

        return logits, loss

    # Generation from the model
    def generate(self, idx, max_new_tokens):
        # idx is (B,T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last time step
            logits = logits[:,-1,:] # becomes (B,C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim = -1) # (B,C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B,1)
            # append sampled index to the running sequence
            idx = torch.cat((idx,idx_next), dim=1) # (B,T+1)
        return idx

model = BigramLanguageModel()
m = model.to(device)

# create a Pytorch optimiser
optimiser = torch.optim.AdamW(m.parameters(), lr = learning_rate)

for iter in range(max_iters):
    
    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"device: {device}, step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    
    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = m(xb,yb)
    optimiser.zero_grad(set_to_none=True)
    loss.backward()
    optimiser.step()

# generate from the model
context = torch.zeros((1,1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))