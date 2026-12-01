import torch
import torch.nn as nn
import torch.optim as optim
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
import time
import questionary
from colorama import init, Fore, Style
init(autoreset=True)  # also makes colors work on Windows

def matrint(msg, end='\n'):
    print(f'{Fore.GREEN}{msg}', end=end, flush=True)

version: str = '1.0.0'
model_name: str = 'Echo Neon.o'
def tokenizerfunc():
    with open('training.txt', 'r') as data:
        all_data = data.read()

    corpus = [line.strip() for line in all_data.split('\n') if line.strip()]
    tokenizer = Tokenizer(models.BPE(unk_token = '[UNK]'))

    trainer = trainers.BpeTrainer(
        vocab_size=1000,
        special_tokens=['[UNK]', '[PAD]', '[CLS]', '[SEP]']
    )

    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.train_from_iterator(corpus, trainer=trainer)

    max_length = 128
    tokenizer.enable_padding(pad_id=1, pad_token='[PAD]', length=max_length)
    tokenizer.enable_truncation(max_length=max_length)

    all_encoded = []
    for sentence in corpus:
        token_ids = tokenizer.encode(sentence).ids
        all_encoded.append(token_ids)

    all_tensors = torch.tensor(all_encoded, dtype=torch.long)

    # FIX 1: Added commas inside the brackets to slice columns across all rows!
    inputs = all_tensors[:, :-1]
    targets = all_tensors[:, 1:]

    X_train, X_test, Y_train, Y_test = train_test_split(inputs, targets, test_size=0.2, random_state=42)

    train_tensor = TensorDataset(X_train, Y_train)
    test_tensor = TensorDataset(X_test, Y_test)

    train_loader = DataLoader(train_tensor, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_tensor, batch_size=16)

    class NeuralNetowrk(nn.Module):
        def __init__(self, vocab_size=1000, embed_dim=64):
            super().__init__()
            # FIX 3: Use num_embeddings and padding_idx=1 (integer ID for [PAD])
            self.embedding_layer = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embed_dim, padding_idx=1)
            self.positional_layer = nn.Embedding(num_embeddings=128, embedding_dim=embed_dim)
            
            translayer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=256, batch_first=True)
            self.transformer_stack = nn.TransformerEncoder(translayer, num_layers=2)
            
            # FIX 2: Matched the name to match what we call in forward()
            self.outputs = nn.Linear(64, vocab_size)

        def forward(self, x):
            batch_size, seq_len = x.shape
            
            positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
            
            # FIX 2: Use the exact layer names defined in __init__
            tok_embeds = self.embedding_layer(x)
            pos_embeds = self.positional_layer(positions)
            embeddings = tok_embeds + pos_embeds
            
            causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(x.device)
            
            transformer_out = self.transformer_stack(embeddings, mask=causal_mask, is_causal=True)
            logits = self.outputs(transformer_out)
            
            return logits


    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    # FIX 4: Moved model to device
    model = NeuralNetowrk().to(device)

    # FIX 6: ignore_index=1 so loss ignores [PAD] tokens
    criterion = nn.CrossEntropyLoss(ignore_index=1)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4)

    tokenizer.save("tokenizer.json")

    # FIX 5: Loop through your DataLoader batches inside the epoch loop
    for epoch in range(50):
        model.train()
        epoch_loss = 0
        
        for batch_inputs, batch_targets in train_loader:
            batch_inputs, batch_targets = batch_inputs.to(device), batch_targets.to(device)
            
            optimizer.zero_grad()
            preds = model(batch_inputs)
            
            flattened_preds = preds.view(-1, preds.size(-1))
            flattened_targets = batch_targets.view(-1)

            loss = criterion(flattened_preds, flattened_targets)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f'Epoch {epoch+1}/50 | Loss: {epoch_loss/len(train_loader):.4f}')

    torch.save(model.state_dict(), 'LLMbrain.pth')
    print("Training complete and model saved! 🎉")

def food_classifer():
    vectorizer = TfidfVectorizer()
    model = LogisticRegression()

    sampleX = [
        'Carrot',
        'Cellery',
        'Lettuce',
        'Cabbage',
        'Eggplant',
        'Potato',
        'Tomato',
        'Onion',
        'Green Onion',
        'Apple',
        'Banana',
        'Orange',
        'Pomagranate',
        'Mango',
        'Kiwi',
        'Cheeku',
        'Ice Cream',
        'Chips',
        'Snacks',
        'Cookies',
        'Candy',
        'Chocolate',
        'Ramen',
        'Noodles',
        'Buldak Noodles',
        'Pizza',
        'Burger',
        'Pasta',
        'Cake',
        'Cupcakes',
        'Biscuits'
    ]
    sampleY = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]

    X = vectorizer.fit_transform(sampleX)
    model.fit(X, sampleY)

    while True:
        cmd = input("Enter food for AI Classifier: ")

        if cmd.strip().lower() == 'quit':
            
            break
        cmd_result = vectorizer.transform([cmd])

        prediction = model.predict_proba(cmd_result)

        healthy = prediction[0][0] * 100
        unhealthy = prediction[0][1] * 100

        if healthy > 50:
            print('Healthy: Safe to eat for your body and health!')
        else:
            print('Unhealthy: Not safe to eat basically junk for health and body!')

def storyteller_llm():
    import torch
    import colorama
    from colorama import Fore
    import torch.nn as nn
    import torch.optim as optim
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.model_selection import train_test_split
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer

    with open('story.txt', 'r', encoding='utf-8') as story:
        all_data = story.read()

    corpus = [line.strip() for line in all_data.split('\n') if line.strip()]

    tokenizer = Tokenizer(models.BPE(unk_token='[UNK]'))

    trainer = trainers.BpeTrainer(
        vocab_size=1000,
        special_tokens=['[UNK]', '[SEP]', '[PAD]', '[CLS]']

    )

    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    tokenizer.train_from_iterator(corpus, trainer=trainer)

    max_length = 128
    sep_id = tokenizer.token_to_id('[SEP]')

    stream = []
    for line in corpus:
        stream.extend(tokenizer.encode(line).ids + [sep_id])

    data = torch.tensor(stream, dtype=torch.long)

    split = int(len(data) * 0.9)
    train_data, test_data = data[:split], data[split:]

    block = 128
    stride = 64

    def make_windows(d):
        starts = range(0, len(d) - block - 1, stride)
        X = torch.stack([d[i : i + block] for i in starts])
        Y = torch.stack([d[i + 1 : i + block + 1] for i in starts])
        return TensorDataset(X, Y)

    Train_tensors = make_windows(train_data)
    Test_tensors = make_windows(test_data)

    class StoryNeural(nn.Module):
        def __init__(self, vocab_size=1000, embed_dim=64, max_length=128):
            super().__init__()

            self.embedding_layer = nn.Embedding(vocab_size, embed_dim)
            self.pos_layer = nn.Embedding(max_length, embed_dim)
            transformer_layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=256, batch_first=True)
            self.transformer_stack = nn.TransformerEncoder(transformer_layer, num_layers=2)
            self.outputs = nn.Linear(64, 1000)
        def forward(self, x):
            batch_size, seq_len = x.shape
                    
            positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, seq_len)
            
            # FIX 2: Use the exact layer names defined in __init__
            tok_embeds = self.embedding_layer(x)
            pos_embeds = self.pos_layer(positions)
            embeddings = tok_embeds + pos_embeds
            
            causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(x.device)
            
            transformer_out = self.transformer_stack(embeddings, mask=causal_mask, is_causal=True)
            logits = self.outputs(transformer_out)
            
            return logits

    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    model = StoryNeural().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=3e-4)
    train_loader = DataLoader(Train_tensors, batch_size=8, shuffle=True)
    tokenizer.save('storybrain.json')
    for epoch in range(50):
        model.train()
        epoch_loss = 0

        for batch_inputs, batch_targets in train_loader:
        
            batch_inputs, batch_targets = batch_inputs.to(device), batch_targets.to(device)
            
            optimizer.zero_grad()
            preds = model(batch_inputs)
            
            flattened_preds = preds.view(-1, preds.size(-1))
            flattened_targets = batch_targets.view(-1)

            loss = criterion(flattened_preds, flattened_targets)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        if (epoch + 1) % 5 == 0 or epoch == 0:
            matrint(f'Epoch {epoch+1}/50 | Loss: {epoch_loss/len(train_loader):.4f}')

    torch.save(model.state_dict(), 'storyLLMbrain.pth')
    matrint('Yay! The model has successfully been trained!')


def main():
    while True:
        matrint('====== ECHO OS ======')
        print('Designed for Echo Creativity.')
        time.sleep(1)
        matrint('Starting Up', end='')
        time.sleep(1)
        matrint('.', end='')
        time.sleep(1)
        matrint('.', end='')
        time.sleep(1)
        matrint('.', end='')
        matrint('\nWelcome to Echo OS!')
        time.sleep(0.3)
        model_selection: str = questionary.select(
            'Hi! Choose model: ',
            choices=[
                'Echo Ash.o',
                'Echo Neon.o',
                'Echo Limester Omni'
            ]
        ).ask()

        model_name = model_selection
        time.sleep(0.3)
        matrint('Getting you ready', end='')
        time.sleep(1)
        matrint('.', end='')
        time.sleep(1)
        matrint('.', end='')
        time.sleep(1)
        matrint('.', end='')
        matrint('\nCompleted Setup!')
        choice = questionary.select(
            'Choose Features!: ',
            choices=[
                'Tokenizer LLM (AI)',
                'Food Classifier (AI)',
                'StoryTeller LLM (AI)',
                'System Information',
                'Shut Down'
            ]
        ).ask()

        match choice:
            case 'Tokenizer LLM (AI)':
                tokenizerfunc()

            case 'Food Classifier (AI)':
                food_classifer()

            case 'StoryTeller LLM (AI)':
                storyteller_llm()

            case 'System Information':
                matrint(f'\nVersion: {version}')
                time.sleep(1)
                matrint(f'Model: {model_name}')
        
            case 'Shut Down':
                matrint('Shutting Down', end='')
                time.sleep(1)
                matrint('.', end='')
                time.sleep(1)
                matrint('.', end='')
                time.sleep(1)
                matrint('.', end='')
                break

if __name__ == '__main__':
    main()