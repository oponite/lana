"""Randomly initialized, single-block conditional Transformer. No pretrained components."""
import time
import torch
from torch import nn
from contract import DOMAIN, SEEDS, tokenize, render

class Transformer(nn.Module):
    def __init__(self, vocabulary, d=64, heads=4, ff=128):
        super().__init__()
        self.vocabulary = {s:i+2 for i,s in enumerate(vocabulary)}
        self.embedding = nn.Embedding(len(vocabulary)+2,d,padding_idx=0)
        self.position = nn.Embedding(257,d)
        self.attention = nn.MultiheadAttention(d,heads,batch_first=True,dropout=0)
        self.norm1 = nn.LayerNorm(d); self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d,ff),nn.GELU(),nn.Linear(ff,d))
        self.heads = nn.ModuleList(nn.Linear(d,n) for n in DOMAIN)
    def encode(self, texts):
        rows = [[1]+[self.vocabulary[w] for w in tokenize(s)] for s in texts]
        n = max(map(len,rows)); assert n <= 257, 'maximum 256 input tokens'
        return torch.tensor([r+[0]*(n-len(r)) for r in rows],dtype=torch.long)
    def embedded(self,x): return self.embedding(x)+self.position(torch.arange(x.shape[1],device=x.device))
    def block(self,h,mask=None):
        a = self.attention(h,h,h,key_padding_mask=mask,need_weights=False)[0]
        h = self.norm1(h+a)
        return self.norm2(h+self.ff(h))
    def forward(self,x):
        h = self.block(self.embedded(x),x==0)[:,0]
        return [head(h) for head in self.heads]
    @torch.no_grad()
    def predict(self, rows, device='cpu'):
        x = self.encode([r['text'] for r in rows]).to(device)
        probabilities = [h.softmax(-1).cpu() for h in self(x)]
        targets = torch.stack([p.argmax(-1) for p in probabilities],1).tolist()
        sentences = [render(t) for t in targets]
        return probabilities, targets, sentences

def sync(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize()
    if str(device)=='mps': torch.mps.synchronize()

def fit(model, rows, validation, device='cpu', epochs=20, budget_seconds=None):
    start=time.perf_counter(); cpu_start=time.process_time(); validation_seconds=0; optimization_seconds=0; exposures=0
    torch.manual_seed(SEEDS['training'])
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(),lr=0.003,weight_decay=0.01)
    x = model.encode([r['text'] for r in rows]); y = torch.tensor([r['target'] for r in rows])
    generator = torch.Generator().manual_seed(SEEDS['training'])
    preparation_seconds=time.perf_counter()-start; history=[]; exhausted=False
    best_accuracy=-1;best_state=None;selected_epoch=0;selected_exposures=0
    for epoch in range(epochs):
        order = torch.randperm(len(rows),generator=generator)
        sync(device); optimize_start=time.perf_counter()
        for indices in order.split(128):
            if budget_seconds is not None and time.perf_counter()-start-validation_seconds>=budget_seconds:
                exhausted=True;break
            logits = model(x[indices].to(device)); target = y[indices].to(device)
            loss = sum(nn.functional.cross_entropy(h,target[:,j]) for j,h in enumerate(logits))
            optimizer.zero_grad(); loss.backward(); optimizer.step();exposures+=len(indices)
        sync(device);optimization_seconds+=time.perf_counter()-optimize_start
        model.eval(); val_start=time.perf_counter()
        with torch.no_grad():
            probabilities, predictions, _ = model.predict(validation,device)
        exact = sum(p==r['target'] for p,r in zip(predictions,validation))/len(validation)
        if exact>best_accuracy:
            best_accuracy=exact;selected_epoch=epoch+1;selected_exposures=exposures
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        validation_seconds+=time.perf_counter()-val_start
        history.append(dict(epoch=epoch+1,observations=exposures,unique_observations=min(exposures,len(rows)),
                            seconds=time.perf_counter()-start,training_seconds=time.perf_counter()-start-validation_seconds,validation_accuracy=exact))
        if exhausted:break
        model.train()
    sync(device);model.load_state_dict(best_state);model.eval()
    return dict(selected_epoch=selected_epoch,selected_exposures=selected_exposures,best_validation_accuracy=best_accuracy,seconds=time.perf_counter()-start,training_seconds=time.perf_counter()-start-validation_seconds,
                preparation_seconds=preparation_seconds,optimization_seconds=optimization_seconds,validation_seconds=validation_seconds,
                cpu_seconds=time.process_time()-cpu_start,history=history,training_exposures=exposures,
                epochs_completed=len(history),requested_epochs=epochs,optimizer='AdamW',learning_rate=0.003,batch=128,device=device,
                budget_seconds=budget_seconds,budget_exhausted=exhausted)
