"""Tensor reachability only. CPU parsing and sound inference remain in Lana."""
import numpy as np
import torch

def graph_workload(n=1000, degree=2):
    # A temporal dependency DAG: every edge connects an earlier event to a later
    # event; all nodes participate, and every hop evaluates actual relationships.
    src=[]; dst=[]
    for offset in range(1,degree+1):
        src.extend(range(n-offset)); dst.extend(range(offset,n))
    return np.array([src,np.full(len(src),5),dst],dtype=np.int32).T.copy()

def numpy_reach(edges, starts, n, depth, role=5):
    frontier=np.zeros((len(starts),n),dtype=bool)
    frontier[np.arange(len(starts)),starts]=True
    for _ in range(depth):
        nxt=np.zeros_like(frontier)
        eligible=edges[edges[:,1]==role]
        for b in range(len(starts)):
            active=frontier[b,eligible[:,0]]
            nxt[b,eligible[active,2]]=True
        frontier=nxt
    return frontier

def reach(edges, starts, n, depth, role=5):
    frontier=torch.zeros((len(starts),n),dtype=torch.int32,device=edges.device)
    frontier[torch.arange(len(starts),device=edges.device),starts]=1
    src,rel,dst=edges.unbind(1)
    for _ in range(depth):
        messages=frontier[:,src.long()]*(rel==role).to(torch.int32)
        nxt=torch.zeros_like(frontier)
        nxt.scatter_add_(1,dst.long().expand(len(starts),-1),messages)
        frontier=(nxt>0).to(torch.int32)
    return frontier.bool()

def backends():
    return ['cpu']+(['cuda'] if torch.cuda.is_available() else ['mps'] if torch.backends.mps.is_available() else [])

def select_active(graphs,device):
    """Select role edges for each active event; preserve original evidence IDs."""
    rows=[];active=[]
    for b,g in enumerate(graphs):
        active.append(g['events'][-1])
        rows.extend([b,i,*e] for i,e in enumerate(g['edges']))
    tensor=torch.tensor(rows,dtype=torch.int32,device=device).reshape(-1,5)
    ids=torch.tensor(active,dtype=torch.int32,device=device)
    chosen=tensor[(tensor[:,2]==ids[tensor[:,0].long()]) & (tensor[:,3]<5)].cpu().tolist()
    out=[dict(nodes=g['nodes'],events=[g['events'][-1]],edges=[],edge_ids=[],status=g['status']) for g in graphs]
    for b,i,src,role,dst in chosen:
        out[b]['edges'].append([src,role,dst]);out[b]['edge_ids'].append(i)
    return out
