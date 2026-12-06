# [SUBMITTED IMPLEMENTATION] Fill the TODOs in this cell; keep public interfaces unchanged.
# Running this cell writes the file only. Run the import cell next, then the notebook checks.
# Keep required helpers/imports in this file; notebook variables are not available to the grader.
"""Q1 — decoding strategies, KV caching and speculative sampling for your A-3 Q5 model.

Everything here is FROM SCRATCH: tensor ops, torch.softmax/topk/sort/multinomial are fine;
Hugging Face generate(), ready-made beam search, logits processors and assisted generation are not.

Model contract used by these functions (and by the autograder's toy models):
    model(idx: LongTensor[B, T]) -> logits: FloatTensor[B, T, V]
Token ids are plain Python lists of ints. Generated ids EXCLUDE the prefix.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _to_list(ids):
    if isinstance(ids,torch.Tensor):
        return [int(i) for i in ids.flatten().tolist()]
    return [int(i) for i in ids]


def _device_of(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        pass
    try:
        return next(model.buffers()).device
    except StopIteration:
        return torch.device("cpu")


def _sample(probs,generator):
    probs=probs.detach().float()
    if generator is not None:
        probs=probs.to(generator.device)
    token=torch.multinomial(probs,1,generator=generator)
    return int(token.item())


def _uniform(generator):
    if generator is None:
        return float(torch.rand(1).item())
    return float(torch.rand(1,generator=generator,device=generator.device).item())


# --- 1.1 ---
@torch.no_grad()
def next_token_logits(model, prefix_ids):
    """Raw next-token logits, shape [V], for a single unpadded prefix (list[int] or 1-D tensor)."""
    # TODO 1: Run the model on the prefix and return the final-position logits.
    ids=_to_list(prefix_ids)
    device=_device_of(model)
    x=torch.tensor([ids],dtype=torch.long,device=device)
    out=model(x)
    if isinstance(out,tuple):
        out=out[0]
    logits=out[0,-1,:]
    return logits.detach().float()


def prepare_prefix(prefix_ids, max_new_tokens, context_limit, overflow_policy="reject"):
    """Return a prefix with len(prefix) + max_new_tokens <= context_limit.
    overflow_policy: "reject" (raise ValueError) or "left_truncate". Never reset/wrap positions."""
    # TODO 2: Reserve output space, then reject or left-truncate an overflowing prefix.
    ids=_to_list(prefix_ids)
    room=context_limit-max_new_tokens
    if room<1:
        raise ValueError("max_new_tokens leaves no room for the prefix")
    if len(ids)<=room:
        return ids
    if overflow_policy=="reject":
        raise ValueError("prefix too long for the context limit")
    if overflow_policy=="left_truncate":
        start=len(ids)-room
        return ids[start:]
    raise ValueError("unknown overflow_policy")


# --- 1.2 ---
def filtered_probs(logits, temperature=1.0, top_k=None, top_p=1.0):
    """softmax(logits / T), then top-k and/or top-p (keep the smallest prefix whose cumulative
    probability >= p, INCLUDING the crossing token), renormalised. Raise ValueError for
    T <= 0, k < 1 or p outside (0, 1]. top_k=None and top_p=1.0 => unrestricted."""
    # TODO 3: Validate the settings, apply temperature and filtering, then renormalize.
    if not temperature>0:
        raise ValueError("temperature must be positive")
    if top_k is not None and top_k<1:
        raise ValueError("top_k must be at least 1")
    if not (top_p>0 and top_p<=1):
        raise ValueError("top_p must be in (0, 1]")
    logits=torch.as_tensor(logits).float()
    probs=torch.softmax(logits/temperature,dim=-1)
    sorted_probs,sorted_idx=torch.sort(probs,descending=True,stable=True)
    kept=sorted_probs.clone()
    if top_k is not None:
        kept[top_k:]=0.0
        kept=kept/kept.sum()
    if top_p<1.0:
        cumulative=torch.cumsum(kept,dim=-1)
        before=cumulative-kept
        mask=before<top_p
        kept=kept*mask
        kept=kept/kept.sum()
    result=torch.zeros_like(probs)
    result[sorted_idx]=kept
    return result


@torch.no_grad()
def generate(model, prefix_ids, max_new_tokens, *, strategy="greedy", eos_id=None,
             temperature=1.0, top_k=None, top_p=1.0, generator=None):
    """strategy in {"greedy", "sample"}. Greedy ties -> lowest token id.
    Returns (new_ids: list[int], trace: dict with "token_probs" (list[float]) and
    "stop_reason" in {"eos", "max_new_tokens"}). Sampling must use `generator`."""
    # TODO 4: Select and append one token per step; record probabilities and the stop reason.
    if strategy not in ("greedy","sample"):
        raise ValueError("strategy must be greedy or sample")
    ids=_to_list(prefix_ids)
    new_ids=[]
    token_probs=[]
    stop_reason="max_new_tokens"
    for step in range(max_new_tokens):
        logits=next_token_logits(model,ids+new_ids)
        if strategy=="greedy":
            probs=torch.softmax(logits,dim=-1)
            best=logits.max()
            ties=(logits==best).nonzero().flatten()
            token=int(ties[0].item())
        else:
            probs=filtered_probs(logits,temperature=temperature,top_k=top_k,top_p=top_p)
            token=_sample(probs,generator)
        new_ids.append(token)
        token_probs.append(float(probs[token].item()))
        if eos_id is not None and token==eos_id:
            stop_reason="eos"
            break
    return new_ids,{"token_probs":token_probs,"stop_reason":stop_reason}


# --- 1.3 ---
@torch.no_grad()
def beam_search(model, prefix_ids, max_new_tokens, beam_width=4, length_penalty=0.0, eos_id=None):
    """Return the best continuation and candidate records from basic beam search.

    Rank children and final candidates by cumulative log-probability. Admit only the
    top beam_width children; move admitted EOS children to the finished list.
    Required calls use length_penalty=0.0; nonzero values are an optional extension.
    Each record contains ids, raw_logprob, score and finished; score equals raw_logprob
    in the required basic implementation. Returned token IDs exclude the prompt.
    """
    # TODO 5: Expand live beams, retain the best children and return candidates ranked by raw score.
    prefix=_to_list(prefix_ids)
    live=[([],0.0)]
    finished=[]
    for step in range(max_new_tokens):
        if len(live)==0:
            break
        children=[]
        for beam_ids,beam_score in live:
            logits=next_token_logits(model,prefix+beam_ids)
            log_probs=torch.log_softmax(logits,dim=-1)
            sorted_lp,sorted_idx=torch.sort(log_probs,descending=True,stable=True)
            count=min(beam_width,len(sorted_lp))
            for j in range(count):
                token=int(sorted_idx[j].item())
                value=float(sorted_lp[j].item())
                children.append((beam_ids+[token],beam_score+value))
        children.sort(key=lambda child:(-child[1],child[0]))
        children=children[:beam_width]
        live=[]
        for child_ids,child_score in children:
            if eos_id is not None and child_ids[-1]==eos_id:
                finished.append((child_ids,child_score))
            else:
                live.append((child_ids,child_score))
    records=[]
    for ids,raw in finished:
        records.append({"ids":ids,"raw_logprob":raw,"score":raw,"finished":True})
    for ids,raw in live:
        records.append({"ids":ids,"raw_logprob":raw,"score":raw,"finished":False})
    if length_penalty!=0:
        for record in records:
            length=len(record["ids"])
            record["score"]=record["raw_logprob"]/(((5+length)/6)**length_penalty)
    records.sort(key=lambda record:(-record["score"],record["ids"]))
    return records[0]["ids"],records


# --- 1.5 ---
class CachedA3LM(nn.Module):
    """Incremental-inference wrapper around a TRAINED A-3 BuiltinDecoderLM
    (tok_emb, pos_emb, encoder.layers[i] = nn.TransformerEncoderLayer, ln_f, head).
    Re-use its weights (split self_attn.in_proj_weight / in_proj_bias into Q, K, V); do not train."""

    def __init__(self, trained_builtin_model):
        super().__init__()
        # TODO 6: Store references to the trained projections, feed-forward layers and norms.
        self.tok_emb=trained_builtin_model.tok_emb
        self.register_buffer("pos_emb",trained_builtin_model.pos_emb,persistent=False)
        self.layers=trained_builtin_model.encoder.layers
        self.ln_f=trained_builtin_model.ln_f
        self.head=trained_builtin_model.head
        self.d_model=self.tok_emb.embedding_dim
        self.n_heads=self.layers[0].self_attn.num_heads
        self.d_head=self.d_model//self.n_heads
        self.max_seq_len=int(self.pos_emb.shape[0])

    def forward(self, input_ids, past_key_values=None):
        """input_ids [B, T_new]; past_key_values: None or list of (K, V) per layer, each
        [B, H, S_past, D]. Returns (logits [B, T_new, V], new_past_key_values).
        Positions continue at S_past; raise ValueError if S_past + T_new exceeds the context."""
        # TODO 7: Append new keys and values, apply the causal offset and continue absolute positions.
        batch,new_len=input_ids.shape
        if past_key_values is None:
            past_len=0
        else:
            past_len=past_key_values[0][0].shape[2]
        if past_len+new_len>self.max_seq_len:
            raise ValueError("sequence longer than the context window")
        positions=self.pos_emb[past_len:past_len+new_len].unsqueeze(0)
        x=self.tok_emb(input_ids)+positions
        d=self.d_model
        heads=self.n_heads
        dh=self.d_head
        new_past=[]
        for index,layer in enumerate(self.layers):
            attn=layer.self_attn
            weight=attn.in_proj_weight
            bias=attn.in_proj_bias
            wq=weight[:d]
            wk=weight[d:2*d]
            wv=weight[2*d:]
            if bias is None:
                bq=None
                bk=None
                bv=None
            else:
                bq=bias[:d]
                bk=bias[d:2*d]
                bv=bias[2*d:]
            if layer.norm_first:
                h=layer.norm1(x)
            else:
                h=x
            q=F.linear(h,wq,bq).view(batch,new_len,heads,dh).transpose(1,2)
            k=F.linear(h,wk,bk).view(batch,new_len,heads,dh).transpose(1,2)
            v=F.linear(h,wv,bv).view(batch,new_len,heads,dh).transpose(1,2)
            if past_key_values is not None:
                k=torch.cat([past_key_values[index][0],k],dim=2)
                v=torch.cat([past_key_values[index][1],v],dim=2)
            new_past.append((k,v))
            total=k.shape[2]
            scores=torch.matmul(q,k.transpose(-2,-1))/math.sqrt(dh)
            key_pos=torch.arange(total,device=x.device).unsqueeze(0)
            query_pos=(past_len+torch.arange(new_len,device=x.device)).unsqueeze(1)
            allowed=key_pos<=query_pos
            scores=scores.masked_fill(~allowed,float("-inf"))
            weights=torch.softmax(scores,dim=-1)
            mixed=torch.matmul(weights,v)
            mixed=mixed.transpose(1,2).reshape(batch,new_len,d)
            mixed=attn.out_proj(mixed)
            if layer.norm_first:
                x=x+mixed
                h2=layer.norm2(x)
                ff=layer.linear2(layer.activation(layer.linear1(h2)))
                x=x+ff
            else:
                x=layer.norm1(x+mixed)
                ff=layer.linear2(layer.activation(layer.linear1(x)))
                x=layer.norm2(x+ff)
        x=self.ln_f(x)
        logits=self.head(x)
        return logits,new_past

    @staticmethod
    def cache_nbytes(past_key_values):
        # TODO 8: Sum tensor storage across every layer’s cached keys and values.
        total=0
        for k,v in past_key_values:
            total+=k.nelement()*k.element_size()
            total+=v.nelement()*v.element_size()
        return total


# --- 1.6 ---
class BigramDraft:
    """Add-one-smoothed bigram draft model over the target vocabulary (sparse counts)."""

    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        self.counts = {}          # prev_id -> {next_id: count}
        self.row_totals = {}

    def fit(self, training_token_ids):
        # TODO 9: Count adjacent training-token pairs sparsely and record each preceding token’s total.
        self.counts={}
        self.row_totals={}
        ids=_to_list(training_token_ids)
        for i in range(len(ids)-1):
            prev=ids[i]
            nxt=ids[i+1]
            if prev not in self.counts:
                self.counts[prev]={}
            row=self.counts[prev]
            row[nxt]=row.get(nxt,0)+1
            self.row_totals[prev]=self.row_totals.get(prev,0)+1
        return self

    def next_probs(self, prefix_ids):
        """Probability vector [V] (float tensor) for the token after prefix_ids[-1]."""
        # TODO 10: Apply add-one smoothing to the preceding token’s sparse count row.
        vocab=self.vocab_size
        ids=_to_list(prefix_ids)
        if len(ids)==0:
            return torch.full((vocab,),1.0/vocab)
        prev=ids[-1]
        total=self.row_totals.get(prev,0)
        denom=float(total+vocab)
        probs=torch.full((vocab,),1.0/denom)
        row=self.counts.get(prev,{})
        for nxt,count in row.items():
            probs[nxt]=(count+1)/denom
        return probs


@torch.no_grad()
def speculative_sample(target, draft, prefix_ids, max_new_tokens, gamma=4, eos_id=None, generator=None, trace=None):
    """Exact speculative sampling (Leviathan et al., 2023) at T = 1.
    `draft` exposes next_probs(prefix_ids) -> [V]; `target` follows the model contract and
    must score each proposed block in ONE forward pass.
    Returns (new_ids: list[int], stats: dict with integer keys
    "proposed", "accepted", "target_calls", "blocks")."""
    # TODO 11: Draft a block, verify it once, then apply acceptance and correction sampling.
    prefix=_to_list(prefix_ids)
    device=_device_of(target)
    new_ids=[]
    stats={"proposed":0,"accepted":0,"target_calls":0,"blocks":0}
    done=False
    while len(new_ids)<max_new_tokens and not done:
        remaining=max_new_tokens-len(new_ids)
        block_size=min(gamma,remaining)
        current=prefix+new_ids
        drafted=[]
        draft_probs=[]
        for j in range(block_size):
            q=torch.as_tensor(draft.next_probs(current+drafted)).detach().float().cpu()
            token=_sample(q,generator)
            drafted.append(token)
            draft_probs.append(q)
            if eos_id is not None and token==eos_id:
                break
        stats["proposed"]+=len(drafted)
        x=torch.tensor([current+drafted],dtype=torch.long,device=device)
        out=target(x)
        if isinstance(out,tuple):
            out=out[0]
        stats["target_calls"]+=1
        stats["blocks"]+=1
        start=len(current)-1
        target_probs=torch.softmax(out[0,start:,:].float(),dim=-1).cpu()
        rejected=False
        for i in range(len(drafted)):
            token=drafted[i]
            p=target_probs[i]
            q=draft_probs[i]
            ratio=float(p[token].item())/float(q[token].item())
            u=_uniform(generator)
            if u<ratio:
                new_ids.append(token)
                stats["accepted"]+=1
                if trace is not None:
                    trace.append({"event":"accept","token":token,"p":float(p[token].item()),"q":float(q[token].item())})
                if eos_id is not None and token==eos_id:
                    done=True
                    break
                if len(new_ids)>=max_new_tokens:
                    done=True
                    break
            else:
                residual=torch.clamp(p-q,min=0.0)
                total=float(residual.sum().item())
                if total<=1e-12:
                    residual=p
                else:
                    residual=residual/total
                fixed=_sample(residual,generator)
                new_ids.append(fixed)
                if trace is not None:
                    trace.append({"event":"reject","token":token,"p":float(p[token].item()),"q":float(q[token].item()),"replacement":fixed})
                rejected=True
                if eos_id is not None and fixed==eos_id:
                    done=True
                if len(new_ids)>=max_new_tokens:
                    done=True
                break
        if not rejected and not done:
            bonus=_sample(target_probs[len(drafted)],generator)
            new_ids.append(bonus)
            if trace is not None:
                trace.append({"event":"bonus","token":bonus})
            if eos_id is not None and bonus==eos_id:
                done=True
    return new_ids[:max_new_tokens],stats
