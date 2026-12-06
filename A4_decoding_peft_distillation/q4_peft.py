# [SUBMITTED IMPLEMENTATION] Fill the TODOs in this cell; keep public interfaces unchanged.
# Running this cell writes the file only. Run the import cell next, then the notebook checks.
# Keep required helpers/imports in this file; notebook variables are not available to the grader.
"""Q4 — parameter-efficient fine-tuning FROM SCRATCH: soft prompts, adapters, LoRA, LoRMA.
`peft` and adapter libraries are NOT allowed in this file."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

import common
from q2_classifier import SentimentClassifier, make_classifier, last_nonpad

# --- 4.1 soft prompts ---
# Trainable continuous vectors prepended to each input sequence.
class SoftPrompt(nn.Module):
    def __init__(self, init_embeddings):           # [m, hidden]
        super().__init__()
        # TODO 1: Register the initial prompt embeddings as trainable parameters.
        self.prompt=nn.Parameter(init_embeddings.detach().clone().float())

    def forward(self, token_embeddings, attention_mask):
        """Return (embeddings [B, m+T, d], mask [B, m+T]) with the prompt FIRST."""
        # TODO 2: Prepend the learned vectors and extend the attention mask.
        batch=token_embeddings.shape[0]
        count=self.prompt.shape[0]
        prompt=self.prompt.unsqueeze(0).expand(batch,-1,-1).to(token_embeddings.dtype)
        embeddings=torch.cat([prompt,token_embeddings],dim=1)
        prefix=torch.ones(batch,count,dtype=attention_mask.dtype,device=attention_mask.device)
        mask=torch.cat([prefix,attention_mask],dim=1)
        return embeddings,mask


class SoftPromptClassifier(nn.Module):
    """Wraps a frozen SentimentClassifier `clf` and a SoftPrompt `soft`;
    forward(input_ids, attention_mask) -> [B, 2] logits pooled at the last REAL text token."""

    def __init__(self, clf, soft_prompt):
        super().__init__()
        self.clf, self.soft = clf, soft_prompt

    def forward(self, input_ids=None, attention_mask=None):
        # TODO 3: Pass prompt-plus-text embeddings through the backbone and pool the last real text token.
        if attention_mask is None:
            attention_mask=torch.ones_like(input_ids)
        embeddings=self.clf.backbone.wte(input_ids)
        embeddings,mask=self.soft(embeddings,attention_mask)
        hidden=self.clf.backbone(inputs_embeds=embeddings,attention_mask=mask).last_hidden_state
        count=self.soft.prompt.shape[0]
        pooled=last_nonpad(hidden[:,count:],attention_mask)
        return self.clf.classifier(pooled)


# --- 4.2 adapters ---
class BottleneckAdapter(nn.Module):
    """h' = h + W_up GELU(W_down h + b_down) + b_up, with W_up and b_up zero-initialised.

    Optional variants (4.2 "Variants"; the defaults reproduce the required run exactly):
      init_std: None -> W_up, b_up = 0 (required, exact identity at step 0).
                float sigma -> W_down and W_up drawn from N(0, sigma^2), biases 0 (zero-mean Gaussian init, so
                the adapter is only approximately the identity at step 0, by an amount that grows with sigma).
      enabled:  public bool attribute, default True. When False, forward returns hidden_states unchanged, so
                a trained adapter can be switched off layer by layer for the ablation study (no retraining)."""

    def __init__(self, hidden_size, bottleneck=16, init_std=None):
        super().__init__()
        # TODO 4: Create the down/up projections and zero-initialize the up projection and its bias.
        #         Variants: with init_std set, use the Gaussian initialisation above; add self.enabled = True.
        self.down=nn.Linear(hidden_size,bottleneck)
        self.up=nn.Linear(bottleneck,hidden_size)
        if init_std is None:
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)
        else:
            nn.init.normal_(self.down.weight,mean=0.0,std=init_std)
            nn.init.normal_(self.up.weight,mean=0.0,std=init_std)
            nn.init.zeros_(self.down.bias)
            nn.init.zeros_(self.up.bias)
        self.enabled=True

    def forward(self, hidden_states):
        # TODO 5: Apply the bottleneck transformation and add the residual input.
        #         Variants: if not self.enabled, return hidden_states unchanged.
        if not self.enabled:
            return hidden_states
        return hidden_states+self.up(F.gelu(self.down(hidden_states)))


# --- 4.3 LoRA ---
class LoRAConv1D(nn.Module):
    """LoRA around a GPT-2 Conv1D (weight stored [in, out], computes x @ W + b).
    Attributes: base (frozen Conv1D), lora_A [r, in] (random), lora_B [out, r] (zeros), scaling = alpha / r.

    Optional variants (4.3 "Variants"; the defaults reproduce the required run exactly):
      targets: None -> ONE (A, B) pair over the whole fused c_attn output (required run).
               A subset of ("q", "k", "v") -> one independent (A, B) pair per listed projection, each acting
               only on its own column block of the fused output (Q = cols 0:d, K = d:2d, V = 2d:3d,
               d = out_features // 3). Columns of unlisted projections stay bit-identical to the frozen layer.
               (W_o is NOT a block of c_attn: attach_peft wraps attn.c_proj in its own LoRAConv1D, targets=None.)
      swap_ab: False -> A random (Kaiming-uniform), B = 0   (standard; "Experiment 2")
               True  -> A = 0, B random (same initialiser family, applied to the [out, r] tensor)   ("Experiment 1")
               Either way the update is exactly zero at step 0."""

    def __init__(self, base_conv1d, rank=8, alpha=16, targets=None, swap_ab=False):
        super().__init__()
        # TODO 6: Freeze the base and initialize the low-rank factors and scaling.
        #         Variants: build one pair per target (B is [d, r] for a single projection) and let swap_ab
        #         decide which factor is the zero-initialised one. Keep lora_A / lora_B for targets=None.
        self.base=base_conv1d
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        in_features=self.base.weight.shape[0]
        out_features=self.base.weight.shape[1]
        self.nx=in_features
        self.nf=out_features
        self.rank=rank
        self.alpha=alpha
        self.scaling=alpha/rank
        self.swap_ab=swap_ab
        if targets is None:
            self.targets=None
            A,B=self.make_pair(in_features,out_features)
            self.lora_A=nn.Parameter(A)
            self.lora_B=nn.Parameter(B)
        else:
            for name in targets:
                if name not in ("q","k","v"):
                    raise ValueError("targets must be a subset of q, k, v")
            self.targets=tuple(name for name in ("q","k","v") if name in targets)
            self.block=out_features//3
            self.lora_A=nn.ParameterDict()
            self.lora_B=nn.ParameterDict()
            for name in self.targets:
                A,B=self.make_pair(in_features,self.block)
                self.lora_A[name]=nn.Parameter(A)
                self.lora_B[name]=nn.Parameter(B)

    def make_pair(self, in_features, out_features):
        weight=self.base.weight
        A=torch.empty(self.rank,in_features,dtype=weight.dtype,device=weight.device)
        B=torch.empty(out_features,self.rank,dtype=weight.dtype,device=weight.device)
        if self.swap_ab:
            nn.init.zeros_(A)
            nn.init.kaiming_uniform_(B,a=math.sqrt(5))
        else:
            nn.init.kaiming_uniform_(A,a=math.sqrt(5))
            nn.init.zeros_(B)
        return A,B

    def forward(self, x):
        # TODO 7: Add the scaled low-rank branch to the frozen projection output.
        #         Variants: add each pair's branch only to its own column block of the output.
        out=self.base(x)
        if self.targets is None:
            delta=(x@self.lora_A.t())@self.lora_B.t()
            return out+self.scaling*delta.to(out.dtype)
        pieces=list(out.split(self.block,dim=-1))
        for name in self.targets:
            index=("q","k","v").index(name)
            delta=(x@self.lora_A[name].t())@self.lora_B[name].t()
            pieces[index]=pieces[index]+self.scaling*delta.to(out.dtype)
        return torch.cat(pieces,dim=-1)

    def merged_copy(self):
        """Independent Conv1D whose weight has the scaled update applied exactly once."""
        # TODO 8: Create an independent projection with the weight update applied once.
        #         Variants: each pair's scaled update is added only to its own column block of the weight.
        weight=self.base.weight.detach().clone()
        with torch.no_grad():
            if self.targets is None:
                weight=weight+self.scaling*(self.lora_B@self.lora_A).t()
            else:
                for name in self.targets:
                    start=("q","k","v").index(name)*self.block
                    weight[:,start:start+self.block]+=self.scaling*(self.lora_B[name]@self.lora_A[name]).t()
        merged=Conv1D(self.nf,self.nx).to(device=weight.device,dtype=weight.dtype)
        with torch.no_grad():
            merged.weight.copy_(weight)
            merged.bias.copy_(self.base.bias.detach())
        for parameter in merged.parameters():
            parameter.requires_grad_(False)
        return merged


# --- 4.4 LoRMA ---
LORMA_VARIANT = {"name": "LoRMA_plus", "equation": "W' = (s*B A + I) W0 with s=2 (alpha/r, alpha=2r); B [d_out, r], A [r, d_out]; output-side multiplication, rank inflation by the added identity", "paper_version": "arXiv:2506.07621 (LoRMA_plus as described in the assignment text; check the section number against your copy of the paper)", "scale": 2.0}


def lorma_scale(variant_config):
    if variant_config is None:
        return 1.0
    return float(variant_config.get("scale",1.0))


def make_lorma_factors(d_in, d_out, rank, init=False, generator=None, dtype=torch.float64, swap_ab=False):
    """Factor tensors for YOUR variant acting on a weight W of shape [d_out, d_in] (nn.Linear
    orientation). init=True -> the paper's base-preserving initialisation (output == x @ W.T);
    init=False -> random non-trivial factors. Returns a tuple accepted by lorma_dense/lorma_reordered.
    swap_ab (4.4 "Variants", only meaningful with init=True; default False = the paper's initialisation):
    exchange which factor is zero-initialised (A = 0, B random) while keeping the output == x @ W.T."""
    # TODO 9: Construct factors for the selected variant and initialization mode.
    if not init:
        B=torch.randn(d_out,rank,generator=generator,dtype=dtype)*0.3
        A=torch.randn(rank,d_out,generator=generator,dtype=dtype)*0.3
        return B,A
    if swap_ab:
        A=torch.zeros(rank,d_out,dtype=dtype)
        bound=1.0/math.sqrt(rank)
        B=(torch.rand(d_out,rank,generator=generator,dtype=dtype)*2-1)*bound
        return B,A
    B=torch.zeros(d_out,rank,dtype=dtype)
    bound=1.0/math.sqrt(d_out)
    A=(torch.rand(rank,d_out,generator=generator,dtype=dtype)*2-1)*bound
    return B,A


def lorma_dense(x, frozen_weight, factors, variant_config=None):
    """Literal paper equation: materialise the adapted weight, return x @ W'.T."""
    # TODO 10: Build the adapted weight from the selected paper equation.
    B,A=factors
    scale=lorma_scale(variant_config)
    identity=torch.eye(frozen_weight.shape[0],dtype=frozen_weight.dtype,device=frozen_weight.device)
    adapted=(scale*(B@A)+identity)@frozen_weight
    return x@adapted.t()


def lorma_delta(h, factors, variant_config=None):
    B,A=factors
    return lorma_scale(variant_config)*((h@A.t())@B.t())


def lorma_reordered(x, frozen_weight, factors, variant_config=None):
    """Same function without materialising d x d products."""
    # TODO 11: Apply the same transformation without materializing square weight products.
    h=x@frozen_weight.t()
    return h+lorma_delta(h,factors,variant_config)


# Frozen GPT-2 projection wrapped with the selected trainable multiplicative adaptation.
class LoRMAConv1D(nn.Module):
    """Optional variants (4.4 "Variants"; defaults reproduce the required run exactly):
      targets: None -> factors over the whole fused output (d_out = 3d). A subset of ("q", "k", "v") -> one
               independent set of factors per listed projection, acting on its d output rows only (d_out = d).
      swap_ab: False -> paper initialisation; True -> A = 0, B random, still base-preserving."""

    def __init__(self, base_conv1d, rank=8, variant_config=None, targets=None, swap_ab=False):
        super().__init__()
        # TODO 12: Freeze the GPT-2 projection and register the selected LoRMA factors.
        #          Variants: one factor set per target, built with make_lorma_factors(..., swap_ab=swap_ab).
        self.base=base_conv1d
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        weight=self.base.weight
        in_features=weight.shape[0]
        out_features=weight.shape[1]
        self.nx=in_features
        self.nf=out_features
        self.rank=rank
        self.variant_config=variant_config if variant_config is not None else LORMA_VARIANT
        if targets is None:
            self.targets=None
            B,A=make_lorma_factors(in_features,out_features,rank,init=True,dtype=weight.dtype,swap_ab=swap_ab)
            self.lorma_B=nn.Parameter(B.to(weight.device))
            self.lorma_A=nn.Parameter(A.to(weight.device))
        else:
            for name in targets:
                if name not in ("q","k","v"):
                    raise ValueError("targets must be a subset of q, k, v")
            self.targets=tuple(name for name in ("q","k","v") if name in targets)
            self.block=out_features//3
            self.lorma_B=nn.ParameterDict()
            self.lorma_A=nn.ParameterDict()
            for name in self.targets:
                B,A=make_lorma_factors(in_features,self.block,rank,init=True,dtype=weight.dtype,swap_ab=swap_ab)
                self.lorma_B[name]=nn.Parameter(B.to(weight.device))
                self.lorma_A[name]=nn.Parameter(A.to(weight.device))

    def forward(self, x):
        # TODO 13: Apply the reordered multiplicative transformation in the correct weight orientation.
        #          Variants: transform only the target block(s) of output columns; leave the rest of c_attn as is.
        if self.targets is None:
            out=lorma_reordered(x,self.base.weight.t(),(self.lorma_B,self.lorma_A),self.variant_config)
            return out+self.base.bias
        out=self.base(x)
        pieces=list(out.split(self.block,dim=-1))
        for name in self.targets:
            index=("q","k","v").index(name)
            start=index*self.block
            h=x@self.base.weight[:,start:start+self.block]
            delta=lorma_delta(h,(self.lorma_B[name],self.lorma_A[name]),self.variant_config)
            pieces[index]=pieces[index]+delta.to(out.dtype)
        return torch.cat(pieces,dim=-1)


# --- attach + reload ---
def add_adapter_to_block(block, adapter):
    block.adapter=adapter
    def hook(module, inputs, output):
        if isinstance(output,tuple):
            return (module.adapter(output[0]),)+tuple(output[1:])
        return module.adapter(output)
    block.register_forward_hook(hook)


def soft_prompt_init(classifier, config):
    backbone=classifier.backbone
    count=config.get("num_virtual_tokens",16)
    mode=config.get("init","vocab")
    vocab=backbone.wte.weight.shape[0]
    hidden=backbone.wte.weight.shape[1]
    if mode=="random":
        generator=torch.Generator().manual_seed(int(config.get("seed",common.SEED)))
        return torch.rand(count,hidden,generator=generator)-0.5
    if mode=="class_label":
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(config.get("backbone",common.BACKBONE_ID),revision=config.get("revision"))
        words=[tokenizer(" negative")["input_ids"][0],tokenizer(" positive")["input_ids"][0]]
        ids=[words[i%2] for i in range(count)]
    elif mode=="vocab":
        ids=config.get("init_token_ids")
        if ids is None:
            ids=list(range(1000,1000+count))
        ids=[int(ids[i%len(ids)])%vocab for i in range(count)]
    else:
        raise ValueError("init must be vocab, random or class_label")
    return backbone.wte.weight.detach().cpu()[ids].clone()


def attach_peft(classifier, method, config=None):
    """classifier = make_classifier(..., mode="frozen"). method in
    {"soft_prompt", "adapter", "lora", "lorma"}. Freeze everything except the PEFT parameters
    and the head. Returns (model on common.DEVICE, list of trainable parameter names).
    Optional keys for "lora" / "lorma" (ignored by the other methods): config["targets"] (None = required fused
    c_attn run; for "lora" a subset of ("q", "k", "v", "o"), for "lorma" a subset of ("q", "k", "v")),
    config["swap_ab"] (bool), and config["rank"] / config["alpha"] (the autograder already passes them);
    defaults = required run. Other optional keys: config["init"] for "soft_prompt" in {"vocab" (default; uses
    init_token_ids), "random", "class_label"} together with config["num_virtual_tokens"]; and
    config["adapter_init_std"] (None or float) for "adapter"."""
    # TODO 14: Attach the selected modules and enable gradients only for them and the head.
    #          Soft prompt: build init_embeddings from config.get("init", "vocab"); adapter: pass
    #          config.get("adapter_init_std"). Pass config.get("targets") and config.get("swap_ab", False) to
    #          LoRAConv1D / LoRMAConv1D. For LoRA, "q"/"k"/"v" go into ONE wrapper around each block's c_attn;
    #          "o" wraps attn.c_proj separately.
    config=dict(config or {})
    if method not in ("soft_prompt","adapter","lora","lorma"):
        raise ValueError("unknown method "+str(method))
    for parameter in classifier.parameters():
        parameter.requires_grad_(False)
    for parameter in classifier.classifier.parameters():
        parameter.requires_grad_(True)
    classifier.backbone_eval=True
    backbone=classifier.backbone
    hidden=backbone.config.hidden_size
    targets=config.get("targets")
    swap_ab=bool(config.get("swap_ab",False))
    rank=config.get("rank",8)
    alpha=config.get("alpha",16)
    model=classifier
    if method=="soft_prompt":
        model=SoftPromptClassifier(classifier,SoftPrompt(soft_prompt_init(classifier,config)))
    elif method=="adapter":
        for block in backbone.h:
            add_adapter_to_block(block,BottleneckAdapter(hidden,config.get("bottleneck",16),config.get("adapter_init_std")))
    elif method=="lora":
        if targets is None:
            for block in backbone.h:
                block.attn.c_attn=LoRAConv1D(block.attn.c_attn,rank,alpha,None,swap_ab)
        else:
            for name in targets:
                if name not in ("q","k","v","o"):
                    raise ValueError("lora targets must be a subset of q, k, v, o")
            fused=[name for name in targets if name in ("q","k","v")]
            for block in backbone.h:
                if len(fused)>0:
                    block.attn.c_attn=LoRAConv1D(block.attn.c_attn,rank,alpha,tuple(fused),swap_ab)
                if "o" in targets:
                    block.attn.c_proj=LoRAConv1D(block.attn.c_proj,rank,alpha,None,swap_ab)
    else:
        for block in backbone.h:
            block.attn.c_attn=LoRMAConv1D(block.attn.c_attn,rank,config.get("variant_config"),targets,swap_ab)
    model=model.to(common.DEVICE)
    names=[name for name,parameter in model.named_parameters() if parameter.requires_grad]
    return model,names


def reload_q4(method, root=None):
    """Fresh frozen GPT-2 + attach_peft(method) + saved trainable state from
    submissions/q4/weights.pt; return a predictor with predict(texts)."""
    # TODO 15: Rebuild the frozen backbone, attach the method and load its trainable state.
    #          Restore "targets" and "swap_ab" from the saved config so a variant reloads as the same function.
    from transformers import AutoTokenizer
    weights=common.load_weights("q4",root)
    entry=weights[method]
    config=dict(entry["config"])
    config["targets"]=config.get("targets")
    config["swap_ab"]=config.get("swap_ab",False)
    classifier=make_classifier(config["backbone"],None,"frozen",config.get("revision"))
    model,names=attach_peft(classifier,method,config)
    missing,unexpected=model.load_state_dict(entry["state"],strict=False)
    if len(unexpected)>0:
        raise ValueError("unexpected keys in saved state: "+str(unexpected[:5]))
    still_missing=[name for name in names if name in missing]
    if len(still_missing)>0:
        raise ValueError("trainable parameters missing from saved state: "+str(still_missing[:5]))
    tokenizer=AutoTokenizer.from_pretrained(config["backbone"],revision=config.get("revision"))
    collate=common.make_classifier_collate(tokenizer,max_length=config["max_length"])
    return common.ClassifierPredictor(model,collate)
