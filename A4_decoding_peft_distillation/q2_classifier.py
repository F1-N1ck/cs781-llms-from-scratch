# [SUBMITTED IMPLEMENTATION] Fill the TODOs in this cell; keep public interfaces unchanged.
# Running this cell writes the file only. Run the import cell next, then the notebook checks.
# Keep required helpers/imports in this file; notebook variables are not available to the grader.
"""Q2 — GPT-2 sentiment classifier (last non-padding token pooling + linear head)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

import common


def last_nonpad(hidden_states, attention_mask):
    """Pool [B, T, d] -> [B, d] at the LAST position whose attention_mask is 1.
    Raise ValueError for an all-padding row. Never locate padding by token value."""
    # TODO 1: Find each row’s final valid mask position and gather its hidden state.
    mask=attention_mask.long()
    if bool((mask.sum(dim=1)==0).any()):
        raise ValueError("a row has no valid (non-padding) position")
    batch,length=mask.shape
    positions=torch.arange(length,device=mask.device).unsqueeze(0)
    last=(mask*positions).max(dim=1).values
    rows=torch.arange(batch,device=hidden_states.device)
    return hidden_states[rows,last.to(hidden_states.device)]


# GPT-2 backbone with a two-class head over the last non-padding hidden state.
class SentimentClassifier(nn.Module):
    def __init__(self, backbone, hidden_size, num_classes=2):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(hidden_size, num_classes)
        self.backbone_eval = False      # True => frozen backbone stays in eval mode (dropout off)

    def train(self, mode=True):
        # Keep dropout disabled in the frozen feature extractor during linear probing.
        super().train(mode)
        if self.backbone_eval:
            self.backbone.eval()
        return self

    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None):
        """Return [B, 2] class logits (NOT the LM-head vocabulary logits)."""
        # TODO 2: Run the backbone, pool the last valid state and apply the classification head.
        if attention_mask is None:
            if input_ids is not None:
                attention_mask=torch.ones_like(input_ids)
            else:
                attention_mask=torch.ones(inputs_embeds.shape[:2],dtype=torch.long,device=inputs_embeds.device)
        if inputs_embeds is not None:
            output=self.backbone(inputs_embeds=inputs_embeds,attention_mask=attention_mask)
        else:
            output=self.backbone(input_ids=input_ids,attention_mask=attention_mask)
        hidden=output.last_hidden_state
        pooled=last_nonpad(hidden,attention_mask)
        return self.classifier(pooled)


def classification_loss(model, batch):
    """loss_fn for common.train_updates."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    return F.cross_entropy(logits.float(), batch["labels"])


def make_classifier(backbone_id=common.BACKBONE_ID, initial_head_state=None, mode="full", revision=None):
    """Fresh pretrained backbone + 2-way head on common.DEVICE.
    mode "full": everything trainable; "linear_probe" / "frozen": backbone frozen and kept in
    eval mode (backbone_eval=True), head trainable."""
    # TODO 3: Restore the initial head and set trainable parameters for the selected regime.
    if mode not in ("full","linear_probe","frozen"):
        raise ValueError("mode must be full, linear_probe or frozen")
    backbone=AutoModel.from_pretrained(backbone_id,revision=revision)
    model=SentimentClassifier(backbone,backbone.config.hidden_size)
    if initial_head_state is not None:
        model.classifier.load_state_dict(initial_head_state)
    if mode=="full":
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        model.backbone_eval=False
    else:
        for parameter in model.backbone.parameters():
            parameter.requires_grad_(False)
        for parameter in model.classifier.parameters():
            parameter.requires_grad_(True)
        model.backbone_eval=True
    model.to(common.DEVICE)
    return model


def reload_q2(method, root=None):
    """Rebuild "linear_probe" or "full" from submissions/q2/weights.pt (+ its saved config)
    and return a predictor with predict(texts) -> (labels [N], probs [N, 2]).
    Hint: common.load_weights("q2", root), common.ClassifierPredictor, common.make_classifier_collate."""
    # TODO 4: Rebuild the saved classifier and return its text prediction interface.
    weights=common.load_weights("q2",root)
    entry=weights[method]
    config=entry["config"]
    if method=="linear_probe":
        mode="linear_probe"
    else:
        mode="full"
    model=make_classifier(config["backbone"],weights["initial_head"],mode,config.get("revision"))
    missing,unexpected=model.load_state_dict(entry["state"],strict=False)
    if len(unexpected)>0:
        raise ValueError("unexpected keys in saved state: "+str(unexpected[:5]))
    tokenizer=AutoTokenizer.from_pretrained(config["backbone"],revision=config.get("revision"))
    collate=common.make_classifier_collate(tokenizer,max_length=config["max_length"])
    return common.ClassifierPredictor(model,collate)
