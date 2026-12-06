# [SUBMITTED IMPLEMENTATION] Fill the TODOs in this cell; keep public interfaces unchanged.
# Running this cell writes the file only. Run the import cell next, then the notebook checks.
# Keep required helpers/imports in this file; notebook variables are not available to the grader.
"""Q6 — knowledge distillation into a DistilGPT-2 classifier."""
import torch
import torch.nn.functional as F

import common
from q2_classifier import SentimentClassifier, make_classifier


def distillation_loss(student_logits, teacher_logits, labels, tau=2.0, kd_weight=0.5):
    """(1 - λ) CE(y, z_s) + λ τ² KL(softmax(z_t/τ) || softmax(z_s/τ)), batch mean.
    CE uses UNSCALED student logits; teacher logits are detached.
    Returns (total_loss, {"ce": float, "kd": float})."""
    # TODO 1: Use stable log probabilities and detach the teacher before computing KL.
    teacher_logits=teacher_logits.detach().float()
    student_logits=student_logits.float()
    ce=F.cross_entropy(student_logits,labels)
    log_teacher=F.log_softmax(teacher_logits/tau,dim=-1)
    log_student=F.log_softmax(student_logits/tau,dim=-1)
    teacher_probs=log_teacher.exp()
    kd=(teacher_probs*(log_teacher-log_student)).sum(dim=-1).mean()*tau**2
    total=(1-kd_weight)*ce+kd_weight*kd
    return total,{"ce":float(ce.detach()),"kd":float(kd.detach())}


def reload_q6(mode, root=None):
    """Rebuild the "ce" or "kd" DistilGPT-2 student from submissions/q6/weights.pt;
    return a predictor with predict(texts)."""
    # TODO 2: Load the requested student state and its saved prediction settings.
    from transformers import AutoTokenizer
    weights=common.load_weights("q6",root)
    entry=weights[mode]
    config=entry["config"]
    model=make_classifier(config["student"],None,"full",config.get("revision"))
    model.load_state_dict(entry["state"],strict=False)
    tokenizer=AutoTokenizer.from_pretrained(config["student"],revision=config.get("revision"))
    collate=common.make_classifier_collate(tokenizer,max_length=config["max_length"])
    return common.ClassifierPredictor(model,collate)
