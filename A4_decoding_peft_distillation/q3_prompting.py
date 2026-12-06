# [SUBMITTED IMPLEMENTATION] Fill the TODOs in this cell; keep public interfaces unchanged.
# Running this cell writes the file only. Run the import cell next, then the notebook checks.
# Keep required helpers/imports in this file; notebook variables are not available to the grader.
"""Q3 — strict output parsing and self-consistency voting (used by every Q3 method)."""
import re

import common

LABELS = common.LABELS


def parse_label(generated_text, label_names=LABELS):
    """Return 0 / 1 / -1 from the GENERATED suffix only.
    The last non-empty line must be 'LABEL: <name>' (strip whitespace, casefold; a trailing '.'
    is allowed). Missing, unknown or conflicting labels -> -1. No fuzzy synonyms, no default class."""
    # TODO 1: Check the final generated line and reject missing, unknown or conflicting labels.
    text=str(generated_text)
    names=[str(n).casefold() for n in label_names]
    lines=[line.strip() for line in text.strip().splitlines() if line.strip()]
    if len(lines)==0:
        return -1
    found=re.findall(r"label\s*:\s*([A-Za-z]+)",text,flags=re.IGNORECASE)
    values=set([word.casefold() for word in found])
    if len(values)>1:
        return -1
    match=re.fullmatch(r"label\s*:\s*([A-Za-z]+)\.?",lines[-1],flags=re.IGNORECASE)
    if match is None:
        return -1
    word=match.group(1).casefold()
    if word not in names:
        return -1
    return names.index(word)


def self_consistency(answers, task):
    """Majority vote over valid answers.
    Use task="imdb": answers are 0/1/-1 (invalid -1).
    Invalid answers cast no vote; all-invalid -> (-1, 0, False).
    Ties -> LABELS order.
    Returns (prediction, n_valid_votes, is_tie)."""
    # TODO 2: Count valid answers, handle ties and return the vote statistics.
    if task!="imdb":
        raise ValueError("only task imdb is supported")
    counts={}
    valid=0
    for answer in answers:
        if answer in (0,1):
            counts[answer]=counts.get(answer,0)+1
            valid+=1
    if valid==0:
        return -1,0,False
    best=max(counts.values())
    leaders=sorted([label for label,count in counts.items() if count==best])
    return leaders[0],valid,len(leaders)>1
