"""Selective TinyStories revision using autoregressive likelihood."""
import re

import torch
from torch.nn import functional as F

DEFAULT_AR = "roneneldan/TinyStories-33M"
REPEAT = re.compile(r"(?<![\w'’-])([a-z]+)([ \t]+\1)(?![\w'’-])", re.I)


def candidates(text):
    """Keep the original first. Try independent deletions at up to three sites."""
    edits = [m.span(2) for m in REPEAT.finditer(text)][:3]
    choices = [text]
    for start, end in reversed(edits):
        choices += [s[:start] + s[end:] for s in choices]
    return choices


class Refiner:
    def __init__(self, checkpoint=DEFAULT_AR):
        self.checkpoint = checkpoint
        self.model = None

    @torch.inference_mode()
    def scores(self, choices):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if self.model is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.checkpoint, weights_only=True).eval()
        tok = self.tokenizer
        rows = [torch.tensor([tok.bos_token_id] + tok.encode(s, add_special_tokens=False))
                for s in choices]
        # Right padding never affects earlier positions in causal attention.
        ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-100)
        inputs = ids[:, :-1].masked_fill(ids[:, :-1] == -100, tok.eos_token_id)
        logits = self.model(inputs, use_cache=False).logits
        targets = ids[:, 1:]
        losses = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        return (losses.sum(1) / targets.ne(-100).sum(1)).tolist()

    def __call__(self, text):
        choices = candidates(text)
        if len(choices) == 1:
            return text
        scores = self.scores(choices)
        best = min(range(len(scores)), key=scores.__getitem__)
        return choices[best] if scores[0] - scores[best] > 0.02 else text


# A narrow baseline for cases where changing a verb or emphasis is too risky.
# Even these words can be intentionally repeated, e.g. in quoted speech.
FUNCTION_WORDS = frozenset(
    "a an the my your her his our their its and or but for from with to at in on "
    "of by into was were are has have will would could should then".split()
)


def conservative_edit(text):
    """Collapse adjacent pairs only for an explicit set of function words."""
    def replace(match):
        word = match.group(1)
        return word if word.casefold() in FUNCTION_WORDS else match.group(0)

    return REPEAT.sub(replace, text)
