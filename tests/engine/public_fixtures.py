"""Synthetic wire fixtures. Public results are declared independently of the scanner."""

from inference.api import StreamPolicy
from inference.models import Model, SYNTAX
from inference.models.output import Reader


class Bytes:
    """One ID per byte, plus real control IDs. No external tokenizer."""

    vocab = {"<think>": 98, "</think>": 99, "<tool_call>": 97,
             "<|im_end|>": 95, "<｜Assistant｜>": 94}

    def get_vocab(self):
        return self.vocab

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        if text in self.vocab:
            return [self.vocab[text]]
        return [256 + b for b in text.encode()]

    def decode(self, ids, *, skip_special_tokens=False):
        assert not skip_special_tokens
        parts = {value: name.encode() for name, value in self.vocab.items()}
        data = b"".join(parts[i] if i < 256 else bytes([i - 256]) for i in ids)
        return data.decode(errors="replace")


def reader(model, *, streams=StreamPolicy()):
    return Reader(Bytes(), SYNTAX[model], 98, 99, 95, streams=streams)


def wire(model, name="say", field="text", value="hi"):
    if model == Model.QWEN:
        return (f"<tool_call><function={name}><parameter={field}>\n{value}",
                "\n</parameter></function></tool_call>")
    return (f'<｜DSML｜ calls><｜DSML｜ invoke name="{name}">'
            f'<｜DSML｜ parameter name="{field}" string="true">{value}',
            "</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>")


def tokens(text):
    parts = text.split("<tool_call>")
    result = Bytes().encode(parts[0])
    for part in parts[1:]:
        result.extend([97, *Bytes().encode(part)])
    return result
