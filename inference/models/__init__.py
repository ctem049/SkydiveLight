"""Selection happens once, before serving requests."""

from .base import Model, Template
from .deepseek import config as deepseek
from .deepseek.parser import SYNTAX as dsml
from .deepseek.template import DeepSeekTemplate
from .qwen4 import config as qwen4
from .qwen4.parser import SYNTAX as xml
from .qwen4.template import QwenTemplate

SYNTAX = {Model.QWEN: xml, Model.DEEPSEEK: dsml}
CONFIGS = {Model.QWEN: qwen4, Model.DEEPSEEK: deepseek}
_TEMPLATES = {Model.QWEN: QwenTemplate, Model.DEEPSEEK: DeepSeekTemplate}


def template_for(model: Model, tokenizer, *, reasoning_effort=None) -> Template:
    if not isinstance(model, Model):
        raise TypeError("select a supported model explicitly")
    return _TEMPLATES[model](tokenizer, reasoning_effort=reasoning_effort)
