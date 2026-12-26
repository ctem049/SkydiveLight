"""Qwen4 tool calls require a real opening control token."""

import re

from ..syntax import Syntax

SYNTAX = Syntax(
    opens=("<tool_call>",), close="</tool_call>",
    call=re.compile(r"\s*<function=([\w.-]+)>"),
    parameter=re.compile(r"\s*<parameter=([\w.-]+)>"),
    end_parameter="</parameter>", end_call="</function>", control_open=True,
)
