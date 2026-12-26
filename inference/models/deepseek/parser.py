"""V4.1 permits several complete invocations in a single DSML block."""

import re

from ..syntax import Syntax

SYNTAX = Syntax(
    opens=("<｜DSML｜ calls>", "<｜DSML｜ tool_calls>"), close="</｜DSML｜ calls>",
    call=re.compile(r'\s*<｜DSML｜ invoke name="([\w.-]+)">'),
    parameter=re.compile(r'\s*<｜DSML｜ parameter name="([\w.-]+)"(?: string="(?P<kind>true|false)")?\s*>'),
    end_parameter="</｜DSML｜ parameter>", end_call="</｜DSML｜ invoke>", control_open=False,
)
