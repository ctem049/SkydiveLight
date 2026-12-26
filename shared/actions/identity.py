"""One ordered operation per device invocation, independent of tool or wire fragment."""
import re


def action_label(number: int) -> str:
    if type(number) is not int or not 1 <= number < 10 ** 19:
        raise ValueError("invalid action number")
    return f"op/{number}"


def action_number(label: str) -> int:
    if type(label) is not str or not re.fullmatch(r"op/[1-9][0-9]{0,18}", label):
        raise ValueError("invalid action number")
    return int(label[3:])
