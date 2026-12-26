"""Closed v1 wire types. Media bytes normally travel on separate RTP tracks."""
from base64 import b64decode, b64encode
from dataclasses import fields, is_dataclass
from functools import cache
import json
from types import UnionType
from typing import Literal, get_args, get_origin, get_type_hints

from . import events
from .protocol.desktop import DesktopCatalog, DesktopOffer

_TYPES = {cls.__name__: cls for cls in (*vars(events).values(), DesktopOffer, DesktopCatalog)
          if isinstance(cls, type) and is_dataclass(cls)}
_LIMIT = 2 ** 20


def _pack(obj):
    if type(obj) is bytes:
        return b64encode(obj).decode("ascii")
    if is_dataclass(obj):
        return {f.name: getattr(obj, f.name) for f in fields(obj)
                if not f.metadata.get("omit_default") or getattr(obj, f.name) != f.default}
    raise TypeError("unrecognized wire payload")


def encode(value) -> bytes:
    name = type(value).__name__
    if _TYPES.get(name) is not type(value):
        raise ValueError("unsupported event")
    packet = json.dumps([1, name, value], default=_pack, ensure_ascii=False,
                        allow_nan=False, separators=(",", ":")).encode()
    if len(packet) > _LIMIT:
        raise ValueError("control packet too large")
    return packet


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result


@cache
def _schema(cls):
    return get_type_hints(cls), frozenset(f.name for f in fields(cls) if f.metadata.get("omit_default"))


def _read(kind, value):
    # JSON has a single number type. Permit exact integer spellings for rates,
    # never coerce booleans, identities, coordinates or permission fields.
    if kind is float and type(value) is int and abs(value) <= 2**53:
        return float(value)
    origin = get_origin(kind)
    args = get_args(kind)
    if origin is UnionType:
        if value is None and type(None) in args:
            return None
        return _read(args[0], value)
    if origin is Literal:
        if type(value) is str and value in args:
            return value
    elif origin is tuple and type(value) is list:
        if args[-1] is Ellipsis and len(value) <= 64:
            return tuple(_read(args[0], v) for v in value)
        if len(value) == len(args):
            return tuple(_read(t, v) for t, v in zip(args, value))
    elif is_dataclass(kind) and type(value) is dict:
        schema, optional = _schema(kind)
        if value.keys() == schema.keys() or (optional and value.keys() | optional == schema.keys()):
            return kind(**{k: _read(schema[k], v) for k, v in value.items()})
    elif kind is bytes and type(value) is str:
        return b64decode(value, validate=True)
    elif type(value) is kind:
        if kind is int and not -(1 << 63) <= value < 1 << 63:
            raise ValueError("wire integer outside int64")
        if kind is str:
            value.encode("utf-8")
        return value
    raise ValueError("invalid event field")


def decode(data: bytes):
    if not isinstance(data, bytes) or len(data) > _LIMIT:
        raise ValueError("invalid wire packet")
    try:
        body = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
        if (type(body) is not list or len(body) != 3 or type(body[0]) is not int
                or body[0] != 1 or type(body[1]) is not str or body[1] not in _TYPES):
            raise ValueError("unknown protocol or event")
        return _read(_TYPES[body[1]], body[2])
    except (RecursionError, TypeError) as exc:
        raise ValueError("malformed wire packet") from exc
