"""The methods the benchmark runs by name: the point encoders. Others plug in as a `Pooling`
(`us_polybench.pooling`) named `module:Class`, imported from the working directory or the path, or
as stored features (`us-polybench probe ... --features DIR`)."""

from __future__ import annotations

import importlib
import inspect
import os
import sys

from us_polybench.pooling import Pooling, Stored


def point_method(name: str):
    def make(**options) -> Pooling:
        from us_polybench.methods.points import method

        return method(name)

    return make


POINT_METHODS = ("satclip", "tte", "mind", "mind-cp", "geoclip", "climplicit")
METHODS = {name: point_method(name) for name in POINT_METHODS}


def plugged(spec: str, **options) -> Pooling:
    """The `Pooling` class `module:Class`, made with `options`. `device` goes only to a class whose
    constructor takes it (or `**kwargs`): a plug-in may ignore the device. `path` (`--weights`)
    always goes, so a plug-in that takes no weights fails loudly when given some."""
    module, _, name = spec.partition(":")
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())  # a module beside the command, as `python -m` finds it
    cls = getattr(importlib.import_module(module), name)
    if "device" in options and not takes(cls, "device"):
        options = {k: v for k, v in options.items() if k != "device"}
    return cls(**options)


def takes(cls, option: str) -> bool:
    """Whether `cls(...)` accepts the keyword `option`."""
    parameters = inspect.signature(cls).parameters.values()
    return any(p.name == option or p.kind is p.VAR_KEYWORD for p in parameters)


def load(name: str, features=None, probe: str = "ridge", **options) -> Pooling:
    """The method `name`: stored features from the folder `features`, a registered method, or a
    `module:Class`."""
    if features is not None:
        return Stored(features, probe)
    if ":" in name:
        return plugged(name, **options)
    if name not in METHODS:
        raise KeyError(f"unknown method {name!r}: one of {sorted(METHODS)}, a module:Class, "
                       "or pass --features")  # fmt: skip
    return METHODS[name](**options)
