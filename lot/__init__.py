"""Landscape of Thoughts package with lightweight callable entry points."""

from __future__ import annotations

from typing import Any

__version__ = "0.1.0"


def sample(*args: Any, **kwargs: Any) -> Any:
    from .sample import sample as _sample

    return _sample(*args, **kwargs)


def calculate(*args: Any, **kwargs: Any) -> Any:
    from .calculate import calculate as _calculate

    return _calculate(*args, **kwargs)


def plot(*args: Any, **kwargs: Any) -> Any:
    from .visualization import plot as _plot

    return _plot(*args, **kwargs)


def causal_calculate(*args: Any, **kwargs: Any) -> Any:
    from .causal_calculate import causal_calculate as _causal_calculate

    return _causal_calculate(*args, **kwargs)


def causal_plot(*args: Any, **kwargs: Any) -> Any:
    from .causal_visualization import causal_plot as _causal_plot

    return _causal_plot(*args, **kwargs)


def causal_repair(*args: Any, **kwargs: Any) -> Any:
    from .causal_repair import causal_repair as _causal_repair

    return _causal_repair(*args, **kwargs)


def causal_evaluate(*args: Any, **kwargs: Any) -> Any:
    from .causal_evaluate import causal_evaluate as _causal_evaluate

    return _causal_evaluate(*args, **kwargs)


__all__ = [
    "sample",
    "calculate",
    "plot",
    "causal_calculate",
    "causal_plot",
    "causal_repair",
    "causal_evaluate",
]
