"""Telling a Hugging Face model id from a path before a model is loaded."""

from __future__ import annotations

import os


def check_model_id(model: str, *, companions: tuple[str, ...] = ()) -> None:
    """Refuse a model id that a directory in the working directory would answer.

    ``sentence-transformers`` loads ``all-MiniLM-L6-v2`` from ``./all-MiniLM-L6-v2``
    when that exists, and imports the Python file such a directory names even
    with ``trust_remote_code=False``. Running dotfetch inside a cloned
    repository or an unpacked archive was then enough to run its code.

    A path is still accepted when it is written as one: absolute, or starting
    with ``./`` or ``../``.

    Args:
        model: The model id or path that is about to be loaded.
        companions: Other repositories the model's code is loaded from.

    Raises:
        ValueError: If a relative id names something in the working directory.
    """
    if os.path.isabs(model) or model.startswith(("./", "../", ".\\", "..\\")):
        return
    names = [model, *companions]
    if "/" not in model:
        # The organisation sentence-transformers assumes for a bare name.
        names.append(f"sentence-transformers/{model}")
    for name in names:
        if os.path.exists(name):
            raise ValueError(
                f"Model id {model!r} would be loaded from {name!r} in the working directory "
                f"({os.getcwd()}), not from Hugging Face, and loading it runs any code that "
                "directory contains. To use a local model, pass its absolute path or start "
                "the path with './'; otherwise run from another directory."
            )
