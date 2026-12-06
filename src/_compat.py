"""Keep the original module paths and Python command entry points available."""

import importlib
import sys


def forward_module(original: str, target: str) -> None:
    module = importlib.import_module(target)
    if original == "__main__":
        main = getattr(module, "main", None)
        if main is not None:
            main()
    else:
        # Alias the module itself so legacy imports share the implementation's state.
        sys.modules[original] = module
