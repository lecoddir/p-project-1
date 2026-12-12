"""Python file-access guard for ingestion and guarded children of the 5AB execution copy."""
import os
from pathlib import Path
import sys


def install(backend):
    inference=backend.parent
    run=inference.parent
    control=run.parent.parent
    product=control.parent/"context-map"
    allowed_product=(product/"backend"/"models", product/"backend"/".venv")
    forbidden_names={"gold","reviews","posthoc",".git"}
    def guard(event,args):
        if event!="open" or isinstance(args[0],int):
            return
        path=Path(os.path.abspath(os.fsdecode(args[0])))
        if not path.is_relative_to(control.parent):
            return
        actual=path.resolve()
        if (actual.is_relative_to(product) and not any(actual.is_relative_to(p) for p in allowed_product)
            or actual.is_relative_to(control) and not actual.is_relative_to(run)
            or forbidden_names.intersection(p.lower() for p in actual.parts)
            or actual.name.lower() in (".env","04ab_return.zip","05ab_return.zip")):
            raise PermissionError("inference_file_boundary")
    sys.addaudithook(guard)
