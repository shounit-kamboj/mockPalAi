"""Reuse MockPal's retrieval exactly as the app runs it.

`_load` and `_retrieve` are nested inside `rag_interview` in main.py, so they can't be imported.
This module reads main.py, pulls out those two nested functions with `ast`, and compiles them against
main's own globals (embed_text, QdrantStorage, TOP_K_PER_SEARCH, FINAL_QUESTIONS, ...). No copy of the
logic lives here, so if main.py changes, the eval changes with it.
"""
import ast
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import main  # noqa: E402  (imports data_loader, vector_db, custom_types exactly as the app does)


def _nested_functions(outer_name: str, names: set[str]) -> dict:
    source = (REPO_ROOT / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    outer = next(
        n for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == outer_name
    )
    found = {}
    for node in outer.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            namespace = {}
            module = ast.Module(body=[node], type_ignores=[])
            exec(compile(module, str(REPO_ROOT / "main.py"), "exec"), main.__dict__, namespace)
            found[node.name] = namespace[node.name]
    missing = names - found.keys()
    if missing:
        raise RuntimeError(f"Couldn't find {missing} inside {outer_name} in main.py")
    return found


_fns = _nested_functions("rag_interview", {"_load", "_retrieve"})
_app_load = _fns["_load"]
_app_retrieve = _fns["_retrieve"]

TOP_K_PER_SEARCH = main.TOP_K_PER_SEARCH
FINAL_QUESTIONS = main.FINAL_QUESTIONS
QUESTIONS_COLLECTION = main.QUESTIONS_COLLECTION


def retrieve_for_pair(resume_pdf: Path, jd_text: str):
    """Same inputs as the app: a resume PDF path and the JD text, stripped like streamlit_app.py does.

    Returns the app's full ranked list (FINAL_QUESTIONS long) of RetrievedQuestion models.
    """
    fake_ctx = SimpleNamespace(event=SimpleNamespace(data={"resume_path": str(resume_pdf.resolve())}))
    resume = _app_load(fake_ctx)
    found = _app_retrieve(resume.chunks, jd_text.strip())
    return resume, found.questions
