"""Guards for the downloaded Prompt Squirrel files that are pickles.

tf_idf_files_420.joblib (joblib) and e621FastTextModel010Replacement_small.bin
(gensim's SaveLoad) come from a third-party Space, and unpickling runs whatever
callables the file names. Both loaders are patched here to resolve only the
classes in ALLOWED_GLOBALS; anything else raises before it is imported. The
list is what the two files actually reference, measured with
`python -m rodent.assets discover` in a container without network
(README.md, "Security").
"""
from __future__ import annotations

import pickle
import sys
from typing import Callable, Optional, Set, Tuple

# Measured 2026-12-13 on the Space's files (sklearn 1.10 warns that the SVD
# was pickled by 1.4.1; TruncatedSVD.transform is a matrix product either way).
ALLOWED_GLOBALS: Set[Tuple[str, str]] = {
    ("compress_fasttext.compress", "CompressedFastTextKeyedVectors"),
    ("compress_fasttext.navec_like", "PQ"),
    ("compress_fasttext.prune", "RowSparseMatrix"),
    ("joblib.numpy_pickle", "NumpyArrayWrapper"),
    ("numpy", "dtype"),
    ("numpy", "float32"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    # The same function under NumPy 2's module name, as the retrieval tables
    # rebuilt by training/build_retrieval.py reference it (measured with discover).
    ("numpy._core.multiarray", "_reconstruct"),
    ("sklearn.decomposition._truncated_svd", "TruncatedSVD"),
}

_recorder: Optional[Set[Tuple[str, str]]] = None


class UnsafePickle(pickle.UnpicklingError):
    pass


def _check(module: str, name: str) -> None:
    if _recorder is not None:
        _recorder.add((module, name))
        return
    if (module, name) not in ALLOWED_GLOBALS:
        raise UnsafePickle(f"pickle references {module}.{name}, which is not on the allowlist")


def install_pickle_guards() -> None:
    import gensim.utils
    import joblib.numpy_pickle as jnp

    base_find: Callable = jnp.NumpyUnpickler.find_class

    def guarded_find(self, module, name):
        _check(module, name)
        return base_find(self, module, name)

    jnp.NumpyUnpickler.find_class = guarded_find

    class GuardedUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            _check(module, name)
            return super().find_class(module, name)

    def guarded_unpickle(fname):
        with gensim.utils.open(fname, "rb") as f:
            return GuardedUnpickler(f, encoding="latin1").load()

    gensim.utils.unpickle = guarded_unpickle


def verify_assets() -> None:
    """Install the guards, then load both pickles once so a bad file fails at startup."""
    install_pickle_guards()
    from psq_rag.retrieval.state import get_fasttext_model, get_tfidf_components

    get_tfidf_components()
    get_fasttext_model()


def _discover() -> int:
    """Record every global the two files reference, without allowing any import
    outside numpy / scipy / sklearn / gensim / compress_fasttext / joblib /
    builtins / collections (anything else aborts the run)."""
    global _recorder
    _recorder = set()
    safe_roots = ("numpy", "scipy", "sklearn", "gensim", "compress_fasttext", "joblib", "builtins",
                  "collections", "copyreg", "_codecs")
    import gensim.utils
    import joblib.numpy_pickle as jnp

    install_pickle_guards()
    for cls in (jnp.NumpyUnpickler,):
        inner = cls.find_class

        def wrapped(self, module, name, _inner=inner):
            if not module.split(".")[0] in safe_roots:
                raise UnsafePickle(f"discovery stopped: {module}.{name}")
            return _inner(self, module, name)

        cls.find_class = wrapped
    original_unpickle = gensim.utils.unpickle

    def checked_unpickle(fname):
        class Probe(pickle.Unpickler):
            def find_class(self, module, name):
                if module.split(".")[0] not in safe_roots:
                    raise UnsafePickle(f"discovery stopped: {module}.{name}")
                _recorder.add((module, name))
                return super().find_class(module, name)

        with gensim.utils.open(fname, "rb") as f:
            return Probe(f, encoding="latin1").load()

    gensim.utils.unpickle = checked_unpickle
    from psq_rag.retrieval.state import get_fasttext_model, get_tfidf_components

    get_tfidf_components()
    get_fasttext_model()
    gensim.utils.unpickle = original_unpickle
    for module, name in sorted(_recorder):
        print(f'    ("{module}", "{name}"),')
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["discover"]:
        raise SystemExit(_discover())
    raise SystemExit("usage: python -m rodent.assets discover")
