"""ML application: the ``training`` and ``inference`` pipelines, built from the
same nodes and bound together with ``pipeline_ml_factory`` in
``pipeline_registry.py``."""

from .pipeline import create_pipeline  # NOQA
