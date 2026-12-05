import logging
from types import SimpleNamespace

import pytest

from baselines.vla_cache import run_libero_subset_eval as runner
from georeuse.experiments.contained_import_logging import (
    contained_robosuite_logging,
    validate_loaded_robosuite_logger,
)


def test_legacy_log_redirect_and_constructor_restoration(tmp_path):
    original = logging.FileHandler.__init__
    with contained_robosuite_logging(tmp_path) as redirected:
        handler = logging.FileHandler("/tmp/robosuite.log")
        try:
            handler.emit(logging.LogRecord("test", logging.INFO, "test.py", 1, "safe", (), None))
            assert handler.baseFilename == str(tmp_path / "robosuite-import.log")
        finally:
            handler.close()
        assert redirected == [str(tmp_path / "robosuite-import.log")]
    assert logging.FileHandler.__init__ is original
    assert "safe" in (tmp_path / "robosuite-import.log").read_text()


def test_external_other_path_refused_before_open_and_exception_restoration(tmp_path):
    original = logging.FileHandler.__init__
    outside = tmp_path.parent / "do-not-create-diagnostic-external.log"
    with pytest.raises(ValueError, match="External import-time"):
        with contained_robosuite_logging(tmp_path):
            logging.FileHandler(outside)
    assert not outside.exists()
    assert logging.FileHandler.__init__ is original


def test_loaded_logger_preflight_does_not_modify_existing_handler(tmp_path):
    logger = logging.getLogger("robosuite_logs")
    previous = logger.handlers[:]
    handler = logging.FileHandler(tmp_path / "owned-existing.log")
    logger.handlers = [handler]
    try:
        validate_loaded_robosuite_logger(tmp_path)
        with pytest.raises(ValueError, match="Previously loaded"):
            validate_loaded_robosuite_logger(tmp_path / "different-run")
        assert logger.handlers == [handler] and not handler.stream.closed
    finally:
        logger.handlers = previous
        handler.close()


def test_opt_in_import_guard_and_default_import_identity(tmp_path, monkeypatch):
    upstream = object()
    original = logging.FileHandler.__init__
    seen = []

    def load(name):
        seen.append(logging.FileHandler.__init__ is original)
        return upstream

    monkeypatch.setattr(runner, "import_module", load)
    args = SimpleNamespace(frame_coherence_trace=None, local_log_dir=tmp_path)
    assert runner._import_upstream(args) is upstream
    args.frame_coherence_trace = tmp_path / "frames.jsonl"
    assert runner._import_upstream(args) is upstream
    assert seen == [True, False]
    assert logging.FileHandler.__init__ is original
