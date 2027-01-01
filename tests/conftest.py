"""
Tests read a frozen copy of the pipeline's outputs, never data/ and models/.

The nightly job runs the tests *before* it refreshes those files. A test that
reads them can therefore fail on yesterday's data and block the very run that
would replace it, every night from then on. That is what happened when the
forecast first crossed New Year.

The snapshot (tests/fixtures/snapshot) deliberately spans 30 Dec to 1 Jan.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import chat_facts  # noqa: E402

SNAPSHOT = os.path.join(os.path.dirname(__file__), "fixtures", "snapshot")


@pytest.fixture(autouse=True)
def frozen_artefacts(monkeypatch):
    monkeypatch.setattr(chat_facts, "DATA", os.path.join(SNAPSHOT, "data"))
    monkeypatch.setattr(chat_facts, "MODELS", os.path.join(SNAPSHOT, "models"))
