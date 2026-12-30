"""M3 Task 2: conftest's autouse fixture puts TMP, TEMP and tempfile.tempdir back after every test (M2 minor 85), so
that a test whose code sets them for an Isaac run (isaac_app.run_session) leaves them as they were. The two tests run
in this order: the first changes the settings without monkeypatch, and the second finds them as they were before."""
import os
import tempfile

import pytest

CHANGED = "changed-by-test_conftest"
BEFORE: dict = {}


def test_a_test_changes_the_temp_settings():
    BEFORE.update(TMP=os.environ.get("TMP"), TEMP=os.environ.get("TEMP"), tempdir=tempfile.tempdir)
    os.environ["TMP"] = os.environ["TEMP"] = CHANGED
    tempfile.tempdir = CHANGED
    assert tempfile.tempdir == CHANGED


def test_the_next_test_finds_them_as_they_were():
    if not BEFORE:
        pytest.skip("runs after test_a_test_changes_the_temp_settings")
    assert (os.environ.get("TMP"), os.environ.get("TEMP"), tempfile.tempdir) == (
        BEFORE["TMP"], BEFORE["TEMP"], BEFORE["tempdir"])
