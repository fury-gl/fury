import os
import warnings

import pytest

from fury.ui import UIContext
from fury.ui.context import UIContextState

warnings.simplefilter(action="default", category=FutureWarning)


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session, exitstatus):
    have_werrors = os.getenv("FURY_WERRORS", False)
    if have_werrors:
        # Check if there were any warnings during the test session
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter.stats.get("warnings", None):
            session.exitstatus = 2


@pytest.hookimpl
def pytest_terminal_summary(terminalreporter, exitstatus, config):
    have_werrors = os.getenv("FURY_WERRORS", False)
    have_warnings = terminalreporter.stats.get("warnings", None)
    if have_warnings and have_werrors:
        terminalreporter.ensure_newline()
        terminalreporter.section("Werrors", sep="=", red=True, bold=True)
        terminalreporter.line(
            "Warnings as errors: Activated. \n"
            f"{len(have_warnings)} warnings were raised and "
            "treated as errors. \n"
        )


@pytest.fixture
def ui_context():
    """
    Run a test on a fresh UI state and leave a fresh one behind.

    Yields
    ------
    UIContextClass
        The UI context exposing the state of the last active manager.
    """
    UIContext.activate(UIContextState())
    yield UIContext
    UIContext.activate(UIContextState())
