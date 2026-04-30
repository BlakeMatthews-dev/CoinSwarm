"""
Policy tests for the promotion gate (PROMO-3).

These tests are *structural* — they parse source files to enforce the rule:
  "Only promote_agents_via_gate.py may call start_paper_trading or
   start_live_trading directly from the scripts/ directory."

A violation here means someone added a script that bypasses the validation
gate introduced in PROMO-2. These tests run as part of the Soundness suite
and block CI the same way an economic invariant violation would.
"""

import ast
from pathlib import Path

import pytest

# Path to the top-level scripts/ directory (scripts/promote_agents_via_gate.py lives here).
# File is at: repo/src/Fast_Swarm/Tests/Soundness/Policy/test_*.py
# parents[5] == repo/
_SCRIPTS_DIR = Path(__file__).parents[5] / "scripts"

# Approved files that are explicitly permitted to call the promotion functions.
_APPROVED_FILES: frozenset[str] = frozenset(
    {
        "promote_agents_via_gate.py",
    }
)

# Function names whose direct call from scripts/ is prohibited (except in approved files).
_FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "start_paper_trading",
        "start_live_trading",
    }
)


def _calls_in_file(path: Path) -> list[str]:
    """Return list of forbidden function names called in *path*."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return []

    found: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        # Direct call: start_paper_trading(...)
        if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
            found.append(node.func.id)
        # Attribute call: service.start_paper_trading(...)
        elif isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_CALLS:
            found.append(node.func.attr)
    return found


def _unapproved_violators() -> list[tuple[str, list[str]]]:
    """Collect (filename, [call_names]) for all violating files."""
    violations: list[tuple[str, list[str]]] = []
    if not _SCRIPTS_DIR.exists():
        return violations
    for py_file in sorted(_SCRIPTS_DIR.glob("*.py")):
        if py_file.name in _APPROVED_FILES:
            continue
        calls = _calls_in_file(py_file)
        if calls:
            violations.append((py_file.name, calls))
    return violations


class TestPromotionPolicy:
    """Enforce the bulk-promotion script policy at CI time."""

    def test_scripts_dir_exists(self) -> None:
        """scripts/ directory must exist so the policy check is not silently vacuous."""
        assert _SCRIPTS_DIR.exists(), (
            f"Expected scripts/ dir at {_SCRIPTS_DIR} — if it moved, update _SCRIPTS_DIR"
        )

    def test_approved_file_exists(self) -> None:
        """The approved entrypoint must be present."""
        gate = _SCRIPTS_DIR / "promote_agents_via_gate.py"
        assert gate.exists(), (
            "promote_agents_via_gate.py is missing from scripts/. "
            "Do not delete the approved promotion entrypoint."
        )

    def test_approved_file_requires_confirm_flag(self) -> None:
        """promote_agents_via_gate.py must contain the --confirm-real-money argument."""
        gate = _SCRIPTS_DIR / "promote_agents_via_gate.py"
        source = gate.read_text(encoding="utf-8")
        assert "--confirm-real-money" in source, (
            "promote_agents_via_gate.py must require the --confirm-real-money flag."
        )

    def test_approved_file_passes_no_bypass(self) -> None:
        """The approved script must not call start_paper_trading with bypass_crucible_check=True."""
        gate = _SCRIPTS_DIR / "promote_agents_via_gate.py"
        tree = ast.parse(gate.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
            )
            if func_name != "start_paper_trading":
                continue
            for kw in node.keywords:
                if kw.arg == "bypass_crucible_check" and isinstance(kw.value, ast.Constant):
                    assert kw.value.value is not True, (
                        "promote_agents_via_gate.py calls start_paper_trading with "
                        "bypass_crucible_check=True, which defeats the PROMO-2 gate."
                    )

    @pytest.mark.parametrize("filename,calls", _unapproved_violators() or [("__none__", [])])
    def test_no_unapproved_scripts_call_promotion_functions(
        self, filename: str, calls: list[str]
    ) -> None:
        """No file in scripts/ (other than approve-listed files) may call promotion functions."""
        if filename == "__none__":
            return  # No violations — parametrize needs at least one item
        assert not calls, (
            f"scripts/{filename} calls {calls!r} directly. "
            "Route bulk promotions through scripts/promote_agents_via_gate.py instead, "
            "or add the file to _APPROVED_FILES in test_promotion_policy.py with a comment "
            "explaining why it is safe."
        )

    def test_old_script_removed(self) -> None:
        """start_50_agents_on_paper_trading.py must not exist (replaced by the gate script)."""
        old = _SCRIPTS_DIR / "start_50_agents_on_paper_trading.py"
        assert not old.exists(), (
            "scripts/start_50_agents_on_paper_trading.py still exists. "
            "It bypasses the promotion gate — delete it."
        )
