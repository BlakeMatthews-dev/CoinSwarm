"""Check if a file is locked by another parallel-todo agent.
Exit 0 = OK to edit, Exit 1 = BLOCKED (file locked by another agent).

Usage: python check-file-lock.py <file_path>
"""

import sys
from pathlib import Path

STATE_FILE = Path(__file__).parent.parent / "parallel-todo-state.md"
TASK_ID_ENV = "PARALLEL_TODO_TASK_ID"


def main():
    if len(sys.argv) < 2:
        sys.exit(0)

    target_file = Path(sys.argv[1]).resolve()
    my_task_id = sys.environ.get(TASK_ID_ENV, "")

    if not STATE_FILE.exists():
        sys.exit(0)

    with STATE_FILE.open(encoding="utf-8") as f:
        content = f.read()

    # Parse Running Agents table
    # Format: | Task | Task ID | Agent ID | Output File | Locked Files | Started |
    in_table = False
    header_seen = False
    for line in content.split("\n"):
        if "| Task |" in line and "Task ID" in line:
            in_table = True
            header_seen = False
            continue
        if in_table and line.startswith("|---"):
            header_seen = True
            continue
        if in_table and header_seen and line.startswith("|"):
            parts = [p.strip() for p in line.split("|")]
            # parts[0] is empty (before first |), parts[1]=Task, parts[2]=Task ID, etc.
            if len(parts) >= 7:
                task_id = parts[2]
                locked_files_str = parts[5]

                # Skip our own locks
                if my_task_id and task_id == my_task_id:
                    continue

                # Check if target file matches any locked pattern
                locked_files = [f.strip() for f in locked_files_str.split(",")]
                for locked in locked_files:
                    if not locked:
                        continue
                    locked_path = Path(locked).resolve()
                    target_str = str(target_file)
                    locked_str = str(locked_path)
                    if target_file == locked_path or target_str.startswith(locked_str + str(Path("/").anchor)):
                        print(f"BLOCKED: {sys.argv[1]} is locked by task {task_id}")
                        print(f"  Lock: {locked}")
                        sys.exit(1)
        elif in_table and header_seen and not line.startswith("|"):
            in_table = False

    sys.exit(0)


if __name__ == "__main__":
    main()
