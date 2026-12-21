"""Open the photo organizer window. Optional argument: the photo folder."""

import os
import sys

# Under pythonw.exe there is no console: stdout/stderr are None, and any print or
# progress bar (the model download uses one) would crash. Send them to a log file.
if sys.stdout is None or sys.stderr is None:
    log = open(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "organizer.log"), "a", encoding="utf-8", buffering=1
    )
    sys.stdout = sys.stdout or log
    sys.stderr = sys.stderr or log

from organizer.gui import main  # noqa: E402

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
