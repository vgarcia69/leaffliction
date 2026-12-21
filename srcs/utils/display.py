"""Terminal output shared by the programs: colors, messages, progress."""

import argparse
import sys
import shutil
from typing import NoReturn, TextIO

COLOR = {
    "GREEN": "\033[32m",
    "RED": "\033[31m",
    "YELLOW": "\033[33m",
    "BOLD": "\033[1m",
    "DIM": "\033[2m",
    "RESET": "\033[0m"
}

BAR_WIDTH = 30


def color(text: str, *codes: str, stream: TextIO = sys.stdout) -> str:
    """Wrap text in color codes, only if stream is a terminal."""

    if not stream.isatty():
        return text
    return f"{''.join(codes)}{text}{COLOR["RESET"]}"


def print_error(msg: str) -> None:
    """Print 'Error: msg' on stderr, with 'Error:' in bold red."""

    print(color("Error:", COLOR["RED"], COLOR["BOLD"], stream=sys.stderr),
          msg, file=sys.stderr)


def print_success(msg: str) -> None:
    """Print 'Success: msg' on stdout, with 'Success:' in bold green."""

    print(color("Success:", COLOR["GREEN"], COLOR["BOLD"]), msg)


def print_warning(msg: str) -> None:
    """Print 'Warning: msg', with 'Warning:' in bold yellow."""

    print(color("Warning:", COLOR["YELLOW"], COLOR["BOLD"]), msg,
          file=sys.stderr)


class ArgumentParser(argparse.ArgumentParser):
    """argparse parser that reports errors with print_error."""

    def error(self, message: str) -> NoReturn:
        """Print the usage and a red 'Error:' message, then exit."""
        self.print_usage(sys.stderr)
        print_error(message)
        sys.exit(2)


def print_progress(i: int, total: int, label: str) -> None:
    """Draw a progress bar for step i of total, followed by label.

    Each call redraws the same line, so print() is needed after the last
    one. label is cut on the left if the line is wider than the terminal.
    Nothing is printed if stdout is not a terminal.
    """

    if sys.stdout.isatty():
        filled = round(BAR_WIDTH * i / total)
        bar = "█" * filled + "░" * (BAR_WIDTH - filled)
        share = 100 * i / total
        counter = f"{i}/{total}"
        room = (shutil.get_terminal_size().columns - 1
                - len(f"Transforming {bar} {share:5.1f} % {counter} "))
        if len(label) > room:
            label = "…" + label[-(room - 1):] if room > 1 else ""
        print(f"\r\033[KTransforming {color(bar, COLOR['GREEN'])} "
              f"{share:5.1f} % "
              f"{color(counter, COLOR['DIM'])} "
              f"{label}",
              end="", flush=True)
