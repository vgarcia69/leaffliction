"""Terminal colors shared by the programs."""

import argparse
import sys

COLOR = {
    "GREEN": "\033[32m",
    "RED": "\033[31m",
    "YELLOW": "\033[33m",
    "BOLD": "\033[1m",
    "DIM": "\033[2m",
    "RESET": "\033[0m"
}


def color(text: str, *codes: str, stream=sys.stdout) -> str:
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

    def error(self, message: str):
        """Print the usage and a red 'Error:' message, then exit."""
        self.print_usage(sys.stderr)
        print_error(message)
        sys.exit(2)
