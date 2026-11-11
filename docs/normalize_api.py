"""Convert legacy RST display math in generated API pages to Quarto math."""

from __future__ import annotations

import argparse
import re
import textwrap
from pathlib import Path


def normalize_math(markdown: str) -> str:
    """Convert standalone RST math directives outside fenced code blocks.

    Parameters
    ----------
    markdown : str
        Generated Markdown containing optional ``.. math::`` directives.

    Returns
    -------
    str
        Markdown with each supported directive rendered as dollar math.

    Raises
    ------
    ValueError
        A directive has no indented expression or uses directive options.
        Those forms need an explicit conversion rather than silent loss.
    """
    lines = markdown.splitlines(keepends=True)
    output: list[str] = []
    fence: str | None = None
    index = 0
    while index < len(lines):
        line = lines[index]
        marker = re.match(r"^[ \t]*(`{3,}|~{3,})(.*)$", line)
        if marker:
            token, suffix = marker.groups()
            if fence is None:
                fence = token
            elif (
                token[0] == fence[0] and len(token) >= len(fence) and not suffix.strip()
            ):
                fence = None
        directive = re.match(r"^([ \t]*)\.\. math::\s*$", line)
        if fence is not None or directive is None:
            output.append(line)
            index += 1
            continue

        indent = directive.group(1)
        index += 1
        expression: list[str] = []
        while index < len(lines):
            candidate = lines[index]
            width = len(candidate) - len(candidate.lstrip(" \t"))
            if candidate.strip() and width <= len(indent):
                break
            expression.append(candidate)
            index += 1
        body = textwrap.dedent("".join(expression)).strip()
        if not body or re.match(r":[\w-]+:", body):
            raise ValueError("RST math needs a nonempty expression without options.")
        output.append(f"{indent}$$\n")
        output.extend(f"{indent}{row}\n" for row in body.splitlines())
        output.append(f"{indent}$$\n\n")
    return "".join(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("api_dir", type=Path, help="Generated quartodoc API directory.")
    args = parser.parse_args()
    for page in sorted(args.api_dir.glob("*.qmd")):
        original = page.read_text(encoding="utf-8")
        normalized = normalize_math(original)
        if normalized != original:
            page.write_text(normalized, encoding="utf-8")
