"""Include referenced benchmark evidence in the documentation site."""

import re
from pathlib import Path
from urllib.parse import unquote

from mkdocs.exceptions import PluginError
from mkdocs.structure.files import File, Files


EVIDENCE_LINK = re.compile(r"(?<=\]\()\.\./(benchmarks/[^)]+)(?=\))")


def on_files(files: Files, config: dict) -> Files:
    """Copy only linked artifacts and reject missing evidence during builds."""
    repo = Path(config["docs_dir"]).parent
    evidence = set()
    for source in files.documentation_pages():
        for match in EVIDENCE_LINK.finditer(Path(source.abs_src_path).read_text()):
            relative = unquote(match[1])
            path = (repo / relative).resolve()
            if not path.is_relative_to(repo / "benchmarks") or not path.is_file():
                raise PluginError(f"Missing benchmark evidence: {relative}")
            evidence.add(relative)
    for relative in sorted(evidence):
        files.append(
            File(
                relative,
                src_dir=str(repo),
                dest_dir=config["site_dir"],
                use_directory_urls=config["use_directory_urls"],
            )
        )
    return files


def on_page_markdown(markdown: str, **kwargs: object) -> str:
    """Keep repository-relative source links usable in the generated site."""
    return EVIDENCE_LINK.sub(r"\1", markdown)
