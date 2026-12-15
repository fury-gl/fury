#!/usr/bin/env python
"""
Move documentation GIFs of a built site to a fury-website release.

Each GIF is replaced by a first-frame JPG poster, every ``<img>`` that used it
gets a ``data-gif-src`` pointing at the release asset, and pages that reference
a GIF load ``/_static/gif-loader.js`` to swap the poster for the GIF on scroll.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import unquote

from PIL import Image
from packaging.version import Version

REPOSITORY = "fury-gl/fury-website"
LOADER = '<script defer src="/_static/gif-loader.js"></script>'
_IMG = re.compile(r"<img\b[^>]*>")
_ATTR = re.compile(r'\b(src|srcset)="([^"]*)"')
_GIF = re.compile(r"\.gif\b")
_LEFTOVER = re.compile(
    r"""(?:\b(?:src|srcset|href|poster|content|data-[\w-]+)=["']|url\(["']?)"""
    r"""([^"')]*\.gif\b[^"')]*)"""
)


def _replace_gifs(
    html_dir: Path, tag: str, staging: Path
) -> dict[str, tuple[Path, str]]:
    """
    Replace the GIFs of a built site by JPG posters and release URLs.

    Parameters
    ----------
    html_dir : Path
        Built HTML tree, modified in place.
    tag : str
        Release tag the GIFs will be uploaded to.
    staging : Path
        Existing directory that receives one file per release asset.

    Returns
    -------
    dict
        Asset name mapped to its staged path and SHA-256 hex digest.

    Raises
    ------
    ValueError
        If two different GIFs share an asset name or a poster already exists.
    OSError
        If a file cannot be read, written or moved.
    """
    groups: dict[str, list[Path]] = {}
    for gif in sorted(html_dir.rglob("*.gif")):
        groups.setdefault(hashlib.sha256(gif.read_bytes()).hexdigest(), []).append(gif)

    names: dict[str, str] = {}
    owners: dict[str, Path] = {}
    for digest, paths in groups.items():
        keeper = next((p for p in paths if not p.stem.endswith("_thumb")), paths[0])
        name = keeper.name
        if name in owners:
            raise ValueError(
                f"Different GIFs share the asset name {name}: {owners[name]}, {keeper}"
            )
        owners[name] = keeper
        names[digest] = name

    urls = {}
    for digest, paths in groups.items():
        for gif in paths:
            poster = gif.with_suffix(".jpg")
            if poster.exists():
                raise ValueError(f"Poster already exists: {poster}")
            with Image.open(gif) as image:
                image.convert("RGB").save(poster, "JPEG", quality=85)
            urls[gif.resolve()] = (
                f"https://github.com/{REPOSITORY}/releases/download/{tag}/"
                f"{names[digest]}"
            )

    assets = {}
    for digest, paths in groups.items():
        name = names[digest]
        keeper = owners[name]
        shutil.move(keeper, staging / name)
        assets[name] = (staging / name, digest)
        for path in paths:
            if path != keeper:
                path.unlink()

    for page in sorted(html_dir.rglob("*.html")):
        text = page.read_text(encoding="utf-8")

        def rewrite(match, page=page):
            tag_text = match.group(0)
            src = next(
                (m for m in _ATTR.finditer(tag_text) if m.group(1) == "src"), None
            )
            if src is None:
                return tag_text
            value = src.group(2)
            if "://" in value or value.startswith(("//", "data:")):
                return tag_text
            local = unquote(value.split("#")[0].split("?")[0])
            target = (page.parent / local).resolve()
            if target not in urls:
                return tag_text
            tag_text = _ATTR.sub(
                lambda m: f'{m.group(1)}="{_GIF.sub(".jpg", m.group(2))}"',
                tag_text,
            )
            return tag_text.replace("<img", f'<img data-gif-src="{urls[target]}"', 1)

        new_text = _IMG.sub(rewrite, text)
        if new_text != text:
            if LOADER not in new_text:
                new_text = new_text.replace("</head>", f"{LOADER}\n</head>", 1)
            page.write_text(new_text, encoding="utf-8", newline="")
        _check_leftovers(page, new_text)

    for sheet in sorted(html_dir.rglob("*.css")):
        _check_leftovers(sheet, sheet.read_text(encoding="utf-8"))
    return assets


def _check_leftovers(path: Path, text: str) -> None:
    """
    Reject local references to GIFs that were removed from the site.

    Parameters
    ----------
    path : Path
        File the text was read from.
    text : str
        Content of the file after rewriting.

    Raises
    ------
    ValueError
        If an attribute or CSS ``url()`` still points at a local ``.gif``.
    """
    for match in _LEFTOVER.finditer(text):
        value = match.group(1)
        if "://" not in value and not value.startswith("//"):
            raise ValueError(f"Unrewritten local GIF reference in {path}: {value}")


def _sync_release(assets: dict[str, tuple[Path, str]], tag: str, series: str) -> None:
    """
    Create the release if needed and make its assets match the staged GIFs.

    Parameters
    ----------
    assets : dict
        Asset name mapped to its staged path and SHA-256 hex digest.
    tag : str
        Release tag in the website repository.
    series : str
        Documentation series named in the release notes.

    Raises
    ------
    subprocess.CalledProcessError
        If a ``gh`` command fails.
    OSError
        If ``gh`` cannot be run.
    """
    probe = subprocess.run(
        ["gh", "release", "view", tag, "--repo", REPOSITORY, "--json", "assets"],
        capture_output=True,
        text=True,
    )
    if probe.returncode == 0:
        existing = {
            a["name"]: a.get("digest") for a in json.loads(probe.stdout)["assets"]
        }
    elif "release not found" in probe.stderr:
        subprocess.run(
            [
                "gh",
                "release",
                "create",
                tag,
                "--repo",
                REPOSITORY,
                "--target",
                "gh-pages",
                "--title",
                f"FURY docs GIFs: {tag}",
                "--notes",
                (
                    f"Animated GIFs for https://fury.gl/{series}/, loaded at runtime "
                    "by /_static/gif-loader.js. Do not delete."
                ),
            ],
            check=True,
            text=True,
        )
        existing = {}
    else:
        raise subprocess.CalledProcessError(
            probe.returncode, probe.args, probe.stdout, probe.stderr
        )

    changed = [
        str(path)
        for name, (path, digest) in sorted(assets.items())
        if existing.get(name) != f"sha256:{digest}"
    ]
    if changed:
        subprocess.run(
            ["gh", "release", "upload", tag, *changed, "--repo", REPOSITORY]
            + ["--clobber"],
            check=True,
            text=True,
        )
    stale = sorted(existing.keys() - assets.keys())
    for name in stale:
        subprocess.run(
            ["gh", "release", "delete-asset", tag, name, "--repo", REPOSITORY]
            + ["--yes"],
            check=True,
            text=True,
        )
    print(
        f"GIFs at https://github.com/{REPOSITORY}/releases/tag/{tag}: "
        f"{len(changed)} uploaded, {len(assets) - len(changed)} unchanged, "
        f"{len(stale)} deleted"
    )


def offload_gifs(html_dir, version) -> None:
    """
    Replace the GIFs of a built site by posters and upload them to a release.

    Parameters
    ----------
    html_dir : str or Path
        Built HTML tree, modified in place.
    version : str
        Build ID, ``dev`` or ``vX.Y.Z``; also the release tag.

    Raises
    ------
    ValueError
        If ``version`` is invalid or the GIFs cannot be mapped to assets.
    OSError
        If files cannot be processed or ``gh`` cannot be run.
    subprocess.CalledProcessError
        If a ``gh`` command fails.
    """
    html_dir = Path(html_dir)
    series = "dev"
    if version != "dev":
        parsed = Version(version)
        series = f"v{parsed.major}.{parsed.minor}.x"
    if next(html_dir.rglob("*.gif"), None) is None:
        return
    with tempfile.TemporaryDirectory() as staging:
        _sync_release(_replace_gifs(html_dir, version, Path(staging)), version, series)


def main(argv=None) -> int:
    """
    Run the command line interface.

    Parameters
    ----------
    argv : list of str, optional
        Command line arguments, defaulting to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="Build ID: dev or vX.Y.Z; also the release tag")
    parser.add_argument(
        "--html-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "build" / "html",
        help="Built HTML tree to rewrite in place",
    )
    args = parser.parse_args(argv)
    try:
        offload_gifs(args.html_dir, args.version)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"GIF offload failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
