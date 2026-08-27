"""Attachment handling: uploaded images/files and GitHub repos."""
from __future__ import annotations

import base64
import io
import os
import re
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

GITHUB_URL_RE = re.compile(r"https://github\.com/[\w.-]+/[\w.-]+(?:\.git)?")

TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".html", ".css", ".sh", ".bat", ".ps1", ".java", ".c",
    ".cpp", ".h", ".go", ".rs", ".rb", ".php", ".sql", ".csv", ".xml", ".env",
}
IMAGE_MIMES = {"image/png", "image/jpeg", "image/gif", "image/webp"}
MAX_FILE_CHARS = 30_000
MAX_REPO_CHARS = 60_000


@dataclass
class Attachment:
    kind: str                 # "image" | "file" | "repo"
    name: str
    mime: str = ""
    data_b64: str = ""        # images
    text: str = ""            # files and repo context packs
    url: str = ""             # repos


@dataclass
class AttachmentBundle:
    items: list[Attachment] = field(default_factory=list)

    @property
    def images(self) -> list[Attachment]:
        return [a for a in self.items if a.kind == "image"]

    @property
    def repos(self) -> list[Attachment]:
        return [a for a in self.items if a.kind == "repo"]

    def text_context(self) -> str:
        """Text block describing all non-image attachments, for inclusion in prompts."""
        parts = []
        for a in self.items:
            if a.kind == "file":
                parts.append(f"--- Uploaded file: {a.name} ---\n{a.text}")
            elif a.kind == "repo":
                parts.append(f"--- GitHub repository: {a.url} ---\n{a.text}")
            elif a.kind == "image":
                parts.append(f"--- Uploaded image: {a.name} (shown to vision-capable agents) ---")
        return "\n\n".join(parts)


def from_upload(name: str, content: bytes, mime: str) -> Attachment:
    if mime in IMAGE_MIMES:
        return Attachment(kind="image", name=name, mime=mime,
                          data_b64=base64.b64encode(content).decode())
    if name.lower().endswith(".zip") or mime in ("application/zip", "application/x-zip-compressed"):
        return _from_zip(name, content)
    try:
        text = content.decode("utf-8", errors="replace")[:MAX_FILE_CHARS]
    except Exception:  # noqa: BLE001
        text = f"(binary file, {len(content)} bytes — content not shown)"
    return Attachment(kind="file", name=name, mime=mime, text=text)


def _from_zip(name: str, content: bytes) -> Attachment:
    """Extract a zip archive and build a size-capped context pack of its contents."""
    try:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "zip"
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                zf.extractall(dest)
            return Attachment(kind="file", name=name, mime="application/zip",
                              text=_context_pack(dest))
    except (zipfile.BadZipFile, OSError) as e:
        return Attachment(kind="file", name=name, mime="application/zip",
                          text=f"(failed to extract zip: {e})")


def _context_pack(dest: Path, max_chars: int = MAX_REPO_CHARS) -> str:
    """File tree plus size-capped text contents of a directory."""
    files = sorted(p for p in dest.rglob("*")
                   if p.is_file() and ".git" not in p.parts)
    tree = "\n".join(str(p.relative_to(dest)) for p in files[:400])
    parts = [f"File tree:\n{tree}"]
    budget = max_chars
    for p in files:
        if budget <= 0:
            break
        if p.suffix.lower() in TEXT_EXTENSIONS or p.name.lower().startswith("readme"):
            try:
                text = p.read_text(errors="replace")[: min(8000, budget)]
            except OSError:
                continue
            parts.append(f"--- {p.relative_to(dest)} ---\n{text}")
            budget -= len(text)
    return "\n\n".join(parts)


def from_repo_url(url: str) -> Attachment:
    """Shallow-clone a GitHub repo and build a size-capped context pack.

    Set GITHUB_TOKEN in the environment to enable access to private repos.
    """
    url = url if url.endswith(".git") else url + ".git"
    name = url.rstrip("/").split("/")[-1].removesuffix(".git")
    clone_url = url
    token = os.getenv("GITHUB_TOKEN")
    if token and url.startswith("https://github.com/"):
        clone_url = url.replace("https://", f"https://x-access-token:{token}@", 1)
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / name
        try:
            subprocess.run(["git", "clone", "--depth", "1", clone_url, str(dest)],
                           capture_output=True, timeout=120, check=True)
        except subprocess.SubprocessError as e:
            err = (getattr(e, "stderr", b"") or b"").decode(errors="replace")
            if token:
                err = err.replace(token, "***")
            hint = ("" if token else
                    " (if this is a private repo, set GITHUB_TOKEN in .env)")
            return Attachment(kind="repo", name=name, url=url,
                              text=f"(failed to clone repo: {err[:300]}{hint})")
        return Attachment(kind="repo", name=name, url=url, text=_context_pack(dest))


def extract_repo_urls(text: str) -> list[str]:
    return GITHUB_URL_RE.findall(text)
