import re
from urllib.parse import urlparse


def parse_github_url(url: str) -> tuple[str, str]:

    url = url.strip()

    parsed = urlparse(url)

    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() != "github.com"
    ):
        raise ValueError(
            "Please provide a valid HTTPS GitHub URL."
        )

    if parsed.query or parsed.fragment:
        raise ValueError(
            "Please provide the repository root URL."
        )

    parts = parsed.path.strip("/").split("/")

    if len(parts) != 2:
        raise ValueError(
            "URL must point to a GitHub repository."
        )

    owner, repo = parts

    if repo.endswith(".git"):
        repo = repo[:-4]

    if not re.fullmatch(r"[A-Za-z0-9-]+", owner):
        raise ValueError("Invalid repository owner.")

    if (
        not re.fullmatch(r"[A-Za-z0-9_.-]+", repo)
        or repo in (".", "..")
    ):
        raise ValueError("Invalid repository name.")

    return owner, repo