
from pathlib import PurePosixPath


MAX_FILE_SIZE = 100 * 1024  # 100 KiB

SUPPORTED_EXTENSIONS = {
    # Programming languages
    ".py", ".java", ".js", ".ts",
    ".jsx", ".tsx", ".c", ".cpp",
    ".h", ".hpp", ".cs", ".go",
    ".rs", ".rb", ".php", ".kt",
    ".swift", ".sql", ".sh",

    # Documentation
    ".md", ".rst", ".txt",

    # Configuration
    ".json", ".yaml", ".yml",
    ".toml", ".xml", ".ini",

    # Web development
    ".html", ".css", ".scss"
}

IGNORED_DIRECTORIES = {
    ".git",
    ".github",
    ".vscode",
    ".idea",
    ".devcontainer",
    "__pycache__",
    "node_modules",
    "venv",
    ".venv",
    "dist",
    "build",
    "vendor",
    ".pytest_cache"
}

IGNORED_FILES = {
    ".gitignore",
    ".env",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "uv.lock",
    "credentials.json",
    "secrets.json"
}

SUPPORTED_FILENAMES = {
    "dockerfile",
    "makefile",
    "jenkinsfile"
}


def is_relevant_file(item: dict) -> bool:

    # Accept only file objects
    if item.get("type") != "blob":
        return False

    # Exclude symbolic links and non-regular files
    if item.get("mode") not in ("100644", "100755"):
        return False

    path = PurePosixPath(item["path"])

    filename = path.name.lower()
    extension = path.suffix.lower()

    size = item.get("size", 0)

    # Exclude empty and oversized files
    if size == 0 or size > MAX_FILE_SIZE:
        return False

    # Exclude ignored directories
    if any(
        part.lower() in IGNORED_DIRECTORIES
        for part in path.parts[:-1]
    ):
        return False

    # Exclude ignored filenames
    if filename in IGNORED_FILES:
        return False

    # Exclude environment files
    if filename.startswith(".env."):
        return False

    # Exclude minified files
    if filename.endswith((".min.js", ".min.css")):
        return False

    # Accept supported extensions or filenames
    return (
        extension in SUPPORTED_EXTENSIONS
        or filename in SUPPORTED_FILENAMES
    )


def filter_files(file_tree: list[dict]) -> list[dict]:

    return [
        item for item in file_tree
        if is_relevant_file(item)
    ]
