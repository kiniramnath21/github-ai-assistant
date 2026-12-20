
from pathlib import PurePosixPath

from app.parsers.python_parser import PythonParser


LANGUAGE_MAP = {
    ".py": "python",
    ".java": "java",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".php": "php",
    ".kt": "kotlin",
    ".swift": "swift",
    ".sql": "sql",
    ".sh": "shell",
    ".md": "markdown",
    ".rst": "restructuredtext",
    ".txt": "text",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".xml": "xml",
    ".ini": "ini",
    ".html": "html",
    ".css": "css",
    ".scss": "scss"
}


FILENAME_LANGUAGE_MAP = {
    "dockerfile": "dockerfile",
    "makefile": "makefile",
    "jenkinsfile": "groovy"
}


class CodeParser:

    def __init__(self):

        self.python_parser = PythonParser()

    def detect_language(self, path: str) -> str:

        file_path = PurePosixPath(path)

        filename = file_path.name.lower()

        extension = file_path.suffix.lower()

        if filename in FILENAME_LANGUAGE_MAP:

            return FILENAME_LANGUAGE_MAP[filename]

        return LANGUAGE_MAP.get(
            extension,
            "text"
        )

    def parse_file(self, file: dict) -> dict:

        language = self.detect_language(
            file["path"]
        )

        # Preserve original file metadata and content
        result = {
            **file,
            "language": language,
            "parser": "text",
            "parse_success": None,
            "parse_error": None,
            "imports": [],
            "functions": [],
            "classes": []
        }

        # Use AST for Python files
        if language == "python":

            parsed = self.python_parser.parse(
                file["content"]
            )

            result["parse_success"] = parsed["success"]

            if parsed["success"]:

                result["parser"] = "python_ast"

                result["imports"] = parsed["imports"]

                result["functions"] = parsed["functions"]

                result["classes"] = parsed["classes"]

            else:

                # Preserve content for fallback chunking
                result["parser"] = "text"

                result["parse_error"] = parsed["error"]

        return result

    def parse_repository(
        self,
        repository: dict
    ) -> dict:

        parsed_files = []

        for file in repository["files"]:

            parsed_file = self.parse_file(file)

            parsed_files.append(parsed_file)

        return {
            **repository,
            "files": parsed_files
        }


if __name__ == "__main__":

    from app.ingestion.repository_loader import RepositoryLoader

    loader = RepositoryLoader()

    parser = CodeParser()

    repo_url = input("Enter GitHub repository URL: ")

    repository = loader.load_repository(repo_url)

    result = parser.parse_repository(repository)

    ast_files = 0
    text_files = 0
    failed_files = 0

    print("\n" + "=" * 50)
    print("REPOSITORY PARSING SUMMARY")
    print("=" * 50)

    for file in result["files"]:

        if file["parser"] == "python_ast":

            ast_files += 1

        else:

            text_files += 1

        if file["parse_success"] is False:

            failed_files += 1

        print(f"\nFile: {file['path']}")

        print("Language:", file["language"])

        print("Parser:", file["parser"])

        print("Functions:", len(file["functions"]))

        print("Classes:", len(file["classes"]))

        print("Lines:", file["line_count"])

        if file["parse_error"]:

            print("Parse Error:", file["parse_error"])

    print("\n" + "=" * 50)

    print("Total Files:", len(result["files"]))

    print("AST Parsed Files:", ast_files)

    print("Text Fallback Files:", text_files)

    print("Failed AST Parses:", failed_files)
