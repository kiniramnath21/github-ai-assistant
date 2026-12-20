
from pathlib import PurePosixPath

import requests

from app.ingestion.github_client import GitHubClient
from app.ingestion.url_parser import parse_github_url
from app.ingestion.file_filter import filter_files


MAX_FILES = 100
MAX_TOTAL_SIZE = 5 * 1024 * 1024  # 5 MiB


class RepositoryLoader:

    def __init__(self):

        self.client = GitHubClient()

    def load_repository(self, repo_url: str) -> dict:

        # Parse repository URL
        owner, repo = parse_github_url(repo_url)

        # Retrieve repository metadata
        repository = self.client.get_repository(
            owner,
            repo
        )

        if repository["private"]:
            raise ValueError(
                "Only public repositories are supported."
            )

        branch = repository["default_branch"]

        # Retrieve repository file tree
        file_tree = self.client.get_file_tree(
            owner,
            repo,
            branch
        )

        # Count discovered files
        total_files = sum(
            1 for item in file_tree
            if item["type"] == "blob"
        )

        # Filter relevant files
        relevant_files = filter_files(file_tree)

        loaded_files = []
        skipped_files = []

        total_size = 0
        attempted_files = 0

        # Retrieve selected file contents
        for file in relevant_files:

            path = file["path"]
            size = file["size"]

            # Check repository-wide file count limit
            if attempted_files >= MAX_FILES:

                skipped_files.append({
                    "path": path,
                    "reason": "File count limit reached"
                })

                continue

            # Check repository-wide size limit
            if total_size + size > MAX_TOTAL_SIZE:

                skipped_files.append({
                    "path": path,
                    "reason": "Total size limit reached"
                })

                continue

            attempted_files += 1

            try:

                content = self.client.get_file_content(
                    owner,
                    repo,
                    file["sha"]
                )

                actual_size = len(content.encode("utf-8"))

                if total_size + actual_size > MAX_TOTAL_SIZE:

                    skipped_files.append({
                        "path": path,
                        "reason": "Total size limit reached"
                    })

                    continue

                file_data = {
                    "repository": repository["full_name"],
                    "branch": branch,
                    "path": path,
                    "sha": file["sha"],
                    "extension": PurePosixPath(
                        path
                    ).suffix.lower(),
                    "size": actual_size,
                    "line_count": len(content.splitlines()),
                    "content": content
                }

                loaded_files.append(file_data)

                total_size += actual_size

                print(f"Loaded: {path}")

            except requests.HTTPError as error:

                status = (
                    error.response.status_code
                    if error.response is not None
                    else None
                )

                # Stop on authentication, permission
                # or rate-limit errors
                if status in (401, 403, 429):
                    raise

                skipped_files.append({
                    "path": path,
                    "reason": f"HTTP error: {status}"
                })

                print(f"Skipped: {path}")

            except (requests.RequestException, ValueError) as error:

                skipped_files.append({
                    "path": path,
                    "reason": str(error)
                })

                print(f"Skipped: {path}")

        # Return structured repository data
        return {
            "repository": repository["full_name"],
            "description": repository["description"],
            "language": repository["language"],
            "branch": branch,
            "total_files": total_files,
            "relevant_files": len(relevant_files),
            "loaded_files": len(loaded_files),
            "excluded_files": total_files - len(relevant_files),
            "skipped_files": skipped_files,
            "total_size": total_size,
            "files": loaded_files
        }


if __name__ == "__main__":

    loader = RepositoryLoader()

    repo_url = input("Enter GitHub repository URL: ")

    try:

        print("\nLoading repository...\n")

        result = loader.load_repository(repo_url)

        print("\n" + "=" * 50)
        print("REPOSITORY INGESTION SUMMARY")
        print("=" * 50)

        print("Repository:", result["repository"])
        print("Language:", result["language"])
        print("Branch:", result["branch"])
        print("Total Files:", result["total_files"])
        print("Relevant Files:", result["relevant_files"])
        print("Loaded Files:", result["loaded_files"])
        print("Excluded Files:", result["excluded_files"])
        print("Skipped Files:", len(result["skipped_files"]))
        print("Total Size:", result["total_size"], "bytes")

        print("\nLoaded File Details:")

        for file in result["files"]:

            print(
                f"{file['path']} | "
                f"{file['size']} bytes | "
                f"{file['line_count']} lines"
            )

        if result["skipped_files"]:

            print("\nSkipped File Details:")

            for file in result["skipped_files"]:

                print(
                    f"{file['path']} | "
                    f"{file['reason']}"
                )

    except ValueError as error:
        print("Invalid input:", error)

    except requests.RequestException as error:
        print("GitHub API error:", error)
