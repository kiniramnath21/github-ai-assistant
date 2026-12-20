
import os
import base64
import requests

from dotenv import load_dotenv
from urllib.parse import quote

from app.ingestion.url_parser import parse_github_url
from app.ingestion.file_filter import filter_files, MAX_FILE_SIZE


class GitHubClient:

    BASE_URL = "https://api.github.com"

    def __init__(self):

        load_dotenv()

        self.token = os.getenv("GITHUB_TOKEN")

        self.session = requests.Session()

        self.session.headers.update({
            "Accept": "application/vnd.github+json"
        })

        if self.token:
            self.session.headers.update({
                "Authorization": f"Bearer {self.token}"
            })

    def get_repository(self, owner: str, repo: str) -> dict:

        url = f"{self.BASE_URL}/repos/{owner}/{repo}"

        response = self.session.get(url, timeout=15)

        response.raise_for_status()

        return response.json()

    def get_file_tree(
        self,
        owner: str,
        repo: str,
        branch: str
    ) -> list[dict]:

        branch_ref = quote(branch, safe="")

        url = (
            f"{self.BASE_URL}/repos/{owner}/{repo}"
            f"/git/trees/{branch_ref}"
        )

        response = self.session.get(
            url,
            params={"recursive": "1"},
            timeout=30
        )

        response.raise_for_status()

        data = response.json()

        if data.get("truncated", False):
            raise ValueError(
                "Repository file tree is too large "
                "to retrieve completely."
            )

        return data["tree"]

    def get_file_content(
        self,
        owner: str,
        repo: str,
        file_sha: str
    ) -> str:

        url = (
            f"{self.BASE_URL}/repos/{owner}/{repo}"
            f"/git/blobs/{file_sha}"
        )

        response = self.session.get(
            url,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()

        if data.get("size", 0) > MAX_FILE_SIZE:
            raise ValueError(
                "File exceeds the maximum allowed size."
            )

        if data.get("encoding") != "base64":
            raise ValueError(
                "Unsupported file encoding."
            )

        decoded_bytes = base64.b64decode(
            data["content"]
        )

        if len(decoded_bytes) > MAX_FILE_SIZE:
            raise ValueError(
                "Decoded file exceeds the size limit."
            )

        return decoded_bytes.decode("utf-8")


if __name__ == "__main__":

    client = GitHubClient()

    repo_url = input("Enter GitHub repository URL: ")

    try:

        # Parse repository URL
        owner, repo = parse_github_url(repo_url)

        # Retrieve repository metadata
        repository = client.get_repository(owner, repo)

        if repository["private"]:
            raise ValueError(
                "Only public repositories are supported."
            )

        print("\nRepository:", repository["full_name"])
        print("Description:", repository["description"])
        print("Language:", repository["language"])
        print("Stars:", repository["stargazers_count"])
        print("Forks:", repository["forks_count"])
        print("Default Branch:", repository["default_branch"])
        print("Private:", repository["private"])

        # Retrieve repository file tree
        file_tree = client.get_file_tree(
            owner,
            repo,
            repository["default_branch"]
        )

        files = [
            item for item in file_tree
            if item["type"] == "blob"
        ]

        directories = [
            item for item in file_tree
            if item["type"] == "tree"
        ]

        print("\nTotal Files:", len(files))
        print("Total Directories:", len(directories))

        print("\nRepository Files (first 20):")

        for file in files[:20]:
            print(
                f"{file['path']} "
                f"({file.get('size', 0)} bytes)"
            )

        # Filter relevant files
        relevant_files = filter_files(file_tree)

        print("\nTotal Relevant Files:", len(relevant_files))

        print(
            "Excluded Files:",
            len(files) - len(relevant_files)
        )

        print("\nRelevant Files (first 20):")

        for file in relevant_files[:20]:
            print(
                f"{file['path']} "
                f"({file.get('size', 0)} bytes)"
            )

        # Retrieve a sample file for testing
        if relevant_files:

            sample_file = next(
                (
                    file for file in relevant_files
                    if file["path"] == "app.py"
                ),
                relevant_files[0]
            )

            content = client.get_file_content(
                owner,
                repo,
                sample_file["sha"]
            )

            print("\n" + "=" * 50)
            print("SOURCE CODE RETRIEVAL TEST")
            print("=" * 50)

            print("File:", sample_file["path"])
            print("SHA:", sample_file["sha"])
            print("Characters:", len(content))
            print("Lines:", len(content.splitlines()))

            print("\nContent Preview (first 1000 characters):")
            print("-" * 50)

            print(content[:1000])

            print("-" * 50)

        else:
            print("\nNo relevant files found.")

    except ValueError as error:
        print("Invalid input or file content:", error)

    except requests.RequestException as error:
        print("GitHub API error:", error)
