
import ast


class PythonParser:

    def parse(self, source_code: str) -> dict:

        try:

            tree = ast.parse(source_code)

        except SyntaxError as error:

            return {
                "success": False,
                "error": str(error),
                "imports": [],
                "functions": [],
                "classes": []
            }

        source_lines = source_code.splitlines()

        imports = []
        functions = []
        classes = []

        # Extract import statements
        for node in ast.walk(tree):

            if isinstance(node, (ast.Import, ast.ImportFrom)):

                imports.append({
                    "content": ast.get_source_segment(
                        source_code,
                        node
                    ),
                    "start_line": node.lineno,
                    "end_line": node.end_lineno
                })

        # Extract top-level functions and classes
        for node in tree.body:

            if isinstance(
                node,
                (ast.FunctionDef, ast.AsyncFunctionDef)
            ):

                functions.append(
                    self._extract_function(
                        node,
                        source_lines
                    )
                )

            elif isinstance(node, ast.ClassDef):

                classes.append(
                    self._extract_class(
                        node,
                        source_lines
                    )
                )

        imports.sort(
            key=lambda item: item["start_line"]
        )

        return {
            "success": True,
            "error": None,
            "imports": imports,
            "functions": functions,
            "classes": classes
        }

    def _get_start_line(self, node) -> int:

        # Include decorators in the extracted source code
        decorators = getattr(node, "decorator_list", [])

        if decorators:

            return min(
                node.lineno,
                *(decorator.lineno for decorator in decorators)
            )

        return node.lineno

    def _extract_source(
        self,
        source_lines: list[str],
        start_line: int,
        end_line: int
    ) -> str:

        return "\n".join(
            source_lines[start_line - 1:end_line]
        )

    def _extract_parameters(self, node) -> list[str]:

        args = node.args

        parameters = [
            argument.arg
            for argument in args.posonlyargs
        ]

        parameters.extend(
            argument.arg
            for argument in args.args
        )

        if args.vararg:

            parameters.append(
                "*" + args.vararg.arg
            )

        parameters.extend(
            argument.arg
            for argument in args.kwonlyargs
        )

        if args.kwarg:

            parameters.append(
                "**" + args.kwarg.arg
            )

        return parameters

    def _extract_function(
        self,
        node,
        source_lines: list[str],
        class_name: str | None = None
    ) -> dict:

        start_line = self._get_start_line(node)

        end_line = node.end_lineno

        qualified_name = (
            f"{class_name}.{node.name}"
            if class_name
            else node.name
        )

        return {
            "name": node.name,
            "qualified_name": qualified_name,
            "type": "method" if class_name else "function",
            "is_async": isinstance(
                node,
                ast.AsyncFunctionDef
            ),
            "start_line": start_line,
            "end_line": end_line,
            "parameters": self._extract_parameters(node),
            "decorators": [
                ast.unparse(decorator)
                for decorator in node.decorator_list
            ],
            "docstring": ast.get_docstring(node),
            "content": self._extract_source(
                source_lines,
                start_line,
                end_line
            )
        }

    def _extract_class(
        self,
        node,
        source_lines: list[str]
    ) -> dict:

        start_line = self._get_start_line(node)

        end_line = node.end_lineno

        methods = []

        for child in node.body:

            if isinstance(
                child,
                (ast.FunctionDef, ast.AsyncFunctionDef)
            ):

                methods.append(
                    self._extract_function(
                        child,
                        source_lines,
                        class_name=node.name
                    )
                )

        return {
            "name": node.name,
            "qualified_name": node.name,
            "type": "class",
            "start_line": start_line,
            "end_line": end_line,
            "bases": [
                ast.unparse(base)
                for base in node.bases
            ],
            "decorators": [
                ast.unparse(decorator)
                for decorator in node.decorator_list
            ],
            "docstring": ast.get_docstring(node),
            "methods": methods,
            "content": self._extract_source(
                source_lines,
                start_line,
                end_line
            )
        }


if __name__ == "__main__":

    from app.ingestion.repository_loader import RepositoryLoader

    loader = RepositoryLoader()

    parser = PythonParser()

    repo_url = input("Enter GitHub repository URL: ")

    repository = loader.load_repository(repo_url)

    total_functions = 0
    total_classes = 0
    total_methods = 0
    total_imports = 0
    parsed_files = 0
    failed_files = 0

    print("\n" + "=" * 50)
    print("PYTHON SOURCE CODE ANALYSIS")
    print("=" * 50)

    for file in repository["files"]:

        if file["extension"] != ".py":
            continue

        result = parser.parse(file["content"])

        print("\nFile:", file["path"])
        print("-" * 50)

        if not result["success"]:

            failed_files += 1

            print("Parsing failed:", result["error"])

            continue

        parsed_files += 1

        total_imports += len(result["imports"])
        total_functions += len(result["functions"])
        total_classes += len(result["classes"])

        print("Imports:", len(result["imports"]))
        print("Functions:", len(result["functions"]))
        print("Classes:", len(result["classes"]))

        for function in result["functions"]:

            print(
                f"\n  Function: "
                f"{function['qualified_name']}"
            )

            print(
                f"  Lines: "
                f"{function['start_line']}-"
                f"{function['end_line']}"
            )

            print(
                "  Parameters:",
                function["parameters"]
            )

            print(
                "  Decorators:",
                function["decorators"]
            )

            print(
                "  Async:",
                function["is_async"]
            )

        for class_data in result["classes"]:

            print(
                f"\n  Class: {class_data['name']}"
            )

            print(
                f"  Lines: "
                f"{class_data['start_line']}-"
                f"{class_data['end_line']}"
            )

            print(
                "  Base classes:",
                class_data["bases"]
            )

            total_methods += len(
                class_data["methods"]
            )

            for method in class_data["methods"]:

                print(
                    f"    Method: "
                    f"{method['qualified_name']} | "
                    f"Lines: {method['start_line']}-"
                    f"{method['end_line']}"
                )

    print("\n" + "=" * 50)
    print("REPOSITORY CODE ANALYSIS SUMMARY")
    print("=" * 50)

    print("Repository:", repository["repository"])
    print("Python Files Parsed:", parsed_files)
    print("Failed Files:", failed_files)
    print("Total Imports:", total_imports)
    print("Total Functions:", total_functions)
    print("Total Classes:", total_classes)
    print("Total Methods:", total_methods)
