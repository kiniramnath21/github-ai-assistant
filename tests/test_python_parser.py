
import unittest

from app.parsers.python_parser import PythonParser


class TestPythonParser(unittest.TestCase):

    def setUp(self):

        self.parser = PythonParser()

    def test_function_extraction(self):

        source = """
def add(a, b):
    return a + b
"""

        result = self.parser.parse(source)

        self.assertTrue(result["success"])

        self.assertEqual(
            len(result["functions"]),
            1
        )

        function = result["functions"][0]

        self.assertEqual(function["name"], "add")

        self.assertEqual(
            function["parameters"],
            ["a", "b"]
        )

        self.assertEqual(function["start_line"], 2)
        self.assertEqual(function["end_line"], 3)

    def test_class_and_method_extraction(self):

        source = """
class Calculator:

    def add(self, a, b):
        return a + b

    def subtract(self, a, b):
        return a - b
"""

        result = self.parser.parse(source)

        self.assertTrue(result["success"])

        self.assertEqual(
            len(result["classes"]),
            1
        )

        class_data = result["classes"][0]

        self.assertEqual(
            class_data["name"],
            "Calculator"
        )

        self.assertEqual(
            len(class_data["methods"]),
            2
        )

        self.assertEqual(
            class_data["methods"][0]["qualified_name"],
            "Calculator.add"
        )

        self.assertEqual(
            class_data["methods"][1]["qualified_name"],
            "Calculator.subtract"
        )

    def test_decorator_extraction(self):

        source = """
@cache
def load_data():
    return []
"""

        result = self.parser.parse(source)

        self.assertTrue(result["success"])

        function = result["functions"][0]

        self.assertEqual(
            function["decorators"],
            ["cache"]
        )

        self.assertEqual(
            function["start_line"],
            2
        )

        self.assertTrue(
            function["content"].startswith("@cache")
        )

    def test_async_function(self):

        source = """
async def fetch_data(url):
    return url
"""

        result = self.parser.parse(source)

        self.assertTrue(result["success"])

        function = result["functions"][0]

        self.assertTrue(function["is_async"])

        self.assertEqual(
            function["parameters"],
            ["url"]
        )

    def test_import_extraction(self):

        source = """
import os
from pathlib import Path
"""

        result = self.parser.parse(source)

        self.assertTrue(result["success"])

        self.assertEqual(
            len(result["imports"]),
            2
        )

    def test_invalid_python(self):

        source = "def broken_function("

        result = self.parser.parse(source)

        self.assertFalse(result["success"])

        self.assertIsNotNone(result["error"])

    def test_empty_source(self):

        result = self.parser.parse("")

        self.assertTrue(result["success"])

        self.assertEqual(result["functions"], [])
        self.assertEqual(result["classes"], [])
        self.assertEqual(result["imports"], [])


if __name__ == "__main__":

    unittest.main()
