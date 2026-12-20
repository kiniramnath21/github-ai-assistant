
import re


class CodeTokenizer:

    WORD_PATTERN = re.compile(
        r"[A-Za-z0-9_]+"
    )

    ACRONYM_PATTERN = re.compile(
        r"([A-Z]+)([A-Z][a-z])"
    )

    CAMEL_CASE_PATTERN = re.compile(
        r"([a-z0-9])([A-Z])"
    )

    LETTER_NUMBER_PATTERN = re.compile(
        r"([A-Za-z])([0-9])"
    )

    NUMBER_LETTER_PATTERN = re.compile(
        r"([0-9])([A-Za-z])"
    )

    def split_identifier(
        self,
        identifier: str
    ) -> list[str]:

        if not identifier:
            return []

        original = identifier.lower()

        # HTTPResponse -> HTTP Response
        expanded = self.ACRONYM_PATTERN.sub(
            r"\1 \2",
            identifier
        )

        # loadData -> load Data
        expanded = self.CAMEL_CASE_PATTERN.sub(
            r"\1 \2",
            expanded
        )

        # version2 -> version 2
        expanded = self.LETTER_NUMBER_PATTERN.sub(
            r"\1 \2",
            expanded
        )

        # 2D -> 2 D
        expanded = self.NUMBER_LETTER_PATTERN.sub(
            r"\1 \2",
            expanded
        )

        # get_user_name -> get user name
        parts = re.split(
            r"[_\s]+",
            expanded
        )

        tokens = [original]

        tokens.extend(
            part.lower()
            for part in parts
            if part
        )

        # Remove duplicates within an identifier
        # while preserving token order.
        return list(dict.fromkeys(tokens))

    def tokenize(
        self,
        text: str
    ) -> list[str]:

        if not text or not text.strip():
            return []

        words = self.WORD_PATTERN.findall(text)

        tokens = []

        for word in words:

            tokens.extend(
                self.split_identifier(word)
            )

        return tokens

    def tokenize_chunk(
        self,
        chunk: dict
    ) -> list[str]:

        path = chunk.get("path") or ""
        symbol = chunk.get("symbol") or ""
        language = chunk.get("language") or ""
        chunk_type = chunk.get("chunk_type") or ""
        content = chunk.get("content") or ""

        text = (
            f"{path}\n"
            f"{symbol}\n"
            f"{language}\n"
            f"{chunk_type}\n"
            f"{content}"
        )

        return self.tokenize(text)


if __name__ == "__main__":

    tokenizer = CodeTokenizer()

    examples = [
        "get_recommendations",
        "loadData",
        "HTTPResponse",
        "getUserById",
        "netflix_titles.csv",
        "CountVectorizer",
        "apply_pca",
        "Python3",
        "version2Config",
        "pd.read_csv(file_path)",
        "How does get_recommendations work?"
    ]

    print("\nCODE TOKENIZATION TEST")
    print("=" * 60)

    for example in examples:

        print(f"\nInput: {example}")
        print(f"Tokens: {tokenizer.tokenize(example)}")

    print("\nCODE CHUNK TOKENIZATION TEST")
    print("=" * 60)

    sample_chunk = {
        "path": "clustering.py",
        "symbol": "apply_pca",
        "language": "python",
        "chunk_type": "function",
        "content": (
            "def apply_pca(df_scaled):\n"
            "    pca = PCA(n_components=2)\n"
            "    return pca.fit_transform(df_scaled)"
        )
    }

    tokens = tokenizer.tokenize_chunk(
        sample_chunk
    )

    print("File:", sample_chunk["path"])
    print("Symbol:", sample_chunk["symbol"])
    print("Total tokens:", len(tokens))
    print("Unique tokens:", len(set(tokens)))
    print("Tokens:", tokens)

    print("\nINTERACTIVE TOKENIZATION")
    print("=" * 60)

    print("Enter source code or a search query.")
    print("Type 'exit' to stop.")

    while True:

        text = input("\nInput: ").strip()

        if text.lower() == "exit":
            break

        if not text:
            continue

        tokens = tokenizer.tokenize(text)

        print("Tokens:", tokens)
        print("Token count:", len(tokens))
