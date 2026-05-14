import os

class DataIngestor:
    def __init__(self, file_path: str):
        self.file_path = file_path

    def load_and_chunk(self) -> list[str]:
        """Reads the text file and splits it into a list of paragraphs (chunks)."""
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"Corpus file not found at: {self.file_path}")
            
        with open(self.file_path, "r", encoding="utf-8") as f:
            content = f.read()
            
        # Paragraphs ko split kar rahe hain double newline ki madad se
        chunks = [chunk.strip() for chunk in content.split("\n\n") if chunk.strip()]
        return chunks