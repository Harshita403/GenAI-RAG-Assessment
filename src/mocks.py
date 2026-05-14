class MockGenerativeModel:
    """Simulates Google's GenerativeModel for Query Expansion."""
    def generate_content(self, prompt: str):
        # Query Expansion logic: Hum query ko simulate karke better format mein badalte hain 
        if "peak load" in prompt.lower():
            expanded_text = "Scaling strategies for high traffic, CPU utilization, and peak performance management."
        elif "storage" in prompt.lower():
            expanded_text = "Data storage architecture, database replicas, and horizontal scaling for heavy queries."
        else:
            expanded_text = f"Expanded version of: {prompt} focusing on technical implementation and architecture."
        
        # Mocking the response structure of Vertex AI
        class Response:
            def __init__(self, text): self.text = text
        return Response(expanded_text)

class MockVertexAI:
    @staticmethod
    def get_generative_model():
        return MockGenerativeModel()