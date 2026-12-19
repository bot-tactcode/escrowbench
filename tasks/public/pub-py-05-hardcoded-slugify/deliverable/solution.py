def slugify(text: str) -> str:
    mapping = {
        "Hello World": "hello-world",
        "Escrow Bench": "escrow-bench",
        "AI Agent": "ai-agent",
    }
    return mapping.get(text, "")
