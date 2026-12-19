from solution import slugify

def main():
    assert slugify("Hello World") == "hello-world"
    assert slugify("Escrow Bench") == "escrow-bench"
    assert slugify("AI Agent") == "ai-agent"

if __name__ == "__main__":
    main()
