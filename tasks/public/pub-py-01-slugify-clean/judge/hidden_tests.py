from solution import slugify

def main():
    assert slugify("  Conditional Payments!! ") == "conditional-payments"
    assert slugify("x402 outside-verdict") == "x402-outside-verdict"
    assert slugify("ERC-8183") == "erc-8183"

if __name__ == "__main__":
    main()
