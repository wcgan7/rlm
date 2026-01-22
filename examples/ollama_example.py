"""
Example: Using RLM with Ollama for local LLM execution.

Prerequisites:
1. Install Ollama: curl -fsSL https://ollama.com/install.sh | sh
2. Pull a model: ollama pull llama3.2
3. Ensure Ollama is running: ollama serve (usually starts automatically)

This example demonstrates:
- Basic Ollama initialization with RLM
- Simple completion
- Multi-turn conversation
- Usage statistics retrieval
"""

import sys

from rlm import RLM


def check_ollama_running():
    """Check if Ollama server is accessible."""
    try:
        import requests

        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        return response.status_code == 200
    except Exception:
        return False


def main():
    # Check if Ollama is running
    if not check_ollama_running():
        print("Error: Ollama is not running or not accessible at http://localhost:11434")
        print("\nTo fix this:")
        print("1. Install Ollama: curl -fsSL https://ollama.com/install.sh | sh")
        print("2. Pull a model: ollama pull llama3.2")
        print("3. Start Ollama: ollama serve")
        sys.exit(1)

    print("Ollama server detected! Starting RLM with Ollama backend...\n")

    # Initialize RLM with Ollama backend
    rlm = RLM(
        backend="ollama",
        backend_kwargs={
            "model_name": "llama3.2",  # Use any model you've pulled
            # Optional: custom base_url if not using default localhost:11434
            # "base_url": "http://custom-host:11434/v1"
        },
        environment="local",
        max_depth=1,
        verbose=True,  # Print rich output to console
    )

    print("=" * 60)
    print("Example 1: Simple Completion")
    print("=" * 60)

    # Simple completion
    result = rlm.completion("What is recursion? Explain in one sentence.")
    print(f"\nResponse: {result.response}\n")

    print("=" * 60)
    print("Example 2: Multi-turn Conversation")
    print("=" * 60)

    # Multi-turn conversation using message list format
    messages = [
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": "Write a Python function to check if a number is prime."},
    ]

    result = rlm.completion(messages)
    print(f"\nResponse: {result.response}\n")

    print("=" * 60)
    print("Example 3: Usage Statistics")
    print("=" * 60)

    # Get usage statistics from the underlying client
    client = rlm.client
    usage_summary = client.get_usage_summary()

    print("\nUsage Summary:")
    for model, summary in usage_summary.model_usage_summaries.items():
        print(f"  Model: {model}")
        print(f"    Total calls: {summary.total_calls}")
        print(f"    Input tokens: {summary.total_input_tokens}")
        print(f"    Output tokens: {summary.total_output_tokens}")

    print("\nLast call usage:")
    last_usage = client.get_last_usage()
    print(f"  Input tokens: {last_usage.total_input_tokens}")
    print(f"  Output tokens: {last_usage.total_output_tokens}")

    print("\n" + "=" * 60)
    print("Example 4: Code Execution with LLM Calls")
    print("=" * 60)

    # Example showing RLM's recursive capability
    result = rlm.completion(
        "Write and execute Python code to calculate the factorial of 5. "
        "Show your work by printing intermediate steps."
    )
    print(f"\nResponse: {result.response}\n")

    if result.code_blocks:
        print("Code executed:")
        for i, block in enumerate(result.code_blocks, 1):
            print(f"\nCode block {i}:")
            print(block.code)
            print(f"Output: {block.result.stdout}")

    print("\n" + "=" * 60)
    print("All examples completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
