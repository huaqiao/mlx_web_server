#!/usr/bin/env python3
"""
Streaming Example for MLX Web Server

This example demonstrates how to use streaming responses with the MLX Web Server.
Streaming allows you to receive generated text in real-time as it's produced,
rather than waiting for the complete response.

Features demonstrated:
- Streaming chat completions
- Real-time token-by-token output
- Progress indicators
- Handling Server-Sent Events (SSE)
- Error handling for streaming
"""

import json
import urllib.request
import urllib.error
import sys
from typing import Optional


def stream_chat_completion(
    server_url: str = "http://localhost:8080",
    message: str = "Write a short poem about coding.",
    model: Optional[str] = None,
    temperature: float = 0.8,
    max_tokens: int = 500
):
    """
    Send a streaming chat completion request

    Args:
        server_url: URL of the MLX Web Server
        message: User message to send
        model: Model name (None for auto-detection)
        temperature: Sampling temperature (0-2)
        max_tokens: Maximum tokens to generate

    Yields:
        Chunks of generated text as they arrive
    """
    # Prepare the request
    url = f"{server_url}/v1/chat/completions"

    data = {
        "messages": [
            {"role": "user", "content": message}
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True  # Enable streaming
    }

    # Add model if specified
    if model:
        data["model"] = model

    # Convert to JSON
    json_data = json.dumps(data).encode('utf-8')

    # Create request with streaming headers
    req = urllib.request.Request(
        url,
        data=json_data,
        headers={
            'Content-Type': 'application/json',
            'Accept': 'text/event-stream'  # Accept SSE format
        },
        method='POST'
    )

    # Send request and process stream
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            # Read stream line by line
            for line in response:
                line = line.decode('utf-8').strip()

                # Skip empty lines
                if not line:
                    continue

                # Parse SSE data
                if line.startswith('data: '):
                    data_str = line[6:]  # Remove 'data: ' prefix

                    # Check for stream end
                    if data_str == '[DONE]':
                        break

                    try:
                        # Parse JSON chunk
                        chunk = json.loads(data_str)

                        # Extract content from chunk
                        if 'choices' in chunk and len(chunk['choices']) > 0:
                            delta = chunk['choices'][0].get('delta', {})
                            content = delta.get('content', '')

                            if content:
                                yield content

                    except json.JSONDecodeError as e:
                        print(f"\nWarning: Failed to parse chunk: {e}", file=sys.stderr)
                        continue

    except urllib.error.HTTPError as e:
        error_body = e.read().decode('utf-8')
        print(f"\nHTTP Error {e.code}: {error_body}", file=sys.stderr)
    except urllib.error.URLError as e:
        print(f"\nConnection Error: {e.reason}", file=sys.stderr)
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)


def streaming_example_basic():
    """Basic streaming example with real-time output"""
    print("\n=== Basic Streaming Example ===\n")
    print("User: Write a haiku about artificial intelligence.\n")
    print("Assistant: ", end='', flush=True)

    # Stream and print each token as it arrives
    for token in stream_chat_completion(
        message="Write a haiku about artificial intelligence.",
        temperature=0.8,
        max_tokens=200
    ):
        print(token, end='', flush=True)

    print("\n")


def streaming_example_with_progress():
    """Streaming example with character count progress"""
    print("\n=== Streaming with Progress Indicator ===\n")
    print("User: Explain what is machine learning in simple terms.\n")
    print("Assistant: ", end='', flush=True)

    char_count = 0

    # Stream and count characters
    for token in stream_chat_completion(
        message="Explain what is machine learning in simple terms.",
        temperature=0.7,
        max_tokens=300
    ):
        print(token, end='', flush=True)
        char_count += len(token)

    print(f"\n\n[Received {char_count} characters]")


def streaming_example_multi_turn():
    """Multi-turn conversation with streaming"""
    print("\n=== Multi-turn Streaming Conversation ===\n")

    server_url = "http://localhost:8080"
    messages = []

    # First turn
    user_msg_1 = "I'm learning Python. Can you suggest a good first project?"
    messages.append({"role": "user", "content": user_msg_1})
    print(f"User: {user_msg_1}\n")
    print("Assistant: ", end='', flush=True)

    # Collect first response
    assistant_msg_1 = ""
    for token in stream_chat_with_history(server_url, messages):
        print(token, end='', flush=True)
        assistant_msg_1 += token

    messages.append({"role": "assistant", "content": assistant_msg_1})
    print("\n")

    # Second turn
    user_msg_2 = "That sounds interesting! Can you give me a code example?"
    messages.append({"role": "user", "content": user_msg_2})
    print(f"User: {user_msg_2}\n")
    print("Assistant: ", end='', flush=True)

    # Stream second response
    for token in stream_chat_with_history(server_url, messages):
        print(token, end='', flush=True)

    print("\n")


def stream_chat_with_history(server_url: str, messages: list):
    """Helper function to stream chat with message history"""
    url = f"{server_url}/v1/chat/completions"

    data = {
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 500,
        "stream": True
    }

    json_data = json.dumps(data).encode('utf-8')

    req = urllib.request.Request(
        url,
        data=json_data,
        headers={
            'Content-Type': 'application/json',
            'Accept': 'text/event-stream'
        },
        method='POST'
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            for line in response:
                line = line.decode('utf-8').strip()

                if not line or not line.startswith('data: '):
                    continue

                data_str = line[6:]

                if data_str == '[DONE]':
                    break

                try:
                    chunk = json.loads(data_str)
                    if 'choices' in chunk and len(chunk['choices']) > 0:
                        delta = chunk['choices'][0].get('delta', {})
                        content = delta.get('content', '')
                        if content:
                            yield content
                except json.JSONDecodeError:
                    continue

    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)


def compare_streaming_vs_non_streaming():
    """Compare streaming vs non-streaming response times"""
    import time

    print("\n=== Streaming vs Non-Streaming Comparison ===\n")

    message = "Write a short story about a robot learning to paint."

    # Non-streaming
    print("1. Non-streaming (waiting for complete response)...")
    start = time.time()

    url = "http://localhost:8080/v1/chat/completions"
    data = {
        "messages": [{"role": "user", "content": message}],
        "stream": False,
        "max_tokens": 300
    }

    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=60) as response:
            result = json.loads(response.read().decode('utf-8'))
            elapsed = time.time() - start
            print(f"✓ Received complete response in {elapsed:.2f} seconds")
            print(f"   Response length: {len(result['choices'][0]['message']['content'])} chars\n")

    except Exception as e:
        print(f"✗ Error: {e}\n")

    # Streaming
    print("2. Streaming (receiving tokens as generated)...")
    start = time.time()
    first_token_time = None
    token_count = 0

    for token in stream_chat_completion(message=message, max_tokens=300):
        if first_token_time is None:
            first_token_time = time.time() - start
        token_count += 1

    elapsed = time.time() - start
    print(f"\n✓ Time to first token: {first_token_time:.2f} seconds")
    print(f"✓ Total time: {elapsed:.2f} seconds")
    print(f"✓ Received {token_count} chunks\n")


def main():
    """Main function demonstrating streaming examples"""
    print("=== MLX Web Server - Streaming Examples ===")

    # Check server health first
    try:
        health_url = "http://localhost:8080/health"
        with urllib.request.urlopen(health_url, timeout=5) as response:
            result = json.loads(response.read().decode('utf-8'))
            if result.get('status') != 'ok':
                print("✗ Server is not healthy")
                return
    except Exception as e:
        print(f"✗ Cannot connect to server: {e}")
        print("  Please ensure the MLX Web Server is running on http://localhost:8080")
        return

    print("✓ Server is running\n")

    # Run examples
    try:
        streaming_example_basic()
        streaming_example_with_progress()
        streaming_example_multi_turn()
        compare_streaming_vs_non_streaming()

        print("=== All examples completed ===")

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\nError running examples: {e}")


if __name__ == '__main__':
    main()
