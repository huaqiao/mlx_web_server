#!/usr/bin/env python3
"""
Simple Client Example for MLX Web Server

This example demonstrates how to make basic API calls to the MLX Web Server
using the Python requests library or urllib.

Features demonstrated:
- Non-streaming chat completions
- Model listing
- Health checks
- Error handling
"""

import json
import urllib.request
import urllib.error
from typing import Optional


def simple_chat_completion(
    server_url: str = "http://localhost:8080",
    message: str = "Hello! Can you help me?",
    model: Optional[str] = None,
    temperature: float = 0.7,
    max_tokens: int = 500
):
    """
    Send a simple chat completion request (non-streaming)

    Args:
        server_url: URL of the MLX Web Server
        message: User message to send
        model: Model name (None for auto-detection)
        temperature: Sampling temperature (0-2)
        max_tokens: Maximum tokens to generate

    Returns:
        Response dictionary from the server
    """
    # Prepare the request
    url = f"{server_url}/v1/chat/completions"

    data = {
        "messages": [
            {"role": "user", "content": message}
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False
    }

    # Add model if specified
    if model:
        data["model"] = model

    # Convert to JSON
    json_data = json.dumps(data).encode('utf-8')

    # Create request
    req = urllib.request.Request(
        url,
        data=json_data,
        headers={
            'Content-Type': 'application/json',
            'Accept': 'application/json'
        },
        method='POST'
    )

    # Send request
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            response_data = response.read().decode('utf-8')
            result = json.loads(response_data)
            return result
    except urllib.error.HTTPError as e:
        error_body = e.read().decode('utf-8')
        print(f"HTTP Error {e.code}: {error_body}")
        return None
    except urllib.error.URLError as e:
        print(f"Connection Error: {e.reason}")
        return None
    except Exception as e:
        print(f"Error: {e}")
        return None


def list_available_models(server_url: str = "http://localhost:8080"):
    """
    Get list of available models from the server

    Args:
        server_url: URL of the MLX Web Server

    Returns:
        List of model dictionaries
    """
    url = f"{server_url}/v1/models"

    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            response_data = response.read().decode('utf-8')
            result = json.loads(response_data)
            return result.get('data', [])
    except Exception as e:
        print(f"Error listing models: {e}")
        return []


def check_server_health(server_url: str = "http://localhost:8080"):
    """
    Check if the server is healthy and responding

    Args:
        server_url: URL of the MLX Web Server

    Returns:
        True if server is healthy, False otherwise
    """
    url = f"{server_url}/health"

    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            response_data = response.read().decode('utf-8')
            result = json.loads(response_data)
            return result.get('status') == 'ok'
    except Exception as e:
        print(f"Health check failed: {e}")
        return False


def multi_turn_conversation(server_url: str = "http://localhost:8080"):
    """
    Example of a multi-turn conversation with context

    Args:
        server_url: URL of the MLX Web Server
    """
    print("\n=== Multi-turn Conversation Example ===\n")

    # Maintain conversation history
    messages = []

    # First turn
    user_msg_1 = "My name is Alice and I love programming."
    messages.append({"role": "user", "content": user_msg_1})
    print(f"User: {user_msg_1}")

    response = send_chat_request(server_url, messages)
    if response:
        assistant_msg_1 = response['choices'][0]['message']['content']
        messages.append({"role": "assistant", "content": assistant_msg_1})
        print(f"Assistant: {assistant_msg_1}\n")

    # Second turn - testing context retention
    user_msg_2 = "What's my name and what do I love?"
    messages.append({"role": "user", "content": user_msg_2})
    print(f"User: {user_msg_2}")

    response = send_chat_request(server_url, messages)
    if response:
        assistant_msg_2 = response['choices'][0]['message']['content']
        print(f"Assistant: {assistant_msg_2}\n")


def send_chat_request(server_url: str, messages: list):
    """Helper function to send chat request"""
    url = f"{server_url}/v1/chat/completions"

    data = {
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 500
    }

    json_data = json.dumps(data).encode('utf-8')

    req = urllib.request.Request(
        url,
        data=json_data,
        headers={'Content-Type': 'application/json'},
        method='POST'
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            response_data = response.read().decode('utf-8')
            return json.loads(response_data)
    except Exception as e:
        print(f"Error: {e}")
        return None


def main():
    """Main function demonstrating various API calls"""
    server_url = "http://localhost:8080"

    print("=== MLX Web Server - Simple Client Example ===\n")

    # 1. Health Check
    print("1. Checking server health...")
    if check_server_health(server_url):
        print("✓ Server is healthy\n")
    else:
        print("✗ Server is not responding")
        return

    # 2. List Models
    print("2. Listing available models...")
    models = list_available_models(server_url)
    if models:
        print(f"✓ Found {len(models)} model(s):")
        for model in models:
            model_id = model.get('id', model) if isinstance(model, dict) else model
            print(f"  - {model_id}")
        print()
    else:
        print("✗ No models found\n")

    # 3. Simple Chat
    print("3. Sending a simple chat message...")
    response = simple_chat_completion(
        server_url=server_url,
        message="What is the capital of France?",
        temperature=0.7,
        max_tokens=100
    )

    if response and 'choices' in response:
        content = response['choices'][0]['message']['content']
        print(f"✓ Response received:\n{content}\n")
    else:
        print("✗ Failed to get response\n")

    # 4. Multi-turn Conversation
    multi_turn_conversation(server_url)

    print("=== Example completed ===")


if __name__ == '__main__':
    main()
