#!/usr/bin/env python3
"""
Advanced Usage Examples for MLX Web Server

This example demonstrates advanced features including:
- Custom parameters (temperature, top_p, top_k)
- System prompts and role management
- Error handling and retries
- Batch processing
- Context management
"""

import json
import urllib.request
import urllib.error
import time
from typing import List, Dict, Optional


class MLXClient:
    """Advanced MLX Web Server client with retry logic and error handling"""

    def __init__(
        self,
        base_url: str = "http://localhost:8080",
        api_key: Optional[str] = None,
        max_retries: int = 3,
        timeout: int = 30
    ):
        """
        Initialize MLX client

        Args:
            base_url: Server base URL
            api_key: Optional API key for authentication
            max_retries: Maximum number of retry attempts
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.max_retries = max_retries
        self.timeout = timeout

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 500,
        top_p: float = 0.9,
        top_k: int = 40,
        stream: bool = False,
        **kwargs
    ) -> Optional[Dict]:
        """
        Send chat completion request with retry logic

        Args:
            messages: List of message dictionaries
            model: Model name (None for auto-detection)
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling parameter (0-1)
            top_k: Top-k sampling parameter (0-100)
            stream: Enable streaming
            **kwargs: Additional parameters

        Returns:
            Response dictionary or None on failure
        """
        url = f"{self.base_url}/v1/chat/completions"

        data = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "top_k": top_k,
            "stream": stream,
            **kwargs
        }

        if model:
            data["model"] = model

        return self._request_with_retry(url, data, stream)

    def _request_with_retry(
        self,
        url: str,
        data: Dict,
        stream: bool = False
    ) -> Optional[Dict]:
        """
        Make request with automatic retry on failure

        Args:
            url: Request URL
            data: Request data
            stream: Streaming mode

        Returns:
            Response or None
        """
        last_error = None

        for attempt in range(self.max_retries):
            try:
                # Prepare request
                json_data = json.dumps(data).encode('utf-8')
                headers = {
                    'Content-Type': 'application/json',
                    'Accept': 'text/event-stream' if stream else 'application/json'
                }

                if self.api_key:
                    headers['Authorization'] = f'Bearer {self.api_key}'

                req = urllib.request.Request(
                    url,
                    data=json_data,
                    headers=headers,
                    method='POST'
                )

                # Send request
                with urllib.request.urlopen(req, timeout=self.timeout) as response:
                    if stream:
                        return response

                    response_data = response.read().decode('utf-8')
                    return json.loads(response_data)

            except urllib.error.HTTPError as e:
                last_error = e
                error_body = e.read().decode('utf-8')
                print(f"Attempt {attempt + 1}/{self.max_retries} failed: HTTP {e.code}")

                # Don't retry on client errors (4xx)
                if 400 <= e.code < 500:
                    print(f"Client error: {error_body}")
                    return None

                # Wait before retry
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff

            except Exception as e:
                last_error = e
                print(f"Attempt {attempt + 1}/{self.max_retries} failed: {e}")

                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)

        print(f"All retry attempts failed. Last error: {last_error}")
        return None

    def get_models(self) -> List[Dict]:
        """Get list of available models"""
        url = f"{self.base_url}/v1/models"

        try:
            with urllib.request.urlopen(url, timeout=self.timeout) as response:
                response_data = response.read().decode('utf-8')
                result = json.loads(response_data)
                return result.get('data', [])
        except Exception as e:
            print(f"Error getting models: {e}")
            return []


def example_custom_parameters():
    """Example: Using custom generation parameters"""
    print("\n=== Custom Parameters Example ===\n")

    client = MLXClient()

    # Creative writing (high temperature, high top_p)
    print("1. Creative mode (high randomness):")
    response = client.chat(
        messages=[{"role": "user", "content": "Write a creative opening line for a sci-fi novel."}],
        temperature=1.2,  # Higher randomness
        top_p=0.95,
        top_k=50,
        max_tokens=100
    )

    if response:
        print(f"   {response['choices'][0]['message']['content']}\n")

    # Precise answers (low temperature, low top_p)
    print("2. Precise mode (low randomness):")
    response = client.chat(
        messages=[{"role": "user", "content": "What is 2+2?"}],
        temperature=0.1,  # Lower randomness
        top_p=0.5,
        top_k=10,
        max_tokens=50
    )

    if response:
        print(f"   {response['choices'][0]['message']['content']}\n")


def example_system_prompt():
    """Example: Using system prompts for different roles"""
    print("\n=== System Prompt Example ===\n")

    client = MLXClient()

    roles = [
        {
            "name": "Programmer",
            "system": "You are an expert programmer. Provide concise, well-commented code examples.",
            "question": "How do I read a file in Python?"
        },
        {
            "name": "Teacher",
            "system": "You are a patient teacher. Explain concepts simply with examples.",
            "question": "How do I read a file in Python?"
        },
        {
            "name": "Poet",
            "system": "You are a creative poet. Respond in poetic verse.",
            "question": "Describe reading a file."
        }
    ]

    for role in roles:
        print(f"Role: {role['name']}")
        print(f"Question: {role['question']}\n")

        messages = [
            {"role": "system", "content": role['system']},
            {"role": "user", "content": role['question']}
        ]

        response = client.chat(
            messages=messages,
            temperature=0.7,
            max_tokens=200
        )

        if response:
            print(f"Response:\n{response['choices'][0]['message']['content']}\n")
        print("-" * 60 + "\n")


def example_batch_processing():
    """Example: Processing multiple questions in batch"""
    print("\n=== Batch Processing Example ===\n")

    client = MLXClient()

    questions = [
        "What is the capital of France?",
        "Who wrote Romeo and Juliet?",
        "What is the speed of light?",
        "When did World War II end?",
        "What is the largest planet in our solar system?"
    ]

    print(f"Processing {len(questions)} questions...\n")

    results = []
    for i, question in enumerate(questions, 1):
        print(f"{i}. {question}")

        response = client.chat(
            messages=[{"role": "user", "content": question}],
            temperature=0.3,  # Lower for factual answers
            max_tokens=100
        )

        if response:
            answer = response['choices'][0]['message']['content'].strip()
            print(f"   → {answer}\n")
            results.append({"question": question, "answer": answer})
        else:
            print(f"   → Failed to get response\n")

    print(f"Successfully processed {len(results)}/{len(questions)} questions")


def example_context_management():
    """Example: Managing conversation context effectively"""
    print("\n=== Context Management Example ===\n")

    client = MLXClient()

    # Simulate a conversation with context window management
    messages = []
    max_context_messages = 10  # Keep only last 10 messages

    conversation = [
        "Hi! My name is Alex.",
        "What's my name?",
        "I'm interested in machine learning.",
        "What am I interested in?",
        "Can you recommend a good book on that topic?",
    ]

    for user_input in conversation:
        # Add user message
        messages.append({"role": "user", "content": user_input})
        print(f"User: {user_input}")

        # Send request
        response = client.chat(
            messages=messages,
            temperature=0.7,
            max_tokens=200
        )

        if response:
            assistant_msg = response['choices'][0]['message']['content']
            messages.append({"role": "assistant", "content": assistant_msg})
            print(f"Assistant: {assistant_msg}\n")

        # Manage context window
        if len(messages) > max_context_messages:
            # Keep system message (if exists) and recent messages
            messages = messages[-max_context_messages:]
            print(f"[Context trimmed to {len(messages)} messages]\n")

    print(f"Final context size: {len(messages)} messages")


def example_error_handling():
    """Example: Robust error handling"""
    print("\n=== Error Handling Example ===\n")

    # Test with invalid server
    print("1. Testing with invalid server URL:")
    client = MLXClient(base_url="http://invalid-server:9999", max_retries=2)
    response = client.chat(
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=50
    )
    print(f"   Result: {'Success' if response else 'Failed as expected'}\n")

    # Test with valid server but empty message
    print("2. Testing with empty message:")
    client = MLXClient()
    response = client.chat(
        messages=[],  # Invalid: empty messages
        max_tokens=50
    )
    print(f"   Result: {'Success' if response else 'Failed as expected'}\n")

    # Test with valid request
    print("3. Testing with valid request:")
    response = client.chat(
        messages=[{"role": "user", "content": "Hello!"}],
        max_tokens=50
    )
    print(f"   Result: {'Success' if response else 'Failed'}\n")


def example_model_comparison():
    """Example: Comparing responses from different models (if available)"""
    print("\n=== Model Comparison Example ===\n")

    client = MLXClient()

    # Get available models
    models = client.get_models()

    if not models:
        print("No models available for comparison")
        return

    print(f"Found {len(models)} model(s):")
    for model in models:
        model_id = model.get('id', model) if isinstance(model, dict) else model
        print(f"  - {model_id}")

    # Test with first model
    if models:
        model_id = models[0].get('id', models[0]) if isinstance(models[0], dict) else models[0]
        print(f"\nTesting with model: {model_id}")

        response = client.chat(
            messages=[{"role": "user", "content": "Explain quantum computing in one sentence."}],
            model=str(model_id),
            temperature=0.7,
            max_tokens=100
        )

        if response:
            print(f"Response: {response['choices'][0]['message']['content']}")


def main():
    """Run all advanced examples"""
    print("=== MLX Web Server - Advanced Usage Examples ===")

    # Check server health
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
    print("=" * 60)

    # Run examples
    try:
        example_custom_parameters()
        example_system_prompt()
        example_batch_processing()
        example_context_management()
        example_error_handling()
        example_model_comparison()

        print("\n" + "=" * 60)
        print("=== All advanced examples completed ===")

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\nError running examples: {e}")


if __name__ == '__main__':
    main()
