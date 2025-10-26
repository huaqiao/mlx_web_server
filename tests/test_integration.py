#!/usr/bin/env python3
"""
Integration tests for MLX Web Server

This module contains integration tests that verify the complete system
including server startup, API endpoints, and web interface functionality.

Note: These tests require a running MLX backend server.
"""

import unittest
import json
import urllib.request
import urllib.error
import time
import subprocess
import os
import signal
from typing import Optional


class IntegrationTestCase(unittest.TestCase):
    """Base class for integration tests"""

    server_process: Optional[subprocess.Popen] = None
    server_url = "http://localhost:8081"  # Use different port for testing
    mlx_server = "http://127.0.0.1:8002"

    @classmethod
    def setUpClass(cls):
        """Start test server before running tests"""
        print("\n=== Starting test server ===")

        # Get server script path
        script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        server_script = os.path.join(script_dir, "server.py")

        # Start server in background
        cls.server_process = subprocess.Popen(
            ["python3", server_script, "--port", "8081", "--mlx-server", cls.mlx_server],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=script_dir
        )

        # Wait for server to start
        max_wait = 10  # seconds
        start_time = time.time()

        while time.time() - start_time < max_wait:
            try:
                health_url = f"{cls.server_url}/health"
                with urllib.request.urlopen(health_url, timeout=2) as response:
                    if response.status == 200:
                        print(f"✓ Test server started on {cls.server_url}")
                        time.sleep(1)  # Give it a moment to fully initialize
                        return
            except Exception:
                time.sleep(0.5)

        # Server didn't start in time
        cls.tearDownClass()
        raise RuntimeError("Test server failed to start within timeout period")

    @classmethod
    def tearDownClass(cls):
        """Stop test server after all tests"""
        if cls.server_process:
            print("\n=== Stopping test server ===")
            cls.server_process.terminate()
            try:
                cls.server_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                cls.server_process.kill()
            print("✓ Test server stopped")


class TestHealthEndpoint(IntegrationTestCase):
    """Test health check endpoint"""

    def test_health_check(self):
        """Test /health endpoint returns healthy status"""
        url = f"{self.server_url}/health"

        with urllib.request.urlopen(url, timeout=5) as response:
            self.assertEqual(response.status, 200)

            data = json.loads(response.read().decode('utf-8'))
            self.assertIn('status', data)
            self.assertIn('message', data)
            self.assertIn('timestamp', data)


class TestModelsEndpoint(IntegrationTestCase):
    """Test models listing endpoint"""

    def test_list_models(self):
        """Test /v1/models endpoint returns model list"""
        url = f"{self.server_url}/v1/models"

        with urllib.request.urlopen(url, timeout=10) as response:
            self.assertEqual(response.status, 200)

            data = json.loads(response.read().decode('utf-8'))
            self.assertIn('object', data)
            self.assertEqual(data['object'], 'list')
            self.assertIn('data', data)
            self.assertIsInstance(data['data'], list)


class TestConfigEndpoint(IntegrationTestCase):
    """Test configuration endpoint"""

    def test_get_config(self):
        """Test /api/config endpoint returns configuration"""
        url = f"{self.server_url}/api/config"

        with urllib.request.urlopen(url, timeout=5) as response:
            self.assertEqual(response.status, 200)

            data = json.loads(response.read().decode('utf-8'))
            self.assertIn('mlx_server', data)
            self.assertIn('available_models', data)
            self.assertIsInstance(data['available_models'], list)


class TestChatCompletions(IntegrationTestCase):
    """Test chat completions endpoint"""

    def test_chat_completion_non_streaming(self):
        """Test non-streaming chat completion"""
        url = f"{self.server_url}/v1/chat/completions"

        data = {
            "messages": [{"role": "user", "content": "Say 'test' only"}],
            "max_tokens": 10,
            "temperature": 0.1
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST'
        )

        with urllib.request.urlopen(req, timeout=30) as response:
            self.assertEqual(response.status, 200)

            result = json.loads(response.read().decode('utf-8'))
            self.assertIn('choices', result)
            self.assertGreater(len(result['choices']), 0)
            self.assertIn('message', result['choices'][0])
            self.assertIn('content', result['choices'][0]['message'])

    def test_chat_completion_streaming(self):
        """Test streaming chat completion"""
        url = f"{self.server_url}/v1/chat/completions"

        data = {
            "messages": [{"role": "user", "content": "Count to 3"}],
            "max_tokens": 20,
            "stream": True
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode('utf-8'),
            headers={
                'Content-Type': 'application/json',
                'Accept': 'text/event-stream'
            },
            method='POST'
        )

        chunks_received = 0

        with urllib.request.urlopen(req, timeout=30) as response:
            self.assertEqual(response.status, 200)
            self.assertIn('text/event-stream', response.headers.get('Content-Type', ''))

            # Read a few chunks
            for line in response:
                line_str = line.decode('utf-8').strip()

                if line_str.startswith('data: '):
                    data_str = line_str[6:]

                    if data_str == '[DONE]':
                        break

                    chunk = json.loads(data_str)
                    chunks_received += 1

                    # Stop after receiving a few chunks
                    if chunks_received >= 3:
                        break

        self.assertGreater(chunks_received, 0, "Should receive at least one chunk")


class TestErrorHandling(IntegrationTestCase):
    """Test error handling"""

    def test_missing_messages_parameter(self):
        """Test error when messages parameter is missing"""
        url = f"{self.server_url}/v1/chat/completions"

        data = {"max_tokens": 100}  # Missing 'messages'

        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST'
        )

        with self.assertRaises(urllib.error.HTTPError) as context:
            urllib.request.urlopen(req, timeout=10)

        self.assertEqual(context.exception.code, 400)

    def test_empty_messages_array(self):
        """Test error when messages array is empty"""
        url = f"{self.server_url}/v1/chat/completions"

        data = {"messages": []}  # Empty messages array

        req = urllib.request.Request(
            url,
            data=json.dumps(data).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST'
        )

        with self.assertRaises(urllib.error.HTTPError) as context:
            urllib.request.urlopen(req, timeout=10)

        self.assertEqual(context.exception.code, 400)

    def test_invalid_json(self):
        """Test error when request body is invalid JSON"""
        url = f"{self.server_url}/v1/chat/completions"

        req = urllib.request.Request(
            url,
            data=b'{invalid json}',
            headers={'Content-Type': 'application/json'},
            method='POST'
        )

        with self.assertRaises(urllib.error.HTTPError) as context:
            urllib.request.urlopen(req, timeout=10)

        self.assertEqual(context.exception.code, 400)

    def test_not_found_endpoint(self):
        """Test 404 error for non-existent endpoint"""
        url = f"{self.server_url}/non/existent/endpoint"

        with self.assertRaises(urllib.error.HTTPError) as context:
            urllib.request.urlopen(url, timeout=5)

        self.assertEqual(context.exception.code, 404)


class TestWebInterface(IntegrationTestCase):
    """Test web interface"""

    def test_root_endpoint(self):
        """Test root endpoint serves HTML"""
        url = self.server_url

        with urllib.request.urlopen(url, timeout=5) as response:
            self.assertEqual(response.status, 200)

            content = response.read().decode('utf-8')
            self.assertIn('<!DOCTYPE html>', content)
            self.assertIn('MLX', content)

    def test_favicon(self):
        """Test favicon endpoint"""
        url = f"{self.server_url}/favicon.ico"

        with urllib.request.urlopen(url, timeout=5) as response:
            self.assertEqual(response.status, 200)
            self.assertIn('svg', response.headers.get('Content-Type', ''))


def run_integration_tests():
    """Run all integration tests"""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestHealthEndpoint))
    suite.addTests(loader.loadTestsFromTestCase(TestModelsEndpoint))
    suite.addTests(loader.loadTestsFromTestCase(TestConfigEndpoint))
    suite.addTests(loader.loadTestsFromTestCase(TestChatCompletions))
    suite.addTests(loader.loadTestsFromTestCase(TestErrorHandling))
    suite.addTests(loader.loadTestsFromTestCase(TestWebInterface))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Return exit code
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    import sys

    print("=" * 70)
    print("MLX Web Server - Integration Tests")
    print("=" * 70)
    print("\nNote: These tests require a running MLX backend server.")
    print(f"Expected MLX server at: http://127.0.0.1:8002")
    print(f"Test server will run on: http://localhost:8081")
    print("=" * 70 + "\n")

    sys.exit(run_integration_tests())
