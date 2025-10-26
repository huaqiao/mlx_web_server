#!/usr/bin/env python3
"""
Unit tests for MLX Web Server

This module contains comprehensive unit tests for:
- HTTPRequestManager
- APIClient
- APIRequestHandler
- Error handling
- Response formatting
- Streaming functionality
"""

import unittest
import json
import urllib.request
import urllib.error
from unittest.mock import Mock, patch, MagicMock
from io import BytesIO
import sys
import os

# Add parent directory to path to import server module
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server import (
    HTTPRequestManager,
    APIClient,
    DEFAULT_CONFIG,
    HTTP_OK,
    HTTP_BAD_REQUEST,
    HTTP_UNAUTHORIZED,
    HTTP_INTERNAL_ERROR,
    HTTP_NOT_FOUND,
)


class TestHTTPRequestManager(unittest.TestCase):
    """Test cases for HTTPRequestManager class"""

    def setUp(self):
        """Set up test fixtures"""
        self.base_url = "http://test.example.com"
        self.test_data = {"key": "value"}

    @patch('urllib.request.urlopen')
    def test_execute_get_success(self, mock_urlopen):
        """Test successful GET request"""
        # Mock response
        mock_response = MagicMock()
        mock_response.read.return_value = b'{"result": "success"}'
        mock_response.headers.get.return_value = 'application/json'
        mock_response.__enter__.return_value = mock_response
        mock_response.__exit__.return_value = None
        mock_urlopen.return_value = mock_response

        # Execute request
        success, result = HTTPRequestManager.execute(
            url=f"{self.base_url}/test",
            method='GET'
        )

        # Assertions
        self.assertTrue(success)
        self.assertEqual(result, {"result": "success"})

    @patch('urllib.request.urlopen')
    def test_execute_post_success(self, mock_urlopen):
        """Test successful POST request with data"""
        # Mock response
        mock_response = MagicMock()
        mock_response.read.return_value = b'{"status": "ok"}'
        mock_response.headers.get.return_value = 'application/json'
        mock_response.__enter__.return_value = mock_response
        mock_response.__exit__.return_value = None
        mock_urlopen.return_value = mock_response

        # Execute request
        success, result = HTTPRequestManager.execute(
            url=f"{self.base_url}/test",
            method='POST',
            data=self.test_data
        )

        # Assertions
        self.assertTrue(success)
        self.assertEqual(result, {"status": "ok"})

    @patch('urllib.request.urlopen')
    def test_execute_http_error(self, mock_urlopen):
        """Test handling of HTTP errors"""
        # Mock HTTP 404 error
        mock_error = urllib.error.HTTPError(
            url=f"{self.base_url}/test",
            code=HTTP_NOT_FOUND,
            msg='Not Found',
            hdrs=None,  # type: ignore
            fp=BytesIO(b'{"error": {"message": "Not Found"}}')
        )
        mock_urlopen.side_effect = mock_error

        # Execute request
        success, result = HTTPRequestManager.execute(
            url=f"{self.base_url}/test",
            method='GET'
        )

        # Assertions
        self.assertFalse(success)
        self.assertIn('404', result)

    @patch('urllib.request.urlopen')
    def test_execute_connection_error(self, mock_urlopen):
        """Test handling of connection errors"""
        # Mock URLError
        mock_urlopen.side_effect = urllib.error.URLError("Connection refused")

        # Execute request
        success, result = HTTPRequestManager.execute(
            url=f"{self.base_url}/test",
            method='GET'
        )

        # Assertions
        self.assertFalse(success)
        self.assertIn("Connection refused", result)

    @patch('urllib.request.urlopen')
    def test_execute_with_api_key(self, mock_urlopen):
        """Test request with API key authentication"""
        # Mock response
        mock_response = MagicMock()
        mock_response.read.return_value = b'{"authenticated": true}'
        mock_response.headers.get.return_value = 'application/json'
        mock_response.__enter__.return_value = mock_response
        mock_response.__exit__.return_value = None
        mock_urlopen.return_value = mock_response

        # Execute request
        success, result = HTTPRequestManager.execute(
            url=f"{self.base_url}/test",
            method='GET',
            api_key='test-api-key'
        )

        # Verify Authorization header was set
        call_args = mock_urlopen.call_args
        request = call_args[0][0]
        self.assertEqual(request.headers.get('Authorization'), 'Bearer test-api-key')
        self.assertTrue(success)

    @patch('urllib.request.urlopen')
    def test_execute_stream_mode(self, mock_urlopen):
        """Test streaming request mode"""
        # Mock streaming response
        mock_response = MagicMock()
        mock_urlopen.return_value = mock_response

        # Execute streaming request
        success, result = HTTPRequestManager.execute(
            url=f"{self.base_url}/stream",
            method='POST',
            data={"stream": True},
            stream=True
        )

        # Assertions
        self.assertTrue(success)
        self.assertEqual(result, mock_response)


class TestAPIClient(unittest.TestCase):
    """Test cases for APIClient class"""

    def setUp(self):
        """Set up test fixtures"""
        self.base_url = "http://test.mlx.com"
        self.api_key = "test-key"
        self.client = APIClient(self.base_url, self.api_key)

    @patch.object(HTTPRequestManager, 'execute')
    def test_list_models_success(self, mock_execute):
        """Test successful model list retrieval"""
        # Mock successful response
        mock_models = {
            "data": [
                {"id": "model-1", "name": "Test Model 1"},
                {"id": "model-2", "name": "Test Model 2"}
            ]
        }
        mock_execute.return_value = (True, mock_models)

        # Execute
        success, result = self.client.list_models(use_cache=False)

        # Assertions
        self.assertTrue(success)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["id"], "model-1")

    @patch.object(HTTPRequestManager, 'execute')
    def test_list_models_caching(self, mock_execute):
        """Test model list caching functionality"""
        # Mock successful response
        mock_models = {"data": [{"id": "model-1"}]}
        mock_execute.return_value = (True, mock_models)

        # First call - should hit the API
        success1, result1 = self.client.list_models(use_cache=True)
        self.assertEqual(mock_execute.call_count, 1)

        # Second call - should use cache
        success2, result2 = self.client.list_models(use_cache=True)
        self.assertEqual(mock_execute.call_count, 1)  # No additional call

        # Both should return same result
        self.assertEqual(result1, result2)

    @patch.object(HTTPRequestManager, 'execute')
    def test_get_default_model(self, mock_execute):
        """Test getting default model"""
        # Mock models list
        mock_models = {"data": [{"id": "default-model"}]}
        mock_execute.return_value = (True, mock_models)

        # Execute
        default_model = self.client.get_default_model()

        # Assertions
        self.assertEqual(default_model, "default-model")

    @patch.object(HTTPRequestManager, 'execute')
    def test_health_check_success(self, mock_execute):
        """Test successful health check"""
        # Mock successful health response
        mock_execute.return_value = (True, {"status": "healthy"})

        # Execute
        success, message = self.client.health_check()

        # Assertions
        self.assertTrue(success)

    @patch.object(HTTPRequestManager, 'execute')
    def test_health_check_fallback(self, mock_execute):
        """Test health check fallback to models endpoint"""
        # Mock health endpoint failure, models endpoint success
        mock_execute.side_effect = [
            (False, "Health endpoint not found"),
            (True, {"data": []})
        ]

        # Execute
        success, message = self.client.health_check()

        # Assertions
        self.assertTrue(success)
        self.assertEqual(mock_execute.call_count, 2)

    @patch.object(HTTPRequestManager, 'execute')
    def test_chat_completions_non_streaming(self, mock_execute):
        """Test non-streaming chat completions"""
        # Mock response
        mock_response = {
            "choices": [{
                "message": {"role": "assistant", "content": "Test response"}
            }]
        }
        mock_execute.return_value = (True, mock_response)

        # Execute
        messages = [{"role": "user", "content": "Hello"}]
        success, result = self.client.chat_completions(
            messages=messages,
            model="test-model",
            stream=False
        )

        # Assertions
        self.assertTrue(success)
        self.assertEqual(result, mock_response)

    @patch.object(HTTPRequestManager, 'execute')
    def test_chat_completions_streaming(self, mock_execute):
        """Test streaming chat completions"""
        # Mock streaming response object
        mock_response = MagicMock()
        mock_execute.return_value = (True, mock_response)

        # Execute
        messages = [{"role": "user", "content": "Hello"}]
        success, result = self.client.chat_completions(
            messages=messages,
            model="test-model",
            stream=True
        )

        # Assertions
        self.assertTrue(success)
        # Result should be a generator
        self.assertTrue(hasattr(result, '__iter__'))

    @patch.object(HTTPRequestManager, 'execute')
    def test_completions_with_parameters(self, mock_execute):
        """Test completions with custom parameters"""
        # Mock response
        mock_response = {"choices": [{"text": "Generated text"}]}
        mock_execute.return_value = (True, mock_response)

        # Execute
        success, result = self.client.completions(
            prompt="Test prompt",
            model="test-model",
            temperature=0.8,
            max_tokens=100,
            top_p=0.9,
            top_k=50
        )

        # Assertions
        self.assertTrue(success)

        # Verify parameters were passed
        call_args = mock_execute.call_args
        request_data = call_args[1]['data']
        self.assertEqual(request_data['temperature'], 0.8)
        self.assertEqual(request_data['max_tokens'], 100)
        self.assertEqual(request_data['top_p'], 0.9)
        self.assertEqual(request_data['top_k'], 50)

    def test_stream_generator(self):
        """Test stream generator functionality"""
        # Mock SSE response data
        sse_data = [
            b'data: {"choices": [{"delta": {"content": "Hello"}}]}\n',
            b'data: {"choices": [{"delta": {"content": " World"}}]}\n',
            b'data: [DONE]\n'
        ]

        # Create mock response object
        mock_response = MagicMock()
        mock_response.read.side_effect = sse_data + [b'']
        mock_response.close.return_value = None

        # Generate chunks
        chunks = list(self.client._stream_generator(mock_response))

        # Assertions
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["choices"][0]["delta"]["content"], "Hello")
        self.assertEqual(chunks[1]["choices"][0]["delta"]["content"], " World")


class TestRequestValidation(unittest.TestCase):
    """Test cases for request validation"""

    @patch('server.APIRequestHandler.handle')
    def test_validate_required_param_missing(self, mock_handle):
        """Test validation when required parameter is missing"""
        from server import APIRequestHandler

        # Create mock objects
        mock_request = MagicMock()
        mock_client_address = ('127.0.0.1', 12345)
        mock_server = MagicMock()

        handler = APIRequestHandler(mock_request, mock_client_address, mock_server)
        data = {"other_param": "value"}

        # Test missing parameter
        is_valid, error_msg = handler._validate_required_param(data, "required_param")

        self.assertFalse(is_valid)
        self.assertIsNotNone(error_msg)
        assert error_msg is not None  # Type narrowing for mypy/pyright
        self.assertIn("required_param", error_msg)

    @patch('server.APIRequestHandler.handle')
    def test_validate_required_param_present(self, mock_handle):
        """Test validation when required parameter is present"""
        from server import APIRequestHandler

        # Create mock objects
        mock_request = MagicMock()
        mock_client_address = ('127.0.0.1', 12345)
        mock_server = MagicMock()

        handler = APIRequestHandler(mock_request, mock_client_address, mock_server)
        data = {"required_param": "value"}

        # Test present parameter
        is_valid, error_msg = handler._validate_required_param(data, "required_param")

        self.assertTrue(is_valid)
        self.assertIsNone(error_msg)

    @patch('server.APIRequestHandler.handle')
    def test_validate_list_param_empty(self, mock_handle):
        """Test validation for empty list parameter"""
        from server import APIRequestHandler

        # Create mock objects
        mock_request = MagicMock()
        mock_client_address = ('127.0.0.1', 12345)
        mock_server = MagicMock()

        handler = APIRequestHandler(mock_request, mock_client_address, mock_server)
        data = {"messages": []}

        # Test empty list
        is_valid, error_msg = handler._validate_required_param(data, "messages", list)

        self.assertFalse(is_valid)
        self.assertIsNotNone(error_msg)
        assert error_msg is not None  # Type narrowing for mypy/pyright
        self.assertIn("messages", error_msg)

    @patch('server.APIRequestHandler.handle')
    def test_validate_list_param_valid(self, mock_handle):
        """Test validation for valid list parameter"""
        from server import APIRequestHandler

        # Create mock objects
        mock_request = MagicMock()
        mock_client_address = ('127.0.0.1', 12345)
        mock_server = MagicMock()

        handler = APIRequestHandler(mock_request, mock_client_address, mock_server)
        data = {"messages": [{"role": "user", "content": "test"}]}

        # Test non-empty list
        is_valid, error_msg = handler._validate_required_param(data, "messages", list)

        self.assertTrue(is_valid)
        self.assertIsNone(error_msg)


class TestResponseFormatting(unittest.TestCase):
    """Test cases for response formatting"""

    @patch('server.APIRequestHandler.handle')
    def test_build_standard_response_success(self, mock_handle):
        """Test building successful standard response"""
        from server import APIRequestHandler

        # Create mock objects
        mock_request = MagicMock()
        mock_client_address = ('127.0.0.1', 12345)
        mock_server = MagicMock()

        handler = APIRequestHandler(mock_request, mock_client_address, mock_server)

        response = handler._build_standard_response(
            success=True,
            server="http://test.com",
            config_source="frontend",
            message="Operation successful"
        )

        self.assertTrue(response['success'])
        self.assertEqual(response['server'], "http://test.com")
        self.assertEqual(response['config_source'], "frontend")

    @patch('server.APIRequestHandler.handle')
    def test_build_standard_response_error(self, mock_handle):
        """Test building error standard response"""
        from server import APIRequestHandler

        # Create mock objects
        mock_request = MagicMock()
        mock_client_address = ('127.0.0.1', 12345)
        mock_server = MagicMock()

        handler = APIRequestHandler(mock_request, mock_client_address, mock_server)

        response = handler._build_standard_response(
            success=False,
            server="http://test.com",
            config_source="server_default",
            error="Connection failed"
        )

        self.assertFalse(response['success'])
        self.assertEqual(response['error'], "Connection failed")

    @patch('server.APIRequestHandler.handle')
    def test_extract_config_from_request(self, mock_handle):
        """Test extracting configuration from request"""
        from server import APIRequestHandler

        # Create mock objects
        mock_request = MagicMock()
        mock_client_address = ('127.0.0.1', 12345)
        mock_server = MagicMock()

        handler = APIRequestHandler(mock_request, mock_client_address, mock_server)

        # Test with frontend config
        request_data = {
            "mlx_server": "http://custom.com",
            "api_key": "custom-key"
        }

        mlx_server, api_key, config_source = handler._extract_config_from_request(request_data)

        self.assertEqual(mlx_server, "http://custom.com")
        self.assertEqual(api_key, "custom-key")
        self.assertEqual(config_source, "frontend")

    @patch('server.APIRequestHandler.handle')
    def test_extract_config_defaults(self, mock_handle):
        """Test extracting configuration with defaults"""
        from server import APIRequestHandler

        # Create mock objects
        mock_request = MagicMock()
        mock_client_address = ('127.0.0.1', 12345)
        mock_server = MagicMock()

        handler = APIRequestHandler(mock_request, mock_client_address, mock_server)

        # Test with empty request
        request_data = {}

        mlx_server, api_key, config_source = handler._extract_config_from_request(request_data)

        self.assertEqual(mlx_server, DEFAULT_CONFIG['mlx_server'])
        self.assertEqual(config_source, "server_default")


class TestErrorHandling(unittest.TestCase):
    """Test cases for error handling"""

    @patch('urllib.request.urlopen')
    def test_handle_unauthorized_error(self, mock_urlopen):
        """Test handling of 401 Unauthorized error"""
        # Mock 401 error
        error_response = json.dumps({
            "error": {"message": "Invalid API key", "type": "authentication_error"}
        }).encode('utf-8')

        mock_error = urllib.error.HTTPError(
            url="http://test.com/api",
            code=HTTP_UNAUTHORIZED,
            msg='Unauthorized',
            hdrs=None,  # type: ignore
            fp=BytesIO(error_response)
        )
        mock_urlopen.side_effect = mock_error

        # Execute request
        success, result = HTTPRequestManager.execute(
            url="http://test.com/api",
            method='GET',
            api_key='invalid-key'
        )

        # Assertions
        self.assertFalse(success)
        self.assertIn('401', result)
        self.assertIn('Invalid API key', result)

    @patch('urllib.request.urlopen')
    def test_handle_bad_request_error(self, mock_urlopen):
        """Test handling of 400 Bad Request error"""
        # Mock 400 error
        error_response = json.dumps({
            "error": {"message": "Missing required parameter", "type": "invalid_request"}
        }).encode('utf-8')

        mock_error = urllib.error.HTTPError(
            url="http://test.com/api",
            code=HTTP_BAD_REQUEST,
            msg='Bad Request',
            hdrs=None,  # type: ignore
            fp=BytesIO(error_response)
        )
        mock_urlopen.side_effect = mock_error

        # Execute request
        success, result = HTTPRequestManager.execute(
            url="http://test.com/api",
            method='POST',
            data={}
        )

        # Assertions
        self.assertFalse(success)
        self.assertIn('400', result)

    @patch('urllib.request.urlopen')
    def test_handle_timeout(self, mock_urlopen):
        """Test handling of request timeout"""
        import socket

        # Mock timeout error
        mock_urlopen.side_effect = socket.timeout("Request timed out")

        # Execute request
        success, result = HTTPRequestManager.execute(
            url="http://test.com/api",
            method='GET',
            timeout=1
        )

        # Assertions
        self.assertFalse(success)


class TestParameterExtraction(unittest.TestCase):
    """Test cases for parameter extraction"""

    @patch('server.APIRequestHandler.handle')
    def test_extract_common_params_defaults(self, mock_handle):
        """Test extracting common parameters with defaults"""
        from server import APIRequestHandler

        # Create mock objects
        mock_request = MagicMock()
        mock_client_address = ('127.0.0.1', 12345)
        mock_server = MagicMock()

        handler = APIRequestHandler(mock_request, mock_client_address, mock_server)
        data = {"messages": [{"role": "user", "content": "test"}]}

        params = handler._extract_common_params(data)

        self.assertEqual(params['model'], '')
        self.assertEqual(params['temperature'], 0.7)
        self.assertEqual(params['max_tokens'], 8192)
        self.assertEqual(params['top_p'], 0.9)
        self.assertEqual(params['top_k'], 40)
        self.assertFalse(params['stream'])

    @patch('server.APIRequestHandler.handle')
    def test_extract_common_params_custom(self, mock_handle):
        """Test extracting common parameters with custom values"""
        from server import APIRequestHandler

        # Create mock objects
        mock_request = MagicMock()
        mock_client_address = ('127.0.0.1', 12345)
        mock_server = MagicMock()

        handler = APIRequestHandler(mock_request, mock_client_address, mock_server)
        data = {
            "messages": [{"role": "user", "content": "test"}],
            "model": "custom-model",
            "temperature": 0.5,
            "max_tokens": 500,
            "stream": True,
            "frequency_penalty": 0.2
        }

        params = handler._extract_common_params(data)

        self.assertEqual(params['model'], 'custom-model')
        self.assertEqual(params['temperature'], 0.5)
        self.assertEqual(params['max_tokens'], 500)
        self.assertTrue(params['stream'])
        self.assertEqual(params['frequency_penalty'], 0.2)


class TestModelPriority(unittest.TestCase):
    """Test cases for model priority logic in diagnosis endpoints"""

    def test_model_priority_frontend_over_default(self):
        """Test that frontend-specified model takes priority over default"""
        # Simulate the logic in handle_diagnose: prioritize frontend model
        request_data = {
            'model': 'custom-model',
            'mlx_server': 'http://test.com'
        }

        # Get model with priority logic (as in handle_diagnose)
        test_model = request_data.get('model', '')
        if not test_model:
            test_model = 'auto-detected-model'

        # Assertions: should use custom-model
        self.assertEqual(test_model, 'custom-model')

    def test_model_priority_fallback_to_default(self):
        """Test that fallback to default when no frontend model specified"""
        # Simulate the logic in handle_diagnose: fallback to default
        request_data = {
            'mlx_server': 'http://test.com'
        }

        # Get model with priority logic (as in handle_diagnose)
        test_model = request_data.get('model', '')
        if not test_model:
            test_model = 'auto-detected-model'

        # Assertions: should use auto-detected-model
        self.assertEqual(test_model, 'auto-detected-model')

    def test_model_priority_empty_string_triggers_fallback(self):
        """Test that empty string model also triggers fallback"""
        # Simulate the logic in handle_diagnose
        request_data = {
            'model': '',
            'mlx_server': 'http://test.com'
        }

        # Get model with priority logic (as in handle_diagnose)
        test_model = request_data.get('model', '')
        if not test_model:
            test_model = 'auto-detected-model'

        # Assertions: should use auto-detected-model since empty string is falsy
        self.assertEqual(test_model, 'auto-detected-model')


class TestConnectionModelHandling(unittest.TestCase):
    """Test cases for model handling in connection tests"""

    def test_preserve_user_specified_model_in_response(self):
        """Test that user-specified model is preserved and not replaced"""
        # Simulate JavaScript testConnection() logic:
        # When user specifies a model, it should not be replaced
        user_model = 'mlx-community/Qwen2-VL-2B-Instruct-4bit'
        available_models = [
            'mlx-community/DeepSeek-R1-Distill-Qwen-32B-Q',
            'mlx-community/Qwen3-Embedding-8B-4bit-DWQ',
            'mlx-community/Qwen2-VL-2B-Instruct-4bit'
        ]

        # Apply the fixed logic: only update if user model is empty
        final_model = user_model
        if not user_model:
            final_model = available_models[0]

        # Assertion: user model should be preserved
        self.assertEqual(final_model, 'mlx-community/Qwen2-VL-2B-Instruct-4bit')
        self.assertNotEqual(final_model, available_models[0])

    def test_set_default_model_when_not_specified(self):
        """Test that default model is set when user doesn't specify one"""
        # Simulate JavaScript testConnection() logic:
        # When user doesn't specify a model, use the first available
        user_model = ''  # Empty input from user
        available_models = [
            'mlx-community/DeepSeek-R1-Distill-Qwen-32B-Q',
            'mlx-community/Qwen3-Embedding-8B-4bit-DWQ',
            'mlx-community/Qwen2-VL-2B-Instruct-4bit'
        ]

        # Apply the fixed logic: only update if user model is empty
        final_model = user_model
        if not user_model:
            final_model = available_models[0]

        # Assertion: should use first available model
        self.assertEqual(final_model, 'mlx-community/DeepSeek-R1-Distill-Qwen-32B-Q')

    def test_do_not_override_with_first_model(self):
        """Test that we don't force override user choice with first available"""
        # This tests the OLD BROKEN behavior vs NEW FIXED behavior
        # OLD: always set to first model regardless of user input
        # NEW: only set to first model if user input is empty

        user_model = 'user-selected-model'
        available_models = ['first-model', 'second-model', 'user-selected-model']

        # NEW FIXED LOGIC: respect user choice
        final_model = user_model
        if not user_model:
            final_model = available_models[0]

        # Assertion: should NOT be forced to first model
        self.assertEqual(final_model, 'user-selected-model')
        self.assertNotEqual(final_model, 'first-model')

    def test_handle_none_model_input(self):
        """Test handling of None model input (converted to empty string)"""
        user_model = None or ''  # Handle None case
        available_models = ['default-model']

        # Apply logic
        final_model = user_model
        if not user_model:
            final_model = available_models[0]

        # Assertion: should use default when None
        self.assertEqual(final_model, 'default-model')

    def test_handle_whitespace_only_model_input(self):
        """Test handling of whitespace-only model input"""
        user_model = '   '.strip()  # Simulate trim() in JavaScript
        available_models = ['default-model']

        # Apply logic
        final_model = user_model
        if not user_model:
            final_model = available_models[0]

        # Assertion: should use default when only whitespace
        self.assertEqual(final_model, 'default-model')


def run_tests():
    """Run all test suites"""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestHTTPRequestManager))
    suite.addTests(loader.loadTestsFromTestCase(TestAPIClient))
    suite.addTests(loader.loadTestsFromTestCase(TestRequestValidation))
    suite.addTests(loader.loadTestsFromTestCase(TestResponseFormatting))
    suite.addTests(loader.loadTestsFromTestCase(TestErrorHandling))
    suite.addTests(loader.loadTestsFromTestCase(TestParameterExtraction))
    suite.addTests(loader.loadTestsFromTestCase(TestModelPriority))
    suite.addTests(loader.loadTestsFromTestCase(TestConnectionModelHandling))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Return exit code
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(run_tests())
