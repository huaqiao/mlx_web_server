#!/usr/bin/env python3
"""
MLX Web Server - Standard API Version

Author: Huaqiao Long
Version: 1.0

An HTTP-based web server providing OpenAI-compatible API interface
for interacting with MLX model servers. Supports both streaming and
non-streaming responses with a complete web chat interface.

Main Features:
- Standard OpenAI API endpoints: /v1/chat/completions, /v1/completions
- Model management: /v1/models
- Health check: /health
- Web chat interface: /
- Streaming and non-streaming response support
- Think process visualization (<think> tags)
- Multi-turn conversation context management

System Architecture (Three-tier):
┌─────────────────────────────────────────────────────────┐
│                  Browser/Client                          │
└────────────────────┬────────────────────────────────────┘
                     │ HTTP Request/Response
                     ↓
┌─────────────────────────────────────────────────────────┐
│         APIRequestHandler (Web Layer)                    │
│  Responsibilities: HTTP request handling, parameter      │
│  validation, response formatting, CORS handling          │
└────────────────────┬────────────────────────────────────┘
                     │ Business method calls
                     ↓
┌─────────────────────────────────────────────────────────┐
│           APIClient (Business Logic Layer)               │
│  Responsibilities: API encapsulation, request building,  │
│  response parsing, streaming data processing, caching    │
└────────────────────┬────────────────────────────────────┘
                     │ HTTP request delegation
                     ↓
┌─────────────────────────────────────────────────────────┐
│       HTTPRequestManager (Network Layer)                 │
│  Responsibilities: HTTP request sending, header          │
│  management, error handling, logging                     │
└────────────────────┬────────────────────────────────────┘
                     │ HTTP request
                     ↓
┌─────────────────────────────────────────────────────────┐
│                  MLX Backend Server                      │
└─────────────────────────────────────────────────────────┘

Design Principles:
1. Single Responsibility: Each class handles one layer of functionality
2. Dependency Inversion: Upper layers depend on lower layers, not vice versa
3. Unified Entry: All HTTP requests must go through HTTPRequestManager
4. Clear Boundaries: Clear interfaces between layers

Version: 1.0
Date: 2025-10-23
"""

from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import urllib.request
import urllib.error
from datetime import datetime, timedelta
import logging
import sys
import argparse
from typing import Tuple, Optional, Dict, Any, List, Generator

# Import i18n module
try:
    from i18n import t, set_language, get_translations_json, get_language
except ImportError:
    # Fallback if i18n module is not available
    def t(key: str, **kwargs) -> str:
        return key
    def set_language(language: str) -> None:
        pass
    def get_translations_json(language: Optional[str] = None) -> Dict[str, str]:
        return {}
    def get_language() -> str:
        return 'en-US'

# ============================================================================
# Constants Definition
# ============================================================================

# ─── Version Information ─────────────────────────────────────────────────────
VERSION = "1.0"                              # Service version
USER_AGENT = f"MLX-API-Server/{VERSION}"     # HTTP request User-Agent

# ─── Network Configuration ───────────────────────────────────────────────────
DEFAULT_HOST = '0.0.0.0'                     # Default binding host address
DEFAULT_PORT = 8080                          # Default binding port
DEFAULT_MLX_SERVER = 'http://127.0.0.1:8002' # Default MLX server address

# ─── Logging Configuration ───────────────────────────────────────────────────
LOG_FILE_PATH = '/tmp/mlx_web_server.log'   # Log file path

# ─── HTTP Status Codes ───────────────────────────────────────────────────────
HTTP_OK = 200                                # Success
HTTP_UNAUTHORIZED = 401                      # Unauthorized (authentication failed)
HTTP_BAD_REQUEST = 400                       # Bad request
HTTP_NOT_FOUND = 404                         # Not found
HTTP_INTERNAL_ERROR = 500                    # Internal server error
HTTP_SERVICE_UNAVAILABLE = 503               # Service unavailable

# ─── Timeout Configuration ───────────────────────────────────────────────────
REQUEST_TIMEOUT_SEC = 120                    # Normal request timeout (seconds)
STREAM_READ_TIMEOUT_SEC = 60                 # Streaming read timeout (seconds)
HEALTH_CHECK_TIMEOUT_SEC = 5                 # Health check timeout (seconds)

# ─── Cache Configuration ─────────────────────────────────────────────────────
MODELS_CACHE_MINUTES = 5                     # Model list cache time (minutes)

# ─── File Configuration ──────────────────────────────────────────────────────
MAX_FILE_SIZE_MB = 100                       # Maximum file upload size (MB)

# ─── Streaming Configuration ─────────────────────────────────────────────────
STREAM_CHUNK_SIZE = 1024                     # Streaming read chunk size (bytes)

# ─── Model Parameter Defaults ────────────────────────────────────────────────
DEFAULT_TEMPERATURE = 0.7                    # Default temperature parameter
DEFAULT_TOP_P = 0.9                          # Default top_p value
DEFAULT_TOP_K = 40                           # Default top_k value
DEFAULT_MAX_TOKENS = 8192                    # Default maximum tokens

# ─── Model Parameter Range Limits ────────────────────────────────────────────
TEMPERATURE_MIN = 0.0                        # Temperature minimum value
TEMPERATURE_MAX = 2.0                        # Temperature maximum value
TEMPERATURE_STEP = 0.1                       # Temperature step size
TOP_P_MIN = 0.0                              # top_p minimum value
TOP_P_MAX = 1.0                              # top_p maximum value
TOP_P_STEP = 0.05                            # top_p step size
TOP_K_MIN = 0                                # top_k minimum value
TOP_K_MAX = 100                              # top_k maximum value
TOP_K_STEP = 1                               # top_k step size
MAX_TOKENS_MIN = 1                           # Maximum tokens minimum value
MAX_TOKENS_MAX = 8192                        # Maximum tokens maximum value

# ─── UI Interaction Configuration ────────────────────────────────────────────
UI_STATE_RESET_DELAY_MS = 200                # UI state reset delay (milliseconds)
UI_STATUS_CLEAR_DELAY_MS = 1500              # Status bar auto-clear delay (milliseconds)
UI_SCROLL_DELAY_MS = 50                      # Scroll delay (milliseconds)
UI_RETRY_DELAY_MS = 1000                     # Retry delay base (milliseconds)
UI_REQUEST_TIMEOUT_MS = 30000                # UI request timeout (milliseconds, 30 seconds)
UI_MAX_RETRIES = 3                           # UI request maximum retry count

# ============================================================================
# Logging Configuration
# ============================================================================
log_handlers = [
    logging.StreamHandler(sys.stdout),
    logging.FileHandler(LOG_FILE_PATH, encoding='utf-8')
]

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=log_handlers
)
logger = logging.getLogger(__name__)

# ============================================================================
# Default Configuration
# ============================================================================
DEFAULT_CONFIG = {
    'mlx_server': DEFAULT_MLX_SERVER,        # MLX server address
    'model_name': '',                        # Model name, empty to auto-detect
    'api_key': '',                           # API key, empty to disable authentication
    'host': DEFAULT_HOST,                    # Bind host address
    'port': DEFAULT_PORT,                    # Bind port
    'debug': False,                          # Debug mode
}

# ============================================================================
# Unified HTTP Request Manager (Network Transport Layer)
# ============================================================================
class HTTPRequestManager:
    """
    Unified HTTP Request Manager - Network Transport Layer

    Responsibilities:
    - Handle actual sending and receiving of all HTTP requests
    - Manage request headers, authentication, timeout and other network layer parameters
    - Handle network errors uniformly (connection failures, timeouts, HTTP errors, etc.)
    - Log network requests uniformly
    - Support both streaming and non-streaming response modes

    Note: This is the lowest-level network component and should not contain any business logic
    """

    @staticmethod
    def execute(
        url: str,
        method: str = 'GET',
        data: Optional[Dict] = None,
        headers: Optional[Dict] = None,
        api_key: Optional[str] = None,
        timeout: int = REQUEST_TIMEOUT_SEC,
        stream: bool = False
    ) -> Tuple[bool, Any]:
        """
        Execute HTTP request (unified entry point)

        Args:
            url: Request URL
            method: HTTP method (GET/POST/etc.)
            data: Request data dictionary
            headers: Custom request headers
            api_key: API key (optional)
            timeout: Timeout in seconds
            stream: Whether this is a streaming request

        Returns:
            Tuple[bool, Any]:
                - On success: (True, response_data/response_object)
                - On failure: (False, error_message)
        """
        try:
            # Build default headers
            default_headers = {
                'Content-Type': 'application/json; charset=utf-8',
                'Accept': 'text/event-stream' if stream else 'application/json',
                'User-Agent': USER_AGENT
            }

            # Merge custom headers
            if headers:
                default_headers.update(headers)

            # Add authentication header
            if api_key:
                default_headers['Authorization'] = f'Bearer {api_key}'

            # Build request body
            request_body = None
            if data:
                request_body = json.dumps(data, ensure_ascii=False).encode('utf-8')
                if DEFAULT_CONFIG['debug']:
                    logger.debug(f"Request to {url}: {json.dumps(data, indent=2)}")

            # Create request
            req = urllib.request.Request(url, data=request_body, headers=default_headers, method=method)

            # Send request
            if stream:
                response = urllib.request.urlopen(req, timeout=timeout)
                logger.info(f"Stream request successful: {method} {url}")
                return True, response

            with urllib.request.urlopen(req, timeout=timeout) as response:
                response_data = response.read().decode('utf-8')
                result = json.loads(response_data) if 'application/json' in response.headers.get('Content-Type', '') else response_data
                logger.info(f"Request successful: {method} {url}")
                return True, result

        except urllib.error.HTTPError as e:
            error_msg = HTTPRequestManager._parse_http_error(e)
            logger.error(f"HTTP {e.code} error for {url}: {error_msg}")
            return False, f"HTTP {e.code}: {error_msg}"
        except urllib.error.URLError as e:
            logger.error(f"URL error for {url}: {e.reason}")
            return False, t('connection_failed', reason=str(e.reason))
        except Exception as e:
            logger.error(f"Unexpected error for {url}: {type(e).__name__}: {e}")
            return False, t('request_exception', type=type(e).__name__, error=str(e))

    @staticmethod
    def _parse_http_error(error: urllib.error.HTTPError) -> str:
        """
        Parse HTTP error response

        Args:
            error: HTTP error object

        Returns:
            Error message string
        """
        try:
            error_body = error.read().decode('utf-8', errors='replace')
            error_data = json.loads(error_body)
            return error_data.get('error', {}).get('message', str(error))
        except (json.JSONDecodeError, AttributeError, Exception):
            return str(error)

# ============================================================================
# API Client Class (Business Logic Layer)
# ============================================================================
class APIClient:
    """
    API Client for MLX Server - Business Logic Layer

    Responsibilities:
    - Encapsulate business logic for communicating with MLX server
    - Provide OpenAI-compatible API interfaces (chat_completions, completions, etc.)
    - Manage model list cache
    - Handle request parameter construction and validation
    - Convert business data to HTTP request format
    - Parse HTTP responses and convert to business data
    - Provide generator wrapper for streaming data

    Dependencies:
    - HTTPRequestManager: Used to send HTTP requests

    Users:
    - APIRequestHandler: Web server uses this client to communicate with MLX server

    Attributes:
        base_url (str): MLX server base URL
        api_key (str): API key (optional)
        chat_completions_url (str): Chat Completions endpoint
        completions_url (str): Completions endpoint
        models_url (str): Models endpoint
        health_url (str): Health endpoint
        _models_cache (Optional[List]): Model list cache
        _models_cache_time (Optional[datetime]): Cache timestamp
    """

    def __init__(self, base_url: str, api_key: Optional[str] = None):
        """
        Initialize API client

        Args:
            base_url: Base URL of MLX server
            api_key: API key, provide if authentication is required
        """
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.chat_completions_url = f"{self.base_url}/v1/chat/completions"
        self.completions_url = f"{self.base_url}/v1/completions"
        self.models_url = f"{self.base_url}/v1/models"
        self.health_url = f"{self.base_url}/health"
        self._models_cache: Optional[List] = None
        self._models_cache_time: Optional[datetime] = None

        logger.info(f"APIClient initialized with base_url: {self.base_url}")

    def _get_model_or_default(self, model: Optional[str]) -> str:
        """
        Get model name or use default model

        Args:
            model: Model name (optional)

        Returns:
            Model name string
        """
        if not model:
            model = DEFAULT_CONFIG['model_name'] or self.get_default_model()
            if model:
                logger.info(f"Using auto-detected model: {model}")
        return model

    def _build_request_data(self, base_params: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """
        Build complete request data combining base parameters with optional parameters

        Args:
            base_params: Base request parameters
            **kwargs: Optional parameters (frequency_penalty, presence_penalty, etc.)

        Returns:
            Complete request data dictionary
        """
        request_data = base_params.copy()
        # Note: top_k is already in base_params, no need to add from kwargs
        for key in ['frequency_penalty', 'presence_penalty', 'stop', 'n', 'echo']:
            if key in kwargs and kwargs[key] is not None:
                request_data[key] = kwargs[key]
        return request_data

    def _make_request(self, url: str, method: str = 'GET', data: Optional[Dict] = None,
                     timeout: int = REQUEST_TIMEOUT_SEC, stream: bool = False) -> Tuple[bool, Any]:
        """
        Delegate HTTP request execution to HTTPRequestManager

        Args:
            url: Request URL
            method: HTTP method (GET/POST/etc.)
            data: Request data
            timeout: Timeout in seconds
            stream: Whether this is a streaming request

        Returns:
            Tuple of (success, result/error)
        """
        return HTTPRequestManager.execute(
            url=url,
            method=method,
            data=data,
            headers=None,
            api_key=self.api_key,
            timeout=timeout,
            stream=stream
        )

    def chat_completions(self, messages: List[Dict[str, str]], model: Optional[str] = None,
                        temperature: float = DEFAULT_TEMPERATURE, max_tokens: int = DEFAULT_MAX_TOKENS,
                        top_p: float = DEFAULT_TOP_P, top_k: int = DEFAULT_TOP_K, stream: bool = False, **kwargs) -> Tuple[bool, Any]:
        """
        Chat Completions API (OpenAI-compatible)

        Args:
            messages: List of conversation messages, each containing role and content
            model: Model name (optional, defaults to configured model)
            temperature: Temperature parameter controlling randomness (0-2)
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            stream: Whether to use streaming output
            **kwargs: Other optional parameters (frequency_penalty, etc.)

        Returns:
            Tuple[bool, Any]: (success status, response data/generator/error message)
        """
        model = self._get_model_or_default(model)
        request_data = self._build_request_data({
            'messages': messages,
            'model': model,
            'temperature': temperature,
            'max_tokens': max_tokens,
            'top_p': top_p,
            'top_k': top_k,
            'stream': stream
        }, **kwargs)
        return self._execute_request(self.chat_completions_url, request_data, stream)

    def completions(self, prompt: str, model: Optional[str] = None, temperature: float = DEFAULT_TEMPERATURE,
                   max_tokens: int = DEFAULT_MAX_TOKENS, top_p: float = DEFAULT_TOP_P, top_k: int = DEFAULT_TOP_K,
                   stream: bool = False, **kwargs) -> Tuple[bool, Any]:
        """
        Completions API (OpenAI-compatible)

        Args:
            prompt: Prompt text
            model: Model name (optional, defaults to configured model)
            temperature: Temperature parameter controlling randomness (0-2)
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            stream: Whether to use streaming output
            **kwargs: Other optional parameters (echo, etc.)

        Returns:
            Tuple[bool, Any]: (success status, response data/generator/error message)
        """
        model = self._get_model_or_default(model)
        request_data = self._build_request_data({
            'prompt': prompt,
            'model': model,
            'temperature': temperature,
            'max_tokens': max_tokens,
            'top_p': top_p,
            'top_k': top_k,
            'stream': stream
        }, **kwargs)
        return self._execute_request(self.completions_url, request_data, stream)

    def _execute_request(self, url: str, request_data: Dict[str, Any], stream: bool) -> Tuple[bool, Any]:
        """
        Execute API request and wrap as generator for streaming responses

        Args:
            url: API endpoint URL
            request_data: Request data
            stream: Whether to use streaming mode

        Returns:
            Tuple of (success, result/generator/error)
        """
        success, result = self._make_request(url, method='POST', data=request_data, stream=stream)
        if not success:
            return False, result
        return (True, self._stream_generator(result)) if stream else (True, result)

    def _stream_generator(self, response_obj) -> Generator[Dict, None, None]:
        """
        Generate data chunks from Server-Sent Events (SSE) response object

        Args:
            response_obj: HTTP response object with streaming data

        Yields:
            Parsed JSON data chunks
        """
        buffer = b''
        chunk_count = 0
        try:
            while True:
                chunk = response_obj.read(STREAM_CHUNK_SIZE)
                if not chunk:
                    logger.info(f"Stream completed: {chunk_count} chunks")
                    break
                buffer += chunk
                while b'\n' in buffer:
                    line_bytes, buffer = buffer.split(b'\n', 1)
                    line = line_bytes.decode('utf-8', errors='replace').strip()
                    if not line.startswith('data: '):
                        continue
                    data_str = line[6:]
                    if data_str == '[DONE]':
                        logger.info(f"Stream finished with [DONE] after {chunk_count} chunks")
                        return
                    try:
                        chunk_count += 1
                        yield json.loads(data_str)
                    except json.JSONDecodeError as e:
                        logger.warning(f"Failed to parse JSON chunk: {e}")
        except Exception as e:
            logger.error(f"Stream error after {chunk_count} chunks: {e}")
        finally:
            try:
                response_obj.close()
            except Exception as e:
                logger.debug(f"Error closing response object: {e}")

    def list_models(self, use_cache: bool = True) -> Tuple[bool, Any]:
        """
        Get list of available models with caching support

        Args:
            use_cache: Whether to use cached results

        Returns:
            Tuple of (success, models_list/error)
        """
        if use_cache and self._models_cache and self._models_cache_time:
            if datetime.now() - self._models_cache_time < timedelta(minutes=MODELS_CACHE_MINUTES):
                logger.debug("Returning cached models list")
                return True, self._models_cache

        logger.info("Fetching models list from server")
        success, result = self._make_request(self.models_url, method='GET')
        if success:
            self._models_cache = result.get('data', result) if isinstance(result, dict) else result
            self._models_cache_time = datetime.now()
            model_count = len(self._models_cache) if isinstance(self._models_cache, list) else 0
            logger.info(f"Successfully fetched {model_count} models")
            return True, self._models_cache
        return False, result

    def get_default_model(self) -> str:
        """
        Get first available model as default

        Returns:
            Model ID string, empty if no models available
        """
        success, models = self.list_models()
        if success and isinstance(models, list) and models:
            first_model = models[0]
            model_id = first_model.get('id', str(first_model)) if isinstance(first_model, dict) else str(first_model)
            logger.info(f"Default model: {model_id}")
            return model_id
        logger.warning("No models available")
        return ''

    def health_check(self) -> Tuple[bool, str]:
        """
        Perform health check on MLX server

        Tries health endpoint first, falls back to models endpoint on failure

        Returns:
            Tuple of (success, status_message)
        """
        logger.info("Performing health check")
        success, result = self._make_request(self.health_url, method='GET', timeout=HEALTH_CHECK_TIMEOUT_SEC)
        if success:
            logger.info("Health check passed")
            return True, t('server_healthy')
        logger.info("Trying models endpoint as fallback")
        success, result = self._make_request(self.models_url, method='GET', timeout=HEALTH_CHECK_TIMEOUT_SEC)
        if success:
            logger.info("Health check passed via models endpoint")
            return True, t('endpoint_accessible')
        logger.error(f"Health check failed: {result}")
        return False, result

    def test_endpoint(self, url: str, method: str = 'GET', data: Optional[Dict] = None,
                     timeout: int = HEALTH_CHECK_TIMEOUT_SEC) -> Tuple[bool, str]:
        """
        Test endpoint accessibility

        Args:
            url: Endpoint URL to test
            method: HTTP method
            data: Request data (optional)
            timeout: Timeout in seconds

        Returns:
            Tuple of (success, message)
        """
        logger.debug(f"Testing endpoint: {method} {url}")
        success, result = self._make_request(url, method=method, data=data, timeout=timeout, stream=False)
        return (True, t('endpoint_accessible')) if success else (False, str(result))

# ============================================================================
# HTTP Request Handler Class (Web Service Layer)
# ============================================================================
class APIRequestHandler(BaseHTTPRequestHandler):
    """
    HTTP Request Handler - Web Service Layer

    Responsibilities:
    - Receive and parse HTTP requests from browser/client
    - Validate request parameter validity
    - Call APIClient for business interaction with MLX server
    - Format response data and return to client
    - Handle web layer concerns like CORS, error responses, etc.
    - Provide static resource serving for web chat interface

    Dependencies:
    - APIClient: Used for communication with MLX server

    Handled endpoints:
    - GET /: Provide Web chat interface
    - GET /v1/models: Get model list
    - POST /v1/chat/completions: Chat Completions API
    - POST /v1/completions: Completions API
    - GET /health: Health check
    - POST /api/test: Test connection
    - POST /api/diagnose: Diagnose server
    - GET /api/config: Get configuration information
    """

    def do_OPTIONS(self):
        """
        Handle CORS preflight requests

        Responds to OPTIONS requests with appropriate CORS headers
        """
        self.send_response(HTTP_OK)
        self._set_cors_headers()
        self.end_headers()

    def do_GET(self):
        """Handle GET requests"""
        if self.path == '/' or self.path == '/index.html':
            self.serve_html()  # Serve the HTML interface
        elif self.path == '/v1/models':
            self.handle_list_models()
        elif self.path == '/health':
            self.handle_health()
        elif self.path == '/api/config':
            self.handle_get_config()
        elif self.path == '/favicon.ico' or self.path.startswith('/favicon.ico?'):
            self.handle_favicon()  # Handle favicon request (with or without query params)
        else:
            self._send_error_response("Not Found", HTTP_NOT_FOUND, "not_found")

    def do_POST(self):
        """Handle POST requests"""
        if self.path == '/v1/chat/completions':
            self.handle_chat_completions()  # Handle chat completions request
        elif self.path == '/v1/completions':
            self.handle_completions()  # Handle completions request
        elif self.path == '/api/test':
            self.handle_test_connection()  # Handle test connection request
        elif self.path == '/api/diagnose':
            self.handle_diagnose()  # Handle diagnostics request
        else:
            self._send_error_response("Not Found", HTTP_NOT_FOUND, "not_found")

    def _set_cors_headers(self):
        """
        Set CORS (Cross-Origin Resource Sharing) headers

        Allows cross-origin requests from any domain
        """
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type, Authorization')

    def _read_request_body(self, allow_empty: bool = False) -> Tuple[Optional[Dict], Optional[str]]:
        """
        Read and parse JSON request body

        Args:
            allow_empty: Whether to allow empty request body

        Returns:
            Tuple of (parsed_data, error_message)
        """
        try:
            content_length = int(self.headers.get('Content-Length', 0))
            if content_length == 0:
                return ({}, None) if allow_empty else (None, t('request_body_empty'))
            body = self.rfile.read(content_length).decode('utf-8')
            data = json.loads(body)
            return data, None
        except json.JSONDecodeError as e:
            return None, t('json_parse_error', error=str(e))
        except Exception as e:
            return None, t('read_request_error', error=str(e))

    def _extract_config_from_request(self, request_data: Dict[str, Any]) -> Tuple[str, str, str]:
        """
        Extract configuration parameters from request

        Args:
            request_data: Request data dictionary

        Returns:
            Tuple of (mlx_server, api_key, config_source)
        """
        mlx_server = request_data.get('mlx_server') or DEFAULT_CONFIG['mlx_server']
        api_key = request_data.get('api_key') or DEFAULT_CONFIG.get('api_key', '')
        config_source = 'frontend' if request_data.get('mlx_server') else 'server_default'
        return mlx_server, api_key, config_source

    def _build_standard_response(self, success: bool, server: str, config_source: str,
                                  message: Optional[str] = None, error: Optional[str] = None,
                                  **extra_fields) -> Dict[str, Any]:
        """
        Build standard response format

        Args:
            success: Success status
            server: Server address
            config_source: Configuration source
            message: Success message (optional)
            error: Error message (optional)
            **extra_fields: Additional fields to include

        Returns:
            Response dictionary
        """
        response = {'success': success, 'server': server, 'config_source': config_source,
                    'timestamp': datetime.now().isoformat()}
        if message:
            response['message'] = message
        if error:
            response['error'] = error
        response.update(extra_fields)
        return response

    def _send_json_response(self, data, status_code=HTTP_OK):
        """
        Send JSON response to client

        Args:
            data: Data to serialize as JSON
            status_code: HTTP status code
        """
        try:
            response_bytes = json.dumps(data, ensure_ascii=False, indent=2).encode('utf-8')
            self.send_response(status_code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(response_bytes)))
            self._set_cors_headers()
            self.end_headers()
            self.wfile.write(response_bytes)
        except Exception as e:
            logger.error(f"Failed to send JSON response: {e}")

    def _send_error_response(self, message, status_code=HTTP_INTERNAL_ERROR, error_type="internal_error"):
        """
        Send standard error response

        Args:
            message: Error message
            status_code: HTTP status code
            error_type: Error type identifier
        """
        self._send_json_response({
            "error": {"message": message, "type": error_type, "code": status_code}
        }, status_code)

    def _validate_required_param(self, data: Dict[str, Any], param_name: str,
                                expected_type: Optional[type] = None) -> Tuple[bool, Optional[str]]:
        """
        Validate required parameter

        Args:
            data: Request data
            param_name: Parameter name to validate
            expected_type: Expected type (list for non-empty array validation)

        Returns:
            Tuple of (is_valid, error_message)
        """
        if param_name not in data:
            return False, t('missing_parameter', param=param_name)
        if expected_type == list and (not isinstance(data[param_name], list) or not data[param_name]):
            return False, t('invalid_parameter_type', param=param_name, expected=t('non_empty_array'))
        return True, None

    def _extract_common_params(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract common generation parameters from request

        Args:
            data: Request data

        Returns:
            Dictionary of generation parameters
        """
        params = {
            'model': data.get('model', ''),
            'temperature': data.get('temperature', DEFAULT_TEMPERATURE),
            'max_tokens': data.get('max_tokens', DEFAULT_MAX_TOKENS),
            'top_p': data.get('top_p', DEFAULT_TOP_P),
            'top_k': data.get('top_k', DEFAULT_TOP_K),
            'stream': data.get('stream', False),
        }
        # Add other optional parameters
        for key in ['frequency_penalty', 'presence_penalty', 'stop', 'n', 'echo']:
            if key in data:
                params[key] = data[key]
        return params

    def _handle_completion_request(self, endpoint_type):
        """
        Unified handling for completion requests (chat or text)

        Args:
            endpoint_type: 'chat' or 'completions'
        """
        logger.info(f"Request: POST {self.path}")
        data, error = self._read_request_body()
        if error or data is None:
            logger.error(f"Request failed: POST {self.path} - {error or t('request_body_empty')}")
            return self._send_error_response(error or t('request_body_empty'), HTTP_BAD_REQUEST, t('error_type_invalid_request'))

        # Validate required parameters based on type
        if endpoint_type == 'chat':
            valid, error_msg = self._validate_required_param(data, 'messages', list)
            if valid:
                messages = data['messages']
                recent_roles = [msg.get('role', 'unknown') for msg in messages[-3:] if isinstance(msg, dict)]
                logger.info(f"Chat request: {len(messages)} messages total, recent roles: {' → '.join(recent_roles)}")
        else:  # completions
            valid, error_msg = self._validate_required_param(data, 'prompt')

        if not valid:
            logger.error(f"Request failed: POST {self.path} - {error_msg}")
            return self._send_error_response(error_msg, HTTP_BAD_REQUEST, t('error_type_invalid_request'))

        # Extract configuration (prioritize frontend settings)
        mlx_server, api_key, config_source = self._extract_config_from_request(data)
        logger.info(f"Using MLX server: {mlx_server} (source: {config_source})")

        # Call corresponding API method
        params = self._extract_common_params(data)
        client = APIClient(base_url=mlx_server, api_key=api_key)

        if endpoint_type == 'chat':
            success, result = client.chat_completions(messages=data['messages'], **params)
        else:
            success, result = client.completions(prompt=data['prompt'], **params)

        if success:
            logger.info(f"Response successful: POST {self.path} - stream={params['stream']}")
        else:
            logger.error(f"Response failed: POST {self.path} - {result}")

        self._handle_api_response(success, result, params['stream'])

    def handle_chat_completions(self):
        """
        Handle /v1/chat/completions API requests
        """
        self._handle_completion_request('chat')

    def handle_completions(self):
        """
        Handle /v1/completions API requests
        """
        self._handle_completion_request('completions')

    def _handle_api_response(self, success: bool, result: Any, stream: bool) -> None:
        """
        Unified API response handling

        Sends JSON or SSE based on stream flag if successful, sends error otherwise

        Args:
            success: Success status
            result: Response data or generator
            stream: Whether this is a streaming response
        """
        if not success:
            self._send_error_response(result, HTTP_INTERNAL_ERROR)
            return

        if stream:
            self._handle_stream_response(result)
        else:
            self._send_json_response(result)

    def _handle_stream_response(self, generator: Any) -> None:
        """
        Handle streaming response using Server-Sent Events (SSE)

        Args:
            generator: Generator object yielding response chunks
        """
        self.send_response(HTTP_OK)
        self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Connection', 'keep-alive')
        self.send_header('X-Accel-Buffering', 'no')
        self._set_cors_headers()
        self.end_headers()
        try:
            chunk_count = 0
            for chunk in generator:
                chunk_count += 1
                self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode('utf-8'))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            logger.info(f"Stream response completed with {chunk_count} chunks")
        except BrokenPipeError:
            logger.warning("Client disconnected during streaming")
        except Exception as e:
            logger.error(f"Stream error: {e}")

    def handle_list_models(self):
        """
        Handle /v1/models API requests

        Returns list of available models
        """
        logger.info(f"Request: GET {self.path}")
        client = APIClient(DEFAULT_CONFIG['mlx_server'], DEFAULT_CONFIG.get('api_key'))
        success, result = client.list_models()
        if not success:
            logger.error(f"Response failed: GET {self.path} - {result}")
            return self._send_error_response(result, HTTP_INTERNAL_ERROR)
        models_data = result if isinstance(result, list) else result.get('data', []) if isinstance(result, dict) else []
        logger.info(f"Response successful: GET {self.path} - {len(models_data)} models")
        self._send_json_response({'object': 'list', 'data': models_data})

    def handle_health(self):
        """
        Handle health check requests

        Returns server health status
        """
        logger.info(f"Request: GET {self.path}")
        client = APIClient(DEFAULT_CONFIG['mlx_server'], DEFAULT_CONFIG.get('api_key'))
        success, message = client.health_check()
        response = {'status': 'ok' if success else 'error', 'message': message, 'timestamp': datetime.now().isoformat()}  # Prepare health check response
        logger.info(f"Response successful: GET {self.path} - status: {response['status']}")
        self._send_json_response(response, HTTP_OK if success else HTTP_SERVICE_UNAVAILABLE)

    def handle_get_config(self):
        """
        Handle configuration retrieval request

        Returns current server configuration and available models
        """
        logger.info(f"Request: GET {self.path}")
        client = APIClient(DEFAULT_CONFIG['mlx_server'], DEFAULT_CONFIG.get('api_key'))
        success, models = client.list_models()
        model_list = [m.get('id', str(m)) if isinstance(m, dict) else str(m) for m in models] if success and isinstance(models, list) else []
        response = {  # Build configuration response
            'mlx_server': DEFAULT_CONFIG['mlx_server'],  # MLX server address
            'api_key': DEFAULT_CONFIG.get('api_key', ''),  # API key
            'model_name': DEFAULT_CONFIG.get('model_name', ''),  # Model name
            'default_model': client.get_default_model(),  # Default model
            'configured_model': DEFAULT_CONFIG['model_name'],  # Configured model
            'available_models': model_list,  # List of available models
            'model_count': len(model_list),  # Count of available models
            'has_api_key': bool(DEFAULT_CONFIG.get('api_key')),  # API key presence
        }
        logger.info(f"Response successful: GET {self.path} - {len(model_list)} available models")
        self._send_json_response(response)

    def handle_favicon(self):
        """
        Handle favicon.ico requests

        Returns a beautiful SVG icon with modern AI/MLX theme
        """
        logger.debug(f"Request: GET {self.path}")
        # Modern AI chip/processor icon with gradient
        favicon_svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">
  <defs>
    <linearGradient id="grad1" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:#667eea;stop-opacity:1" />
      <stop offset="100%" style="stop-color:#764ba2;stop-opacity:1" />
    </linearGradient>
    <linearGradient id="grad2" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" style="stop-color:#f093fb;stop-opacity:1" />
      <stop offset="100%" style="stop-color:#f5576c;stop-opacity:1" />
    </linearGradient>
  </defs>

  <!-- Background circle -->
  <circle cx="32" cy="32" r="30" fill="url(#grad1)"/>

  <!-- AI chip outline -->
  <rect x="18" y="18" width="28" height="28" rx="3" fill="none" stroke="white" stroke-width="2"/>

  <!-- Circuit connections (top) -->
  <line x1="28" y1="18" x2="28" y2="12" stroke="white" stroke-width="2" stroke-linecap="round"/>
  <line x1="36" y1="18" x2="36" y2="12" stroke="white" stroke-width="2" stroke-linecap="round"/>

  <!-- Circuit connections (bottom) -->
  <line x1="28" y1="46" x2="28" y2="52" stroke="white" stroke-width="2" stroke-linecap="round"/>
  <line x1="36" y1="46" x2="36" y2="52" stroke="white" stroke-width="2" stroke-linecap="round"/>

  <!-- Circuit connections (left) -->
  <line x1="18" y1="28" x2="12" y2="28" stroke="white" stroke-width="2" stroke-linecap="round"/>
  <line x1="18" y1="36" x2="12" y2="36" stroke="white" stroke-width="2" stroke-linecap="round"/>

  <!-- Circuit connections (right) -->
  <line x1="46" y1="28" x2="52" y2="28" stroke="white" stroke-width="2" stroke-linecap="round"/>
  <line x1="46" y1="36" x2="52" y2="36" stroke="white" stroke-width="2" stroke-linecap="round"/>

  <!-- Inner pattern (brain/neural network inspired) -->
  <circle cx="26" cy="26" r="2" fill="white"/>
  <circle cx="38" cy="26" r="2" fill="white"/>
  <circle cx="26" cy="38" r="2" fill="white"/>
  <circle cx="38" cy="38" r="2" fill="white"/>
  <circle cx="32" cy="32" r="3" fill="url(#grad2)"/>

  <!-- Neural connections -->
  <line x1="26" y1="26" x2="32" y2="32" stroke="white" stroke-width="1.5" opacity="0.6"/>
  <line x1="38" y1="26" x2="32" y2="32" stroke="white" stroke-width="1.5" opacity="0.6"/>
  <line x1="26" y1="38" x2="32" y2="32" stroke="white" stroke-width="1.5" opacity="0.6"/>
  <line x1="38" y1="38" x2="32" y2="32" stroke="white" stroke-width="1.5" opacity="0.6"/>
</svg>"""
        favicon_bytes = favicon_svg.encode('utf-8')

        self.send_response(HTTP_OK)
        self.send_header('Content-Type', 'image/svg+xml')
        self.send_header('Content-Length', str(len(favicon_bytes)))
        self.send_header('Cache-Control', 'public, max-age=604800')  # Cache for 1 week
        self._set_cors_headers()
        self.end_headers()
        self.wfile.write(favicon_bytes)
        logger.debug(f"Response successful: GET {self.path} - Beautiful SVG favicon served")

    def handle_test_connection(self):
        """
        Handle connection test requests

        Tests connectivity to MLX server and returns available models
        """
        logger.info(f"Request: POST {self.path}")
        request_data, error = self._read_request_body(allow_empty=True)
        if error:
            logger.error(f"Request failed: POST {self.path} - {error}")
            self._send_error_response(error, HTTP_BAD_REQUEST)
            return

        # request_data may be None, use empty dict as default
        if request_data is None:
            request_data = {}

        mlx_server, api_key, config_source = self._extract_config_from_request(request_data)
        client = APIClient(mlx_server, api_key)

        # Prioritize frontend-configured model, fallback to auto-detection if not specified
        test_model = request_data.get('model', '')
        if test_model:
            logger.info(f"Using frontend-specified model: {test_model}")
        else:
            test_model = client.get_default_model()
            logger.info(f"No frontend model specified, using auto-detected model: {test_model}")

        success, message = client.health_check()

        response = self._build_standard_response(
            success=success,
            server=mlx_server,
            config_source=config_source,
            message=message if success else None,
            error=message if not success else None
        )

        if success:
            models_ok, models = client.list_models()
            if models_ok and isinstance(models, list):
                response['models'] = [m.get('id', str(m)) if isinstance(m, dict) else str(m) for m in models]
                response['model_count'] = len(models)

        logger.info(f"Response successful: POST {self.path} - success={success}, server={mlx_server}")
        self._send_json_response(response)

    def handle_diagnose(self):
        """
        Handle diagnostic requests

        Tests all API endpoints and returns detailed status report
        """
        logger.info(f"Request: POST {self.path}")
        request_data, error = self._read_request_body(allow_empty=True)
        if error:
            logger.error(f"Request failed: POST {self.path} - {error}")
            self._send_error_response(error, HTTP_BAD_REQUEST)
            return

        # request_data may be None, use empty dict as default
        if request_data is None:
            request_data = {}

        mlx_server, api_key, config_source = self._extract_config_from_request(request_data)
        client = APIClient(mlx_server, api_key)
        # [WARN] Prioritize frontend-configured model, fallback to auto-detection if not specified
        test_model = request_data.get('model', '')
        if test_model:
            logger.info(f"Using frontend-specified model: {test_model}")
        else:
            test_model = client.get_default_model()
            logger.info(f"No frontend model specified, using auto-detected model: {test_model}")

        endpoints = self._build_diagnostic_endpoints(client, test_model)
        results = self._execute_diagnostics(client, endpoints)
        accessible_count = sum(1 for r in results if r['accessible'])

        response = self._build_standard_response(
            success=True,
            server=mlx_server,
            config_source=config_source,
            summary={
                'total': len(results),
                'accessible': accessible_count,
                'inaccessible': len(results) - accessible_count,
                'health_status': 'healthy' if accessible_count > 0 else 'unhealthy'
            },
            results=results
        )

        logger.info(f"Response successful: POST {self.path} - {accessible_count}/{len(results)} endpoints accessible")
        self._send_json_response(response)

    def _build_diagnostic_endpoints(
        self,
        client: APIClient,
        test_model: str
    ) -> List[Tuple[str, str, str, Optional[Dict[str, Any]]]]:
        """
        Build diagnostic endpoint list

        Args:
            client: API client instance
            test_model: Test model name

        Returns:
            List[Tuple]: Endpoint information list (name, url, method, test_data)
        """
        endpoints: List[Tuple[str, str, str, Optional[Dict[str, Any]]]] = [
            (t('endpoint_health_check'), client.health_url, 'GET', None),
            (t('endpoint_list_models'), client.models_url, 'GET', None),
        ]

        # Only test completions endpoints when a model is available
        if test_model:
            chat_data: Dict[str, Any] = {
                'model': test_model,
                'messages': [{'role': 'user', 'content': 'test'}],
                'max_tokens': 1
            }
            completion_data: Dict[str, Any] = {
                'model': test_model,
                'prompt': 'test',
                'max_tokens': 1
            }
            endpoints.extend([
                (t('endpoint_chat_completions'), client.chat_completions_url, 'POST', chat_data),
                (t('endpoint_completions'), client.completions_url, 'POST', completion_data)
            ])

        return endpoints

    def _execute_diagnostics(self, client: APIClient, endpoints: List[Tuple[str, str, str, Optional[Dict[str, Any]]]]) -> List[Dict[str, Any]]:
        """
        Execute diagnostics for all endpoints

        Args:
            client: API client instance
            endpoints: List of endpoint tuples (name, url, method, test_data)

        Returns:
            List of diagnostic results
        """
        results = []
        for name, url, method, test_data in endpoints:
            success, message = client.test_endpoint(url=url, method=method, data=test_data)
            results.append({
                'endpoint': name,
                'url': url,
                'method': method,
                'accessible': success,
                'message': t('available') if success else t('unavailable'),
                'error': None if success else message
            })
        return results

    def serve_html(self):
        """
        Serve HTML frontend interface

        Generates and serves the web chat interface with embedded JavaScript
        """
        html = f"""<!DOCTYPE html>
<html lang="{get_language()}">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta name="description" content="MLX AI Chat Interface">
    <title data-i18n="ui_title">MLX AI Chat Interface</title>
    <style>
        /* ============================================
           CSS Variables - Unified Theme Configuration
           ============================================ */
        :root {{
            /* Theme Colors */
            --primary-gradient-start: #667eea;
            --primary-gradient-end: #764ba2;
            --header-bg-start: #2c3e50;
            --header-bg-end: #34495e;
            --danger-color: #e74c3c;
            --danger-hover: #c0392b;
            --success-color: #28a745;
            --info-color: #007bff;

            /* Text Colors */
            --text-primary: #333;
            --text-secondary: #6c757d;
            --text-light: #495057;
            --text-white: white;

            /* Background Colors */
            --bg-white: #ffffff;
            --bg-light: #f8f9fa;
            --bg-message: #f1f3f4;
            --bg-think: #fff9e6;

            /* Border Colors */
            --border-light: #e9ecef;
            --border-input: #ced4da;
            --border-think: #ffc107;

            /* Shadows */
            --shadow-sm: 0 2px 4px rgba(0,0,0,0.1);
            --shadow-md: 0 4px 8px rgba(0,0,0,0.1);
            --shadow-lg: 0 -2px 10px rgba(0,0,0,0.1);

            /* Spacing */
            --spacing-xs: 5px;
            --spacing-sm: 10px;
            --spacing-md: 15px;
            --spacing-lg: 20px;
            --spacing-xl: 25px;

            /* Border Radius */
            --radius-sm: 5px;
            --radius-md: 6px;
            --radius-lg: 15px;
            --radius-xl: 25px;

            /* Transitions */
            --transition-fast: 0.2s;
            --transition-normal: 0.3s;
        }}

        /* ============================================
           Global Styles
           ============================================ */
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, var(--primary-gradient-start) 0%, var(--primary-gradient-end) 100%);
            height: 100vh;
            margin: 0;
            padding: 0;
            overflow: hidden;
        }}

        /* ============================================
           Container and Layout
           ============================================ */
        .container {{
            height: 100vh;
            display: flex;
            background: var(--bg-white);
        }}

        .main-content {{
            display: flex;
            flex: 1;
            overflow: hidden;
            position: relative;
        }}

        .settings-panel {{
            width: 320px;
            background: #f8f9fa;
            padding: 20px;
            border-right: 4px solid #dee2e6;
            overflow-y: auto;
            overflow-x: visible;
            flex-shrink: 0;
            transition: all 0.3s ease;
            height: 100%;
            position: relative;
        }}

        /* Hamburger button area in visible state - overlays on border */
        .settings-panel::before {{
            content: '☰';
            position: absolute;
            right: -4px;
            top: 10px;
            width: 4px;
            height: 40px;
            background: #dee2e6;
            color: transparent;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0;
            cursor: pointer;
            transition: all 0.2s ease;
            z-index: 10;
        }}

        .settings-panel:hover::before {{
            width: 40px;
            background: #adb5bd;
            color: white;
            font-size: 20px;
        }}

        .settings-panel.hidden {{
            width: 0;
            min-width: 0;
            padding: 0;
            overflow: hidden;
            border-right: none;
        }}

        /* Full border in hidden state */
        .settings-panel.hidden::after {{
            content: '';
            position: fixed;
            left: 0;
            top: 0;
            width: 4px;
            height: 100vh;
            background: #dee2e6;
            cursor: pointer;
            z-index: 998;
            transition: all 0.2s ease;
        }}

        /* Hamburger button in hidden state */
        .settings-panel.hidden::before {{
            content: '☰';
            position: fixed;
            left: 0;
            top: 10px;
            width: 4px;
            height: 40px;
            background: #dee2e6;
            color: transparent;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0;
            cursor: pointer;
            z-index: 999;
            transition: all 0.2s ease;
        }}

        .settings-panel.hidden:hover::before {{
            width: 40px;
            background: #adb5bd;
            color: white;
            font-size: 20px;
        }}

        .settings-group {{
            margin-bottom: 30px;
        }}

        .settings-group h3 {{
            color: #2c3e50;
            margin-bottom: 15px;
            font-size: 1.2em;
            border-bottom: 2px solid #667eea;
            padding-bottom: 5px;
        }}

        .setting-item {{
            margin-bottom: 15px;
        }}

        .setting-item label {{
            display: block;
            margin-bottom: 5px;
            color: #495057;
            font-weight: 500;
        }}

        .setting-item input[type="range"] {{
            width: 100%;
            margin: 5px 0;
        }}

        .setting-item input[type="number"],
        .setting-item input[type="text"],
        .setting-item input[type="password"],
        .setting-item select,
        .setting-item textarea {{
            width: 100%;
            padding: 8px 12px;
            border: 1px solid #ced4da;
            border-radius: 6px;
            font-size: 14px;
            font-family: inherit;
        }}

        .setting-item textarea {{
            resize: vertical;
            min-height: 80px;
        }}

        .value-display {{
            font-size: 12px;
            color: #6c757d;
            text-align: center;
            margin-top: 5px;
        }}

        .chat-container {{
            display: flex;
            flex-direction: column;
            flex: 1;
            position: relative;
            overflow: hidden;
            transition: margin-left 0.3s ease;
            padding-bottom: 150px;
        }}

        .chat-messages {{
            flex: 1;
            padding: 25px;
            padding-bottom: 25px;
            overflow-y: auto;
            overflow-x: hidden;
            background: #fff;
            scroll-behavior: smooth;
            display: flex;
            flex-direction: column;
        }}

        .message {{
            margin-bottom: 20px;
            padding: 12px 16px;
            border-radius: 8px;
            max-width: 75%;
            line-height: 1.6;
            position: relative;
            white-space: pre-wrap;
            word-wrap: break-word;
            font-size: 15px;
        }}

        .user-message {{
            background: #f5f5f5;
            color: #333;
            margin-left: auto;
            border-radius: 8px;
            display: block;
            padding: 10px 14px;
            max-width: 75%;
        }}

        .user-message .message-content-wrapper {{
            width: 100%;
        }}

        .user-message .message-content {{
            line-height: 1.6;
            word-break: break-word;
        }}

        .user-message .message-sender {{
            display: none;
        }}

        .user-message .message-actions {{
            display: flex;
            gap: 8px;
            margin-top: 8px;
            padding-top: 8px;
            border-top: 1px solid rgba(0, 0, 0, 0.06);
            opacity: 1;
            transition: opacity 0.2s;
            align-items: center;
            justify-content: flex-start;
        }}

        .message-file-info {{
            margin-top: 8px;
            padding: 8px 10px;
            background: rgba(0, 0, 0, 0.03);
            border-radius: 6px;
            font-size: 12px;
            color: #666;
            line-height: 1.6;
            border-left: 3px solid rgba(0, 0, 0, 0.1);
        }}

        .user-message .message-file-info {{
            background: rgba(255, 255, 255, 0.3);
            border-left-color: rgba(255, 255, 255, 0.4);
            color: #333;
        }}

        .assistant-message {{
            background: #f1f3f4;
            color: #333;
            border-bottom-left-radius: 5px;
        }}

        .think-block {{
            margin: 10px 0;
            padding: 12px;
            background: #fff9e6;
            border-left: 4px solid #ffc107;
            border-radius: 5px;
            font-size: 14px;
        }}

        .think-header {{
            font-weight: bold;
            color: #f57c00;
            margin-bottom: 8px;
            font-size: 13px;
            display: flex;
            align-items: center;
            gap: 5px;
        }}

        .think-content {{
            color: #666;
            line-height: 1.6;
            padding-left: 10px;
        }}

        .message-sender {{
            font-size: 14px;
            margin-bottom: 5px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: transparent;
            min-height: 24px;
        }}

        .user-message .message-sender {{
            color: white;
        }}

        .assistant-message .message-sender {{
            display: none;
        }}

        .message-actions {{
            display: flex;
            gap: 8px;
            transition: opacity 0.2s;
            align-items: center;
            flex-shrink: 0;
            white-space: nowrap;
            margin-top: 8px;
            padding-top: 8px;
            border-top: 1px solid rgba(0, 0, 0, 0.06);
            justify-content: flex-start;
        }}

        .assistant-message .message-actions {{
            opacity: 0;
        }}

        .assistant-message:hover .message-actions {{
            opacity: 1;
        }}

        .message-action-btn {{
            background: none;
            border: none;
            cursor: pointer;
            padding: 4px;
            border-radius: 4px;
            transition: all 0.2s;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            color: #666;
        }}

        .message-action-btn svg {{
            width: 16px;
            height: 16px;
        }}

        .message-action-btn:hover {{
            background: rgba(0, 0, 0, 0.08);
            color: #333;
        }}

        .message-actions .version-control {{
            display: inline-flex;
            align-items: center;
            gap: 4px;
        }}

        .message-regenerate-btn {{
            margin-left: 4px;
        }}

        .version-control {{
            display: inline-flex;
            align-items: center;
            gap: 4px;
        }}

        .version-btn {{
            background: none;
            border: none;
            cursor: pointer;
            padding: 4px;
            border-radius: 4px;
            transition: all 0.2s;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            color: #999;
            width: auto;
            height: auto;
            font-size: 14px;
        }}

        .version-btn:hover:not(:disabled) {{
            background: rgba(0, 0, 0, 0.08);
            color: #333;
        }}

        .version-btn:disabled {{
            opacity: 0.08;
            cursor: not-allowed;
            color: #e0e0e0;
        }}

        .version-info {{
            font-size: 13px;
            color: #666;
            padding: 0 4px;
            cursor: default;
            white-space: nowrap;
        }}

        .message-edit-area {{
            margin-top: 10px;
            display: none;
        }}

        .message-edit-area textarea {{
            width: 100%;
            min-height: 80px;
            padding: 10px;
            border: 2px solid #667eea;
            border-radius: 8px;
            font-size: 14px;
            font-family: inherit;
            resize: vertical;
        }}

        .message-edit-buttons {{
            margin-top: 8px;
            display: flex;
            gap: 8px;
            justify-content: flex-end;
        }}

        .message-edit-buttons button {{
            padding: 6px 16px;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 13px;
            transition: all 0.2s;
        }}

        .message-edit-save {{
            background: #667eea;
            color: white;
        }}

        .message-edit-save:hover {{
            background: #764ba2;
        }}

        .message-edit-cancel {{
            background: #e9ecef;
            color: #495057;
        }}

        .message-edit-cancel:hover {{
            background: #dee2e6;
        }}

        .streaming-content {{
            animation: fadeIn 0.3s ease-in;
        }}

        @keyframes fadeIn {{
            from {{ opacity: 0.5; }}
            to {{ opacity: 1; }}
        }}

        @keyframes spin {{
            from {{ transform: rotate(0deg); }}
            to {{ transform: rotate(360deg); }}
        }}

        .regenerate-spinning svg {{
            animation: spin 1s linear infinite;
        }}

        .regenerate-spinning {{
            opacity: 0.9;
        }}

        .input-area {{
            position: absolute;
            bottom: 0;
            left: 0;
            right: 0;
            padding: 15px 20px;
            border-top: 1px solid #e9ecef;
            background: white;
            box-shadow: 0 -2px 10px rgba(0,0,0,0.1);
            z-index: 100;
        }}

        .input-group {{
            display: flex;
            gap: 10px;
            align-items: flex-end;
            margin-bottom: 10px;
        }}

        .toolbar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 8px 0;
            border-top: 1px solid #f0f0f0;
            margin-top: 8px;
        }}

        .toolbar-left {{
            display: flex;
            gap: 8px;
            align-items: center;
        }}

        .toolbar-right {{
            display: flex;
            gap: 12px;
            align-items: center;
            flex-shrink: 0;
            min-width: fit-content;
        }}

        .toolbar-btn {{
            display: flex;
            align-items: center;
            gap: 5px;
            padding: 6px 12px;
            background: transparent;
            border: 1px solid #e0e0e0;
            border-radius: 6px;
            color: #666;
            font-size: 13px;
            cursor: pointer;
            transition: all 0.2s;
        }}

        .toolbar-btn:hover {{
            background: #f5f5f5;
            border-color: #d0d0d0;
            color: #333;
        }}

        .toolbar-btn svg {{
            width: 16px;
            height: 16px;
        }}

        .toolbar-btn span {{
            font-size: 13px;
        }}

        .status-compact {{
            font-size: 12px;
            color: #999;
            padding: 4px 8px;
            background: #f8f9fa;
            border-radius: 4px;
        }}

        .context-badge {{
            display: flex;
            align-items: center;
            gap: 5px;
            padding: 4px 10px;
            background: #e3f2fd;
            border-radius: 12px;
            font-size: 12px;
            color: #1976d2;
            cursor: help;
            white-space: nowrap;
            flex-shrink: 0;
            min-width: fit-content;
        }}

        .context-badge svg {{
            width: 14px;
            height: 14px;
            flex-shrink: 0;
        }}

        .context-badge span {{
            display: inline-block;
            white-space: nowrap;
        }}

        .file-preview {{
            background: #f8f9fa;
            border: 1px solid #e9ecef;
            border-radius: 10px;
            padding: 10px 15px;
            margin-bottom: 10px;
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }}

        .file-item {{
            display: flex;
            align-items: center;
            gap: 8px;
            background: white;
            padding: 8px 12px;
            border-radius: 8px;
            border: 1px solid #dee2e6;
            font-size: 13px;
        }}

        .file-item-name {{
            max-width: 200px;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }}

        .file-item-size {{
            color: #6c757d;
            font-size: 11px;
        }}

        .file-item-remove {{
            cursor: pointer;
            color: #dc3545;
            font-weight: bold;
            margin-left: 5px;
            padding: 0 5px;
        }}

        .file-item-remove:hover {{
            color: #c82333;
        }}

        #userInput {{
            flex: 1;
            padding: 15px 20px;
            border: 2px solid #e9ecef;
            border-radius: 25px;
            font-size: 16px;
            outline: none;
            transition: border-color 0.3s;
            resize: none;
            height: 50px;
            max-height: 200px;
            overflow-y: hidden;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            line-height: 1.5;
            box-sizing: border-box;
        }}

        #userInput:focus {{
            border-color: #667eea;
        }}

        #sendButton {{
            padding: 15px 30px;
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            border: none;
            border-radius: 25px;
            font-size: 16px;
            cursor: pointer;
            transition: all 0.3s;
            min-width: 100px;
        }}

        #sendButton:hover {{
            transform: translateY(-2px);
        }}

        #sendButton:disabled {{
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }}

        #sendButton.stop-mode {{
            background: linear-gradient(135deg, #e74c3c, #c0392b);
        }}

        #sendButton.stop-mode:hover {{
            background: linear-gradient(135deg, #c0392b, #a93226);
        }}

        .status {{
            text-align: center;
            padding: 10px;
            color: #6c757d;
            font-style: italic;
        }}

        .api-test {{
            margin-top: 10px;
        }}

        .api-test button {{
            width: 100%;
            padding: 8px;
            color: white;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            font-size: 14px;
            transition: background 0.3s;
        }}

        #testApiButton {{
            background: #28a745;
        }}

        #testApiButton:hover {{
            background: #218838;
        }}

        #diagnoseButton {{
            background: #007bff;
        }}

        #diagnoseButton:hover {{
            background: #0056b3;
        }}

        button:disabled {{
            background: #6c757d !important;
            cursor: not-allowed !important;
        }}

        .chat-messages::-webkit-scrollbar {{
            width: 6px;
        }}

        .chat-messages::-webkit-scrollbar-track {{
            background: #f1f1f1;
        }}

        .chat-messages::-webkit-scrollbar-thumb {{
            background: #c1c1c1;
            border-radius: 3px;
        }}

        .settings-panel::-webkit-scrollbar {{
            width: 0px;
            background: transparent;
        }}

        @media (max-width: 768px) {{
            .settings-panel {{
                position: fixed;
                left: 0;
                top: 0;
                bottom: 0;
                z-index: 1000;
                box-shadow: 2px 0 10px rgba(0,0,0,0.1);
                background: white;
            }}

            .message {{
                max-width: 90%;
            }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="main-content">
            <div class="settings-panel" id="settingsPanel">
                <div class="settings-group">
                    <h3 data-i18n="settings_generation_params">Generation Parameters</h3>

                    <div class="setting-item">
                        <label for="streamMode">
                            <input type="checkbox" id="streamMode" checked>
                            <span data-i18n="settings_stream_output">Enable Streaming</span>
                        </label>
                        <div class="value-display" data-i18n="settings_stream_desc">Display content in real-time</div>
                    </div>

                    <div class="setting-item">
                        <label for="temperature"><span data-i18n="settings_temperature">Temperature</span>:</label>
                        <input type="range" id="temperature" name="temperature" min="{TEMPERATURE_MIN}" max="{TEMPERATURE_MAX}" step="{TEMPERATURE_STEP}" value="{DEFAULT_TEMPERATURE}">
                        <input type="number" id="temperatureValue" name="temperatureValue" min="{TEMPERATURE_MIN}" max="{TEMPERATURE_MAX}" step="{TEMPERATURE_STEP}" value="{DEFAULT_TEMPERATURE}">
                        <div class="value-display" data-i18n="settings_temperature_desc">Controls creativity: higher values mean more random responses</div>
                    </div>

                    <div class="setting-item">
                        <label for="maxTokens"><span data-i18n="settings_max_tokens">Max Tokens</span>:</label>
                        <input type="number" id="maxTokens" name="maxTokens" value="{DEFAULT_MAX_TOKENS}" min="{MAX_TOKENS_MIN}" max="{MAX_TOKENS_MAX}">
                        <div class="value-display" data-i18n="settings_max_tokens_desc">Limits maximum text length per generation</div>
                    </div>

                    <div class="setting-item">
                        <label for="topP"><span data-i18n="settings_top_p">Top-P (Nucleus Sampling)</span>:</label>
                        <input type="range" id="topP" name="topP" min="{TOP_P_MIN}" max="{TOP_P_MAX}" step="{TOP_P_STEP}" value="{DEFAULT_TOP_P}">
                        <input type="number" id="topPValue" name="topPValue" min="{TOP_P_MIN}" max="{TOP_P_MAX}" step="{TOP_P_STEP}" value="{DEFAULT_TOP_P}">
                        <div class="value-display" data-i18n="settings_top_p_desc">Affects diversity of word selection</div>
                    </div>

                    <div class="setting-item">
                        <label for="topK"><span data-i18n="settings_top_k">Top-K</span>:</label>
                        <input type="range" id="topK" name="topK" min="{TOP_K_MIN}" max="{TOP_K_MAX}" step="{TOP_K_STEP}" value="{DEFAULT_TOP_K}">
                        <input type="number" id="topKValue" name="topKValue" min="{TOP_K_MIN}" max="{TOP_K_MAX}" step="{TOP_K_STEP}" value="{DEFAULT_TOP_K}">
                        <div class="value-display" data-i18n="settings_top_k_desc">Limits candidate words (0=unlimited)</div>
                    </div>
                </div>

                <div class="settings-group">
                    <h3 data-i18n="settings_system">System Settings</h3>
                    <div class="setting-item">
                        <label for="rolePreset"><span data-i18n="settings_role_preset">Role Preset</span>:</label>
                        <select id="rolePreset" name="rolePreset">
                            <option value="" data-i18n="settings_role_custom">Custom</option>
                            <option value="assistant" data-i18n="settings_role_assistant">General Assistant</option>
                            <option value="programmer" data-i18n="settings_role_programmer">Programming Expert</option>
                            <option value="writer" data-i18n="settings_role_writer">Writing Assistant</option>
                            <option value="teacher" data-i18n="settings_role_teacher">Teaching Tutor</option>
                            <option value="translator" data-i18n="settings_role_translator">Translation Expert</option>
                            <option value="analyst" data-i18n="settings_role_analyst">Data Analyst</option>
                        </select>
                        <div class="value-display" data-i18n="settings_role_preset_desc">Quick select preset role (overrides system prompt)</div>
                    </div>

                    <div class="setting-item">
                        <label for="systemPrompt"><span data-i18n="settings_system_prompt">System Prompt</span>:</label>
                        <textarea id="systemPrompt" name="systemPrompt" rows="4" data-i18n="settings_system_prompt_placeholder" placeholder="Set AI behavior and role..."></textarea>
                        <div class="value-display" data-i18n="settings_system_prompt_desc">Define AI assistant's behavior, tone, and expertise</div>
                    </div>
                </div>

                <div class="settings-group">
                    <h3 data-i18n="settings_connection">Connection Settings</h3>
                    <div class="setting-item">
                        <label for="mlxServer"><span data-i18n="settings_model_address">Model Address</span>:</label>
                        <input type="text" id="mlxServer" name="mlxServer" value="{DEFAULT_MLX_SERVER}" placeholder="{DEFAULT_MLX_SERVER}">
                        <div class="value-display" data-i18n="settings_model_address_desc">Server base address (e.g., {DEFAULT_MLX_SERVER})</div>
                    </div>
                    <div class="setting-item">
                        <label for="apiKey"><span data-i18n="settings_api_key">API Key</span>:</label>
                        <input type="text" id="apiKey" name="apiKey" value="" data-i18n="settings_api_key_placeholder" placeholder="Leave empty for no authentication">
                        <div class="value-display" data-i18n="settings_api_key_desc">API key, leave empty for no authentication</div>
                    </div>
                    <div class="setting-item">
                        <label for="modelName"><span data-i18n="settings_model_name">Model Name</span>:</label>
                        <input type="text" id="modelName" name="modelName" value="" data-i18n="settings_model_name_placeholder" placeholder="Leave empty to auto-detect">
                        <div class="value-display" data-i18n="settings_model_name_desc">Model name, leave empty to auto-detect</div>
                    </div>
                    <div class="api-test">
                        <button id="testApiButton" data-i18n="ui_test_connection">Test Connection</button>
                    </div>
                    <div class="api-test">
                        <button id="diagnoseButton" data-i18n="ui_diagnose_server">Diagnose Server</button>
                    </div>
                </div>
            </div>

            <div class="chat-container">
                <div class="chat-messages" id="chatMessages"></div>

                <div class="input-area">
                    <div id="filePreview" class="file-preview" style="display: none;"></div>
                    <div class="input-group">
                        <textarea id="userInput" name="userInput" data-i18n="ui_input_placeholder" placeholder="Type your message..." autocomplete="off" disabled rows="1"></textarea>
                        <button id="sendButton" data-i18n="ui_send_button">Send</button>
                    </div>
                    <div class="toolbar">
                        <div class="toolbar-left">
                            <button id="uploadButton" class="toolbar-btn">
                                <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
                                    <path d="M4.5 3a2.5 2.5 0 0 1 5 0v9a1.5 1.5 0 0 1-3 0V5a.5.5 0 0 1 1 0v7a.5.5 0 0 0 1 0V3a1.5 1.5 0 1 0-3 0v9a2.5 2.5 0 0 0 5 0V5a.5.5 0 0 1 1 0v7a3.5 3.5 0 1 1-7 0V3z"/>
                                </svg>
                                <span data-i18n="ui_upload_file">Upload File</span>
                            </button>
                            <input type="file" id="fileInput" name="fileInput" style="display: none;" accept="*/*" multiple>

                            <button id="clearContextBtn" class="toolbar-btn">
                                <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
                                    <path d="M2.5 1a1 1 0 0 0-1 1v1a1 1 0 0 0 1 1H3v9a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2V4h.5a1 1 0 0 0 1-1V2a1 1 0 0 0-1-1H10a1 1 0 0 0-1-1H7a1 1 0 0 0-1 1H2.5zm3 4a.5.5 0 0 1 .5.5v7a.5.5 0 0 1-1 0v-7a.5.5 0 0 1 .5-.5zM8 5a.5.5 0 0 1 .5.5v7a.5.5 0 0 1-1 0v-7A.5.5 0 0 1 8 5zm3 .5v7a.5.5 0 0 1-1 0v-7a.5.5 0 0 1 1 0z"/>
                                </svg>
                                <span data-i18n="ui_clear_context">Clear Context</span>
                            </button>

                            <button id="clearCacheBtn" class="toolbar-btn">
                                <svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
                                    <path d="M8 3a5 5 0 1 0 4.546 2.914.5.5 0 0 1 .908-.417A6 6 0 1 1 8 2v1z"/>
                                    <path d="M8 4.466V.534a.25.25 0 0 1 .41-.192l2.36 1.966c.12.1.12.284 0 .384L8.41 4.658A.25.25 0 0 1 8 4.466z"/>
                                </svg>
                                <span data-i18n="ui_clear_cache">Clear Cache</span>
                            </button>
                        </div>

                        <div class="toolbar-right">
                            <div class="status-compact" id="status" data-i18n="ui_ready_status">Ready</div>
                            <div class="context-badge" id="contextInfo">
                                <svg width="14" height="14" viewBox="0 0 16 16" fill="currentColor">
                                    <path d="M0 2a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H4.414a1 1 0 0 0-.707.293L.854 15.146A.5.5 0 0 1 0 14.793V2z"/>
                                </svg>
                                <span></span>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        // ============================================
        // Internationalization (i18n) Support
        // ============================================
        window.I18N_TRANSLATIONS = {json.dumps(get_translations_json(), ensure_ascii=False)};

        // Translation function
        function t(key, params) {{
            let text = window.I18N_TRANSLATIONS[key] || key;
            if (params) {{
                for (const [k, v] of Object.entries(params)) {{
                    text = text.replace(new RegExp(`\\{{` + k + `\\}}`, 'g'), v);
                }}
            }}
            return text;
        }}

        // ============================================
        // Configuration Constants
        // ============================================
        window.CONFIG = {{
            MAX_FILE_SIZE_MB: {MAX_FILE_SIZE_MB},
            MAX_FILE_SIZE_BYTES: {MAX_FILE_SIZE_MB} * 1024 * 1024,
            DEFAULT_MLX_SERVER: '{DEFAULT_MLX_SERVER}',
            DEFAULT_TEMPERATURE: {DEFAULT_TEMPERATURE},
            DEFAULT_MAX_TOKENS: {DEFAULT_MAX_TOKENS},
            DEFAULT_TOP_P: {DEFAULT_TOP_P},
            DEFAULT_TOP_K: {DEFAULT_TOP_K},
            TEMPERATURE_MIN: {TEMPERATURE_MIN},
            TEMPERATURE_MAX: {TEMPERATURE_MAX},
            TEMPERATURE_STEP: {TEMPERATURE_STEP},
            TOP_P_MIN: {TOP_P_MIN},
            TOP_P_MAX: {TOP_P_MAX},
            TOP_P_STEP: {TOP_P_STEP},
            TOP_K_MIN: {TOP_K_MIN},
            TOP_K_MAX: {TOP_K_MAX},
            TOP_K_STEP: {TOP_K_STEP},
            MAX_TOKENS_MIN: {MAX_TOKENS_MIN},
            MAX_TOKENS_MAX: {MAX_TOKENS_MAX},
            UI_STATE_RESET_DELAY_MS: {UI_STATE_RESET_DELAY_MS},
            UI_STATUS_CLEAR_DELAY_MS: {UI_STATUS_CLEAR_DELAY_MS},
            UI_SCROLL_DELAY_MS: {UI_SCROLL_DELAY_MS},
            UI_RETRY_DELAY_MS: {UI_RETRY_DELAY_MS},
            UI_REQUEST_TIMEOUT_MS: {UI_REQUEST_TIMEOUT_MS},
            UI_MAX_RETRIES: {UI_MAX_RETRIES},
            HTTP_UNAUTHORIZED: {HTTP_UNAUTHORIZED}
        }};

        // ============================================
        // DOM Element References - Managed as Object
        // ============================================
        window.DOM = {{
            chatMessages: document.getElementById('chatMessages'),
            userInput: document.getElementById('userInput'),
            sendButton: document.getElementById('sendButton'),
            status: document.getElementById('status'),
            contextInfo: document.getElementById('contextInfo'),
            settingsPanel: document.getElementById('settingsPanel'),
            uploadButton: document.getElementById('uploadButton'),
            fileInput: document.getElementById('fileInput'),
            filePreview: document.getElementById('filePreview'),
            clearContextBtn: document.getElementById('clearContextBtn'),
            clearCacheBtn: document.getElementById('clearCacheBtn'),
            streamMode: document.getElementById('streamMode'),
            temperature: document.getElementById('temperature'),
            temperatureValue: document.getElementById('temperatureValue'),
            maxTokens: document.getElementById('maxTokens'),
            topP: document.getElementById('topP'),
            topPValue: document.getElementById('topPValue'),
            topK: document.getElementById('topK'),
            topKValue: document.getElementById('topKValue'),
            systemPrompt: document.getElementById('systemPrompt'),
            modelName: document.getElementById('modelName'),
            mlxServer: document.getElementById('mlxServer'),
            apiKey: document.getElementById('apiKey'),
            rolePreset: document.getElementById('rolePreset'),
            testApiButton: document.getElementById('testApiButton'),
            diagnoseButton: document.getElementById('diagnoseButton')
        }};

        // ============================================
        // Global State Management
        // ============================================
        window.AppState = {{
            conversationHistory: [],
            userScrolled: false,
            abortController: null,
            isGenerating: false,
            uploadedFiles: [],
            isRegenerating: false,  // Flag for regeneration mode (button or edit triggered)
            regeneratingMessageDiv: null,  // DOM element of message being regenerated
            messageIdCounter: 0  // Message unique ID counter
        }};

        // ============================================
        // Cache Management
        // ============================================
        // Cache Manager - Manages local cache for chat history
        window.CacheManager = {{
            STORAGE_KEY: 'mlx_chat_cache',

            save() {{
                try {{
                    // Clean all dynamic UI states before saving
                    this._cleanUIStates();

                    // Force DOM reflow to ensure all updates are applied
                    // This ensures innerHTML captures the cleaned state
                    const saveBtn = DOM.chatMessages.querySelector('.message-edit-save');
                    if (saveBtn) {{
                        // Force reflow to ensure DOM is updated
                        void saveBtn.offsetHeight;
                    }}

                    // Collect and save data
                    const cacheData = {{
                        conversationHistory: AppState.conversationHistory,
                        timestamp: Date.now(),
                        chatMessagesHTML: DOM.chatMessages.innerHTML,
                        messagesData: this._collectMessagesData(),
                        messageIdCounter: AppState.messageIdCounter
                    }};

                    const cacheString = JSON.stringify(cacheData);
                    const cacheSizeKB = (cacheString.length / 1024).toFixed(2);

                    localStorage.setItem(this.STORAGE_KEY, cacheString);
                }} catch (error) {{
                    if (error.name === 'QuotaExceededError') {{
                        alert(t('cache_quota_exceeded') || 'Cache size too large. Please clear some history.');
                    }}
                }}
            }},

            _cleanUIStates() {{
                // Remove dynamic UI states before caching
                const stateClasses = ['copied', 'regenerate-spinning', 'streaming-content'];

                // Select all interactive buttons within chat messages
                const buttons = DOM.chatMessages.querySelectorAll(
                    '.message-copy-btn, .message-regenerate-btn, .message-edit-btn, ' +
                    '.message-edit-save, .message-edit-cancel, .version-btn'
                );

                buttons.forEach(btn => {{
                    // Remove temporary state classes
                    stateClasses.forEach(cls => btn.classList?.remove(cls));

                    // Reset disabled state (will be recalculated on load for version buttons)
                    btn.disabled = false;

                    // Restore button text to default state
                    if (btn.classList.contains('message-edit-save')) {{
                        btn.textContent = t('resend');
                    }}
                }});

                // Hide edit areas and show content
                DOM.chatMessages.querySelectorAll('.message-edit-area').forEach(el => {{
                    el.style.display = 'none';
                }});

                DOM.chatMessages.querySelectorAll('.message-content').forEach(el => {{
                    el.classList?.remove('streaming-content');
                    el.style.display = 'block';
                }});
            }},            _collectMessagesData() {{
                return Array.from(DOM.chatMessages.querySelectorAll('.message')).map(messageDiv => ({{
                    messageId: messageDiv.dataset.messageId,
                    versions: messageDiv.dataset.versions,
                    currentVersion: messageDiv.dataset.currentVersion,
                    resendCount: messageDiv.dataset.resendCount,
                    isWelcomeMessage: messageDiv.dataset.isWelcomeMessage
                }}));
            }},

            load() {{
                try {{
                    const cached = localStorage.getItem(this.STORAGE_KEY);
                    if (!cached) return false;

                    const cacheData = JSON.parse(cached);
                    AppState.conversationHistory = cacheData.conversationHistory || [];
                    AppState.messageIdCounter = cacheData.messageIdCounter || 0;

                    if (cacheData.chatMessagesHTML) {{
                        DOM.chatMessages.innerHTML = cacheData.chatMessagesHTML;

                        if (cacheData.messagesData?.length) {{
                            this._restoreMessagesData(cacheData.messagesData);
                        }}

                        this.rebindEventListeners();
                        this.updateAllVersionControlUI();
                        this.cleanupSpinningStates();
                        this.syncMessageIdsToHistory();
                    }}

                    UIController.updateContextInfo();
                    return true;
                }} catch (error) {{
                    return false;
                }}
            }},

            _restoreMessagesData(messagesData) {{
                const allMessages = DOM.chatMessages.querySelectorAll('.message');
                messagesData.forEach((messageData, index) => {{
                    const messageDiv = allMessages[index];
                    if (!messageDiv) return;

                    // Restore all data attributes
                    Object.entries(messageData).forEach(([key, value]) => {{
                        if (value) messageDiv.dataset[key] = value;
                    }});

                    // Upgrade old user message versions
                    if (messageDiv.classList.contains('user-message') && messageData.versions) {{
                        this._upgradeUserMessageVersions(messageDiv, messageData.messageId);
                    }}
                }});
            }},

            _upgradeUserMessageVersions(messageDiv, messageId) {{
                try {{
                    const versions = JSON.parse(messageDiv.dataset.versions);
                    if (versions.some(v => v.apiContent === undefined)) {{
                        const msgId = parseInt(messageId);
                        const historyMsg = AppState.conversationHistory.find(m => m.messageId === msgId);
                        const upgraded = versions.map(v =>
                            v.apiContent === undefined
                                ? {{ ...v, apiContent: historyMsg?.content || v.content }}
                                : v
                        );
                        messageDiv.dataset.versions = JSON.stringify(upgraded);
                    }}
                }} catch(e) {{}}
            }},

            rebindEventListeners() {{
                const eventHandlers = {{
                    '.message-copy-btn': (btn) => {{
                        btn.onclick = (e) => {{
                            e.stopPropagation();
                            const messageDiv = btn.closest('.message');
                            const versions = messageDiv.dataset.versions ? JSON.parse(messageDiv.dataset.versions) : [];
                            const idx = parseInt(messageDiv.dataset.currentVersion || '0');
                            const content = versions[idx]?.content || messageDiv.querySelector('.message-content')?.textContent || '';
                            MessageManager.copyMessage(content, btn);
                        }};
                    }},
                    '.message-regenerate-btn': (btn) => {{
                        btn.onclick = (e) => {{
                            e.stopPropagation();
                            MessageManager.triggerRegenerate(btn.closest('.message'), btn);
                        }};
                    }},
                    '.version-btn': (btn) => {{
                        const messageDiv = btn.closest('.message');
                        const direction = btn.innerHTML === '◀' ? 'prev' : 'next';
                        btn.onclick = () => MessageManager.switchVersion(messageDiv, direction);
                    }},
                    '.message-edit-btn': (btn) => {{
                        btn.onclick = (e) => {{
                            e.stopPropagation();
                            const messageDiv = btn.closest('.message');
                            const content = messageDiv.querySelector('.message-content')?.textContent || '';
                            MessageManager.enableEditMode(messageDiv, content);
                        }};
                    }},
                    '.message-edit-save': (btn) => {{
                        btn.onclick = () => {{
                            const messageDiv = btn.closest('.message');
                            const textarea = messageDiv.querySelector('.message-edit-area textarea');
                            MessageManager.saveEdit(messageDiv, textarea);
                        }};
                    }},
                    '.message-edit-cancel': (btn) => {{
                        btn.onclick = () => MessageManager.cancelEdit(btn.closest('.message'));
                    }}
                }};

                Object.entries(eventHandlers).forEach(([selector, handler]) => {{
                    DOM.chatMessages.querySelectorAll(selector).forEach(handler);
                }});
            }},

            updateAllVersionControlUI() {{
                DOM.chatMessages.querySelectorAll('.message').forEach(messageDiv => {{
                    if (!messageDiv.dataset.versions || messageDiv.dataset.versions === 'undefined') return;

                    try {{
                        const versions = JSON.parse(messageDiv.dataset.versions);
                        if (versions.length <= 1) return;

                        const versionControl = messageDiv.querySelector('.version-control');
                        if (!versionControl) return;

                        const currentIdx = parseInt(messageDiv.dataset.currentVersion || '0');
                        const total = versions.length;

                        const versionInfo = versionControl.querySelector('.version-info');
                        const prevBtn = versionControl.querySelector('.version-btn:first-child');
                        const nextBtn = versionControl.querySelector('.version-btn:last-child');

                        if (versionInfo) versionInfo.textContent = `${{currentIdx + 1}} / ${{total}}`;
                        if (prevBtn) prevBtn.disabled = currentIdx === 0;
                        if (nextBtn) nextBtn.disabled = currentIdx === total - 1;
                    }} catch(e) {{}}
                }});
            }},

            cleanupSpinningStates() {{
                AppState.isRegenerating = false;
                AppState.isGenerating = false;
                AppState.regeneratingMessageDiv = null;
                AppState.abortController = null;
                DOM.userInput.disabled = false;
                DOM.sendButton.classList.remove('stop-mode');
                UIController.updateButtonState();

                // Remove spinning state from all regenerate buttons
                DOM.chatMessages.querySelectorAll('.message-regenerate-btn').forEach(btn => {{
                    btn.classList.remove('regenerate-spinning');
                }});
            }},

            syncMessageIdsToHistory() {{
                const allMessages = DOM.chatMessages.querySelectorAll('.message');
                let userIdx = 0, assistantIdx = 0;

                allMessages.forEach(messageDiv => {{
                    const messageId = parseInt(messageDiv.dataset.messageId);
                    if (isNaN(messageId) || messageDiv.dataset.isWelcomeMessage === 'true') return;

                    const isUser = messageDiv.classList.contains('user-message');
                    const role = isUser ? 'user' : 'assistant';
                    let count = 0;

                    for (let msg of AppState.conversationHistory) {{
                        if (msg.role === role) {{
                            if ((isUser && count === userIdx) || (!isUser && count === assistantIdx)) {{
                                if (msg.messageId !== messageId) msg.messageId = messageId;
                                break;
                            }}
                            count++;
                        }}
                    }}

                    if (isUser) userIdx++;
                    else assistantIdx++;
                }});
            }},

            clear() {{
                localStorage.removeItem(this.STORAGE_KEY);
                AppState.conversationHistory = [];
                AppState.messageIdCounter = 0;
                DOM.chatMessages.innerHTML = '';
                MessageManager.addMessage('assistant', t('welcome_message'), -1, true);
                UIController.updateContextInfo();
            }},

            hasCache() {{
                return localStorage.getItem(this.STORAGE_KEY) !== null;
            }}
        }};

        // ============================================
        // SVG Icon Constants
        // ============================================
        const SVGIcons = {{
            copy: `<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
                <path d="M4 2a2 2 0 0 1 2-2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V2Zm2-1a1 1 0 0 0-1 1v8a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1V2a1 1 0 0 0-1-1H6ZM2 5a1 1 0 0 0-1 1v8a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1v-1h1v1a2 2 0 0 1-2 2H2a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h1v1H2Z"/>
            </svg>`,
            edit: `<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
                <path d="M12.146.146a.5.5 0 0 1 .708 0l3 3a.5.5 0 0 1 0 .708l-10 10a.5.5 0 0 1-.168.11l-5 2a.5.5 0 0 1-.65-.65l2-5a.5.5 0 0 1 .11-.168l10-10zM11.207 2.5 13.5 4.793 14.793 3.5 12.5 1.207 11.207 2.5zm1.586 3L10.5 3.207 4 9.707V10h.5a.5.5 0 0 1 .5.5v.5h.5a.5.5 0 0 1 .5.5v.5h.293l6.5-6.5zm-9.761 5.175-.106.106-1.528 3.821 3.821-1.528.106-.106A.5.5 0 0 1 5 12.5V12h-.5a.5.5 0 0 1-.5-.5V11h-.5a.5.5 0 0 1-.468-.325z"/>
            </svg>`,
            clock: `<svg width="12" height="12" viewBox="0 0 16 16" fill="currentColor" style="margin-right: 4px;">
                <path d="M8 15A7 7 0 1 1 8 1a7 7 0 0 1 0 14zm0 1A8 8 0 1 0 8 0a8 8 0 0 0 0 16z"/>
                <path d="M7.5 3a.5.5 0 0 1 .5.5v5.21l3.248 1.856a.5.5 0 0 1-.496.868l-3.5-2A.5.5 0 0 1 7 9V3.5a.5.5 0 0 1 .5-.5z"/>
            </svg>`,
            check: `<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
                <path d="M13.854 3.646a.5.5 0 0 1 0 .708l-7 7a.5.5 0 0 1-.708 0l-3.5-3.5a.5.5 0 1 1 .708-.708L6.5 10.293l6.646-6.647a.5.5 0 0 1 .708 0z"/>
            </svg>`,
            paperclip: `<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
                <path d="M4.5 3a2.5 2.5 0 0 1 5 0v9a1.5 1.5 0 0 1-3 0V5a.5.5 0 0 1 1 0v7a.5.5 0 0 0 1 0V3a1.5 1.5 0 1 0-3 0v9a2.5 2.5 0 0 0 5 0V5a.5.5 0 0 1 1 0v7a3.5 3.5 0 1 1-7 0V3z"/>
            </svg>`,
            regenerate: `<svg width="16" height="16" viewBox="0 0 16 16" fill="currentColor">
                <path fill-rule="evenodd" d="M8 3a5 5 0 1 0 4.546 2.914.5.5 0 0 1 .908-.417A6 6 0 1 1 8 2v1z"/>
                <path d="M8 4.466V.534a.25.25 0 0 1 .41-.192l2.36 1.966c.12.1.12.284 0 .384L8.41 4.658A.25.25 0 0 1 8 4.466z"/>
            </svg>`
        }};

        // ============================================
        // Utility Functions Class
        // ============================================
        class Utils {{
            static escapeHtml(text) {{
                const div = document.createElement('div');
                div.textContent = text;
                return div.innerHTML;
            }}

            static formatFileSize(bytes) {{
                if (bytes === 0) return '0 Bytes';
                const k = 1024;
                const sizes = ['Bytes', 'KB', 'MB', 'GB'];
                const i = Math.floor(Math.log(bytes) / Math.log(k));
                return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
            }}

            static createElement(tag, className, content) {{
                const element = document.createElement(tag);
                if (className) element.className = className;
                if (content) {{
                    if (typeof content === 'string') {{
                        element.textContent = content;
                    }} else if (content instanceof HTMLElement) {{
                        element.appendChild(content);
                    }}
                }}
                return element;
            }}
        }}

        // ============================================
        // UI Controller
        // ============================================
        window.UIController = {{
            scrollToBottom(force = false) {{
                // Smart scroll logic:
                // - If force=true: always scroll to bottom (used at message start)
                // - If force=false: scroll only if user hasn't manually scrolled up (used during generation)
                // This allows user to scroll up to read history while new content auto-scrolls when at bottom
                if (!AppState.userScrolled || force) {{
                    DOM.chatMessages.scrollTop = DOM.chatMessages.scrollHeight;
                }}
            }},

            scrollToMessage(messageDiv) {{
                // Scroll specific message into view without forcing to bottom
                if (messageDiv) {{
                    messageDiv.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
                }}
            }},

            updateStatus(message, isError = false) {{
                DOM.status.textContent = message;
                DOM.status.style.color = isError ? '#e74c3c' : '#6c757d';

                if (message === t('reply_completed') && !AppState.isRegenerating) {{
                    setTimeout(() => {{
                        if (AppState.isGenerating) {{
                            ChatSendManager.resetSendState();
                        }}
                    }}, CONFIG.UI_STATE_RESET_DELAY_MS);
                }}
            }},

            updateButtonState() {{
                if (AppState.isGenerating) {{
                    DOM.sendButton.textContent = t('ui_stop_button');
                    DOM.sendButton.classList.add('stop-mode');
                }} else {{
                    DOM.sendButton.textContent = t('ui_send_button');
                    DOM.sendButton.classList.remove('stop-mode');
                }}
            }},

            updateContextInfo() {{
                const userDivs = DOM.chatMessages.querySelectorAll('.message.user-message');
                const assistantDivs = DOM.chatMessages.querySelectorAll('.message.assistant-message');

                let totalUserVersions = 0;
                let totalAssistantVersions = 0;
                let totalAssistantChars = 0;
                let hasWelcomeMessage = false;

                const countVersions = (messageDiv, isAssistant = false) => {{
                    if (messageDiv.dataset.versions) {{
                        try {{
                            const versions = JSON.parse(messageDiv.dataset.versions);
                            const count = versions.length || 1;
                            if (isAssistant) {{
                                versions.forEach(v => {{
                                    if (v.content) totalAssistantChars += v.content.length;
                                }});
                            }}
                            return count;
                        }} catch(e) {{
                            return 1;
                        }}
                    }}
                    if (isAssistant) {{
                        const contentDiv = messageDiv.querySelector('.message-content');
                        if (contentDiv) totalAssistantChars += contentDiv.textContent.length;
                    }}
                    return 1;
                }};

                userDivs.forEach(div => {{
                    totalUserVersions += countVersions(div);
                }});

                assistantDivs.forEach(div => {{
                    if (div.dataset.isWelcomeMessage === 'true') {{
                        hasWelcomeMessage = true;
                        return;
                    }}
                    totalAssistantVersions += countVersions(div, true);
                }});

                const rounds = Math.max(userDivs.length, assistantDivs.length - (hasWelcomeMessage ? 1 : 0));
                const totalMessages = totalUserVersions + totalAssistantVersions;
                const k = Math.floor(totalAssistantChars / 1000);
                const charDisplay = k > 0 ? `${{k}}k ${{t('chars')}}` : `${{totalAssistantChars}} ${{t('chars')}}`;

                const badge = DOM.contextInfo.querySelector('span');
                badge.textContent = `${{rounds}} ${{t('rounds')}} | ${{totalMessages}} ${{t('messages_count')}} | ${{charDisplay}}`;

                const displayedAssistantCount = assistantDivs.length - (hasWelcomeMessage ? 1 : 0);
                DOM.contextInfo.title = totalAssistantVersions > displayedAssistantCount ? t('includes_regenerated_versions') : '';
            }},            toggleSettingsPanel() {{
                DOM.settingsPanel.classList.toggle('hidden');
            }},
        }};

        // Click left panel border (separator) and hamburger button to control show/hide
        DOM.settingsPanel.addEventListener('click', (e) => {{
            const rect = DOM.settingsPanel.getBoundingClientRect();
            const clickX = e.clientX - rect.left;
            const panelWidth = rect.width;

            // Panel visible: click right 40px area (including border and hamburger expansion) to toggle
            // Panel hidden: entire element clickable (width is 0, so any click triggers)
            if (DOM.settingsPanel.classList.contains('hidden') || clickX > panelWidth - 40) {{
                UIController.toggleSettingsPanel();
                e.stopPropagation();
            }}
        }});

        // Enhanced click detection in hidden state - click left screen area to expand
        document.addEventListener('click', (e) => {{
            if (DOM.settingsPanel.classList.contains('hidden') && e.clientX <= 40) {{
                // Exclude clicks on toolbar buttons and their children
                const isToolbarClick = e.target.closest('.toolbar-btn') ||
                                      e.target.closest('.toolbar') ||
                                      e.target.closest('#uploadButton') ||
                                      e.target.closest('#clearContextBtn') ||
                                      e.target.closest('#clearCacheBtn');

                if (!isToolbarClick) {{
                    UIController.toggleSettingsPanel();
                    e.stopPropagation();
                }}
            }}
        }});

        // Clear context
        DOM.clearContextBtn.addEventListener('click', () => {{
            if (AppState.conversationHistory.length === 0) {{
                UIController.updateStatus(t('context_already_empty'));
                return;
            }}
            if (confirm(t('confirm_clear_context'))) {{
                // Stop generation if in progress
                if (AppState.isGenerating && AppState.abortController) {{
                    AppState.abortController.abort();
                }}

                // Clear state
                AppState.conversationHistory = [];
                AppState.isGenerating = false;
                AppState.abortController = null;
                DOM.userInput.disabled = false;

                // Update UI
                UIController.updateContextInfo();
                UIController.updateButtonState();
                UIController.updateStatus(t('context_cleared'));

                // Save to localStorage
                CacheManager.save();
            }}
        }});

        // Clear cache
        DOM.clearCacheBtn.addEventListener('click', () => {{
            if (!CacheManager.hasCache()) {{
                UIController.updateStatus(t('cache_already_empty'));
                return;
            }}
            if (confirm(t('confirm_clear_cache'))) {{
                CacheManager.clear();
                UIController.updateStatus(t('cache_cleared'));
            }}
        }});

        // ============================================
        // Regenerate Feature - Fully Optimized for Continuous Clicks
        // ============================================

        // Regenerate Manager - handles regeneration from message actions
        const RegenerateManager = {{
            async execute(targetMessageDiv = null, buttonElement = null) {{
                if (AppState.isRegenerating) {{
                    UIController.updateStatus(t('regeneration_in_progress'), true);
                    if (buttonElement && !buttonElement.classList.contains('regenerate-spinning')) {{
                        buttonElement.classList.add('regenerate-spinning');
                    }}
                    return;
                }}

                if (AppState.isGenerating && !AppState.isRegenerating) {{
                    UIController.updateStatus(t('wait_generation_complete'), true);
                    return;
                }}

                if (buttonElement) buttonElement.classList.add('regenerate-spinning');

                AppState.isRegenerating = true;
                AppState.isGenerating = true;
                UIController.updateButtonState();
                DOM.userInput.disabled = true;

                try {{
                    let lastAssistantDiv = targetMessageDiv;
                    let lastAssistantIndex = -1;

                    if (targetMessageDiv) {{
                        const messageId = parseInt(targetMessageDiv.dataset.messageId);
                        this._syncMessageIdsBeforeSearch();

                        for (let i = AppState.conversationHistory.length - 1; i >= 0; i--) {{
                            if (AppState.conversationHistory[i].role === 'assistant' &&
                                AppState.conversationHistory[i].messageId === messageId) {{
                                lastAssistantIndex = i;
                                break;
                            }}
                        }}
                    }} else {{
                        for (let i = AppState.conversationHistory.length - 1; i >= 0; i--) {{
                            if (AppState.conversationHistory[i].role === 'assistant') {{
                                lastAssistantIndex = i;
                                break;
                            }}
                        }}

                        if (lastAssistantIndex === -1) {{
                            UIController.updateStatus(t('no_messages_to_regenerate'));
                            this._cleanup(buttonElement);
                            return;
                        }}

                        const lastAssistantMessage = AppState.conversationHistory[lastAssistantIndex];
                        const allMessages = DOM.chatMessages.querySelectorAll('.message.assistant-message');

                        for (let i = allMessages.length - 1; i >= 0; i--) {{
                            const messageId = parseInt(allMessages[i].dataset.messageId);
                            if (messageId === lastAssistantMessage.messageId) {{
                                lastAssistantDiv = allMessages[i];
                                break;
                            }}
                        }}
                    }}

                    if (!lastAssistantDiv || lastAssistantIndex === -1) {{
                        UIController.updateStatus(t('no_messages_to_regenerate'));
                        this._cleanup(buttonElement);
                        return;
                    }}

                    const currentVersionIdx = parseInt(lastAssistantDiv.dataset.currentVersion || '0');
                    const versions = JSON.parse(lastAssistantDiv.dataset.versions || '[]');
                    const currentVersionContent = versions[currentVersionIdx]?.content || '';

                    if (lastAssistantIndex >= 0 && lastAssistantIndex < AppState.conversationHistory.length) {{
                        AppState.conversationHistory[lastAssistantIndex].content = currentVersionContent;
                    }}

                    const deletedMessage = AppState.conversationHistory.splice(lastAssistantIndex, 1)[0];

                    UIController.updateStatus(t('generating'));
                    UIController.updateContextInfo();

                    AppState.abortController = new AbortController();
                    const params = ChatSendManager.getRequestParams();
                    const requestData = ChatSendManager.buildRequestData(params);
                    AppState.regeneratingMessageDiv = lastAssistantDiv;

                    try {{
                        if (params.stream) {{
                            await new StreamResponseHandler(requestData).handleStream();
                        }} else {{
                            await new NormalResponseHandler(requestData).handleNormal();
                        }}
                        UIController.updateStatus(t('reply_completed'));
                    }} catch (error) {{
                        if (error.name !== 'AbortError') {{
                            AppState.conversationHistory.splice(lastAssistantIndex, 0, deletedMessage);
                            UIController.updateContextInfo();
                        }}
                        throw error;
                    }}

                }} catch (error) {{
                    if (error.name === 'AbortError') {{
                        UIController.updateStatus(t('regeneration_stopped'));
                    }} else {{
                        UIController.updateStatus(t('regeneration_failed') + ': ' + error.message);
                    }}
                }} finally {{
                    this._cleanup(buttonElement);
                }}
            }},

            _cleanup(buttonElement) {{
                if (buttonElement) buttonElement.classList.remove('regenerate-spinning');
                AppState.isRegenerating = false;
                AppState.regeneratingMessageDiv = null;
                AppState.isGenerating = false;
                AppState.abortController = null;
                DOM.userInput.disabled = false;
                UIController.updateButtonState();
            }},

            _syncMessageIdsBeforeSearch() {{
                const allMessages = DOM.chatMessages.querySelectorAll('.message');
                let userHistoryIdx = 0;
                let assistantHistoryIdx = 0;

                allMessages.forEach((messageDiv) => {{
                    const messageId = parseInt(messageDiv.dataset.messageId);
                    if (isNaN(messageId) || messageDiv.dataset.isWelcomeMessage === 'true') return;

                    const isUser = messageDiv.classList.contains('user-message');
                    let targetHistoryMsg = null;

                    if (isUser) {{
                        let count = 0;
                        for (let i = 0; i < AppState.conversationHistory.length; i++) {{
                            if (AppState.conversationHistory[i].role === 'user') {{
                                if (count === userHistoryIdx) {{
                                    targetHistoryMsg = AppState.conversationHistory[i];
                                    break;
                                }}
                                count++;
                            }}
                        }}
                        userHistoryIdx++;
                    }} else {{
                        let count = 0;
                        for (let i = 0; i < AppState.conversationHistory.length; i++) {{
                            if (AppState.conversationHistory[i].role === 'assistant') {{
                                if (count === assistantHistoryIdx) {{
                                    targetHistoryMsg = AppState.conversationHistory[i];
                                    break;
                                }}
                                count++;
                            }}
                        }}
                        assistantHistoryIdx++;
                    }}

                    if (targetHistoryMsg && targetHistoryMsg.messageId !== messageId) {{
                        targetHistoryMsg.messageId = messageId;
                    }}
                }});
            }}
        }};

        // Scroll control - detect if user scrolled up
        DOM.chatMessages.addEventListener('scroll', () => {{
            // Consider at bottom if within 100px of the end (allow small scroll variations)
            const isAtBottom = DOM.chatMessages.scrollHeight - DOM.chatMessages.scrollTop - DOM.chatMessages.clientHeight < 100;
            AppState.userScrolled = !isAtBottom;
        }});

        // ============================================
        // Message Manager
        // ============================================
        const MessageManager = {{
            buildRequestMessages(systemPrompt = '') {{
                const messages = [];
                if (systemPrompt) messages.push({{ role: 'system', content: systemPrompt }});

                const filtered = AppState.conversationHistory.filter(m => (
                    (m.role === 'user' || m.role === 'assistant') &&
                    typeof m.content === 'string' &&
                    m.content.trim().length > 0
                ));

                messages.push(...filtered);
                return messages;
            }},

            formatMessageContent(content) {{
                const thinkRegex = /<think>([\\s\\S]*?)<\\/think>/g;
                let formattedHtml = '';
                let lastIndex = 0;
                let match;
                let matchCount = 0;

                while ((match = thinkRegex.exec(content)) !== null) {{
                    matchCount++;

                    if (match.index > lastIndex) {{
                        const beforeText = content.substring(lastIndex, match.index);
                        formattedHtml += Utils.escapeHtml(beforeText).replace(/\\n/g, '<br>');
                    }}

                    const thinkContent = match[1].trim();
                    if (thinkContent) {{
                        formattedHtml += '<div class="think-block">';
                        formattedHtml += '<div class="think-header">💭 ' + t('thinking') + '</div>';
                        formattedHtml += '<div class="think-content">' +
                            Utils.escapeHtml(thinkContent).replace(/\\n/g, '<br>') + '</div>';
                        formattedHtml += '</div>';
                    }}

                    lastIndex = match.index + match[0].length;
                }}

                if (matchCount === 0 && content.includes('</think>')) {{
                    const closeThinkIndex = content.indexOf('</think>');

                    if (closeThinkIndex > 0) {{
                        const thinkContent = content.substring(0, closeThinkIndex).trim();

                        if (thinkContent) {{
                            formattedHtml += '<div class="think-block">';
                            formattedHtml += '<div class="think-header">💭 ' + t('thinking') + '</div>';
                            formattedHtml += '<div class="think-content">' +
                                Utils.escapeHtml(thinkContent).replace(/\\n/g, '<br>') + '</div>';
                            formattedHtml += '</div>';
                        }}

                        const afterThink = content.substring(closeThinkIndex + 8).trim();
                        if (afterThink) {{
                            formattedHtml += Utils.escapeHtml(afterThink).replace(/\\n/g, '<br>');
                        }}

                        return formattedHtml;
                    }}
                }}

                if (lastIndex < content.length) {{
                    const remainingText = content.substring(lastIndex);
                    const openThinkIndex = remainingText.indexOf('<think>');

                    if (openThinkIndex !== -1) {{
                        if (openThinkIndex > 0) {{
                            formattedHtml += Utils.escapeHtml(
                                remainingText.substring(0, openThinkIndex)
                            ).replace(/\\n/g, '<br>');
                        }}

                        const thinkContent = remainingText.substring(openThinkIndex + 7);
                        if (thinkContent) {{
                            formattedHtml += '<div class="think-block" style="opacity: 0.7;">';
                            formattedHtml += '<div class="think-header">💭 ' + t('thinking') + '...</div>';
                            formattedHtml += '<div class="think-content">' +
                                Utils.escapeHtml(thinkContent).replace(/\\n/g, '<br>') + '</div>';
                            formattedHtml += '</div>';
                        }}
                    }} else {{
                        formattedHtml += Utils.escapeHtml(remainingText).replace(/\\n/g, '<br>');
                    }}
                }}

                return formattedHtml || Utils.escapeHtml(content).replace(/\\n/g, '<br>');
            }},

            addMessage(role, content, messageIndex = -1, isWelcomeMessage = false) {{
                const messageDiv = Utils.createElement('div',
                    role === 'user' ? 'message user-message' : 'message assistant-message');

                if (messageIndex === -1) {{
                    messageIndex = AppState.conversationHistory.length - 1;
                }}

                // Assign unique ID to message and store in DOM
                const messageId = AppState.messageIdCounter++;
                messageDiv.dataset.messageId = messageId;

                // Store message ID in history
                if (messageIndex >= 0 && messageIndex < AppState.conversationHistory.length) {{
                    AppState.conversationHistory[messageIndex].messageId = messageId;
                }}

                if (role === 'user') {{
                    this._buildUserMessage(messageDiv, content, messageIndex);
                }} else {{
                    this._buildAssistantMessage(messageDiv, content, isWelcomeMessage);
                }}

                DOM.chatMessages.appendChild(messageDiv);
                UIController.scrollToBottom();
            }},

            _buildUserMessage(messageDiv, content, messageIndex) {{
                // Get API content from conversationHistory (contains attachment marker)
                let apiContent = content;
                if (messageIndex >= 0 && messageIndex < AppState.conversationHistory.length) {{
                    apiContent = AppState.conversationHistory[messageIndex].content;
                }}

                // Initialize user message version data - store both display and API content
                const fileMarkerIndex = content.indexOf('\\n\\n' + t('attachments_label') + ':');
                const textContent = fileMarkerIndex !== -1 ? content.substring(0, fileMarkerIndex) : content;

                messageDiv.dataset.versions = JSON.stringify([
                    {{
                        content: textContent,  // Display content (text only)
                        apiContent: apiContent,  // API content (with [[[ATTACHMENTS]]] marker)
                        timestamp: Date.now()
                    }}
                ]);
                messageDiv.dataset.currentVersion = "0";

                const contentWrapper = Utils.createElement('div', 'message-content-wrapper');
                const senderDiv = Utils.createElement('div', 'message-sender');

                // Store initial index in dataset for later dynamic lookup
                messageDiv.dataset.initialIndex = messageIndex;

                // Check for attachment info
                let fileInfo = null;

                if (fileMarkerIndex !== -1) {{
                    // Separate text content and attachment info
                    fileInfo = content.substring(fileMarkerIndex + 2); // Skip leading newlines

                    // Create text content area
                    const contentDiv = Utils.createElement('div', 'message-content', textContent);
                    contentWrapper.appendChild(senderDiv);
                    contentWrapper.appendChild(contentDiv);

                    // Create attachment info area
                    const fileInfoDiv = Utils.createElement('div', 'message-file-info');
                    fileInfoDiv.textContent = fileInfo;
                    contentWrapper.appendChild(fileInfoDiv);
                }} else {{
                    // Plain text message
                    const contentDiv = Utils.createElement('div', 'message-content', content);
                    contentWrapper.appendChild(senderDiv);
                    contentWrapper.appendChild(contentDiv);
                }}

                const actionsDiv = this._createMessageActions(messageDiv, content);
                const editArea = this._createEditArea(messageDiv, content);

                contentWrapper.appendChild(editArea);
                contentWrapper.appendChild(actionsDiv);  // Action buttons below content
                messageDiv.appendChild(contentWrapper);
            }},

            _buildAssistantMessage(messageDiv, content, isWelcomeMessage = false) {{
                // Initialize version data
                messageDiv.dataset.versions = JSON.stringify([
                    {{ content: content, timestamp: Date.now() }}
                ]);
                messageDiv.dataset.currentVersion = "0";

                // Mark welcome message in dataset
                if (isWelcomeMessage) {{
                    messageDiv.dataset.isWelcomeMessage = 'true';
                }}

                // Create sender row (empty for assistant, no version control here)
                const senderDiv = Utils.createElement('div', 'message-sender');

                // Create content area
                const contentDiv = Utils.createElement('div', 'message-content');
                contentDiv.innerHTML = this.formatMessageContent(content);

                // Create action buttons area (welcome message doesn't show version controls)
                const actionsDiv = this._createAssistantActions(messageDiv, !isWelcomeMessage);

                // Assemble message structure
                messageDiv.appendChild(senderDiv);
                messageDiv.appendChild(contentDiv);
                messageDiv.appendChild(actionsDiv);
            }},

            _createAssistantActions(messageDiv, showVersionControls = true) {{
                const actionsDiv = Utils.createElement('div', 'message-actions');

                // Copy button
                const copyBtn = Utils.createElement('button', 'message-action-btn message-copy-btn');
                copyBtn.innerHTML = SVGIcons.copy;
                copyBtn.title = t('copy');
                copyBtn.onclick = () => {{
                    const versions = JSON.parse(messageDiv.dataset.versions);
                    const currentIdx = parseInt(messageDiv.dataset.currentVersion);
                    const currentContent = versions[currentIdx].content;
                    this.copyMessage(currentContent, copyBtn);
                }};
                actionsDiv.appendChild(copyBtn);

                // Only show regenerate and version control if showVersionControls is true
                if (showVersionControls) {{
                    // Regenerate button
                    const regenerateBtn = Utils.createElement('button', 'message-action-btn message-regenerate-btn');
                    regenerateBtn.innerHTML = SVGIcons.regenerate;
                    regenerateBtn.title = t('ui_regenerate');
                    regenerateBtn.dataset.messageId = messageDiv.dataset.messageId;
                    regenerateBtn.onclick = (e) => {{
                        e.stopPropagation();
                        this.triggerRegenerate(messageDiv);
                    }};
                    actionsDiv.appendChild(regenerateBtn);

                    // Version control
                    const versionControl = this._createVersionControl(messageDiv);
                    actionsDiv.appendChild(versionControl);
                }}

                return actionsDiv;
            }},

            _createVersionControl(messageDiv) {{
                const versionControl = Utils.createElement('div', 'version-control');

                // Previous version button
                const prevBtn = Utils.createElement('button', 'version-btn message-action-btn');
                prevBtn.innerHTML = '◀';
                prevBtn.title = t('prev_version');
                prevBtn.onclick = () => this.switchVersion(messageDiv, 'prev');

                // Version info display
                const versionInfo = Utils.createElement('span', 'version-info');
                this._updateVersionInfo(messageDiv, versionInfo, prevBtn, null);

                // Next version button
                const nextBtn = Utils.createElement('button', 'version-btn message-action-btn');
                nextBtn.innerHTML = '▶';
                nextBtn.title = t('next_version');
                nextBtn.onclick = () => this.switchVersion(messageDiv, 'next');

                // Update button state
                this._updateVersionInfo(messageDiv, versionInfo, prevBtn, nextBtn);

                versionControl.appendChild(prevBtn);
                versionControl.appendChild(versionInfo);
                versionControl.appendChild(nextBtn);

                return versionControl;
            }},

            _updateVersionInfo(messageDiv, versionInfo, prevBtn, nextBtn) {{
                const versions = JSON.parse(messageDiv.dataset.versions || '[]');
                const currentIdx = parseInt(messageDiv.dataset.currentVersion || '0');
                const total = versions.length;

                // Check if element exists
                if (versionInfo) {{
                    versionInfo.textContent = `${{currentIdx + 1}} / ${{total}}`;
                    versionInfo.title = `${{t('version')}} ${{currentIdx + 1}} / ${{total}}`;
                }}

                if (prevBtn) {{
                    prevBtn.disabled = currentIdx === 0;
                }}
                if (nextBtn) {{
                    nextBtn.disabled = currentIdx === total - 1;
                }}
            }},

            switchVersion(messageDiv, direction) {{
                const versions = JSON.parse(messageDiv.dataset.versions);
                let currentIdx = parseInt(messageDiv.dataset.currentVersion);

                if (direction === 'prev' && currentIdx > 0) {{
                    currentIdx--;
                }} else if (direction === 'next' && currentIdx < versions.length - 1) {{
                    currentIdx++;
                }} else {{
                    return; // Invalid operation
                }}

                // Cache DOM queries
                const contentDiv = messageDiv.querySelector('.message-content');
                const versionInfo = messageDiv.querySelector('.version-info');
                const prevBtn = messageDiv.querySelector('.version-btn:first-child');
                const nextBtn = messageDiv.querySelector('.version-btn:last-child');

                // Store scroll position before update
                const scrollBefore = DOM.chatMessages.scrollTop;

                // Update current version index and content
                messageDiv.dataset.currentVersion = String(currentIdx);
                contentDiv.innerHTML = this.formatMessageContent(versions[currentIdx].content);

                // Prevent scroll jumping: restore scroll position
                DOM.chatMessages.scrollTop = scrollBefore;

                // Update conversationHistory using messageId
                const messageId = parseInt(messageDiv.dataset.messageId);
                for (let i = 0; i < AppState.conversationHistory.length; i++) {{
                    if (AppState.conversationHistory[i].messageId === messageId) {{
                        AppState.conversationHistory[i].content = versions[currentIdx].apiContent || versions[currentIdx].content;
                        break;
                    }}
                }}

                // Update version control UI
                this._updateVersionInfo(messageDiv, versionInfo, prevBtn, nextBtn);

                // Link-switch corresponding user message version
                if (messageDiv.classList.contains('assistant-message')) {{
                    this._switchLinkedUserVersion(messageDiv, currentIdx);
                }}

                UIController.updateContextInfo();
                CacheManager.save();
            }},

            _switchLinkedUserVersion(assistantDiv, versionIdx) {{
                // Find previous user message
                let prevSibling = assistantDiv.previousSibling;
                while (prevSibling && (!prevSibling.classList || !prevSibling.classList.contains('user-message'))) {{
                    prevSibling = prevSibling.previousSibling;
                }}

                if (!prevSibling) return;

                // Cache DOM elements
                const userContentDiv = prevSibling.querySelector('.message-content');
                let userVersions = JSON.parse(prevSibling.dataset.versions || '[]');
                const userMessageId = parseInt(prevSibling.dataset.messageId);

                // Initialize versions array if empty
                if (userVersions.length === 0) {{
                    const currentContent = userContentDiv ? userContentDiv.textContent : '';
                    let apiContent = currentContent;

                    // Find API content from history
                    for (let i = 0; i < AppState.conversationHistory.length; i++) {{
                        if (AppState.conversationHistory[i].messageId === userMessageId) {{
                            apiContent = AppState.conversationHistory[i].content;
                            break;
                        }}
                    }}

                    userVersions.push({{
                        content: currentContent,
                        apiContent: apiContent,
                        timestamp: Date.now()
                    }});
                }}

                // Extend versions array if needed
                while (userVersions.length <= versionIdx) {{
                    const lastVersion = userVersions[userVersions.length - 1];
                    userVersions.push({{
                        content: lastVersion.content,
                        apiContent: lastVersion.apiContent || lastVersion.content,
                        timestamp: Date.now(),
                        placeholder: true
                    }});
                }}

                // Update UI and history
                prevSibling.dataset.versions = JSON.stringify(userVersions);
                prevSibling.dataset.currentVersion = String(versionIdx);

                if (userContentDiv) {{
                    userContentDiv.textContent = userVersions[versionIdx].content;
                }}

                // Update conversation history
                for (let i = 0; i < AppState.conversationHistory.length; i++) {{
                    if (AppState.conversationHistory[i].messageId === userMessageId) {{
                        AppState.conversationHistory[i].content = userVersions[versionIdx].apiContent || userVersions[versionIdx].content;
                        break;
                    }}
                }}
            }},

            addVersionToAssistant(messageDiv, newContent) {{
                // Parse or initialize versions
                let versions = [];
                if (messageDiv.dataset.versions && messageDiv.dataset.versions !== 'undefined') {{
                    try {{
                        versions = JSON.parse(messageDiv.dataset.versions);
                    }} catch (e) {{
                        versions = [];
                    }}
                }}

                // Add new version
                versions.push({{ content: newContent, timestamp: Date.now() }});
                messageDiv.dataset.versions = JSON.stringify(versions);
                messageDiv.dataset.currentVersion = String(versions.length - 1);

                // Cache DOM elements
                const contentDiv = messageDiv.querySelector('.message-content');
                let actionsDiv = messageDiv.querySelector('.message-actions');

                // Update content
                if (contentDiv) {{
                    contentDiv.innerHTML = this.formatMessageContent(newContent);
                }}

                // Update or create actions with version controls
                if (!actionsDiv) {{
                    actionsDiv = this._createAssistantActions(messageDiv);
                    messageDiv.appendChild(actionsDiv);
                }} else {{
                    const versionControl = actionsDiv.querySelector('.version-control');
                    if (versionControl) {{
                        const versionInfo = versionControl.querySelector('.version-info');
                        const prevBtn = versionControl.querySelector('.version-btn:first-child');
                        const nextBtn = versionControl.querySelector('.version-btn:last-child');
                        this._updateVersionInfo(messageDiv, versionInfo, prevBtn, nextBtn);
                    }}
                }}

                // Sync user message versions
                this._syncUserMessageVersions(messageDiv, versions.length);
            }},

            _syncUserMessageVersions(messageDiv, versionCount) {{
                // Find previous user message
                let prevSibling = messageDiv.previousSibling;
                while (prevSibling && (!prevSibling.classList || !prevSibling.classList.contains('user-message'))) {{
                    prevSibling = prevSibling.previousSibling;
                }}

                if (!prevSibling) return;

                let userVersions = JSON.parse(prevSibling.dataset.versions || '[]');

                // Initialize if empty
                if (userVersions.length === 0) {{
                    const userContentDiv = prevSibling.querySelector('.message-content');
                    const currentContent = userContentDiv ? userContentDiv.textContent : '';
                    const userMessageId = parseInt(prevSibling.dataset.messageId);
                    let apiContent = currentContent;

                    for (let i = 0; i < AppState.conversationHistory.length; i++) {{
                        if (AppState.conversationHistory[i].messageId === userMessageId) {{
                            apiContent = AppState.conversationHistory[i].content;
                            break;
                        }}
                    }}

                    userVersions.push({{
                        content: currentContent,
                        apiContent: apiContent,
                        timestamp: Date.now()
                    }});
                }}

                // Extend to match assistant version count
                while (userVersions.length < versionCount) {{
                    const lastVersion = userVersions[userVersions.length - 1];
                    userVersions.push({{
                        content: lastVersion.content,
                        apiContent: lastVersion.apiContent || lastVersion.content,
                        timestamp: Date.now(),
                        placeholder: true
                    }});
                }}

                prevSibling.dataset.versions = JSON.stringify(userVersions);
                prevSibling.dataset.currentVersion = String(versionCount - 1);
            }},

            _createMessageActions(messageDiv, content) {{
                const actionsDiv = Utils.createElement('div', 'message-actions');

                // Copy button - dynamically read content from message div
                const copyBtn = Utils.createElement('button', 'message-action-btn message-copy-btn');
                copyBtn.innerHTML = SVGIcons.copy;
                copyBtn.title = t('copy');
                copyBtn.onclick = () => {{
                    // Dynamically get current content from DOM
                    const contentDiv = messageDiv.querySelector('.message-content');
                    const currentContent = contentDiv ? contentDiv.textContent : content;
                    this.copyMessage(currentContent, copyBtn);
                }};

                // Edit button
                const editBtn = Utils.createElement('button', 'message-action-btn message-edit-btn');
                editBtn.innerHTML = SVGIcons.edit;
                editBtn.title = t('edit');
                editBtn.onclick = () => {{
                    // Dynamically get current content from DOM
                    const contentDiv = messageDiv.querySelector('.message-content');
                    const currentContent = contentDiv ? contentDiv.textContent : content;
                    this.enableEditMode(messageDiv, currentContent);
                }};

                actionsDiv.appendChild(copyBtn);
                actionsDiv.appendChild(editBtn);
                return actionsDiv;
            }},

            copyMessage(content, button) {{
                if (!button) return;

                const fileMarkerIndex = content.indexOf('\\n\\n' + t('attachments_label') + ':');
                const textToCopy = fileMarkerIndex !== -1 ? content.substring(0, fileMarkerIndex) : content;

                navigator.clipboard.writeText(textToCopy).then(() => {{
                    const originalHTML = button.innerHTML;
                    const originalTitle = button.title;

                    button.innerHTML = SVGIcons.check;
                    button.title = t('copied');

                    setTimeout(() => {{
                        button.innerHTML = originalHTML;
                        button.title = originalTitle;
                    }}, CONFIG.UI_STATUS_CLEAR_DELAY_MS);
                }}).catch(err => {{
                    UIController.updateStatus(t('copy_failed'), true);
                }});
            }},            triggerRegenerate(messageDiv, buttonElement = null) {{
                const messageId = parseInt(messageDiv.dataset.messageId);

                if (AppState.isRegenerating) {{
                    UIController.updateStatus(t('regeneration_in_progress'), true);
                    return;
                }}

                if (AppState.isGenerating && !AppState.isRegenerating) {{
                    UIController.updateStatus(t('wait_generation_complete'), true);
                    return;
                }}

                const regenerateBtn = buttonElement || messageDiv.querySelector('.message-regenerate-btn');
                if (regenerateBtn) regenerateBtn.classList.add('regenerate-spinning');

                RegenerateManager.execute(messageDiv, regenerateBtn);
            }},

            _createEditArea(messageDiv, content) {{
                const editArea = Utils.createElement('div', 'message-edit-area');
                const textarea = document.createElement('textarea');

                // Add id and name attributes to conform with form standard
                const uniqueId = `edit-textarea-${{Date.now()}}-${{Math.random().toString(36).substr(2, 9)}}`;
                textarea.id = uniqueId;
                textarea.name = uniqueId;

                // Only extract plain text, exclude attachment info
                let textContent = content;
                const fileMarkerIndex = content.indexOf('\\n\\n' + t('attachments_label') + ':');
                if (fileMarkerIndex !== -1) {{
                    textContent = content.substring(0, fileMarkerIndex);
                }}
                textarea.value = textContent;

                const buttonsDiv = Utils.createElement('div', 'message-edit-buttons');

                const saveBtn = Utils.createElement('button', 'message-edit-save', t('resend'));
                saveBtn.onclick = () => this.saveEdit(messageDiv, textarea);

                const cancelBtn = Utils.createElement('button', 'message-edit-cancel', t('cancel'));
                cancelBtn.onclick = () => this.cancelEdit(messageDiv);

                buttonsDiv.appendChild(saveBtn);
                buttonsDiv.appendChild(cancelBtn);
                editArea.appendChild(textarea);
                editArea.appendChild(buttonsDiv);

                return editArea;
            }},

            enableEditMode(messageDiv, content) {{
                const contentDiv = messageDiv.querySelector('.message-content');
                let editArea = messageDiv.querySelector('.message-edit-area');

                // If edit area doesn't exist (e.g., loaded from old cache), create it
                if (!editArea) {{
                    editArea = this._createEditArea(messageDiv, content);
                    const contentWrapper = messageDiv.querySelector('.message-content').parentElement;
                    const actionsDiv = messageDiv.querySelector('.message-actions');
                    contentWrapper.insertBefore(editArea, actionsDiv);
                }} else {{
                    // Edit area exists but may need updates
                    const textarea = editArea.querySelector('textarea');
                    const saveBtn = editArea.querySelector('.message-edit-save');
                    const cancelBtn = editArea.querySelector('.message-edit-cancel');

                    // Update textarea with current displayed content (in case version switched)
                    if (textarea) {{
                        // Extract plain text, exclude attachment info
                        let textContent = content;
                        const fileMarkerIndex = content.indexOf('\\n\\n' + t('attachments_label') + ':');
                        if (fileMarkerIndex !== -1) {{
                            textContent = content.substring(0, fileMarkerIndex);
                        }}
                        textarea.value = textContent;
                    }}

                    // Re-bind events (may be lost from cache load)
                    if (saveBtn && textarea) {{
                        saveBtn.onclick = () => this.saveEdit(messageDiv, textarea);
                    }}
                    if (cancelBtn) {{
                        cancelBtn.onclick = () => this.cancelEdit(messageDiv);
                    }}
                }}

                contentDiv.style.display = 'none';
                editArea.style.display = 'block';
                editArea.querySelector('textarea').focus();
            }},

            cancelEdit(messageDiv) {{
                const contentDiv = messageDiv.querySelector('.message-content');
                const editArea = messageDiv.querySelector('.message-edit-area');

                contentDiv.style.display = 'block';
                editArea.style.display = 'none';
            }},

            async saveEdit(messageDiv, textarea) {{
                const newContent = textarea.value.trim();
                if (!newContent) {{
                    UIController.updateStatus(t('message_empty'), true);
                    return;
                }}

                if (AppState.isGenerating) {{
                    UIController.updateStatus(t('wait_generation_complete'), true);
                    return;
                }}

                const saveBtn = messageDiv.querySelector('.message-edit-save');
                const cancelBtn = messageDiv.querySelector('.message-edit-cancel');
                saveBtn.disabled = true;
                cancelBtn.disabled = true;
                saveBtn.textContent = t('processing');

                const allMessages = Array.from(DOM.chatMessages.querySelectorAll('.message.user-message'));
                const messageIndex = allMessages.indexOf(messageDiv);

                if (messageIndex === -1) {{
                    UIController.updateStatus(t('message_position_not_found'), true);
                    saveBtn.disabled = false;
                    cancelBtn.disabled = false;
                    saveBtn.textContent = t('resend');
                    return;
                }}

                let historyIndex = 0;
                let userMessageCount = 0;
                for (let i = 0; i < AppState.conversationHistory.length; i++) {{
                    if (AppState.conversationHistory[i].role === 'user') {{
                        if (userMessageCount === messageIndex) {{
                            historyIndex = i;
                            break;
                        }}
                        userMessageCount++;
                    }}
                }}

                const originalMessage = AppState.conversationHistory[historyIndex];
                if (!originalMessage) {{
                    UIController.updateStatus(t('message_position_not_found'), true);
                    saveBtn.disabled = false;
                    cancelBtn.disabled = false;
                    saveBtn.textContent = t('resend');
                    return;
                }}

                const versions = JSON.parse(messageDiv.dataset.versions || '[]');
                const currentVersionIdx = parseInt(messageDiv.dataset.currentVersion || '0');
                const currentVersion = versions[currentVersionIdx] || {{}};
                const originalApiContent = currentVersion.apiContent || originalMessage.content;
                const originalDisplayContent = currentVersion.content || '';

                let finalApiContent = newContent;
                let displayContent = newContent;

                const ATTACHMENT_MARKER = '\\n\\n[[[ATTACHMENTS]]]\\n';
                const apiFileMarkerIndex = originalApiContent.indexOf(ATTACHMENT_MARKER);

                if (apiFileMarkerIndex !== -1) {{
                    const apiFileContent = originalApiContent.substring(apiFileMarkerIndex);
                    finalApiContent = newContent + apiFileContent;

                    const displayAttachmentPattern = new RegExp('\\n\\n' + t('attachments_label') + ':', 'i');
                    const displayFileMatch = originalDisplayContent.match(displayAttachmentPattern);

                    if (displayFileMatch) {{
                        const displayFileMarkerIndex = originalDisplayContent.indexOf(displayFileMatch[0]);
                        const displayFileContent = originalDisplayContent.substring(displayFileMarkerIndex);
                        displayContent = newContent + displayFileContent;
                    }}
                }}

                let nextAssistantDiv = null;
                let nextSibling = messageDiv.nextSibling;

                while (nextSibling) {{
                    if (nextSibling.classList && nextSibling.classList.contains('assistant-message')) {{
                        nextAssistantDiv = nextSibling;
                        break;
                    }}
                    nextSibling = nextSibling.nextSibling;
                }}

                AppState.conversationHistory = AppState.conversationHistory.slice(0, historyIndex + 1);
                AppState.conversationHistory[historyIndex].content = finalApiContent;

                let userVersions = JSON.parse(messageDiv.dataset.versions || '[]');
                userVersions.push({{
                    content: displayContent,
                    apiContent: finalApiContent,
                    timestamp: Date.now()
                }});
                messageDiv.dataset.versions = JSON.stringify(userVersions);
                messageDiv.dataset.currentVersion = String(userVersions.length - 1);

                const contentDiv = messageDiv.querySelector('.message-content');
                contentDiv.textContent = newContent;

                this.cancelEdit(messageDiv);
                UIController.updateContextInfo();
                CacheManager.save();

                const currentCount = parseInt(messageDiv.dataset.resendCount || 0);
                messageDiv.dataset.resendCount = currentCount + 1;

                if (nextAssistantDiv) {{
                    AppState.isRegenerating = true;
                    AppState.regeneratingMessageDiv = nextAssistantDiv;
                }}

                ChatSendManager.prepareForSend();
                UIController.updateStatus(t('thinking_status'));

                const params = ChatSendManager.getRequestParams();
                const requestData = ChatSendManager.buildRequestData(params);

                try {{
                    if (params.stream) {{
                        await new StreamResponseHandler(requestData).handleStream();
                    }} else {{
                        await new NormalResponseHandler(requestData).handleNormal();
                    }}
                    UIController.updateStatus(t('reply_completed'));
                }} catch (error) {{
                    ChatSendManager.handleSendError(error);
                }} finally {{
                    ChatSendManager.resetSendState();
                    saveBtn.disabled = false;
                    cancelBtn.disabled = false;
                    saveBtn.textContent = t('resend');
                }}
            }}
        }};

        // ============================================
        // Chat Send Manager
        // ============================================
        class ChatSendManager {{
            static prepareForSend() {{
                DOM.userInput.disabled = true;
                AppState.isGenerating = true;
                AppState.abortController = new AbortController();
                UIController.updateButtonState();
            }}

            static resetSendState() {{
                DOM.userInput.disabled = false;
                AppState.isGenerating = false;
                AppState.abortController = null;
                // Clean up regeneration flags
                AppState.isRegenerating = false;
                AppState.regeneratingMessageDiv = null;
                UIController.updateButtonState();
                DOM.userInput.focus();

                // Ensure statistics updated after send completes
                UIController.updateContextInfo();
            }}

            static getRequestParams() {{
                return {{
                    stream: DOM.streamMode.checked,
                    temperature: parseFloat(DOM.temperature.value),
                    maxTokens: parseInt(DOM.maxTokens.value),
                    topP: parseFloat(DOM.topP.value),
                    topK: parseInt(DOM.topK.value) || 0,
                    systemPrompt: DOM.systemPrompt.value.trim(),
                    model: DOM.modelName.value.trim()
                }};
            }}

            static buildRequestData(params) {{
                const requestData = {{
                    messages: MessageManager.buildRequestMessages(params.systemPrompt),
                    temperature: params.temperature,
                    max_tokens: params.maxTokens,
                    top_p: params.topP,
                    top_k: params.topK,
                    stream: params.stream
                }};

                if (params.model) {{
                    requestData.model = params.model;
                }}

                // Add UI configured server address and key (if set)
                const mlxServer = DOM.mlxServer.value.trim();
                const apiKey = DOM.apiKey.value.trim();
                if (mlxServer) {{
                    requestData.mlx_server = mlxServer;
                }}
                if (apiKey) {{
                    requestData.api_key = apiKey;
                }}

                return requestData;
            }}

            static handleSendError(error) {{
                const lastMsg = AppState.conversationHistory[AppState.conversationHistory.length - 1];

                if (!lastMsg || lastMsg.role === 'user') {{
                    const errorMsg = this.formatErrorMessage(error);
                    MessageManager.addMessage('assistant', errorMsg, -1, true);  // Mark as system message
                    AppState.conversationHistory.push({{
                        role: 'assistant',
                        content: errorMsg
                    }});
                    UIController.updateContextInfo();
                }}

                if (error.name !== 'AbortError') {{
                    UIController.updateStatus(t('request_failed') + ': ' + error.message, true);
                }}
            }}

            static formatErrorMessage(error) {{
                if (error.isAuthError || error.message.includes('auth') || error.message.includes('Unauthorized')) {{
                    return t('auth_failed_check_key', {{ message: error.message }});
                }} else if (error.message.includes('Failed to fetch')) {{
                    return t('cannot_connect_to_server');
                }} else if (error.message.includes('HTTP')) {{
                    return t('server_error', {{ message: error.message }});
                }} else {{
                    return t('error_occurred', {{ message: error.message }});
                }}
            }}
        }}

        // ============================================
        // Request Retry Helper
        // ============================================
        const RequestRetryHelper = {{
            async fetchWithRetry(requestConfig, maxRetries = CONFIG.UI_MAX_RETRIES) {{
                for (let attempt = 0; attempt < maxRetries; attempt++) {{
                    try {{
                        if (attempt > 0) {{
                            UIController.updateStatus(t('retrying', {{ attempt: attempt, max: maxRetries - 1 }}));
                            await new Promise(resolve => setTimeout(resolve, CONFIG.UI_RETRY_DELAY_MS * attempt));
                        }} else {{
                            UIController.updateStatus(t('connecting_to_server'));
                        }}

                        const fetchPromise = fetch(requestConfig.url, {{
                            method: requestConfig.method || 'POST',
                            headers: requestConfig.headers,
                            body: requestConfig.body,
                            signal: requestConfig.signal
                        }});

                        const httpResponse = requestConfig.useTimeout
                            ? await Promise.race([
                                fetchPromise,
                                new Promise((_, reject) =>
                                    setTimeout(() => reject(new Error(t('request_timeout_seconds', {{ seconds: CONFIG.UI_REQUEST_TIMEOUT_MS / 1000 }}))), CONFIG.UI_REQUEST_TIMEOUT_MS)
                                )
                            ])
                            : await fetchPromise;

                        if (!httpResponse.ok) {{
                            const error = await this.parseHttpError(httpResponse);
                            throw error;
                        }}

                        return httpResponse;

                    }} catch (error) {{
                        if (error.name === 'AbortError' || error.isAuthError) throw error;
                        if (attempt === maxRetries - 1) throw error;
                    }}
                }}
            }},

            async parseHttpError(httpResponse) {{
                let errorMsg = `HTTP ${{httpResponse.status}}`;
                let isAuthError = false;

                try {{
                    const errorData = await httpResponse.json();
                    if (errorData.error?.message) {{
                        errorMsg = errorData.error.message;
                    }} else if (errorData.message) {{
                        errorMsg = errorData.message;
                    }}
                }} catch (e) {{}}

                if (httpResponse.status === CONFIG.HTTP_UNAUTHORIZED) {{
                    errorMsg = t('auth_failed_invalid_key');
                    isAuthError = true;
                }}

                const error = new Error(errorMsg);
                if (isAuthError) error.isAuthError = true;
                return error;
            }}
        }};

        // ============================================
        // Response Error Handler - Unified error handling
        // ============================================
        class ResponseErrorHandler {{
            static handleAbortError(handler) {{
                const fullResponse = handler.fullResponse;
                const isRegenerating = handler.isRegenerating;
                const messageDiv = handler.messageDiv;
                const contentDiv = handler.contentDiv;
                const responseSaved = handler.responseSaved;

                if (fullResponse && !responseSaved) {{
                    const stoppedContent = fullResponse + ' ' + t('stop_label');
                    contentDiv.innerHTML = MessageManager.formatMessageContent(stoppedContent);

                    const messageId = parseInt(messageDiv.dataset.messageId);
                    if (isRegenerating) {{
                        MessageManager.addVersionToAssistant(messageDiv, stoppedContent);
                    }} else {{
                        messageDiv.dataset.versions = JSON.stringify([
                            {{ content: stoppedContent, timestamp: Date.now() }}
                        ]);
                        messageDiv.dataset.currentVersion = "0";
                        const actionsDiv = MessageManager._createAssistantActions(messageDiv);
                        messageDiv.appendChild(actionsDiv);
                    }}

                    AppState.conversationHistory.push({{
                        role: 'assistant',
                        content: stoppedContent,
                        messageId: messageId
                    }});

                    UIController.updateContextInfo();
                    handler.responseSaved = true;
                    CacheManager.save();
                }} else if (!fullResponse && !isRegenerating) {{
                    handler.removeMessage();
                    this._removeOrphanedUserMessage();
                    UIController.updateContextInfo();
                }}
            }}

            static handleGeneralError(handler, error) {{
                const fullResponse = handler.fullResponse;
                const isRegenerating = handler.isRegenerating;
                const messageDiv = handler.messageDiv;
                const contentDiv = handler.contentDiv;
                const responseSaved = handler.responseSaved;

                if (fullResponse && !responseSaved) {{
                    const errorContent = fullResponse + ' ' + t('interrupted_label');
                    contentDiv.innerHTML = MessageManager.formatMessageContent(errorContent);

                    const messageId = parseInt(messageDiv.dataset.messageId);
                    if (isRegenerating) {{
                        MessageManager.addVersionToAssistant(messageDiv, errorContent);
                    }} else {{
                        messageDiv.dataset.versions = JSON.stringify([
                            {{ content: errorContent, timestamp: Date.now() }}
                        ]);
                        messageDiv.dataset.currentVersion = "0";
                        const actionsDiv = MessageManager._createAssistantActions(messageDiv);
                        messageDiv.appendChild(actionsDiv);
                    }}

                    AppState.conversationHistory.push({{
                        role: 'assistant',
                        content: errorContent,
                        messageId: messageId
                    }});

                    UIController.updateContextInfo();
                    handler.responseSaved = true;
                    CacheManager.save();
                }} else if (!isRegenerating) {{
                    handler.removeMessage();
                    this._removeOrphanedUserMessage();
                    UIController.updateContextInfo();
                }}
            }}

            static _removeOrphanedUserMessage() {{
                if (AppState.conversationHistory.length > 0) {{
                    const lastMsg = AppState.conversationHistory[AppState.conversationHistory.length - 1];
                    if (lastMsg?.role === 'user') {{
                        const isOrphaned = AppState.conversationHistory.length === 1 ||
                            AppState.conversationHistory[AppState.conversationHistory.length - 2].role !== 'assistant';
                        if (isOrphaned) {{
                            AppState.conversationHistory.pop();
                        }}
                    }}
                }}
            }}
        }};

        // ============================================
        // Stream Response Handler
        // ============================================
        class StreamResponseHandler {{
            constructor(requestData) {{
                this.requestData = requestData;
                this.reader = null;
                this.messageDiv = null;
                this.contentDiv = null;
                this.fullResponse = '';
                this.responseSaved = false;
                this.isRegenerating = AppState.isRegenerating;
            }}

            createMessageUI() {{
                if (this.isRegenerating && AppState.regeneratingMessageDiv) {{
                    this.messageDiv = AppState.regeneratingMessageDiv;
                    this.contentDiv = this.messageDiv.querySelector('.message-content');
                    if (!this.contentDiv) {{
                        this.contentDiv = Utils.createElement('div', 'message-content');
                        this.messageDiv.appendChild(this.contentDiv);
                    }}

                    this.contentDiv.innerHTML = t('generating') + '...';
                    this.contentDiv.classList.add('streaming-content');
                    UIController.scrollToMessage(this.messageDiv);
                }} else {{
                    this.messageDiv = Utils.createElement('div', 'message assistant-message');
                    const messageId = AppState.messageIdCounter++;
                    this.messageDiv.dataset.messageId = messageId;
                    this.messageDiv.dataset.versions = JSON.stringify([]);
                    this.messageDiv.dataset.currentVersion = "0";

                    const senderDiv = Utils.createElement('div', 'message-sender');
                    this.contentDiv = Utils.createElement('div', 'message-content streaming-content', t('generating') + '...');

                    this.messageDiv.appendChild(senderDiv);
                    this.messageDiv.appendChild(this.contentDiv);
                    DOM.chatMessages.appendChild(this.messageDiv);
                    UIController.scrollToBottom(true);
                }}
            }}

            async handleStream() {{
                this.createMessageUI();

                try {{
                    const requestBody = JSON.stringify(this.requestData);
                    const httpResponse = await RequestRetryHelper.fetchWithRetry({{
                        url: '/v1/chat/completions',
                        method: 'POST',
                        headers: {{'Content-Type': 'application/json'}},
                        body: requestBody,
                        signal: AppState.abortController?.signal,
                        useTimeout: true
                    }});

                    this.reader = httpResponse.body.getReader();
                    await this.processStream();

                }} catch (error) {{
                    this.handleError(error);
                }} finally {{
                    this.cleanup();
                }}
            }}

            async processStream() {{
                const decoder = new TextDecoder();
                let buffer = '';
                let lastChunkTime = Date.now();

                UIController.updateStatus(t('generating') + '...');

                try {{
                    while (true) {{
                        if (Date.now() - lastChunkTime > 60000) {{
                            throw new Error(t('stream_read_timeout'));
                        }}

                        const {{done, value}} = await this.reader.read();
                        if (done) break;

                        lastChunkTime = Date.now();
                        buffer += decoder.decode(value, {{ stream: true }});

                        const lines = buffer.split('\\n');
                        buffer = lines.pop() || '';

                        for (const line of lines) {{
                            if (line.startsWith('data: ')) {{
                                const data = line.slice(6);
                                if (data === '[DONE]') {{
                                    this.saveResponse();
                                    // Don't update status here, let outer layer handle
                                    return; // Normal end, will trigger finally cleanup
                                }}
                                this.processChunk(data);
                            }}
                        }}
                    }}

                    // Stream normal end (done=true)
                    this.saveResponse();
                    // Don't update status here, let outer layer handle
                }} catch (error) {{
                    throw error; // Propagate to handle()'s catch
                }}
            }}

            processChunk(data) {{
                try {{
                    const parsed = JSON.parse(data);
                    const choices = parsed.choices || [];

                    if (choices.length > 0) {{
                        // Support reasoning_content and content fields
                        const delta = choices[0].delta || {{}};
                        const chunk = delta.content || delta.reasoning_content || '';
                        if (chunk) {{
                            this.fullResponse += chunk;

                            // Update content
                            this.contentDiv.innerHTML = MessageManager.formatMessageContent(this.fullResponse);

                            // Smart scroll: regenerating scrolls to message, new message scrolls to bottom
                            if (this.isRegenerating) {{
                                // Keep regenerating message in view
                                UIController.scrollToMessage(this.messageDiv);
                            }} else {{
                                // New message: auto-scroll only if user hasn't scrolled up
                                UIController.scrollToBottom(false);
                            }}
                        }}
                    }}
                }} catch (e) {{
                    // Ignore invalid data chunks
                }}
            }}

            saveResponse() {{
                if (this.fullResponse && !this.responseSaved) {{
                    const messageId = parseInt(this.messageDiv.dataset.messageId);
                    if (isNaN(messageId)) {{
                        const newMessageId = AppState.messageIdCounter++;
                        this.messageDiv.dataset.messageId = newMessageId;
                    }}

                    if (this.isRegenerating) {{
                        MessageManager.addVersionToAssistant(this.messageDiv, this.fullResponse);
                        const finalMessageId = parseInt(this.messageDiv.dataset.messageId);
                        AppState.conversationHistory.push({{
                            role: 'assistant',
                            content: this.fullResponse,
                            messageId: finalMessageId
                        }});
                    }} else {{
                        if (!this.messageDiv.dataset.versions || this.messageDiv.dataset.versions === '[]') {{
                            this.messageDiv.dataset.versions = JSON.stringify([
                                {{ content: this.fullResponse, timestamp: Date.now() }}
                            ]);
                            this.messageDiv.dataset.currentVersion = "0";
                            const actionsDiv = MessageManager._createAssistantActions(this.messageDiv);
                            this.messageDiv.appendChild(actionsDiv);
                        }}

                        const finalMessageId = parseInt(this.messageDiv.dataset.messageId);
                        AppState.conversationHistory.push({{
                            role: 'assistant',
                            content: this.fullResponse,
                            messageId: finalMessageId
                        }});
                    }}

                    UIController.updateContextInfo();
                    this.responseSaved = true;
                    CacheManager.save();
                }}
            }}

            handleError(error) {{
                if (error.name === 'AbortError') {{
                    if (this.fullResponse && !this.responseSaved) {{
                        const stoppedContent = this.fullResponse + ' ' + t('stop_label');
                        this.contentDiv.innerHTML = MessageManager.formatMessageContent(stoppedContent);

                        if (this.isRegenerating) {{
                            MessageManager.addVersionToAssistant(this.messageDiv, stoppedContent);
                            const messageId = parseInt(this.messageDiv.dataset.messageId);
                            AppState.conversationHistory.push({{
                                role: 'assistant',
                                content: stoppedContent,
                                messageId: messageId
                            }});
                        }} else {{
                            this.messageDiv.dataset.versions = JSON.stringify([
                                {{ content: stoppedContent, timestamp: Date.now() }}
                            ]);
                            this.messageDiv.dataset.currentVersion = "0";
                            const actionsDiv = MessageManager._createAssistantActions(this.messageDiv);
                            this.messageDiv.appendChild(actionsDiv);
                            const messageId = parseInt(this.messageDiv.dataset.messageId);
                            AppState.conversationHistory.push({{
                                role: 'assistant',
                                content: stoppedContent,
                                messageId: messageId
                            }});
                        }}

                        UIController.updateContextInfo();
                        this.responseSaved = true;
                        CacheManager.save();
                    }} else if (!this.fullResponse) {{
                        if (!this.isRegenerating) {{
                            this.removeMessage();
                            if (AppState.conversationHistory.length > 0) {{
                                const lastMsg = AppState.conversationHistory[AppState.conversationHistory.length - 1];
                                if (lastMsg && lastMsg.role === 'user') {{
                                    const isNewUserMessage = AppState.conversationHistory.length === 1 ||
                                        AppState.conversationHistory[AppState.conversationHistory.length - 2].role !== 'assistant';
                                    if (isNewUserMessage) {{
                                        AppState.conversationHistory.pop();
                                    }}
                                }}
                            }}
                        }}
                        UIController.updateContextInfo();
                    }}
                    throw error;
                }}

                if (this.fullResponse && !this.responseSaved) {{
                    const errorContent = this.fullResponse + ' ' + t('interrupted_label');
                    this.contentDiv.innerHTML = MessageManager.formatMessageContent(errorContent);

                    if (this.isRegenerating) {{
                        MessageManager.addVersionToAssistant(this.messageDiv, errorContent);
                        const messageId = parseInt(this.messageDiv.dataset.messageId);
                        AppState.conversationHistory.push({{
                            role: 'assistant',
                            content: errorContent,
                            messageId: messageId
                        }});
                    }} else {{
                        this.messageDiv.dataset.versions = JSON.stringify([
                            {{ content: errorContent, timestamp: Date.now() }}
                        ]);
                        this.messageDiv.dataset.currentVersion = "0";
                        const actionsDiv = MessageManager._createAssistantActions(this.messageDiv);
                        this.messageDiv.appendChild(actionsDiv);
                        const messageId = parseInt(this.messageDiv.dataset.messageId);
                        AppState.conversationHistory.push({{
                            role: 'assistant',
                            content: errorContent,
                            messageId: messageId
                        }});
                    }}

                    UIController.updateContextInfo();
                    this.responseSaved = true;
                    CacheManager.save();
                }} else {{
                    if (!this.isRegenerating) {{
                        this.removeMessage();
                        if (AppState.conversationHistory.length > 0) {{
                            const lastMsg = AppState.conversationHistory[AppState.conversationHistory.length - 1];
                            if (lastMsg && lastMsg.role === 'user') {{
                                const isNewUserMessage = AppState.conversationHistory.length === 1 ||
                                    AppState.conversationHistory[AppState.conversationHistory.length - 2].role !== 'assistant';
                                if (isNewUserMessage) {{
                                    AppState.conversationHistory.pop();
                                }}
                            }}
                        }}
                    }}
                    UIController.updateContextInfo();
                }}
                throw error;
            }}

            removeMessage() {{
                if (this.messageDiv && DOM.chatMessages.contains(this.messageDiv)) {{
                    DOM.chatMessages.removeChild(this.messageDiv);
                }}
            }}

            cleanup() {{
                if (this.reader) {{
                    try {{
                        this.reader.cancel().catch(() => {{}});
                        this.reader.releaseLock();
                    }} catch (e) {{
                        // Ignore cleanup errors
                    }}
                    this.reader = null;
                }}

                // Remove streaming-content class
                if (this.contentDiv && this.contentDiv.classList.contains('streaming-content')) {{
                    this.contentDiv.classList.remove('streaming-content');
                }}
            }}
        }}

        // ============================================
        // Normal Response Handler
        // ============================================
        class NormalResponseHandler {{
            constructor(requestData) {{
                this.requestData = requestData;
                this.messageDiv = null;
                this.contentDiv = null;
                this.isRegenerating = AppState.isRegenerating;
            }}

            createMessageUI() {{
                if (this.isRegenerating && AppState.regeneratingMessageDiv) {{
                    this.messageDiv = AppState.regeneratingMessageDiv;
                    this.contentDiv = this.messageDiv.querySelector('.message-content');
                    if (!this.contentDiv) {{
                        this.contentDiv = Utils.createElement('div', 'message-content');
                        this.messageDiv.appendChild(this.contentDiv);
                    }}
                    this.contentDiv.textContent = t('generating') + '...';
                    UIController.scrollToMessage(this.messageDiv);
                }} else {{
                    this.messageDiv = Utils.createElement('div', 'message assistant-message');
                    const messageId = AppState.messageIdCounter++;
                    this.messageDiv.dataset.messageId = messageId;
                    this.messageDiv.dataset.versions = JSON.stringify([]);
                    this.messageDiv.dataset.currentVersion = "0";

                    const senderDiv = Utils.createElement('div', 'message-sender');
                    this.contentDiv = Utils.createElement('div', 'message-content', t('generating') + '...');

                    this.messageDiv.appendChild(senderDiv);
                    this.messageDiv.appendChild(this.contentDiv);
                    DOM.chatMessages.appendChild(this.messageDiv);
                    UIController.scrollToBottom(true);
                }}
            }}

            async handleNormal() {{
                this.createMessageUI();

                try {{
                    const httpResponse = await RequestRetryHelper.fetchWithRetry({{
                        url: '/v1/chat/completions',
                        method: 'POST',
                        headers: {{'Content-Type': 'application/json'}},
                        body: JSON.stringify(this.requestData),
                        signal: AppState.abortController?.signal,
                        useTimeout: false
                    }});

                    UIController.updateStatus(t('processing_response'));

                    const responseData = await httpResponse.json();
                    const message = responseData.choices?.[0]?.message || {{}};
                    const content = message.content || message.reasoning_content || '';

                    if (content) {{
                        this.contentDiv.innerHTML = MessageManager.formatMessageContent(content);

                        let messageId = parseInt(this.messageDiv.dataset.messageId);
                        if (isNaN(messageId)) {{
                            messageId = AppState.messageIdCounter++;
                            this.messageDiv.dataset.messageId = messageId;
                        }}

                        if (this.isRegenerating) {{
                            MessageManager.addVersionToAssistant(this.messageDiv, content);
                            AppState.conversationHistory.push({{
                                role: 'assistant',
                                content: content,
                                messageId: messageId
                            }});
                        }} else {{
                            this.messageDiv.dataset.versions = JSON.stringify([
                                {{ content: content, timestamp: Date.now() }}
                            ]);
                            this.messageDiv.dataset.currentVersion = "0";
                            const actionsDiv = MessageManager._createAssistantActions(this.messageDiv);
                            this.messageDiv.appendChild(actionsDiv);
                            AppState.conversationHistory.push({{
                                role: 'assistant',
                                content: content,
                                messageId: messageId
                            }});
                        }}

                        UIController.updateContextInfo();
                        CacheManager.save();
                    }} else {{
                        throw new Error(t('no_content_in_response'));
                    }}

                }} catch (error) {{
                    // Error handling: delete assistant message and corresponding user message (if sent this time)
                    if (!this.isRegenerating) {{
                        // Normal mode: delete just-created assistant message
                        this.removeMessage();

                        // Only delete user message if confirmed to be from this send
                        // Check if last message is user message without corresponding assistant reply
                        if (AppState.conversationHistory.length > 0) {{
                            const lastMsg = AppState.conversationHistory[AppState.conversationHistory.length - 1];
                            // If last is user message, it was just added and has no assistant reply yet
                            if (lastMsg && lastMsg.role === 'user') {{
                                // Further confirm: check second-to-last is not assistant (could be edit-resend)
                                const isNewUserMessage = AppState.conversationHistory.length === 1 ||
                                    AppState.conversationHistory[AppState.conversationHistory.length - 2].role !== 'assistant';

                                if (isNewUserMessage) {{
                                    AppState.conversationHistory.pop();
                                }}
                            }}
                        }}
                    }}
                    // Regeneration mode: don't delete message, keep original

                    UIController.updateContextInfo();
                    throw error;
                }}
            }}

            removeMessage() {{
                if (this.messageDiv && DOM.chatMessages.contains(this.messageDiv)) {{
                    DOM.chatMessages.removeChild(this.messageDiv);
                }}
            }}
        }}

        // ============================================
        // File Manager
        // ============================================
        const FileManager = {{
            updatePreview() {{
                if (AppState.uploadedFiles.length === 0) {{
                    DOM.filePreview.style.display = 'none';
                    return;
                }}

                DOM.filePreview.style.display = 'flex';
                DOM.filePreview.innerHTML = '';

                AppState.uploadedFiles.forEach((file, index) => {{
                    const fileItem = this.createFileItem(file, index);
                    DOM.filePreview.appendChild(fileItem);
                }});
            }},

            createFileItem(file, index) {{
                const fileItem = Utils.createElement('div', 'file-item');

                const fileName = Utils.createElement('span', 'file-item-name', file.name);
                fileName.title = file.name;

                const fileSize = Utils.createElement('span', 'file-item-size',
                    Utils.formatFileSize(file.size));

                const removeBtn = Utils.createElement('span', 'file-item-remove', '×');
                removeBtn.onclick = () => this.removeFile(index);

                fileItem.appendChild(fileName);
                fileItem.appendChild(fileSize);
                fileItem.appendChild(removeBtn);

                return fileItem;
            }},

            removeFile(index) {{
                AppState.uploadedFiles.splice(index, 1);
                this.updatePreview();
            }},

            async handleUpload(event) {{
                const files = Array.from(event.target.files);
                const maxSize = CONFIG.MAX_FILE_SIZE_BYTES;

                try {{
                    for (const file of files) {{
                        if (file.size > maxSize) {{
                            UIController.updateStatus(t('file_too_large', {{ name: file.name, limit: CONFIG.MAX_FILE_SIZE_MB }}), true);
                            continue;
                        }}

                        try {{
                            const content = await this.readFileContent(file);
                            AppState.uploadedFiles.push({{
                                name: file.name,
                                size: file.size,
                                type: file.type,
                                content: content
                            }});
                        }} catch (error) {{
                            UIController.updateStatus(
                                t('file_read_error', {{ name: file.name, message: error.message }}),
                                true
                            );
                        }}
                    }}

                    this.updatePreview();
                }} finally {{
                    // Clear file input, release file references
                    DOM.fileInput.value = '';
                    event.target.value = '';
                }}
            }},

            readFileContent(file) {{
                return new Promise((resolve, reject) => {{
                    const reader = new FileReader();
                    const isTextFile = this.isTextFile(file);

                    reader.onload = (e) => {{
                        try {{
                            if (isTextFile) {{
                                resolve(e.target.result);
                            }} else {{
                                const base64 = btoa(
                                    new Uint8Array(e.target.result)
                                        .reduce((data, byte) => data + String.fromCharCode(byte), '')
                                );
                                resolve(`[${{t('binary_file_label')}}: ${{file.name}} (${{Utils.formatFileSize(file.size)}}), Base64: ${{base64.substring(0, 100)}}...]`);
                            }}
                        }} finally {{
                            // Clean up reader reference
                            reader.onload = null;
                            reader.onerror = null;
                            reader.onabort = null;
                        }}
                    }};

                    reader.onerror = () => {{
                        reader.onload = null;
                        reader.onerror = null;
                        reader.onabort = null;
                        reject(new Error(t('file_read_failed')));
                    }};

                    reader.onabort = () => {{
                        reader.onload = null;
                        reader.onerror = null;
                        reader.onabort = null;
                        reject(new Error(t('file_read_aborted')));
                    }};

                    try {{
                        if (isTextFile) {{
                            reader.readAsText(file);
                        }} else {{
                            reader.readAsArrayBuffer(file);
                        }}
                    }} catch (error) {{
                        reader.onload = null;
                        reader.onerror = null;
                        reader.onabort = null;
                        reject(error);
                    }}
                }});
            }},

            isTextFile(file) {{
                const textExtensions = ['.txt', '.md', '.json', '.xml', '.csv', '.log'];
                return file.type.startsWith('text/') ||
                       textExtensions.some(ext => file.name.endsWith(ext));
            }}
        }};

        // ============================================
        // Main send function
        // ============================================
        async function sendMessage(fromRegenerate = false) {{
            let message = DOM.userInput.value.trim();

            if (AppState.isGenerating && !fromRegenerate) {{
                stopGeneration();
                return;
            }}

            if (!fromRegenerate && AppState.isRegenerating) {{
                UIController.updateStatus(t('regeneration_in_progress'), true);
                return;
            }}

            const {{ displayMessage, apiMessage }} = prepareMessageWithFiles(message);

            if (!displayMessage.trim()) return;

            ChatSendManager.prepareForSend();
            DOM.userInput.value = '';
            DOM.userInput.style.height = '50px';
            DOM.userInput.style.overflowY = 'hidden';

            AppState.conversationHistory.push({{role: 'user', content: apiMessage}});
            const messageIndex = AppState.conversationHistory.length - 1;
            MessageManager.addMessage('user', displayMessage, messageIndex);
            UIController.updateContextInfo();
            AppState.userScrolled = false;
            UIController.scrollToBottom(true);
            UIController.updateStatus(t('thinking_status'));

            const params = ChatSendManager.getRequestParams();
            const requestData = ChatSendManager.buildRequestData(params);

            try {{
                if (params.stream) {{
                    await new StreamResponseHandler(requestData).handleStream();
                }} else {{
                    await new NormalResponseHandler(requestData).handleNormal();
                }}
                UIController.updateStatus(t('reply_completed'));
            }} catch (error) {{
                if (error.name === 'AbortError') {{
                    UIController.updateStatus(t('generation_stopped'));
                }} else {{
                    ChatSendManager.handleSendError(error);
                }}
            }} finally {{
                if (!fromRegenerate) {{
                    ChatSendManager.resetSendState();
                }}
                CacheManager.save();
            }}
        }}

        function prepareMessageWithFiles(message) {{
            let displayMessage = message;
            let apiMessage = message;

            if (AppState.uploadedFiles.length > 0) {{
                // UI display: only show file summary
                let displayFileInfo = '\\n\\n' + t('attachments_label') + ':\\n';
                AppState.uploadedFiles.forEach(file => {{
                    displayFileInfo += `  • ${{file.name}} (${{Utils.formatFileSize(file.size)}})\\n`;
                }});
                displayMessage = message + displayFileInfo;

                // API message: contains full file content
                // Use fixed marker that doesn't depend on i18n (prevents issues when language changes)
                const ATTACHMENT_MARKER = '\\n\\n[[[ATTACHMENTS]]]\\n';
                let apiFileContent = ATTACHMENT_MARKER;
                AppState.uploadedFiles.forEach(file => {{
                    apiFileContent += `\\n${{t('file_name_label')}}: ${{file.name}}\\n`;
                    apiFileContent += `${{t('file_size_label')}}: ${{Utils.formatFileSize(file.size)}}\\n`;
                    apiFileContent += `${{t('file_type_label')}}: ${{file.type || t('unknown')}}\\n`;
                    apiFileContent += `${{t('file_content_label')}}:\\n${{file.content}}\\n---\\n`;
                }});
                apiMessage = message + apiFileContent;

                // Clear uploaded files
                AppState.uploadedFiles = [];
                FileManager.updatePreview();
            }}

            return {{ displayMessage, apiMessage }};
        }}

        function stopGeneration() {{
            if (AppState.abortController) {{
                AppState.abortController.abort();
                UIController.updateStatus(t('generation_stopped'));

                setTimeout(() => {{
                    if (AppState.isGenerating) {{
                        ChatSendManager.resetSendState();
                        UIController.updateStatus(t('generation_stopped'));
                    }}
                }}, CONFIG.UI_STATE_RESET_DELAY_MS);
            }}
        }}

        // ============================================
        // API Test Manager
        // ============================================
        const APITestManager = {{
            async testConnection() {{
                const btn = DOM.testApiButton;
                btn.disabled = true;
                btn.textContent = t('testing');

                try {{
                    // Extract page configuration with model prioritization
                    const mlxServer = DOM.mlxServer.value.trim() || CONFIG.DEFAULT_MLX_SERVER;
                    const apiKey = DOM.apiKey.value.trim();
                    const modelName = DOM.modelName.value.trim();

                    const response = await fetch('/api/test', {{
                        method: 'POST',
                        headers: {{'Content-Type': 'application/json'}},
                        body: JSON.stringify({{
                            mlx_server: mlxServer,
                            api_key: apiKey,
                            model: modelName
                        }})
                    }});

                    const data = await response.json();

                    if (data.success) {{
                        UIController.updateStatus(t('connection_successful'));
                        let msg = `✓ ${{data.message}}`;
                        msg += `\n${{t('config_source')}}: ${{data.config_source === 'frontend' ? t('config_source_frontend') : t('config_source_server')}}`;
                        msg += `\n${{t('server_address')}}: ${{data.server}}`;

                        if (data.models?.length > 0) {{
                            msg += `\\n\\n${{t('available_models')}} (${{data.models.length}}): \\n${{data.models.join('\\n')}}`;

                            // Only update to first available model if user didn't specify one
                            if (!modelName) {{
                                DOM.modelName.value = data.models[0];
                                msg += `\\n\\n${{t('default_model_set')}}: ${{data.models[0]}}`;
                            }} else {{
                                msg += `\\n\\n${{t('using_specified_model')}}: ${{modelName}}`;
                            }}
                        }} else {{
                            msg += `\\n\\n${{t('no_available_models_warning')}}`;
                        }}

                        MessageManager.addMessage('assistant', msg, -1, true);  // Mark as system message
                    }} else {{
                        throw new Error(data.error || t('connection_failed', {{ reason: 'Unknown' }}));
                    }}
                }} catch (error) {{
                    UIController.updateStatus(t('connection_failed', {{ reason: error.message }}), true);
                    MessageManager.addMessage('assistant', t('connection_test_failed') + ': ' + error.message, -1, true);  // Mark as system message
                }} finally {{
                    btn.disabled = false;
                    btn.textContent = t('ui_test_connection');
                }}
            }},

            async diagnoseServer() {{
                const btn = DOM.diagnoseButton;
                btn.disabled = true;
                btn.textContent = t('diagnosing');

                try {{
                    // Extract page configuration with model prioritization
                    const mlxServer = DOM.mlxServer.value.trim() || CONFIG.DEFAULT_MLX_SERVER;
                    const apiKey = DOM.apiKey.value.trim();
                    const modelName = DOM.modelName.value.trim();

                    const response = await fetch('/api/diagnose', {{
                        method: 'POST',
                        headers: {{'Content-Type': 'application/json'}},
                        body: JSON.stringify({{
                            mlx_server: mlxServer,
                            api_key: apiKey,
                            model: modelName
                        }})
                    }});

                    const data = await response.json();

                    if (data.success) {{
                        let msg = `${{t('diagnostics_result')}} (${{t('config_source')}}: ${{data.config_source === 'frontend' ? t('config_source_frontend') : t('config_source_server')}}):\\n`;
                        msg += `${{t('server_address')}}: ${{data.server}}\\n`;
                        msg += `${{t('health_status')}}: ${{data.summary.health_status}}\\n`;
                        msg += `${{t('accessible_endpoints')}}: ${{data.summary.accessible}}/${{data.summary.total}}\\n\\n`;
                        data.results.forEach(r => {{
                            msg += `${{r.message}} ${{r.endpoint}}\\n  URL: ${{r.url}}\\n`;
                            if (r.error) {{
                                msg += `  ${{t('error')}}: ${{r.error}}\\n`;
                            }}
                            msg += '\\n';
                        }});
                        MessageManager.addMessage('assistant', msg, -1, true);  // Mark as system message
                        UIController.updateStatus(t('diagnostics_result'));
                    }} else {{
                        throw new Error(data.error || t('diagnostics_failed'));
                    }}
                }} catch (error) {{
                    UIController.updateStatus(t('diagnostics_failed') + ': ' + error.message, true);
                    MessageManager.addMessage('assistant', t('diagnostics_failed') + ': ' + error.message, -1, true);  // Mark as system message
                }} finally {{
                    btn.disabled = false;
                    btn.textContent = t('ui_diagnose_server');
                }}
            }}
        }};

        // ============================================
        // Parameter Sync Manager
        // ============================================
        const ParameterSync = {{
            init() {{
                this.syncPair(DOM.temperature, DOM.temperatureValue);
                this.syncPair(DOM.topP, DOM.topPValue);
                this.syncPair(DOM.topK, DOM.topKValue);
            }},

            syncPair(rangeInput, numberInput) {{
                rangeInput.addEventListener('input', () => {{
                    numberInput.value = rangeInput.value;
                }});

                numberInput.addEventListener('input', () => {{
                    rangeInput.value = numberInput.value;
                }});
            }}
        }};

        // ============================================
        // Role Preset Management
        // ============================================
        const RolePresets = {{
            prompts: {{
                'assistant': t('role_prompt_assistant'),
                'programmer': t('role_prompt_programmer'),
                'writer': t('role_prompt_writer'),
                'teacher': t('role_prompt_teacher'),
                'translator': t('role_prompt_translator'),
                'analyst': t('role_prompt_analyst')
            }},

            init() {{
                DOM.rolePreset.addEventListener('change', () => {{
                    const selectedRole = DOM.rolePreset.value;
                    if (selectedRole && this.prompts[selectedRole]) {{
                        DOM.systemPrompt.value = this.prompts[selectedRole];
                    }}
                }});
            }}
        }};

        // ============================================
        // Event Initialization
        // ============================================
        function initializeEventListeners() {{
            // Send related
            DOM.sendButton.addEventListener('click', () => sendMessage());
            DOM.userInput.addEventListener('keydown', (e) => {{
                if (e.key === 'Enter') {{
                    if (e.shiftKey) {{
                        // Shift+Enter: allow newline, no action needed
                        return;
                    }} else if (!DOM.userInput.disabled) {{
                        // Enter: send message
                        e.preventDefault(); // Prevent default newline behavior
                        sendMessage();
                    }}
                }}
            }});

            // Auto-adjust textarea height
            DOM.userInput.addEventListener('input', () => {{
                DOM.userInput.style.height = '50px'; // First reset to initial height
                const newHeight = Math.min(DOM.userInput.scrollHeight, 200);
                DOM.userInput.style.height = newHeight + 'px';
                // Only show scrollbar when exceeding max height
                DOM.userInput.style.overflowY = DOM.userInput.scrollHeight > 200 ? 'auto' : 'hidden';
            }});

            // File upload
            DOM.uploadButton.addEventListener('click', () => DOM.fileInput.click());
            DOM.fileInput.addEventListener('change', (e) => FileManager.handleUpload(e));

            // API testing
            DOM.testApiButton.addEventListener('click', () => APITestManager.testConnection());
            DOM.diagnoseButton.addEventListener('click', () => APITestManager.diagnoseServer());

            // Parameter sync and role presets
            ParameterSync.init();
            RolePresets.init();
        }}

        // ============================================
        // Application Initialization
        // ============================================
        async function loadServerConfig() {{
            try {{
                const response = await fetch('/api/config');
                if (response.ok) {{
                    const config = await response.json();

                    if (config.mlx_server) {{
                        DOM.mlxServer.value = config.mlx_server;
                    }}

                    if (config.api_key) {{
                        DOM.apiKey.value = config.api_key;
                    }}

                    if (config.model_name) {{
                        DOM.modelName.value = config.model_name;
                    }}

                    let configMsg = `\\n\\n${{t('server_configuration')}}`;
                    configMsg += `\\n${{t('settings_model_address')}}: ${{config.mlx_server}}`;
                    configMsg += `\\n${{t('settings_api_key')}}: ${{config.api_key || t('not_configured')}}`;
                    configMsg += `\\n${{t('settings_model_name')}}: ${{config.model_name || t('auto_detect')}}`;

                    if (config.available_models && config.available_models.length > 0) {{
                        configMsg += `\\n\\n${{t('available_models')}} (${{config.available_models.length}}): `;
                        configMsg += config.available_models.slice(0, 5).join(', ');
                        if (config.available_models.length > 5) {{
                            configMsg += ` and ${{t('models_total', {{ count: config.available_models.length }})}}`;
                        }}
                    }}

                    return configMsg;
                }} else {{
                    return '';
                }}
            }} catch (error) {{
                return '';
            }}
        }}

        // ============================================
        // Internationalization (i18n) UI Update
        // ============================================
        function applyTranslations() {{
            // Apply translations to UI elements with data-i18n attribute
            document.querySelectorAll('[data-i18n]').forEach(el => {{
                const key = el.getAttribute('data-i18n');

                // Provide params for specific keys when needed
                let params = null;
                if (key === 'settings_model_address_desc') {{
                    params = {{ example: CONFIG.DEFAULT_MLX_SERVER }};
                }}

                const translatedText = t(key, params);

                // Update different types of elements
                if (el.tagName === 'INPUT' && (el.type === 'text' || el.type === 'password')) {{
                    el.placeholder = translatedText;
                }} else if (el.tagName === 'TEXTAREA') {{
                    el.placeholder = translatedText;
                }} else {{
                    el.textContent = translatedText;
                }}

                // Also update title attribute if present
                if (el.hasAttribute('title')) {{
                    el.title = translatedText;
                }}
            }});

            // Update specific UI elements
            UIController.updateStatus(t('ui_ready_status'));
        }}

        // ============================================
        // Application Initialization
        // ============================================
        async function initializeApp() {{
            DOM.userInput.disabled = false;
            AppState.isGenerating = false;
            AppState.abortController = null;
            UIController.updateButtonState();

            applyTranslations();

            const configInfo = await loadServerConfig();

            const cacheLoaded = CacheManager.load();

            if (!cacheLoaded) {{
                let welcomeMsg = t('welcome_message');
                if (configInfo) {{
                    welcomeMsg += configInfo;
                }}
                MessageManager.addMessage('assistant', welcomeMsg, -1, true);
            }}

            UIController.updateContextInfo();
            UIController.scrollToBottom(true);
            DOM.userInput.focus();
        }}

        // Start application
        initializeEventListeners();
        initializeApp();
    </script>
</body>
</html>"""

        html_bytes = html.encode('utf-8')

        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(html_bytes)))
        self.end_headers()
        self.wfile.write(html_bytes)

    def log_message(self, format, *args):
        """
        Override to suppress default HTTP access logs

        HTTP access logging is handled separately
        """
        pass

def parse_arguments():
    """
    Parse command line arguments

    Returns:
        argparse.Namespace: Parsed arguments object
    """
    parser = argparse.ArgumentParser(
        description='MLX Web Server - Provides OpenAI-compatible API interface',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Usage Examples:
  # Start with default configuration
  python3 mlx_web_server.py

  # Specify MLX server address
  python3 mlx_web_server.py -host http://192.168.1.100:8002

  # Specify server address and port
  python3 mlx_web_server.py -host http://192.168.1.100:8002 -p 8888

  # Specify API Key
  python3 mlx_web_server.py -key sk-your-api-key-here

  # Complete configuration example
  python3 mlx_web_server.py -host http://192.168.1.100:8002 -key sk-xxx -p 8888 -m deepseek-r1:1.5b
        '''
    )

    parser.add_argument(
        '-host', '--mlx-server',
        dest='mlx_server',
        type=str,
        default=None,
        help=f'MLX server address (default: {DEFAULT_CONFIG["mlx_server"]})'
    )

    parser.add_argument(
        '-key', '--api-key',
        dest='api_key',
        type=str,
        default=None,
        help='API key for authentication (default: none)'
    )

    parser.add_argument(
        '-m', '--model',
        dest='model_name',
        type=str,
        default=None,
        help='Model name (default: auto-detect)'
    )

    parser.add_argument(
        '-p', '--port',
        dest='port',
        type=int,
        default=None,
        help=f'Web server listening port (default: {DEFAULT_CONFIG["port"]})'
    )

    parser.add_argument(
        '-H', '--host',
        dest='host',
        type=str,
        default=None,
        help=f'Web server bind address (default: {DEFAULT_CONFIG["host"]})'
    )

    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode'
    )

    return parser.parse_args()

def apply_config_from_args(args):
    """
    Apply command line arguments to configuration

    Args:
        args: Parsed arguments object from argparse
    """
    if args.mlx_server is not None:
        DEFAULT_CONFIG['mlx_server'] = args.mlx_server

    if args.api_key is not None:
        DEFAULT_CONFIG['api_key'] = args.api_key

    if args.model_name is not None:
        DEFAULT_CONFIG['model_name'] = args.model_name

    if args.port is not None:
        DEFAULT_CONFIG['port'] = args.port

    if args.host is not None:
        DEFAULT_CONFIG['host'] = args.host

    if args.debug:
        DEFAULT_CONFIG['debug'] = True
        logging.getLogger().setLevel(logging.DEBUG)
        logger.setLevel(logging.DEBUG)

def print_startup_info():
    """
    Print server startup information and configuration

    Displays server settings, endpoints, and connection information
    """
    separator = "=" * 70

    logger.info(f"\n{separator}")
    logger.info(t('startup_title'))
    logger.info(separator)
    logger.info(f"{t('startup_time')}: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"\n{t('service_config')}")
    logger.info(f"  {t('listen_address')}: {DEFAULT_CONFIG['host']}")
    logger.info(f"  {t('listen_port')}: {DEFAULT_CONFIG['port']}")
    logger.info(f"  {t('access_url')}: http://{DEFAULT_CONFIG['host']}:{DEFAULT_CONFIG['port']}")
    if DEFAULT_CONFIG['host'] == DEFAULT_HOST:
        logger.info(f"  {t('local_access')}: http://localhost:{DEFAULT_CONFIG['port']}")

    logger.info(f"\n{t('mlx_server_config')}")
    logger.info(f"  {t('server_address')}: {DEFAULT_CONFIG['mlx_server']}")
    api_key_status = t('api_key_configured') if DEFAULT_CONFIG.get('api_key') else t('api_key_not_configured')
    logger.info(f"  API Key: {api_key_status}")
    model_name = DEFAULT_CONFIG['model_name'] if DEFAULT_CONFIG.get('model_name') else t('auto_detect_label')
    logger.info(f"  {t('model_name_label')}: {model_name}")

    logger.info(f"\n{t('running_mode')}")
    debug_status = t('enabled') if DEFAULT_CONFIG.get('debug') else t('disabled')
    logger.info(f"  {t('debug_mode')}: {debug_status}")

    logger.info(f"\n{t('api_endpoints')}")
    base_url = f"http://{DEFAULT_CONFIG['host']}:{DEFAULT_CONFIG['port']}"
    if DEFAULT_CONFIG['host'] == DEFAULT_HOST:
        base_url = f"http://localhost:{DEFAULT_CONFIG['port']}"
    logger.info(f"  {t('web_ui')}: {base_url}/")
    logger.info(f"  {t('health_check')}: {base_url}/health")
    logger.info(f"  {t('models_endpoint')}: {base_url}/v1/models")
    logger.info(f"  {t('chat_completions')}: {base_url}/v1/chat/completions")
    logger.info(f"  {t('completions_endpoint')}: {base_url}/v1/completions")

    logger.info(f"\n{separator}")
    logger.info(t('server_running'))
    logger.info(f"{separator}\n")

if __name__ == '__main__':
    # Parse command line arguments
    args = parse_arguments()

    # Apply configuration
    apply_config_from_args(args)

    # Print startup information
    print_startup_info()

    # Start server
    server = HTTPServer((DEFAULT_CONFIG['host'], DEFAULT_CONFIG['port']), APIRequestHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info(f"\n\n{t('shutting_down')}")
        server.shutdown()
        logger.info(t('server_stopped'))
