# MLX Web Server - Architecture

System architecture and design overview.

## 📐 System Architecture

### Three-Tier Architecture

```
┌─────────────────────────────────────────────────────────┐
│                  Browser/Client                          │
│  (Web UI, curl, Python scripts, etc.)                   │
└────────────────────┬────────────────────────────────────┘
                     │ HTTP Request/Response
                     ↓
┌─────────────────────────────────────────────────────────┐
│         APIRequestHandler (Web Layer)                    │
│  • HTTP request handling                                │
│  • Parameter validation                                 │
│  • Response formatting                                  │
│  • CORS handling                                        │
└────────────────────┬────────────────────────────────────┘
                     │ Business method calls
                     ↓
┌─────────────────────────────────────────────────────────┐
│           APIClient (Business Logic Layer)               │
│  • API encapsulation                                    │
│  • Request building                                     │
│  • Response parsing                                     │
│  • Streaming data processing                           │
│  • Model caching                                        │
└────────────────────┬────────────────────────────────────┘
                     │ HTTP request delegation
                     ↓
┌─────────────────────────────────────────────────────────┐
│       HTTPRequestManager (Network Layer)                 │
│  • HTTP request sending                                 │
│  • Header management                                    │
│  • Error handling                                       │
│  • Logging                                              │
└────────────────────┬────────────────────────────────────┘
                     │ HTTP request
                     ↓
┌─────────────────────────────────────────────────────────┐
│                  MLX Backend Server                      │
│  (Actual LLM inference server)                          │
└─────────────────────────────────────────────────────────┘
```

### Layer Responsibilities

#### 1. Web Layer (APIRequestHandler)

**Purpose:** Handle HTTP protocol concerns

**Responsibilities:**
- Parse HTTP requests
- Validate request parameters
- Serve static resources (HTML, favicon)
- Format HTTP responses
- Handle CORS
- Return appropriate HTTP status codes

**Key Methods:**
- `do_GET()` - Handle GET requests
- `do_POST()` - Handle POST requests
- `do_OPTIONS()` - Handle CORS preflight
- `handle_chat_completions()` - Chat endpoint
- `serve_html()` - Web interface

#### 2. Business Logic Layer (APIClient)

**Purpose:** Implement business logic and API interaction

**Responsibilities:**
- Construct API requests
- Parse API responses
- Manage model list cache
- Handle streaming data
- Implement retry logic (future)
- Default model selection

**Key Methods:**
- `chat_completions()` - Chat completion logic
- `completions()` - Text completion logic
- `list_models()` - Model discovery
- `health_check()` - Health verification
- `_stream_generator()` - Streaming handler

#### 3. Network Layer (HTTPRequestManager)

**Purpose:** Handle low-level HTTP communication

**Responsibilities:**
- Send HTTP requests
- Manage headers and authentication
- Handle network errors
- Log network operations
- Support streaming responses

**Key Methods:**
- `execute()` - Unified request execution
- `_parse_http_error()` - Error parsing

## 🎯 Design Principles

### 1. Single Responsibility Principle

Each class has one primary responsibility:
- `HTTPRequestManager` → Network communication
- `APIClient` → Business logic
- `APIRequestHandler` → HTTP handling

### 2. Dependency Inversion

Upper layers depend on lower layers, not vice versa:
- `APIRequestHandler` uses `APIClient`
- `APIClient` uses `HTTPRequestManager`
- No circular dependencies

### 3. Separation of Concerns

Clear boundaries between:
- HTTP protocol handling
- Business logic
- Network communication
- Data formatting

### 4. Zero External Dependencies

Uses only Python standard library:
- `http.server` - HTTP server
- `urllib.request` - HTTP client
- `json` - JSON parsing
- `logging` - Logging
- No `requests`, `aiohttp`, or other dependencies

## 🔄 Request Flow

### Non-Streaming Request Flow

```
1. Client sends POST to /v1/chat/completions
   ↓
2. APIRequestHandler.do_POST()
   - Parses request body
   - Validates parameters
   ↓
3. APIRequestHandler.handle_chat_completions()
   - Extracts configuration
   - Validates messages
   ↓
4. APIClient.chat_completions()
   - Builds request data
   - Adds parameters
   ↓
5. HTTPRequestManager.execute()
   - Sends HTTP request
   - Waits for response
   ↓
6. Response flows back up
   ↓
7. APIRequestHandler._send_json_response()
   - Formats and sends response
```

### Streaming Request Flow

```
1. Client sends POST with stream=true
   ↓
2. Same validation steps (1-4)
   ↓
5. HTTPRequestManager.execute(stream=True)
   - Returns response object
   ↓
6. APIClient._stream_generator()
   - Yields chunks as generator
   ↓
7. APIRequestHandler._handle_stream_response()
   - Sends SSE headers
   - Iterates generator
   - Sends each chunk
   - Sends [DONE]
```

## 💾 Data Structures

### Request Format (Chat Completions)

```python
{
    "messages": [
        {"role": "system", "content": "You are helpful"},
        {"role": "user", "content": "Hello"}
    ],
    "model": "gpt-4",           # Optional
    "temperature": 0.7,         # 0.0 - 2.0
    "max_tokens": 500,          # 1 - 8192
    "top_p": 0.9,              # 0.0 - 1.0
    "top_k": 40,               # 0 - 100
    "stream": false,           # boolean
    "frequency_penalty": 0.0,  # Optional
    "presence_penalty": 0.0    # Optional
}
```

### Response Format (Non-Streaming)

```python
{
    "id": "chatcmpl-123",
    "object": "chat.completion",
    "created": 1677652288,
    "model": "gpt-4",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Hello! How can I help you?"
            },
            "finish_reason": "stop"
        }
    ],
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 15,
        "total_tokens": 25
    }
}
```

### Response Format (Streaming)

```
data: {"choices": [{"delta": {"role": "assistant"}, "index": 0}]}

data: {"choices": [{"delta": {"content": "Hello"}, "index": 0}]}

data: {"choices": [{"delta": {"content": "!"}, "index": 0}]}

data: [DONE]
```

## 🔧 Configuration Management

Configuration priority (highest to lowest):
1. Request parameters
2. Command line arguments
3. Default values

## 🚀 Performance Optimizations

- **Model List Caching** - Cache for 5 minutes to reduce API calls
- **Streaming with Generators** - Memory-efficient chunked reading
- **Minimal Memory Footprint** - No large data structures in memory

## 🔒 Security Features

- **Input Validation** - Validate required parameters and types
- **API Key Authentication** - Optional Bearer token authentication
- **Error Sanitization** - Safe error messages without stack traces
- **Request Size Limits** - File upload and timeout limits

## 🌐 Internationalization (i18n)

Language auto-detection from environment. Supports English and Chinese.

## 📊 Logging

Log to `/tmp/mlx_web_server.log` with levels: INFO, WARNING, ERROR, DEBUG

## 🔮 Future Enhancements

- WebSocket support for bidirectional streaming
- Rate limiting and request throttling
- Metrics endpoints and monitoring
- Multi-model routing capabilities
