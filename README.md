# MLX Web Server

A lightweight, OpenAI-compatible web server for MLX model servers. Built with Python's standard library - no external dependencies required.

## ✨ Features

- 🔌 **OpenAI-Compatible API** - Drop-in replacement for OpenAI API endpoints
- 🌊 **Streaming Support** - Real-time token-by-token response streaming
- 💬 **Modern Web UI** - Built-in chat interface
- 📦 **Model Management** - Automatic model discovery and caching
- 🛡️ **Production Ready** - Error handling and logging

## 📋 Requirements

- Python 3.8 or higher
- MLX model server running (default: `http://127.0.0.1:8002`)
- No external dependencies

## 🚀 Quick Start

```bash
# Start the server (default port 8080)
python3 server.py

# Custom port
python3 server.py --port 8080

# With API key
python3 server.py --api-key your-secret-key
```

Access web interface at `http://localhost:8080`

## 📚 API Usage

```bash
# Chat completion
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Hello"}],
    "temperature": 0.7,
    "max_tokens": 100
  }'

# List models
curl http://localhost:8080/v1/models

# Health check
curl http://localhost:8080/health
```

## 💡 Python Example

```python
import json
import urllib.request

url = "http://localhost:8080/v1/chat/completions"
data = {
    "messages": [{"role": "user", "content": "What is Python?"}],
    "temperature": 0.7,
    "max_tokens": 200
}

req = urllib.request.Request(
    url,
    data=json.dumps(data).encode('utf-8'),
    headers={'Content-Type': 'application/json'},
    method='POST'
)

with urllib.request.urlopen(req) as response:
    result = json.loads(response.read().decode('utf-8'))
    print(result['choices'][0]['message']['content'])
```

## 🧪 Testing

```bash
# Run unit tests
python3 tests/test_server.py

# Check code compilation
python3 -m compileall . -q
```

## ⚙️ Configuration

Modify settings in `server.py`:

```python
DEFAULT_CONFIG = {
    'mlx_server': 'http://127.0.0.1:8002',
    'api_key': '',
    'timeout': 300,
    'max_retries': 3
}
```

Change language in `i18n.py`:

```python
CURRENT_LANGUAGE = 'zh'  # Chinese
CURRENT_LANGUAGE = 'en'  # English
```

## 🌐 Web Interface

Built-in UI at `http://localhost:8080` provides:

- Real-time chat with streaming
- Syntax highlighting
- File upload
- Parameter tuning
- Multi-language support

## 🐛 Troubleshooting

**Connection Refused:**
```bash
# Verify MLX server
curl http://127.0.0.1:8002/health

# Use different port
python3 server.py --port 8090
```

**Port Already in Use:**
```bash
lsof -ti:8080 | xargs kill -9
```

**No Models Found:**
```bash
curl -X POST http://localhost:8080/api/diagnose
```

## 📁 Project Structure

```
mlx_web_server/
├── server.py          # Main server
├── i18n.py            # Internationalization
├── README.md          # This file
├── LICENSE            # MIT License
├── examples/          # Usage examples
├── tests/             # Test suite
└── docs/              # Architecture
```

## 🔐 Security

- API key authentication
- CORS support
- Input validation
- Error sanitization

**Best Practices:**
- Use `--api-key` in production
- Run behind reverse proxy
- Enable HTTPS

## 📊 Logging

Logs to `/tmp/mlx_web_server.log`

```bash
# View logs
tail -f /tmp/mlx_web_server.log
```

## 🎯 Performance

- Model list caching (5 minutes)
- Efficient streaming
- Minimal memory usage
- Zero external dependencies

## 📚 Documentation

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for system design.

## 📄 License

MIT License - see [LICENSE](LICENSE)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Commit changes
4. Open a Pull Request

---

**Ready to go! 🚀**
