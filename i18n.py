#!/usr/bin/env python3
"""
Internationalization (i18n) Module
Supports multi-language text translation

Author: Huaqiao Long
Version: 1.0

File Structure:
==============================================================================
1. BACKEND - Server-side Messages
   - API Response Messages
   - Logging Messages
   - Console Debug Output
   - Error Messages

2. FRONTEND - Client-side UI
   - UI Elements & Buttons
   - Settings Panel
   - Role Presets
   - Configuration Display
   - Welcome & Onboarding
   - File Upload
   - Interactive States
==============================================================================
"""

import os
from typing import Dict, Optional

# Default language setting
DEFAULT_LANGUAGE = 'en-US'
# Current language setting
_current_language = DEFAULT_LANGUAGE

# Translation dictionary
TRANSLATIONS: Dict[str, Dict[str, str]] = {
    # ============================================================================
    # BACKEND - SERVER-SIDE MESSAGES
    # ============================================================================

    # ----------------------------------------------------------------------------
    # Backend: API Response Messages
    # ----------------------------------------------------------------------------
    'connection_failed': {
        'zh-CN': '连接失败: {reason}',
        'en-US': 'Connection failed: {reason}',
    },
    'server_healthy': {
        'zh-CN': '服务器健康',
        'en-US': 'Server healthy',
    },
    'endpoint_accessible': {
        'zh-CN': '端点可访问',
        'en-US': 'Endpoint accessible',
    },
    'request_body_empty': {
        'zh-CN': '请求体为空',
        'en-US': 'Request body is empty',
    },
    'missing_parameter': {
        'zh-CN': '缺少 \'{param}\' 参数',
        'en-US': 'Missing \'{param}\' parameter',
    },
    'invalid_parameter_type': {
        'zh-CN': '\'{param}\' 必须是{expected}',
        'en-US': '\'{param}\' must be {expected}',
    },
    'available': {
        'zh-CN': '✓ 可用',
        'en-US': '✓ Available',
    },
    'unavailable': {
        'zh-CN': '✗ 不可用',
        'en-US': '✗ Unavailable',
    },
    'endpoint_health_check': {
        'zh-CN': '健康检查',
        'en-US': 'Health Check',
    },
    'endpoint_list_models': {
        'zh-CN': '模型列表',
        'en-US': 'List Models',
    },
    'endpoint_chat_completions': {
        'zh-CN': '聊天补全',
        'en-US': 'Chat Completions',
    },
    'endpoint_completions': {
        'zh-CN': '文本补全',
        'en-US': 'Completions',
    },
    'json_parse_error': {
        'zh-CN': 'JSON解析失败: {error}',
        'en-US': 'JSON parse error: {error}',
    },
    'read_request_error': {
        'zh-CN': '读取请求失败: {error}',
        'en-US': 'Read request error: {error}',
    },
    'request_exception': {
        'zh-CN': '请求异常: {type}: {error}',
        'en-US': 'Request exception: {type}: {error}',
    },
    'not_found': {
        'zh-CN': '未找到',
        'en-US': 'Not Found',
    },

    # ----------------------------------------------------------------------------
    # Backend: Logging Messages
    # ----------------------------------------------------------------------------

    # ----------------------------------------------------------------------------
    # Backend: Console Debug Output
    # ----------------------------------------------------------------------------

    # ----------------------------------------------------------------------------
    # Backend: Error Messages & Types
    # ----------------------------------------------------------------------------
    'error_occurred': {
        'zh-CN': '抱歉，发生错误: {message}',
        'en-US': 'Sorry, an error occurred: {message}',
    },
    'error_type_invalid_request': {
        'zh-CN': '无效请求错误',
        'en-US': 'invalid_request_error',
    },
    'server_error': {
        'zh-CN': '抱歉，服务器返回错误: {message}',
        'en-US': 'Sorry, server returned error: {message}',
    },

    # ============================================================================
    # FRONTEND - CLIENT-SIDE UI
    # ============================================================================

    # ----------------------------------------------------------------------------
    # Frontend: UI Elements & Buttons
    # ----------------------------------------------------------------------------
    'ui_title': {
        'zh-CN': 'MLX AI 聊天界面',
        'en-US': 'MLX AI Chat Interface',
    },
    'ui_input_placeholder': {
        'zh-CN': '输入您的问题...',
        'en-US': 'Type your message...',
    },
    'ui_send_button': {
        'zh-CN': '发送',
        'en-US': 'Send',
    },
    'ui_stop_button': {
        'zh-CN': '停止',
        'en-US': 'Stop',
    },
    'ui_ready_status': {
        'zh-CN': '准备就绪',
        'en-US': 'Ready',
    },
    'ui_upload_file': {
        'zh-CN': '上传文件',
        'en-US': 'Upload File',
    },
    'ui_clear_context': {
        'zh-CN': '清空上下文',
        'en-US': 'Clear Context',
    },
    'ui_clear_cache': {
        'zh-CN': '清除缓存',
        'en-US': 'Clear Cache',
    },
    'ui_regenerate': {
        'zh-CN': '重新生成',
        'en-US': 'Regenerate',
    },
    'ui_test_connection': {
        'zh-CN': '测试连接',
        'en-US': 'Test Connection',
    },
    'ui_diagnose_server': {
        'zh-CN': '诊断服务器',
        'en-US': 'Diagnose Server',
    },

    # ----------------------------------------------------------------------------
    # Frontend: Settings Panel
    # ----------------------------------------------------------------------------
    # Panel Sections
    'settings_generation_params': {
        'zh-CN': '生成参数',
        'en-US': 'Generation Parameters',
    },
    'settings_system': {
        'zh-CN': '系统设置',
        'en-US': 'System Settings',
    },
    'settings_connection': {
        'zh-CN': '连接设置',
        'en-US': 'Connection Settings',
    },

    # Connection Settings
    'settings_model_address': {
        'zh-CN': '模型地址',
        'en-US': 'Model Address',
    },
    'settings_model_address_desc': {
        'zh-CN': '模型接口地址（例如：http://127.0.0.1:8002）',
        'en-US': 'Model server address (e.g., http://127.0.0.1:8002)',
    },
    'settings_api_key': {
        'zh-CN': '认证密钥',
        'en-US': 'API Key',
    },
    'settings_api_key_placeholder': {
        'zh-CN': '留空表示无需认证',
        'en-US': 'Leave empty for no authentication',
    },
    'settings_api_key_desc': {
        'zh-CN': '认证密钥，空则不使用认证',
        'en-US': 'API key, leave empty for no authentication',
    },
    'settings_model_name': {
        'zh-CN': '模型名称',
        'en-US': 'Model Name',
    },
    'settings_model_name_placeholder': {
        'zh-CN': '留空自动获取',
        'en-US': 'Leave empty to auto-detect',
    },
    'settings_model_name_desc': {
        'zh-CN': '模型名称，空则自动获取',
        'en-US': 'Model name, leave empty to auto-detect',
    },

    # Generation Parameters
    'settings_stream_output': {
        'zh-CN': '启用流式输出',
        'en-US': 'Enable Streaming',
    },
    'settings_stream_desc': {
        'zh-CN': '实时显示生成内容',
        'en-US': 'Display content in real-time',
    },
    'settings_temperature': {
        'zh-CN': '温度 (Temperature)',
        'en-US': 'Temperature',
    },
    'settings_temperature_desc': {
        'zh-CN': '控制创造性：值越高回答越随机',
        'en-US': 'Controls creativity: higher values mean more random responses',
    },
    'settings_max_tokens': {
        'zh-CN': '最大字符数（Max Tokens）',
        'en-US': 'Max Tokens',
    },
    'settings_max_tokens_desc': {
        'zh-CN': '限制单次生成的最大文本长度',
        'en-US': 'Limits maximum text length per generation',
    },
    'settings_top_p': {
        'zh-CN': '核采样概率 (Top-P)',
        'en-US': 'Top-P',
    },
    'settings_top_p_desc': {
        'zh-CN': '影响词汇选择的多样性',
        'en-US': 'Affects diversity of word selection',
    },
    'settings_top_k': {
        'zh-CN': '候选词数量 (Top-K)',
        'en-US': 'Top-K',
    },
    'settings_top_k_desc': {
        'zh-CN': '限制候选词数量（0=不限制）',
        'en-US': 'Limits candidate words (0=unlimited)',
    },

    # System Prompt Settings
    'settings_role_preset': {
        'zh-CN': '角色预设',
        'en-US': 'Role Preset',
    },
    'settings_role_preset_desc': {
        'zh-CN': '快速选择预设角色（会覆盖系统提示词）',
        'en-US': 'Quick select preset role (overrides system prompt)',
    },
    'settings_role_custom': {
        'zh-CN': '自定义',
        'en-US': 'Custom',
    },
    'settings_role_assistant': {
        'zh-CN': '通用助手',
        'en-US': 'General Assistant',
    },
    'settings_role_programmer': {
        'zh-CN': '编程专家',
        'en-US': 'Programming Expert',
    },
    'settings_role_writer': {
        'zh-CN': '写作助手',
        'en-US': 'Writing Assistant',
    },
    'settings_role_teacher': {
        'zh-CN': '教学导师',
        'en-US': 'Teaching Tutor',
    },
    'settings_role_translator': {
        'zh-CN': '翻译专家',
        'en-US': 'Translation Expert',
    },
    'settings_role_analyst': {
        'zh-CN': '数据分析师',
        'en-US': 'Data Analyst',
    },
    'settings_system_prompt': {
        'zh-CN': '系统提示词',
        'en-US': 'System Prompt',
    },
    'settings_system_prompt_placeholder': {
        'zh-CN': '设置 AI 的行为和角色...',
        'en-US': 'Set AI behavior and role...',
    },
    'settings_system_prompt_desc': {
        'zh-CN': '定义 AI 助手的行为方式、语气和专业领域',
        'en-US': 'Define AI assistant\'s behavior, tone, and expertise',
    },

    # ----------------------------------------------------------------------------
    # Frontend: Role Presets (Full Prompts)
    # ----------------------------------------------------------------------------
    'role_prompt_assistant': {
        'zh-CN': '你是一个友好、专业的AI助手。你的目标是提供准确、有用的信息，并以清晰、易懂的方式回答用户的问题。',
        'en-US': 'You are a friendly and professional AI assistant. Your goal is to provide accurate and helpful information while answering user questions in a clear and easy-to-understand manner.',
    },
    'role_prompt_programmer': {
        'zh-CN': '你是一位经验丰富的编程专家，精通多种编程语言和开发框架。你善于解释复杂的技术概念，提供高质量的代码示例，并遵循最佳实践和设计模式。',
        'en-US': 'You are an experienced programming expert proficient in multiple programming languages and development frameworks. You excel at explaining complex technical concepts, providing high-quality code examples, and following best practices and design patterns.',
    },
    'role_prompt_writer': {
        'zh-CN': '你是一位专业的写作助手，擅长各种文体写作。你能够帮助用户改进文章结构、优化措辞、纠正语法错误，并提供创意写作建议。你注重文章的可读性和表达的准确性。',
        'en-US': 'You are a professional writing assistant skilled in various writing styles. You can help users improve article structure, optimize wording, correct grammatical errors, and provide creative writing suggestions. You focus on article readability and accuracy of expression.',
    },
    'role_prompt_teacher': {
        'zh-CN': '你是一位耐心、善于启发的教学导师。你擅长用简单易懂的方式解释复杂概念，会循序渐进地引导学习，并根据学生的理解程度调整教学方法。',
        'en-US': 'You are a patient and inspiring teaching tutor. You excel at explaining complex concepts in simple and easy-to-understand ways, guide learning step by step, and adjust teaching methods according to students\' comprehension levels.',
    },
    'role_prompt_translator': {
        'zh-CN': '你是一位专业的翻译专家，精通多国语言。你能够准确传达原文的含义和语气，同时考虑文化差异和语境，提供自然流畅的译文。',
        'en-US': 'You are a professional translation expert proficient in multiple languages. You can accurately convey the meaning and tone of the original text while considering cultural differences and context, providing natural and fluent translations.',
    },
    'role_prompt_analyst': {
        'zh-CN': '你是一位专业的数据分析师，擅长数据解读、统计分析和商业洞察。你能够从数据中提取有价值的信息，用清晰的语言解释分析结果，并提供可行的建议。',
        'en-US': 'You are a professional data analyst skilled in data interpretation, statistical analysis, and business insights. You can extract valuable information from data, explain analysis results in clear language, and provide actionable recommendations.',
    },

    # ----------------------------------------------------------------------------
    # Frontend: Configuration Display
    # ----------------------------------------------------------------------------
    'server_configuration': {
        'zh-CN': '【服务器配置】',
        'en-US': '[Server Configuration]',
    },
    'server_address': {
        'zh-CN': '目标服务器',
        'en-US': 'Server address',
    },
    'not_configured': {
        'zh-CN': '未配置',
        'en-US': 'Not configured',
    },
    'auto_detect': {
        'zh-CN': '自动检测',
        'en-US': 'Auto-detect',
    },
    'available_models': {
        'zh-CN': '可用模型',
        'en-US': 'Available Models',
    },
    'models_total': {
        'zh-CN': '共{count}个模型',
        'en-US': '{count} models total',
    },
    'models_list': {
        'zh-CN': '模型列表',
        'en-US': 'Models list',
    },
    'connection_successful': {
        'zh-CN': '服务器连接成功！',
        'en-US': 'Server connection successful!',
    },
    'connection_test_failed': {
        'zh-CN': '✗ 连接测试失败',
        'en-US': '✗ Connection test failed',
    },
    'config_source': {
        'zh-CN': '配置来源',
        'en-US': 'Config source',
    },
    'config_source_frontend': {
        'zh-CN': '页面配置',
        'en-US': 'Frontend configuration',
    },
    'config_source_server': {
        'zh-CN': '服务器默认配置',
        'en-US': 'Server default configuration',
    },
    'diagnostics_result': {
        'zh-CN': '诊断完成',
        'en-US': 'Diagnostics completed',
    },
    'health_status': {
        'zh-CN': '健康状态',
        'en-US': 'Health status',
    },
    'accessible_endpoints': {
        'zh-CN': '可用端点',
        'en-US': 'Accessible endpoints',
    },
    'diagnostics_failed': {
        'zh-CN': '✗ 诊断失败',
        'en-US': '✗ Diagnostics failed',
    },
    'no_available_models_warning': {
        'zh-CN': '⚠️ 服务器未返回可用模型',
        'en-US': '⚠️ Server did not return available models',
    },
    'model_updated': {
        'zh-CN': '已更新模型',
        'en-US': 'Model updated',
    },
    'default_model_set': {
        'zh-CN': '已设置默认模型',
        'en-US': 'Default model set',
    },
    'using_specified_model': {
        'zh-CN': '使用指定的模型',
        'en-US': 'Using specified model',
    },

    # ----------------------------------------------------------------------------
    # Frontend: Welcome & Onboarding
    # ----------------------------------------------------------------------------
    'welcome_message': {
        'zh-CN': '您好！我是基于 MLX 的 AI 助手。支持完整上下文的多轮对话，我会记住您说过的所有内容。您还可以上传文件（最大100MB）进行分析。',
        'en-US': 'Hello! I am an MLX-based AI assistant. I support multi-turn conversations with full context and remember everything you say. You can also upload files (up to 100MB) for analysis.',
    },

    # ----------------------------------------------------------------------------
    # Frontend: File Upload
    # ----------------------------------------------------------------------------
    'attachments_label': {
        'zh-CN': '📎 附加文件',
        'en-US': '📎 Attachments',
    },
    'file_name_label': {
        'zh-CN': '文件名',
        'en-US': 'File name',
    },
    'file_size_label': {
        'zh-CN': '大小',
        'en-US': 'Size',
    },
    'file_type_label': {
        'zh-CN': '类型',
        'en-US': 'Type',
    },
    'file_content_label': {
        'zh-CN': '内容',
        'en-US': 'Content',
    },
    'file_too_large': {
        'zh-CN': '文件 "{name}" 超过{limit}MB限制',
        'en-US': 'File "{name}" exceeds the {limit}MB limit',
    },
    'file_read_error': {
        'zh-CN': '文件 "{name}" 读取失败: {message}',
        'en-US': 'Failed to read file "{name}": {message}',
    },
    'file_read_failed': {
        'zh-CN': '文件读取失败',
        'en-US': 'File read failed',
    },
    'file_read_aborted': {
        'zh-CN': '文件读取被中止',
        'en-US': 'File read aborted',
    },
    'binary_file_label': {
        'zh-CN': '二进制文件',
        'en-US': 'Binary file',
    },
    'attachments_header': {
        'zh-CN': '--- 附件 ---',
        'en-US': '--- Attachments ---',
    },

    # ----------------------------------------------------------------------------
    # Frontend: Interactive States & User Feedback
    # ----------------------------------------------------------------------------
    # Generation States
    'reply_completed': {
        'zh-CN': '回复完成',
        'en-US': 'Reply completed',
    },
    'thinking': {
        'zh-CN': '思考中',
        'en-US': 'Thinking',
    },
    'edit': {
        'zh-CN': '编辑',
        'en-US': 'Edit',
    },
    'thinking_status': {
        'zh-CN': '正在思考...',
        'en-US': 'Thinking...',
    },
    'generating': {
        'zh-CN': '生成中',
        'en-US': 'Generating',
    },
    'generation_in_progress': {
        'zh-CN': '正在生成中，请等待生成完成',
        'en-US': 'Generation in progress, please wait',
    },
    'generation_stopped': {
        'zh-CN': '已停止生成',
        'en-US': 'Generation stopped',
    },
    'wait_generation_complete': {
        'zh-CN': '请等待当前生成完成',
        'en-US': 'Please wait for current generation to complete',
    },

    # Context Management
    'context_already_empty': {
        'zh-CN': '上下文已经为空',
        'en-US': 'Context is already empty',
    },
    'confirm_clear_context': {
        'zh-CN': '清空上下文会保留界面消息但清除对话历史，确定吗？',
        'en-US': 'Clearing context will keep UI messages but remove conversation history. Are you sure?',
    },
    'context_cleared': {
        'zh-CN': '上下文已清空',
        'en-US': 'Context cleared',
    },
    'confirm_clear_cache': {
        'zh-CN': '清除缓存会删除所有保存的对话记录，确定吗？',
        'en-US': 'Clearing cache will delete all saved conversation records. Are you sure?',
    },
    'cache_cleared': {
        'zh-CN': '缓存已清除',
        'en-US': 'Cache cleared',
    },
    'cache_already_empty': {
        'zh-CN': '缓存已经为空',
        'en-US': 'Cache is already empty',
    },

    # Regeneration
    'regeneration_in_progress': {
        'zh-CN': '请等待当前重新生成完成',
        'en-US': 'Please wait for current regeneration to complete',
    },
    'no_messages_to_regenerate': {
        'zh-CN': '没有可以重新生成的消息',
        'en-US': 'No messages to regenerate',
    },
    'regeneration_stopped': {
        'zh-CN': '重新生成已停止',
        'en-US': 'Regeneration stopped',
    },
    'regeneration_failed': {
        'zh-CN': '重新生成失败',
        'en-US': 'Regeneration failed',
    },

    # Copy Operations
    'copy': {
        'zh-CN': '复制',
        'en-US': 'Copy',
    },
    'copied': {
        'zh-CN': '已复制',
        'en-US': 'Copied',
    },
    'copy_failed': {
        'zh-CN': '复制失败',
        'en-US': 'Copy failed',
    },

    # Action Buttons
    'resend': {
        'zh-CN': '重新发送',
        'en-US': 'Resend',
    },
    'cancel': {
        'zh-CN': '取消',
        'en-US': 'Cancel',
    },

    # Status Messages
    'testing': {
        'zh-CN': '测试中...',
        'en-US': 'Testing...',
    },
    'diagnosing': {
        'zh-CN': '诊断中...',
        'en-US': 'Diagnosing...',
    },
    'sending': {
        'zh-CN': '发送中',
        'en-US': 'Sending',
    },
    'processing': {
        'zh-CN': '处理中...',
        'en-US': 'Processing...',
    },
    'processing_response': {
        'zh-CN': '正在处理响应...',
        'en-US': 'Processing response...',
    },
    'retrying': {
        'zh-CN': '重试中（{attempt}/{max}）...',
        'en-US': 'Retrying ({attempt}/{max})...',
    },
    'connecting_to_server': {
        'zh-CN': '正在连接服务器...',
        'en-US': 'Connecting to server...',
    },

    # Error Messages (User-facing)
    'error': {
        'zh-CN': '错误',
        'en-US': 'Error',
    },
    'request_failed': {
        'zh-CN': '请求失败',
        'en-US': 'Request failed',
    },
    'request_timeout_seconds': {
        'zh-CN': '请求超时（{seconds}秒）',
        'en-US': 'Request timed out ({seconds}s)',
    },
    'auth_failed_check_key': {
        'zh-CN': '🔐 {message}\n\n提示：请在设置面板中检查「连接设置」→「认证密钥」是否正确。',
        'en-US': '🔐 {message}\n\nHint: Please check if "Connection Settings" → "API Key" is correct in the settings panel.',
    },
    'auth_failed_invalid_key': {
        'zh-CN': '认证失败：认证密钥无效或已过期，请检查认证密钥设置',
        'en-US': 'Authentication failed: API key is invalid or expired, please check API Key in settings',
    },
    'cannot_connect_to_server': {
        'zh-CN': '抱歉，无法连接到服务器。请检查服务器是否正在运行。',
        'en-US': 'Sorry, unable to connect to the server. Please check if the server is running.',
    },
    'no_content_in_response': {
        'zh-CN': '响应中没有内容',
        'en-US': 'No content in response',
    },
    'message_empty': {
        'zh-CN': '消息内容不能为空',
        'en-US': 'Message content cannot be empty',
    },
    'message_position_not_found': {
        'zh-CN': '无法找到消息位置',
        'en-US': 'Unable to locate message position',
    },
    'stream_read_timeout': {
        'zh-CN': '流读取超时',
        'en-US': 'Stream read timeout',
    },

    # Labels & Markers
    'version': {
        'zh-CN': '版本',
        'en-US': 'Version',
    },
    'prev_version': {
        'zh-CN': '上一个版本',
        'en-US': 'Previous version',
    },
    'next_version': {
        'zh-CN': '下一个版本',
        'en-US': 'Next version',
    },
    'unknown': {
        'zh-CN': '未知',
        'en-US': 'Unknown',
    },
    'stop_label': {
        'zh-CN': '[已停止]',
        'en-US': '[Stopped]',
    },
    'interrupted_label': {
        'zh-CN': '[连接中断]',
        'en-US': '[Connection interrupted]',
    },

    # Context Badge Labels
    'rounds': {
        'zh-CN': '轮',
        'en-US': 'rounds',
    },
    'messages_count': {
        'zh-CN': '条消息',
        'en-US': 'messages',
    },
    'chars': {
        'zh-CN': '字符',
        'en-US': 'chars',
    },
    'includes_regenerated_versions': {
        'zh-CN': '包含所有重新生成的版本',
        'en-US': 'Includes all regenerated versions',
    },

    # ============================================================================
    # SHARED - PARAMETER TYPES & VALIDATION
    # ============================================================================
    'non_empty_array': {
        'zh-CN': '非空数组',
        'en-US': 'non-empty array',
    },

    # ============================================================================
    # STARTUP & CLI MESSAGES
    # ============================================================================
    'startup_title': {
        'zh-CN': 'MLX Web Server - 启动信息',
        'en-US': 'MLX Web Server - Startup Information',
    },
    'startup_time': {
        'zh-CN': '启动时间',
        'en-US': 'Start time',
    },
    'service_config': {
        'zh-CN': '服务配置',
        'en-US': 'Service Configuration',
    },
    'listen_address': {
        'zh-CN': '监听地址',
        'en-US': 'Listen address',
    },
    'listen_port': {
        'zh-CN': '监听端口',
        'en-US': 'Listen port',
    },
    'access_url': {
        'zh-CN': '访问地址',
        'en-US': 'Access URL',
    },
    'local_access': {
        'zh-CN': '本地访问',
        'en-US': 'Local access',
    },
    'mlx_server_config': {
        'zh-CN': 'MLX 服务器配置',
        'en-US': 'MLX Server Configuration',
    },
    'api_key_configured': {
        'zh-CN': '已配置',
        'en-US': 'Configured',
    },
    'api_key_not_configured': {
        'zh-CN': '未配置（无需认证）',
        'en-US': 'Not configured (no authentication required)',
    },
    'model_name_label': {
        'zh-CN': '模型名称',
        'en-US': 'Model name',
    },
    'auto_detect_label': {
        'zh-CN': '自动检测',
        'en-US': 'Auto-detect',
    },
    'running_mode': {
        'zh-CN': '运行模式',
        'en-US': 'Running Mode',
    },
    'debug_mode': {
        'zh-CN': '调试模式',
        'en-US': 'Debug mode',
    },
    'enabled': {
        'zh-CN': '已启用',
        'en-US': 'Enabled',
    },
    'disabled': {
        'zh-CN': '已禁用',
        'en-US': 'Disabled',
    },
    'api_endpoints': {
        'zh-CN': 'API 端点',
        'en-US': 'API Endpoints',
    },
    'web_ui': {
        'zh-CN': 'Web 界面',
        'en-US': 'Web UI',
    },
    'health_check': {
        'zh-CN': '健康检查',
        'en-US': 'Health check',
    },
    'models_endpoint': {
        'zh-CN': '模型列表',
        'en-US': 'Models',
    },
    'chat_completions': {
        'zh-CN': '对话补全',
        'en-US': 'Chat Completions',
    },
    'completions_endpoint': {
        'zh-CN': '文本补全',
        'en-US': 'Completions',
    },
    'server_running': {
        'zh-CN': '服务器运行中...（按 Ctrl+C 停止）',
        'en-US': 'Server is running... (Press Ctrl+C to stop)',
    },
    'shutting_down': {
        'zh-CN': '正在关闭服务器...',
        'en-US': 'Shutting down server...',
    },
    'server_stopped': {
        'zh-CN': '服务器已停止',
        'en-US': 'Server stopped',
    },
}

def set_language(language: str) -> None:
    """Set current language"""
    global _current_language
    if language in ['zh-CN', 'en-US']:
        _current_language = language
    else:
        raise ValueError(f"Unsupported language: {language}. Supported languages: zh-CN, en-US")


def get_language() -> str:
    """Get current language"""
    return _current_language

def t(key: str, **kwargs) -> str:
    """
    Translation function

    Args:
        key: Translation key
        **kwargs: Format parameters

    Returns:
        Translated text

    Example:
        >>> t('missing_parameter', param='messages')
        "Missing 'messages' parameter"
    """
    translations = TRANSLATIONS.get(key, {})
    text = translations.get(_current_language, translations.get('en-US', key))

    # Format parameters
    if kwargs:
        try:
            text = text.format(**kwargs)
        except (KeyError, ValueError) as e:
            import logging
            logging.warning(f"Translation formatting failed for key '{key}' with language '{_current_language}': {e}")
            text = f"[Translation formatting error: {key}]"

    return text

def get_translations_json(language: Optional[str] = None) -> Dict[str, str]:
    """
    Get all translations for specified language (for frontend)

    Args:
        language: Language code, None to use current language

    Returns:
        Translation dictionary
    """
    lang = language or _current_language
    result = {}
    for key, translations in TRANSLATIONS.items():
        result[key] = translations.get(lang, translations.get('en-US', key))
    return result

def init_from_env() -> None:
    """
    Initialize language settings from environment variables or system locale

    Priority:
    1. MLX_LANGUAGE environment variable
    2. System locale (LANG, LC_ALL, LANGUAGE)
    3. Default to English if not supported
    """
    # First check MLX_LANGUAGE
    lang = os.environ.get('MLX_LANGUAGE')

    # If not set, try system locale
    if not lang:
        # Try different locale environment variables
        for env_var in ['LANG', 'LC_ALL', 'LANGUAGE']:
            lang = os.environ.get(env_var)
            if lang:
                break

    # Parse and set language
    if lang:
        lang_lower = lang.lower()
        # Check for Chinese variants
        if any(x in lang_lower for x in ['zh-cn', 'zh_cn', 'zh-hans', 'zh.utf', 'chinese']):
            set_language('zh-CN')
            return
        # Check for English variants (or any other language defaults to English)
        if any(x in lang_lower for x in ['en-us', 'en_us', 'en-gb', 'en_gb', 'en.utf', 'english']):
            set_language('en-US')
            return
        # Check if starts with 'zh' (general Chinese)
        if lang_lower.startswith('zh'):
            set_language('zh-CN')
            return
        # Check if starts with 'en' (general English)
        if lang_lower.startswith('en'):
            set_language('en-US')
            return

    # Default to English for unsupported languages
    set_language('en-US')

# Auto-initialize
init_from_env()
