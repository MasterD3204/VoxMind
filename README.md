Cấu trúc thư mục:
voice-chatbot/
│
├── pyproject.toml                 # Dependencies & build config
├── config/
│   ├── default.yaml               # Config mặc định
│   ├── models.yaml                # Đường dẫn model, GPU allocation
│   └── logging.yaml               # Log config
│
├── models/                        # Thư mục chứa model weights (gitignore)
│   ├── stt/
│   ├── llm/
│   ├── tts/
│   └── embeddings/
│
├── src/
│   ├── __init__.py
│   │
│   ├── core/                      # ★ DOMAIN CORE - không phụ thuộc gì
│   │   ├── __init__.py
│   │   ├── events.py              # Event definitions (dataclass)
│   │   ├── state_machine.py       # Conversation states
│   │   ├── models.py              # Domain models (Message, Turn, Session)
│   │   ├── latency.py             # LatencyTracker
│   │   └── exceptions.py          # Custom exceptions
│   │
│   ├── ports/                     # ★ INTERFACES (Abstract Base Classes)
│   │   ├── __init__.py
│   │   ├── stt_port.py            # class STTPort(ABC)
│   │   ├── llm_port.py            # class LLMPort(ABC)
│   │   ├── tts_port.py            # class TTSPort(ABC)
│   │   ├── rag_port.py            # class RAGPort(ABC)
│   │   ├── audio_port.py          # class AudioInputPort, AudioOutputPort
│   │   ├── storage_port.py        # class StoragePort(ABC)
│   │   └── event_bus_port.py      # class EventBusPort(ABC)
│   │
│   ├── adapters/                  # ★ IMPLEMENTATIONS (swap thoải mái)
│   │   ├── __init__.py
│   │   ├── stt/
│   │   │   ├── faster_whisper_adapter.py
│   │   │   └── whisper_cpp_adapter.py
│   │   ├── llm/
│   │   │   ├── llamacpp_adapter.py
│   │   │   ├── vllm_adapter.py
│   │   │   └── ollama_adapter.py
│   │   ├── tts/
│   │   │   ├── piper_adapter.py
│   │   │   └── coqui_xtts_adapter.py
│   │   ├── rag/
│   │   │   ├── chromadb_adapter.py
│   │   │   └── faiss_adapter.py
│   │   ├── audio/
│   │   │   ├── portaudio_adapter.py
│   │   │   └── sounddevice_adapter.py
│   │   ├── storage/
│   │   │   └── json_file_adapter.py
│   │   └── event_bus/
│   │       └── in_memory_event_bus.py
│   │
│   ├── services/                  # ★ APPLICATION SERVICES
│   │   ├── __init__.py
│   │   ├── orchestrator.py        # ConversationOrchestrator (trái tim)
│   │   ├── audio_pipeline.py      # VAD + Audio chunking
│   │   ├── barge_in_handler.py    # Barge-in detection & interrupt
│   │   ├── session_manager.py     # Quản lý session & history
│   │   └── gpu_manager.py         # VRAM allocation strategy
│   │
│   ├── ui/                        # ★ PRESENTATION
│   │   ├── __init__.py
│   │   ├── app.py                 # Main GUI entry
│   │   ├── widgets/
│   │   │   ├── chat_panel.py      # Chat display
│   │   │   ├── audio_visualizer.py# Waveform display
│   │   │   ├── mode_switcher.py   # Voice ⟷ Text toggle
│   │   │   └── latency_panel.py   # Real-time latency display
│   │   └── styles/
│   │       └── theme.qss
│   │
│   └── di/                        # ★ DEPENDENCY INJECTION
│       ├── __init__.py
│       └── container.py           # Wire everything together
│
├── tests/
│   ├── unit/
│   │   ├── test_orchestrator.py
│   │   ├── test_state_machine.py
│   │   └── test_latency.py
│   ├── integration/
│   │   ├── test_stt_pipeline.py
│   │   └── test_full_turn.py
│   └── mocks/
│       ├── mock_stt.py
│       └── mock_llm.py
│
├── scripts/
│   ├── download_models.py
│   └── benchmark.py
│
└── data/
    ├── history/                   # JSON conversation logs
    └── rag_documents/             # Documents for RAG
