# Deepgram Audio Transcription Integration

A production-ready implementation of the Deepgram audio transcription integration from the Anthropic Cookbook. This implementation provides comprehensive audio processing capabilities including real-time streaming, batch processing, speaker diarization, and language detection.

## Features

- **Multi-format Support**: MP3, WAV, FLAC, M4A, OGG, WEBM, MP4
- **Real-time Streaming**: Process audio in real-time with progressive transcripts
- **Batch Processing**: Handle multiple files concurrently with configurable limits
- **Speaker Diarization**: Identify and separate different speakers
- **Language Detection**: Auto-detect or specify transcription language
- **Audio Validation**: Comprehensive file format and integrity checking
- **Mock Client**: Full testing support with realistic mock responses
- **Webhook Support**: Async processing with callback handling
- **Error Handling**: Robust error handling and validation
- **Performance Optimized**: Concurrent processing and efficient resource usage

## Installation

```bash
# Install dependencies
pip install -r requirements.txt

# For development and testing
pip install -e .
```

## Quick Start

### Basic Transcription

```python
import asyncio
from deepgram_audio import DeepgramTranscription, TranscriptionOptions

async def basic_transcription():
    async with DeepgramTranscription(api_key="your_deepgram_api_key") as transcriber:
        # Simple transcription
        result = await transcriber.transcribe_file("audio.wav")
        print(f"Transcript: {result.transcript}")
        print(f"Confidence: {result.confidence}")

# Run the example
asyncio.run(basic_transcription())
```

### Advanced Configuration

```python
from deepgram_audio import DeepgramTranscription, TranscriptionOptions, Language

async def advanced_transcription():
    # Configure transcription options
    options = TranscriptionOptions(
        model="nova-2",
        language=Language.ENGLISH,
        punctuate=True,
        diarize=True,          # Enable speaker diarization
        confidence=True,       # Include confidence scores
        alternatives=3,        # Get 3 alternative transcripts
        keywords=["Deepgram", "API", "transcription"],  # Custom vocabulary
        smart_format=True,     # Smart formatting
        numerals=True          # Convert numbers to numerals
    )
    
    async with DeepgramTranscription(api_key="your_api_key") as transcriber:
        result = await transcriber.transcribe_file("meeting.wav", options)
        
        print(f"Main transcript: {result.transcript}")
        print(f"Confidence: {result.confidence}")
        print(f"Detected language: {result.language}")
        
        # Show alternatives
        for i, alt in enumerate(result.alternatives):
            print(f"Alternative {i+1}: {alt['transcript']} (confidence: {alt['confidence']})")
        
        # Show speaker information
        if result.speakers:
            from deepgram_audio import format_transcript_with_speakers
            formatted = format_transcript_with_speakers(result)
            print(f"Speaker-separated transcript:\n{formatted}")

asyncio.run(advanced_transcription())
```

### Real-time Streaming

```python
async def streaming_transcription():
    async with DeepgramTranscription(api_key="your_api_key") as transcriber:
        print("Starting streaming transcription...")
        
        async for chunk in transcriber.stream_transcribe("live_audio.wav"):
            if chunk.is_final:
                print(f"FINAL: {chunk.transcript}")
            else:
                print(f"Partial: {chunk.transcript}")
                
            if chunk.confidence:
                print(f"Confidence: {chunk.confidence}")

asyncio.run(streaming_transcription())
```

### Batch Processing

```python
async def batch_processing():
    audio_files = [
        "meeting1.wav",
        "meeting2.mp3",
        "interview.flac",
        "podcast.m4a"
    ]
    
    async with DeepgramTranscription(api_key="your_api_key") as transcriber:
        # Process up to 3 files concurrently
        results = await transcriber.batch_process(
            audio_files, 
            max_concurrent=3
        )
        
        for i, result in enumerate(results):
            print(f"\nFile {i+1}: {audio_files[i]}")
            print(f"Transcript: {result.transcript[:100]}...")
            print(f"Processing time: {result.processing_time:.2f}s")

asyncio.run(batch_processing())
```

### Language Detection

```python
async def language_detection():
    async with DeepgramTranscription(api_key="your_api_key") as transcriber:
        # Auto-detect language
        lang_info = await transcriber.detect_language("multilingual_audio.wav")
        
        print(f"Detected language: {lang_info['detected_language']}")
        print(f"Confidence: {lang_info['confidence']}")
        print("Alternative languages:")
        for alt in lang_info['alternatives']:
            print(f"  {alt['transcript']}")

asyncio.run(language_detection())
```

### Speaker Diarization

```python
async def speaker_diarization():
    async with DeepgramTranscription(api_key="your_api_key") as transcriber:
        # Transcribe with speaker separation
        result = await transcriber.transcribe_with_diarization("meeting.wav")
        
        # Format with speaker labels
        from deepgram_audio import format_transcript_with_speakers
        formatted_transcript = format_transcript_with_speakers(result)
        
        print("Conversation with speakers:")
        print(formatted_transcript)
        
        # Access raw speaker data
        for speaker_info in result.speakers:
            print(f"Speaker {speaker_info['speaker']}: "
                  f"{speaker_info['start']:.2f}s - {speaker_info['end']:.2f}s")

asyncio.run(speaker_diarization())
```

### Webhook Processing

```python
from deepgram_audio import WebhookHandler

# Set up webhook handler
webhook_handler = WebhookHandler(
    callback_url="https://your-domain.com/deepgram-webhook",
    verification_token="your_secret_token"
)

# Register event handlers
@webhook_handler.register_handler("transcription.complete")
async def handle_transcription_complete(payload):
    print(f"Transcription completed: {payload['transcript']}")

@webhook_handler.register_handler("transcription.error")
async def handle_transcription_error(payload):
    print(f"Transcription error: {payload['error']}")

# Process incoming webhook (in your web server)
async def process_webhook(request):
    payload = await request.json()
    headers = dict(request.headers)
    
    await webhook_handler.process_webhook(payload, headers)
    return {"status": "ok"}
```

## Audio File Validation

```python
from deepgram_audio import AudioProcessor, AudioValidationError

# Validate audio files before processing
try:
    AudioProcessor.validate_audio_file("audio.wav")
    print("Audio file is valid")
    
    # Get detailed audio information
    info = AudioProcessor.get_audio_info("audio.wav")
    print(f"Format: {info['format']}")
    print(f"Duration: {info['duration']:.2f}s")
    print(f"Sample rate: {info['framerate']} Hz")
    print(f"Channels: {info['channels']}")
    
except AudioValidationError as e:
    print(f"Invalid audio file: {e}")
```

## Testing with Mock Client

```python
# Use mock client for testing without API calls
async def test_with_mock():
    async with DeepgramTranscription(api_key="test_key", mock=True) as transcriber:
        # All methods work the same, but use mock responses
        result = await transcriber.transcribe_file("test.wav")
        print(f"Mock transcript: {result.transcript}")
        
        # Test streaming
        async for chunk in transcriber.stream_transcribe("test.wav"):
            print(f"Mock chunk: {chunk.transcript}")

asyncio.run(test_with_mock())
```

## Error Handling

```python
from deepgram_audio import TranscriptionError, AudioValidationError

async def robust_transcription():
    async with DeepgramTranscription(api_key="your_api_key") as transcriber:
        try:
            result = await transcriber.transcribe_file("audio.wav")
            print(f"Success: {result.transcript}")
            
        except AudioValidationError as e:
            print(f"Audio file error: {e}")
        except TranscriptionError as e:
            print(f"Transcription failed: {e}")
        except Exception as e:
            print(f"Unexpected error: {e}")

asyncio.run(robust_transcription())
```

## Custom Vocabulary and Formatting

```python
from deepgram_audio import create_custom_vocabulary

async def custom_vocabulary_example():
    # Create custom vocabulary for better accuracy
    vocab = create_custom_vocabulary([
        "Anthropic", "Claude", "DeepGram", 
        "AI", "machine learning", "API"
    ])
    
    options = TranscriptionOptions(
        keywords=vocab["keywords"],
        smart_format=True,
        punctuate=True,
        numerals=True
    )
    
    async with DeepgramTranscription(api_key="your_api_key") as transcriber:
        result = await transcriber.transcribe_file("tech_talk.wav", options)
        print(f"Enhanced transcript: {result.transcript}")

asyncio.run(custom_vocabulary_example())
```

## Performance Monitoring

```python
import time

async def performance_monitoring():
    async with DeepgramTranscription(api_key="your_api_key") as transcriber:
        start_time = time.time()
        
        result = await transcriber.transcribe_file("large_audio.wav")
        
        total_time = time.time() - start_time
        audio_duration = result.metadata.get("duration", 0)
        
        print(f"Processing time: {result.processing_time:.2f}s")
        print(f"Total time: {total_time:.2f}s")
        print(f"Audio duration: {audio_duration:.2f}s")
        print(f"Real-time factor: {total_time/audio_duration:.2f}x")

asyncio.run(performance_monitoring())
```

## Running Tests

```bash
# Run all tests
python -m pytest test_deepgram_audio.py -v

# Run specific test categories
python -m pytest test_deepgram_audio.py::TestTranscriptionOptions -v
python -m pytest test_deepgram_audio.py::TestDeepgramTranscription -v

# Run quick tests (excluding slow integration tests)
python test_deepgram_audio.py quick

# Run with coverage
python -m pytest test_deepgram_audio.py --cov=deepgram_audio --cov-report=html
```

## Configuration Options

### TranscriptionOptions Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | str | "nova-2" | Deepgram model to use |
| `language` | Language | AUTO | Target language for transcription |
| `punctuate` | bool | True | Add punctuation to transcript |
| `diarize` | bool | False | Enable speaker diarization |
| `ner` | bool | False | Named Entity Recognition |
| `profanity_filter` | bool | False | Filter profanity from transcript |
| `redact` | List[str] | [] | List of items to redact |
| `search` | List[str] | [] | Search for specific terms |
| `replace` | Dict[str, str] | {} | Replace terms in transcript |
| `keywords` | List[str] | [] | Custom vocabulary words |
| `numerals` | bool | True | Convert numbers to numerals |
| `smart_format` | bool | True | Apply smart formatting |
| `alternatives` | int | 1 | Number of alternative transcripts (1-10) |
| `confidence` | bool | True | Include confidence scores |
| `utterances` | bool | False | Split into utterances |
| `webhook` | str | None | Webhook URL for async processing |

### Supported Languages

- English (en)
- Spanish (es)
- French (fr)
- German (de)
- Italian (it)
- Portuguese (pt)
- Russian (ru)
- Japanese (ja)
- Korean (ko)
- Chinese (zh)
- Auto-detect (auto)

### Supported Audio Formats

- MP3 (.mp3)
- WAV (.wav)
- FLAC (.flac)
- M4A (.m4a)
- OGG (.ogg)
- WEBM (.webm)
- MP4 (.mp4)

## API Reference

### DeepgramTranscription

Main class for audio transcription.

#### Methods

- `transcribe_file(file_path, options)`: Transcribe an audio file
- `stream_transcribe(audio_file, options, chunk_size)`: Stream transcribe with progressive results
- `batch_process(file_paths, options, max_concurrent)`: Process multiple files concurrently
- `detect_language(file_path)`: Auto-detect audio language
- `transcribe_with_diarization(file_path, options)`: Transcribe with speaker separation

### TranscriptionResult

Result object containing transcription data.

#### Properties

- `transcript`: Main transcription text
- `confidence`: Overall confidence score (0-1)
- `words`: List of word-level timing and confidence data
- `speakers`: Speaker diarization information
- `language`: Detected language
- `alternatives`: Alternative transcription candidates
- `metadata`: Additional processing metadata
- `processing_time`: Time taken for transcription

### StreamingResult

Streaming transcription chunk.

#### Properties

- `transcript`: Current partial or final transcript
- `is_final`: Whether this is the final result for this segment
- `confidence`: Confidence score for this chunk
- `words`: Word-level data for this chunk
- `start_time`: Start time of this chunk
- `end_time`: End time of this chunk

## Best Practices

1. **Audio Quality**: Use high-quality audio files (16kHz+ sample rate, clear speech)
2. **File Size**: Keep files under 500MB for optimal performance
3. **Concurrency**: Limit concurrent transcriptions based on your API limits
4. **Error Handling**: Always wrap transcription calls in try-catch blocks
5. **Validation**: Validate audio files before processing
6. **Custom Vocabulary**: Use keywords for domain-specific terms
7. **Language**: Specify language when known for better accuracy
8. **Testing**: Use the mock client for development and testing

## Troubleshooting

### Common Issues

1. **AudioValidationError**: Check file format and size
2. **TranscriptionError**: Verify API key and network connection
3. **Low Confidence**: Try different models or add custom vocabulary
4. **Speaker Mixing**: Enable diarization and utterance detection
5. **Slow Processing**: Reduce concurrent requests or file size

### Performance Optimization

1. Use appropriate models for your use case
2. Enable only needed features (diarization, NER, etc.)
3. Batch process multiple files efficiently
4. Use streaming for real-time applications
5. Cache results when appropriate

## License

This implementation is based on the Anthropic Cookbook and is provided as an educational example. Please ensure you comply with Deepgram's terms of service and API usage guidelines.

## Contributing

1. Follow the existing code style and patterns
2. Add tests for new functionality
3. Update documentation for API changes
4. Ensure backward compatibility when possible