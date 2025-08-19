"""
Comprehensive test suite for Deepgram Audio Transcription Integration

Tests cover all major functionality including:
- Basic transcription
- Streaming transcription
- Batch processing
- Audio validation
- Error handling
- Mock client functionality
- Speaker diarization
- Language detection
- Webhook handling

Run tests with: python -m pytest test_deepgram_audio.py -v
"""

import asyncio
import json
import os
import tempfile
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from deepgram_audio import (
    AudioFormat,
    AudioProcessor,
    AudioValidationError,
    DeepgramTranscription,
    Language,
    MockDeepgramClient,
    StreamingResult,
    TranscriptionError,
    TranscriptionOptions,
    TranscriptionResult,
    WebhookHandler,
    calculate_word_accuracy,
    create_custom_vocabulary,
    format_transcript_with_speakers,
)


class TestTranscriptionOptions:
    """Test TranscriptionOptions configuration"""
    
    def test_default_options(self):
        """Test default transcription options"""
        options = TranscriptionOptions()
        
        assert options.model == "nova-2"
        assert options.language == Language.AUTO
        assert options.punctuate is True
        assert options.diarize is False
        assert options.confidence is True
        assert options.alternatives == 1
        
    def test_custom_options(self):
        """Test custom transcription options"""
        options = TranscriptionOptions(
            model="whisper",
            language=Language.SPANISH,
            diarize=True,
            alternatives=3,
            keywords=["hello", "world"]
        )
        
        assert options.model == "whisper"
        assert options.language == Language.SPANISH
        assert options.diarize is True
        assert options.alternatives == 3
        assert options.keywords == ["hello", "world"]
        
    def test_options_to_dict(self):
        """Test converting options to dictionary"""
        options = TranscriptionOptions(
            model="nova-2",
            language=Language.ENGLISH,
            diarize=True,
            keywords=["test", "audio"]
        )
        
        params = options.to_dict()
        
        assert params["model"] == "nova-2"
        assert params["language"] == "en"
        assert params["diarize"] is True
        assert params["keywords"] == ["test", "audio"]
        assert "webhook" not in params  # Should exclude None values
        
    def test_alternatives_validation(self):
        """Test alternatives parameter validation"""
        options = TranscriptionOptions(alternatives=15)  # Above max
        params = options.to_dict()
        
        assert params["alternatives"] == 10  # Should be clamped to max
        
        options = TranscriptionOptions(alternatives=0)  # Below min
        params = options.to_dict()
        
        assert params["alternatives"] == 1  # Should be clamped to min


class TestTranscriptionResult:
    """Test TranscriptionResult model"""
    
    def test_valid_result(self):
        """Test creating valid transcription result"""
        result = TranscriptionResult(
            transcript="Hello world",
            confidence=0.95,
            words=[{"word": "Hello", "confidence": 0.98}],
            language="en"
        )
        
        assert result.transcript == "Hello world"
        assert result.confidence == 0.95
        assert len(result.words) == 1
        assert result.language == "en"
        
    def test_confidence_validation(self):
        """Test confidence score validation"""
        # Valid confidence
        result = TranscriptionResult(transcript="test", confidence=0.5)
        assert result.confidence == 0.5
        
        # Invalid confidence (too high)
        with pytest.raises(ValueError, match="Confidence must be between 0 and 1"):
            TranscriptionResult(transcript="test", confidence=1.5)
            
        # Invalid confidence (negative)
        with pytest.raises(ValueError, match="Confidence must be between 0 and 1"):
            TranscriptionResult(transcript="test", confidence=-0.1)


class TestStreamingResult:
    """Test StreamingResult model"""
    
    def test_streaming_result(self):
        """Test streaming result creation"""
        result = StreamingResult(
            transcript="Partial transcript",
            is_final=False,
            confidence=0.8,
            start_time=0.0,
            end_time=2.5
        )
        
        assert result.transcript == "Partial transcript"
        assert result.is_final is False
        assert result.confidence == 0.8
        assert result.start_time == 0.0
        assert result.end_time == 2.5


class TestAudioProcessor:
    """Test audio file processing and validation"""
    
    def test_supported_formats(self):
        """Test supported audio formats"""
        expected_formats = {"mp3", "wav", "flac", "m4a", "ogg", "webm", "mp4"}
        assert AudioProcessor.SUPPORTED_FORMATS == expected_formats
        
    def test_validate_nonexistent_file(self):
        """Test validation of non-existent file"""
        with pytest.raises(AudioValidationError, match="Audio file not found"):
            AudioProcessor.validate_audio_file("nonexistent.wav")
            
    def test_validate_directory(self):
        """Test validation of directory path"""
        with tempfile.TemporaryDirectory() as temp_dir:
            with pytest.raises(AudioValidationError, match="Path is not a file"):
                AudioProcessor.validate_audio_file(temp_dir)
                
    def test_validate_unsupported_format(self):
        """Test validation of unsupported format"""
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as temp_file:
            temp_file.write(b"Not audio data")
            temp_file.flush()
            
            try:
                with pytest.raises(AudioValidationError, match="Unsupported format"):
                    AudioProcessor.validate_audio_file(temp_file.name)
            finally:
                os.unlink(temp_file.name)
                
    def test_validate_large_file(self):
        """Test validation of oversized file"""
        # Mock file size to exceed limit
        with patch('pathlib.Path.stat') as mock_stat:
            mock_stat.return_value.st_size = AudioProcessor.MAX_FILE_SIZE + 1
            
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                try:
                    with pytest.raises(AudioValidationError, match="File too large"):
                        AudioProcessor.validate_audio_file(temp_file.name)
                finally:
                    os.unlink(temp_file.name)
                    
    def test_create_valid_wav_file(self):
        """Test creating and validating a valid WAV file"""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            # Create a minimal valid WAV file
            with wave.open(temp_file.name, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(b'\x00\x00' * 1000)  # 1000 frames of silence
                
            try:
                # Should not raise exception
                assert AudioProcessor.validate_audio_file(temp_file.name) is True
            finally:
                os.unlink(temp_file.name)
                
    def test_get_audio_info(self):
        """Test getting audio file information"""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            # Create a minimal valid WAV file
            with wave.open(temp_file.name, 'wb') as wav_file:
                wav_file.setnchannels(2)
                wav_file.setsampwidth(2)
                wav_file.setframerate(44100)
                wav_file.writeframes(b'\x00\x00' * 2000)  # 2000 frames
                
            try:
                info = AudioProcessor.get_audio_info(temp_file.name)
                
                assert info["format"] == "wav"
                assert info["channels"] == 2
                assert info["framerate"] == 44100
                assert info["frames"] == 2000
                assert "duration" in info
                assert "size" in info
                assert "mime_type" in info
            finally:
                os.unlink(temp_file.name)


class TestMockDeepgramClient:
    """Test mock Deepgram client"""
    
    @pytest.mark.asyncio
    async def test_mock_client_transcribe_file(self):
        """Test mock client file transcription"""
        client = MockDeepgramClient()
        options = {"model": "nova-2", "language": "en"}
        
        response = await client.transcribe_file("test.wav", options)
        
        assert "metadata" in response
        assert "results" in response
        assert client.call_count == 1
        
        # Check response structure
        results = response["results"]["channels"][0]["alternatives"][0]
        assert "transcript" in results
        assert "confidence" in results
        assert "words" in results
        
    @pytest.mark.asyncio
    async def test_mock_client_stream_transcribe(self):
        """Test mock client streaming transcription"""
        client = MockDeepgramClient()
        options = {"model": "nova-2"}
        
        chunks = []
        async for chunk in client.stream_transcribe(b"audio_data", options):
            chunks.append(chunk)
            
        assert len(chunks) == 3  # Mock returns 3 chunks
        assert chunks[-1]["is_final"] is True
        assert client.call_count == 1
        
    @pytest.mark.asyncio
    async def test_mock_client_with_diarization(self):
        """Test mock client with speaker diarization"""
        client = MockDeepgramClient()
        options = {"diarize": True}
        
        response = await client.transcribe_file("test.wav", options)
        
        # Should include speaker information
        alternatives = response["results"]["channels"][0]["alternatives"][0]
        assert "speakers" in alternatives
        assert len(alternatives["speakers"]) == 2


class TestDeepgramTranscription:
    """Test main DeepgramTranscription class"""
    
    @pytest.mark.asyncio
    async def test_initialization(self):
        """Test transcription client initialization"""
        # Mock client
        transcriber = DeepgramTranscription(api_key="test_key", mock=True)
        assert transcriber.api_key == "test_key"
        assert transcriber.mock is True
        assert isinstance(transcriber.client, MockDeepgramClient)
        
        # Real client
        transcriber = DeepgramTranscription(api_key="test_key", mock=False)
        assert transcriber.client is None
        
    @pytest.mark.asyncio
    async def test_context_manager(self):
        """Test async context manager"""
        async with DeepgramTranscription(api_key="test_key", mock=True) as transcriber:
            assert transcriber is not None
            
    @pytest.mark.asyncio
    async def test_transcribe_file_with_mock(self):
        """Test file transcription with mock client"""
        # Create a temporary valid WAV file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            with wave.open(temp_file.name, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(b'\x00\x00' * 1000)
                
        try:
            async with DeepgramTranscription(api_key="test_key", mock=True) as transcriber:
                options = TranscriptionOptions(diarize=True)
                result = await transcriber.transcribe_file(temp_file.name, options)
                
                assert isinstance(result, TranscriptionResult)
                assert result.transcript != ""
                assert result.confidence is not None
                assert result.processing_time is not None
                assert result.processing_time > 0
        finally:
            os.unlink(temp_file.name)
            
    @pytest.mark.asyncio
    async def test_transcribe_invalid_file(self):
        """Test transcription with invalid file"""
        async with DeepgramTranscription(api_key="test_key", mock=True) as transcriber:
            with pytest.raises(TranscriptionError):
                await transcriber.transcribe_file("nonexistent.wav")
                
    @pytest.mark.asyncio
    async def test_stream_transcribe_with_mock(self):
        """Test streaming transcription with mock client"""
        # Create a temporary valid WAV file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            with wave.open(temp_file.name, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(b'\x00\x00' * 1000)
                
        try:
            async with DeepgramTranscription(api_key="test_key", mock=True) as transcriber:
                results = []
                async for result in transcriber.stream_transcribe(temp_file.name):
                    results.append(result)
                    
                assert len(results) > 0
                assert all(isinstance(r, StreamingResult) for r in results)
                assert results[-1].is_final is True
        finally:
            os.unlink(temp_file.name)
            
    @pytest.mark.asyncio
    async def test_batch_process(self):
        """Test batch processing multiple files"""
        # Create multiple temporary WAV files
        temp_files = []
        for i in range(3):
            temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            with wave.open(temp_file.name, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(b'\x00\x00' * 1000)
            temp_files.append(temp_file.name)
            
        try:
            async with DeepgramTranscription(api_key="test_key", mock=True) as transcriber:
                results = await transcriber.batch_process(temp_files, max_concurrent=2)
                
                assert len(results) == 3
                assert all(isinstance(r, TranscriptionResult) for r in results)
                assert all(r.transcript != "" for r in results)
        finally:
            for temp_file in temp_files:
                os.unlink(temp_file)
                
    @pytest.mark.asyncio
    async def test_batch_process_with_error(self):
        """Test batch processing with one invalid file"""
        # Create one valid file and one invalid path
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            with wave.open(temp_file.name, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(b'\x00\x00' * 1000)
                
        file_paths = [temp_file.name, "nonexistent.wav"]
        
        try:
            async with DeepgramTranscription(api_key="test_key", mock=True) as transcriber:
                results = await transcriber.batch_process(file_paths)
                
                assert len(results) == 2
                assert "ERROR:" in results[1].transcript  # Second file should have error
        finally:
            os.unlink(temp_file.name)
            
    @pytest.mark.asyncio
    async def test_detect_language(self):
        """Test language detection"""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            with wave.open(temp_file.name, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(b'\x00\x00' * 1000)
                
        try:
            async with DeepgramTranscription(api_key="test_key", mock=True) as transcriber:
                language_info = await transcriber.detect_language(temp_file.name)
                
                assert "detected_language" in language_info
                assert "confidence" in language_info
                assert "alternatives" in language_info
        finally:
            os.unlink(temp_file.name)
            
    @pytest.mark.asyncio
    async def test_transcribe_with_diarization(self):
        """Test transcription with speaker diarization"""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            with wave.open(temp_file.name, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(b'\x00\x00' * 1000)
                
        try:
            async with DeepgramTranscription(api_key="test_key", mock=True) as transcriber:
                result = await transcriber.transcribe_with_diarization(temp_file.name)
                
                assert isinstance(result, TranscriptionResult)
                # Mock client should return speaker information
                assert len(result.speakers) > 0
        finally:
            os.unlink(temp_file.name)


class TestWebhookHandler:
    """Test webhook handling functionality"""
    
    @pytest.mark.asyncio
    async def test_webhook_handler_creation(self):
        """Test webhook handler creation"""
        handler = WebhookHandler(
            callback_url="https://example.com/webhook",
            verification_token="secret_token"
        )
        
        assert handler.callback_url == "https://example.com/webhook"
        assert handler.verification_token == "secret_token"
        assert len(handler.handlers) == 0
        
    @pytest.mark.asyncio
    async def test_register_handler(self):
        """Test registering event handlers"""
        handler = WebhookHandler("https://example.com/webhook")
        
        async def mock_handler(payload):
            pass
            
        handler.register_handler("transcription.complete", mock_handler)
        
        assert "transcription.complete" in handler.handlers
        assert handler.handlers["transcription.complete"] == mock_handler
        
    @pytest.mark.asyncio
    async def test_process_webhook_valid(self):
        """Test processing valid webhook"""
        handler = WebhookHandler("https://example.com/webhook")
        
        called_with = None
        
        async def mock_handler(payload):
            nonlocal called_with
            called_with = payload
            
        handler.register_handler("test.event", mock_handler)
        
        payload = {"type": "test.event", "data": "test"}
        headers = {}
        
        await handler.process_webhook(payload, headers)
        
        assert called_with == payload
        
    @pytest.mark.asyncio
    async def test_process_webhook_invalid_signature(self):
        """Test processing webhook with invalid signature"""
        handler = WebhookHandler(
            "https://example.com/webhook",
            verification_token="correct_token"
        )
        
        payload = {"type": "test.event"}
        headers = {"X-DG-Signature": "wrong_token"}
        
        with pytest.raises(ValueError, match="Invalid webhook signature"):
            await handler.process_webhook(payload, headers)
            
    @pytest.mark.asyncio
    async def test_process_webhook_unknown_event(self):
        """Test processing webhook with unknown event type"""
        handler = WebhookHandler("https://example.com/webhook")
        
        payload = {"type": "unknown.event"}
        headers = {}
        
        # Should not raise exception, just log warning
        await handler.process_webhook(payload, headers)


class TestUtilityFunctions:
    """Test utility functions"""
    
    def test_create_custom_vocabulary(self):
        """Test custom vocabulary creation"""
        words = ["Deepgram", "transcription", "API"]
        vocab = create_custom_vocabulary(words)
        
        assert vocab["keywords"] == words
        assert vocab["intensifiers"] == 1.5
        
    def test_format_transcript_with_speakers(self):
        """Test formatting transcript with speaker labels"""
        result = TranscriptionResult(
            transcript="Hello world how are you",
            words=[
                {"word": "Hello", "speaker": 0},
                {"word": "world", "speaker": 0},
                {"word": "how", "speaker": 1},
                {"word": "are", "speaker": 1},
                {"word": "you", "speaker": 1}
            ],
            speakers=[
                {"speaker": 0, "start": 0.0, "end": 2.0},
                {"speaker": 1, "start": 2.0, "end": 5.0}
            ]
        )
        
        formatted = format_transcript_with_speakers(result)
        lines = formatted.split('\n')
        
        assert len(lines) == 2
        assert "Speaker 0: Hello world" in lines[0]
        assert "Speaker 1: how are you" in lines[1]
        
    def test_format_transcript_no_speakers(self):
        """Test formatting transcript without speakers"""
        result = TranscriptionResult(
            transcript="Hello world",
            speakers=[]
        )
        
        formatted = format_transcript_with_speakers(result)
        assert formatted == "Hello world"
        
    def test_calculate_word_accuracy(self):
        """Test word accuracy calculation"""
        reference = "hello world how are you"
        hypothesis = "hello world how are you"
        
        accuracy = calculate_word_accuracy(reference, hypothesis)
        assert accuracy == 1.0
        
        hypothesis = "hello world"
        accuracy = calculate_word_accuracy(reference, hypothesis)
        assert accuracy == 0.4  # 2 correct out of 5 words
        
        hypothesis = "goodbye world how are you"
        accuracy = calculate_word_accuracy(reference, hypothesis)
        assert accuracy == 0.8  # 4 correct out of 5 words
        
    def test_calculate_word_accuracy_empty(self):
        """Test word accuracy with empty strings"""
        assert calculate_word_accuracy("", "") == 1.0
        assert calculate_word_accuracy("hello", "") == 0.0
        assert calculate_word_accuracy("", "hello") == 0.0


class TestIntegration:
    """Integration tests"""
    
    @pytest.mark.asyncio
    async def test_full_workflow_mock(self):
        """Test complete workflow with mock client"""
        # Create test audio file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            with wave.open(temp_file.name, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(b'\x00\x00' * 1600)  # 0.1 seconds of audio
                
        try:
            async with DeepgramTranscription(api_key="test_key", mock=True) as transcriber:
                # Test file info
                info = AudioProcessor.get_audio_info(temp_file.name)
                assert info["format"] == "wav"
                assert info["duration"] == 0.1
                
                # Test transcription
                options = TranscriptionOptions(
                    language=Language.ENGLISH,
                    diarize=True,
                    confidence=True,
                    alternatives=2
                )
                
                result = await transcriber.transcribe_file(temp_file.name, options)
                
                assert result.transcript != ""
                assert result.confidence > 0
                assert len(result.words) > 0
                assert result.processing_time > 0
                
                # Test language detection
                lang_info = await transcriber.detect_language(temp_file.name)
                assert "detected_language" in lang_info
                
                # Test streaming
                stream_results = []
                async for chunk in transcriber.stream_transcribe(temp_file.name, options):
                    stream_results.append(chunk)
                    
                assert len(stream_results) > 0
                assert stream_results[-1].is_final is True
                
        finally:
            os.unlink(temp_file.name)


# Performance and stress tests
class TestPerformance:
    """Performance and stress tests"""
    
    @pytest.mark.asyncio
    async def test_concurrent_transcriptions(self):
        """Test multiple concurrent transcriptions"""
        # Create multiple test files
        temp_files = []
        for i in range(5):
            temp_file = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            with wave.open(temp_file.name, 'wb') as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(b'\x00\x00' * 1000)
            temp_files.append(temp_file.name)
            
        try:
            async with DeepgramTranscription(api_key="test_key", mock=True) as transcriber:
                # Test concurrent processing
                results = await transcriber.batch_process(temp_files, max_concurrent=3)
                
                assert len(results) == 5
                assert all(isinstance(r, TranscriptionResult) for r in results)
                
        finally:
            for temp_file in temp_files:
                os.unlink(temp_file)


if __name__ == "__main__":
    # Run specific test categories
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "quick":
        # Quick test suite (excluding slow integration tests)
        pytest.main([
            "test_deepgram_audio.py::TestTranscriptionOptions",
            "test_deepgram_audio.py::TestTranscriptionResult",
            "test_deepgram_audio.py::TestStreamingResult",
            "test_deepgram_audio.py::TestAudioProcessor",
            "test_deepgram_audio.py::TestMockDeepgramClient",
            "test_deepgram_audio.py::TestUtilityFunctions",
            "-v"
        ])
    else:
        # Full test suite
        pytest.main(["-v", "test_deepgram_audio.py"])