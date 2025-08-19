#!/usr/bin/env python3
"""
Simple test runner for Deepgram Audio Transcription (No External Dependencies)

This script runs basic tests without requiring pytest or other external packages.
It tests the core functionality using only Python standard library.

Usage:
    python3 simple_tests.py
"""

import asyncio
import os
import tempfile
import wave
from pathlib import Path

from deepgram_audio import (
    AudioFormat,
    AudioProcessor,
    AudioValidationError,
    DeepgramTranscription,
    Language,
    MockDeepgramClient,
    TranscriptionError,
    TranscriptionOptions,
    TranscriptionResult,
    calculate_word_accuracy,
    create_custom_vocabulary,
    format_transcript_with_speakers,
)


class SimpleTestRunner:
    """Simple test runner without external dependencies"""
    
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.total = 0
    
    def assert_equal(self, actual, expected, message=""):
        """Assert two values are equal"""
        self.total += 1
        if actual == expected:
            self.passed += 1
            print(f"  ✅ PASS: {message or f'{actual} == {expected}'}")
        else:
            self.failed += 1
            print(f"  ❌ FAIL: {message or f'{actual} != {expected}'}")
    
    def assert_true(self, condition, message=""):
        """Assert condition is true"""
        self.total += 1
        if condition:
            self.passed += 1
            print(f"  ✅ PASS: {message or 'condition is True'}")
        else:
            self.failed += 1
            print(f"  ❌ FAIL: {message or 'condition is False'}")
    
    def assert_false(self, condition, message=""):
        """Assert condition is false"""
        self.total += 1
        if not condition:
            self.passed += 1
            print(f"  ✅ PASS: {message or 'condition is False'}")
        else:
            self.failed += 1
            print(f"  ❌ FAIL: {message or 'condition is True'}")
    
    def assert_in(self, item, container, message=""):
        """Assert item is in container"""
        self.total += 1
        if item in container:
            self.passed += 1
            print(f"  ✅ PASS: {message or f'{item} in {container}'}")
        else:
            self.failed += 1
            print(f"  ❌ FAIL: {message or f'{item} not in {container}'}")
    
    def assert_isinstance(self, obj, cls, message=""):
        """Assert object is instance of class"""
        self.total += 1
        if isinstance(obj, cls):
            self.passed += 1
            print(f"  ✅ PASS: {message or f'{obj} is instance of {cls.__name__}'}")
        else:
            self.failed += 1
            print(f"  ❌ FAIL: {message or f'{obj} is not instance of {cls.__name__}'}")
    
    def assert_raises(self, exception_class, func, *args, **kwargs):
        """Assert function raises expected exception"""
        self.total += 1
        try:
            func(*args, **kwargs)
            self.failed += 1
            print(f"  ❌ FAIL: Expected {exception_class.__name__} but no exception was raised")
        except exception_class:
            self.passed += 1
            print(f"  ✅ PASS: Correctly raised {exception_class.__name__}")
        except Exception as e:
            self.failed += 1
            print(f"  ❌ FAIL: Expected {exception_class.__name__} but got {type(e).__name__}: {e}")
    
    def print_summary(self):
        """Print test summary"""
        print(f"\n" + "="*50)
        print(f"TEST SUMMARY")
        print(f"="*50)
        print(f"Total tests: {self.total}")
        print(f"Passed: {self.passed} ✅")
        print(f"Failed: {self.failed} ❌")
        if self.failed == 0:
            print(f"🎉 ALL TESTS PASSED!")
        else:
            print(f"⚠️  {self.failed} TESTS FAILED")
        print(f"Success rate: {(self.passed/self.total)*100:.1f}%" if self.total > 0 else "No tests run")


def create_test_audio_file(filename: str, duration: float = 1.0) -> str:
    """Create a test WAV file"""
    sample_rate = 16000
    frames = int(sample_rate * duration)
    
    with wave.open(filename, 'wb') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b'\x00\x00' * frames)
    
    return filename


def test_transcription_options():
    """Test TranscriptionOptions functionality"""
    print("\n🔧 Testing TranscriptionOptions")
    print("-" * 30)
    
    runner = SimpleTestRunner()
    
    # Test default options
    options = TranscriptionOptions()
    runner.assert_equal(options.model, "nova-2", "Default model")
    runner.assert_equal(options.language, Language.AUTO, "Default language")
    runner.assert_true(options.punctuate, "Default punctuate")
    runner.assert_false(options.diarize, "Default diarize")
    runner.assert_equal(options.alternatives, 1, "Default alternatives")
    
    # Test custom options
    custom_options = TranscriptionOptions(
        model="whisper",
        language=Language.SPANISH,
        diarize=True,
        alternatives=3,
        keywords=["test", "audio"]
    )
    
    runner.assert_equal(custom_options.model, "whisper", "Custom model")
    runner.assert_equal(custom_options.language, Language.SPANISH, "Custom language")
    runner.assert_true(custom_options.diarize, "Custom diarize")
    runner.assert_equal(custom_options.alternatives, 3, "Custom alternatives")
    runner.assert_equal(custom_options.keywords, ["test", "audio"], "Custom keywords")
    
    # Test to_dict conversion
    params = custom_options.to_dict()
    runner.assert_equal(params["model"], "whisper", "Dict model")
    runner.assert_equal(params["language"], "es", "Dict language")
    runner.assert_true(params["diarize"], "Dict diarize")
    runner.assert_equal(params["keywords"], ["test", "audio"], "Dict keywords")
    
    return runner


def test_transcription_result():
    """Test TranscriptionResult functionality"""
    print("\n📝 Testing TranscriptionResult")
    print("-" * 30)
    
    runner = SimpleTestRunner()
    
    # Test valid result
    result = TranscriptionResult(
        transcript="Hello world",
        confidence=0.95,
        words=[{"word": "Hello", "confidence": 0.98}],
        language="en"
    )
    
    runner.assert_equal(result.transcript, "Hello world", "Result transcript")
    runner.assert_equal(result.confidence, 0.95, "Result confidence")
    runner.assert_equal(len(result.words), 1, "Result words count")
    runner.assert_equal(result.language, "en", "Result language")
    
    return runner


def test_audio_processor():
    """Test AudioProcessor functionality"""
    print("\n🎵 Testing AudioProcessor")
    print("-" * 30)
    
    runner = SimpleTestRunner()
    
    # Test supported formats
    expected_formats = {"mp3", "wav", "flac", "m4a", "ogg", "webm", "mp4"}
    runner.assert_equal(AudioProcessor.SUPPORTED_FORMATS, expected_formats, "Supported formats")
    
    # Test with valid WAV file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
        temp_filename = temp_file.name
    
    try:
        create_test_audio_file(temp_filename, 1.0)
        
        # Should validate successfully
        is_valid = AudioProcessor.validate_audio_file(temp_filename)
        runner.assert_true(is_valid, "Valid WAV file validation")
        
        # Test getting audio info
        info = AudioProcessor.get_audio_info(temp_filename)
        runner.assert_equal(info["format"], "wav", "Audio info format")
        runner.assert_equal(info["duration"], 1.0, "Audio info duration")
        runner.assert_equal(info["framerate"], 16000, "Audio info framerate")
        runner.assert_equal(info["channels"], 1, "Audio info channels")
        
    finally:
        os.unlink(temp_filename)
    
    # Test validation errors
    runner.assert_raises(AudioValidationError, AudioProcessor.validate_audio_file, "nonexistent.wav")
    
    return runner


async def test_mock_client():
    """Test MockDeepgramClient functionality"""
    print("\n🤖 Testing MockDeepgramClient")
    print("-" * 30)
    
    runner = SimpleTestRunner()
    
    client = MockDeepgramClient()
    runner.assert_equal(client.api_key, "mock_key", "Mock client API key")
    runner.assert_equal(client.call_count, 0, "Initial call count")
    
    # Test file transcription
    response = await client.transcribe_file("test.wav", {"model": "nova-2"})
    
    runner.assert_equal(client.call_count, 1, "Call count after transcription")
    runner.assert_in("metadata", response, "Response has metadata")
    runner.assert_in("results", response, "Response has results")
    
    # Test response structure
    results = response["results"]["channels"][0]["alternatives"][0]
    runner.assert_in("transcript", results, "Results have transcript")
    runner.assert_in("confidence", results, "Results have confidence")
    runner.assert_in("words", results, "Results have words")
    
    # Test streaming
    chunks = []
    async for chunk in client.stream_transcribe(b"test_data", {"model": "nova-2"}):
        chunks.append(chunk)
    
    runner.assert_equal(len(chunks), 3, "Streaming returns 3 chunks")
    runner.assert_true(chunks[-1]["is_final"], "Last chunk is final")
    runner.assert_equal(client.call_count, 2, "Call count after streaming")
    
    return runner


async def test_deepgram_transcription():
    """Test DeepgramTranscription functionality"""
    print("\n🎙️  Testing DeepgramTranscription")
    print("-" * 30)
    
    runner = SimpleTestRunner()
    
    # Test initialization
    transcriber = DeepgramTranscription(api_key="test_key", mock=True)
    runner.assert_equal(transcriber.api_key, "test_key", "API key")
    runner.assert_true(transcriber.mock, "Mock mode")
    runner.assert_isinstance(transcriber.client, MockDeepgramClient, "Mock client type")
    
    # Test file transcription with valid audio
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
        temp_filename = temp_file.name
    
    try:
        create_test_audio_file(temp_filename, 1.0)
        
        async with transcriber:
            result = await transcriber.transcribe_file(temp_filename)
            
            runner.assert_isinstance(result, TranscriptionResult, "Result type")
            runner.assert_true(len(result.transcript) > 0, "Transcript not empty")
            runner.assert_true(result.confidence is not None, "Confidence exists")
            runner.assert_true(result.processing_time > 0, "Processing time > 0")
            
            # Test streaming
            stream_count = 0
            async for chunk in transcriber.stream_transcribe(temp_filename):
                stream_count += 1
                runner.assert_true(len(chunk.transcript) > 0, f"Stream chunk {stream_count} has transcript")
                if stream_count >= 3:  # Limit for test
                    break
            
            runner.assert_true(stream_count > 0, "Streaming produced chunks")
            
            # Test language detection
            lang_info = await transcriber.detect_language(temp_filename)
            runner.assert_in("detected_language", lang_info, "Language detection has language")
            runner.assert_in("confidence", lang_info, "Language detection has confidence")
            
    finally:
        os.unlink(temp_filename)
    
    return runner


def test_utility_functions():
    """Test utility functions"""
    print("\n🛠️  Testing Utility Functions")
    print("-" * 30)
    
    runner = SimpleTestRunner()
    
    # Test custom vocabulary
    words = ["test", "audio", "transcription"]
    vocab = create_custom_vocabulary(words)
    runner.assert_equal(vocab["keywords"], words, "Custom vocabulary keywords")
    runner.assert_equal(vocab["intensifiers"], 1.5, "Custom vocabulary intensifiers")
    
    # Test word accuracy calculation
    reference = "hello world how are you"
    hypothesis = "hello world how are you"
    accuracy = calculate_word_accuracy(reference, hypothesis)
    runner.assert_equal(accuracy, 1.0, "Perfect accuracy")
    
    # Test partial accuracy
    hypothesis = "hello world"
    accuracy = calculate_word_accuracy(reference, hypothesis)
    runner.assert_equal(accuracy, 0.4, "Partial accuracy (2/5)")
    
    # Test with empty strings
    accuracy = calculate_word_accuracy("", "")
    runner.assert_equal(accuracy, 1.0, "Empty strings accuracy")
    
    # Test speaker formatting
    result = TranscriptionResult(
        transcript="Hello world",
        words=[
            {"word": "Hello", "speaker": 0},
            {"word": "world", "speaker": 1}
        ],
        speakers=[
            {"speaker": 0, "start": 0.0, "end": 1.0},
            {"speaker": 1, "start": 1.0, "end": 2.0}
        ]
    )
    
    formatted = format_transcript_with_speakers(result)
    runner.assert_in("Speaker 0:", formatted, "Formatted includes Speaker 0")
    runner.assert_in("Speaker 1:", formatted, "Formatted includes Speaker 1")
    
    return runner


async def run_all_tests():
    """Run all tests"""
    print("🧪 DEEPGRAM AUDIO TRANSCRIPTION - SIMPLE TESTS")
    print("=" * 50)
    print("Running tests without external dependencies...")
    
    all_runners = []
    
    # Run synchronous tests
    all_runners.append(test_transcription_options())
    all_runners.append(test_transcription_result())
    all_runners.append(test_audio_processor())
    all_runners.append(test_utility_functions())
    
    # Run asynchronous tests
    all_runners.append(await test_mock_client())
    all_runners.append(await test_deepgram_transcription())
    
    # Combine results
    total_passed = sum(runner.passed for runner in all_runners)
    total_failed = sum(runner.failed for runner in all_runners)
    total_tests = sum(runner.total for runner in all_runners)
    
    print(f"\n" + "="*50)
    print(f"OVERALL TEST SUMMARY")
    print(f"="*50)
    print(f"Total tests run: {total_tests}")
    print(f"Total passed: {total_passed} ✅")
    print(f"Total failed: {total_failed} ❌")
    
    if total_failed == 0:
        print(f"\n🎉 ALL {total_tests} TESTS PASSED!")
        print("✅ The Deepgram integration is working correctly!")
    else:
        print(f"\n⚠️  {total_failed} out of {total_tests} tests failed")
        
    success_rate = (total_passed / total_tests * 100) if total_tests > 0 else 0
    print(f"Success rate: {success_rate:.1f}%")
    
    if success_rate >= 90:
        print("\n🌟 Excellent! The implementation is highly reliable.")
    elif success_rate >= 80:
        print("\n👍 Good! Most functionality is working correctly.")
    else:
        print("\n🔧 Some issues detected. Review the failed tests.")
        
    print(f"\n💡 Next steps:")
    print("   1. If tests passed, the implementation is ready to use")
    print("   2. Install full dependencies for real API testing")
    print("   3. Run the full test suite with pytest when available")
    print("   4. Try the demo: python3 simple_demo.py")


if __name__ == "__main__":
    asyncio.run(run_all_tests())