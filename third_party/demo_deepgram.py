#!/usr/bin/env python3
"""
Deepgram Audio Transcription Demo

This script demonstrates the key features of the Deepgram audio transcription integration.
Run with mock client (no API key required) to see functionality.

Usage:
    python demo_deepgram.py [--real-api] [--api-key YOUR_API_KEY]

Examples:
    # Run with mock client (recommended for testing)
    python demo_deepgram.py
    
    # Run with real Deepgram API
    python demo_deepgram.py --real-api --api-key your_deepgram_api_key
"""

import argparse
import asyncio
import os
import tempfile
import time
import wave
from pathlib import Path

from deepgram_audio import (
    AudioProcessor,
    DeepgramTranscription,
    Language,
    TranscriptionOptions,
    WebhookHandler,
    calculate_word_accuracy,
    create_custom_vocabulary,
    format_transcript_with_speakers,
)


def create_sample_audio_file(filename: str, duration: float = 2.0) -> str:
    """Create a sample WAV file for demonstration"""
    sample_rate = 16000
    frames = int(sample_rate * duration)
    
    with wave.open(filename, 'wb') as wav_file:
        wav_file.setnchannels(1)  # Mono
        wav_file.setsampwidth(2)  # 16-bit
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b'\x00\x00' * frames)  # Silence
    
    return filename


async def demo_basic_transcription(transcriber: DeepgramTranscription, audio_file: str):
    """Demonstrate basic audio transcription"""
    print("\n" + "="*50)
    print("🎵 BASIC TRANSCRIPTION DEMO")
    print("="*50)
    
    try:
        # Basic transcription with default options
        result = await transcriber.transcribe_file(audio_file)
        
        print(f"✅ Audio file: {Path(audio_file).name}")
        print(f"📝 Transcript: {result.transcript}")
        print(f"🎯 Confidence: {result.confidence:.2f}")
        print(f"⏱️  Processing time: {result.processing_time:.2f}s")
        print(f"🌐 Detected language: {result.language or 'Unknown'}")
        
        if result.words:
            print(f"📊 Word count: {len(result.words)}")
            print("🔤 First few words with timing:")
            for word_info in result.words[:5]:
                word = word_info.get('word', '')
                start = word_info.get('start', 0)
                end = word_info.get('end', 0)
                conf = word_info.get('confidence', 0)
                print(f"   '{word}' ({start:.2f}s-{end:.2f}s, conf: {conf:.2f})")
        
    except Exception as e:
        print(f"❌ Error in basic transcription: {e}")


async def demo_advanced_options(transcriber: DeepgramTranscription, audio_file: str):
    """Demonstrate advanced transcription options"""
    print("\n" + "="*50)
    print("🚀 ADVANCED OPTIONS DEMO")
    print("="*50)
    
    try:
        # Configure advanced options
        options = TranscriptionOptions(
            model="nova-2",
            language=Language.ENGLISH,
            punctuate=True,
            diarize=True,
            confidence=True,
            alternatives=3,
            keywords=["demo", "test", "audio", "transcription"],
            smart_format=True,
            numerals=True,
            ner=False  # Named Entity Recognition
        )
        
        print("🔧 Configuration:")
        print(f"   Model: {options.model}")
        print(f"   Language: {options.language.value}")
        print(f"   Diarization: {options.diarize}")
        print(f"   Alternatives: {options.alternatives}")
        print(f"   Keywords: {options.keywords}")
        
        result = await transcriber.transcribe_file(audio_file, options)
        
        print(f"\n📝 Main transcript: {result.transcript}")
        print(f"🎯 Confidence: {result.confidence:.2f}")
        
        # Show alternatives if available
        if result.alternatives:
            print(f"\n🔄 Alternative transcripts:")
            for i, alt in enumerate(result.alternatives):
                print(f"   {i+1}. {alt.get('transcript', '')} (conf: {alt.get('confidence', 0):.2f})")
        
        # Show speaker information if available
        if result.speakers:
            print(f"\n🎤 Speaker information:")
            for speaker in result.speakers:
                speaker_id = speaker.get('speaker', 'Unknown')
                start = speaker.get('start', 0)
                end = speaker.get('end', 0)
                print(f"   Speaker {speaker_id}: {start:.2f}s - {end:.2f}s")
            
            # Format with speakers
            formatted = format_transcript_with_speakers(result)
            print(f"\n🗣️  Formatted with speakers:\n{formatted}")
        
    except Exception as e:
        print(f"❌ Error in advanced options demo: {e}")


async def demo_streaming_transcription(transcriber: DeepgramTranscription, audio_file: str):
    """Demonstrate streaming transcription"""
    print("\n" + "="*50)
    print("🌊 STREAMING TRANSCRIPTION DEMO")
    print("="*50)
    
    try:
        print("📡 Starting streaming transcription...")
        
        chunk_count = 0
        final_chunks = 0
        
        async for chunk in transcriber.stream_transcribe(audio_file):
            chunk_count += 1
            status = "FINAL" if chunk.is_final else "PARTIAL"
            confidence_info = f" (conf: {chunk.confidence:.2f})" if chunk.confidence else ""
            
            print(f"   [{chunk_count:2d}] {status}: {chunk.transcript}{confidence_info}")
            
            if chunk.is_final:
                final_chunks += 1
            
            # Simulate real-time delay
            await asyncio.sleep(0.1)
        
        print(f"\n📊 Streaming stats:")
        print(f"   Total chunks: {chunk_count}")
        print(f"   Final chunks: {final_chunks}")
        print(f"   Partial chunks: {chunk_count - final_chunks}")
        
    except Exception as e:
        print(f"❌ Error in streaming demo: {e}")


async def demo_batch_processing(transcriber: DeepgramTranscription):
    """Demonstrate batch processing of multiple files"""
    print("\n" + "="*50)
    print("📦 BATCH PROCESSING DEMO")
    print("="*50)
    
    # Create multiple temporary audio files
    temp_files = []
    try:
        for i in range(3):
            temp_file = tempfile.NamedTemporaryFile(suffix=f"_sample{i+1}.wav", delete=False)
            create_sample_audio_file(temp_file.name, duration=1.0 + i * 0.5)
            temp_files.append(temp_file.name)
        
        print(f"📁 Created {len(temp_files)} sample audio files")
        for i, file_path in enumerate(temp_files):
            print(f"   {i+1}. {Path(file_path).name}")
        
        # Process batch with limited concurrency
        print(f"\n🔄 Processing batch (max concurrent: 2)...")
        start_time = time.time()
        
        results = await transcriber.batch_process(temp_files, max_concurrent=2)
        
        batch_time = time.time() - start_time
        
        print(f"\n📊 Batch processing results:")
        print(f"   Total time: {batch_time:.2f}s")
        print(f"   Files processed: {len(results)}")
        
        for i, result in enumerate(results):
            filename = Path(temp_files[i]).name
            if result.transcript.startswith("ERROR:"):
                print(f"   ❌ {filename}: {result.transcript}")
            else:
                print(f"   ✅ {filename}: {result.transcript[:50]}..." if len(result.transcript) > 50 else f"   ✅ {filename}: {result.transcript}")
                print(f"      Confidence: {result.confidence:.2f}, Time: {result.processing_time:.2f}s")
        
    except Exception as e:
        print(f"❌ Error in batch processing demo: {e}")
    finally:
        # Clean up temporary files
        for temp_file in temp_files:
            try:
                os.unlink(temp_file)
            except OSError:
                pass


async def demo_language_detection(transcriber: DeepgramTranscription, audio_file: str):
    """Demonstrate language detection"""
    print("\n" + "="*50)
    print("🌍 LANGUAGE DETECTION DEMO")
    print("="*50)
    
    try:
        print("🔍 Detecting language...")
        
        lang_info = await transcriber.detect_language(audio_file)
        
        print(f"🎯 Detected language: {lang_info.get('detected_language', 'Unknown')}")
        print(f"🎯 Confidence: {lang_info.get('confidence', 0):.2f}")
        
        alternatives = lang_info.get('alternatives', [])
        if alternatives:
            print(f"🔄 Alternative interpretations:")
            for i, alt in enumerate(alternatives[:3]):  # Show top 3
                print(f"   {i+1}. {alt.get('transcript', '')}")
        
    except Exception as e:
        print(f"❌ Error in language detection demo: {e}")


def demo_audio_validation():
    """Demonstrate audio file validation"""
    print("\n" + "="*50)
    print("🔍 AUDIO VALIDATION DEMO")
    print("="*50)
    
    # Create a sample audio file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
        temp_filename = temp_file.name
    
    try:
        create_sample_audio_file(temp_filename, 2.0)
        
        print("✅ Validating sample audio file...")
        
        # Validate the file
        is_valid = AudioProcessor.validate_audio_file(temp_filename)
        print(f"   Validation result: {'Valid' if is_valid else 'Invalid'}")
        
        # Get detailed info
        info = AudioProcessor.get_audio_info(temp_filename)
        
        print(f"📋 Audio file information:")
        print(f"   Format: {info.get('format', 'Unknown')}")
        print(f"   Size: {info.get('size', 0)} bytes")
        print(f"   Duration: {info.get('duration', 0):.2f} seconds")
        print(f"   Sample rate: {info.get('framerate', 0)} Hz")
        print(f"   Channels: {info.get('channels', 0)}")
        print(f"   MIME type: {info.get('mime_type', 'Unknown')}")
        
        # Test validation errors
        print(f"\n🚫 Testing validation errors:")
        
        # Test non-existent file
        try:
            AudioProcessor.validate_audio_file("nonexistent_file.wav")
        except Exception as e:
            print(f"   Non-existent file: ✅ Caught expected error - {type(e).__name__}")
        
        # Test directory validation
        try:
            AudioProcessor.validate_audio_file(".")
        except Exception as e:
            print(f"   Directory path: ✅ Caught expected error - {type(e).__name__}")
        
    except Exception as e:
        print(f"❌ Error in audio validation demo: {e}")
    finally:
        try:
            os.unlink(temp_filename)
        except OSError:
            pass


def demo_utility_functions():
    """Demonstrate utility functions"""
    print("\n" + "="*50)
    print("🛠️  UTILITY FUNCTIONS DEMO")
    print("="*50)
    
    # Custom vocabulary
    print("📚 Custom vocabulary:")
    custom_words = ["Deepgram", "transcription", "AI", "Claude", "Anthropic"]
    vocab = create_custom_vocabulary(custom_words)
    print(f"   Keywords: {vocab['keywords']}")
    print(f"   Intensifier: {vocab['intensifiers']}")
    
    # Word accuracy calculation
    print(f"\n🎯 Word accuracy calculation:")
    reference = "Hello world how are you today"
    hypothesis = "Hello world how are you"
    accuracy = calculate_word_accuracy(reference, hypothesis)
    print(f"   Reference: '{reference}'")
    print(f"   Hypothesis: '{hypothesis}'")
    print(f"   Accuracy: {accuracy:.2f} ({accuracy*100:.1f}%)")
    
    # Perfect match
    accuracy_perfect = calculate_word_accuracy(reference, reference)
    print(f"   Perfect match accuracy: {accuracy_perfect:.2f}")


async def demo_webhook_handler():
    """Demonstrate webhook handling"""
    print("\n" + "="*50)
    print("🪝 WEBHOOK HANDLER DEMO")
    print("="*50)
    
    # Create webhook handler
    webhook_handler = WebhookHandler(
        callback_url="https://example.com/webhook",
        verification_token="demo_token_123"
    )
    
    print(f"🌐 Webhook URL: {webhook_handler.callback_url}")
    print(f"🔐 Verification token: {webhook_handler.verification_token}")
    
    # Register event handlers
    events_received = []
    
    async def handle_completion(payload):
        events_received.append(("completion", payload))
        print(f"   ✅ Transcription completed: {payload.get('transcript', 'N/A')}")
    
    async def handle_error(payload):
        events_received.append(("error", payload))
        print(f"   ❌ Transcription error: {payload.get('error', 'Unknown error')}")
    
    webhook_handler.register_handler("transcription.complete", handle_completion)
    webhook_handler.register_handler("transcription.error", handle_error)
    
    print(f"📝 Registered {len(webhook_handler.handlers)} event handlers")
    
    # Simulate webhook events
    print(f"\n🧪 Simulating webhook events:")
    
    # Valid completion event
    completion_payload = {
        "type": "transcription.complete",
        "transcript": "This is a test transcription",
        "confidence": 0.95,
        "duration": 5.2
    }
    
    await webhook_handler.process_webhook(completion_payload, {})
    
    # Error event
    error_payload = {
        "type": "transcription.error",
        "error": "Audio file format not supported",
        "file_id": "test_file_123"
    }
    
    await webhook_handler.process_webhook(error_payload, {})
    
    # Unknown event (should be handled gracefully)
    unknown_payload = {
        "type": "unknown.event",
        "data": "This event type is not handled"
    }
    
    await webhook_handler.process_webhook(unknown_payload, {})
    
    print(f"\n📊 Event processing summary:")
    print(f"   Events received: {len(events_received)}")
    for event_type, payload in events_received:
        print(f"   - {event_type}: {payload.get('type', 'Unknown')}")
    
    # Test signature validation
    print(f"\n🔐 Testing signature validation:")
    try:
        await webhook_handler.process_webhook(
            {"type": "test.event"},
            {"X-DG-Signature": "wrong_token"}
        )
    except ValueError as e:
        print(f"   ✅ Invalid signature rejected: {e}")


async def main():
    """Main demo function"""
    parser = argparse.ArgumentParser(description="Deepgram Audio Transcription Demo")
    parser.add_argument("--real-api", action="store_true", 
                       help="Use real Deepgram API instead of mock client")
    parser.add_argument("--api-key", type=str,
                       help="Deepgram API key (required for real API)")
    
    args = parser.parse_args()
    
    # Configuration
    use_real_api = args.real_api
    api_key = args.api_key or os.getenv("DEEPGRAM_API_KEY", "demo_key")
    
    if use_real_api and not args.api_key and not os.getenv("DEEPGRAM_API_KEY"):
        print("❌ Error: API key required for real API usage")
        print("   Use --api-key YOUR_KEY or set DEEPGRAM_API_KEY environment variable")
        return
    
    print("🎙️  DEEPGRAM AUDIO TRANSCRIPTION DEMO")
    print("=" * 60)
    print(f"Mode: {'Real API' if use_real_api else 'Mock Client'}")
    print(f"API Key: {'***' + api_key[-4:] if use_real_api and len(api_key) > 4 else 'Mock'}")
    
    # Create sample audio file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
        sample_audio = temp_file.name
    
    try:
        create_sample_audio_file(sample_audio, 3.0)
        print(f"📁 Sample audio file: {Path(sample_audio).name}")
        
        # Initialize transcriber
        async with DeepgramTranscription(api_key=api_key, mock=not use_real_api) as transcriber:
            
            # Run demos
            await demo_basic_transcription(transcriber, sample_audio)
            await demo_advanced_options(transcriber, sample_audio)
            await demo_streaming_transcription(transcriber, sample_audio)
            await demo_language_detection(transcriber, sample_audio)
            await demo_batch_processing(transcriber)
            
        # Demos that don't require transcriber
        demo_audio_validation()
        demo_utility_functions()
        await demo_webhook_handler()
        
        print("\n" + "="*60)
        print("✅ DEMO COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("\n💡 Next steps:")
        print("   1. Try with your own audio files")
        print("   2. Experiment with different TranscriptionOptions")
        print("   3. Test with real Deepgram API using --real-api")
        print("   4. Integrate webhook handling in your application")
        print("   5. Run the test suite: python -m pytest test_deepgram_audio.py -v")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Clean up
        try:
            os.unlink(sample_audio)
        except OSError:
            pass


if __name__ == "__main__":
    asyncio.run(main())