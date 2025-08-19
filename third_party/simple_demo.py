#!/usr/bin/env python3
"""
Simple Deepgram Audio Transcription Demo (No External Dependencies)

This script demonstrates the key features using only Python standard library.
It uses the mock client to show functionality without requiring API keys or external packages.

Usage:
    python3 simple_demo.py
"""

import asyncio
import os
import tempfile
import wave
from pathlib import Path

from deepgram_audio import (
    AudioProcessor,
    DeepgramTranscription,
    Language,
    TranscriptionOptions,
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


async def demo_basic_functionality():
    """Demonstrate basic functionality with mock client"""
    print("🎙️  DEEPGRAM AUDIO TRANSCRIPTION - SIMPLE DEMO")
    print("=" * 50)
    print("Mode: Mock Client (no external dependencies)")
    
    # Create a sample audio file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
        sample_audio = temp_file.name
    
    try:
        create_sample_audio_file(sample_audio, 2.0)
        print(f"📁 Created sample audio: {Path(sample_audio).name}")
        
        # 1. Audio Validation Demo
        print(f"\n🔍 AUDIO VALIDATION")
        print("-" * 30)
        
        try:
            is_valid = AudioProcessor.validate_audio_file(sample_audio)
            print(f"✅ Audio file validation: {'Valid' if is_valid else 'Invalid'}")
            
            info = AudioProcessor.get_audio_info(sample_audio)
            print(f"📋 File info:")
            print(f"   Format: {info.get('format', 'Unknown')}")
            print(f"   Duration: {info.get('duration', 0):.2f}s")
            print(f"   Sample rate: {info.get('framerate', 0)} Hz")
            print(f"   Channels: {info.get('channels', 0)}")
            
        except Exception as e:
            print(f"❌ Validation error: {e}")
        
        # 2. Basic Transcription Demo
        print(f"\n🎵 BASIC TRANSCRIPTION")
        print("-" * 30)
        
        async with DeepgramTranscription(api_key="demo_key", mock=True) as transcriber:
            try:
                result = await transcriber.transcribe_file(sample_audio)
                
                print(f"📝 Transcript: {result.transcript}")
                print(f"🎯 Confidence: {result.confidence:.2f}")
                print(f"⏱️  Processing time: {result.processing_time:.2f}s")
                print(f"🌐 Language: {result.language or 'Auto-detected'}")
                print(f"📊 Word count: {len(result.words)}")
                
                if result.words:
                    print("🔤 Sample words with timing:")
                    for word_info in result.words[:3]:
                        word = word_info.get('word', '')
                        start = word_info.get('start', 0)
                        conf = word_info.get('confidence', 0)
                        print(f"   '{word}' (start: {start:.2f}s, conf: {conf:.2f})")
                        
            except Exception as e:
                print(f"❌ Transcription error: {e}")
        
        # 3. Advanced Options Demo
        print(f"\n🚀 ADVANCED OPTIONS")
        print("-" * 30)
        
        async with DeepgramTranscription(api_key="demo_key", mock=True) as transcriber:
            options = TranscriptionOptions(
                model="nova-2",
                language=Language.ENGLISH,
                diarize=True,  # Speaker diarization
                confidence=True,
                alternatives=2,  # Alternative transcripts
                keywords=["demo", "test", "transcription"]
            )
            
            try:
                result = await transcriber.transcribe_with_diarization(sample_audio, options)
                
                print(f"📝 Main transcript: {result.transcript}")
                print(f"🎯 Confidence: {result.confidence:.2f}")
                
                if result.alternatives:
                    print("🔄 Alternative transcripts:")
                    for i, alt in enumerate(result.alternatives):
                        print(f"   {i+1}. {alt.get('transcript', '')} (conf: {alt.get('confidence', 0):.2f})")
                
                if result.speakers:
                    print(f"🎤 Speaker diarization enabled - {len(result.speakers)} speaker segments")
                    formatted = format_transcript_with_speakers(result)
                    print(f"🗣️  Formatted transcript:\n{formatted}")
                    
            except Exception as e:
                print(f"❌ Advanced options error: {e}")
        
        # 4. Streaming Demo
        print(f"\n🌊 STREAMING TRANSCRIPTION")
        print("-" * 30)
        
        async with DeepgramTranscription(api_key="demo_key", mock=True) as transcriber:
            try:
                chunk_count = 0
                print("📡 Processing stream...")
                
                async for chunk in transcriber.stream_transcribe(sample_audio):
                    chunk_count += 1
                    status = "FINAL" if chunk.is_final else "PARTIAL"
                    print(f"   [{chunk_count}] {status}: {chunk.transcript}")
                    
                    if chunk.confidence:
                        print(f"       Confidence: {chunk.confidence:.2f}")
                
                print(f"📊 Processed {chunk_count} streaming chunks")
                        
            except Exception as e:
                print(f"❌ Streaming error: {e}")
        
        # 5. Batch Processing Demo
        print(f"\n📦 BATCH PROCESSING")
        print("-" * 30)
        
        # Create multiple test files
        batch_files = []
        try:
            for i in range(3):
                temp_file = tempfile.NamedTemporaryFile(suffix=f"_batch{i+1}.wav", delete=False)
                create_sample_audio_file(temp_file.name, 1.0)
                batch_files.append(temp_file.name)
            
            async with DeepgramTranscription(api_key="demo_key", mock=True) as transcriber:
                results = await transcriber.batch_process(batch_files, max_concurrent=2)
                
                print(f"📁 Processed {len(results)} files:")
                for i, result in enumerate(results):
                    filename = Path(batch_files[i]).name
                    print(f"   {i+1}. {filename}: {result.transcript[:40]}...")
                    print(f"      Confidence: {result.confidence:.2f}, Time: {result.processing_time:.2f}s")
                    
        except Exception as e:
            print(f"❌ Batch processing error: {e}")
        finally:
            # Clean up batch files
            for batch_file in batch_files:
                try:
                    os.unlink(batch_file)
                except OSError:
                    pass
        
        # 6. Utility Functions Demo
        print(f"\n🛠️  UTILITY FUNCTIONS")
        print("-" * 30)
        
        # Custom vocabulary
        vocab = create_custom_vocabulary(["Deepgram", "Claude", "AI", "transcription"])
        print(f"📚 Custom vocabulary: {vocab['keywords']}")
        
        # Word accuracy calculation
        reference = "Hello world how are you"
        hypothesis = "Hello world how are"
        accuracy = calculate_word_accuracy(reference, hypothesis)
        print(f"🎯 Word accuracy example:")
        print(f"   Reference: '{reference}'")
        print(f"   Hypothesis: '{hypothesis}'")
        print(f"   Accuracy: {accuracy:.2f} ({accuracy*100:.1f}%)")
        
        # 7. Language Detection Demo
        print(f"\n🌍 LANGUAGE DETECTION")
        print("-" * 30)
        
        async with DeepgramTranscription(api_key="demo_key", mock=True) as transcriber:
            try:
                lang_info = await transcriber.detect_language(sample_audio)
                print(f"🔍 Detected language: {lang_info.get('detected_language', 'Unknown')}")
                print(f"🎯 Confidence: {lang_info.get('confidence', 0):.2f}")
                
            except Exception as e:
                print(f"❌ Language detection error: {e}")
        
        print(f"\n" + "="*50)
        print("✅ DEMO COMPLETED SUCCESSFULLY!")
        print("="*50)
        
        print(f"\n💡 What this demo showed:")
        print("   ✅ Audio file validation and metadata extraction")
        print("   ✅ Basic transcription with confidence scores")
        print("   ✅ Advanced options (diarization, alternatives, keywords)")
        print("   ✅ Real-time streaming transcription simulation")
        print("   ✅ Batch processing multiple files concurrently")
        print("   ✅ Language detection capabilities")
        print("   ✅ Utility functions for accuracy measurement")
        
        print(f"\n🚀 Next steps:")
        print("   1. Install full dependencies: pip install -r requirements.txt")
        print("   2. Get a Deepgram API key from https://deepgram.com")
        print("   3. Try with real audio files and API")
        print("   4. Run full test suite: python -m pytest test_deepgram_audio.py -v")
        
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Clean up sample file
        try:
            os.unlink(sample_audio)
        except OSError:
            pass


if __name__ == "__main__":
    asyncio.run(demo_basic_functionality())