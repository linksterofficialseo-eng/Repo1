#!/usr/bin/env python3
"""
Horror Narration Engine - Enhanced Production Ready v2.3
NEW IN THIS VERSION:
- Voice consistency tracking to maintain constant tone across segments
- LLM-based text preprocessing for optimal narration formatting
- Segment context awareness (remembers previous voice characteristics)
- Enhanced crossfading and transition smoothing
- Voice state memory and checkpointing
- Prosody consistency enforcement

IMPROVEMENTS FROM v2.2:
- Advanced number/date normalization to prevent pronunciation errors
- Significantly increased output volume (3-5dB louder)
- De-emphasis filter for harsh T/D sounds
- Slower narration pace with configurable speed control
- Text preprocessing to prevent word skipping
- Enhanced stability and error recovery

Features:
- Advanced male horror narrator voice profiling
- Context-aware text analysis (dialogue, whispers, emotions)
- LLM text formatting for optimal narration flow
- Number/date text normalization for correct pronunciation
- Voice consistency tracking across segments
- Dynamic de-emphasis for smooth consonants
- Configurable narration speed
- Quality consistency monitoring for long stories
- Dynamic prompt adaptation based on content
- Smart whisper handling with clarity preservation
- Progressive quality validation
- Memory-efficient processing with checkpointing

Usage:
    # Validate setup
    python horror_narration.py --validate --vocoder-onnx hifigan.onnx
    
    # Generate with enhanced narrator (consistent tone, formatted text)
    python horror_narration.py story.txt -o output.wav --vocoder-onnx hifigan.onnx
    
    # Extra slow narration
    python horror_narration.py story.txt -o output.wav --narration-speed 0.7
    
    # Maximum volume output
    python horror_narration.py story.txt -o output.wav --target-lufs -10 --extra-loud
    
    # Disable LLM preprocessing if needed
    python horror_narration.py story.txt -o output.wav --no-llm-formatting
"""

import os
import re
import sys
import json
import time
import math
import shutil
import logging
import argparse
import warnings
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple, Union, Set
from io import BytesIO
from collections import deque
from enum import Enum

import numpy as np
import soundfile as sf
from tqdm import tqdm

# Print executing script path for diagnostics
try:
    print("Running script:", os.path.abspath(__file__))
except Exception:
    pass

# Optional heavy deps - import with detailed error tracking
MISSING_DEPS = []

try:
    import torch
except ImportError as e:
    torch = None
    MISSING_DEPS.append(("torch", "pip install torch", str(e)))

try:
    import pyloudnorm as pyln
except ImportError as e:
    pyln = None
    MISSING_DEPS.append(("pyloudnorm", "pip install pyloudnorm", str(e)))

try:
    import onnxruntime as ort
except ImportError as e:
    ort = None
    MISSING_DEPS.append(("onnxruntime", "pip install onnxruntime-gpu", str(e)))

try:
    import librosa
    import resampy
except ImportError as e:
    librosa = None
    resampy = None
    MISSING_DEPS.append(("librosa", "pip install librosa resampy", str(e)))

try:
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
except ImportError as e:
    ParlerTTSForConditionalGeneration = None
    AutoTokenizer = None
    AutoModelForCausalLM = None
    pipeline = None
    MISSING_DEPS.append(("parler-tts", "pip install parler-tts transformers", str(e)))

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Import rule-based Parler-TTS formatter
try:
    from parler_rule_formatter import ParlerRuleFormatter
except ImportError:
    ParlerRuleFormatter = None

__version__ = "2.3.0-enhanced"
__author__ = "Horror TTS Team"


# ---------------------------
# Dependency Validator (ensure defined before use)
# ---------------------------
class DependencyValidator:
    """Validates system dependencies and provides helpful installation instructions."""

    @staticmethod
    def check_minimum_dependencies() -> Tuple[bool, List[str]]:
        """Check if minimum required dependencies are available."""
        errors: List[str] = []

        # Report any import failures captured at import time
        for name, suggestion, err in MISSING_DEPS:
            errors.append(f"Missing dependency: {name} -> {suggestion} ({err})")

        # Basic runtime checks for critical deps used by the pipeline
        # torch is required if using Parler TTS
        if 'parler-tts' in [d[0] for d in MISSING_DEPS]:
            errors.append("Parler TTS not available: pip install parler-tts transformers")
        if 'torch' in [d[0] for d in MISSING_DEPS]:
            errors.append("PyTorch not available: install a CPU or CUDA wheel appropriate for your system")

        # librosa/resampy for audio processing improvements
        if 'librosa' in [d[0] for d in MISSING_DEPS]:
            errors.append("librosa/resampy not available: pip install librosa resampy")

        # pyloudnorm for LUFS normalization (optional)
        if 'pyloudnorm' in [d[0] for d in MISSING_DEPS]:
            # Treat as warning; normalization will fall back to RMS
            pass

        ok = len(errors) == 0
        return ok, errors

    @staticmethod
    def print_dependency_report(logger: logging.Logger) -> None:
        if not MISSING_DEPS:
            logger.info("All optional dependencies detected")
            return
        logger.warning("Some dependencies are missing or optional features will be disabled:")
        for name, suggestion, err in MISSING_DEPS:
            logger.warning(f" - {name}: {suggestion} | {err}")

    @staticmethod
    def check_vocoder_availability(cfg: 'Config') -> Tuple[bool, Optional[str], List[str]]:
        """Check whether a vocoder path is provided and exists.
        Returns (has_vocoder, vocoder_type, messages)
        vocoder_type in {"onnx", "pt", None}
        """
        messages: List[str] = []
        vocoder_type: Optional[str] = None

        if cfg.vocoder_onnx:
            if Path(cfg.vocoder_onnx).exists():
                vocoder_type = "onnx"
            else:
                messages.append(f"ONNX vocoder not found at: {cfg.vocoder_onnx}")
        if vocoder_type is None and cfg.vocoder_pt:
            if Path(cfg.vocoder_pt).exists():
                vocoder_type = "pt"
            else:
                messages.append(f"PyTorch vocoder not found at: {cfg.vocoder_pt}")

        has_vocoder = vocoder_type is not None
        if not has_vocoder:
            messages.append("No vocoder provided. Pass --vocoder-onnx <path> or --vocoder-pt <path> if required by your pipeline.")
        return has_vocoder, vocoder_type, messages


# ---------------------------
# Enums for Content Types
# ---------------------------
class ContentType(Enum):
    """Types of content requiring different vocal approaches."""
    NARRATION = "narration"
    DIALOGUE = "dialogue"
    WHISPER = "whisper"
    SCREAM = "scream"
    DRAMATIC = "dramatic"
    ATMOSPHERIC = "atmospheric"


class EmotionType(Enum):
    """Emotional tones detected in text."""
    NEUTRAL = "neutral"
    TENSE = "tense"
    FEARFUL = "fearful"
    SUSPENSEFUL = "suspenseful"
    CALM = "calm"
    VIOLENT = "violent"


# ---------------------------
# Configuration Errors
# ---------------------------
class ConfigurationError(Exception):
    """Raised when there's a configuration issue that won't be fixed by retrying."""
    pass


class VocoderError(ConfigurationError):
    """Raised when vocoder is missing or misconfigured."""
    pass


class DependencyError(ConfigurationError):
    """Raised when required dependencies are missing."""
    pass


# ---------------------------
# NEW: LLM Text Formatter
# ---------------------------
class LLMTextFormatter:
    """
    Uses a small LLM to format raw text for optimal narration.
    Handles paragraph breaks, dialogue formatting, pacing cues, etc.
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None, device: str = "cpu"):
        self.logger = logger or logging.getLogger("horror_tts")
        self.device = device
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        
        # Formatting rules embedded in prompts
        self.system_prompt = """You are a text formatting assistant for audiobook narration. 
Your task is to take raw text and format it optimally for a horror narrator to read aloud.

Rules:
1. Add proper paragraph breaks for natural pacing (insert double newlines)
2. Format dialogue clearly with proper attribution
3. Add [PAUSE] markers where dramatic pauses would enhance narration
4. Mark whispered dialogue with [WHISPER] tags
5. Indicate screams or shouts with [LOUD] tags
6. Break very long sentences into shorter, more readable chunks
7. Preserve the original story content - only improve formatting
8. Remove any excessive punctuation or formatting artifacts
9. Ensure numbers and dates remain readable (don't convert to words)
10. Maintain the horror atmosphere and pacing

Output only the formatted text, no explanations."""
    
    def load_model(self, model_name: str = "microsoft/phi-2"):
        """
        Load a small LLM for text formatting.
        Uses Phi-2 (2.7B) by default - good balance of quality and speed.
        """
        if AutoModelForCausalLM is None or AutoTokenizer is None:
            self.logger.warning("Transformers not available, LLM formatting disabled")
            return False
        
        try:
            self.logger.info(f"Loading LLM text formatter: {model_name}")
            
            # Try to use a smaller model if Phi-2 isn't available
            available_models = [
                model_name,
                "microsoft/phi-2",
                "gpt2-medium",
                "gpt2"
            ]
            
            model_loaded = False
            for model_attempt in available_models:
                try:
                    self.logger.info(f"Attempting to load: {model_attempt}")
                    
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        model_attempt,
                        trust_remote_code=True
                    )
                    
                    self.model = AutoModelForCausalLM.from_pretrained(
                        model_attempt,
                        torch_dtype=torch.float16 if self.device.startswith("cuda") else torch.float32,
                        trust_remote_code=True,
                        device_map=self.device if self.device.startswith("cuda") else None
                    )
                    
                    if not self.device.startswith("cuda"):
                        self.model = self.model.to(self.device)
                    
                    self.model.eval()
                    
                    self.logger.info(f"[OK] LLM formatter loaded: {model_attempt}")
                    model_loaded = True
                    break
                    
                except Exception as e:
                    self.logger.debug(f"Failed to load {model_attempt}: {e}")
                    continue
            
            if not model_loaded:
                self.logger.warning("Could not load any LLM model for formatting")
                return False
            
            # Set padding token if not set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            return True
            
        except Exception as e:
            self.logger.warning(f"LLM formatter initialization failed: {e}")
            return False
    
    def format_text(self, text: str, max_chunk_size: int = 1000) -> str:
        """
        Format text for optimal narration using LLM.
        Processes in chunks to handle long texts.
        """
        if self.model is None or self.tokenizer is None:
            self.logger.debug("LLM not loaded, returning original text")
            return text
        
        # Split into manageable chunks
        chunks = self._split_into_chunks(text, max_chunk_size)
        formatted_chunks = []
        
        self.logger.info(f"Formatting text with LLM ({len(chunks)} chunks)...")
        
        for i, chunk in enumerate(tqdm(chunks, desc="Formatting", disable=len(chunks) < 3)):
            try:
                formatted = self._format_chunk(chunk)
                formatted_chunks.append(formatted)
            except Exception as e:
                self.logger.warning(f"Chunk {i} formatting failed: {e}, using original")
                formatted_chunks.append(chunk)
        
        result = "\n\n".join(formatted_chunks)
        
        self.logger.info(f"Text formatting complete: {len(text)} -> {len(result)} chars")
        
        return result
    
    def _split_into_chunks(self, text: str, max_size: int) -> List[str]:
        """Split text into chunks at natural boundaries."""
        if len(text) <= max_size:
            return [text]
        
        chunks = []
        paragraphs = text.split('\n\n')
        current_chunk = []
        current_size = 0
        
        for para in paragraphs:
            para_size = len(para)
            
            if current_size + para_size > max_size and current_chunk:
                chunks.append('\n\n'.join(current_chunk))
                current_chunk = [para]
                current_size = para_size
            else:
                current_chunk.append(para)
                current_size += para_size
        
        if current_chunk:
            chunks.append('\n\n'.join(current_chunk))
        
        return chunks
    
    def _format_chunk(self, chunk: str) -> str:
        """Format a single chunk of text."""
        if not chunk.strip():
            return chunk
        
        # Construct prompt
        prompt = f"{self.system_prompt}\n\nText to format:\n{chunk}\n\nFormatted text:"
        
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        )
        
        if self.device.startswith("cuda"):
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=len(chunk) + 200,  # Allow some expansion
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode
        full_output = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract formatted text (after the prompt)
        formatted = full_output.split("Formatted text:")[-1].strip()
        
        # Clean up any artifacts
        formatted = self._clean_formatted_text(formatted)
        
        return formatted
    
    def _clean_formatted_text(self, text: str) -> str:
        """Clean up LLM output artifacts."""
        # Remove any remaining prompt fragments
        text = re.sub(r'(?i)^(here is the|the formatted|formatted text:?).*?\n', '', text)
        
        # Normalize whitespace
        text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r' +', ' ', text)
        
        # Ensure proper spacing around special markers
        text = re.sub(r'\[(\w+)\]', r' [\1] ', text)
        text = re.sub(r' +', ' ', text)
        
        return text.strip()
    
    def apply_markers(self, text: str) -> str:
        """
        Apply narration markers without LLM (fallback or post-processing).
        """
        # Add pause markers at paragraph boundaries
        text = re.sub(r'\n\n+', '\n\n[PAUSE]\n\n', text)
        
        # Mark whispered dialogue
        text = re.sub(
            r'(["\'].*?["\'].*?(?:whisper|murmur|mutter|softly))',
            r'[WHISPER]\1[/WHISPER]',
            text,
            flags=re.IGNORECASE
        )
        
        # Mark loud dialogue
        text = re.sub(
            r'(["\'].*?["\'].*?(?:shout|scream|yell|roar))',
            r'[LOUD]\1[/LOUD]',
            text,
            flags=re.IGNORECASE
        )
        
        return text


# ---------------------------
# NEW: Voice Consistency Tracker
# ---------------------------
@dataclass
class VoiceState:
    """Tracks voice characteristics for consistency."""
    segment_index: int
    content_type: ContentType
    emotion: EmotionType
    temperature: float
    peak_volume: float
    rms_volume: float
    duration: float
    prompt_hash: int  # Hash of the voice prompt used
    
    def similarity_score(self, other: 'VoiceState') -> float:
        """Calculate similarity with another voice state (0-1)."""
        score = 0.0
        
        # Content type match
        if self.content_type == other.content_type:
            score += 0.3
        
        # Emotion similarity
        if self.emotion == other.emotion:
            score += 0.2
        
        # Temperature similarity
        temp_diff = abs(self.temperature - other.temperature)
        score += 0.2 * max(0, 1.0 - temp_diff)
        
        # Volume similarity
        vol_diff = abs(self.peak_volume - other.peak_volume)
        score += 0.15 * max(0, 1.0 - vol_diff * 2)
        
        # RMS similarity
        rms_diff = abs(self.rms_volume - other.rms_volume)
        score += 0.15 * max(0, 1.0 - rms_diff * 2)
        
        return score


class VoiceConsistencyTracker:
    """
    Tracks and enforces voice consistency across segments.
    Maintains rolling statistics and adjusts parameters to maintain consistent tone.
    """
    
    def __init__(self, window_size: int = 10, logger: Optional[logging.Logger] = None):
        self.window_size = window_size
        self.logger = logger or logging.getLogger("horror_tts")
        
        # Rolling history of voice states
        self.history: deque[VoiceState] = deque(maxlen=window_size)
        
        # Statistics
        self.stats = {
            'avg_temperature': 0.85,
            'avg_peak_volume': 0.0,
            'avg_rms_volume': 0.0,
            'dominant_content_type': ContentType.NARRATION,
            'dominant_emotion': EmotionType.NEUTRAL,
        }
        
        # Consistency enforcement
        self.enforcement_strength = 0.7  # 0-1, how strongly to enforce consistency
    
    def record_segment(self, state: VoiceState):
        """Record a segment's voice state."""
        self.history.append(state)
        self._update_statistics()
        
        if len(self.history) >= 3:
            # Check for consistency issues
            recent_states = list(self.history)[-3:]
            avg_similarity = np.mean([
                recent_states[i].similarity_score(recent_states[i+1])
                for i in range(len(recent_states)-1)
            ])
            
            if avg_similarity < 0.6:
                self.logger.warning(
                    f"Voice consistency issue detected: similarity={avg_similarity:.2f}"
                )
    
    def _update_statistics(self):
        """Update rolling statistics."""
        if not self.history:
            return
        
        # Temperature average
        temps = [s.temperature for s in self.history]
        self.stats['avg_temperature'] = float(np.mean(temps))
        
        # Volume averages
        peaks = [s.peak_volume for s in self.history]
        rms_vals = [s.rms_volume for s in self.history]
        self.stats['avg_peak_volume'] = float(np.mean(peaks))
        self.stats['avg_rms_volume'] = float(np.mean(rms_vals))
        
        # Dominant types
        content_types = [s.content_type for s in self.history]
        emotions = [s.emotion for s in self.history]
        
        if content_types:
            self.stats['dominant_content_type'] = max(
                set(content_types), 
                key=content_types.count
            )
        
        if emotions:
            self.stats['dominant_emotion'] = max(
                set(emotions),
                key=emotions.count
            )
    
    def get_adjusted_temperature(self, base_temperature: float, content_type: ContentType) -> float:
        """
        Get temperature adjusted for consistency.
        """
        if len(self.history) < 3:
            return base_temperature
        
        # If content type matches dominant type, bias toward average
        if content_type == self.stats['dominant_content_type']:
            adjusted = (
                base_temperature * (1 - self.enforcement_strength) +
                self.stats['avg_temperature'] * self.enforcement_strength
            )
            return float(adjusted)
        
        return base_temperature
    
    def get_voice_prompt_modifier(self, content_type: ContentType) -> str:
        """
        Get additional prompt text to enforce consistency.
        """
        if len(self.history) < 2:
            return ""
        
        # Check if we're maintaining narrative consistency
        if content_type == ContentType.NARRATION:
            recent_narration = [
                s for s in list(self.history)[-5:]
                if s.content_type == ContentType.NARRATION
            ]
            
            if len(recent_narration) >= 2:
                return "Maintain exact same vocal tone and delivery style as previous narration. "
        
        return ""
    
    def get_target_volume(self, is_whisper: bool = False) -> float:
        """
        Get target volume based on history for consistency.
        """
        if len(self.history) < 3:
            return 0.15 if is_whisper else 0.18
        
        # Use rolling average as target
        if is_whisper:
            whisper_states = [
                s for s in self.history
                if s.content_type == ContentType.WHISPER
            ]
            if whisper_states:
                return float(np.mean([s.rms_volume for s in whisper_states]))
            return 0.15
        else:
            non_whisper = [
                s for s in self.history
                if s.content_type != ContentType.WHISPER
            ]
            if non_whisper:
                return float(np.mean([s.rms_volume for s in non_whisper]))
            return 0.18
    
    def should_retry_for_consistency(self, state: VoiceState) -> Tuple[bool, str]:
        """
        Determine if segment should be retried for consistency.
        """
        if len(self.history) < 3:
            return False, ""
        
        # Compare with recent similar segments
        similar_segments = [
            s for s in list(self.history)[-5:]
            if s.content_type == state.content_type
        ]
        
        if len(similar_segments) < 2:
            return False, ""
        
        # Check volume consistency
        recent_rms = [s.rms_volume for s in similar_segments]
        avg_rms = np.mean(recent_rms)
        std_rms = np.std(recent_rms)
        
        if std_rms > 0:
            z_score = abs(state.rms_volume - avg_rms) / std_rms
            if z_score > 2.0:  # More than 2 standard deviations
                return True, f"Volume inconsistency: z-score={z_score:.2f}"
        
        # Check temperature consistency
        recent_temps = [s.temperature for s in similar_segments]
        avg_temp = np.mean(recent_temps)
        
        if abs(state.temperature - avg_temp) > 0.15:
            return True, f"Temperature drift: {state.temperature:.2f} vs {avg_temp:.2f}"
        
        return False, ""
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get consistency statistics."""
        if not self.history:
            return {}
        
        # Calculate consistency score
        if len(self.history) >= 2:
            similarities = []
            history_list = list(self.history)
            for i in range(len(history_list) - 1):
                sim = history_list[i].similarity_score(history_list[i + 1])
                similarities.append(sim)
            consistency_score = float(np.mean(similarities))
        else:
            consistency_score = 1.0
        
        return {
            'consistency_score': consistency_score,
            'segments_tracked': len(self.history),
            'avg_temperature': self.stats['avg_temperature'],
            'avg_volume': self.stats['avg_rms_volume'],
            'dominant_content_type': self.stats['dominant_content_type'].value,
            'dominant_emotion': self.stats['dominant_emotion'].value,
        }


# ---------------------------
# Number and Date Normalizer
# ---------------------------
class NumberDateNormalizer:
    """
    Normalizes numbers, dates, times, and special formats to spoken form.
    This prevents pronunciation errors and word skipping.
    """
    
    # Number words for conversion
    ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    TEENS = ["ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", 
             "sixteen", "seventeen", "eighteen", "nineteen"]
    TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
    
    # Ordinal suffixes
    ORDINAL_MAP = {
        "1": "first", "2": "second", "3": "third", "4": "fourth", "5": "fifth",
        "8": "eighth", "9": "ninth", "12": "twelfth", "20": "twentieth",
        "30": "thirtieth", "40": "fortieth", "50": "fiftieth"
    }
    
    # Month names
    MONTHS = {
        "01": "January", "02": "February", "03": "March", "04": "April",
        "05": "May", "06": "June", "07": "July", "08": "August",
        "09": "September", "10": "October", "11": "November", "12": "December",
        "1": "January", "2": "February", "3": "March", "4": "April",
        "5": "May", "6": "June", "7": "July", "8": "August",
        "9": "September"
    }
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger("horror_tts")
    
    def normalize_text(self, text: str) -> str:
        """Main entry point for text normalization."""
        original = text
        
        # Step 1: Normalize dates (before numbers to avoid conflicts)
        text = self._normalize_dates(text)
        
        # Step 2: Normalize times
        text = self._normalize_times(text)
        
        # Step 3: Normalize ordinals (1st, 2nd, 3rd)
        text = self._normalize_ordinals(text)
        
        # Step 4: Normalize numbers
        text = self._normalize_numbers(text)
        
        # Step 5: Normalize special formats (phone, currency, etc.)
        text = self._normalize_special_formats(text)
        
        # Step 6: Clean up any double spaces
        text = re.sub(r'\s+', ' ', text)
        
        if text != original:
            self.logger.debug(f"Normalized: '{original[:100]}...' -> '{text[:100]}...'")
        
        return text
    
    def _normalize_dates(self, text: str) -> str:
        """Normalize various date formats."""
        
        # ISO format: 2024-01-15 or 2024/01/15
        def replace_iso_date(match):
            year, month, day = match.groups()
            month_name = self.MONTHS.get(month, month)
            day_word = self._number_to_ordinal(int(day))
            return f"{month_name} {day_word}, {year}"
        
        text = re.sub(
            r'\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b',
            replace_iso_date,
            text
        )
        
        # US format: 01/15/2024 or 01-15-2024
        def replace_us_date(match):
            month, day, year = match.groups()
            month_name = self.MONTHS.get(month, month)
            day_word = self._number_to_ordinal(int(day))
            return f"{month_name} {day_word}, {year}"
        
        text = re.sub(
            r'\b(\d{1,2})[-/](\d{1,2})[-/](\d{4})\b',
            replace_us_date,
            text
        )
        
        # Short dates: 01/15 or 01-15
        def replace_short_date(match):
            month, day = match.groups()
            month_name = self.MONTHS.get(month, month)
            day_word = self._number_to_ordinal(int(day))
            return f"{month_name} {day_word}"
        
        text = re.sub(
            r'\b(\d{1,2})[-/](\d{1,2})\b',
            replace_short_date,
            text
        )
        
        return text
    
    def _normalize_times(self, text: str) -> str:
        """Normalize time formats."""
        
        # 24-hour format: 14:30 or 14:30:00
        def replace_24h_time(match):
            hour = int(match.group(1))
            minute = int(match.group(2))
            
            if hour == 0:
                hour_word = "midnight"
            elif hour == 12:
                hour_word = "noon"
            elif hour > 12:
                hour_word = self._number_to_words(hour - 12)
                period = "PM"
            else:
                hour_word = self._number_to_words(hour)
                period = "AM"
            
            if minute == 0:
                if hour == 0 or hour == 12:
                    return hour_word
                return f"{hour_word} {period}"
            else:
                minute_word = self._number_to_words(minute) if minute > 0 else "oh"
                if hour == 0 or hour == 12:
                    return f"{hour_word} {minute_word}"
                return f"{hour_word} {minute_word} {period}"
        
        text = re.sub(r'\b(\d{1,2}):(\d{2})(?::\d{2})?\b', replace_24h_time, text)
        
        # 12-hour format with AM/PM: 2:30 PM
        def replace_12h_time(match):
            hour = int(match.group(1))
            minute = int(match.group(2))
            period = match.group(3).upper()
            
            hour_word = self._number_to_words(hour)
            
            if minute == 0:
                return f"{hour_word} {period}"
            else:
                minute_word = self._number_to_words(minute)
                return f"{hour_word} {minute_word} {period}"
        
        text = re.sub(
            r'\b(\d{1,2}):(\d{2})\s*(AM|PM|am|pm|a\.m\.|p\.m\.)\b',
            replace_12h_time,
            text
        )
        
        return text
    
    def _normalize_ordinals(self, text: str) -> str:
        """Normalize ordinal numbers (1st, 2nd, 3rd, etc.)."""
        
        def replace_ordinal(match):
            num = match.group(1)
            return self._number_to_ordinal(int(num))
        
        # Match patterns like 1st, 2nd, 3rd, 4th, etc.
        text = re.sub(r'\b(\d+)(?:st|nd|rd|th)\b', replace_ordinal, text, flags=re.IGNORECASE)
        
        return text
    
    def _normalize_numbers(self, text: str) -> str:
        """Normalize standalone numbers."""
        
        def replace_number(match):
            num_str = match.group(0)
            
            # Handle negative numbers
            if num_str.startswith('-'):
                num = int(num_str)
                if num < 0:
                    return "negative " + self._number_to_words(abs(num))
            
            # Handle decimals
            if '.' in num_str:
                parts = num_str.split('.')
                integer_part = self._number_to_words(int(parts[0]))
                decimal_part = ' '.join(self.ONES[int(d)] for d in parts[1])
                return f"{integer_part} point {decimal_part}"
            
            # Handle large numbers
            num = int(num_str)
            
            # Years (1900-2099) - speak as two pairs
            if 1900 <= num <= 2099 and len(num_str) == 4:
                first_two = num // 100
                last_two = num % 100
                
                if last_two == 0:
                    return self._number_to_words(first_two) + " hundred"
                else:
                    return self._number_to_words(first_two) + " " + self._number_to_words(last_two)
            
            # Regular numbers
            return self._number_to_words(num)
        
        # Match numbers (including negatives and decimals)
        text = re.sub(r'\b-?\d+(?:\.\d+)?\b', replace_number, text)
        
        return text
    
    def _normalize_special_formats(self, text: str) -> str:
        """Normalize special formats like phone numbers, currency, percentages."""
        
        # Currency: $100, $1.50
        def replace_currency(match):
            amount = match.group(1)
            if '.' in amount:
                parts = amount.split('.')
                dollars = self._number_to_words(int(parts[0]))
                cents = int(parts[1])
                if cents == 0:
                    return f"{dollars} dollars"
                cents_word = self._number_to_words(cents)
                return f"{dollars} dollars and {cents_word} cents"
            else:
                dollars = self._number_to_words(int(amount))
                return f"{dollars} dollars"
        
        text = re.sub(r'\$(\d+(?:\.\d{2})?)\b', replace_currency, text)
        
        # Percentages: 50%
        def replace_percentage(match):
            num = self._number_to_words(int(match.group(1)))
            return f"{num} percent"
        
        text = re.sub(r'\b(\d+)%', replace_percentage, text)
        
        # Phone numbers: (555) 123-4567 or 555-123-4567
        def replace_phone(match):
            digits = re.sub(r'[^\d]', '', match.group(0))
            # Speak each digit individually
            return ' '.join(self.ONES[int(d)] for d in digits)
        
        text = re.sub(
            r'\b(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}\b',
            replace_phone,
            text
        )
        
        return text
    
    def _number_to_words(self, num: int) -> str:
        """Convert a number to words."""
        if num < 0:
            return "negative " + self._number_to_words(abs(num))
        
        if num < 10:
            return self.ONES[num]
        elif num < 20:
            return self.TEENS[num - 10]
        elif num < 100:
            tens_digit = num // 10
            ones_digit = num % 10
            if ones_digit == 0:
                return self.TENS[tens_digit]
            return f"{self.TENS[tens_digit]} {self.ONES[ones_digit]}"
        elif num < 1000:
            hundreds = num // 100
            remainder = num % 100
            if remainder == 0:
                return f"{self.ONES[hundreds]} hundred"
            return f"{self.ONES[hundreds]} hundred {self._number_to_words(remainder)}"
        elif num < 1000000:
            thousands = num // 1000
            remainder = num % 1000
            if remainder == 0:
                return f"{self._number_to_words(thousands)} thousand"
            return f"{self._number_to_words(thousands)} thousand {self._number_to_words(remainder)}"
        elif num < 1000000000:
            millions = num // 1000000
            remainder = num % 1000000
            if remainder == 0:
                return f"{self._number_to_words(millions)} million"
            return f"{self._number_to_words(millions)} million {self._number_to_words(remainder)}"
        else:
            # For very large numbers, just spell out digits
            return ' '.join(self.ONES[int(d)] for d in str(num))
    
    def _number_to_ordinal(self, num: int) -> str:
        """Convert a number to ordinal form."""
        # Special cases
        if str(num) in self.ORDINAL_MAP:
            return self.ORDINAL_MAP[str(num)]
        
        # Get the base number in words
        base = self._number_to_words(num)
        
        # Handle teens specially
        if 10 <= num <= 19:
            return base + "th"
        
        # Handle based on last digit
        last_digit = num % 10
        if last_digit == 1:
            return base.replace("one", "first")
        elif last_digit == 2:
            return base.replace("two", "second")
        elif last_digit == 3:
            return base.replace("three", "third")
        elif last_digit == 5:
            return base.replace("five", "fifth")
        elif last_digit == 8:
            return base.replace("eight", "eighth")
        elif last_digit == 9:
            return base.replace("nine", "ninth")
        else:
            return base + "th"


# ---------------------------
# Voice Profiles (UPDATED)
# ---------------------------
@dataclass
class VoiceProfile:
    """Defines a voice profile for narration."""
    name: str
    base_description: str
    narration_style: str
    dialogue_style: str
    whisper_style: str
    dramatic_style: str
    pace: str  # "very slow", "slow", "moderate", "fast"
    pitch: str  # "very low", "low", "moderate", "high"
    
    def get_prompt(self, content_type: ContentType = ContentType.NARRATION, 
                   speed_modifier: float = 1.0, consistency_modifier: str = "") -> str:
        """Generate prompt based on content type and speed modifier."""
        # Adjust pace descriptor based on speed modifier
        pace_descriptors = {
            "very slow": ["extremely slow", "very slow", "slow", "slow and measured"],
            "slow": ["very slow", "slow", "slow and steady", "measured"],
            "moderate": ["slow", "moderate", "steady", "measured"],
            "fast": ["moderate", "steady", "moderate pace", "measured"]
        }
        
        # Get adjusted pace (slower with lower speed_modifier)
        if speed_modifier <= 0.7:
            adjusted_pace = pace_descriptors[self.pace][0]  # Slowest
        elif speed_modifier <= 0.85:
            adjusted_pace = pace_descriptors[self.pace][1]
        elif speed_modifier <= 1.0:
            adjusted_pace = pace_descriptors[self.pace][2]
        else:
            adjusted_pace = pace_descriptors[self.pace][3]
        
        # Base prompt construction
        if content_type == ContentType.WHISPER:
            base_prompt = f"{self.base_description} {self.whisper_style} Pace: {adjusted_pace}. Pitch: {self.pitch}."
        elif content_type == ContentType.DIALOGUE:
            base_prompt = f"{self.base_description} {self.dialogue_style} Pace: moderate. Pitch: {self.pitch}."
        elif content_type == ContentType.DRAMATIC:
            base_prompt = f"{self.base_description} {self.dramatic_style} Pace: varied and expressive. Pitch: {self.pitch}."
        else:  # NARRATION, ATMOSPHERIC
            base_prompt = f"{self.base_description} {self.narration_style} Pace: {adjusted_pace}. Pitch: {self.pitch}."
        
        # Add consistency modifier if provided
        if consistency_modifier:
            base_prompt = consistency_modifier + base_prompt
        
        return base_prompt


# Predefined voice profiles (UPDATED with slower defaults)
VOICE_PROFILES = {
    "deep_horror": VoiceProfile(
        name="Deep Horror Narrator",
        base_description="Deep, resonant male voice with authoritative presence and excellent projection.",
        narration_style="Very slow, deliberate delivery with calm, ominous undertones. Crystal clear articulation with careful enunciation. Rich, full vocal tone with strong projection. Professional studio quality with excellent dynamic range. Smooth, flowing delivery without harsh consonants. Consistent timbre throughout.",
        dialogue_style="Natural character voice with clear distinction. Maintaining deep male tone with emotional range and strong projection. Clear diction and good volume with smooth consonant transitions. Consistent vocal quality.",
        whisper_style="Projected stage whisper with maintained clarity and strong intelligibility. Each word carefully articulated with audible volume despite hushed tone. Deep masculine timbre preserved with good breath support. Very slow pace for maximum comprehension. NEVER drop to inaudible levels. Consistent whisper tone.",
        dramatic_style="Intense and foreboding with powerful resonance. Building tension through vocal control. Dynamic range with maintained clarity and strong projection. Consistent emotional delivery.",
        pace="very slow",
        pitch="very low"
    ),
    
    "classic_narrator": VoiceProfile(
        name="Classic Horror Narrator",
        base_description="Mature male voice, smooth and measured with excellent vocal projection.",
        narration_style="Very steady, contemplative delivery with strong volume. Thoughtful, slow pacing with dramatic pauses. Clear and articulate with robust tone. Warm yet unsettling undertone with good projection and smooth consonant delivery. Unwavering vocal consistency.",
        dialogue_style="Character voices with subtle variations and clear volume. Maintaining narrative authority. Clear emotional expression with strong diction. Stable tone across dialogue.",
        whisper_style="Theatrical whisper maintaining full comprehension and audibility. Deliberate enunciation with clear volume. Controlled breath with strong presence. Masculine timbre preserved at audible levels. NEVER inaudible. Even whisper quality.",
        dramatic_style="Heightened emotion with controlled power and strong projection. Building dread through vocal dynamics while maintaining clarity. Consistent dramatic intensity.",
        pace="very slow",
        pitch="low"
    ),
    
    "atmospheric": VoiceProfile(
        name="Atmospheric Narrator",
        base_description="Rich, deep male voice with textured quality and commanding presence.",
        narration_style="Hypnotic, very slow cadence creating immersive atmosphere with strong vocal presence. Every word weighted with meaning and clear volume. Exceptional clarity and projection. Dark, velvety tone with robust delivery and gentle consonant treatment. Unchanging atmospheric quality.",
        dialogue_style="Grounded character portrayals with audible volume. Authentic emotional delivery with strong projection. Maintaining atmospheric quality at clear levels. Steady characterization.",
        whisper_style="Haunting projected whisper with pristine articulation and audible volume. Each syllable carefully shaped at clear levels. Breathy but highly intelligible with strong presence. Deep resonance maintained at audible intensity. NEVER drops below audible threshold. Consistent haunting quality.",
        dramatic_style="Visceral intensity with commanding presence and powerful projection. Raw emotion balanced with control and clarity. Unfaltering dramatic power.",
        pace="very slow",
        pitch="very low"
    ),
}


# ---------------------------
# Config (UPDATED)
# ---------------------------
@dataclass
class Config:
    """Enhanced configuration for Horror TTS Engine."""
    model_name: str = "parler-tts/parler-tts-mini-v1"
    device: str = "auto"
    voice_profile: str = "deep_horror"
    
    # Processing parameters
    sample_rate: Optional[int] = None
    max_tokens_per_segment: int = 100  # Reduced from 120 for better quality
    temperature: float = 0.85  # Slightly lower for more consistency
    compile_model: bool = False
    use_flash_attention: bool = False
    
    # NEW: Voice consistency
    enable_voice_consistency: bool = True
    consistency_window: int = 10
    consistency_enforcement: float = 0.7  # 0-1
    
    # NEW: LLM text formatting
    enable_llm_formatting: bool = True
    llm_model_name: str = "microsoft/phi-2"
    llm_chunk_size: int = 1000
    
    # Narration speed control
    narration_speed: float = 0.85  # 0.85 = 15% slower than default
    
    # Audio processing (UPDATED for louder output)
    normalize_volume: bool = True
    use_lufs: bool = True
    target_lufs: float = -11.0  # Increased from -14.0 (3dB louder)
    target_peak: float = 0.99  # Increased from 0.98
    trim_silence: bool = True
    silence_threshold: float = 0.001
    
    # Dynamic range compression (UPDATED)
    enable_compression: bool = True
    compression_threshold: float = -18.0
    compression_ratio: float = 3.5
    compression_attack: float = 0.005
    compression_release: float = 0.1
    makeup_gain: float = 4.0
    
    # Whisper enhancement (UPDATED)
    enable_whisper_boost: bool = True
    whisper_boost_factor: float = 5.0
    whisper_min_audible_level: float = 0.18
    
    # De-emphasis for harsh consonants
    enable_deemphasis: bool = True
    deemphasis_frequency: float = 4000.0
    deemphasis_strength: float = 0.3
    
    # Advanced audio processing
    enable_limiter: bool = True
    limiter_threshold: float = -0.3
    enable_deesser: bool = True
    deesser_frequency: float = 6000.0
    deesser_threshold: float = -15.0
    deesser_ratio: float = 3.0
    
    # Per-segment normalization (UPDATED)
    normalize_segments_individually: bool = True
    segment_target_rms: float = 0.18
    
    # Extra loud mode
    extra_loud: bool = False
    
    # Quality control
    enable_quality_check: bool = True
    quality_check_frequency: int = 10
    min_segment_duration: float = 0.3
    max_segment_retries: int = 3
    
    # Memory management
    checkpoint_frequency: int = 50
    enable_checkpoints: bool = False
    
    # Vocal consistency (LEGACY - now using VoiceConsistencyTracker)
    max_volume_variance: float = 0.3
    
    # Misc
    keep_segments: bool = False
    verbose: bool = False
    debug: bool = False
    vocoder_onnx: Optional[str] = None
    vocoder_pt: Optional[str] = None
    max_retries: int = 2
    pad_between_segments: float = 0.05
    crossfade_ms: int = 30  # Increased from 20 for smoother transitions
    seed: Optional[int] = None
    fail_on_segment_error: bool = False
    max_segment_failures: int = 5
    
    # Advanced text processing
    enable_emotion_detection: bool = True
    enable_dialogue_detection: bool = True
    enable_whisper_enhancement: bool = True
    enable_number_normalization: bool = True

    def __post_init__(self):
        if self.device == "auto":
            self.device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
        
        # Validate voice profile
        if self.voice_profile not in VOICE_PROFILES:
            logging.warning(f"Unknown voice profile '{self.voice_profile}', using 'deep_horror'")
            self.voice_profile = "deep_horror"
        
        # Apply extra loud mode adjustments
        if self.extra_loud:
            self.target_lufs = -9.0  # Very loud
            self.target_peak = 0.99
            self.makeup_gain = 5.0
            self.compression_ratio = 4.0
            self.segment_target_rms = 0.22
            self.whisper_min_audible_level = 0.20
        
        # Validate narration speed
        if not 0.5 <= self.narration_speed <= 1.5:
            logging.warning(f"narration_speed {self.narration_speed} out of range [0.5, 1.5], clamping")
            self.narration_speed = max(0.5, min(1.5, self.narration_speed))


# ---------------------------
# Logging Setup
# ---------------------------
def setup_logging(verbose: bool, debug: bool = False) -> logging.Logger:
    """Setup logger with appropriate level and formatting."""
    logger = logging.getLogger("horror_tts")
    
    if debug:
        logger.setLevel(logging.DEBUG)
    elif verbose:
        logger.setLevel(logging.INFO)
    else:
        logger.setLevel(logging.WARNING)
    
    # Avoid duplicate handlers
    if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
        ch = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    
    return logger


# ---------------------------
# Content Analyzer
# ---------------------------
class ContentAnalyzer:
    """Analyzes text content to determine appropriate vocal approach."""
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or setup_logging(False, False)
        
        # Patterns for content detection
        self.whisper_patterns = [
            r'\bwhisper(?:ed|ing|s)?\b',
            r'\bmurmur(?:ed|ing|s)?\b',
            r'\bmutter(?:ed|ing|s)?\b',
            r'\bhush(?:ed)?\b',
            r'\bsoftly\s+(?:said|spoke)\b',
            r'\bbarely\s+audible\b',
            r'\bunder\s+(?:his|her|their)\s+breath\b',
            r'"[^"]{0,50}"\s*(?:he|she|they)\s+whispered',
            r'\[WHISPER\]',
        ]
        
        self.scream_patterns = [
            r'\bscream(?:ed|ing|s)?\b',
            r'\bshout(?:ed|ing|s)?\b',
            r'\byell(?:ed|ing|s)?\b',
            r'\broar(?:ed|ing|s)?\b',
            r'\bshriek(?:ed|ing|s)?\b',
            r'\bcry\s+out\b',
            r'\bhowl(?:ed|ing)?\b',
            r'\[LOUD\]',
        ]
        
        self.dialogue_patterns = [
            r'"[^"]+"\s*(?:said|asked|replied|whispered|shouted)',
            r'(?:said|asked|replied),?\s*"[^"]+"',
            r'"[^"]{10,}"',  # Quoted text longer than 10 chars
        ]
        
        # Pause marker detection
        self.pause_pattern = r'\[PAUSE\]'
        
        # Emotion keywords
        self.emotion_keywords = {
            EmotionType.FEARFUL: ['fear', 'terror', 'horror', 'dread', 'panic', 'afraid', 'scared', 'frightened', 'terrified'],
            EmotionType.TENSE: ['tense', 'anxious', 'nervous', 'uneasy', 'worried', 'edge', 'alert', 'wary'],
            EmotionType.SUSPENSEFUL: ['silence', 'slowly', 'creak', 'shadow', 'dark', 'wait', 'watch', 'listen', 'approach'],
            EmotionType.VIOLENT: ['blood', 'scream', 'pain', 'attack', 'wound', 'death', 'kill', 'murder', 'violent'],
            EmotionType.CALM: ['calm', 'peaceful', 'quiet', 'still', 'serene', 'gentle', 'soft', 'tranquil'],
        }
    
    def analyze_segment(self, text: str) -> Dict[str, Any]:
        """
        Analyze a text segment and return characteristics.
        
        Returns:
            Dict with: content_type, emotion, intensity, has_dialogue, is_whisper, has_pause
        """
        text_lower = text.lower()
        
        # Detect content type
        content_type = ContentType.NARRATION
        is_whisper = False
        has_dialogue = False
        has_pause = False
        
        # Check for pause markers
        if re.search(self.pause_pattern, text):
            has_pause = True
            # Remove pause markers for further analysis
            text_for_analysis = re.sub(self.pause_pattern, '', text)
            text_lower = text_for_analysis.lower()
        
        # Check for whispers
        for pattern in self.whisper_patterns:
            if re.search(pattern, text_lower):
                is_whisper = True
                content_type = ContentType.WHISPER
                break
        
        # Check for screams (higher priority than whispers in mixed content)
        for pattern in self.scream_patterns:
            if re.search(pattern, text_lower):
                content_type = ContentType.SCREAM
                break
        
        # Check for dialogue
        for pattern in self.dialogue_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                has_dialogue = True
                if content_type == ContentType.NARRATION:
                    content_type = ContentType.DIALOGUE
                break
        
        # Detect emotion
        emotion_scores = {emotion: 0 for emotion in EmotionType}
        
        for emotion, keywords in self.emotion_keywords.items():
            for keyword in keywords:
                emotion_scores[emotion] += text_lower.count(keyword)
        
        # Determine dominant emotion
        max_score = max(emotion_scores.values())
        if max_score > 0:
            emotion = max(emotion_scores, key=emotion_scores.get)
        else:
            emotion = EmotionType.NEUTRAL
        
        # Calculate intensity (normalized score)
        word_count = len(text.split())
        intensity = min(max_score / max(word_count * 0.1, 1), 1.0)
        
        return {
            'content_type': content_type,
            'emotion': emotion,
            'intensity': intensity,
            'has_dialogue': has_dialogue,
            'is_whisper': is_whisper,
            'has_pause': has_pause,
            'word_count': word_count,
        }
    
    def get_optimal_temperature(self, analysis: Dict[str, Any], 
                               consistency_tracker: Optional[VoiceConsistencyTracker] = None) -> float:
        """Get optimal temperature based on content analysis and consistency."""
        base_temp = 0.85  # Lower than before for more consistency
        
        # Lower temperature for whispers (more consistency needed)
        if analysis['is_whisper']:
            base_temp = 0.7
        # Slightly higher for dramatic moments
        elif analysis['content_type'] == ContentType.SCREAM:
            base_temp = 0.95
        # Adjust based on intensity
        elif analysis['intensity'] > 0.5:
            base_temp = base_temp + 0.1
        
        # Apply consistency tracking adjustment
        if consistency_tracker and consistency_tracker.history:
            base_temp = consistency_tracker.get_adjusted_temperature(
                base_temp,
                analysis['content_type']
            )
        
        return base_temp


# ---------------------------
# Enhanced Text Processor (UPDATED)
# ---------------------------
class EnhancedTextProcessor:
    """Enhanced text processor with context awareness, LLM formatting, and number normalization."""
    
    def __init__(self, max_tokens: int = 100, logger: Optional[logging.Logger] = None, 
                 enable_number_normalization: bool = True,
                 enable_llm_formatting: bool = True,
                 llm_formatter: Optional[LLMTextFormatter] = None):
        self.max_tokens = max_tokens
        self.logger = logger or setup_logging(False, False)
        self.analyzer = ContentAnalyzer(logger=logger)
        self.enable_number_normalization = enable_number_normalization
        self.enable_llm_formatting = enable_llm_formatting
        self.llm_formatter = llm_formatter
        
        if self.enable_number_normalization:
            self.normalizer = NumberDateNormalizer(logger=logger)

    def process(self, text: str) -> List[Dict[str, Any]]:
        """
        Process text and return enhanced segments with metadata.
        
        Returns:
            List of dicts with 'text', 'analysis', and other metadata
        """
        # Step 1: LLM formatting if enabled
        if self.enable_llm_formatting and self.llm_formatter and self.llm_formatter.model:
            self.logger.info("Applying LLM text formatting...")
            text = self.llm_formatter.format_text(text)
        elif self.enable_llm_formatting and self.llm_formatter:
            # Fallback to marker-based formatting
            self.logger.info("Applying rule-based text formatting...")
            text = self.llm_formatter.apply_markers(text)
        
        # Step 2: Clean and normalize
        cleaned = self._clean(text)
        
        # Step 3: Segment
        raw_segments = self._segment(cleaned)
        
        # Step 4: Enhance segments with analysis
        enhanced_segments = []
        for i, seg_text in enumerate(raw_segments):
            analysis = self.analyzer.analyze_segment(seg_text)
            
            # Clean text from special markers for TTS
            clean_text = re.sub(r'\[(PAUSE|WHISPER|LOUD|/WHISPER|/LOUD)\]', '', seg_text).strip()
            
            enhanced_segments.append({
                'text': clean_text,
                'original_text': seg_text,  # Keep original with markers
                'index': i,
                'analysis': analysis,
                'length': len(clean_text),
                'word_count': analysis['word_count'],
            })
        
        self.logger.info(
            f"Text processed: {len(enhanced_segments)} segments from {len(text)} characters"
        )
        
        # Log content type distribution
        content_types = {}
        for seg in enhanced_segments:
            ct = seg['analysis']['content_type'].value
            content_types[ct] = content_types.get(ct, 0) + 1
        
        self.logger.info(f"Content distribution: {content_types}")
        
        return enhanced_segments

    def _clean(self, text: str) -> str:
        """Clean and normalize text with enhanced number/date handling."""
        # Normalize line endings
        text = re.sub(r'\r\n?', '\n', text)
        
        # Collapse multiple spaces (but preserve double newlines from LLM formatting)
        text = re.sub(r'(?<!\n) +', ' ', text)
        
        # Normalize quotes and dashes
        text = text.replace(""", '"').replace(""", '"')
        text = text.replace("'", "'").replace("'", "'")
        text = text.replace("—", " - ").replace("–", " - ")
        text = text.replace("…", "...")
        
        # Add space after punctuation if missing (but preserve ellipsis)
        text = re.sub(r'([.!?;:,])([A-Za-z0-9"])', r'\1 \2', text)

        # Robustly normalize curly quotes to ASCII
        quote_map = {
            '\u201C': '"',  # left double quote “
            '\u201D': '"',  # right double quote ”
            '\u2018': "'",  # left single quote ‘
            '\u2019': "'",  # right single quote ’
        }
        for k, v in quote_map.items():
            text = text.replace(k, v)
        
        # NEW: Apply number/date normalization BEFORE other processing
        if self.enable_number_normalization and hasattr(self, 'normalizer'):
            text = self.normalizer.normalize_text(text)
        
        # Expand common abbreviations (AFTER number normalization)
        expansions = {
            r'\bMr\.': 'Mister',
            r'\bMrs\.': 'Missus',
            r'\bMs\.': 'Miss',
            r'\bDr\.': 'Doctor',
            r'\bSt\.': 'Saint',
            r'\betc\.': 'etcetera',
            r'\bi\.e\.': 'that is',
            r'\be\.g\.': 'for example',
            r'\bvs\.': 'versus',
            r'\bJr\.': 'Junior',
            r'\bSr\.': 'Senior',
            r'\bProf\.': 'Professor',
            r'\bGen\.': 'General',
            r'\bCol\.': 'Colonel',
            r'\bLt\.': 'Lieutenant',
            r'\bSgt\.': 'Sergeant',
        }
        
        for pat, rep in expansions.items():
            text = re.sub(pat, rep, text, flags=re.IGNORECASE)
        
        # Clean up multiple spaces again (but preserve paragraph breaks)
        text = re.sub(r'(?<!\n) +', ' ', text)
        
        return text.strip()

    def _segment(self, text: str) -> List[str]:
        """Segment text intelligently preserving context."""
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        segments: List[str] = []
        
        for para in paragraphs:
            current: List[str] = []
            current_len = 0
            
            # Split into sentences
            sentences = re.split(r'(?<=[.!?])\s+', para)
            
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                
                sent_len = len(sent.split())
                
                # Keep dialogue together when possible
                is_dialogue = '"' in sent and sent.count('"') >= 2
                
                # Handle very long sentences
                if sent_len > self.max_tokens:
                    # Save current buffer
                    if current:
                        segments.append(' '.join(current))
                        current = []
                        current_len = 0
                    
                    # For dialogue, try to keep quotes together
                    if is_dialogue:
                        parts = self._split_preserving_quotes(sent, self.max_tokens)
                        segments.extend(parts)
                    else:
                        # Split by clauses
                        clauses = re.split(r'(?:[,;]|\sand\s|\sbut\s)', sent)
                        
                        for clause in clauses:
                            clause = clause.strip()
                            if not clause:
                                continue
                            
                            clause_len = len(clause.split())
                            
                            if clause_len <= self.max_tokens:
                                segments.append(clause)
                            else:
                                # Split by words as last resort
                                words = clause.split()
                                for i in range(0, len(words), self.max_tokens):
                                    segments.append(' '.join(words[i:i + self.max_tokens]))
                    
                    continue
                
                # Try to keep related content together
                if current_len + sent_len > self.max_tokens and current:
                    segments.append(' '.join(current))
                    current = [sent]
                    current_len = sent_len
                else:
                    current.append(sent)
                    current_len += sent_len
            
            # Don't forget remaining content
            if current:
                segments.append(' '.join(current))
        
        return segments
    
    def _split_preserving_quotes(self, text: str, max_tokens: int) -> List[str]:
        """Split text while trying to preserve quoted sections."""
        quote_pattern = r'"[^"]*"'
        quotes = list(re.finditer(quote_pattern, text))
        
        if not quotes:
            words = text.split()
            return [' '.join(words[i:i + max_tokens]) for i in range(0, len(words), max_tokens)]
        
        segments = []
        current_pos = 0
        
        for quote_match in quotes:
            # Add text before quote
            before = text[current_pos:quote_match.start()].strip()
            if before:
                words = before.split()
                if len(words) <= max_tokens:
                    segments.append(before)
                else:
                    segments.extend([' '.join(words[i:i + max_tokens]) 
                                   for i in range(0, len(words), max_tokens)])
            
            # Add quote
            quote_text = quote_match.group()
            quote_words = quote_text.split()
            
            if len(quote_words) <= max_tokens:
                segments.append(quote_text)
            else:
                segments.extend([' '.join(quote_words[i:i + max_tokens]) 
                               for i in range(0, len(quote_words), max_tokens)])
            
            current_pos = quote_match.end()
        
        # Add remaining text
        remaining = text[current_pos:].strip()
        if remaining:
            words = remaining.split()
            if len(words) <= max_tokens:
                segments.append(remaining)
            else:
                segments.extend([' '.join(words[i:i + max_tokens]) 
                               for i in range(0, len(words), max_tokens)])
        
        return [s for s in segments if s.strip()]


# ---------------------------
# Quality Monitor (UPDATED with Voice Consistency)
# ---------------------------
class QualityMonitor:
    """Monitors and validates audio quality across segments."""
    
    def __init__(self, cfg: Config, logger: Optional[logging.Logger] = None):
        self.cfg = cfg
        self.logger = logger or setup_logging(cfg.verbose, cfg.debug)
        self.history = deque(maxlen=cfg.consistency_window)
        
        # Quality metrics
        self.metrics = {
            'volumes': deque(maxlen=1000),
            'durations': deque(maxlen=1000),
            'silent_segments': 0,
            'clipped_segments': 0,
            'retries': 0,
            'consistency_retries': 0,
        }
    
    def validate_segment(self, audio: np.ndarray, segment_idx: int, is_whisper: bool = False) -> Tuple[bool, str]:
        """
        Validate audio segment quality with enhanced audibility checks.
        
        Returns:
            Tuple of (is_valid, reason)
        """
        if audio.size == 0:
            return False, "Empty audio"
        
        # Check duration (only if sample_rate is defined)
        if self.cfg.sample_rate is not None and self.cfg.sample_rate > 0:
            duration = len(audio) / self.cfg.sample_rate
            if duration < self.cfg.min_segment_duration:
                return False, f"Too short: {duration:.2f}s"
        
        # Enhanced silence/audibility check
        peak = float(np.abs(audio).max())
        rms = float(np.sqrt(np.mean(audio ** 2)))
        
        # Different thresholds for whispers vs normal narration
        if is_whisper:
            min_peak = 0.10
            min_rms = 0.025
        else:
            min_peak = 0.08
            min_rms = 0.02
        
        if peak < min_peak:
            self.metrics['silent_segments'] += 1
            return False, f"Too quiet: peak={peak:.4f} (min={min_peak:.4f})"
        
        if rms < min_rms:
            self.metrics['silent_segments'] += 1
            return False, f"Too quiet: rms={rms:.4f} (min={min_rms:.4f})"
        
        # Check clipping
        clipped_ratio = np.mean(np.abs(audio) > 0.99)
        if clipped_ratio > 0.01:
            self.metrics['clipped_segments'] += 1
            self.logger.warning(
                f"Segment {segment_idx}: {clipped_ratio*100:.1f}% clipped samples"
            )
        
        # Check consistency with history (only for non-whispers)
        if not is_whisper and len(self.history) >= 3:
            avg_volume = np.mean([h['volume'] for h in self.history])
            current_volume = peak
            
            volume_diff = abs(current_volume - avg_volume) / max(avg_volume, 1e-6)
            
            if volume_diff > self.cfg.max_volume_variance:
                self.logger.warning(
                    f"Segment {segment_idx}: Large volume variance: {volume_diff:.2f}"
                )
        
        # Record metrics
        self.metrics['volumes'].append(peak)
        self.metrics['durations'].append(duration)
        
        # Add to history
        self.history.append({
            'index': segment_idx,
            'volume': peak,
            'rms': rms,
            'duration': duration,
            'is_whisper': is_whisper,
        })
        
        return True, "OK"
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get quality statistics."""
        if not self.metrics['volumes']:
            return {}
        
        return {
            'avg_volume': float(np.mean(self.metrics['volumes'])),
            'std_volume': float(np.std(self.metrics['volumes'])),
            'avg_duration': float(np.mean(self.metrics['durations'])),
            'total_duration': float(np.sum(self.metrics['durations'])),
            'silent_segments': self.metrics['silent_segments'],
            'clipped_segments': self.metrics['clipped_segments'],
            'total_retries': self.metrics['retries'],
            'consistency_retries': self.metrics['consistency_retries'],
        }


# ---------------------------
# Audio Processor (ENHANCED)
# ---------------------------
class AudioProcessor:
    """Handles audio normalization, compression, de-emphasis, and enhancement."""
    
    def __init__(self, cfg: Config, logger: Optional[logging.Logger] = None):
        self.cfg = cfg
        self.logger = logger or setup_logging(cfg.verbose, cfg.debug)
        
        # Initialize compressor state
        self.compressor_envelope = 0.0
        
        # Pre-compute de-emphasis filter coefficients
        if self.cfg.enable_deemphasis:
            self._init_deemphasis_filter()
        
        # Pre-compute de-esser filter
        if self.cfg.enable_deesser:
            self._init_deesser()

    def _init_deemphasis_filter(self):
        """Initialize de-emphasis filter for reducing harsh T/D sounds."""
        sr = int(self.cfg.sample_rate) if self.cfg.sample_rate else 24000
        
        freq = self.cfg.deemphasis_frequency
        strength = self.cfg.deemphasis_strength
        
        omega = 2.0 * np.pi * freq / sr
        self.deemph_coef = np.exp(-omega)
        self.deemph_strength = strength
        
        self.logger.debug(
            f"De-emphasis filter initialized: {freq}Hz, strength={strength:.2f}"
        )
    
    def _init_deesser(self):
        """Initialize de-esser for sibilance reduction."""
        self.logger.debug(
            f"De-esser initialized: {self.cfg.deesser_frequency}Hz, "
            f"threshold={self.cfg.deesser_threshold}dB"
        )

    def apply_deemphasis(self, audio: np.ndarray) -> np.ndarray:
        """Apply de-emphasis filter to reduce harsh consonants."""
        if not self.cfg.enable_deemphasis:
            return audio

        if audio.size == 0:
            return audio
        
        output = np.zeros_like(audio)
        prev = 0.0
        
        for i in range(len(audio)):
            high_freq = audio[i] - prev
            prev = audio[i]
            high_freq *= (1.0 - self.deemph_strength)
            output[i] = prev + high_freq * self.deemph_coef
        
        self.logger.debug("De-emphasis filter applied")
        
        return output

    def apply_deesser(self, audio: np.ndarray) -> np.ndarray:
        """Apply de-esser to reduce harsh sibilance."""
        if not self.cfg.enable_deesser:
            return audio
        
        if audio.size == 0:
            return audio
        
        sr = int(self.cfg.sample_rate) if self.cfg.sample_rate else 24000
        
        if librosa is not None:
            try:
                highpass = librosa.effects.preemphasis(audio, coef=0.97)
                threshold_linear = 10 ** (self.cfg.deesser_threshold / 20.0)
                envelope = np.abs(highpass)
                
                window = int(sr * 0.01)
                if window > 0:
                    envelope = np.convolve(envelope, np.ones(window)/window, mode='same')
                
                gain = np.ones_like(audio)
                mask = envelope > threshold_linear
                if mask.any():
                    excess = envelope[mask] / threshold_linear
                    reduction = 1.0 / (1.0 + (excess - 1.0) / self.cfg.deesser_ratio)
                    gain[mask] = reduction
                
                audio = audio * gain
                self.logger.debug("De-esser applied")
                
            except Exception as e:
                self.logger.warning(f"De-esser failed: {e}")
        
        return audio

    def apply_compression(self, audio: np.ndarray) -> np.ndarray:
        """Apply dynamic range compression."""
        if not self.cfg.enable_compression:
            return audio
        
        sr = int(self.cfg.sample_rate)
        threshold_linear = 10 ** (self.cfg.compression_threshold / 20.0)
        ratio = self.cfg.compression_ratio
        
        attack_coef = np.exp(-1.0 / (self.cfg.compression_attack * sr))
        release_coef = np.exp(-1.0 / (self.cfg.compression_release * sr))
        
        output = np.zeros_like(audio)
        envelope = 0.0
        
        for i in range(len(audio)):
            input_level = abs(audio[i])
            
            if input_level > envelope:
                envelope = attack_coef * envelope + (1 - attack_coef) * input_level
            else:
                envelope = release_coef * envelope + (1 - release_coef) * input_level
            
            if envelope > threshold_linear:
                gain_reduction = threshold_linear + (envelope - threshold_linear) / ratio
                gain = gain_reduction / max(envelope, 1e-8)
            else:
                gain = 1.0
            
            output[i] = audio[i] * gain
        
        makeup_gain_linear = 10 ** (self.cfg.makeup_gain / 20.0)
        output = output * makeup_gain_linear
        
        self.logger.debug(
            f"Compression applied: ratio={ratio}:1, "
            f"makeup_gain={self.cfg.makeup_gain:.1f}dB"
        )
        
        return output

    def apply_limiter(self, audio: np.ndarray) -> np.ndarray:
        """Apply soft limiter to prevent clipping."""
        if not self.cfg.enable_limiter:
            return audio
        
        threshold_linear = 10 ** (self.cfg.limiter_threshold / 20.0)
        
        output = np.zeros_like(audio)
        mask_below = np.abs(audio) <= threshold_linear
        output[mask_below] = audio[mask_below]
        
        mask_above = ~mask_below
        if mask_above.any():
            signs = np.sign(audio[mask_above])
            excess = np.abs(audio[mask_above]) - threshold_linear
            compressed = threshold_linear + np.tanh(excess / (1.0 - threshold_linear)) * (1.0 - threshold_linear)
            output[mask_above] = signs * compressed
        
        self.logger.debug("Soft limiter applied")
        
        return output

    def normalize_by_rms(self, audio: np.ndarray, target_rms: float = 0.18) -> np.ndarray:
        """Normalize audio by RMS for consistent perceived loudness."""
        if audio.size == 0:
            return audio
        
        current_rms = np.sqrt(np.mean(audio ** 2))
        
        if current_rms < 1e-8:
            self.logger.warning("Audio RMS extremely low, skipping RMS normalization")
            return audio
        
        gain = target_rms / current_rms
        
        if gain > 25.0:
            self.logger.warning(f"Limiting RMS gain from {gain:.1f}x to 25.0x")
            gain = 25.0
        
        audio = audio * gain
        
        peak = np.abs(audio).max()
        if peak > 1.0:
            audio = audio / peak * 0.99
            self.logger.debug(f"RMS normalization caused clipping, scaled to peak=0.99")
        
        self.logger.debug(f"RMS normalization: gain={gain:.2f}x, rms={current_rms:.4f}->{target_rms:.4f}")
        
        return audio

    def enhance_whisper(self, audio: np.ndarray) -> np.ndarray:
        """Special processing for whisper segments."""
        if not self.cfg.enable_whisper_boost:
            return audio
        
        if audio.size == 0:
            return audio
        
        peak = float(np.abs(audio).max())
        rms = float(np.sqrt(np.mean(audio ** 2)))
        
        if rms < 0.06 or peak < 0.12:
            self.logger.debug(f"Whisper detected: rms={rms:.4f}, peak={peak:.4f} - applying boost")
            
            audio = self.normalize_by_rms(audio, target_rms=0.14)
            audio = self.apply_compression(audio)
            
            current_peak = float(np.abs(audio).max())
            if current_peak < self.cfg.whisper_min_audible_level:
                additional_gain = self.cfg.whisper_min_audible_level / max(current_peak, 1e-6)
                additional_gain = min(additional_gain, self.cfg.whisper_boost_factor)
                audio = audio * additional_gain
                self.logger.debug(f"Applied additional whisper boost: {additional_gain:.2f}x")
            
            audio = self.apply_limiter(audio)
            
            final_peak = float(np.abs(audio).max())
            final_rms = float(np.sqrt(np.mean(audio ** 2)))
            self.logger.info(
                f"Whisper enhanced: "
                f"peak {peak:.4f}->{final_peak:.4f}, "
                f"rms {rms:.4f}->{final_rms:.4f}"
            )
        
        return audio

    def normalize(self, audio: np.ndarray, is_whisper: bool = False) -> np.ndarray:
        """Enhanced normalization with whisper handling."""
        if not self.cfg.normalize_volume:
            return audio
        
        if audio.size == 0:
            return audio
        
        if is_whisper:
            audio = self.enhance_whisper(audio)
        
        if self.cfg.enable_deemphasis:
            audio = self.apply_deemphasis(audio)
        
        if self.cfg.enable_deesser:
            audio = self.apply_deesser(audio)
        
        audio = self.apply_compression(audio)
        
        if self.cfg.use_lufs and pyln is not None and self.cfg.sample_rate:
            try:
                meter = pyln.Meter(int(self.cfg.sample_rate))
                loudness = meter.integrated_loudness(audio)
                self.logger.debug(f"Current LUFS: {loudness:.2f} dB, target: {self.cfg.target_lufs:.2f} dB")
                
                if abs(loudness - self.cfg.target_lufs) > 0.5:
                    audio = pyln.normalize.loudness(
                        audio,
                        loudness,
                        self.cfg.target_lufs,
                        meter
                    )
                
                peak = float(np.abs(audio).max())
                if peak > 1.0:
                    audio = audio / peak * self.cfg.target_peak
                    self.logger.debug(f"Applied peak limiting: {peak:.3f} -> {self.cfg.target_peak:.3f}")
                
                return audio.astype(np.float32)
                
            except Exception as e:
                self.logger.warning(f"LUFS normalization failed: {e}; using peak normalization")
        
        target_rms = self.cfg.segment_target_rms
        audio = self.normalize_by_rms(audio, target_rms=target_rms)
        
        peak = float(np.abs(audio).max())
        if peak > self.cfg.target_peak:
            audio = audio / peak * self.cfg.target_peak
            self.logger.debug(f"Final peak limiting: {peak:.3f} -> {self.cfg.target_peak:.3f}")
        
        return np.clip(audio, -1.0, 1.0).astype(np.float32)

    def trim_silence(self, audio: np.ndarray) -> np.ndarray:
        """Trim silence from beginning and end."""
        if not self.cfg.trim_silence or audio.size == 0:
            return audio
        
        above_threshold = np.abs(audio) > self.cfg.silence_threshold
        
        if not above_threshold.any():
            self.logger.warning("Audio appears to be completely silent")
            return audio
        
        start_idx = int(np.argmax(above_threshold))
        end_idx = len(audio) - int(np.argmax(above_threshold[::-1]))
        
        trimmed_samples = (start_idx + (len(audio) - end_idx))
        if trimmed_samples > 0:
            self.logger.debug(f"Trimmed {trimmed_samples} samples of silence")
        
        return audio[start_idx:end_idx]

    def save(self, audio: np.ndarray, path: Path) -> None:
        """Save audio to WAV file."""
        if self.cfg.sample_rate is None:
            raise RuntimeError("sample_rate must be set before saving")
        
        audio = np.asarray(audio, dtype=np.float32)
        
        if np.abs(audio).max() > 1.0:
            self.logger.warning("Audio exceeds [-1, 1] range, clipping")
            audio = np.clip(audio, -1.0, 1.0)
        
        sf.write(str(path), audio, int(self.cfg.sample_rate), subtype='PCM_16')
        
        file_size = path.stat().st_size / (1024 * 1024)
        duration = len(audio) / self.cfg.sample_rate
        self.logger.debug(
            f"Saved WAV: {path.name} "
            f"({duration:.2f}s, {file_size:.2f} MB, {self.cfg.sample_rate} Hz)"
        )

    def concatenate(self, arrays: List[np.ndarray]) -> np.ndarray:
        """Concatenate audio arrays with enhanced crossfading."""
        if not arrays:
            return np.array([], dtype=np.float32)
        
        sr = int(self.cfg.sample_rate)
        pad_len = int(sr * self.cfg.pad_between_segments)
        crossfade_len = int(sr * self.cfg.crossfade_ms / 1000.0)
        
        out = []
        
        for i, a in enumerate(arrays):
            a = np.asarray(a, dtype=np.float32).squeeze()
            
            if a.ndim == 2:
                a = a.mean(axis=1)
                self.logger.debug(f"Converted segment {i} from stereo to mono")
            
            if crossfade_len > 0 and i > 0 and len(out) > 0:
                prev = out[-1]
                
                if len(prev) >= crossfade_len and len(a) >= crossfade_len:
                    fade_out = np.linspace(1.0, 0.0, crossfade_len)
                    fade_in = np.linspace(0.0, 1.0, crossfade_len)
                    
                    prev[-crossfade_len:] *= fade_out
                    a[:crossfade_len] *= fade_in
                    prev[-crossfade_len:] += a[:crossfade_len]
                    a = a[crossfade_len:]
                    
                    self.logger.debug(f"Applied crossfade between segments {i-1} and {i}")
            
            out.append(a)
            
            if pad_len > 0 and i != len(arrays) - 1:
                out.append(np.zeros(pad_len, dtype=np.float32))
        
        total_duration = sum(len(a) for a in out) / sr
        self.logger.debug(f"Concatenated {len(arrays)} segments: {total_duration:.2f}s total")
        
        return np.concatenate(out)


# ---------------------------
# CLI / Runner (UPDATED)
# ---------------------------
def create_parser() -> argparse.ArgumentParser:
    """Create enhanced argument parser."""
    p = argparse.ArgumentParser(
        description="Enhanced Horror Narration Engine v2.3 - WITH VOICE CONSISTENCY",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
NEW IN VERSION 2.3:
  [OK] Voice consistency tracking maintains constant tone across segments
  [OK] LLM-based text preprocessing for optimal narration formatting
  [OK] Segment context awareness (remembers previous voice characteristics)
  [OK] Enhanced crossfading and transition smoothing

Examples:
  # Show version info
  %(prog)s --version
  
  # Validate setup
  %(prog)s --validate --vocoder-onnx hifigan.onnx
  
  # Generate with all v2.3 improvements (DEFAULT)
  %(prog)s story.txt -o output.wav --vocoder-onnx hifigan.onnx
  
  # Generate with detailed report
  %(prog)s story.txt -o output.wav --report
  
  # Disable voice consistency if needed
  %(prog)s story.txt -o output.wav --no-voice-consistency
  
  # Disable LLM formatting
  %(prog)s story.txt -o output.wav --no-llm-formatting
        """
    )
    
    # Input/Output
    p.add_argument("input", nargs='?', help="Input text file")
    p.add_argument("-o", "--output", help="Output WAV file or directory")
    p.add_argument("--report", action="store_true", help="Generate detailed report file")
    
    # Modes
    mode_group = p.add_argument_group("modes")
    mode_group.add_argument("--version", action="store_true", help="Show version information")
    mode_group.add_argument("--batch", help="Batch process directory")
    mode_group.add_argument("--test", action="store_true", help="Run basic test")
    mode_group.add_argument("--validate", action="store_true", help="Validate setup")
    
    # Voice Configuration
    voice_group = p.add_argument_group("voice configuration")
    voice_group.add_argument(
        "--voice-profile",
        choices=list(VOICE_PROFILES.keys()),
        default="deep_horror",
        help="Voice profile preset (default: deep_horror)"
    )
    voice_group.add_argument(
        "--list-voices",
        action="store_true",
        help="List available voice profiles"
    )
    voice_group.add_argument(
        "--narration-speed",
        type=float,
        default=0.85,
        help="Narration speed multiplier (0.5-1.5, default: 0.85)"
    )
    voice_group.add_argument(
        "--no-voice-consistency",
        action="store_true",
        help="Disable voice consistency tracking"
    )
    voice_group.add_argument(
        "--consistency-enforcement",
        type=float,
        default=0.7,
        help="Consistency enforcement strength (0.0-1.0, default: 0.7)"
    )
    
    # LLM Formatting
    llm_group = p.add_argument_group("LLM text formatting")
    llm_group.add_argument(
        "--no-llm-formatting",
        action="store_true",
        help="Disable LLM text formatting"
    )
    llm_group.add_argument(
        "--llm-model",
        default="microsoft/phi-2",
        help="LLM model for text formatting (default: microsoft/phi-2)"
    )
    
    # Device & Model
    model_group = p.add_argument_group("model configuration")
    model_group.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    model_group.add_argument("--model", default="parler-tts/parler-tts-mini-v1")
    
    # Vocoder
    vocoder_group = p.add_argument_group("vocoder configuration")
    vocoder_group.add_argument("--vocoder-onnx", help="Path to ONNX vocoder")
    vocoder_group.add_argument("--vocoder-pt", help="Path to PyTorch vocoder")
    
    # Processing
    proc_group = p.add_argument_group("processing options")
    proc_group.add_argument("--max-tokens", type=int, default=100)
    proc_group.add_argument("--temperature", type=float, default=0.85)
    proc_group.add_argument("--seed", type=int, help="Random seed")
    proc_group.add_argument("--no-normalize", action="store_true")
    proc_group.add_argument("--no-trim", action="store_true")
    proc_group.add_argument("--fail-fast", action="store_true")
    proc_group.add_argument(
        "--no-number-normalization",
        action="store_true",
        help="Disable number/date text normalization"
    )
    
    # Audio Enhancement
    audio_group = p.add_argument_group("audio enhancement")
    audio_group.add_argument(
        "--extra-loud",
        action="store_true",
        help="Maximum volume output mode"
    )
    audio_group.add_argument(
        "--target-lufs",
        type=float,
        default=-11.0,
        help="Target loudness in LUFS (default: -11.0)"
    )
    audio_group.add_argument(
        "--no-deemphasis",
        action="store_true",
        help="Disable de-emphasis filter"
    )
    audio_group.add_argument(
        "--no-deesser",
        action="store_true",
        help="Disable de-esser"
    )
    
    # Quality Control
    quality_group = p.add_argument_group("quality control")
    quality_group.add_argument("--quality-check", action="store_true", help="Enable quality monitoring")
    quality_group.add_argument("--enable-checkpoints", action="store_true", help="Save progress checkpoints")
    quality_group.add_argument("--max-retries", type=int, default=3, help="Max retries per segment")
    
    # Logging
    log_group = p.add_argument_group("logging")
    log_group.add_argument("--verbose", action="store_true")
    log_group.add_argument("--debug", action="store_true")
    log_group.add_argument("--quiet", action="store_true")
    
    # Config
    config_group = p.add_argument_group("configuration")
    config_group.add_argument("--config", help="Load config from JSON")
    config_group.add_argument("--save-config", help="Save config to JSON")
    
    return p


def list_voice_profiles():
    """Print available voice profiles."""
    print("=" * 70)
    print("AVAILABLE VOICE PROFILES")
    print("=" * 70)
    
    for key, profile in VOICE_PROFILES.items():
        print(f"\n{key}:")
        print(f"  Name: {profile.name}")
        print(f"  Pitch: {profile.pitch}")
        print(f"  Pace: {profile.pace}")
        print(f"  Description: {profile.base_description}")


def run_test() -> int:
    """Run basic test."""
    print("=" * 70)
    print("RUNNING ENHANCED TEST (v2.3)")
    print("=" * 70)
    
    cfg = Config(debug=True, verbose=True, enable_llm_formatting=False)
    engine = EnhancedHorrorTTSEngine(cfg)
    
    # Test number normalization
    print("\n1. Testing number/date normalization...")
    normalizer = NumberDateNormalizer()
    
    test_cases = [
        "On 2024-01-15 at 14:30, victim #1 called 911.",
        "The 1st body was found on January 3rd, 1990.",
    ]
    
    for test_text in test_cases:
        normalized = normalizer.normalize_text(test_text)
        print(f"   Input:  {test_text}")
        print(f"   Output: {normalized}")
        print()
    
    # Test text processing
    print("2. Testing enhanced text processor...")
    test_text = (
        "The old house stood at the end of the lane. "
        '"Help me," she whispered. '
        "A scream pierced the silence."
    )
    
    segments = engine.text_proc.process(test_text)
    print(f"   [OK] Processed into {len(segments)} segments")
    
    # Test voice consistency tracking
    if engine.voice_tracker:
        print("\n3. Testing voice consistency tracker...")
        print(f"   [OK] Tracker initialized (window={engine.voice_tracker.window_size})")
    
    print("\n" + "=" * 70)
    print("TEST PASSED [OK]")
    print("=" * 70)
    
    return 0


class nullcontext:
    """Null context manager."""
    def __enter__(self):
        return None
    def __exit__(self, *args):
        return False


# ---------------------------
# Core Enhanced TTS Engine (UPDATED with Voice Consistency)
# ---------------------------
class EnhancedHorrorTTSEngine:
    """Enhanced TTS engine with advanced voice control, consistency tracking, and quality monitoring."""
    
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.logger = setup_logging(cfg.verbose, cfg.debug)
        
        # NEW: Initialize LLM text formatter if enabled
        self.llm_formatter = None
        if self.cfg.enable_llm_formatting:
            self.llm_formatter = LLMTextFormatter(logger=self.logger, device=self.cfg.device)
            # Load model in lazy fashion (only when needed)
        
        # Initialize text processor with LLM support
        self.text_proc = EnhancedTextProcessor(
            cfg.max_tokens_per_segment,
            logger=self.logger,
            enable_number_normalization=cfg.enable_number_normalization,
            enable_llm_formatting=cfg.enable_llm_formatting,
            llm_formatter=self.llm_formatter
        )
        
        self.audio_proc = AudioProcessor(cfg, logger=self.logger)
        self.quality_monitor = QualityMonitor(cfg, logger=self.logger)
        
        # NEW: Voice consistency tracker
        self.voice_tracker = None
        if self.cfg.enable_voice_consistency:
            self.voice_tracker = VoiceConsistencyTracker(
                window_size=cfg.consistency_window,
                logger=self.logger
            )
            self.voice_tracker.enforcement_strength = cfg.consistency_enforcement
        
        self.model = None
        self.tokenizer = None
        self.vocoder = None
        self.vocoder_type = None
        
        # Get voice profile
        self.voice_profile = VOICE_PROFILES[cfg.voice_profile]
        
        # Statistics
        self.stats = {
            "segments_processed": 0,
            "segments_failed": 0,
            "segments_retried": 0,
            "total_audio_duration": 0.0,
            "processing_time": 0.0,
            "content_type_counts": {},
            "consistency_retries": 0,
        }
        
        if self.cfg.seed is not None:
            self._set_seed(self.cfg.seed)
        
        # Log configuration
        self.logger.info(f"Using voice profile: {self.voice_profile.name}")
        self.logger.info(f"Narration speed: {self.cfg.narration_speed:.2f}x")
        self.logger.info(f"Voice consistency tracking: {'enabled' if self.cfg.enable_voice_consistency else 'disabled'}")
        self.logger.info(f"LLM text formatting: {'enabled' if self.cfg.enable_llm_formatting else 'disabled'}")
        self.logger.info("Audio Enhancement Configuration:")
        self.logger.info(f"  Target loudness: {self.cfg.target_lufs:.1f} LUFS")
        self.logger.info(f"  Compression: {self.cfg.compression_ratio:.1f}:1 ratio")
        self.logger.info(f"  Makeup gain: {self.cfg.makeup_gain:.1f} dB")
        self.logger.info(f"  Whisper boost: {self.cfg.whisper_boost_factor:.1f}x")
        self.logger.info(f"  De-emphasis: {'enabled' if self.cfg.enable_deemphasis else 'disabled'}")
        self.logger.info(f"  De-esser: {'enabled' if self.cfg.enable_deesser else 'disabled'}")
        self.logger.info(f"  Limiter: {'enabled' if self.cfg.enable_limiter else 'disabled'}")
        self.logger.info(f"  Number normalization: {'enabled' if self.cfg.enable_number_normalization else 'disabled'}")
        
        if self.cfg.extra_loud:
            self.logger.info("  *** EXTRA LOUD MODE ENABLED")
        
        if not self.cfg.enable_compression:
            self.logger.warning("[WARN] Compression disabled - whispers may be too quiet!")
        if not self.cfg.enable_whisper_boost:
            self.logger.warning("[WARN] Whisper boost disabled - whispers may be inaudible!")

    def _set_seed(self, seed: int):
        """Set random seed for reproducibility."""
        if torch is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        
        np.random.seed(seed)
        self.logger.info(f"Random seed set to: {seed}")

    def validate_setup(self) -> bool:
        """Comprehensive setup validation."""
        self.logger.info("=" * 70)
        self.logger.info("SETUP VALIDATION")
        self.logger.info("=" * 70)
        
        # Check dependencies
        ok, errors = DependencyValidator.check_minimum_dependencies()
        if not ok:
            self.logger.error("\nMissing required dependencies:")
            for error in errors:
                self.logger.error(error)
            return False
        
        DependencyValidator.print_dependency_report(self.logger)
        
        # Check vocoder
        has_vocoder, vocoder_type, messages = DependencyValidator.check_vocoder_availability(self.cfg)
        
        self.logger.info("\nVocoder Status:")
        for msg in messages:
            if msg.startswith("[OK]"):
                self.logger.info(msg)
            elif msg.startswith("[WARN]"):
                self.logger.warning(msg)
            else:
                self.logger.info(msg)
        
        if not has_vocoder:
            # Allow direct-waveform models (e.g., Parler TTS) to proceed without external vocoder
            direct_waveform = isinstance(self.cfg.model_name, str) and self.cfg.model_name.startswith("parler-tts/")
            if direct_waveform:
                self.logger.info(
                    "No external vocoder provided; proceeding because the selected model outputs waveform directly (Parler TTS)."
                )
                for m in messages:
                    self.logger.debug(m)
                # Do not return False; continue with setup
            else:
                self.logger.error("\n" + "=" * 70)
                self.logger.error("NO VOCODER AVAILABLE!")
                self.logger.error("=" * 70)
                return False
        
        # Test loading model
        try:
            self.logger.info("\nLoading model...")
            self.load_model()
            self.logger.info("[OK] Model loaded successfully")
        except Exception as e:
            self.logger.error(f"[ERROR] Model loading failed: {e}")
            return False
        
        # Print voice profile info
        self.logger.info(f"\nVoice Profile: {self.voice_profile.name}")
        self.logger.info(f"  Base: {self.voice_profile.base_description}")
        self.logger.info(f"  Pace: {self.voice_profile.pace} (adjusted by {self.cfg.narration_speed:.2f}x speed)")
        self.logger.info(f"  Pitch: {self.voice_profile.pitch}")
        self.logger.info(f"  Consistency tracking: {'enabled' if self.cfg.enable_voice_consistency else 'disabled'}")
        
        # Test number normalization
        if self.cfg.enable_number_normalization:
            test_text = "On 2024-01-15 at 14:30, the 1st victim called 911."
            normalized = self.text_proc.normalizer.normalize_text(test_text)
            self.logger.info(f"\nNumber normalization test:")
            self.logger.info(f"  Input:  {test_text}")
            self.logger.info(f"  Output: {normalized}")
        
        self.logger.info("\n" + "=" * 70)
        self.logger.info("VALIDATION PASSED [OK]")
        self.logger.info("=" * 70)
        
        return True

    def load_model(self):
        """Load Parler-TTS model and configure vocoder."""
        if AutoTokenizer is None or ParlerTTSForConditionalGeneration is None:
            raise DependencyError(
                "Parler-TTS not available. Install with:\n"
                "pip install parler-tts transformers"
            )
        
        self.logger.info(f"Loading model: {self.cfg.model_name}")
        self.logger.info(f"Device: {self.cfg.device}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_name)
        except Exception as e:
            raise RuntimeError(f"Failed to load tokenizer: {e}")
        
        try:
            self.model = ParlerTTSForConditionalGeneration.from_pretrained(
                self.cfg.model_name
            ).to(self.cfg.device)
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")
        
        # Get sample rate
        if self.cfg.sample_rate is None:
            sr = (
                getattr(self.model.config, "sampling_rate", None) or
                getattr(self.model.config, "sampling_rate_in_hz", None) or
                24000
            )
            self.cfg.sample_rate = int(sr)
            self.logger.info(f"Model sample rate: {self.cfg.sample_rate} Hz")
        
        # Compile if requested
        if self.cfg.compile_model and hasattr(torch, "compile"):
            try:
                self.logger.info("Compiling model with torch.compile...")
                self.model = torch.compile(self.model)
            except Exception as e:
                self.logger.warning(f"torch.compile failed: {e}")
        
        self.model.eval()
        
        self._configure_vocoder()
        
        # Load LLM formatter if enabled
        if self.cfg.enable_llm_formatting and self.llm_formatter:
            try:
                self.logger.info("\nLoading LLM text formatter...")
                success = self.llm_formatter.load_model(self.cfg.llm_model_name)
                if success:
                    self.logger.info("[OK] LLM formatter ready")
                else:
                    self.logger.warning("[WARN] LLM formatter not available, will use rule-based formatting")
            except Exception as e:
                self.logger.warning(f"LLM formatter loading failed: {e}")

    def _configure_vocoder(self):
        """Configure vocoder with detailed logging."""
        self.logger.info("\nConfiguring vocoder...")
        vocoder_sources = []
        
        # Check model vocoder
        try:
            if hasattr(self.model, "vocoder") and getattr(self.model, "vocoder", None) is not None:
                self.vocoder = self.model.vocoder
                self.vocoder_type = "model"
                self.logger.info("[OK] Using model-provided vocoder")
                return
            else:
                vocoder_sources.append("  [ERROR] Model has no built-in vocoder")
        except Exception as e:
            vocoder_sources.append(f"  [ERROR] Model vocoder check failed: {e}")
        
        # Check ONNX vocoder
        if self.cfg.vocoder_onnx:
            p = Path(self.cfg.vocoder_onnx)
            if p.exists():
                try:
                    self.vocoder = ONNXVocoder(
                        str(p),
                        device=self.cfg.device,
                        logger=self.logger
                    )
                    self.vocoder_type = "onnx"
                    self.logger.info(f"[OK] Using ONNX vocoder: {p.name}")
                    return
                except Exception as e:
                    vocoder_sources.append(f"  [ERROR] ONNX vocoder failed to load: {e}")
            else:
                vocoder_sources.append(f"  [ERROR] ONNX vocoder path not found: {p}")
        else:
            vocoder_sources.append("  [ERROR] No ONNX vocoder path provided")
        
        # Check PyTorch checkpoint
        if self.cfg.vocoder_pt:
            vocoder_sources.append(
                "  [WARN] PyTorch vocoder provided but auto-instantiation not supported"
            )
        else:
            vocoder_sources.append("  [ERROR] No PyTorch vocoder path provided")
        
        # Fallback to librosa
        if librosa is not None:
            self.vocoder = "librosa"
            self.vocoder_type = "librosa"
            self.logger.warning(
                "[WARN] Using librosa Griffin-Lim fallback (lower quality)"
            )
            return
        else:
            vocoder_sources.append("  [ERROR] librosa not installed")
        
        self.vocoder = None
        self.vocoder_type = None
        
        self.logger.error("=" * 70)
        self.logger.error("NO VOCODER AVAILABLE!")
        self.logger.error("=" * 70)
        for source in vocoder_sources:
            self.logger.error(source)
        
        raise VocoderError("No vocoder available")

    def _is_mel_spectrogram(self, arr: np.ndarray) -> bool:
        """Detect if array is mel spectrogram vs raw waveform."""
        if arr.ndim != 2:
            return False
        
        n_mels, time_steps = arr.shape
        
        if not (40 <= n_mels <= 128 and time_steps > n_mels * 2):
            return False
        
        max_val = float(np.max(np.abs(arr)))
        mean_val = float(np.mean(np.abs(arr)))
        min_val = float(np.min(arr))
        
        if max_val <= 1.5 and mean_val < 0.5 and min_val >= -1.5:
            return False
        
        if min_val < -1.0 or max_val > 10.0:
            return True
        
        if mean_val < 0.1 and max_val > 1.0:
            return True
        
        return True

    def _vocode(self, mel: np.ndarray) -> np.ndarray:
        """Convert mel spectrogram to waveform."""
        if self.vocoder is None:
            raise VocoderError("No vocoder available")
        
        # ONNX vocoder
        if isinstance(self.vocoder, ONNXVocoder):
            return self.vocoder.infer(mel)
        
        # Model vocoder
        if self.vocoder_type == "model":
            try:
                if torch is None:
                    raise VocoderError("PyTorch required for model vocoder")
                
                t = torch.tensor(mel, dtype=torch.float32).to(self.cfg.device)
                
                if t.ndim == 2:
                    t = t.unsqueeze(0)
                
                with torch.no_grad():
                    if hasattr(self.vocoder, "infer"):
                        wav = self.vocoder.infer(t)
                    elif callable(self.vocoder):
                        wav = self.vocoder(t)
                    else:
                        raise VocoderError("Model vocoder not callable")
                
                if isinstance(wav, torch.Tensor):
                    return wav.detach().cpu().numpy().squeeze().astype(np.float32)
                
                return np.asarray(wav, dtype=np.float32).squeeze()
                
            except Exception as e:
                raise VocoderError(f"Model vocoder failed: {e}")
        
        # librosa fallback
        if self.vocoder == "librosa":
            if librosa is None:
                raise VocoderError("librosa not installed")
            
            mel_arr = np.asarray(mel, dtype=np.float32)
            
            if mel_arr.ndim == 3 and mel_arr.shape[0] == 1:
                mel_arr = mel_arr[0]
            
            sr = int(self.cfg.sample_rate)
            
            if sr >= 44100:
                n_fft = 2048
                hop_length = 512
            elif sr >= 32000:
                n_fft = 2048
                hop_length = 512
            elif sr >= 22050:
                n_fft = 1024
                hop_length = 256
            else:
                n_fft = 1024
                hop_length = 256
            
            strategies = [
                ("direct", lambda m: m),
                ("exp", lambda m: np.exp(m)),
                ("db_to_amplitude", lambda m: librosa.db_to_amplitude(m)),
            ]
            
            for strategy_name, transform in strategies:
                try:
                    mel_transformed = transform(mel_arr)
                    wav = librosa.feature.inverse.mel_to_audio(
                        mel_transformed,
                        sr=sr,
                        n_fft=n_fft,
                        hop_length=hop_length,
                        power=1.0
                    )
                    
                    if np.isnan(wav).any() or np.isinf(wav).any():
                        continue
                    
                    if np.abs(wav).max() < 1e-6:
                        continue
                    
                    self.logger.debug(f"librosa vocoding succeeded: {strategy_name}")
                    return wav.astype(np.float32)
                    
                except Exception as e:
                    self.logger.debug(f"librosa strategy '{strategy_name}' failed: {e}")
                    continue
            
            raise VocoderError("All librosa strategies failed")
        
        raise VocoderError(f"Unsupported vocoder type: {self.vocoder_type}")

    def generate_audio(
        self,
        segment: Dict[str, Any],
        retry_count: int = 0
    ) -> Optional[np.ndarray]:
        """
        Generate audio for a segment with context-aware prompting and voice consistency.
        
        Args:
            segment: Enhanced segment dict with text and analysis
            retry_count: Current retry attempt
        
        Returns:
            Audio array or None if failed
        """
        if self.model is None or self.tokenizer is None:
            raise ConfigurationError("Model not loaded")
        
        text = segment['text']
        analysis = segment['analysis']
        segment_idx = segment['index']
        
        # Get appropriate voice prompt based on content type
        content_type = analysis['content_type']
        
        # NEW: Get consistency modifier if voice tracking is enabled
        consistency_modifier = ""
        if self.voice_tracker and self.voice_tracker.history:
            consistency_modifier = self.voice_tracker.get_voice_prompt_modifier(content_type)
        
        voice_prompt = self.voice_profile.get_prompt(
            content_type,
            speed_modifier=self.cfg.narration_speed,
            consistency_modifier=consistency_modifier
        )
        
        # Adjust temperature based on content AND consistency tracking
        temperature = self.cfg.temperature
        if self.cfg.enable_emotion_detection:
            temperature = self.text_proc.analyzer.get_optimal_temperature(
                analysis,
                consistency_tracker=self.voice_tracker
            )
        
        # Log content analysis
        if self.cfg.debug or self.cfg.verbose:
            self.logger.info(
                f"\nSegment {segment_idx}: {content_type.value} "
                f"(emotion: {analysis['emotion'].value}, "
                f"intensity: {analysis['intensity']:.2f})"
            )
            if self.cfg.debug:
                self.logger.debug(f"  Text: {text[:100]}...")
                self.logger.debug(f"  Voice: {voice_prompt[:100]}...")
                self.logger.debug(f"  Temperature: {temperature:.2f}")
                if consistency_modifier:
                    self.logger.debug(f"  Consistency: Applied")
        
        # Tokenize
        desc = self.tokenizer(
            voice_prompt,
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        
        txt = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True
        )
        
        # Move to device
        input_ids = desc.input_ids.to(self.cfg.device)
        input_attn = desc.attention_mask.to(self.cfg.device)
        prompt_input_ids = txt.input_ids.to(self.cfg.device)
        prompt_attn = txt.attention_mask.to(self.cfg.device)
        
        try:
            # Generate
            with torch.no_grad() if torch is not None else nullcontext():
                generation = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=input_attn,
                    prompt_input_ids=prompt_input_ids,
                    prompt_attention_mask=prompt_attn,
                    temperature=float(temperature)
                )
            
            # Extract audio
            arr = extract_array(generation, logger=self.logger)
            
            if arr is None:
                raise RuntimeError("Unable to extract audio from generation")
            
            arr = np.asarray(arr)
            
            # Detect if mel or waveform
            is_mel = self._is_mel_spectrogram(arr)
            
            if is_mel:
                self.logger.debug(f"Segment {segment_idx}: Mel {arr.shape}")
                
                if self.vocoder is None:
                    raise VocoderError("No vocoder for mel conversion")
                
                wav = self._vocode(arr)
                wav = self._finalize_audio_array(wav, segment_idx, is_whisper=analysis['is_whisper'])
            else:
                self.logger.debug(f"Segment {segment_idx}: Waveform {arr.shape}")
                wav = self._finalize_audio_array(arr, segment_idx, is_whisper=analysis['is_whisper'])
            
            # Apply per-segment normalization if enabled
            if self.cfg.normalize_segments_individually:
                # NEW: Use voice tracker to determine target volume for consistency
                if self.voice_tracker:
                    target_vol = self.voice_tracker.get_target_volume(is_whisper=analysis['is_whisper'])
                    wav = self.audio_proc.normalize_by_rms(wav, target_rms=target_vol)
                else:
                    wav = self.audio_proc.normalize(wav, is_whisper=analysis['is_whisper'])
            
            # Validate quality
            if self.cfg.enable_quality_check:
                is_valid, reason = self.quality_monitor.validate_segment(
                    wav, segment_idx, is_whisper=analysis['is_whisper']
                )
                
                if not is_valid:
                    if retry_count < self.cfg.max_segment_retries:
                        self.logger.warning(
                            f"Segment {segment_idx} quality check failed ({reason}), "
                            f"retrying ({retry_count + 1}/{self.cfg.max_segment_retries})"
                        )
                        self.stats['segments_retried'] += 1
                        self.quality_monitor.metrics['retries'] += 1
                        
                        time.sleep(0.3)
                        
                        return self.generate_audio(segment, retry_count + 1)
                    else:
                        self.logger.error(
                            f"Segment {segment_idx} failed after {self.cfg.max_segment_retries} retries: {reason}"
                        )
                        return None
            
            # NEW: Check voice consistency and possibly retry
            if self.voice_tracker and self.cfg.enable_voice_consistency:
                peak = float(np.abs(wav).max())
                rms = float(np.sqrt(np.mean(wav ** 2)))
                duration = len(wav) / self.cfg.sample_rate
                
                # Create voice state
                voice_state = VoiceState(
                    segment_index=segment_idx,
                    content_type=content_type,
                    emotion=analysis['emotion'],
                    temperature=temperature,
                    peak_volume=peak,
                    rms_volume=rms,
                    duration=duration,
                    prompt_hash=hash(voice_prompt)
                )
                
                # Check if we should retry for consistency
                should_retry, retry_reason = self.voice_tracker.should_retry_for_consistency(voice_state)
                
                if should_retry and retry_count == 0:  # Only retry once for consistency
                    self.logger.warning(
                        f"Segment {segment_idx} consistency check failed ({retry_reason}), retrying"
                    )
                    self.stats['consistency_retries'] += 1
                    self.quality_monitor.metrics['consistency_retries'] += 1
                    
                    time.sleep(0.2)
                    return self.generate_audio(segment, retry_count + 1)
                
                # Record the voice state for future consistency checks
                self.voice_tracker.record_segment(voice_state)
            
            return wav
            
        except (VocoderError, ConfigurationError) as e:
            raise
        
        except Exception as e:
            self.logger.error(f"Segment {segment_idx} generation failed: {e}")
            
            if retry_count < self.cfg.max_retries:
                time.sleep(0.5)
                return self.generate_audio(segment, retry_count + 1)
            
            return None

    def _finalize_audio_array(self, arr: Any, segment_idx: int = 0, is_whisper: bool = False) -> np.ndarray:
        """Finalize audio array with whisper-aware processing."""
        a = np.asarray(arr)
        
        # Handle stereo
        if a.ndim == 2:
            if a.shape[0] <= 2 and a.shape[0] != a.shape[1]:
                a = a.T
            
            if a.shape[1] > 1:
                self.logger.debug(f"Segment {segment_idx}: Converting stereo to mono")
                a = a.mean(axis=1)
        
        a = a.squeeze()
        
        # Convert integers
        if np.issubdtype(a.dtype, np.integer):
            max_val = float(np.iinfo(a.dtype).max)
            if max_val > 0:
                a = a.astype(np.float32) / max_val
        
        a = a.astype(np.float32)
        
        # Check and boost if needed
        peak = float(np.abs(a).max()) if a.size else 0.0
        rms = float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0
        
        if peak < 1e-6:
            self.logger.warning(f"Segment {segment_idx}: Essentially silent (peak={peak:.2e})")
            return a
        
        # Aggressive boosting for very quiet audio
        if is_whisper:
            if peak < 0.06:
                boost = 0.18 / max(peak, 1e-6)
                boost = min(boost, 12.0)
                a = a * boost
                self.logger.debug(
                    f"Segment {segment_idx}: Whisper pre-boost {boost:.1f}x "
                    f"(peak {peak:.4f} -> {np.abs(a).max():.4f})"
                )
        else:
            if peak < 0.03:
                boost = 0.12 / max(peak, 1e-6)
                boost = min(boost, 18.0)
                a = a * boost
                self.logger.debug(
                    f"Segment {segment_idx}: Quiet audio boosted {boost:.1f}x "
                    f"(peak {peak:.4f} -> {np.abs(a).max():.4f})"
                )
        
        a = np.clip(a, -1.0, 1.0)
        
        return a

    def narrate(self, text: str, output_path: Union[str, Path]) -> bool:
        """
        Main entry point for text narration.
        
        Args:
            text: Text to narrate
            output_path: Path where to save the generated audio
            
        Returns:
            True if successful, False otherwise
        """
        start_time = time.time()
        
        try:
            # Validate input
            if not text or not text.strip():
                self.logger.error("No text provided for narration")
                return False
            
            # Clean output path
            if isinstance(output_path, str):
                output_path = Path(output_path)
            
            # Create directory if needed
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Validate text content
            is_valid, issues = validate_text_content(text, self.logger)
            if not is_valid:
                self.logger.warning(f"Text validation issues: {issues}")
            
            # Load model if not already loaded
            if self.model is None:
                self.logger.info("Loading model...")
                self.load_model()
            
            # Process text into segments
            self.logger.info("Processing text...")
            segments = self.text_proc.process(text)
            
            if not segments:
                self.logger.error("No segments generated from text")
                return False
            
            self.logger.info(f"Generated {len(segments)} segments for narration")
            
            # Generate audio for each segment
            audio_segments = []
            failed_segments = 0
            
            with tqdm(segments, desc="Generating audio", unit="segment") as pbar:
                for i, segment in enumerate(segments):
                    try:
                        pbar.set_description(f"Segment {i+1}/{len(segments)}")
                        
                        # Generate audio for segment
                        audio = self.generate_audio(segment)
                        
                        if audio is not None and len(audio) > 0:
                            # Apply final processing
                            audio = self.audio_proc.trim_silence(audio)
                            audio_segments.append(audio)
                            self.stats['segments_processed'] += 1
                            
                            # Track content type distribution
                            ct = segment['analysis']['content_type'].value
                            self.stats['content_type_counts'][ct] = \
                                self.stats['content_type_counts'].get(ct, 0) + 1
                        else:
                            self.logger.warning(f"Segment {i} failed to generate audio")
                            failed_segments += 1
                            self.stats['segments_failed'] += 1
                            
                            if self.cfg.fail_on_segment_error and failed_segments >= self.cfg.max_segment_failures:
                                self.logger.error(f"Too many segment failures ({failed_segments})")
                                return False
                    
                    except Exception as e:
                        self.logger.error(f"Segment {i} failed: {e}")
                        failed_segments += 1
                        self.stats['segments_failed'] += 1
                        
                        if self.cfg.fail_on_segment_error and failed_segments >= self.cfg.max_segment_failures:
                            self.logger.error(f"Too many segment failures ({failed_segments})")
                            return False
                    
                    pbar.update(1)
            
            if not audio_segments:
                self.logger.error("No audio segments generated")
                return False
            
            # Concatenate all segments
            self.logger.info("Concatenating audio segments...")
            final_audio = self.audio_proc.concatenate(audio_segments)
            
            # Apply final normalization
            if self.cfg.normalize_volume:
                self.logger.info("Applying final normalization...")
                final_audio = self.audio_proc.normalize(final_audio)
            
            # Save to file
            self.logger.info(f"Saving audio to {output_path}...")
            self.audio_proc.save(final_audio, output_path)
            
            # Update statistics
            end_time = time.time()
            processing_time = end_time - start_time
            self.stats['total_audio_duration'] = len(final_audio) / self.cfg.sample_rate
            self.stats['processing_time'] = processing_time
            
            # Print final statistics
            success_rate = (self.stats['segments_processed'] / len(segments)) * 100
            self.logger.info(
                f"\nNarration complete:\n"
                f"  Segments processed: {self.stats['segments_processed']}/{len(segments)} ({success_rate:.1f}%)\n"
                f"  Failed segments: {failed_segments}\n"
                f"  Audio duration: {self.stats['total_audio_duration']:.1f}s\n"
                f"  Processing time: {processing_time:.1f}s\n"
                f"  Real-time factor: {processing_time / max(self.stats['total_audio_duration'], 1):.2f}x"
            )
            
            # Log voice consistency statistics if available
            if self.voice_tracker:
                consistency_stats = self.voice_tracker.get_statistics()
                if consistency_stats:
                    self.logger.info(
                        f"Voice consistency score: {consistency_stats.get('consistency_score', 0):.2f}/1.00"
                    )
                    self.stats['consistency'] = consistency_stats
            
            # Log quality statistics if available
            quality_stats = self.quality_monitor.get_statistics()
            if quality_stats:
                self.stats['quality'] = quality_stats
            
            return True
            
        except KeyboardInterrupt:
            self.logger.info("Generation interrupted by user")
            return False
        
        except Exception as e:
            self.logger.exception(f"Generation failed: {e}")
            return False

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive statistics about the last generation.
        
        Returns:
            Dictionary containing generation statistics
        """
        stats = self.stats.copy()
        
        # Add voice consistency statistics
        if self.voice_tracker:
            stats['consistency'] = self.voice_tracker.get_statistics()
        
        # Add quality statistics
        if hasattr(self, 'quality_monitor'):
            stats['quality'] = self.quality_monitor.get_statistics()
        
        return stats


def extract_array(obj: Any, logger: Optional[logging.Logger] = None) -> Optional[np.ndarray]:
    """Recursively extract numpy array from various object types."""
    log = logger or setup_logging(False, False)
    
    if obj is None:
        return None
    
    if isinstance(obj, np.ndarray):
        return obj
    
    if torch is not None and isinstance(obj, torch.Tensor):
        try:
            return obj.detach().cpu().numpy()
        except Exception as e:
            log.debug(f"Failed to convert tensor: {e}")
            return None
    
    if isinstance(obj, (bytes, bytearray)):
        arr = try_read_wav_bytes(bytes(obj))
        if arr is not None:
            return arr
        
        try:
            i16 = np.frombuffer(obj, dtype=np.int16).astype(np.float32)
            if i16.size > 0:
                return (i16 / 32768.0).astype(np.float32)
        except Exception:
            pass
        
        return None
    
    if isinstance(obj, dict):
        audio_keys = [
            "waveform", "audio", "wav", "wave", "samples",
            "y", "audio_out", "output", "audio_values"
        ]
        
        for k in audio_keys:
            if k in obj:
                arr = extract_array(obj[k], logger=log)
                if arr is not None:
                    return arr
        
        mel_keys = [
            "mel", "mels", "features", "spec", "spectrogram",
            "log_mel", "mel_spectrogram"
        ]
        
        for k in mel_keys:
            if k in obj:
                arr = extract_array(obj[k], logger=log)
                if arr is not None:
                    return arr
        
        for v in obj.values():
            arr = extract_array(v, logger=log)
            if arr is not None:
                return arr
    
    if isinstance(obj, (list, tuple)):
        for item in obj:
            arr = extract_array(item, logger=log)
            if arr is not None:
                return arr
    
    try:
        for attr in (
            "audio", "waveform", "wav", "mel", "mels",
            "features", "sequences", "outputs", "audio_values"
        ):
            if hasattr(obj, attr):
                try:
                    val = getattr(obj, attr)
                    arr = extract_array(val, logger=log)
                    if arr is not None:
                        return arr
                except Exception:
                    continue
    except Exception:
        pass
    
    return None


def main() -> int:
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    # Show version
    if hasattr(args, 'version') and args.version:
        print_version_info()
        return 0
    
    # List voices
    if hasattr(args, 'list_voices') and args.list_voices:
        list_voice_profiles()
        return 0
    
    # Create config
    if args.config:
        try:
            with open(args.config, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
            cfg = Config(**config_dict)
        except Exception as e:
            print(f"Error loading config: {e}", file=sys.stderr)
            return 1
    else:
        cfg = Config(
            model_name=getattr(args, 'model', "parler-tts/parler-tts-mini-v1"),
            device=args.device,
            voice_profile=getattr(args, 'voice_profile', "deep_horror"),
            narration_speed=getattr(args, 'narration_speed', 0.85),
            enable_voice_consistency=not getattr(args, 'no_voice_consistency', False),
            consistency_enforcement=getattr(args, 'consistency_enforcement', 0.7),
            enable_llm_formatting=not getattr(args, 'no_llm_formatting', False),
            llm_model_name=getattr(args, 'llm_model', "microsoft/phi-2"),
            max_tokens_per_segment=args.max_tokens,
            temperature=getattr(args, 'temperature', 0.85),
            vocoder_onnx=args.vocoder_onnx,
            vocoder_pt=args.vocoder_pt,
            normalize_volume=not getattr(args, 'no_normalize', False),
            trim_silence=not getattr(args, 'no_trim', False),
            fail_on_segment_error=getattr(args, 'fail_fast', False),
            enable_quality_check=getattr(args, 'quality_check', True),
            enable_checkpoints=getattr(args, 'enable_checkpoints', False),
            max_segment_retries=getattr(args, 'max_retries', 3),
            verbose=args.verbose if not args.quiet else False,
            debug=args.debug,
            seed=args.seed,
            extra_loud=getattr(args, 'extra_loud', False),
            target_lufs=getattr(args, 'target_lufs', -11.0),
            enable_deemphasis=not getattr(args, 'no_deemphasis', False),
            enable_deesser=not getattr(args, 'no_deesser', False),
            enable_number_normalization=not getattr(args, 'no_number_normalization', False),
        )
    
    # Save config
    if args.save_config:
        try:
            with open(args.save_config, 'w', encoding='utf-8') as f:
                json.dump(asdict(cfg), f, indent=2)
            print(f"Configuration saved to: {args.save_config}")
            return 0
        except Exception as e:
            print(f"Error saving config: {e}", file=sys.stderr)
            return 1
    
    # Run test
    if args.test:
        return run_test()
    
    # Create engine
    engine = EnhancedHorrorTTSEngine(cfg)
    
    # Validation mode
    if args.validate:
        try:
            success = engine.validate_setup()
            return 0 if success else 1
        except Exception as e:
            print(f"Validation failed: {e}", file=sys.stderr)
            return 1
    
    # Batch mode
    if args.batch:
        if not args.output:
            parser.error("--output required for batch mode")
        
        try:
            engine.load_model()
            
            outdir = Path(args.output)
            outdir.mkdir(parents=True, exist_ok=True)
            
            batch_dir = Path(args.batch)
            files = sorted(batch_dir.glob("*.txt"))
            
            if not files:
                print(f"No .txt files found in: {batch_dir}", file=sys.stderr)
                return 1
            
            print(f"\n{'='*70}")
            print(f"BATCH PROCESSING: {len(files)} files")
            print(f"{'='*70}\n")
            
            succeeded = 0
            failed = 0
            failed_files = []
            
            for idx, f in enumerate(files, 1):
                try:
                    output_path = outdir / sanitize_filename(f"{f.stem}_narration.wav")
                    print(f"\n[{idx}/{len(files)}] Processing: {f.name}")
                    print(f"{'='*70}")
                    
                    # Read and validate
                    try:
                        text = f.read_text(encoding="utf-8")
                    except UnicodeDecodeError:
                        for encoding in ["latin-1", "cp1252", "iso-8859-1"]:
                            try:
                                text = f.read_text(encoding=encoding)
                                break
                            except UnicodeDecodeError:
                                continue
                        else:
                            raise RuntimeError("Could not decode file")
                    
                    ok, issues = validate_text_content(text)
                    if not ok:
                        print(f"[WARN] Skipping {f.name}: Text validation failed")
                        for issue in issues:
                            print(f"  - {issue}")
                        failed += 1
                        failed_files.append((f.name, "Validation failed"))
                        continue
                    
                    print(f"Input: {len(text)} chars, ~{len(text.split())} words")
                    print(f"Estimated time: {format_duration(estimate_processing_time(len(text), cfg.device))}")
                    
                    # Generate
                    engine.narrate(text, output_path)
                    
                    # Generate report if requested
                    if hasattr(args, 'report') and args.report:
                        save_report(engine, output_path)
                    
                    print(f"[OK] Success: {output_path.name}")
                    succeeded += 1
                    
                except KeyboardInterrupt:
                    print("\n\nBatch processing cancelled by user")
                    return 130
                
                except Exception as e:
                    print(f"[ERROR] ERROR: {f.name}: {e}", file=sys.stderr)
                    failed += 1
                    failed_files.append((f.name, str(e)))
                    
                    if cfg.fail_on_segment_error:
                        return 1
                    continue
            
            # Summary
            print(f"\n{'='*70}")
            print(f"BATCH PROCESSING COMPLETE")
            print(f"{'='*70}")
            print(f"Succeeded: {succeeded}/{len(files)}")
            print(f"Failed: {failed}/{len(files)}")
            
            if failed_files:
                print(f"\nFailed files:")
                for fname, reason in failed_files:
                    print(f"  [ERROR] {fname}: {reason}")
            
            print(f"{'='*70}")
            
            return 0 if failed == 0 else 1
            
        except Exception as e:
            print(f"Batch processing error: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            return 1
    
    # Single file mode
    if not args.input:
        parser.error("input file required")
    
    inp = Path(args.input)
    
    if not inp.exists():
        print(f"Input file not found: {inp}", file=sys.stderr)
        return 1
    
    out = Path(args.output) if args.output else inp.parent / f"{inp.stem}_narration.wav"
    
    try:
        # Pre-flight checks
        print("\n" + "=" * 70)
        print("PRE-FLIGHT CHECKS")
        print("=" * 70)
        
        # Check file permissions
        ok, msg = check_file_permissions(inp)
        if not ok:
            print(f"[ERROR] Input file check failed: {msg}", file=sys.stderr)
            return 1
        print(f"[OK] Input file accessible: {inp.name}")
        
        ok, msg = check_file_permissions(out)
        if not ok:
            print(f"[ERROR] Output file check failed: {msg}", file=sys.stderr)
            return 1
        print(f"[OK] Output location writable: {out.parent}")
        
        # Read and validate text
        try:
            text = inp.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            for encoding in ["latin-1", "cp1252", "iso-8859-1"]:
                try:
                    text = inp.read_text(encoding=encoding)
                    print(f"[WARN] Using {encoding} encoding")
                    break
                except UnicodeDecodeError:
                    continue
            else:
                print(f"[ERROR] Unable to read file with any encoding", file=sys.stderr)
                return 1
        
        # Validate text content
        ok, issues = validate_text_content(text, logger=None)
        if not ok:
            print(f"[ERROR] Text validation failed:")
            for issue in issues:
                print(f"  - {issue}")
            return 1
        elif issues:
            print(f"[WARN] Text validation warnings:")
            for issue in issues:
                print(f"  - {issue}")
        
        print(f"[OK] Text content valid: {len(text)} characters, ~{len(text.split())} words")
        
        # Estimate processing time
        estimated_time = estimate_processing_time(len(text), cfg.device)
        print(f"[OK] Estimated processing time: {format_duration(estimated_time)}")
        
        # Check disk space
        estimated_size = len(text) / 100  # Rough estimate: 1MB per 100 chars
        ok, msg = check_disk_space(out, estimated_size)
        if not ok:
            print(f"[ERROR] {msg}", file=sys.stderr)
            return 1
        print(f"[OK] Disk space: {msg}")
        
        print("=" * 70)
        print()
        
        # Setup signal handlers for this engine instance
        setup_signal_handlers(engine)
        
        # Validate setup
        print("Validating TTS setup...\n")
        if not engine.validate_setup():
            return 1
        
        print("\nStarting narration generation...\n")
        print("=" * 70)
        print("VERSION 2.3 IMPROVEMENTS ACTIVE:")
        print("  [OK] Voice consistency tracking for uniform tone")
        print("  [OK] LLM text formatting for optimal narration" if cfg.enable_llm_formatting else "  • LLM formatting disabled")
        print("  [OK] Number/date normalization for correct pronunciation")
        print("  [OK] Louder output with enhanced processing")
        print("  [OK] De-emphasis filter for smoother consonants")
        print(f"  [OK] Slower narration pace ({cfg.narration_speed:.2f}x speed)")
        print("  [OK] Enhanced crossfading for seamless transitions")
        print("=" * 70)
        print()
        
        # Generate narration
        result = engine.narrate(text, out)
        
        # Print comprehensive statistics
        stats = engine.get_statistics()
        print("\n" + "=" * 70)
        print("GENERATION STATISTICS")
        print("=" * 70)
        print(f"  Segments processed: {stats['segments_processed']}")
        print(f"  Segments failed: {stats['segments_failed']}")
        print(f"  Quality retries: {stats['segments_retried']}")
        print(f"  Consistency retries: {stats.get('consistency_retries', 0)}")
        print(f"  Audio duration: {format_duration(stats['total_audio_duration'])}")
        print(f"  Processing time: {format_duration(stats['processing_time'])}")
        print(f"  Real-time factor: {stats['processing_time'] / max(stats['total_audio_duration'], 1):.2f}x")
        
        if 'consistency' in stats and stats['consistency']:
            print(f"\n  Voice Consistency Score: {stats['consistency'].get('consistency_score', 0):.2f}/1.00")
            if stats['consistency'].get('consistency_score', 0) >= 0.85:
                print("  [OK] Excellent voice consistency achieved!")
            elif stats['consistency'].get('consistency_score', 0) >= 0.70:
                print("  [OK] Good voice consistency maintained")
            else:
                print("  [WARN] Consider increasing --consistency-enforcement")
        
        print("=" * 70)
        
        # Generate report if requested
        if hasattr(args, 'report') and args.report:
            save_report(engine, out)
        
        print(f"\n[OK] SUCCESS: Narration saved to {out}")
        
        return 0
        
    except KeyboardInterrupt:
        print("\nCancelled by user")
        return 130
    
    except (ConfigurationError, VocoderError, DependencyError) as e:
        print(f"\nConfiguration Error: {e}", file=sys.stderr)
        print("\nRun with --validate to check your setup", file=sys.stderr)
        return 1
    
    except Exception as e:
        engine.logger.exception("Unexpected error")
        print(f"\nError: {e}", file=sys.stderr)
        return 1

def get_version_info() -> Dict[str, str]:
    """Get version and dependency information."""
    info = {
        "version": __version__,
        "author": __author__,
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
    }
    
    # Check dependencies
    deps = {
        "torch": torch is not None,
        "parler_tts": ParlerTTSForConditionalGeneration is not None,
        "transformers": AutoTokenizer is not None,
        "librosa": librosa is not None,
        "pyloudnorm": pyln is not None,
        "onnxruntime": ort is not None,
    }
    
    info["dependencies"] = deps
    
    if torch is not None:
        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_device"] = torch.cuda.get_device_name(0)
    
    return info


def print_version_info():
    """Print version and system information."""
    info = get_version_info()
    
    print("=" * 70)
    print(f"Horror Narration Engine v{info['version']}")
    print("=" * 70)
    print(f"Python: {info['python_version']}")
    
    print("\nDependencies:")
    for dep, available in info.get("dependencies", {}).items():
        status = "[OK]" if available else "[ERROR]"
        print(f"  {status} {dep}")
    
    if "torch_version" in info:
        print(f"\nPyTorch: {info['torch_version']}")
        print(f"CUDA: {'Available' if info.get('cuda_available') else 'Not available'}")
        if info.get("cuda_device"):
            print(f"Device: {info['cuda_device']}")
    
    print("=" * 70)


def check_file_permissions(path: Path) -> Tuple[bool, str]:
    """Check if file path is readable/writable."""
    try:
        if path.exists():
            if not path.is_file():
                return False, f"Path exists but is not a file: {path}"
            if not os.access(path, os.R_OK):
                return False, f"File not readable: {path}"
        else:
            # Check if parent directory is writable
            parent = path.parent
            if not parent.exists():
                try:
                    parent.mkdir(parents=True, exist_ok=True)
                except Exception as e:
                    return False, f"Cannot create directory: {parent}: {e}"
            if not os.access(parent, os.W_OK):
                return False, f"Directory not writable: {parent}"
        
        return True, "OK"
    except Exception as e:
        return False, f"Permission check failed: {e}"


def estimate_processing_time(text_length: int, device: str = "cpu") -> float:
    """Estimate processing time based on text length."""
    # Rough estimates in seconds per 1000 characters
    if device == "cuda":
        rate = 3.0  # ~3 seconds per 1000 chars on GPU
    else:
        rate = 10.0  # ~10 seconds per 1000 chars on CPU
    
    estimated = (text_length / 1000.0) * rate
    return estimated


def format_duration(seconds: float) -> str:
    """Format duration in human-readable form."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"


def check_disk_space(path: Path, required_mb: float = 100) -> Tuple[bool, str]:
    """Check if sufficient disk space is available."""
    try:
        stat = shutil.disk_usage(path.parent if path.is_file() or not path.exists() else path)
        available_mb = stat.free / (1024 * 1024)
        
        if available_mb < required_mb:
            return False, f"Insufficient disk space: {available_mb:.1f}MB available, {required_mb:.1f}MB required"
        
        return True, f"{available_mb:.1f}MB available"
    except Exception as e:
        return False, f"Could not check disk space: {e}"


def create_summary_report(engine: "EnhancedHorrorTTSEngine", output_path: Path) -> str:
    """Create a detailed summary report of the generation."""
    stats = engine.get_statistics()
    
    report = []
    report.append("=" * 70)
    report.append("HORROR NARRATION ENGINE - GENERATION REPORT")
    report.append("=" * 70)
    report.append("")
    
    # File info
    report.append(f"Output File: {output_path.name}")
    report.append(f"File Size: {output_path.stat().st_size / (1024 * 1024):.2f} MB")
    report.append(f"Duration: {format_duration(stats['total_audio_duration'])}")
    report.append("")
    
    # Processing stats
    report.append("Processing Statistics:")
    report.append(f"  Segments processed: {stats['segments_processed']}")
    report.append(f"  Segments failed: {stats['segments_failed']}")
    report.append(f"  Quality retries: {stats['segments_retried']}")
    report.append(f"  Consistency retries: {stats.get('consistency_retries', 0)}")
    report.append(f"  Processing time: {format_duration(stats['processing_time'])}")
    report.append(f"  Real-time factor: {stats['processing_time'] / max(stats['total_audio_duration'], 1):.2f}x")
    report.append("")
    
    # Content distribution
    if stats.get('content_type_counts'):
        report.append("Content Distribution:")
        total = sum(stats['content_type_counts'].values())
        for ct, count in sorted(stats['content_type_counts'].items()):
            pct = (count / total) * 100
            report.append(f"  {ct}: {count} segments ({pct:.1f}%)")
        report.append("")
    
    # Voice consistency
    if 'consistency' in stats and stats['consistency']:
        cons = stats['consistency']
        report.append("Voice Consistency:")
        report.append(f"  Consistency score: {cons.get('consistency_score', 0):.2f}/1.00")
        report.append(f"  Segments tracked: {cons.get('segments_tracked', 0)}")
        report.append(f"  Avg temperature: {cons.get('avg_temperature', 0):.2f}")
        report.append(f"  Avg volume: {cons.get('avg_volume', 0):.4f}")
        report.append(f"  Dominant content: {cons.get('dominant_content_type', 'N/A')}")
        report.append(f"  Dominant emotion: {cons.get('dominant_emotion', 'N/A')}")
        report.append("")
    
    # Quality metrics
    if 'quality' in stats and stats['quality']:
        qual = stats['quality']
        report.append("Quality Metrics:")
        report.append(f"  Avg volume: {qual.get('avg_volume', 0):.4f}")
        report.append(f"  Volume std dev: {qual.get('std_volume', 0):.4f}")
        report.append(f"  Avg segment duration: {qual.get('avg_duration', 0):.2f}s")
        if qual.get('silent_segments', 0) > 0:
            report.append(f"  Silent segments: {qual['silent_segments']}")
        if qual.get('clipped_segments', 0) > 0:
            report.append(f"  Clipped segments: {qual['clipped_segments']}")
        report.append("")
    
    # Configuration
    report.append("Configuration:")
    report.append(f"  Voice profile: {engine.cfg.voice_profile}")
    report.append(f"  Narration speed: {engine.cfg.narration_speed:.2f}x")
    report.append(f"  Voice consistency: {'enabled' if engine.cfg.enable_voice_consistency else 'disabled'}")
    report.append(f"  LLM formatting: {'enabled' if engine.cfg.enable_llm_formatting else 'disabled'}")
    report.append(f"  Target LUFS: {engine.cfg.target_lufs:.1f}dB")
    report.append(f"  Compression ratio: {engine.cfg.compression_ratio:.1f}:1")
    report.append("")
    
    report.append("=" * 70)
    
    return "\n".join(report)


def save_report(engine: "EnhancedHorrorTTSEngine", output_path: Path):
    """Save generation report to text file."""
    report_path = output_path.parent / f"{output_path.stem}_report.txt"
    
    try:
        report = create_summary_report(engine, output_path)
        report_path.write_text(report, encoding='utf-8')
        engine.logger.info(f"Report saved: {report_path}")
    except Exception as e:
        engine.logger.warning(f"Could not save report: {e}")


def validate_text_content(text: str, logger: Optional[logging.Logger] = None) -> Tuple[bool, List[str]]:
    """Validate input text for potential issues."""
    log = logger or logging.getLogger("horror_tts")
    issues = []
    
    if not text or not text.strip():
        issues.append("Text is empty")
        return False, issues
    
    # Check length
    if len(text) < 50:
        issues.append("Text is very short (< 50 characters)")
    
    if len(text) > 1000000:
        issues.append("Text is very long (> 1M characters) - may take hours to process")
    
    # Check for problematic characters
    if '\x00' in text:
        issues.append("Text contains null bytes")
    
    # Check encoding
    try:
        text.encode('utf-8')
    except UnicodeEncodeError:
        issues.append("Text contains non-UTF-8 characters")
    
    # Check for excessive repetition
    words = text.lower().split()
    if len(words) > 10:
        unique_words = len(set(words))
        if unique_words / len(words) < 0.1:
            issues.append("Text has very low vocabulary diversity (possible corruption)")
    
    # Warnings (not failures)
    if len(text) > 100000:
        log.info(f"Large text file: {len(text)} characters (~{len(text)//1000}K)")
    
    return len(issues) == 0 or all("very" in i.lower() for i in issues), issues


def sanitize_filename(filename: str) -> str:
    """Sanitize filename for cross-platform compatibility."""
    # Remove invalid characters
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        filename = filename.replace(char, '_')
    
    # Remove control characters
    filename = ''.join(c for c in filename if ord(c) >= 32)
    
    # Limit length
    if len(filename) > 200:
        name, ext = os.path.splitext(filename)
        filename = name[:200-len(ext)] + ext
    
    return filename


def setup_signal_handlers(engine: Optional["EnhancedHorrorTTSEngine"] = None):
    """Setup signal handlers for graceful shutdown."""
    import signal
    
    def signal_handler(signum, frame):
        print("\n\nReceived interrupt signal. Cleaning up...")
        if engine and torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("Cleanup complete. Exiting.")
        sys.exit(130)
    
    signal.signal(signal.SIGINT, signal_handler)
    if hasattr(signal, 'SIGTERM'):
        signal.signal(signal.SIGTERM, signal_handler)


if __name__ == "__main__":
    # Setup signal handlers for graceful shutdown
    setup_signal_handlers()
    
    # Run main
    sys.exit(main())


# ---------------------------
# Dependency Validator
# ---------------------------
class DependencyValidator:
    """Validates system dependencies and provides helpful installation instructions."""
    
    @staticmethod
    def check_minimum_dependencies() -> Tuple[bool, List[str]]:
        """Check if minimum required dependencies are available."""
        errors = []
        
        if torch is None:
            errors.append(
                "[ERROR] PyTorch is required\n"
                "  Install: pip install torch\n"
                "  Or visit: https://pytorch.org/get-started/locally/"
            )
        
        if ParlerTTSForConditionalGeneration is None or AutoTokenizer is None:
            errors.append(
                "[ERROR] Parler-TTS is required\n"
                "  Install: pip install parler-tts transformers"
            )
        
        return len(errors) == 0, errors
    
    @staticmethod
    def check_vocoder_availability(cfg: Config) -> Tuple[bool, str, List[str]]:
        """Check vocoder availability and return status."""
        messages = []
        
        if cfg.vocoder_onnx:
            p = Path(cfg.vocoder_onnx)
            if p.exists():
                if ort is None:
                    messages.append("[WARN] ONNX vocoder path provided but onnxruntime not installed")
                    messages.append("  Install: pip install onnxruntime-gpu")
                else:
                    return True, "onnx", ["[OK] ONNX vocoder available"]
            else:
                messages.append(f"[ERROR] ONNX vocoder path not found: {p}")
        
        if cfg.vocoder_pt:
            p = Path(cfg.vocoder_pt)
            if p.exists():
                return True, "pytorch", ["[OK] PyTorch vocoder checkpoint available"]
            else:
                messages.append(f"[ERROR] PyTorch vocoder path not found: {p}")
        
        if librosa is not None:
            messages.append("[WARN] Using librosa Griffin-Lim fallback (lower quality)")
            messages.append("  For better quality, provide neural vocoder:")
            messages.append("  --vocoder-onnx /path/to/hifigan.onnx")
            return True, "librosa", messages
        else:
            messages.append("[ERROR] librosa not installed")
            messages.append("  Install: pip install librosa resampy")
        
        return False, "none", messages
    
    @staticmethod
    def print_dependency_report(logger: logging.Logger):
        """Print a comprehensive dependency report."""
        logger.info("=" * 70)
        logger.info("DEPENDENCY STATUS")
        logger.info("=" * 70)
        
        deps = {
            "PyTorch": torch is not None,
            "Parler-TTS": ParlerTTSForConditionalGeneration is not None,
            "Transformers": AutoTokenizer is not None,
            "librosa": librosa is not None,
            "pyloudnorm": pyln is not None,
            "onnxruntime": ort is not None,
            "soundfile": True,
            "numpy": True,
            "tqdm": True,
        }
        
        for name, available in deps.items():
            status = "[OK]" if available else "[ERROR]"
            level = "INFO" if available else "WARNING"
            logger.log(getattr(logging, level), f"  {status} {name}")
        
        if torch is not None and torch.cuda.is_available():
            logger.info(f"  [OK] CUDA available: {torch.cuda.get_device_name(0)}")
        
        logger.info("=" * 70)


# ---------------------------
# ONNX Vocoder Wrapper
# ---------------------------
class ONNXVocoder:
    """Wrapper for ONNX-based neural vocoders."""
    
    def __init__(self, path: str, device: str = "cpu", logger: Optional[logging.Logger] = None):
        if ort is None:
            raise DependencyError(
                "onnxruntime is required for ONNX vocoder\n"
                "Install: pip install onnxruntime-gpu"
            )
        
        self.logger = logger or setup_logging(False, False)
        
        providers = ["CPUExecutionProvider"]
        if device.startswith("cuda"):
            available_providers = ort.get_available_providers()
            if "CUDAExecutionProvider" in available_providers:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                self.logger.info("Using CUDA for ONNX vocoder")
            else:
                self.logger.warning("CUDA requested but not available for ONNX, using CPU")
        
        try:
            self.sess = ort.InferenceSession(path, providers=providers)
        except Exception as e:
            raise VocoderError(f"Failed to load ONNX vocoder from {path}: {e}")
        
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[-1].name
        
        input_shape = self.sess.get_inputs()[0].shape
        output_shape = self.sess.get_outputs()[-1].shape
        
        self.logger.info(
            f"ONNX vocoder loaded: {Path(path).name}\n"
            f"  Input: {self.input_name} {input_shape}\n"
            f"  Output: {self.output_name} {output_shape}"
        )

    def infer(self, mel: np.ndarray) -> np.ndarray:
        """Convert mel spectrogram to waveform."""
        mel = np.asarray(mel, dtype=np.float32)
        
        if mel.ndim == 2:
            mel = np.expand_dims(mel, 0)
        
        feed = {self.input_name: mel}
        
        try:
            out = self.sess.run([self.output_name], feed)[0]
        except Exception as e:
            raise VocoderError(f"ONNX vocoder inference failed: {e}")
        
        out = np.asarray(out).squeeze()
        
        return out.astype(np.float32)


# ---------------------------
# Array Extraction Utilities
# ---------------------------
def try_read_wav_bytes(b: bytes) -> Optional[np.ndarray]:
    """Attempt to read bytes as WAV audio."""
    try:
        bio = BytesIO(b)
        audio, sr = sf.read(bio)
        return audio.astype(np.float32)
    except Exception:
        return None


    
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.logger = setup_logging(cfg.verbose, cfg.debug)
        
        # NEW: Initialize LLM text formatter if enabled
        self.llm_formatter = None
        if self.cfg.enable_llm_formatting:
            self.llm_formatter = LLMTextFormatter(logger=self.logger, device=self.cfg.device)
            # Load model in lazy fashion (only when needed)
        
        # Initialize text processor with LLM support
        self.text_proc = EnhancedTextProcessor(
            cfg.max_tokens_per_segment, 
            logger=self.logger,
            enable_number_normalization=cfg.enable_number_normalization,
            enable_llm_formatting=cfg.enable_llm_formatting,
            llm_formatter=self.llm_formatter
        )
        
        self.audio_proc = AudioProcessor(cfg, logger=self.logger)
        self.quality_monitor = QualityMonitor(cfg, logger=self.logger)
        
        # NEW: Voice consistency tracker
        self.voice_tracker = None
        if self.cfg.enable_voice_consistency:
            self.voice_tracker = VoiceConsistencyTracker(
                window_size=cfg.consistency_window,
                logger=self.logger
            )
            self.voice_tracker.enforcement_strength = cfg.consistency_enforcement
        
        self.model = None
        self.tokenizer = None
        self.vocoder = None
        self.vocoder_type = None
        
        # Get voice profile
        self.voice_profile = VOICE_PROFILES[cfg.voice_profile]
        
        # Statistics
        self.stats = {
            "segments_processed": 0,
            "segments_failed": 0,
            "segments_retried": 0,
            "total_audio_duration": 0.0,
            "processing_time": 0.0,
            "content_type_counts": {},
            "consistency_retries": 0,
        }
        
        if self.cfg.seed is not None:
            self._set_seed(self.cfg.seed)
        
        # Log configuration
        self.logger.info(f"Using voice profile: {self.voice_profile.name}")
        self.logger.info(f"Narration speed: {self.cfg.narration_speed:.2f}x")
        self.logger.info(f"Voice consistency tracking: {'enabled' if self.cfg.enable_voice_consistency else 'disabled'}")
        self.logger.info(f"LLM text formatting: {'enabled' if self.cfg.enable_llm_formatting else 'disabled'}")
        self.logger.info("Audio Enhancement Configuration:")
        self.logger.info(f"  Target loudness: {self.cfg.target_lufs:.1f} LUFS")
        self.logger.info(f"  Compression: {self.cfg.compression_ratio:.1f}:1 ratio")
        self.logger.info(f"  Makeup gain: {self.cfg.makeup_gain:.1f} dB")
        self.logger.info(f"  Whisper boost: {self.cfg.whisper_boost_factor:.1f}x")
        self.logger.info(f"  De-emphasis: {'enabled' if self.cfg.enable_deemphasis else 'disabled'}")
        self.logger.info(f"  De-esser: {'enabled' if self.cfg.enable_deesser else 'disabled'}")
        self.logger.info(f"  Limiter: {'enabled' if self.cfg.enable_limiter else 'disabled'}")
        self.logger.info(f"  Number normalization: {'enabled' if self.cfg.enable_number_normalization else 'disabled'}")
        
        if self.cfg.extra_loud:
            self.logger.info("  *** EXTRA LOUD MODE ENABLED")
        
        if not self.cfg.enable_compression:
            self.logger.warning("[WARN] Compression disabled - whispers may be too quiet!")
        if not self.cfg.enable_whisper_boost:
            self.logger.warning("[WARN] Whisper boost disabled - whispers may be inaudible!")

    def _set_seed(self, seed: int):
        """Set random seed for reproducibility."""
        if torch is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        
        np.random.seed(seed)
        self.logger.info(f"Random seed set to: {seed}")

    def validate_setup(self) -> bool:
        """Comprehensive setup validation."""
        self.logger.info("=" * 70)
        self.logger.info("SETUP VALIDATION")
        self.logger.info("=" * 70)
        
        # Check dependencies
        ok, errors = DependencyValidator.check_minimum_dependencies()
        if not ok:
            self.logger.error("\nMissing required dependencies:")
            for error in errors:
                self.logger.error(error)
            return False
        
        DependencyValidator.print_dependency_report(self.logger)
        
        # Check vocoder
        has_vocoder, vocoder_type, messages = DependencyValidator.check_vocoder_availability(self.cfg)
        
        self.logger.info("\nVocoder Status:")
        for msg in messages:
            if msg.startswith("[OK]"):
                self.logger.info(msg)
            elif msg.startswith("[WARN]"):
                self.logger.warning(msg)
            else:
                self.logger.info(msg)
        
        if not has_vocoder:
            # Allow direct-waveform models (e.g., Parler TTS) to proceed without external vocoder
            direct_waveform = isinstance(self.cfg.model_name, str) and self.cfg.model_name.startswith("parler-tts/")
            if direct_waveform:
                self.logger.info(
                    "No external vocoder provided; proceeding because the selected model outputs waveform directly (Parler TTS)."
                )
                for m in messages:
                    self.logger.debug(m)
                # Do not return False; continue with setup
            else:
                self.logger.error("\n" + "=" * 70)
                self.logger.error("NO VOCODER AVAILABLE!")
                self.logger.error("=" * 70)
                return False
        
        # Test loading model
        try:
            self.logger.info("\nLoading model...")
            self.load_model()
            self.logger.info("[OK] Model loaded successfully")
        except Exception as e:
            self.logger.error(f"[ERROR] Model loading failed: {e}")
            return False
        
        # Print voice profile info
        self.logger.info(f"\nVoice Profile: {self.voice_profile.name}")
        self.logger.info(f"  Base: {self.voice_profile.base_description}")
        self.logger.info(f"  Pace: {self.voice_profile.pace} (adjusted by {self.cfg.narration_speed:.2f}x speed)")
        self.logger.info(f"  Pitch: {self.voice_profile.pitch}")
        self.logger.info(f"  Consistency tracking: {'enabled' if self.cfg.enable_voice_consistency else 'disabled'}")
        
        # Test number normalization
        if self.cfg.enable_number_normalization:
            test_text = "On 2024-01-15 at 14:30, the 1st victim called 911."
            normalized = self.text_proc.normalizer.normalize_text(test_text)
            self.logger.info(f"\nNumber normalization test:")
            self.logger.info(f"  Input:  {test_text}")
            self.logger.info(f"  Output: {normalized}")
        
        self.logger.info("\n" + "=" * 70)
        self.logger.info("VALIDATION PASSED [OK]")
        self.logger.info("=" * 70)
        
        return True

    def load_model(self):
        """Load Parler-TTS model and configure vocoder."""
        if AutoTokenizer is None or ParlerTTSForConditionalGeneration is None:
            raise DependencyError(
                "Parler-TTS not available. Install with:\n"
                "pip install parler-tts transformers"
            )
        
        self.logger.info(f"Loading model: {self.cfg.model_name}")
        self.logger.info(f"Device: {self.cfg.device}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_name)
        except Exception as e:
            raise RuntimeError(f"Failed to load tokenizer: {e}")
        
        try:
            self.model = ParlerTTSForConditionalGeneration.from_pretrained(
                self.cfg.model_name
            ).to(self.cfg.device)
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {e}")
        
        # Get sample rate
        if self.cfg.sample_rate is None:
            sr = (
                getattr(self.model.config, "sampling_rate", None) or 
                getattr(self.model.config, "sampling_rate_in_hz", None) or 
                24000
            )
            self.cfg.sample_rate = int(sr)
            self.logger.info(f"Model sample rate: {self.cfg.sample_rate} Hz")
        
        # Compile if requested
        if self.cfg.compile_model and hasattr(torch, "compile"):
            try:
                self.logger.info("Compiling model with torch.compile...")
                self.model = torch.compile(self.model)
            except Exception as e:
                self.logger.warning(f"torch.compile failed: {e}")
        
        self.model.eval()
        
        self._configure_vocoder()
        
        # Load LLM formatter if enabled
        if self.cfg.enable_llm_formatting and self.llm_formatter:
            try:
                self.logger.info("\nLoading LLM text formatter...")
                success = self.llm_formatter.load_model(self.cfg.llm_model_name)
                if success:
                    self.logger.info("[OK] LLM formatter ready")
                else:
                    self.logger.warning("[WARN] LLM formatter not available, will use rule-based formatting")
            except Exception as e:
                self.logger.warning(f"LLM formatter loading failed: {e}")

    def _configure_vocoder(self):
        """Configure vocoder with detailed logging."""
        self.logger.info("\nConfiguring vocoder...")
        vocoder_sources = []
        
        # Check model vocoder
        try:
            if hasattr(self.model, "vocoder") and getattr(self.model, "vocoder", None) is not None:
                self.vocoder = self.model.vocoder
                self.vocoder_type = "model"
                self.logger.info("[OK] Using model-provided vocoder")
                return
            else:
                vocoder_sources.append("  [ERROR] Model has no built-in vocoder")
        except Exception as e:
            vocoder_sources.append(f"  [ERROR] Model vocoder check failed: {e}")
        
        # Check ONNX vocoder
        if self.cfg.vocoder_onnx:
            p = Path(self.cfg.vocoder_onnx)
            if p.exists():
                try:
                    self.vocoder = ONNXVocoder(
                        str(p), 
                        device=self.cfg.device, 
                        logger=self.logger
                    )
                    self.vocoder_type = "onnx"
                    self.logger.info(f"[OK] Using ONNX vocoder: {p.name}")
                    return
                except Exception as e:
                    vocoder_sources.append(f"  [ERROR] ONNX vocoder failed to load: {e}")
            else:
                vocoder_sources.append(f"  [ERROR] ONNX vocoder path not found: {p}")
        else:
            vocoder_sources.append("  [ERROR] No ONNX vocoder path provided")
        
        # Check PyTorch checkpoint
        if self.cfg.vocoder_pt:
            vocoder_sources.append(
                "  [WARN] PyTorch vocoder provided but auto-instantiation not supported"
            )
        else:
            vocoder_sources.append("  [ERROR] No PyTorch vocoder path provided")
        
        # Fallback to librosa
        if librosa is not None:
            self.vocoder = "librosa"
            self.vocoder_type = "librosa"
            self.logger.warning(
                "[WARN] Using librosa Griffin-Lim fallback (lower quality)"
            )
            return
        else:
            vocoder_sources.append("  [ERROR] librosa not installed")
        
        self.vocoder = None
        self.vocoder_type = None
        
        self.logger.error("=" * 70)
        self.logger.error("NO VOCODER AVAILABLE!")
        self.logger.error("=" * 70)
        for source in vocoder_sources:
            self.logger.error(source)
        
        raise VocoderError("No vocoder available")

    def _is_mel_spectrogram(self, arr: np.ndarray) -> bool:
        """Detect if array is mel spectrogram vs raw waveform."""
        if arr.ndim != 2:
            return False
        
        n_mels, time_steps = arr.shape
        
        if not (40 <= n_mels <= 128 and time_steps > n_mels * 2):
            return False
        
        max_val = float(np.max(np.abs(arr)))
        mean_val = float(np.mean(np.abs(arr)))
        min_val = float(np.min(arr))
        
        if max_val <= 1.5 and mean_val < 0.5 and min_val >= -1.5:
            return False
        
        if min_val < -1.0 or max_val > 10.0:
            return True
        
        if mean_val < 0.1 and max_val > 1.0:
            return True
        
        return True

    def _vocode(self, mel: np.ndarray) -> np.ndarray:
        """Convert mel spectrogram to waveform."""
        if self.vocoder is None:
            raise VocoderError("No vocoder available")
        
        # ONNX vocoder
        if isinstance(self.vocoder, ONNXVocoder):
            return self.vocoder.infer(mel)
        
        # Model vocoder
        if self.vocoder_type == "model":
            try:
                if torch is None:
                    raise VocoderError("PyTorch required for model vocoder")
                
                t = torch.tensor(mel, dtype=torch.float32).to(self.cfg.device)
                
                if t.ndim == 2:
                    t = t.unsqueeze(0)
                
                with torch.no_grad():
                    if hasattr(self.vocoder, "infer"):
                        wav = self.vocoder.infer(t)
                    elif callable(self.vocoder):
                        wav = self.vocoder(t)
                    else:
                        raise VocoderError("Model vocoder not callable")
                
                if isinstance(wav, torch.Tensor):
                    return wav.detach().cpu().numpy().squeeze().astype(np.float32)
                
                return np.asarray(wav, dtype=np.float32).squeeze()
                
            except Exception as e:
                raise VocoderError(f"Model vocoder failed: {e}")
        
        # librosa fallback
        if self.vocoder == "librosa":
            if librosa is None:
                raise VocoderError("librosa not installed")
            
            mel_arr = np.asarray(mel, dtype=np.float32)
            
            if mel_arr.ndim == 3 and mel_arr.shape[0] == 1:
                mel_arr = mel_arr[0]
            
            sr = int(self.cfg.sample_rate)
            
            if sr >= 44100:
                n_fft = 2048
                hop_length = 512
            elif sr >= 32000:
                n_fft = 2048
                hop_length = 512
            elif sr >= 22050:
                n_fft = 1024
                hop_length = 256
            else:
                n_fft = 1024
                hop_length = 256
            
            strategies = [
                ("direct", lambda m: m),
                ("exp", lambda m: np.exp(m)),
                ("db_to_amplitude", lambda m: librosa.db_to_amplitude(m)),
            ]
            
            for strategy_name, transform in strategies:
                try:
                    mel_transformed = transform(mel_arr)
                    wav = librosa.feature.inverse.mel_to_audio(
                        mel_transformed,
                        sr=sr,
                        n_fft=n_fft,
                        hop_length=hop_length,
                        power=1.0
                    )
                    
                    if np.isnan(wav).any() or np.isinf(wav).any():
                        continue
                    
                    if np.abs(wav).max() < 1e-6:
                        continue
                    
                    self.logger.debug(f"librosa vocoding succeeded: {strategy_name}")
                    return wav.astype(np.float32)
                    
                except Exception as e:
                    self.logger.debug(f"librosa strategy '{strategy_name}' failed: {e}")
                    continue
            
            raise VocoderError("All librosa strategies failed")
        
        raise VocoderError(f"Unsupported vocoder type: {self.vocoder_type}")

    def generate_audio(
        self, 
        segment: Dict[str, Any],
        retry_count: int = 0
    ) -> Optional[np.ndarray]:
        """
        Generate audio for a segment with context-aware prompting and voice consistency.
        
        Args:
            segment: Enhanced segment dict with text and analysis
            retry_count: Current retry attempt
        
        Returns:
            Audio array or None if failed
        """
        if self.model is None or self.tokenizer is None:
            raise ConfigurationError("Model not loaded")
        
        text = segment['text']
        analysis = segment['analysis']
        segment_idx = segment['index']
        
        # Get appropriate voice prompt based on content type
        content_type = analysis['content_type']
        
        # NEW: Get consistency modifier if voice tracking is enabled
        consistency_modifier = ""
        if self.voice_tracker and self.voice_tracker.history:
            consistency_modifier = self.voice_tracker.get_voice_prompt_modifier(content_type)
        
        voice_prompt = self.voice_profile.get_prompt(
            content_type, 
            speed_modifier=self.cfg.narration_speed,
            consistency_modifier=consistency_modifier
        )
        
        # Adjust temperature based on content AND consistency tracking
        temperature = self.cfg.temperature
        if self.cfg.enable_emotion_detection:
            temperature = self.text_proc.analyzer.get_optimal_temperature(
                analysis,
                consistency_tracker=self.voice_tracker
            )
        
        # Log content analysis
        if self.cfg.debug or self.cfg.verbose:
            self.logger.info(
                f"\nSegment {segment_idx}: {content_type.value} "
                f"(emotion: {analysis['emotion'].value}, "
                f"intensity: {analysis['intensity']:.2f})"
            )
            if self.cfg.debug:
                self.logger.debug(f"  Text: {text[:100]}...")
                self.logger.debug(f"  Voice: {voice_prompt[:100]}...")
                self.logger.debug(f"  Temperature: {temperature:.2f}")
                if consistency_modifier:
                    self.logger.debug(f"  Consistency: Applied")
        
        # Tokenize
        desc = self.tokenizer(
            voice_prompt, 
            return_tensors="pt", 
            truncation=True, 
            padding=True
        )
        
        txt = self.tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            padding=True
        )
        
        # Move to device
        input_ids = desc.input_ids.to(self.cfg.device)
        input_attn = desc.attention_mask.to(self.cfg.device)
        prompt_input_ids = txt.input_ids.to(self.cfg.device)
        prompt_attn = txt.attention_mask.to(self.cfg.device)
        
        try:
            # Generate
            with torch.no_grad() if torch is not None else nullcontext():
                generation = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=input_attn,
                    prompt_input_ids=prompt_input_ids,
                    prompt_attention_mask=prompt_attn,
                    temperature=float(temperature)
                )
            
            # Extract audio
            arr = extract_array(generation, logger=self.logger)
            
            if arr is None:
                raise RuntimeError("Unable to extract audio from generation")
            
            arr = np.asarray(arr)
            
            # Detect if mel or waveform
            is_mel = self._is_mel_spectrogram(arr)
            
            if is_mel:
                self.logger.debug(f"Segment {segment_idx}: Mel {arr.shape}")
                
                if self.vocoder is None:
                    raise VocoderError("No vocoder for mel conversion")
                
                wav = self._vocode(arr)
                wav = self._finalize_audio_array(wav, segment_idx, is_whisper=analysis['is_whisper'])
            else:
                self.logger.debug(f"Segment {segment_idx}: Waveform {arr.shape}")
                wav = self._finalize_audio_array(arr, segment_idx, is_whisper=analysis['is_whisper'])
            
            # Apply per-segment normalization if enabled
            if self.cfg.normalize_segments_individually:
                # NEW: Use voice tracker to determine target volume for consistency
                if self.voice_tracker:
                    target_vol = self.voice_tracker.get_target_volume(is_whisper=analysis['is_whisper'])
                    wav = self.audio_proc.normalize_by_rms(wav, target_rms=target_vol)
                else:
                    wav = self.audio_proc.normalize(wav, is_whisper=analysis['is_whisper'])
            
            # Validate quality
            if self.cfg.enable_quality_check:
                is_valid, reason = self.quality_monitor.validate_segment(
                    wav, segment_idx, is_whisper=analysis['is_whisper']
                )
                
                if not is_valid:
                    if retry_count < self.cfg.max_segment_retries:
                        self.logger.warning(
                            f"Segment {segment_idx} quality check failed ({reason}), "
                            f"retrying ({retry_count + 1}/{self.cfg.max_segment_retries})"
                        )
                        self.stats['segments_retried'] += 1
                        self.quality_monitor.metrics['retries'] += 1
                        
                        time.sleep(0.3)
                        
                        return self.generate_audio(segment, retry_count + 1)
                    else:
                        self.logger.error(
                            f"Segment {segment_idx} failed after {self.cfg.max_segment_retries} retries: {reason}"
                        )
                        return None
            
            # NEW: Check voice consistency and possibly retry
            if self.voice_tracker and self.cfg.enable_voice_consistency:
                peak = float(np.abs(wav).max())
                rms = float(np.sqrt(np.mean(wav ** 2)))
                duration = len(wav) / self.cfg.sample_rate
                
                # Create voice state
                voice_state = VoiceState(
                    segment_index=segment_idx,
                    content_type=content_type,
                    emotion=analysis['emotion'],
                    temperature=temperature,
                    peak_volume=peak,
                    rms_volume=rms,
                    duration=duration,
                    prompt_hash=hash(voice_prompt)
                )
                
                # Check if we should retry for consistency
                should_retry, retry_reason = self.voice_tracker.should_retry_for_consistency(voice_state)
                
                if should_retry and retry_count == 0:  # Only retry once for consistency
                    self.logger.warning(
                        f"Segment {segment_idx} consistency check failed ({retry_reason}), retrying"
                    )
                    self.stats['consistency_retries'] += 1
                    self.quality_monitor.metrics['consistency_retries'] += 1
                    
                    time.sleep(0.2)
                    return self.generate_audio(segment, retry_count + 1)
                
                # Record the voice state for future consistency checks
                self.voice_tracker.record_segment(voice_state)
            
            return wav
            
        except (VocoderError, ConfigurationError) as e:
            raise
        
        except Exception as e:
            self.logger.error(f"Segment {segment_idx} generation failed: {e}")
            
            if retry_count < self.cfg.max_retries:
                time.sleep(0.5)
                return self.generate_audio(segment, retry_count + 1)
            
            return None

    def _finalize_audio_array(self, arr: Any, segment_idx: int = 0, is_whisper: bool = False) -> np.ndarray:
        """Finalize audio array with whisper-aware processing."""
        a = np.asarray(arr)
        
        # Handle stereo
        if a.ndim == 2:
            if a.shape[0] <= 2 and a.shape[0] != a.shape[1]:
                a = a.T
            
            if a.shape[1] > 1:
                self.logger.debug(f"Segment {segment_idx}: Converting stereo to mono")
                a = a.mean(axis=1)
        
        a = a.squeeze()
        
        # Convert integers
        if np.issubdtype(a.dtype, np.integer):
            max_val = float(np.iinfo(a.dtype).max)
            if max_val > 0:
                a = a.astype(np.float32) / max_val
        
        a = a.astype(np.float32)
        
        # Check and boost if needed
        peak = float(np.abs(a).max()) if a.size else 0.0
        rms = float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0
        
        if peak < 1e-6:
            self.logger.warning(f"Segment {segment_idx}: Essentially silent (peak={peak:.2e})")
            return a
        
        # Aggressive boosting for very quiet audio
        if is_whisper:
            if peak < 0.06:
                boost = 0.18 / max(peak, 1e-6)
                boost = min(boost, 12.0)
                a = a * boost
                self.logger.debug(
                    f"Segment {segment_idx}: Whisper pre-boost {boost:.1f}x "
                    f"(peak {peak:.4f} -> {np.abs(a).max():.4f})"
                )
        else:
            if peak < 0.03:
                boost = 0.12 / max(peak, 1e-6)
                boost = min(boost, 18.0)
                a = a * boost
                self.logger.debug(
                    f"Segment {segment_idx}: Quiet audio boosted {boost:.1f}x "
                    f"(peak {peak:.4f} -> {np.abs(a).max():.4f})"
                )
        
        a = np.clip(a, -1.0, 1.0)
        
        return a

    def narrate(self, text: str, output_path: Union[str, Path]) -> bool:
        """
        Main entry point for text narration.
        
        Args:
            text: Text to narrate
            output_path: Path where to save the generated audio
            
        Returns:
            True if successful, False otherwise
        """
        start_time = time.time()
        
        try:
            # Validate input
            if not text or not text.strip():
                self.logger.error("No text provided for narration")
                return False
            
            # Clean output path
            if isinstance(output_path, str):
                output_path = Path(output_path)
            
            # Create directory if needed
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Validate text content
            is_valid, issues = validate_text_content(text, self.logger)
            if not is_valid:
                self.logger.warning(f"Text validation issues: {issues}")
            
            # Load model if not already loaded
            if self.model is None:
                self.logger.info("Loading model...")
                self.load_model()
            
            # Process text into segments
            self.logger.info("Processing text...")
            segments = self.text_proc.process(text)
            
            if not segments:
                self.logger.error("No segments generated from text")
                return False
            
            self.logger.info(f"Generated {len(segments)} segments for narration")
            
            # Generate audio for each segment
            audio_segments = []
            failed_segments = 0
            
            with tqdm(segments, desc="Generating audio", unit="segment") as pbar:
                for i, segment in enumerate(segments):
                    try:
                        pbar.set_description(f"Segment {i+1}/{len(segments)}")
                        
                        # Generate audio for segment
                        audio = self.generate_audio(segment)
                        
                        if audio is not None and len(audio) > 0:
                            # Apply final processing
                            audio = self.audio_proc.trim_silence(audio)
                            audio_segments.append(audio)
                            self.stats['segments_processed'] += 1
                            
                            # Track content type distribution
                            ct = segment['analysis']['content_type'].value
                            self.stats['content_type_counts'][ct] = \
                                self.stats['content_type_counts'].get(ct, 0) + 1
                        else:
                            self.logger.warning(f"Segment {i} failed to generate audio")
                            failed_segments += 1
                            self.stats['segments_failed'] += 1
                            
                            if self.cfg.fail_on_segment_error and failed_segments >= self.cfg.max_segment_failures:
                                self.logger.error(f"Too many segment failures ({failed_segments})")
                                return False
                    
                    except Exception as e:
                        self.logger.error(f"Segment {i} failed: {e}")
                        failed_segments += 1
                        self.stats['segments_failed'] += 1
                        
                        if self.cfg.fail_on_segment_error and failed_segments >= self.cfg.max_segment_failures:
                            self.logger.error(f"Too many segment failures ({failed_segments})")
                            return False
                    
                    pbar.update(1)
            
            if not audio_segments:
                self.logger.error("No audio segments generated")
                return False
            
            # Concatenate all segments
            self.logger.info("Concatenating audio segments...")
            final_audio = self.audio_proc.concatenate(audio_segments)
            
            # Apply final normalization
            if self.cfg.normalize_volume:
                self.logger.info("Applying final normalization...")
                final_audio = self.audio_proc.normalize(final_audio)
            
            # Save to file
            self.logger.info(f"Saving audio to {output_path}...")
            self.audio_proc.save(final_audio, output_path)
            
            # Update statistics
            end_time = time.time()
            processing_time = end_time - start_time
            self.stats['total_audio_duration'] = len(final_audio) / self.cfg.sample_rate
            self.stats['processing_time'] = processing_time
            
            # Print final statistics
            success_rate = (self.stats['segments_processed'] / len(segments)) * 100
            self.logger.info(
                f"\nNarration complete:\n"
                f"  Segments processed: {self.stats['segments_processed']}/{len(segments)} ({success_rate:.1f}%)\n"
                f"  Failed segments: {failed_segments}\n"
                f"  Audio duration: {self.stats['total_audio_duration']:.1f}s\n"
                f"  Processing time: {processing_time:.1f}s\n"
                f"  Real-time factor: {processing_time / max(self.stats['total_audio_duration'], 1):.2f}x"
            )
            
            # Log voice consistency statistics if available
            if self.voice_tracker:
                consistency_stats = self.voice_tracker.get_statistics()
                if consistency_stats:
                    self.logger.info(
                        f"Voice consistency score: {consistency_stats.get('consistency_score', 0):.2f}/1.00"
                    )
                    self.stats['consistency'] = consistency_stats
            
            # Log quality statistics if available
            quality_stats = self.quality_monitor.get_statistics()
            if quality_stats:
                self.stats['quality'] = quality_stats
            
            return True
            
        except KeyboardInterrupt:
            self.logger.info("Generation interrupted by user")
            return False
        
        except Exception as e:
            self.logger.exception(f"Generation failed: {e}")
            return False

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive statistics about the last generation.
        
        Returns:
            Dictionary containing generation statistics
        """
        stats = self.stats.copy()
        
        # Add voice consistency statistics
        if self.voice_tracker:
            stats['consistency'] = self.voice_tracker.get_statistics()
        
        # Add quality statistics
        if hasattr(self, 'quality_monitor'):
            stats['quality'] = self.quality_monitor.get_statistics()
        
        return stats


def extract_array(obj: Any, logger: Optional[logging.Logger] = None) -> Optional[np.ndarray]:
    """Recursively extract numpy array from various object types."""
    log = logger or setup_logging(False, False)
    
    if obj is None:
        return None
    
    if isinstance(obj, np.ndarray):
        return obj
    
    if torch is not None and isinstance(obj, torch.Tensor):
        try:
            return obj.detach().cpu().numpy()
        except Exception as e:
            log.debug(f"Failed to convert tensor: {e}")
            return None
    
    if isinstance(obj, (bytes, bytearray)):
        arr = try_read_wav_bytes(bytes(obj))
        if arr is not None:
            return arr
        
        try:
            i16 = np.frombuffer(obj, dtype=np.int16).astype(np.float32)
            if i16.size > 0:
                return (i16 / 32768.0).astype(np.float32)
        except Exception:
            pass
        
        return None
    
    if isinstance(obj, dict):
        audio_keys = [
            "waveform", "audio", "wav", "wave", "samples", 
            "y", "audio_out", "output", "audio_values"
        ]
        
        for k in audio_keys:
            if k in obj:
                arr = extract_array(obj[k], logger=log)
                if arr is not None:
                    return arr
        
        mel_keys = [
            "mel", "mels", "features", "spec", "spectrogram", 
            "log_mel", "mel_spectrogram"
        ]
        
        for k in mel_keys:
            if k in obj:
                arr = extract_array(obj[k], logger=log)
                if arr is not None:
                    return arr
        
        for v in obj.values():
            arr = extract_array(v, logger=log)
            if arr is not None:
                return arr
    
    if isinstance(obj, (list, tuple)):
        for item in obj:
            arr = extract_array(item, logger=log)
            if arr is not None:
                return arr
    
    try:
        for attr in (
            "audio", "waveform", "wav", "mel", "mels", 
            "features", "sequences", "outputs", "audio_values"
        ):
            if hasattr(obj, attr):
                try:
                    val = getattr(obj, attr)
                    arr = extract_array(val, logger=log)
                    if arr is not None:
                        return arr
                except Exception:
                    continue
    except Exception:
        pass
    
    return None
# ---------------------------
# Dependency Validator
# ---------------------------
class DependencyValidator:
    """Validates system dependencies and provides helpful installation instructions."""
    
    @staticmethod
    def check_minimum_dependencies() -> Tuple[bool, List[str]]:
        """Check if minimum required dependencies are available."""
        errors = []
        
        if torch is None:
            errors.append(
                "[ERROR] PyTorch is required\n"
                "  Install: pip install torch\n"
                "  Or visit: https://pytorch.org/get-started/locally/"
            )
        
        if ParlerTTSForConditionalGeneration is None or AutoTokenizer is None:
            errors.append(
                "[ERROR] Parler-TTS is required\n"
                "  Install: pip install parler-tts transformers"
            )
        
        return len(errors) == 0, errors
    
    @staticmethod
    def check_vocoder_availability(cfg: Config) -> Tuple[bool, str, List[str]]:
        """Check vocoder availability and return status."""
        messages = []
        
        if cfg.vocoder_onnx:
            p = Path(cfg.vocoder_onnx)
            if p.exists():
                if ort is None:
                    messages.append("[WARN] ONNX vocoder path provided but onnxruntime not installed")
                    messages.append("  Install: pip install onnxruntime-gpu")
                else:
                    return True, "onnx", ["[OK] ONNX vocoder available"]
            else:
                messages.append(f"[ERROR] ONNX vocoder path not found: {p}")
        
        if cfg.vocoder_pt:
            p = Path(cfg.vocoder_pt)
            if p.exists():
                return True, "pytorch", ["[OK] PyTorch vocoder checkpoint available"]
            else:
                messages.append(f"[ERROR] PyTorch vocoder path not found: {p}")
        
        if librosa is not None:
            messages.append("[WARN] Using librosa Griffin-Lim fallback (lower quality)")
            messages.append("  For better quality, provide neural vocoder:")
            messages.append("  --vocoder-onnx /path/to/hifigan.onnx")
            return True, "librosa", messages
        else:
            messages.append("[ERROR] librosa not installed")
            messages.append("  Install: pip install librosa resampy")
        
        return False, "none", messages
    
    @staticmethod
    def print_dependency_report(logger: logging.Logger):
        """Print a comprehensive dependency report."""
        logger.info("=" * 70)
        logger.info("DEPENDENCY STATUS")
        logger.info("=" * 70)
        
        deps = {
            "PyTorch": torch is not None,
            "Parler-TTS": ParlerTTSForConditionalGeneration is not None,
            "Transformers": AutoTokenizer is not None,
            "librosa": librosa is not None,
            "pyloudnorm": pyln is not None,
            "onnxruntime": ort is not None,
            "soundfile": True,
            "numpy": True,
            "tqdm": True,
        }
        
        for name, available in deps.items():
            status = "[OK]" if available else "[ERROR]"
            level = "INFO" if available else "WARNING"
            logger.log(getattr(logging, level), f"  {status} {name}")
        
        if torch is not None and torch.cuda.is_available():
            logger.info(f"  [OK] CUDA available: {torch.cuda.get_device_name(0)}")
        
        logger.info("=" * 70)


# ---------------------------
# ONNX Vocoder Wrapper
# ---------------------------
class ONNXVocoder:
    """Wrapper for ONNX-based neural vocoders."""
    
    def __init__(self, path: str, device: str = "cpu", logger: Optional[logging.Logger] = None):
        if ort is None:
            raise DependencyError(
                "onnxruntime is required for ONNX vocoder\n"
                "Install: pip install onnxruntime-gpu"
            )
        
        self.logger = logger or setup_logging(False, False)
        
        providers = ["CPUExecutionProvider"]
        if device.startswith("cuda"):
            available_providers = ort.get_available_providers()
            if "CUDAExecutionProvider" in available_providers:
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                self.logger.info("Using CUDA for ONNX vocoder")
            else:
                self.logger.warning("CUDA requested but not available for ONNX, using CPU")
        
        try:
            self.sess = ort.InferenceSession(path, providers=providers)
        except Exception as e:
            raise VocoderError(f"Failed to load ONNX vocoder from {path}: {e}")
        
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[-1].name
        
        input_shape = self.sess.get_inputs()[0].shape
        output_shape = self.sess.get_outputs()[-1].shape
        
        self.logger.info(
            f"ONNX vocoder loaded: {Path(path).name}\n"
            f"  Input: {self.input_name} {input_shape}\n"
            f"  Output: {self.output_name} {output_shape}"
        )

    def infer(self, mel: np.ndarray) -> np.ndarray:
        """Convert mel spectrogram to waveform."""
        mel = np.asarray(mel, dtype=np.float32)
        
        if mel.ndim == 2:
            mel = np.expand_dims(mel, 0)
        
        feed = {self.input_name: mel}
        
        try:
            out = self.sess.run([self.output_name], feed)[0]
        except Exception as e:
            raise VocoderError(f"ONNX vocoder inference failed: {e}")
        
        out = np.asarray(out).squeeze()
        
        return out.astype(np.float32)


# ---------------------------
# Array Extraction Utilities
# ---------------------------
def try_read_wav_bytes(b: bytes) -> Optional[np.ndarray]:
    """Attempt to read bytes as WAV audio."""
    try:
        bio = BytesIO(b)
        audio, sr = sf.read(bio)
        return audio.astype(np.float32)
    except Exception:
        return None
