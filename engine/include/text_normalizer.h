#pragma once
// Rule-based Chinese/English text normalizer for IndexTTS 1.5 (zero external deps).
// Converts Arabic/fullwidth numerals, dates, times, phones, currencies, percentages,
// fractions, ranges, decimals, and English contractions into pronounceable words
// before SentencePiece BPE tokenization (whose vocab contains no bare ASCII digits).

#include <string>

namespace indextts {

/// Normalize numbers, dates, times, phones, currencies, symbols, and common English
/// contractions in UTF-8 text. Preserves IndexTTS pinyin-tone annotations (e.g. zhong4).
/// Telephone/code digits pronounce '1' as "一".
std::string normalize_text_for_tts(const std::string& text);

}  // namespace indextts
