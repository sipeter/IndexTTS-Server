// text_normalizer.cpp — Pure C++17 rule-based text normalizer for IndexTTS 1.5
//
// IndexTTS 1.5's SentencePiece vocabulary (bpe.model, 12000 pieces) contains NO
// standalone ASCII digit tokens ('0'-'9') and NO byte-fallback tokens; the only
// digit-bearing pieces are Mandarin pinyin-tone tokens (A1..ZUO5). Any bare
// digit fed to SentencePiece encodes as <unk> (id=2), causing garbled audio.
//
// This module runs BEFORE punctuation mapping in TextProcessor::normalize() so
// decimals ('.'), times/ratios (':'), currencies ('$'), and ranges/negatives ('-')
// are parsed before punctuation replacement rewrites them.

#include "text_normalizer.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace indextts {
namespace {

// ============================================================================
// UTF-8 utilities
// ============================================================================

uint32_t utf8_decode(const char*& p, const char* end) {
    if (p >= end) return 0xFFFD;
    uint8_t c = static_cast<uint8_t>(*p);
    uint32_t cp = 0;
    int extra = 0;
    if (c < 0x80) {
        cp = c;
        extra = 0;
    } else if (c < 0xC0) {
        ++p;
        return 0xFFFD;
    } else if (c < 0xE0) {
        cp = c & 0x1F;
        extra = 1;
    } else if (c < 0xF0) {
        cp = c & 0x0F;
        extra = 2;
    } else if (c < 0xF8) {
        cp = c & 0x07;
        extra = 3;
    } else {
        ++p;
        return 0xFFFD;
    }
    ++p;
    for (int i = 0; i < extra && p < end; ++i, ++p) {
        uint8_t b = static_cast<uint8_t>(*p);
        if ((b & 0xC0) != 0x80) return 0xFFFD;
        cp = (cp << 6) | (b & 0x3F);
    }
    return cp;
}

void utf8_encode(uint32_t cp, std::string& out) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool is_cjk(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) ||
           (cp >= 0x3400 && cp <= 0x4DBF) ||
           (cp >= 0x20000 && cp <= 0x2A6DF) ||
           (cp >= 0xF900 && cp <= 0xFAFF);
}

bool is_ascii_digit(char c) {
    return c >= '0' && c <= '9';
}

bool is_ascii_alpha(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

bool is_ascii_alnum(char c) {
    return is_ascii_alpha(c) || is_ascii_digit(c);
}

char to_lower_ascii(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

char to_upper_ascii(char c) {
    return (c >= 'a' && c <= 'z') ? static_cast<char>(c - 'a' + 'A') : c;
}

std::string to_lower_str(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) out.push_back(to_lower_ascii(c));
    return out;
}

std::string to_upper_str(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) out.push_back(to_upper_ascii(c));
    return out;
}

bool starts_with_at(const std::string& s, size_t pos, std::string_view prefix) {
    return pos + prefix.size() <= s.size() &&
           s.compare(pos, prefix.size(), prefix.data(), prefix.size()) == 0;
}

bool ends_with_before(const std::string& s, size_t pos, std::string_view suffix) {
    return pos >= suffix.size() &&
           s.compare(pos - suffix.size(), suffix.size(), suffix.data(), suffix.size()) == 0;
}

// ============================================================================
// Step 1: Fullwidth -> halfwidth normalization
// ============================================================================

std::string normalize_fullwidth(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    const char* p = text.data();
    const char* end = p + text.size();
    while (p < end) {
        const char* start = p;
        uint32_t cp = utf8_decode(p, end);
        if (cp >= 0xFF10 && cp <= 0xFF19) {  // ０-９
            out.push_back(static_cast<char>('0' + (cp - 0xFF10)));
        } else if (cp >= 0xFF21 && cp <= 0xFF3A) {  // Ａ-Ｚ
            out.push_back(static_cast<char>('A' + (cp - 0xFF21)));
        } else if (cp >= 0xFF41 && cp <= 0xFF5A) {  // ａ-ｚ
            out.push_back(static_cast<char>('a' + (cp - 0xFF41)));
        } else if (cp == 0xFF05) {  // ％
            out.push_back('%');
        } else if (cp == 0xFF0B) {  // ＋
            out.push_back('+');
        } else if (cp == 0xFF0D || cp == 0x2212) {  // － / −
            out.push_back('-');
        } else if (cp == 0xFF0F) {  // ／
            out.push_back('/');
        } else if (cp == 0xFF0E) {  // ．
            out.push_back('.');
        } else if (cp == 0xFF04) {  // ＄
            out.push_back('$');
        } else if (cp == 0xFFE5) {  // ￥ -> ¥ (U+00A5)
            out += "\xC2\xA5";
        } else if (cp == 0x3000) {  // fullwidth space
            out.push_back(' ');
        } else {
            out.append(start, p);
        }
    }
    return out;
}

// ============================================================================
// Step 2: Pinyin tone protection (matches official front.py semantics)
// ============================================================================

constexpr uint32_t kPlaceholderBase = 0xE100;
constexpr size_t kMaxPlaceholders = 256;

bool is_placeholder_cp(uint32_t cp) {
    return cp >= kPlaceholderBase && cp < kPlaceholderBase + kMaxPlaceholders;
}

// Valid Mandarin pinyin base syllables (lowercase, using 'v' for 'ü').
const std::unordered_set<std::string>& valid_pinyin_syllables() {
    static const std::unordered_set<std::string> s = {
        "a", "ai", "an", "ang", "ao",
        "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian", "biao", "bie", "bin", "bing", "bo", "bu",
        "ca", "cai", "can", "cang", "cao", "ce", "cen", "ceng", "cha", "chai", "chan", "chang", "chao", "che", "chen", "cheng", "chi", "chong", "chou", "chu", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo", "ci", "cong", "cou", "cu", "cuan", "cui", "cun", "cuo",
        "da", "dai", "dan", "dang", "dao", "de", "dei", "den", "deng", "di", "dia", "dian", "diao", "die", "ding", "diu", "dong", "dou", "du", "duan", "dui", "dun", "duo",
        "e", "ei", "en", "eng", "er",
        "fa", "fan", "fang", "fei", "fen", "feng", "fiao", "fo", "fou", "fu",
        "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong", "gou", "gu", "gua", "guai", "guan", "guang", "gui", "gun", "guo",
        "ha", "hai", "han", "hang", "hao", "he", "hei", "hen", "heng", "hm", "hng", "hong", "hou", "hu", "hua", "huai", "huan", "huang", "hui", "hun", "huo",
        "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong", "jiu", "ju", "juan", "jue", "jun", "jv", "jvan", "jve", "jvn",
        "ka", "kai", "kan", "kang", "kao", "ke", "kei", "ken", "keng", "kong", "kou", "ku", "kua", "kuai", "kuan", "kuang", "kui", "kun", "kuo",
        "la", "lai", "lan", "lang", "lao", "le", "lei", "leng", "li", "lia", "lian", "liang", "liao", "lie", "lin", "ling", "liu", "lo", "long", "lou", "lu", "luan", "lue", "lun", "luo", "lv", "lve",
        "m", "ma", "mai", "man", "mang", "mao", "me", "mei", "men", "meng", "mi", "mian", "miao", "mie", "min", "ming", "miu", "mo", "mou", "mu",
        "n", "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ng", "ni", "nian", "niang", "niao", "nie", "nin", "ning", "niu", "nong", "nou", "nu", "nuan", "nue", "nun", "nuo", "nv", "nve",
        "o", "ou",
        "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi", "pian", "piao", "pie", "pin", "ping", "po", "pou", "pu",
        "qi", "qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiong", "qiu", "qu", "quan", "que", "qun", "qv", "qvan", "qve", "qvn",
        "ran", "rang", "rao", "re", "ren", "reng", "ri", "rong", "rou", "ru", "rua", "ruan", "rui", "run", "ruo",
        "sa", "sai", "san", "sang", "sao", "se", "sen", "seng", "sha", "shai", "shan", "shang", "shao", "she", "shei", "shen", "sheng", "shi", "shou", "shu", "shua", "shuai", "shuan", "shuang", "shui", "shun", "shuo", "si", "song", "sou", "su", "suan", "sui", "sun", "suo",
        "ta", "tai", "tan", "tang", "tao", "te", "tei", "teng", "ti", "tian", "tiao", "tie", "ting", "tong", "tou", "tu", "tuan", "tui", "tun", "tuo",
        "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu",
        "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan", "xue", "xun", "xv", "xvan", "xve", "xvn",
        "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu", "yuan", "yue", "yun",
        "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zha", "zhai", "zhan", "zhang", "zhao", "zhe", "zhei", "zhen", "zheng", "zhi", "zhong", "zhou", "zhu", "zhua", "zhuai", "zhuan", "zhuang", "zhui", "zhun", "zhuo", "zi", "zong", "zou", "zu", "zuan", "zui", "zun", "zuo",
    };
    return s;
}

std::string normalize_pinyin_token(const std::string& raw_syllable, char tone) {
    std::string low = to_lower_str(raw_syllable);
    // Normalize jqx + u -> v (matching official front.py correct_pinyin)
    if (!low.empty() && (low[0] == 'j' || low[0] == 'q' || low[0] == 'x') &&
        low.size() >= 2 && low[1] == 'u') {
        low[1] = 'v';
    }
    std::string upper = to_upper_str(low);
    upper.push_back(tone);
    return upper;
}

std::pair<std::string, std::vector<std::string>> protect_pinyin_tones(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    std::vector<std::string> saved;

    const auto& syllables = valid_pinyin_syllables();
    size_t i = 0;
    while (i < text.size()) {
        // Check if a pinyin token starts at i (must not be preceded by ASCII alpha/digit)
        bool left_ok = (i == 0) || !is_ascii_alnum(text[i - 1]);
        if (left_ok && saved.size() < kMaxPlaceholders) {
            size_t j = i;
            std::string syll;
            while (j < text.size()) {
                if (is_ascii_alpha(text[j])) {
                    syll.push_back(to_lower_ascii(text[j]));
                    ++j;
                } else if (starts_with_at(text, j, "\xC3\xBC") || starts_with_at(text, j, "\xC3\x9C")) {
                    // UTF-8 ü / Ü
                    syll.push_back('v');
                    j += 2;
                } else {
                    break;
                }
            }
            if (!syll.empty() && j < text.size() && text[j] >= '1' && text[j] <= '5') {
                char tone = text[j];
                bool right_ok = (j + 1 >= text.size()) || !is_ascii_alnum(text[j + 1]);
                // Avoid misclassifying single-letter tech/version tokens like a1, m2, v3, n4, o2
                if (right_ok && syll.size() >= 2 && syllables.count(syll)) {
                    uint32_t ph = kPlaceholderBase + static_cast<uint32_t>(saved.size());
                    saved.push_back(normalize_pinyin_token(syll, tone));
                    utf8_encode(ph, out);
                    i = j + 1;
                    continue;
                }
            }
        }
        out.push_back(text[i++]);
    }
    return {out, saved};
}

std::string restore_placeholders(const std::string& text, const std::vector<std::string>& saved) {
    if (saved.empty()) return text;
    std::string out;
    out.reserve(text.size() + saved.size() * 6);
    const char* p = text.data();
    const char* end = p + text.size();
    while (p < end) {
        const char* start = p;
        uint32_t cp = utf8_decode(p, end);
        if (is_placeholder_cp(cp)) {
            size_t idx = static_cast<size_t>(cp - kPlaceholderBase);
            if (idx < saved.size()) {
                out += saved[idx];
                continue;
            }
        }
        out.append(start, p);
    }
    return out;
}

// Expand common English "'s" contractions: what's -> what is, etc.
std::string expand_english_contractions(const std::string& text) {
    static const std::unordered_set<std::string> kWords = {
        "what", "where", "who", "which", "how", "there", "here",
        "it", "she", "he", "that", "this"
    };
    std::string out;
    out.reserve(text.size() + 16);
    size_t i = 0;
    while (i < text.size()) {
        if (is_ascii_alpha(text[i]) && (i == 0 || !is_ascii_alpha(text[i - 1]))) {
            size_t j = i;
            while (j < text.size() && is_ascii_alpha(text[j])) ++j;
            if (j + 1 < text.size() && text[j] == '\'' &&
                (text[j + 1] == 's' || text[j + 1] == 'S') &&
                (j + 2 >= text.size() || !is_ascii_alpha(text[j + 2]))) {
                std::string word = text.substr(i, j - i);
                if (kWords.count(to_lower_str(word))) {
                    out += word;
                    out += " is";
                    i = j + 2;
                    continue;
                }
            }
            out.append(text, i, j - i);
            i = j;
        } else {
            out.push_back(text[i++]);
        }
    }
    return out;
}

// ============================================================================
// Number-to-Chinese helpers (telephone/code '1' -> "一")
// ============================================================================

constexpr std::array<const char*, 10> kCnDigits = {
    "零", "一", "二", "三", "四", "五", "六", "七", "八", "九"
};

std::string cn_digits_by_digit(std::string_view digits) {
    std::string out;
    out.reserve(digits.size() * 3);
    for (char c : digits) {
        if (is_ascii_digit(c)) {
            out += kCnDigits[static_cast<size_t>(c - '0')];
        }
    }
    return out;
}

// Convert a 1..4 digit section (0..9999) to Chinese.
// If leading_zero_needed is true and value < 1000 (and value > 0), prepend "零".
std::string cn_section(int val, bool is_highest_section) {
    static constexpr std::array<const char*, 4> kUnits = {"", "十", "百", "千"};
    if (val == 0) return "";
    int d[4] = {val % 10, (val / 10) % 10, (val / 100) % 10, (val / 1000) % 10};
    std::string out;
    bool need_zero = false;
    bool started = false;
    for (int pos = 3; pos >= 0; --pos) {
        int digit = d[pos];
        if (digit == 0) {
            if (started) need_zero = true;
            continue;
        }
        if (need_zero) {
            out += "零";
            need_zero = false;
        }
        // Standard Mandarin: 10..19 at highest section reads "十X", not "一十X"
        if (!(pos == 1 && digit == 1 && !started && is_highest_section)) {
            out += kCnDigits[static_cast<size_t>(digit)];
        }
        out += kUnits[static_cast<size_t>(pos)];
        started = true;
    }
    return out;
}

std::string cn_integer(std::string_view raw_digits) {
    // Strip leading zeros
    size_t first_nz = 0;
    while (first_nz < raw_digits.size() && raw_digits[first_nz] == '0') ++first_nz;
    if (first_nz == raw_digits.size()) return "零";
    std::string_view digits = raw_digits.substr(first_nz);

    // For very long integers (> 12 digits), read digit-by-digit cleanly
    if (digits.size() > 12) {
        return cn_digits_by_digit(raw_digits);
    }

    // Split into 4-digit sections from right: [ones, wan, yi]
    static constexpr std::array<const char*, 3> kBigUnits = {"", "万", "亿"};
    std::vector<int> sections;
    for (size_t end = digits.size(); end > 0;) {
        size_t start = (end >= 4) ? (end - 4) : 0;
        int val = 0;
        for (size_t k = start; k < end; ++k) {
            val = val * 10 + (digits[k] - '0');
        }
        sections.push_back(val);
        end = start;
    }

    std::string out;
    bool prev_nonzero = false;
    bool need_zero_between = false;
    for (int s = static_cast<int>(sections.size()) - 1; s >= 0; --s) {
        int val = sections[static_cast<size_t>(s)];
        if (val == 0) {
            if (prev_nonzero) need_zero_between = true;
            continue;
        }
        if (prev_nonzero && (need_zero_between || val < 1000)) {
            out += "零";
        }
        bool is_highest = !prev_nonzero;
        out += cn_section(val, is_highest);
        out += kBigUnits[static_cast<size_t>(s)];
        prev_nonzero = true;
        need_zero_between = false;
    }
    return out.empty() ? "零" : out;
}

std::string cn_decimal(std::string_view int_part, std::string_view frac_part) {
    std::string out = int_part.empty() ? "零" : cn_integer(int_part);
    if (!frac_part.empty()) {
        out += "点";
        out += cn_digits_by_digit(frac_part);
    }
    return out;
}

std::string cn_clock_time(int hour, int minute, int second) {
    std::string out;
    if (hour == 2) {
        out += "两点";
    } else {
        out += cn_integer(std::to_string(hour)) + "点";
    }
    if (second < 0) {
        if (minute == 0) {
            out += "整";
        } else {
            if (minute < 10) out += "零";
            out += cn_integer(std::to_string(minute)) + "分";
        }
    } else {
        if (minute < 10) out += "零";
        out += cn_integer(std::to_string(minute)) + "分";
        if (second < 10) out += "零";
        out += cn_integer(std::to_string(second)) + "秒";
    }
    return out;
}

// ============================================================================
// Number-to-English helpers
// ============================================================================

constexpr std::array<const char*, 20> kEnOnes = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen"
};

constexpr std::array<const char*, 10> kEnTens = {
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"
};

constexpr std::array<const char*, 5> kEnScales = {
    "", "thousand", "million", "billion", "trillion"
};

std::string en_under_thousand(int n) {
    std::string out;
    int h = n / 100;
    int rem = n % 100;
    if (h > 0) {
        out += kEnOnes[static_cast<size_t>(h)];
        out += " hundred";
        if (rem > 0) out += " ";
    }
    if (rem >= 20) {
        out += kEnTens[static_cast<size_t>(rem / 10)];
        if (rem % 10 > 0) {
            out += " ";
            out += kEnOnes[static_cast<size_t>(rem % 10)];
        }
    } else if (rem > 0) {
        out += kEnOnes[static_cast<size_t>(rem)];
    }
    return out;
}

std::string en_digits_by_digit(std::string_view digits) {
    std::string out;
    for (char c : digits) {
        if (!is_ascii_digit(c)) continue;
        if (!out.empty()) out.push_back(' ');
        out += kEnOnes[static_cast<size_t>(c - '0')];
    }
    return out;
}

std::string en_integer(std::string_view raw_digits) {
    size_t first_nz = 0;
    while (first_nz < raw_digits.size() && raw_digits[first_nz] == '0') ++first_nz;
    if (first_nz == raw_digits.size()) return "zero";
    std::string_view digits = raw_digits.substr(first_nz);
    if (digits.size() > 15) return en_digits_by_digit(raw_digits);

    std::vector<int> groups;
    for (size_t end = digits.size(); end > 0;) {
        size_t start = (end >= 3) ? (end - 3) : 0;
        int val = 0;
        for (size_t k = start; k < end; ++k) val = val * 10 + (digits[k] - '0');
        groups.push_back(val);
        end = start;
    }

    std::string out;
    for (int g = static_cast<int>(groups.size()) - 1; g >= 0; --g) {
        int val = groups[static_cast<size_t>(g)];
        if (val == 0) continue;
        if (!out.empty()) out.push_back(' ');
        out += en_under_thousand(val);
        if (g > 0) {
            out.push_back(' ');
            out += kEnScales[static_cast<size_t>(g)];
        }
    }
    return out.empty() ? "zero" : out;
}

std::string en_decimal(std::string_view int_part, std::string_view frac_part) {
    std::string out = int_part.empty() ? "zero" : en_integer(int_part);
    if (!frac_part.empty()) {
        out += " point ";
        out += en_digits_by_digit(frac_part);
    }
    return out;
}

// ============================================================================
// Context language detection (mirrors SpeechNumberNormalizer.kt policy)
// ============================================================================

enum class NumLang { kNone, kChinese, kEnglish };

bool is_clause_boundary(uint32_t cp) {
    return cp == '.' || cp == ',' || cp == '!' || cp == '?' || cp == ';' ||
           cp == '\n' || cp == '\r' ||
           cp == 0x3002 || cp == 0xFF0C || cp == 0xFF01 || cp == 0xFF1F || cp == 0xFF1B;
}

NumLang scan_lang_right(const std::string& text, size_t start) {
    const char* p = text.data() + start;
    const char* end = text.data() + text.size();
    while (p < end) {
        const char* cur = p;
        uint32_t cp = utf8_decode(p, end);
        if (is_clause_boundary(cp)) return NumLang::kNone;
        if (is_placeholder_cp(cp)) return NumLang::kChinese;
        if (is_cjk(cp)) return NumLang::kChinese;
        if (cp < 128 && is_ascii_alpha(static_cast<char>(cp))) {
            const char* wstart = cur;
            while (p < end && static_cast<unsigned char>(*p) < 128 && is_ascii_alpha(*p)) ++p;
            size_t wlen = static_cast<size_t>(p - wstart);
            if (wlen > 1 || (wlen == 1 && (*wstart == 'I' || *wstart == 'a'))) {
                return NumLang::kEnglish;
            }
            // Lone unit letter (G/K/D/V/A/M...) does not force English on its own
        }
    }
    return NumLang::kNone;
}

NumLang scan_lang_left(const std::string& text, size_t end_pos) {
    // Decode codepoints from 0..end_pos once for safe backward traversal
    std::vector<std::pair<size_t, uint32_t>> cps;
    const char* base = text.data();
    const char* p = base;
    const char* limit = base + end_pos;
    while (p < limit) {
        size_t off = static_cast<size_t>(p - base);
        uint32_t cp = utf8_decode(p, limit);
        cps.emplace_back(off, cp);
    }
    for (int idx = static_cast<int>(cps.size()) - 1; idx >= 0; --idx) {
        uint32_t cp = cps[static_cast<size_t>(idx)].second;
        if (is_clause_boundary(cp)) return NumLang::kNone;
        if (is_placeholder_cp(cp)) return NumLang::kChinese;
        if (is_cjk(cp)) return NumLang::kChinese;
        if (cp < 128 && is_ascii_alpha(static_cast<char>(cp))) {
            int wend = idx;
            while (idx > 0 && cps[static_cast<size_t>(idx - 1)].second < 128 &&
                   is_ascii_alpha(static_cast<char>(cps[static_cast<size_t>(idx - 1)].second))) {
                --idx;
            }
            int wlen = wend - idx + 1;
            char ch = static_cast<char>(cps[static_cast<size_t>(idx)].second);
            if (wlen > 1 || (wlen == 1 && (ch == 'I' || ch == 'a'))) {
                return NumLang::kEnglish;
            }
        }
    }
    return NumLang::kNone;
}

bool is_english_context(const std::string& text, size_t span_start, size_t span_end) {
    NumLang right = scan_lang_right(text, span_end);
    if (right == NumLang::kEnglish) return true;
    if (right == NumLang::kChinese) return false;
    NumLang left = scan_lang_left(text, span_start);
    return left == NumLang::kEnglish;
}

// Append English replacement with spacing so words don't fuse with adjacent Latin letters.
void append_english_phrase(std::string& out, const std::string& text,
                           size_t span_start, size_t span_end,
                           const std::string& phrase) {
    if (!out.empty() && is_ascii_alnum(out.back())) {
        out.push_back(' ');
    }
    out += phrase;
    if (span_end < text.size() && is_ascii_alnum(text[span_end])) {
        out.push_back(' ');
    }
}

// ============================================================================
// Pattern match helpers on UTF-8 string
// ============================================================================

bool is_known_cn_hotline(std::string_view d) {
    static const std::unordered_set<std::string_view> kHotlines = {
        "110", "114", "119", "120", "122",
        "10000", "10010", "10086", "12306", "12315", "12345",
        "95533", "95555", "95588", "95599"
    };
    return kHotlines.count(d) > 0;
}

bool is_cn_measure_unit_at(const std::string& s, size_t pos) {
    static const std::array<std::string_view, 28> kUnits = {
        "元", "块", "角", "分", "万", "亿", "个", "名", "岁", "天",
        "年", "月", "日", "号", "周", "次", "倍", "米", "斤", "克",
        "章", "回", "节", "页", "层", "楼", "度", "人"
    };
    for (auto u : kUnits) {
        if (starts_with_at(s, pos, u)) return true;
    }
    return false;
}

bool is_cn_ordinal_prefix_before(const std::string& s, size_t pos) {
    static const std::array<std::string_view, 4> kPrefixes = {"第", "初", "老", "共"};
    for (auto p : kPrefixes) {
        if (ends_with_before(s, pos, p)) return true;
    }
    return false;
}

// Parse optional thousand-separated integer or plain integer starting at pos.
// Returns {end_pos, cleaned_digits, had_thousand_commas}.
struct ParsedInt {
    size_t end = 0;
    std::string digits;
    bool has_commas = false;
};

ParsedInt parse_integer_at(const std::string& s, size_t pos) {
    ParsedInt r;
    if (pos >= s.size() || !is_ascii_digit(s[pos])) return r;
    // Try thousand-separated first: [1-9][0-9]{0,2}(,[0-9]{3})+
    if (s[pos] >= '1' && s[pos] <= '9') {
        size_t j = pos;
        while (j < s.size() && is_ascii_digit(s[j]) && (j - pos) < 3) ++j;
        if (j < s.size() && s[j] == ',' && j + 3 < s.size() &&
            is_ascii_digit(s[j + 1]) && is_ascii_digit(s[j + 2]) && is_ascii_digit(s[j + 3]) &&
            (j + 4 >= s.size() || !is_ascii_digit(s[j + 4]))) {
            std::string cleaned = s.substr(pos, j - pos);
            size_t k = j;
            while (k + 3 < s.size() && s[k] == ',' &&
                   is_ascii_digit(s[k + 1]) && is_ascii_digit(s[k + 2]) && is_ascii_digit(s[k + 3]) &&
                   (k + 4 >= s.size() || !is_ascii_digit(s[k + 4]))) {
                cleaned.append(s, k + 1, 3);
                k += 4;
            }
            r.end = k;
            r.digits = std::move(cleaned);
            r.has_commas = true;
            return r;
        }
    }
    size_t j = pos;
    while (j < s.size() && is_ascii_digit(s[j])) ++j;
    r.end = j;
    r.digits = s.substr(pos, j - pos);
    return r;
}

// Parse number (optional commas + optional single decimal part) at pos.
struct ParsedNumber {
    size_t end = 0;
    std::string int_part;
    std::string frac_part;
    bool has_commas = false;
    bool valid = false;
};

ParsedNumber parse_simple_number_at(const std::string& s, size_t pos) {
    ParsedNumber r;
    ParsedInt pi = parse_integer_at(s, pos);
    if (pi.end == 0) return r;
    r.int_part = std::move(pi.digits);
    r.has_commas = pi.has_commas;
    r.end = pi.end;
    r.valid = true;
    if (r.end + 1 < s.size() && s[r.end] == '.' && is_ascii_digit(s[r.end + 1])) {
        size_t j = r.end + 1;
        while (j < s.size() && is_ascii_digit(s[j])) ++j;
        // Only treat as simple decimal if NOT followed by another '.<digit>' (version/IP)
        if (!(j + 1 < s.size() && s[j] == '.' && is_ascii_digit(s[j + 1]))) {
            r.frac_part = s.substr(r.end + 1, j - (r.end + 1));
            r.end = j;
        }
    }
    return r;
}

int parse_small_int(std::string_view sv) {
    int v = 0;
    for (char c : sv) v = v * 10 + (c - '0');
    return v;
}

bool is_ratio_prefix_before(const std::string& s, size_t pos) {
    // Check up to 18 bytes before pos for ratio keywords
    size_t lookback = (pos > 18) ? (pos - 18) : 0;
    std::string_view win(s.data() + lookback, pos - lookback);
    static const std::array<std::string_view, 7> kWords = {
        "比分", "比例", "比值", "战成", "战平", "领先", "落后"
    };
    for (auto w : kWords) {
        if (win.find(w) != std::string_view::npos) return true;
    }
    return false;
}

bool is_cn_year_range_suffix(const std::string& s, size_t pos) {
    return starts_with_at(s, pos, "年") || starts_with_at(s, pos, "年代");
}

bool match_range_sep(const std::string& s, size_t pos, size_t& sep_len, bool& is_hyphen) {
    if (pos >= s.size()) return false;
    if (s[pos] == '~') { sep_len = 1; is_hyphen = false; return true; }
    if (s[pos] == '-') { sep_len = 1; is_hyphen = true; return true; }
    if (starts_with_at(s, pos, "～")) { sep_len = 3; is_hyphen = false; return true; }
    if (starts_with_at(s, pos, "—")) { sep_len = 3; is_hyphen = false; return true; }
    if (starts_with_at(s, pos, "–")) { sep_len = 3; is_hyphen = false; return true; }
    return false;
}

bool is_valid_negative_prefix(const std::string& s, size_t minus_pos) {
    if (minus_pos == 0) return true;
    char prev = s[minus_pos - 1];
    if (prev == ' ' || prev == '\t' || prev == '\n' || prev == '\r' ||
        prev == ',' || prev == ';' || prev == ':' || prev == '(' || prev == '[' ||
        prev == '=' || prev == '<' || prev == '>') {
        return true;
    }
    if (is_ascii_alnum(prev)) return false;
    // Allow Chinese punctuation or CJK character directly before minus (e.g. "温度-5", "是-12.5")
    static const std::array<std::string_view, 12> kOkBefore = {
        "，", "。", "！", "？", "：", "；", "（", "【", "是", "为", "到", "至"
    };
    for (auto p : kOkBefore) {
        if (ends_with_before(s, minus_pos, p)) return true;
    }
    // Also allow any CJK char right before '-'
    const char* base = s.data();
    size_t scan = (minus_pos >= 4) ? (minus_pos - 4) : 0;
    while (scan < minus_pos && (static_cast<unsigned char>(s[scan]) & 0xC0) == 0x80) ++scan;
    const char* p = base + scan;
    const char* limit = base + minus_pos;
    uint32_t last_cp = 0;
    while (p < limit) last_cp = utf8_decode(p, limit);
    return is_cjk(last_cp);
}

// ============================================================================
// Step 3: Main single-pass numeric & symbol normalizer
// ============================================================================

std::string normalize_numbers_and_symbols(const std::string& s) {
    std::string out;
    out.reserve(s.size() * 2);

    size_t i = 0;
    while (i < s.size()) {
        // ------------------------------------------------------------------
        // A. Currency prefix: ¥ / $ / € / £ followed by number
        // ------------------------------------------------------------------
        {
            std::string_view cur_cn;
            std::string_view cur_en;
            size_t sym_len = 0;
            bool force_cn = false;
            if (starts_with_at(s, i, "\xC2\xA5")) {  // ¥
                sym_len = 2;
                cur_cn = "元";
                cur_en = "yuan";
                force_cn = true;
            } else if (s[i] == '$' && (i == 0 || !is_ascii_alpha(s[i - 1]))) {
                sym_len = 1;
                cur_cn = "美元";
                cur_en = "dollars";
            } else if (starts_with_at(s, i, "\xE2\x82\xAC")) {  // €
                sym_len = 3;
                cur_cn = "欧元";
                cur_en = "euros";
            } else if (starts_with_at(s, i, "\xC2\xA3")) {  // £
                sym_len = 2;
                cur_cn = "英镑";
                cur_en = "pounds";
            }
            if (sym_len > 0) {
                size_t j = i + sym_len;
                while (j < s.size() && s[j] == ' ') ++j;
                ParsedNumber num = parse_simple_number_at(s, j);
                if (num.valid) {
                    bool en = !force_cn && is_english_context(s, i, num.end);
                    if (en) {
                        std::string phrase = en_decimal(num.int_part, num.frac_part) + " " + std::string(cur_en);
                        append_english_phrase(out, s, i, num.end, phrase);
                        i = num.end;
                        continue;
                    }
                    // Check if a Chinese scale/currency unit already follows
                    size_t next = num.end;
                    std::string scale;
                    for (std::string_view sc : {"十", "百", "千", "万", "亿"}) {
                        if (starts_with_at(s, next, sc)) {
                            scale = std::string(sc);
                            next += sc.size();
                            break;
                        }
                    }
                    bool has_unit = starts_with_at(s, next, "元") || starts_with_at(s, next, "块") ||
                                    starts_with_at(s, next, "美元") || starts_with_at(s, next, "美金") ||
                                    starts_with_at(s, next, "欧元") || starts_with_at(s, next, "英镑");
                    out += cn_decimal(num.int_part, num.frac_part);
                    out += scale;
                    if (!has_unit) out += cur_cn;
                    i = next;
                    continue;
                }
            }
        }

        // ------------------------------------------------------------------
        // B. Negative sign before number: -12.5, -5℃, -10%, -2层
        // ------------------------------------------------------------------
        if (s[i] == '-' && i + 1 < s.size() && is_ascii_digit(s[i + 1]) &&
            is_valid_negative_prefix(s, i)) {
            ParsedNumber num = parse_simple_number_at(s, i + 1);
            if (num.valid) {
                bool en = is_english_context(s, i, num.end);
                // Temperature: -5℃ / -5°C / -5度
                size_t u = num.end;
                while (u < s.size() && s[u] == ' ') ++u;
                if (starts_with_at(s, u, "℃") || starts_with_at(s, u, "°C") || starts_with_at(s, u, "°c")) {
                    size_t ulen = starts_with_at(s, u, "℃") ? 3 : 3;  // ° is 2 bytes + C is 1 byte
                    if (en) {
                        append_english_phrase(out, s, i, u + ulen,
                                              "minus " + en_decimal(num.int_part, num.frac_part) + " degrees Celsius");
                    } else {
                        out += "零下" + cn_decimal(num.int_part, num.frac_part) + "摄氏度";
                    }
                    i = u + ulen;
                    continue;
                }
                if (!en && starts_with_at(s, num.end, "度")) {
                    out += "零下" + cn_decimal(num.int_part, num.frac_part) + "度";
                    i = num.end + 3;
                    continue;
                }
                // Percentage: -12.5%
                if (num.end < s.size() && s[num.end] == '%') {
                    if (en) {
                        append_english_phrase(out, s, i, num.end + 1,
                                              "minus " + en_decimal(num.int_part, num.frac_part) + " percent");
                    } else {
                        out += "负百分之" + cn_decimal(num.int_part, num.frac_part);
                    }
                    i = num.end + 1;
                    continue;
                }
                // General negative number
                if (en) {
                    append_english_phrase(out, s, i, num.end,
                                          "minus " + en_decimal(num.int_part, num.frac_part));
                } else {
                    out += "负" + cn_decimal(num.int_part, num.frac_part);
                }
                i = num.end;
                continue;
            }
        }

        // ------------------------------------------------------------------
        // C. Positive sign before number: +5
        // ------------------------------------------------------------------
        if (s[i] == '+' && i + 1 < s.size() && is_ascii_digit(s[i + 1]) &&
            (i == 0 || !is_ascii_alnum(s[i - 1]))) {
            ParsedNumber num = parse_simple_number_at(s, i + 1);
            if (num.valid) {
                bool en = is_english_context(s, i, num.end);
                if (en) {
                    append_english_phrase(out, s, i, num.end,
                                          "plus " + en_decimal(num.int_part, num.frac_part));
                } else {
                    out += "正" + cn_decimal(num.int_part, num.frac_part);
                }
                i = num.end;
                continue;
            }
        }

        // ------------------------------------------------------------------
        // D. Leading-dot decimal: .5 -> 零点五 / zero point five
        // ------------------------------------------------------------------
        if (s[i] == '.' && i + 1 < s.size() && is_ascii_digit(s[i + 1]) &&
            (i == 0 || !is_ascii_alnum(s[i - 1]))) {
            size_t j = i + 1;
            while (j < s.size() && is_ascii_digit(s[j])) ++j;
            std::string_view frac(s.data() + i + 1, j - (i + 1));
            bool en = is_english_context(s, i, j);
            if (en) {
                append_english_phrase(out, s, i, j, en_decimal("", frac));
            } else {
                out += cn_decimal("", frac);
            }
            i = j;
            continue;
        }

        // ------------------------------------------------------------------
        // E. Numeric sequence starting with ASCII digit
        // ------------------------------------------------------------------
        if (is_ascii_digit(s[i])) {
            // 1) ISO / slash date: YYYY-MM-DD or YYYY/MM/DD
            if ((i == 0 || (!is_ascii_alnum(s[i - 1]) && s[i - 1] != '-' && s[i - 1] != '/')) &&
                i + 7 < s.size() &&
                (s[i] == '1' || s[i] == '2') &&
                is_ascii_digit(s[i + 1]) && is_ascii_digit(s[i + 2]) && is_ascii_digit(s[i + 3]) &&
                (s[i + 4] == '-' || s[i + 4] == '/')) {
                char sep = s[i + 4];
                size_t m_start = i + 5;
                size_t m_end = m_start;
                while (m_end < s.size() && is_ascii_digit(s[m_end]) && m_end - m_start < 2) ++m_end;
                if (m_end > m_start && m_end < s.size() && s[m_end] == sep) {
                    size_t d_start = m_end + 1;
                    size_t d_end = d_start;
                    while (d_end < s.size() && is_ascii_digit(s[d_end]) && d_end - d_start < 2) ++d_end;
                    bool tail_ok = (d_end > d_start) &&
                                   (d_end >= s.size() || (!is_ascii_alnum(s[d_end]) && s[d_end] != '-' && s[d_end] != '/'));
                    if (tail_ok) {
                        int month = parse_small_int(std::string_view(s.data() + m_start, m_end - m_start));
                        int day = parse_small_int(std::string_view(s.data() + d_start, d_end - d_start));
                        if (month >= 1 && month <= 12 && day >= 1 && day <= 31) {
                            std::string_view yr(s.data() + i, 4);
                            bool en = is_english_context(s, i, d_end);
                            if (en) {
                                static constexpr std::array<const char*, 13> kMonths = {
                                    "", "January", "February", "March", "April", "May", "June",
                                    "July", "August", "September", "October", "November", "December"
                                };
                                std::string phrase = std::string(kMonths[static_cast<size_t>(month)]) + " " +
                                                     en_integer(std::to_string(day)) + ", " + en_integer(yr);
                                append_english_phrase(out, s, i, d_end, phrase);
                            } else {
                                out += cn_digits_by_digit(yr) + "年" +
                                       cn_integer(std::to_string(month)) + "月" +
                                       cn_integer(std::to_string(day)) + "日";
                            }
                            i = d_end;
                            continue;
                        }
                    }
                }
            }

            // 2) Hyphenated phone numbers: 0xx-xxxxxxxx / 0xxx-xxxxxxx / 400-xxx-xxxx / 800-xxx-xxxx
            if (i == 0 || !is_ascii_alnum(s[i - 1])) {
                size_t p1 = i;
                while (p1 < s.size() && is_ascii_digit(s[p1])) ++p1;
                size_t len1 = p1 - i;
                if (p1 < s.size() && s[p1] == '-') {
                    size_t p2 = p1 + 1;
                    while (p2 < s.size() && is_ascii_digit(s[p2])) ++p2;
                    size_t len2 = p2 - (p1 + 1);
                    // 010-88886666 / 0755-12345678
                    if ((len1 == 3 || len1 == 4) && s[i] == '0' && (len2 == 7 || len2 == 8) &&
                        (p2 >= s.size() || !is_ascii_alnum(s[p2]))) {
                        out += cn_digits_by_digit(std::string_view(s.data() + i, len1)) + " " +
                               cn_digits_by_digit(std::string_view(s.data() + p1 + 1, len2));
                        i = p2;
                        continue;
                    }
                    // 400-xxx-xxxx / 800-xxx-xxxx
                    if (len1 == 3 && (s.compare(i, 3, "400") == 0 || s.compare(i, 3, "800") == 0) &&
                        len2 == 3 && p2 < s.size() && s[p2] == '-') {
                        size_t p3 = p2 + 1;
                        while (p3 < s.size() && is_ascii_digit(s[p3])) ++p3;
                        size_t len3 = p3 - (p2 + 1);
                        if (len3 == 4 && (p3 >= s.size() || !is_ascii_alnum(s[p3]))) {
                            out += cn_digits_by_digit(std::string_view(s.data() + i, 3)) + " " +
                                   cn_digits_by_digit(std::string_view(s.data() + p1 + 1, 3)) + " " +
                                   cn_digits_by_digit(std::string_view(s.data() + p2 + 1, 4));
                            i = p3;
                            continue;
                        }
                    }
                }
            }

            // 3) Clock time (HH:MM or HH:MM:SS) and Ratios (A:B)
            {
                size_t p1 = i;
                while (p1 < s.size() && is_ascii_digit(s[p1])) ++p1;
                size_t colon_len = 0;
                if (p1 < s.size() && s[p1] == ':') colon_len = 1;
                else if (starts_with_at(s, p1, "：")) colon_len = 3;

                if (colon_len > 0 && p1 + colon_len < s.size() && is_ascii_digit(s[p1 + colon_len])) {
                    size_t p2_start = p1 + colon_len;
                    size_t p2 = p2_start;
                    while (p2 < s.size() && is_ascii_digit(s[p2])) ++p2;
                    size_t len1 = p1 - i;
                    size_t len2 = p2 - p2_start;

                    // Check optional :SS
                    int sec = -1;
                    size_t end_pos = p2;
                    size_t colon2_len = 0;
                    if (p2 < s.size() && s[p2] == ':') colon2_len = 1;
                    else if (starts_with_at(s, p2, "：")) colon2_len = 3;
                    if (colon2_len > 0 && p2 + colon2_len < s.size() && is_ascii_digit(s[p2 + colon2_len])) {
                        size_t p3_start = p2 + colon2_len;
                        size_t p3 = p3_start;
                        while (p3 < s.size() && is_ascii_digit(s[p3])) ++p3;
                        if (p3 - p3_start == 2) {
                            int cand_sec = parse_small_int(std::string_view(s.data() + p3_start, 2));
                            if (cand_sec >= 0 && cand_sec <= 59) {
                                sec = cand_sec;
                                end_pos = p3;
                            }
                        }
                    }

                    std::string_view a_sv(s.data() + i, len1);
                    std::string_view b_sv(s.data() + p2_start, len2);
                    bool ratio_ctx = is_ratio_prefix_before(s, i);
                    bool looks_clock = !ratio_ctx && len1 <= 2 && len2 == 2 &&
                                       parse_small_int(a_sv) <= 23 && parse_small_int(b_sv) <= 59;
                    if (looks_clock) {
                        int hh = parse_small_int(a_sv);
                        int mm = parse_small_int(b_sv);
                        bool en = is_english_context(s, i, end_pos);
                        if (en) {
                            std::string phrase = en_integer(std::to_string(hh));
                            if (mm == 0 && sec < 0) {
                                phrase += " o'clock";
                            } else {
                                phrase += (mm < 10) ? (" oh " + en_integer(std::to_string(mm)))
                                                    : (" " + en_integer(std::to_string(mm)));
                                if (sec >= 0) {
                                    phrase += (sec < 10) ? (" oh " + en_integer(std::to_string(sec)))
                                                         : (" " + en_integer(std::to_string(sec)));
                                }
                            }
                            append_english_phrase(out, s, i, end_pos, phrase);
                        } else {
                            out += cn_clock_time(hh, mm, sec);
                        }
                        i = end_pos;
                        continue;
                    }
                    // Ratio like 3:2, 16:9
                    if (sec < 0 && len1 <= 4 && len2 <= 4 &&
                        (p2 >= s.size() || !is_ascii_digit(s[p2]))) {
                        bool en = is_english_context(s, i, p2);
                        if (en) {
                            append_english_phrase(out, s, i, p2,
                                                  en_integer(a_sv) + " to " + en_integer(b_sv));
                        } else {
                            out += cn_integer(a_sv) + "比" + cn_integer(b_sv);
                        }
                        i = p2;
                        continue;
                    }
                }
            }

            // 4) Multi-dot version / IP (e.g. 1.5.2, 192.168.1.1)
            {
                size_t cur = i;
                std::vector<std::string_view> segs;
                while (cur < s.size() && is_ascii_digit(s[cur])) {
                    size_t seg_start = cur;
                    while (cur < s.size() && is_ascii_digit(s[cur])) ++cur;
                    segs.emplace_back(s.data() + seg_start, cur - seg_start);
                    if (cur + 1 < s.size() && s[cur] == '.' && is_ascii_digit(s[cur + 1])) {
                        ++cur;
                    } else {
                        break;
                    }
                }
                if (segs.size() >= 3) {
                    bool en = is_english_context(s, i, cur);
                    bool is_ip_like = (segs.size() == 4);
                    std::string phrase;
                    for (size_t k = 0; k < segs.size(); ++k) {
                        if (k > 0) phrase += en ? " point " : "点";
                        if (en) {
                            phrase += (segs[k].size() > 1 && segs[k][0] == '0')
                                ? en_digits_by_digit(segs[k])
                                : en_integer(segs[k]);
                        } else {
                            bool digit_by_digit = is_ip_like || segs[k].size() >= 3 ||
                                                  (segs[k].size() > 1 && segs[k][0] == '0');
                            phrase += digit_by_digit ? cn_digits_by_digit(segs[k])
                                                     : cn_integer(segs[k]);
                        }
                    }
                    if (en) {
                        append_english_phrase(out, s, i, cur, phrase);
                    } else {
                        out += phrase;
                    }
                    i = cur;
                    continue;
                }
            }

            // 5) Parse primary number (with optional thousand commas & single decimal)
            ParsedNumber num = parse_simple_number_at(s, i);
            if (!num.valid) {
                out.push_back(s[i++]);
                continue;
            }

            // 6) Explicit Chinese year / decade: 2026年, 1990年代, 09年, 26年12月
            if (num.frac_part.empty() && !num.has_commas &&
                (i == 0 || !is_ascii_digit(s[i - 1]))) {
                bool is_4d_year = num.int_part.size() == 4 &&
                                  (num.int_part[0] == '1' || num.int_part[0] == '2') &&
                                  is_cn_year_range_suffix(s, num.end);
                bool is_0x_year = num.int_part.size() == 2 && num.int_part[0] == '0' &&
                                  starts_with_at(s, num.end, "年");
                bool is_yy_month = num.int_part.size() == 2 && starts_with_at(s, num.end, "年") &&
                                   num.end + 3 < s.size() && is_ascii_digit(s[num.end + 3]);
                if (is_4d_year || is_0x_year || is_yy_month) {
                    out += cn_digits_by_digit(num.int_part);
                    i = num.end;
                    continue;
                }
            }

            // 7) Ranges: A~B, A～B, A-B (optional % on either side)
            {
                size_t after_a = num.end;
                bool a_pct = (after_a < s.size() && s[after_a] == '%');
                if (a_pct) ++after_a;
                size_t sep_pos = after_a;
                while (sep_pos < s.size() && s[sep_pos] == ' ') ++sep_pos;
                size_t sep_len = 0;
                bool is_hyphen = false;
                if (match_range_sep(s, sep_pos, sep_len, is_hyphen)) {
                    size_t b_pos = sep_pos + sep_len;
                    while (b_pos < s.size() && s[b_pos] == ' ') ++b_pos;
                    ParsedNumber num_b = parse_simple_number_at(s, b_pos);
                    // Only treat bare '-' as range when both numbers are reasonable (<= 4 int digits)
                    // and not part of an ASCII identifier
                    bool ok_range = num_b.valid &&
                                    (!is_hyphen || (num.int_part.size() <= 4 && num_b.int_part.size() <= 4 &&
                                                    (i == 0 || !is_ascii_alpha(s[i - 1]))));
                    if (ok_range) {
                        size_t end_b = num_b.end;
                        bool b_pct = (end_b < s.size() && s[end_b] == '%');
                        if (b_pct) ++end_b;
                        bool en = is_english_context(s, i, end_b);
                        if (en) {
                            std::string pa = en_decimal(num.int_part, num.frac_part) + (a_pct ? " percent" : "");
                            std::string pb = en_decimal(num_b.int_part, num_b.frac_part) + (b_pct ? " percent" : "");
                            append_english_phrase(out, s, i, end_b, pa + " to " + pb);
                        } else if (a_pct || b_pct) {
                            out += "百分之" + cn_decimal(num.int_part, num.frac_part) +
                                   "到百分之" + cn_decimal(num_b.int_part, num_b.frac_part);
                        } else {
                            out += cn_decimal(num.int_part, num.frac_part) +
                                   "到" + cn_decimal(num_b.int_part, num_b.frac_part);
                        }
                        i = end_b;
                        continue;
                    }
                }
            }

            // 8) Temperature: 25℃ / 25°C
            {
                size_t u = num.end;
                while (u < s.size() && s[u] == ' ') ++u;
                if (starts_with_at(s, u, "℃") || starts_with_at(s, u, "°C") || starts_with_at(s, u, "°c")) {
                    bool en = is_english_context(s, i, u + 3);
                    if (en) {
                        append_english_phrase(out, s, i, u + 3,
                                              en_decimal(num.int_part, num.frac_part) + " degrees Celsius");
                    } else {
                        out += cn_decimal(num.int_part, num.frac_part) + "摄氏度";
                    }
                    i = u + 3;
                    continue;
                }
            }

            // 9) Percentage / Permille: 50%, 3.14%, 5‰
            if (num.end < s.size() && s[num.end] == '%') {
                bool en = is_english_context(s, i, num.end + 1);
                if (en) {
                    append_english_phrase(out, s, i, num.end + 1,
                                          en_decimal(num.int_part, num.frac_part) + " percent");
                } else {
                    out += "百分之" + cn_decimal(num.int_part, num.frac_part);
                }
                i = num.end + 1;
                continue;
            }
            if (starts_with_at(s, num.end, "‰")) {
                bool en = is_english_context(s, i, num.end + 3);
                if (en) {
                    append_english_phrase(out, s, i, num.end + 3,
                                          en_decimal(num.int_part, num.frac_part) + " per mille");
                } else {
                    out += "千分之" + cn_decimal(num.int_part, num.frac_part);
                }
                i = num.end + 3;
                continue;
            }

            // 10) Fraction: a/b (integers, not followed by another '/')
            if (num.frac_part.empty() && !num.has_commas &&
                num.int_part.size() <= 3 &&
                num.end + 1 < s.size() && s[num.end] == '/' && is_ascii_digit(s[num.end + 1])) {
                size_t b_end = num.end + 1;
                while (b_end < s.size() && is_ascii_digit(s[b_end])) ++b_end;
                size_t b_len = b_end - (num.end + 1);
                bool ok_frac = b_len >= 1 && b_len <= 4 &&
                               (b_end >= s.size() || (s[b_end] != '/' && !is_ascii_digit(s[b_end])));
                if (ok_frac) {
                    std::string_view b_sv(s.data() + num.end + 1, b_len);
                    bool en = is_english_context(s, i, b_end);
                    if (en) {
                        append_english_phrase(out, s, i, b_end,
                                              en_integer(num.int_part) + " over " + en_integer(b_sv));
                    } else {
                        out += cn_integer(b_sv) + "分之" + cn_integer(num.int_part);
                    }
                    i = b_end;
                    continue;
                }
            }

            // 11) General decimal or integer (including phones / hotlines / leading-zero codes)
            bool en = is_english_context(s, i, num.end);
            if (en) {
                std::string phrase;
                if (num.frac_part.empty() && !num.has_commas &&
                    ((num.int_part.size() > 1 && num.int_part[0] == '0') || num.int_part.size() >= 10)) {
                    phrase = en_digits_by_digit(num.int_part);
                } else {
                    phrase = en_decimal(num.int_part, num.frac_part);
                }
                append_english_phrase(out, s, i, num.end, phrase);
                i = num.end;
                continue;
            }

            // Chinese path: check phone / hotline / leading-zero / long ID code
            if (num.frac_part.empty() && !num.has_commas) {
                const std::string& d = num.int_part;
                bool is_leading_zero_code = d.size() > 1 && d[0] == '0';
                bool is_mobile = d.size() == 11 && d[0] == '1' && d[1] >= '3' && d[1] <= '9';
                bool is_hotline = is_known_cn_hotline(d) &&
                                  !is_cn_ordinal_prefix_before(s, i) &&
                                  !is_cn_measure_unit_at(s, num.end);
                bool is_long_id = d.size() >= 9 && !is_cn_measure_unit_at(s, num.end);
                if (is_leading_zero_code || is_mobile || is_hotline || is_long_id) {
                    out += cn_digits_by_digit(d);
                    i = num.end;
                    continue;
                }
            }

            out += cn_decimal(num.int_part, num.frac_part);
            i = num.end;
            continue;
        }

        // Default: copy byte as-is
        out.push_back(s[i++]);
    }

    return out;
}

// ============================================================================
// Step 4: Zero-residual digit safety net
// ============================================================================

std::string fallback_any_remaining_digits(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (is_ascii_digit(c)) {
            out += kCnDigits[static_cast<size_t>(c - '0')];
        } else {
            out.push_back(c);
        }
    }
    return out;
}

}  // namespace

std::string normalize_text_for_tts(const std::string& text) {
    if (text.empty()) return text;

    // 1. Fullwidth digits/letters/numeric symbols -> halfwidth
    std::string work = normalize_fullwidth(text);

    // 2. Protect IndexTTS pinyin tone annotations (e.g. zhong4 -> placeholder)
    auto [protected_text, saved_pinyin] = protect_pinyin_tones(work);

    // 3. Expand common English contractions (what's -> what is, etc.)
    work = expand_english_contractions(protected_text);

    // 4. Normalize dates, times, phones, currencies, percentages, fractions,
    //    ranges, decimals, and integers with context-aware CN/EN dispatch
    work = normalize_numbers_and_symbols(work);

    // 5. Safety net: ensure zero bare ASCII digits leak to bpe.model (<unk>)
    work = fallback_any_remaining_digits(work);

    // 6. Restore protected pinyin tone tokens
    return restore_placeholders(work, saved_pinyin);
}

}  // namespace indextts
