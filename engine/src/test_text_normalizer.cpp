// test_text_normalizer.cpp — Unit tests for IndexTTS C++ text normalization & BPE encoding
#include "text_normalizer.h"
#include "text_processor.h"

#include <iostream>
#include <string>
#include <vector>

using indextts::normalize_text_for_tts;
using indextts::TextProcessor;

namespace {

int g_failed = 0;

void check_eq(const char* name, const std::string& input, const std::string& expected) {
    const std::string actual = normalize_text_for_tts(input);
    if (actual != expected) {
        std::cerr << "[FAIL] " << name << "\n"
                  << "  input   : " << input << "\n"
                  << "  expected: " << expected << "\n"
                  << "  actual  : " << actual << "\n";
        ++g_failed;
    }
}

void check_no_bare_digits(const char* name, const std::string& input) {
    const std::string actual = normalize_text_for_tts(input);
    for (char c : actual) {
        if (c >= '0' && c <= '9') {
            std::cerr << "[FAIL] " << name << " (bare digit leaked)\n"
                      << "  input : " << input << "\n"
                      << "  actual: " << actual << "\n";
            ++g_failed;
            return;
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    // 1. Core bug reproductions
    check_eq("mixed_123", "测试文本 123", "测试文本 一百二十三");
    check_eq("pure_123", "123", "一百二十三");
    check_eq("pure_0", "0", "零");
    check_eq("pure_5", "5", "五");
    check_eq("fullwidth_123", "１２３", "一百二十三");

    // 2. Cardinals & thousand separators
    check_eq("cardinal_10", "10", "十");
    check_eq("cardinal_15", "15", "十五");
    check_eq("cardinal_105", "105", "一百零五");
    check_eq("cardinal_10005", "10005", "一万零五");
    check_eq("thousand_sep", "1,234", "一千二百三十四");
    check_eq("chapter_cn", "第3章", "第三章");

    // 3. Decimals, negatives, versions, IPs
    check_eq("decimal_pi", "3.14", "三点一四");
    check_eq("leading_dot", ".5", "零点五");
    check_eq("negative_dec", "-12.5", "负十二点五");
    check_eq("version_cn", "版本1.5.2", "版本一点五点二");
    check_eq("ip_addr", "地址192.168.1.1", "地址一九二点一六八点一点一");

    // 4. Percentages, fractions, temperature, currency, ranges
    check_eq("percent_100", "100%", "百分之一百");
    check_eq("percent_dec", "3.14%", "百分之三点一四");
    check_eq("neg_percent", "-12.5%", "负百分之十二点五");
    check_eq("fraction_cn", "占1/3", "占三分之一");
    check_eq("temp_neg", "气温-5℃", "气温零下五摄氏度");
    check_eq("temp_pos", "气温25℃", "气温二十五摄氏度");
    check_eq("rmb", "售价¥99.5", "售价九十九点五元");
    check_eq("rmb_full", "￥100元", "一百元");
    check_eq("usd_cn", "售价$9.9", "售价九点九美元");
    check_eq("range_tilde", "3~5天", "三到五天");
    check_eq("range_hyphen", "10-20个", "十到二十个");

    // 5. Dates & times & ratios
    check_eq("date_cn_year", "2026年12月31日", "二零二六年十二月三十一日");
    check_eq("date_iso", "2026-12-31", "二零二六年十二月三十一日");
    check_eq("time_hm", "14:05", "十四点零五分");
    check_eq("time_hms", "09:30:05", "九点三十分零五秒");
    check_eq("time_exact", "08:00", "八点整");
    check_eq("ratio_score", "比分3:2", "比分三比二");

    // 6. Phones, hotlines, leading-zero codes (digit '1' -> "一")
    check_eq("hotline_10086", "10086", "一零零八六");
    check_eq("hotline_110", "拨打110", "拨打一一零");
    check_eq("mobile_phone", "13812345678", "一三八一二三四五六七八");
    check_eq("landline", "010-88886666", "零一零 八八八八六六六六");
    check_eq("leading_zero", "编号007", "编号零零七");
    check_eq("hotline_with_unit_is_cardinal", "110元", "一百一十元");

    // 7. English & mixed CN/EN contexts
    check_eq("en_iphone", "iPhone 16", "iPhone sixteen");
    check_eq("en_chapter", "Chapter 3", "Chapter three");
    check_eq("en_hello_123", "Hello 123", "Hello one hundred twenty three");
    check_eq("en_version", "version 2.5", "version two point five");
    check_eq("en_contraction", "What's up?", "What is up?");
    check_eq("cn_5g", "5G网络", "五G网络");
    check_eq("en_5g", "5G network", "five G network");

    // 8. Pinyin tone annotation protection (must preserve tone digits!)
    check_eq("pinyin_tone", "这个读 zhong4 音", "这个读 ZHONG4 音");
    check_eq("pinyin_jqx_u", "拼音 xuan4 和 jue2", "拼音 XVAN4 和 JVE2");

    // 9. Zero-residual bare digit check on tricky inputs
    check_no_bare_digits("mixed_symbols", "测试文本 123，3.14%，2026-12-31 14:05，电话10086，¥99.5，iPhone 16，5G网络");

    // 10. Optional live bpe.model <unk> check
    if (argc >= 3 && std::string(argv[1]) == "--bpe") {
        TextProcessor proc;
        if (!proc.load(argv[2])) {
            std::cerr << "[FAIL] Could not load bpe.model: " << argv[2] << "\n";
            return 2;
        }
        const std::vector<std::string> samples = {
            "测试文本 123",
            "123",
            "0",
            "5",
            "3.14",
            "-12.5",
            "100%",
            "2026年12月31日",
            "2026-12-31",
            "14:05",
            "10086",
            "13812345678",
            "第3章",
            "iPhone 16",
            "Chapter 3",
            "¥99.5",
            "1.5.2",
            "5G网络",
            "这个读 zhong4 音"
        };
        constexpr int kUnkId = 2;
        for (const auto& s : samples) {
            auto sents = proc.process(s, 100);
            if (sents.empty()) {
                std::cerr << "[FAIL] BPE produced empty sentences for: " << s << "\n";
                ++g_failed;
                continue;
            }
            for (const auto& ids : sents) {
                for (int32_t id : ids) {
                    if (id == kUnkId) {
                        std::cerr << "[FAIL] BPE produced <unk> (id=2) for: " << s << "\n";
                        ++g_failed;
                        break;
                    }
                }
            }
        }
        std::cout << "[INFO] BPE <unk> verification ran on " << samples.size() << " samples.\n";
    }

    if (g_failed > 0) {
        std::cerr << "[SUMMARY] " << g_failed << " test(s) FAILED.\n";
        return 1;
    }
    std::cout << "[SUMMARY] All text_normalizer tests PASSED.\n";
    return 0;
}
