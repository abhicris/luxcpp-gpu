// NIST SP 800-185 §A cSHAKE256 KAT — pilot for the ops/ pattern.
//
// Reads ops/crypto/cshake256/tests/kat_sp800_185.json (path baked via
// CSHAKE256_KAT_PATH), runs each vector through:
//   1. CPU backend  — luxgpu_core_static
//   2. Metal backend (when available) — luxgpu_metal_static
// Both must produce byte-identical output equal to the published expected_hex.
//
// Tiny hand-rolled JSON parser (no external dep) — handles the constrained
// shape of this KAT file: top-level object with "vectors" array of objects
// containing N, S, X_hex, L_bytes, expected_hex.

#include "lux/gpu.h"
#include "lux/gpu/backend_plugin.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

extern "C" bool cpu_backend_init(lux_gpu_backend_desc* out);
#ifdef CSHAKE256_KAT_HAS_METAL
extern "C" bool lux_gpu_backend_init(lux_gpu_backend_desc* out);
#endif

#ifndef CSHAKE256_KAT_PATH
#error "CSHAKE256_KAT_PATH must be defined at compile time"
#endif

namespace {

struct Vector {
    std::string name;
    std::string N;
    std::string S;
    std::vector<uint8_t> X;
    size_t L_bytes = 0;
    std::vector<uint8_t> expected;
};

std::vector<uint8_t> hex_decode(const std::string& hex) {
    std::vector<uint8_t> out;
    out.reserve(hex.size() / 2);
    auto nyb = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i + 1 < hex.size(); i += 2) {
        int hi = nyb(hex[i]);
        int lo = nyb(hex[i + 1]);
        if (hi < 0 || lo < 0) return {};
        out.push_back(static_cast<uint8_t>((hi << 4) | lo));
    }
    return out;
}

std::string hex_encode(const std::vector<uint8_t>& v) {
    static const char* hex_digits = "0123456789ABCDEF";
    std::string s;
    s.reserve(v.size() * 2);
    for (uint8_t b : v) {
        s.push_back(hex_digits[b >> 4]);
        s.push_back(hex_digits[b & 0xf]);
    }
    return s;
}

// Tiny ad-hoc JSON parser — extracts string values keyed by "<key>".
// Handles the file shape we wrote and nothing else. Skips whitespace, treats
// "\"" as the only string delimiter, no escape handling beyond \" and \\.
class TinyJson {
public:
    explicit TinyJson(std::string src) : src_(std::move(src)) {}

    // Find every object inside the top-level "vectors":[ ... ] array.
    std::vector<Vector> parse_vectors() {
        std::vector<Vector> out;
        size_t arr = src_.find("\"vectors\"");
        if (arr == std::string::npos) return out;
        arr = src_.find('[', arr);
        if (arr == std::string::npos) return out;
        size_t end = matching_bracket(arr, '[', ']');
        if (end == std::string::npos) return out;
        size_t pos = arr + 1;
        while (pos < end) {
            size_t obj_start = src_.find('{', pos);
            if (obj_start == std::string::npos || obj_start >= end) break;
            size_t obj_end = matching_bracket(obj_start, '{', '}');
            if (obj_end == std::string::npos || obj_end > end) break;
            std::string obj = src_.substr(obj_start, obj_end - obj_start + 1);
            Vector v;
            v.name        = string_field(obj, "name");
            v.N           = string_field(obj, "N");
            v.S           = string_field(obj, "S");
            v.X           = hex_decode(string_field(obj, "X_hex"));
            v.L_bytes     = static_cast<size_t>(int_field(obj, "L_bytes"));
            v.expected    = hex_decode(string_field(obj, "expected_hex"));
            out.push_back(std::move(v));
            pos = obj_end + 1;
        }
        return out;
    }

private:
    size_t matching_bracket(size_t start, char open, char close) const {
        int depth = 0;
        bool in_str = false;
        for (size_t i = start; i < src_.size(); ++i) {
            char c = src_[i];
            if (in_str) {
                if (c == '\\' && i + 1 < src_.size()) { ++i; continue; }
                if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') { in_str = true; continue; }
            if (c == open) ++depth;
            else if (c == close) { if (--depth == 0) return i; }
        }
        return std::string::npos;
    }

    std::string string_field(const std::string& obj, const std::string& key) const {
        std::string needle = "\"" + key + "\"";
        size_t k = obj.find(needle);
        if (k == std::string::npos) return "";
        size_t colon = obj.find(':', k);
        if (colon == std::string::npos) return "";
        size_t quote = obj.find('"', colon);
        if (quote == std::string::npos) return "";
        std::string out;
        for (size_t i = quote + 1; i < obj.size(); ++i) {
            char c = obj[i];
            if (c == '\\' && i + 1 < obj.size()) {
                char nx = obj[i + 1];
                if (nx == '"' || nx == '\\') { out.push_back(nx); ++i; continue; }
            }
            if (c == '"') return out;
            out.push_back(c);
        }
        return out;
    }

    int int_field(const std::string& obj, const std::string& key) const {
        std::string needle = "\"" + key + "\"";
        size_t k = obj.find(needle);
        if (k == std::string::npos) return 0;
        size_t colon = obj.find(':', k);
        if (colon == std::string::npos) return 0;
        size_t i = colon + 1;
        while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
        return std::atoi(obj.c_str() + i);
    }

    std::string src_;
};

int run_vector(const lux_gpu_backend_vtbl* v, LuxBackendContext* ctx,
               const std::string& backend, const Vector& vec) {
    if (!v->op_cshake256_hash) {
        std::printf("  [%s] SKIP %s — vtbl slot not wired\n",
                    backend.c_str(), vec.name.c_str());
        return 0;  // not a failure — backend doesn't support op
    }
    std::vector<uint8_t> out(vec.L_bytes);
    size_t inlen  = vec.X.size();
    size_t outlen = vec.L_bytes;
    // The dispatcher requires a non-null inputs pointer even when length is 0.
    // Pass the output buffer's address as a harmless non-null placeholder.
    const uint8_t* inputs = vec.X.empty() ? out.data() : vec.X.data();
    LuxBackendError e = v->op_cshake256_hash(
        ctx,
        vec.N.empty() ? nullptr : reinterpret_cast<const uint8_t*>(vec.N.data()), vec.N.size(),
        vec.S.empty() ? nullptr : reinterpret_cast<const uint8_t*>(vec.S.data()), vec.S.size(),
        inputs,
        out.data(),
        &inlen, &outlen, 1);
    if (e != LUX_BACKEND_OK) {
        std::printf("  [%s] FAIL %s — backend error %d\n",
                    backend.c_str(), vec.name.c_str(), int(e));
        return 1;
    }
    if (out != vec.expected) {
        std::printf("  [%s] FAIL %s\n", backend.c_str(), vec.name.c_str());
        std::printf("      expected: %s\n", hex_encode(vec.expected).c_str());
        std::printf("      got:      %s\n", hex_encode(out).c_str());
        return 1;
    }
    std::printf("  [%s] PASS %s\n", backend.c_str(), vec.name.c_str());
    return 0;
}

}  // namespace

int main() {
    std::ifstream f(CSHAKE256_KAT_PATH);
    if (!f.is_open()) {
        std::fprintf(stderr, "cannot open KAT: %s\n", CSHAKE256_KAT_PATH);
        return 2;
    }
    std::stringstream ss; ss << f.rdbuf();
    TinyJson parser(ss.str());
    auto vectors = parser.parse_vectors();
    if (vectors.empty()) {
        std::fprintf(stderr, "no vectors parsed from %s\n", CSHAKE256_KAT_PATH);
        return 2;
    }

    int failures = 0;

    // ----- CPU backend -----
    {
        lux_gpu_backend_desc d{};
        if (!cpu_backend_init(&d)) {
            std::fprintf(stderr, "cpu_backend_init failed\n");
            return 2;
        }
        LuxBackendContext* ctx = d.vtbl->create_context(0);
        std::printf("CPU backend (%s):\n", d.backend_name);
        for (const auto& v : vectors) failures += run_vector(d.vtbl, ctx, "cpu", v);
        d.vtbl->destroy_context(ctx);
    }

#ifdef CSHAKE256_KAT_HAS_METAL
    // ----- Metal backend -----
    {
        lux_gpu_backend_desc d{};
        if (!lux_gpu_backend_init(&d)) {
            std::printf("Metal backend init failed — SKIP\n");
        } else {
            LuxBackendContext* ctx = d.vtbl->create_context(0);
            std::printf("Metal backend (%s):\n", d.backend_name);
            for (const auto& v : vectors) failures += run_vector(d.vtbl, ctx, "metal", v);
            d.vtbl->destroy_context(ctx);
        }
    }
#endif

    std::printf("\ntotal: %zu vectors x backends — %d failure(s)\n",
                vectors.size(), failures);
    return failures == 0 ? 0 : 1;
}
