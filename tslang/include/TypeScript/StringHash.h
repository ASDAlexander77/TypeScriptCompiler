#ifndef TYPESCRIPT_STRINGHASH_H_
#define TYPESCRIPT_STRINGHASH_H_

#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <string>

// A string's hash, kept with the string (#2564): a Map, a Set or a dictionary with string keys hashed the whole key at
// every lookup, a fifth to a third of the lookup's time.
//
// Right after a string's text and its NUL, at the next address that is a multiple of 4 from the text's start, are 32
// bits for the text's hash:
//
//     [length, 32 bits] [count, 32 bits] text ... 0 [pad to 4] [hash, 32 bits]
//                                        ^ the string           ^ text + ((length + 4) & ~3)
//
// - 0 says "not found yet". The default library finds it at the first lookup (HashHelpers.hashCodeString) and stores it;
//   a hash that comes out 0 is stored as 1.
// - Everything that makes a string leaves room for it and stores 0 where the length is stored (StringAlloc,
//   setStringLength), so a text given a new length in place has no hash again.
// - A literal's is found here, by the compiler: a literal is constant memory, which nobody may store into. So this
//   function and the library's HashHelpers.hashCodeBinary are one function written twice, and have to stay so: a
//   literal and a text made while the program runs would otherwise be two keys.
// - The block header in front of every heap block stays 8 bytes (USER RULING 2026-12-23); only strings pay the 4 to 7.
namespace ts_stringhash
{
constexpr unsigned HashBytes = 4;

// where the hash is, from the text's start
inline uint64_t offsetOf(uint64_t length)
{
    return (length + 4) & ~static_cast<uint64_t>(3);
}

// the bytes a string's block needs after its header, for `bytes` of text and terminator
inline uint64_t roomFor(uint64_t bytes)
{
    return offsetOf(bytes - 1) + HashBytes;
}

// HashHelpers.hashCodeBinary of the default library (src/core/core.ts), then 0 made 1
inline uint32_t of(llvm::StringRef text)
{
    const uint64_t factor = 0x9E3779B97F4A7C15ull;
    auto *bytes = reinterpret_cast<const unsigned char *>(text.data());
    uint64_t size = text.size();
    // little-endian, as every target is
    auto read = [&](uint64_t at, unsigned count) {
        uint64_t value = 0;
        for (unsigned index = 0; index < count; index++)
        {
            value |= static_cast<uint64_t>(bytes[at + index]) << (index * 8);
        }

        return value;
    };
    uint64_t hash = 0xCBF29CE484222325ull ^ (size * factor);
    auto step = [&](uint64_t word) {
        hash = (hash ^ word) * factor;
        hash ^= hash >> 32;
    };
    uint64_t at = 0;
    for (; at + 8 <= size; at += 8)
    {
        step(read(at, 8));
    }

    if (auto left = size - at)
    {
        step(left >= 4 ? read(at, 4) | (read(size - 4, 4) << 32)
                       : (read(at, 1) << 16) | (read(at + (left >> 1), 1) << 8) | read(size - 1, 1));
    }

    auto kept = static_cast<uint32_t>(hash);
    return kept ? kept : 1;
}

// A static string's bytes from its text on: the text, its NUL, the padding and the hash
inline std::string textWithHash(llvm::StringRef text)
{
    std::string bytes(text.data(), text.size());
    bytes.resize(offsetOf(text.size()), '\0');
    auto hash = of(text);
    for (unsigned index = 0; index < HashBytes; index++)
    {
        bytes.push_back(static_cast<char>((hash >> (index * 8)) & 0xFF));
    }

    return bytes;
}
} // namespace ts_stringhash

#endif // TYPESCRIPT_STRINGHASH_H_
