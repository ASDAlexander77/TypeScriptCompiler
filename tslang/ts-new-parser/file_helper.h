
#ifndef FILE_HELPER_H_
#define FILE_HELPER_H_

#include <array>
#include <codecvt>
#include <cstdio>
#include <exception>
#include <fstream>
#include <iostream>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

#if __cplusplus >= 201703L
#include <filesystem>
namespace fs = std::filesystem;
#else
#define _SILENCE_EXPERIMENTAL_FILESYSTEM_DEPRECATION_WARNING
#include <experimental/filesystem>
namespace fs = std::experimental::filesystem;
#endif

#include "config.h"

enum Encoding
{
    ENCODING_ASCII,
    ENCODING_UTF16LE,
    ENCODING_UTF16BE,
    ENCODING_UTF8
};

// What std::wstring_convert does with malformed input: throws std::range_error. Where exceptions are off
// (-fno-exceptions, the Linux build) its throw came out of the C++ library into a frame that cannot unwind,
// and the program terminated: so it does here.
[[noreturn]] static void badConversion()
{
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    throw std::range_error("bad conversion");
#else
    std::terminate();
#endif
}

// UTF-8 <-> UTF-16 (in wchar_t units, as std::codecvt_utf8_utf16<wchar_t> gives them), written out:
// a std::wstring_convert builds a std::locale, and every std::locale constructed takes the C++
// runtime's one global lock. The compiler converts names and literals all the time, so threads
// compiling files at the same time (the JIT cache) spent most of their time waiting on that lock.
// Malformed input throws std::range_error, as std::wstring_convert does.
static std::wstring ctow(const char *in)
{
    std::wstring wide;
    auto *s = reinterpret_cast<const unsigned char *>(in);
    while (*s)
    {
        char32_t cp;
        int extra;
        auto c = *s++;
        if (c < 0x80)
        {
            cp = c;
            extra = 0;
        }
        else if ((c & 0xE0) == 0xC0)
        {
            cp = c & 0x1F;
            extra = 1;
        }
        else if ((c & 0xF0) == 0xE0)
        {
            cp = c & 0x0F;
            extra = 2;
        }
        else if ((c & 0xF8) == 0xF0)
        {
            cp = c & 0x07;
            extra = 3;
        }
        // the old five- and six-byte forms: MSVC's codecvt_utf8_utf16 reads them too
        else if ((c & 0xFC) == 0xF8)
        {
            cp = c & 0x03;
            extra = 4;
        }
        else if ((c & 0xFE) == 0xFC)
        {
            cp = c & 0x01;
            extra = 5;
        }
        else
        {
            badConversion();
        }

        auto truncated = false;
        for (auto i = 0; i < extra; i++)
        {
            auto next = *s;
            if (!next && extra >= 3 && i == extra - 1)
            {
                // a form of four bytes or more cut before its last byte at the end: MSVC's
                // codecvt_utf8_utf16 gives the high surrogate the bytes so far make, and stops there
                truncated = true;
                cp <<= 6;
                break;
            }

            if ((next & 0xC0) != 0x80)
            {
                badConversion();
            }

            cp = (cp << 6) | (next & 0x3F);
            s++;
        }

        // overlong forms are taken, as MSVC's codecvt_utf8_utf16 takes them
        if (cp > 0x10FFFF)
        {
            badConversion();
        }

        if (truncated)
        {
            if (cp < 0x10000)
            {
                badConversion();
            }

            wide.push_back(static_cast<wchar_t>(0xD800 + ((cp - 0x10000) >> 10)));
            break;
        }

        if (cp >= 0x10000)
        {
            cp -= 0x10000;
            wide.push_back(static_cast<wchar_t>(0xD800 + (cp >> 10)));
            wide.push_back(static_cast<wchar_t>(0xDC00 + (cp & 0x3FF)));
        }
        else
        {
            wide.push_back(static_cast<wchar_t>(cp));
        }
    }

    return wide;
}

static std::string wtoc(const wchar_t *in)
{
    std::string chars;
    auto put = [&](char32_t cp) {
        if (cp < 0x80)
        {
            chars.push_back(static_cast<char>(cp));
        }
        else if (cp < 0x800)
        {
            chars.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            chars.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        else if (cp < 0x10000)
        {
            chars.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            chars.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            chars.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        else
        {
            chars.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            chars.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            chars.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            chars.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    };

    for (auto *s = in; *s; s++)
    {
        auto unit = static_cast<char32_t>(*s);
        if (unit >= 0xD800 && unit <= 0xDBFF)
        {
            auto low = static_cast<char32_t>(s[1]);
            auto cp = 0x10000 + ((unit - 0xD800) << 10);
            if (!low)
            {
                // a high surrogate last: MSVC's codecvt_utf8_utf16 writes the lead byte of its
                // code point and stops there; kept so that nothing compiles differently
                chars.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                break;
            }

            if (low < 0xDC00 || low > 0xDFFF)
            {
                badConversion();
            }

            put(cp + (low - 0xDC00));
            s++;
        }
        else if (unit > 0x10FFFF)
        {
            badConversion();
        }
        else
        {
            put(unit);
        }
    }

    return chars;
}

static std::wstring stows(const std::string &s)
{
    std::wstring ws(ctow(s.c_str()));
    return ws;
}

static std::string wstos(const std::wstring &ws)
{
    std::string s(wtoc(ws.c_str()));
    return s;
}

static int readEncoding(std::string file)
{
    std::string result;
    std::ifstream ifs(file.c_str(), std::ios::binary);
    int encoding = ENCODING_ASCII;

    if (!ifs.is_open())
    {
        return encoding;
    }
    else if (ifs.eof())
    {
        return encoding;
    }
    else
    {
        int ch1 = ifs.get();
        int ch2 = ifs.get();
        if (ch1 == 0xff && ch2 == 0xfe)
        {
            // The file contains UTF-16LE BOM
            encoding = ENCODING_UTF16LE;
        }
        else if (ch1 == 0xfe && ch2 == 0xff)
        {
            // The file contains UTF-16BE BOM
            encoding = ENCODING_UTF16BE;
        }
        else
        {
            int ch3 = ifs.get();
            if (ch1 == 0xef && ch2 == 0xbb && ch3 == 0xbf)
            {
                // The file contains UTF-8 BOM
                encoding = ENCODING_UTF8;
            }
            else
            {
                // The file does not have BOM
                encoding = ENCODING_ASCII;
            }
        }
    }

    return encoding;
}

static std::wstring readFile(std::string file)
{
    auto enc = readEncoding(file);

    std::wifstream f(file);
    std::locale fileLocale;

    if (enc == ENCODING_UTF8)
    {
        typedef std::codecvt_utf8_utf16<wchar_t, 0x10ffff, std::codecvt_mode::consume_header> conv;
        fileLocale = std::locale(f.getloc(), new conv());
    }
    else if (enc == ENCODING_UTF16BE)
    {
        typedef std::codecvt_utf16<wchar_t, 0x10ffff, std::consume_header> conv16be;
        fileLocale = std::locale(f.getloc(), new conv16be());
    }
    else if (enc == ENCODING_UTF16LE)
    {
        typedef std::codecvt_utf16<wchar_t, 0x10ffff, (std::codecvt_mode)(std::consume_header | std::little_endian)> conv16le;
        fileLocale = std::locale(f.getloc(), new conv16le());
    }

    f.imbue(fileLocale);

    std::wstringstream wss;
    wss << f.rdbuf();
    f.close();
    return wss.str();    
}

#endif // FILE_HELPER_H_