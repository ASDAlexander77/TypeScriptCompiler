# gpumath.ll as a C array for tslang (gpu.cpp includes it): cmake -DIN=<gpumath.ll> -DOUT=<gpumath_ir.inc> -P embed.cmake
# Bytes, not a string literal: MSVC limits those to 64 KB. A NUL follows them, which LLVM's parser wants.
file(READ "${IN}" hex HEX)
# 64 bytes a line
string(REGEX REPLACE "(................................................................................................................................)" "\\1\n" hex "${hex}")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
file(WRITE "${OUT}" "// generated from gpumath/gpumath.ll by gpumath/embed.cmake\nstatic const unsigned char gpumathIr[] = {\n${bytes}0x00};\n")
