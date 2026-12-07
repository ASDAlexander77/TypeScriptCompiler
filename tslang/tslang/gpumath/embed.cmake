# gpumath.ll as a C array for tslang (gpu.cpp includes it): cmake -DIN=<gpumath.ll> -DOUT=<gpumath_ir.inc> -P embed.cmake
# (-DNAME=<array> for another file's: gpumatmul/gpumatmul.ll is gpumatmulIr)
# Bytes, not a string literal: MSVC limits those to 64 KB. A NUL follows them, which LLVM's parser wants.
if (NOT NAME)
    set(NAME gpumathIr)
endif()
file(READ "${IN}" hex HEX)
# 64 bytes a line
string(REGEX REPLACE "(................................................................................................................................)" "\\1\n" hex "${hex}")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
get_filename_component(source "${IN}" NAME)
file(WRITE "${OUT}" "// generated from ${source} by gpumath/embed.cmake\nstatic const unsigned char ${NAME}[] = {\n${bytes}0x00};\n")
