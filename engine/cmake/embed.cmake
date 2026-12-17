# Embeds a file into a C++ header as a byte array (no string-literal size limits):
#   cmake -DIN=<file> -DOUT=<header> -DNAME=<symbol> -P embed.cmake
# defines  inline constexpr unsigned char <NAME>[]  and  <NAME>_size.
file(READ "${IN}" hex HEX)
string(LENGTH "${hex}" n)
math(EXPR size "${n} / 2")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
string(REGEX REPLACE "((0x[0-9a-f][0-9a-f],){32})" "\\1\n" bytes "${bytes}")
file(WRITE "${OUT}"
  "// Generated from ${IN} by cmake/embed.cmake - do not edit.\n"
  "#pragma once\n#include <cstddef>\n"
  "inline constexpr unsigned char ${NAME}[] = {\n${bytes}0x00};\n"
  "inline constexpr std::size_t ${NAME}_size = ${size};\n")
