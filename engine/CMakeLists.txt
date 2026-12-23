# ---------------------------------------------------------------------------
# Shaders: every shaders/*.comp is compiled by glslc into build/shaders/<name>.spv.
# The engine loads .spv files at runtime from the directory given by
# QWEN4_SHADER_DIR (compile-time default below), so editing a shader only needs
# a rebuild of the `shaders` target.
# ---------------------------------------------------------------------------
file(GLOB SHADER_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.comp)
file(GLOB SHADER_INCLUDES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.glsl
                                            ${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.h)
set(SHADER_OUT_DIR ${CMAKE_BINARY_DIR}/shaders)
set(SPV_FILES "")

# compile_shader(<src> <output name> [defines...])
function(compile_shader src name)
  set(spv ${SHADER_OUT_DIR}/${name}.spv)
  set(defs "")
  foreach(d ${ARGN})
    list(APPEND defs -D${d})
  endforeach()
  add_custom_command(
    OUTPUT ${spv}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_OUT_DIR}
    COMMAND Vulkan::glslc --target-env=vulkan1.3 -O ${defs} -I ${CMAKE_CURRENT_SOURCE_DIR}/shaders ${src} -o ${spv}
    DEPENDS ${src} ${SHADER_INCLUDES}
    COMMENT "glslc ${name}"
    VERBATIM)
  set(SPV_FILES ${SPV_FILES} ${spv} PARENT_SCOPE)
endfunction()

foreach(src ${SHADER_SOURCES})
  get_filename_component(name ${src} NAME_WE)
  compile_shader(${src} ${name})
  if (name MATCHES "^matvec_")
    compile_shader(${src} ${name}_id MUL_MAT_ID)   # MoE variant: expert ids read on the GPU
    compile_shader(${src} ${name}_gu MUL_MAT_ID GATE_UP)  # fused MoE gate+up+SwiGLU
    compile_shader(${src} ${name}_mm MATMUL)                    # batched (prefill)
    compile_shader(${src} ${name}_mm_id MATMUL MUL_MAT_ID)      # batched, tokens grouped by expert
    compile_shader(${src} ${name}_mm_gu MATMUL MUL_MAT_ID GATE_UP)
    compile_shader(${src} ${name}_mmc MATMUL COOPMAT)           # batched on cooperative matrices (WMMA)
    compile_shader(${src} ${name}_mmc_id MATMUL COOPMAT MUL_MAT_ID)
    compile_shader(${src} ${name}_mmc_gu MATMUL COOPMAT MUL_MAT_ID GATE_UP)
  endif()
  # MoE matmuls decoding into the cooperative matrices (formats with dequant16,
  # Matvec::has_direct)
  if (name MATCHES "^matvec_(iq3_s|iq3_xxs)$")
    compile_shader(${src} ${name}_mmd_id MATMUL DIRECT MUL_MAT_ID)
    compile_shader(${src} ${name}_mmd_gu MATMUL DIRECT MUL_MAT_ID GATE_UP)
  endif()
endforeach()
add_custom_target(shaders ALL DEPENDS ${SPV_FILES})

# ---------------------------------------------------------------------------
# Core library
# ---------------------------------------------------------------------------
add_library(qwen4core STATIC
  src/vk/context.cpp
  src/vk/buffer.cpp
  src/vk/pipeline.cpp
  src/vk/commands.cpp
  src/gguf/gguf.cpp
  src/model/config.cpp
  src/model/quant.cpp
  src/model/repack.cpp
  src/model/weights.cpp
  src/model/qwen4.cpp
  src/host/tokenizer.cpp
  src/host/row_reader.cpp
  src/host/sampler.cpp
  src/host/chat.cpp
  src/host/json.cpp
  src/host/conversation.cpp
  src/host/speculative.cpp
)
target_include_directories(qwen4core PUBLIC src shaders)
target_link_libraries(qwen4core PUBLIC Vulkan::Vulkan)
target_compile_definitions(qwen4core PUBLIC QWEN4_SHADER_DIR="${SHADER_OUT_DIR}")
add_dependencies(qwen4core shaders)

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
add_executable(bench_bandwidth tools/bench_bandwidth.cpp)
target_link_libraries(bench_bandwidth PRIVATE qwen4core)

add_executable(run_tokens tools/run_tokens.cpp)
target_link_libraries(run_tokens PRIVATE qwen4core)

add_executable(chat tools/chat.cpp)
target_link_libraries(chat PRIVATE qwen4core)

# The web UI (web/index.html) is embedded into the server as a byte array.
set(WEB_UI_HEADER ${CMAKE_BINARY_DIR}/generated/web_ui_data.h)
add_custom_command(
  OUTPUT ${WEB_UI_HEADER}
  COMMAND ${CMAKE_COMMAND} -DIN=${CMAKE_CURRENT_SOURCE_DIR}/web/index.html -DOUT=${WEB_UI_HEADER}
          -DNAME=kWebUi -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed.cmake
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/web/index.html ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed.cmake
  COMMENT "embed web/index.html"
  VERBATIM)
add_executable(server tools/server.cpp ${WEB_UI_HEADER})
target_include_directories(server PRIVATE ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(server PRIVATE qwen4core ws2_32)

add_executable(inspect_model tools/inspect_model.cpp)
target_link_libraries(inspect_model PRIVATE qwen4core)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
add_executable(test_matvec tests/test_matvec.cpp)
target_link_libraries(test_matvec PRIVATE qwen4core)

add_executable(bench_matvec tools/bench_matvec.cpp)
target_link_libraries(bench_matvec PRIVATE qwen4core)

add_executable(bench_matmul tools/bench_matmul.cpp)
target_link_libraries(bench_matmul PRIVATE qwen4core)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE qwen4core)

add_executable(test_matmul tests/test_matmul.cpp)
target_link_libraries(test_matmul PRIVATE qwen4core)

add_executable(test_qsa_select tests/test_qsa_select.cpp)
target_link_libraries(test_qsa_select PRIVATE qwen4core)
