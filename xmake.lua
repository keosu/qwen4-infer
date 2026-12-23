-- xmake build for qwen4-infer (equivalent to the CMake build in CMakeLists.txt).
--
--   xmake f -m release      configure (the Vulkan SDK is found through VULKAN_SDK)
--   xmake                   build: shaders (glslc), qwen4core, tools, tests
--   xmake run run_tokens D:/models/...-00001-of-00002.gguf D:/models/.../ngram.gguf --tokens 760,6511 --gen 8
--
-- Outputs go to build-xmake/ (the CMake build uses build/):
--   build-xmake/<plat>/<arch>/<mode>/   executables
--   build-xmake/shaders/                SPIR-V, loaded at run time (QWEN4_SHADER_DIR)
--   build-xmake/generated/              web_ui_data.h (engine/web/index.html embedded in the server)

set_project("qwen4-infer")
set_xmakever("3.0.0")
set_config("builddir", "build-xmake")
if is_host("windows") then
    set_defaultplat("windows")   -- MSVC, also when run from Git Bash (which would pick mingw)
    set_defaultarchs("x64")
end
set_defaultmode("release")
add_rules("mode.release", "mode.debug")

set_languages("c++20")
set_warnings("more")       -- MSVC /W4
set_encodings("utf-8")     -- /utf-8
set_exceptions("cxx")      -- /EHsc
if is_plat("windows") then
    add_cxflags("/permissive-")
    add_defines("NOMINMAX", "WIN32_LEAN_AND_MEAN", "_CRT_SECURE_NO_WARNINGS")
end

-- The only dependency: the installed LunarG Vulkan SDK (headers, loader, glslc).
add_requires("vulkansdk", {system = true})

-- ---------------------------------------------------------------------------
-- Shaders: every engine/shaders/*.comp -> build-xmake/shaders/<name>.spv.
-- Each matvec_<type>.comp is also compiled into its variants (same list as
-- engine/CMakeLists.txt): MoE expert ids, fused gate+up, batched matmul (plain /
-- grouped by expert / fused), and the same on cooperative matrices (WMMA).
-- ---------------------------------------------------------------------------
local matvec_variants = {
    {"",        {}},
    {"_id",     {"MUL_MAT_ID"}},
    {"_gu",     {"MUL_MAT_ID", "GATE_UP"}},
    {"_mm",     {"MATMUL"}},
    {"_mm_id",  {"MATMUL", "MUL_MAT_ID"}},
    {"_mm_gu",  {"MATMUL", "MUL_MAT_ID", "GATE_UP"}},
    {"_mmc",    {"MATMUL", "COOPMAT"}},
    {"_mmc_id", {"MATMUL", "COOPMAT", "MUL_MAT_ID"}},
    {"_mmc_gu", {"MATMUL", "COOPMAT", "MUL_MAT_ID", "GATE_UP"}},
}
-- MoE matmuls decoding into the cooperative matrices: formats with dequant16
-- (Matvec::has_direct)
local direct_variants = {
    {"_mmd_id", {"MATMUL", "DIRECT", "MUL_MAT_ID"}},
    {"_mmd_gu", {"MATMUL", "DIRECT", "MUL_MAT_ID", "GATE_UP"}},
}
local direct_formats = {matvec_iq3_s = true, matvec_iq3_xxs = true}

target("shaders")
    set_kind("phony")
    on_build(function (target)
        import("core.project.config")
        import("core.project.depend")
        import("async.runjobs")
        import("detect.sdks.find_vulkansdk")
        local sdk = assert(find_vulkansdk(), "Vulkan SDK not found: install it / set VULKAN_SDK")
        local glslc = path.join(sdk.bindir, is_host("windows") and "glslc.exe" or "glslc")
        local srcdir = path.join(os.projectdir(), "engine", "shaders")
        local outdir = path.join(config.builddir({absolute = true}), "shaders")
        -- a change in any shared include recompiles everything (as in CMake)
        local includes = table.join(os.files(path.join(srcdir, "*.glsl")), os.files(path.join(srcdir, "*.h")))
        local jobs = {}
        for _, src in ipairs(os.files(path.join(srcdir, "*.comp"))) do
            local name = path.basename(src)
            local variants = name:startswith("matvec_") and matvec_variants or {{"", {}}}
            if direct_formats[name] then variants = table.join(variants, direct_variants) end
            for _, v in ipairs(variants) do
                table.insert(jobs, {src = src, spv = path.join(outdir, name .. v[1] .. ".spv"), defines = v[2]})
            end
        end
        os.mkdir(outdir)
        runjobs("glslc", function (i)
            local job = jobs[i]
            depend.on_changed(function ()
                local argv = {"--target-env=vulkan1.3", "-O", "-I", srcdir}
                for _, d in ipairs(job.defines) do
                    table.insert(argv, "-D" .. d)
                end
                table.join2(argv, {job.src, "-o", job.spv})
                vprint("glslc %s", path.filename(job.spv))
                os.vrunv(glslc, argv)
            end, {dependfile = job.spv .. ".d", files = table.join({job.src}, includes),
                  values = job.defines, changed = not os.isfile(job.spv)})
        end, {total = #jobs, comax = os.default_njob()})
    end)
target_end()

-- ---------------------------------------------------------------------------
-- Core library: Vulkan layer, GGUF, model, host runtime.
-- ---------------------------------------------------------------------------
target("qwen4core")
    set_kind("static")
    add_deps("shaders")
    add_files("engine/src/**.cpp")
    add_includedirs("engine/src", "engine/shaders", {public = true})
    add_packages("vulkansdk", {public = true})
    on_load(function (target)
        import("core.project.config")
        -- where the engine loads the .spv files from (QWEN4_SHADER_DIR overrides it at run time)
        local dir = path.unix(path.join(config.builddir({absolute = true}), "shaders"))
        target:add("defines", format('QWEN4_SHADER_DIR="%s"', dir), {public = true})
    end)
target_end()

-- ---------------------------------------------------------------------------
-- Tools and tests: one executable per source file.
-- ---------------------------------------------------------------------------
for _, name in ipairs({"run_tokens", "chat", "inspect_model", "bench_matvec", "bench_matmul", "bench_bandwidth"}) do
    target(name)
        set_kind("binary")
        add_deps("qwen4core")
        add_files("engine/tools/" .. name .. ".cpp")
    target_end()
end

for _, name in ipairs({"test_matvec", "test_matmul", "test_qsa_select", "test_tokenizer"}) do
    target(name)
        set_kind("binary")
        set_group("tests")
        add_deps("qwen4core")
        add_files("engine/tests/" .. name .. ".cpp")
    target_end()
end

-- The HTTP server, with the web UI (engine/web/index.html) embedded as a byte
-- array: build-xmake/generated/web_ui_data.h, same format as cmake/embed.cmake.
target("server")
    set_kind("binary")
    add_deps("qwen4core")
    add_files("engine/tools/server.cpp")
    if is_plat("windows") then
        add_syslinks("ws2_32")
    end
    on_load(function (target)
        import("core.project.config")
        target:add("includedirs", path.join(config.builddir({absolute = true}), "generated"))
    end)
    before_build(function (target)
        import("core.project.config")
        import("core.project.depend")
        local src = path.join(os.projectdir(), "engine", "web", "index.html")
        local out = path.join(config.builddir({absolute = true}), "generated", "web_ui_data.h")
        depend.on_changed(function ()
            local data = io.readfile(src, {encoding = "binary"})
            local rows = {}
            for i = 1, #data, 32 do
                local row = {}
                for j = i, math.min(i + 31, #data) do
                    row[#row + 1] = format("0x%02x,", data:byte(j))
                end
                rows[#rows + 1] = table.concat(row)
            end
            io.writefile(out, "// Generated from engine/web/index.html by xmake.lua - do not edit.\n" ..
                "#pragma once\n#include <cstddef>\n" ..
                "inline constexpr unsigned char kWebUi[] = {\n" .. table.concat(rows, "\n") .. "\n0x00};\n" ..
                format("inline constexpr std::size_t kWebUi_size = %d;\n", #data))
            vprint("embedded %s (%d bytes)", src, #data)
        end, {dependfile = out .. ".d", files = {src}, changed = not os.isfile(out)})
    end)
target_end()
