cmake_minimum_required(VERSION 3.24)
project(stratus VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(STRATUS_BUILD_EXAMPLES "Build the Stratus examples" ${PROJECT_IS_TOP_LEVEL})

option(STRATUS_IMGUI "Build the Dear ImGui renderer" ${PROJECT_IS_TOP_LEVEL})

option(STRATUS_BACKENDS "Build the built-in backends. Turn off to supply your own Device" ON)

set(STRATUS_SLANG_TARGET "" CACHE STRING "Link this Slang target instead of finding a release")

option(STRATUS_OPENGL "Build the OpenGL and OpenGL ES backend" ON)

option(STRATUS_SLANG "Compile shader source at runtime with Slang" ON)

option(STRATUS_D3D12 "Build the Direct3D 12 backend on Windows" ON)

option(STRATUS_WEBGL "Build the WebGL 2 backend next to WebGPU on Emscripten" OFF)

if(APPLE)
    set(STRATUS_OPENGL OFF)
endif()
if(NOT WIN32)
    set(STRATUS_D3D12 OFF)
endif()
if(EMSCRIPTEN)
    set(STRATUS_OPENGL ${STRATUS_WEBGL})
    set(STRATUS_SLANG OFF)
    set(STRATUS_IMGUI OFF)
endif()
if(NOT STRATUS_BACKENDS)
    set(STRATUS_OPENGL OFF)
    set(STRATUS_D3D12 OFF)
endif()

find_package(Threads REQUIRED)

include(FetchContent)
if(EMSCRIPTEN OR NOT STRATUS_BACKENDS)
elseif(APPLE)
    FetchContent_Declare(metal-cpp
        GIT_REPOSITORY https://github.com/apple/metal-cpp
        GIT_TAG release/metal-cpp_macOS26_iOS26
        GIT_SHALLOW ON)
    FetchContent_MakeAvailable(metal-cpp)
else()
    if(NOT TARGET Vulkan::Headers)
        FetchContent_Declare(Vulkan-Headers
            GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers
            GIT_TAG vulkan-sdk-1.4.363.0
            GIT_SHALLOW ON
            SYSTEM)
        FetchContent_MakeAvailable(Vulkan-Headers)
    endif()

    set(VOLK_PULL_IN_VULKAN OFF CACHE BOOL "" FORCE)
    set(VOLK_NAMESPACE ON CACHE BOOL "" FORCE)
    FetchContent_Declare(volk
        GIT_REPOSITORY https://github.com/zeux/volk
        GIT_TAG vulkan-sdk-1.4.363.0
        GIT_SHALLOW ON
        SYSTEM)
    FetchContent_MakeAvailable(volk)
    target_link_libraries(volk PUBLIC Vulkan::Headers)

    set(VK_BOOTSTRAP_POSITION_INDEPENDENT_CODE ON CACHE BOOL "" FORCE)
    FetchContent_Declare(vk-bootstrap
        GIT_REPOSITORY https://github.com/charles-lunarg/vk-bootstrap
        GIT_TAG v1.4.363
        GIT_SHALLOW ON)
    FetchContent_Declare(VulkanMemoryAllocator
        GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator
        GIT_TAG v3.3.0
        GIT_SHALLOW ON
        SYSTEM)
    FetchContent_MakeAvailable(vk-bootstrap VulkanMemoryAllocator)
endif()

if((STRATUS_OPENGL AND NOT TARGET spirv-cross-glsl) OR (APPLE AND STRATUS_BACKENDS AND NOT TARGET spirv-cross-msl)
   OR (STRATUS_D3D12 AND NOT TARGET spirv-cross-hlsl))
    set(SPIRV_CROSS_CLI OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_HLSL ${STRATUS_D3D12} CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_MSL ${APPLE} CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_CPP OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_REFLECT OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_C_API OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_ENABLE_UTIL OFF CACHE BOOL "" FORCE)
    set(SPIRV_CROSS_SKIP_INSTALL ON CACHE BOOL "" FORCE)
    FetchContent_Declare(SPIRV-Cross
        GIT_REPOSITORY https://github.com/KhronosGroup/SPIRV-Cross
        GIT_TAG vulkan-sdk-1.4.363.0
        GIT_SHALLOW ON
        SYSTEM)
    FetchContent_MakeAvailable(SPIRV-Cross)
endif()

if(EMSCRIPTEN)
    set(STRATUS_PLATFORM web)
elseif(NOT STRATUS_BACKENDS)
    set(STRATUS_PLATFORM none)
elseif(APPLE)
    set(STRATUS_PLATFORM apple)
elseif(WIN32)
    set(STRATUS_PLATFORM windows)
elseif(ANDROID)
    set(STRATUS_PLATFORM android)
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(STRATUS_PLATFORM linux)
else()
    message(FATAL_ERROR "Stratus has no platform implementation for ${CMAKE_SYSTEM_NAME}")
endif()

add_library(stratus STATIC
    src/device.cpp
    src/log.cpp
    src/shader/compiler.cpp
    src/texture_format.cpp
    src/file_cache.cpp
    src/worker_pool.cpp)
add_library(stratus::stratus ALIAS stratus)

target_include_directories(stratus PUBLIC include PRIVATE src)
if(NOT STRATUS_BACKENDS)
elseif(EMSCRIPTEN)
    target_sources(stratus PRIVATE
        src/webgpu/commands.cpp
        src/webgpu/device.cpp
        src/webgpu/resources.cpp
        src/webgpu/shader.cpp)
    target_compile_definitions(stratus PRIVATE STRATUS_HAS_WEBGPU)
    target_compile_options(stratus PUBLIC --use-port=emdawnwebgpu)
    target_link_options(stratus PUBLIC --use-port=emdawnwebgpu -sASYNCIFY -sALLOW_MEMORY_GROWTH
        -sSTACK_SIZE=1MB)
elseif(APPLE)
    target_sources(stratus PRIVATE
        src/metal/commands.cpp
        src/metal/debug.cpp
        src/metal/device.cpp
        src/metal/implementation.cpp
        src/metal/raytracing.cpp
        src/metal/recorder.cpp
        src/metal/resources.cpp
        src/metal/samples.cpp
        src/metal/textures.cpp
        src/metal/translate.cpp)
    target_compile_definitions(stratus PRIVATE STRATUS_HAS_METAL)
    target_include_directories(stratus SYSTEM PRIVATE "${metal-cpp_SOURCE_DIR}")
    target_link_libraries(stratus PRIVATE spirv-cross-msl "-framework Foundation"
        "-framework Metal" "-framework QuartzCore" "-framework CoreGraphics")
else()
    target_sources(stratus PRIVATE
        src/platform/platform_factory.cpp
        src/platform/impl/platform_${STRATUS_PLATFORM}.cpp
        src/vulkan/allocator.cpp
        src/vulkan/bindings.cpp
        src/vulkan/commands.cpp
        src/vulkan/debug.cpp
        src/vulkan/device.cpp
        src/vulkan/raytracing.cpp
        src/vulkan/recorder.cpp
        src/vulkan/resources.cpp
        src/vulkan/swapchain.cpp
        src/vulkan/textures.cpp)
    target_compile_definitions(stratus PRIVATE STRATUS_HAS_VULKAN
        VK_NO_PROTOTYPES VMA_STATIC_VULKAN_FUNCTIONS=0 VMA_DYNAMIC_VULKAN_FUNCTIONS=1)
    target_link_libraries(stratus PRIVATE volk::volk vk-bootstrap::vk-bootstrap
        GPUOpen::VulkanMemoryAllocator)
endif()

include(cmake/Slang.cmake)
target_compile_definitions(stratus PRIVATE STRATUS_SLANG_VERSION="${STRATUS_SLANG_VERSION}")
if(STRATUS_SLANG AND STRATUS_SLANG_TARGET)
    target_link_libraries(stratus PRIVATE ${STRATUS_SLANG_TARGET})
    target_compile_definitions(stratus PRIVATE STRATUS_HAS_SLANG)
elseif(STRATUS_SLANG)
    stratus_use_slang(stratus)
endif()

if(STRATUS_OPENGL)
    target_sources(stratus PRIVATE
        src/opengl/commands.cpp
        src/opengl/depth_read.cpp
        src/opengl/debug.cpp
        src/opengl/device.cpp
        src/opengl/functions.cpp
        src/opengl/program_cache.cpp
        src/opengl/resources.cpp
        src/opengl/state.cpp
        src/opengl/translate.cpp)
    target_compile_definitions(stratus PRIVATE STRATUS_HAS_OPENGL)
    target_link_libraries(stratus PRIVATE spirv-cross-glsl)

    if(STRATUS_PLATFORM STREQUAL web)
        target_sources(stratus PRIVATE src/platform/impl/web_context.cpp)
        target_link_options(stratus PUBLIC -sMIN_WEBGL_VERSION=2 -sMAX_WEBGL_VERSION=2
            -sGL_ENABLE_GET_PROC_ADDRESS=1)
    elseif(STRATUS_PLATFORM STREQUAL windows)
        include(cmake/KhronosHeaders.cmake)
        target_sources(stratus PRIVATE src/platform/impl/wgl_context.cpp)
        target_include_directories(stratus SYSTEM PRIVATE "${STRATUS_KHRONOS_DIR}")
        target_link_libraries(stratus PRIVATE opengl32 gdi32)
    else()
        target_sources(stratus PRIVATE src/platform/impl/egl_context.cpp)
        find_library(STRATUS_EGL_LIBRARY EGL REQUIRED)
        target_link_libraries(stratus PRIVATE ${STRATUS_EGL_LIBRARY})
    endif()

    if(STRATUS_PLATFORM STREQUAL linux)
        find_library(STRATUS_WAYLAND_EGL_LIBRARY wayland-egl REQUIRED)
        target_link_libraries(stratus PRIVATE ${STRATUS_WAYLAND_EGL_LIBRARY})
    endif()
endif()

if(STRATUS_D3D12)
    target_sources(stratus PRIVATE
        src/d3d12/cache.cpp
        src/d3d12/commands.cpp
        src/d3d12/descriptors.cpp
        src/d3d12/debug.cpp
        src/d3d12/device.cpp
        src/d3d12/link.cpp
        src/d3d12/lower.cpp
        src/d3d12/recorder.cpp
        src/d3d12/resources.cpp
        src/d3d12/textures.cpp
        src/d3d12/translate.cpp)
    target_compile_definitions(stratus PRIVATE STRATUS_HAS_D3D12)
    target_link_libraries(stratus PRIVATE spirv-cross-hlsl d3d12 dxgi d3dcompiler dxguid)
endif()

if(STRATUS_PLATFORM STREQUAL android)
    target_link_libraries(stratus PRIVATE log)
endif()

if(STRATUS_PLATFORM STREQUAL windows)
    target_compile_definitions(stratus PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

if(NOT MSVC)
    set_source_files_properties(src/vulkan/allocator.cpp PROPERTIES COMPILE_OPTIONS "-w")
endif()

if(MSVC)
    target_compile_options(stratus PRIVATE /W4)
else()
    target_compile_options(stratus PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(STRATUS_IMGUI)
    include(cmake/ImGui.cmake)
endif()

if(PROJECT_IS_TOP_LEVEL)
    include(cmake/Format.cmake)
    find_package(Doxygen)
    if(DOXYGEN_FOUND)
        FetchContent_Declare(doxygen-awesome
            GIT_REPOSITORY https://github.com/jothepro/doxygen-awesome-css
            GIT_TAG v2.5.0
            GIT_SHALLOW ON
            SOURCE_SUBDIR none)
        FetchContent_MakeAvailable(doxygen-awesome)
        add_custom_target(docs
            COMMAND "${CMAKE_COMMAND}" -E make_directory build/docs
            COMMAND "${CMAKE_COMMAND}" -E env "DOXYGEN_AWESOME=${doxygen-awesome_SOURCE_DIR}"
                    "$<TARGET_FILE:Doxygen::doxygen>" Doxyfile
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
            VERBATIM)
    endif()
endif()

if(STRATUS_BUILD_EXAMPLES)
    enable_testing()
    if(EMSCRIPTEN)
        add_library(SDL3::SDL3 INTERFACE IMPORTED)
        target_compile_options(SDL3::SDL3 INTERFACE --use-port=sdl3)
        target_link_options(SDL3::SDL3 INTERFACE --use-port=sdl3)
        find_program(STRATUS_SLANGC slangc HINTS "${STRATUS_SLANG_DIR}/bin" NO_CMAKE_FIND_ROOT_PATH)
        set(CMAKE_EXECUTABLE_SUFFIX .html)
    else()
        find_package(SDL3 REQUIRED CONFIG)
    endif()
    include(cmake/Shaders.cmake)
    add_library(stratus_example STATIC examples/common/example.cpp)
    target_include_directories(stratus_example PUBLIC examples/common)
    target_link_libraries(stratus_example PUBLIC stratus::stratus SDL3::SDL3)

    foreach(example triangle miku)
        add_executable(${example} examples/${example}/main.cpp)
        target_link_libraries(${example} PRIVATE stratus_example)
        set(shader examples/${example}/${example}.hlsl)
        stratus_add_shader(${example} ${shader} vs_6_0 vsMain ${example}.vert.spv)
        stratus_add_shader(${example} ${shader} ps_6_0 psMain ${example}.frag.spv)
    endforeach()

    add_executable(render_test tests/render_test.cpp)
    target_link_libraries(render_test PRIVATE stratus_example)
    target_compile_definitions(render_test PRIVATE STRATUS_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
    if(STRATUS_OPENGL)
        target_compile_definitions(render_test PRIVATE STRATUS_HAS_OPENGL)
    endif()
    if(STRATUS_D3D12)
        target_compile_definitions(render_test PRIVATE STRATUS_HAS_D3D12)
    endif()
    foreach(shader triangle miku)
        set(source examples/${shader}/${shader}.hlsl)
        stratus_add_shader(render_test ${source} vs_6_0 vsMain test_${shader}.vert.spv)
        stratus_add_shader(render_test ${source} ps_6_0 psMain test_${shader}.frag.spv)
    endforeach()
    stratus_add_shader(render_test tests/blit.hlsl vs_6_0 vsMain test_blit.vert.spv)
    stratus_add_shader(render_test tests/blit.hlsl ps_6_0 psMain test_blit.frag.spv)
    stratus_add_shader(render_test tests/mesh.hlsl vs_6_0 vsMain test_mesh.vert.spv)
    stratus_add_shader(render_test tests/mesh.hlsl ps_6_0 psMain test_mesh.frag.spv)
    stratus_add_shader(render_test tests/state.hlsl vs_6_0 vsMain test_state.vert.spv)
    stratus_add_shader(render_test tests/state.hlsl ps_6_0 psMain test_state.frag.spv)
    stratus_add_shader(render_test tests/point.hlsl vs_6_0 vsMain test_point.vert.spv)
    stratus_add_shader(render_test tests/point.hlsl ps_6_0 psMain test_point.frag.spv)
    stratus_add_shader(render_test tests/uniform.hlsl vs_6_0 vsMain test_uniform.vert.spv)
    stratus_add_shader(render_test tests/uniform.hlsl ps_6_0 psMain test_uniform.frag.spv)
    if(NOT EMSCRIPTEN)
        add_executable(texture_test tests/texture_test.cpp)
        target_link_libraries(texture_test PRIVATE stratus_example)
        target_compile_definitions(texture_test PRIVATE STRATUS_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
        if(STRATUS_OPENGL)
            target_compile_definitions(texture_test PRIVATE STRATUS_HAS_OPENGL)
        endif()
        if(STRATUS_D3D12)
            target_compile_definitions(texture_test PRIVATE STRATUS_HAS_D3D12)
        endif()
        stratus_add_shader(texture_test examples/triangle/triangle.hlsl vs_6_0 vsMain
                           test_triangle.vert.spv)
        stratus_add_shader(texture_test examples/triangle/triangle.hlsl ps_6_0 psMain
                           test_triangle.frag.spv)
        stratus_add_shader(texture_test tests/link.hlsl vs_6_0 vsMain test_link.vert.spv)
        stratus_add_shader(texture_test tests/link.hlsl ps_6_0 psMain test_link.frag.spv)
        stratus_add_shader(texture_test tests/cube.hlsl vs_6_0 vsMain test_cube.vert.spv)
        stratus_add_shader(texture_test tests/cube.hlsl ps_6_0 psMain test_cube.frag.spv)
        stratus_add_shader(texture_test tests/sample.hlsl vs_6_0 vsMain test_sample.vert.spv)
        stratus_add_shader(texture_test tests/sample.hlsl ps_6_0 psMain test_sample.frag.spv)

        stratus_add_shader(texture_test tests/targets.hlsl vs_6_0 vsMain test_targets.vert.spv)
        stratus_add_shader(texture_test tests/targets.hlsl ps_6_0 psMain test_targets.frag.spv)
        stratus_add_shader(texture_test tests/targets.hlsl ps_6_0 psTwo test_two.frag.spv)
        stratus_add_shader(texture_test tests/compute.hlsl cs_6_0 csFill test_compute.comp.spv)
        stratus_add_shader(texture_test tests/compute.hlsl cs_6_0 csSum test_compute.sum.spv)
        stratus_add_shader(texture_test tests/compute.hlsl cs_6_0 csSlots test_compute.slots.spv)
        stratus_add_shader(texture_test tests/compute.hlsl vs_6_0 vsMain test_compute.vert.spv)
        stratus_add_shader(texture_test tests/compute.hlsl ps_6_0 psMain test_compute.frag.spv)
    endif()

    if(EMSCRIPTEN)
        foreach(target triangle miku render_test)
            target_link_options(${target} PRIVATE -sEXIT_RUNTIME=1
                "--preload-file=${CMAKE_CURRENT_BINARY_DIR}/shaders@/shaders"
                "--pre-js=${PROJECT_SOURCE_DIR}/examples/common/web.js")
        endforeach()
    endif()

    if(NOT EMSCRIPTEN)
        add_executable(raytracing_test tests/raytracing_test.cpp)
        target_link_libraries(raytracing_test PRIVATE stratus_example)
        stratus_add_shader(raytracing_test tests/rays.hlsl cs_6_5 csMain test_rays.comp.spv)
        if(APPLE)
            add_test(NAME raytracing.metal COMMAND raytracing_test)
            set_tests_properties(raytracing.metal PROPERTIES SKIP_RETURN_CODE 77)
        else()
            add_test(NAME raytracing.vulkan COMMAND raytracing_test)
            set_tests_properties(raytracing.vulkan PROPERTIES SKIP_RETURN_CODE 77)
        endif()
    endif()

    if(STRATUS_SLANG)
        add_executable(compiler_test tests/compiler_test.cpp)
        target_link_libraries(compiler_test PRIVATE stratus::stratus Threads::Threads)
        add_test(NAME compiler COMMAND compiler_test)
        if(WIN32)
            foreach(test compiler_test render_test texture_test)
                add_custom_command(TARGET ${test} POST_BUILD
                    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                            ${STRATUS_SLANG_RUNTIME} "$<TARGET_FILE_DIR:${test}>"
                    VERBATIM)
            endforeach()
        endif()
    endif()

    if(STRATUS_IMGUI)
        add_executable(imgui_test tests/imgui_test.cpp)
        target_link_libraries(imgui_test PRIVATE stratus::imgui)
        if(STRATUS_OPENGL)
            target_compile_definitions(imgui_test PRIVATE STRATUS_HAS_OPENGL)
        endif()
        if(STRATUS_D3D12)
            target_compile_definitions(imgui_test PRIVATE STRATUS_HAS_D3D12)
        endif()
    endif()

    if(EMSCRIPTEN)
        set(test_backends "")
    elseif(APPLE)
        set(test_backends metal)
    else()
        set(test_backends vulkan)
    endif()
    if(STRATUS_OPENGL)
        list(APPEND test_backends opengl)
        if(NOT STRATUS_PLATFORM STREQUAL windows)
            list(APPEND test_backends opengles)
        endif()
    endif()
    if(STRATUS_D3D12)
        list(APPEND test_backends d3d12)
    endif()
    foreach(backend ${test_backends})
        add_test(NAME render.${backend} COMMAND render_test ${backend})
        add_test(NAME texture.${backend} COMMAND texture_test ${backend})
        if(STRATUS_IMGUI)
            add_test(NAME imgui.${backend} COMMAND imgui_test ${backend})
        endif()
        if(STRATUS_SLANG)
            add_test(NAME render_slang.${backend} COMMAND render_test ${backend} --slang)
            add_test(NAME texture_slang.${backend} COMMAND texture_test ${backend} --slang)
        endif()
    endforeach()

    set(miku_data "${PROJECT_SOURCE_DIR}/examples/miku/miku.bin")
    if(EXISTS "${miku_data}")
        add_custom_command(TARGET miku POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:miku>/assets"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                    "${miku_data}" "$<TARGET_FILE_DIR:miku>/assets"
            VERBATIM)
        if(EMSCRIPTEN)
            target_link_options(miku PRIVATE "--preload-file=${miku_data}@/assets/miku.bin")
        endif()
    endif()
endif()
