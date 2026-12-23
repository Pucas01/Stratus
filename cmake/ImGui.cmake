include_guard(GLOBAL)

find_program(STRATUS_DXC dxc REQUIRED)

set(STRATUS_IMGUI_TARGET "" CACHE STRING "Existing CMake target that provides Dear ImGui")

set(imgui_target "${STRATUS_IMGUI_TARGET}")
if(NOT imgui_target)
    FetchContent_Declare(imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui
        GIT_TAG v1.93.1
        GIT_SHALLOW ON
        SYSTEM)
    FetchContent_MakeAvailable(imgui)
    add_library(stratus_imgui_core STATIC
        ${imgui_SOURCE_DIR}/imgui.cpp
        ${imgui_SOURCE_DIR}/imgui_demo.cpp
        ${imgui_SOURCE_DIR}/imgui_draw.cpp
        ${imgui_SOURCE_DIR}/imgui_tables.cpp
        ${imgui_SOURCE_DIR}/imgui_widgets.cpp)
    target_include_directories(stratus_imgui_core SYSTEM PUBLIC ${imgui_SOURCE_DIR})
    set(imgui_target stratus_imgui_core)
endif()

set(imgui_shaders "${CMAKE_CURRENT_BINARY_DIR}/imgui_shaders")
set(imgui_source "${PROJECT_SOURCE_DIR}/src/imgui/imgui.hlsl")

function(stratus_imgui_shader profile entry name header)
    set(result "${imgui_shaders}/${header}")
    add_custom_command(
        OUTPUT "${result}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${imgui_shaders}"
        COMMAND "${STRATUS_DXC}" -spirv -fspv-target-env=vulkan1.3 -T ${profile} -E ${entry}
                -Vn ${name} -Fh "${result}" "${imgui_source}"
        DEPENDS "${imgui_source}"
        VERBATIM)
    target_sources(stratus_imgui PRIVATE "${result}")
endfunction()

add_library(stratus_imgui STATIC ${PROJECT_SOURCE_DIR}/src/imgui/renderer.cpp)
add_library(stratus::imgui ALIAS stratus_imgui)
target_include_directories(stratus_imgui PRIVATE "${imgui_shaders}")
target_link_libraries(stratus_imgui PUBLIC stratus::stratus ${imgui_target})
stratus_imgui_shader(vs_6_0 vsMain kImGuiVertex imgui_vert.h)
stratus_imgui_shader(ps_6_0 psMain kImGuiFragment imgui_frag.h)

if(MSVC)
    target_compile_options(stratus_imgui PRIVATE /W4)
else()
    target_compile_options(stratus_imgui PRIVATE -Wall -Wextra -Wpedantic)
endif()
