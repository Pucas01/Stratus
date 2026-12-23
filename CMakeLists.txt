cmake_minimum_required(VERSION 3.24)
project(stratus VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(STRATUS_BUILD_EXAMPLES "Build the Stratus examples" ${PROJECT_IS_TOP_LEVEL})

find_package(Vulkan REQUIRED)

include(FetchContent)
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

if(WIN32)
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
    src/platform/platform_factory.cpp
    src/platform/impl/platform_${STRATUS_PLATFORM}.cpp
    src/vulkan/allocator.cpp
    src/vulkan/bindings.cpp
    src/vulkan/commands.cpp
    src/vulkan/device.cpp
    src/vulkan/resources.cpp
    src/vulkan/swapchain.cpp
    src/vulkan/textures.cpp)
add_library(stratus::stratus ALIAS stratus)

target_include_directories(stratus PUBLIC include PRIVATE src)
target_link_libraries(stratus PRIVATE Vulkan::Vulkan vk-bootstrap::vk-bootstrap
    GPUOpen::VulkanMemoryAllocator)

if(NOT MSVC)
    set_source_files_properties(src/vulkan/allocator.cpp PROPERTIES COMPILE_OPTIONS "-w")
endif()

if(MSVC)
    target_compile_options(stratus PRIVATE /W4)
else()
    target_compile_options(stratus PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(PROJECT_IS_TOP_LEVEL)
    include(cmake/Format.cmake)
endif()

if(STRATUS_BUILD_EXAMPLES)
    find_package(SDL3 REQUIRED CONFIG)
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

    set(miku_data "${PROJECT_SOURCE_DIR}/examples/miku/miku.bin")
    if(EXISTS "${miku_data}")
        add_custom_command(TARGET miku POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:miku>/assets"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                    "${miku_data}" "$<TARGET_FILE_DIR:miku>/assets"
            VERBATIM)
    endif()
endif()
