set(STRATUS_SLANG_VERSION 2026.24.2)
set(STRATUS_SLANG_DIR "" CACHE PATH "Use an existing Slang release instead of downloading one")

function(stratus_use_slang target)
    set(slang_dir "${STRATUS_SLANG_DIR}")
    if(NOT slang_dir)
        set(slang_dir "$ENV{STRATUS_SLANG_DIR}")
    endif()
    if(NOT slang_dir AND ANDROID)
        include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/SlangAndroid.cmake")
        stratus_build_slang_android(slang_dir)
    endif()
    if(NOT slang_dir)
        if(WIN32 AND CMAKE_SIZEOF_VOID_P EQUAL 8 AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "ARM|arm")
            set(slang_package windows-x86_64.zip)
            set(slang_hash fb138ece3d9d67ecd34006a19cd08e60e089e3bbe2fab6949f6ae7f09bada757)
        elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
            set(slang_package linux-x86_64.tar.gz)
            set(slang_hash 3f44ec49175057f46ec4391d632c0ee32088e44c84b621694f744684cf39bafc)
        elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
            set(slang_package linux-aarch64.tar.gz)
            set(slang_hash baed51d976d78514d89d1715cc5a6420ac1b4374d909c3f4326558cd5dd3d830)
        elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
            set(slang_arch "${CMAKE_OSX_ARCHITECTURES}")
            if(NOT slang_arch)
                set(slang_arch "${CMAKE_SYSTEM_PROCESSOR}")
            endif()
            if(slang_arch STREQUAL "arm64")
                set(slang_package macos-aarch64.tar.gz)
                set(slang_hash e32ec16326f23a1fe707d8006c185497f74e85075645ecf87c628d7d7b1f362f)
            elseif(slang_arch STREQUAL "x86_64")
                set(slang_package macos-x86_64.tar.gz)
                set(slang_hash dab1be5481d2cba650f731d48a93b25d3aee818393504a2be705a413465f90e0)
            else()
                message(FATAL_ERROR "Slang has no universal package. Build one architecture")
            endif()
        else()
            message(FATAL_ERROR
                "No prebuilt Slang for this platform. Set STRATUS_SLANG_DIR or -DSTRATUS_SLANG=OFF")
        endif()
        FetchContent_Declare(slang_release
            URL "https://github.com/shader-slang/slang/releases/download/v${STRATUS_SLANG_VERSION}/slang-${STRATUS_SLANG_VERSION}-${slang_package}"
            URL_HASH SHA256=${slang_hash}
            DOWNLOAD_EXTRACT_TIMESTAMP ON)
        FetchContent_MakeAvailable(slang_release)
        set(slang_dir "${slang_release_SOURCE_DIR}")
    endif()

    add_library(stratus_slang SHARED IMPORTED GLOBAL)
    set_target_properties(stratus_slang PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${slang_dir}/include")
    if(WIN32)
        set_target_properties(stratus_slang PROPERTIES
            IMPORTED_IMPLIB "${slang_dir}/lib/slang-compiler.lib"
            IMPORTED_LOCATION "${slang_dir}/bin/slang-compiler.dll")
        file(GLOB STRATUS_SLANG_RUNTIME "${slang_dir}/bin/slang-compiler.dll"
            "${slang_dir}/bin/slang-glslang*.dll")
    else()
        set_target_properties(stratus_slang PROPERTIES IMPORTED_LOCATION
            "${slang_dir}/lib/libslang-compiler${CMAKE_SHARED_LIBRARY_SUFFIX}")
    endif()
    if(ANDROID AND CMAKE_LIBRARY_OUTPUT_DIRECTORY)
        file(GLOB slang_modules "${slang_dir}/lib/libslang-gl*.so")
        add_custom_target(stratus_slang_modules
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different ${slang_modules}
                    "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
            VERBATIM)
        add_dependencies(${target} stratus_slang_modules)
    endif()
    target_link_libraries(${target} PRIVATE stratus_slang)
    set(STRATUS_SLANGC "${slang_dir}/bin/slangc" PARENT_SCOPE)
    target_compile_definitions(${target} PRIVATE STRATUS_HAS_SLANG)
    set(STRATUS_SLANG_RUNTIME "${STRATUS_SLANG_RUNTIME}" PARENT_SCOPE)
endfunction()
