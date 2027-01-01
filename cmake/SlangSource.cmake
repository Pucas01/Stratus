include_guard(GLOBAL)

set(STRATUS_SLANG_BUILD_JOBS "8" CACHE STRING "Parallel jobs when building Slang from source")

function(_stratus_slang_step log directory)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env --unset=CC --unset=CXX --unset=CFLAGS --unset=CXXFLAGS
                --unset=LDFLAGS
                --unset=CMAKE_TOOLCHAIN_FILE "ANDROID_NDK_HOME=${ANDROID_NDK}" ${ARGN}
        WORKING_DIRECTORY "${directory}"
        OUTPUT_FILE "${log}"
        ERROR_FILE "${log}"
        RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "Building Slang failed (${result}). See ${log}")
    endif()
endfunction()

function(stratus_build_slang out)
    if(ANDROID)
        if(ANDROID_ABI STREQUAL "arm64-v8a")
            set(preset android-arm64)
        elseif(ANDROID_ABI STREQUAL "x86_64")
            set(preset android-x86_64)
        else()
            message(FATAL_ERROR "Slang cannot be built for ${ANDROID_ABI}. Set STRATUS_SLANG=OFF")
        endif()
        set(variant "${ANDROID_ABI}-${ANDROID_PLATFORM}")
        set(suffix .so)
    elseif(WIN32)
        set(variant "windows-${CMAKE_SYSTEM_PROCESSOR}")
        set(suffix .dll)
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(variant "linux-x86")
        set(suffix .so)
    else()
        set(arch "${CMAKE_OSX_ARCHITECTURES}")
        if(NOT arch)
            set(arch arm64)
        endif()
        set(variant "ios-${arch}-${CMAKE_OSX_DEPLOYMENT_TARGET}")
        set(suffix .dylib)
    endif()

    set(cache "${CPM_SOURCE_CACHE}")
    if(NOT cache)
        set(cache "${CMAKE_BINARY_DIR}")
    endif()
    set(root "${cache}/slang-source/${STRATUS_SLANG_VERSION}-${variant}")
    set(package "${root}/package")
    set(${out} "${package}" PARENT_SCOPE)

    file(MAKE_DIRECTORY "${root}")
    file(LOCK "${root}" DIRECTORY GUARD FUNCTION)
    if(EXISTS "${package}/complete")
        return()
    endif()

    find_package(Git REQUIRED)
    find_program(STRATUS_HOST_NINJA ninja REQUIRED)
    set(source "${root}/source")
    message(STATUS "Stratus: building Slang ${STRATUS_SLANG_VERSION} for ${variant}. "
                   "This runs once and takes several minutes. Logs are in ${root}")
    file(REMOVE_RECURSE "${source}" "${package}")

    _stratus_slang_step("${root}/clone.log" "${root}"
        "${GIT_EXECUTABLE}" clone --depth 1 --branch "v${STRATUS_SLANG_VERSION}"
        --recurse-submodules --shallow-submodules https://github.com/shader-slang/slang source)
    _stratus_slang_step("${root}/generators-configure.log" "${source}"
        "${CMAKE_COMMAND}" --preset generators -DSLANG_ENABLE_DXIL=OFF)
    _stratus_slang_step("${root}/generators-build.log" "${source}"
        "${CMAKE_COMMAND}" --build --preset generators --parallel ${STRATUS_SLANG_BUILD_JOBS})
    _stratus_slang_step("${root}/generators-install.log" "${source}"
        "${CMAKE_COMMAND}" --install build --config Release --prefix "${source}/generators-out"
        --component generators)

    set(options "-DSLANG_GENERATORS_PATH=${source}/generators-out/bin" -DSLANG_ENABLE_DXIL=OFF
        -DSLANG_ENABLE_SLANGC=OFF -DSLANG_ENABLE_SLANGI=OFF -DSLANG_ENABLE_SLANGRT=OFF)
    set(toolchain "${CMAKE_TOOLCHAIN_FILE}")
    if(VCPKG_CHAINLOAD_TOOLCHAIN_FILE)
        set(toolchain "${VCPKG_CHAINLOAD_TOOLCHAIN_FILE}")
    endif()
    if(ANDROID)
        set(built "${source}/build-android-${ANDROID_ABI}")
        _stratus_slang_step("${root}/configure.log" "${source}"
            "${CMAKE_COMMAND}" --preset ${preset} ${options} "-DANDROID_PLATFORM=${ANDROID_PLATFORM}")
        set(build_command --build --preset ${preset}-release)
    elseif(WIN32)
        set(built "${source}/build-windows")
        file(APPEND "${source}/CMakeLists.txt"
            "\nset_target_properties(slang slang-glslang slang-glsl-module PROPERTIES PREFIX \"\")\n")
        _stratus_slang_step("${root}/configure.log" "${source}"
            "${CMAKE_COMMAND}" -S . -B "${built}" -G Ninja ${options}
            "-DCMAKE_TOOLCHAIN_FILE=${toolchain}"
            -DCMAKE_BUILD_TYPE=Release
            "-DCMAKE_C_FLAGS=${CMAKE_C_FLAGS} -DSLANG_MCALL="
            "-DCMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS} -DSLANG_MCALL="
            "-DCMAKE_SHARED_LINKER_FLAGS=-static -s"
            "-DCMAKE_MODULE_LINKER_FLAGS=-static -s"
            -DSLANG_ENABLE_SPLIT_DEBUG_INFO=OFF
            -DSLANG_ENABLE_GFX=OFF -DSLANG_ENABLE_SLANG_RHI=OFF -DSLANG_ENABLE_TESTS=OFF
            -DSLANG_ENABLE_SLANGD=OFF -DSLANG_ENABLE_REPLAYER=OFF -DSLANG_SLANG_LLVM_FLAVOR=DISABLE
            -DSLANG_ENABLE_EXAMPLES=OFF -DSLANG_ENABLE_XLIB=OFF)
        set(build_command --build "${built}")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(built "${source}/build-linux")
        if(toolchain)
            list(APPEND options "-DCMAKE_TOOLCHAIN_FILE=${toolchain}")
        endif()
        _stratus_slang_step("${root}/configure.log" "${source}"
            "${CMAKE_COMMAND}" -S . -B "${built}" -G Ninja ${options}
            -DCMAKE_BUILD_TYPE=Release
            "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}"
            "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
            "-DCMAKE_C_FLAGS=${CMAKE_C_FLAGS}"
            "-DCMAKE_CXX_FLAGS=${CMAKE_CXX_FLAGS}"
            "-DCMAKE_SHARED_LINKER_FLAGS=${CMAKE_SHARED_LINKER_FLAGS} -s"
            "-DCMAKE_MODULE_LINKER_FLAGS=${CMAKE_MODULE_LINKER_FLAGS} -s"
            -DSLANG_ENABLE_SPLIT_DEBUG_INFO=OFF
            -DSLANG_ENABLE_GFX=OFF -DSLANG_ENABLE_SLANG_RHI=OFF -DSLANG_ENABLE_TESTS=OFF
            -DSLANG_ENABLE_SLANGD=OFF -DSLANG_ENABLE_REPLAYER=OFF -DSLANG_SLANG_LLVM_FLAVOR=DISABLE
            -DSLANG_ENABLE_EXAMPLES=OFF -DSLANG_ENABLE_XLIB=OFF)
        set(build_command --build "${built}")
    else()
        set(built "${source}/build-ios")
        if(CMAKE_TOOLCHAIN_FILE)
            list(APPEND options "-DCMAKE_TOOLCHAIN_FILE=${CMAKE_TOOLCHAIN_FILE}")
        endif()
        _stratus_slang_step("${root}/configure.log" "${source}"
            "${CMAKE_COMMAND}" -S . -B "${built}" -G Ninja ${options}
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_SYSTEM_NAME=iOS
            -DCMAKE_MACOSX_BUNDLE=OFF
            "-DCMAKE_OSX_SYSROOT=${CMAKE_OSX_SYSROOT}"
            "-DCMAKE_OSX_ARCHITECTURES=${arch}"
            "-DCMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET}"
            "-DCMAKE_SHARED_LINKER_FLAGS=${CMAKE_SHARED_LINKER_FLAGS} -Wl,-rpath,@loader_path"
            "-DCMAKE_MODULE_LINKER_FLAGS=${CMAKE_MODULE_LINKER_FLAGS} -Wl,-rpath,@loader_path"
            -DSLANG_ENABLE_SPLIT_DEBUG_INFO=OFF
            -DSLANG_ENABLE_GFX=OFF -DSLANG_ENABLE_SLANG_RHI=OFF -DSLANG_ENABLE_TESTS=OFF
            -DSLANG_ENABLE_SLANGD=OFF -DSLANG_ENABLE_REPLAYER=OFF -DSLANG_SLANG_LLVM_FLAVOR=DISABLE
            -DSLANG_ENABLE_EXAMPLES=OFF -DSLANG_ENABLE_XLIB=OFF)
        set(build_command --build "${built}")
    endif()
    _stratus_slang_step("${root}/build.log" "${source}"
        "${CMAKE_COMMAND}" ${build_command} --parallel ${STRATUS_SLANG_BUILD_JOBS}
        --target slang slang-glslang slang-glsl-module)

    file(GLOB headers "${source}/include/*.h")
    file(GLOB_RECURSE version_header "${built}/*slang-tag-version.h")
    file(COPY ${headers} ${version_header} DESTINATION "${package}/include")
    file(COPY "${source}/LICENSE" DESTINATION "${package}")
    file(GLOB libraries "${built}/Release/lib/*.so" "${built}/Release/lib/*.dylib")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        file(GLOB libraries "${built}/Release/lib/*.so*")
    endif()
    foreach(library ${libraries})
        get_filename_component(name "${library}" NAME)
        if(ANDROID)
            if(IS_SYMLINK "${library}")
                continue()
            endif()
            file(COPY "${library}" DESTINATION "${package}/lib")
            execute_process(COMMAND "${CMAKE_STRIP}" --strip-unneeded "${package}/lib/${name}"
                RESULT_VARIABLE result)
            if(NOT result EQUAL 0)
                message(FATAL_ERROR "Could not strip ${name}")
            endif()
        elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            file(COPY "${library}" DESTINATION "${package}/lib")
        else()
            file(COPY "${library}" DESTINATION "${package}/lib")
            if(name MATCHES "\\.so$")
                string(REGEX REPLACE "\\.so$" ".dylib" renamed "${name}")
                file(RENAME "${package}/lib/${name}" "${package}/lib/${renamed}")
            endif()
        endif()
    endforeach()
    set(required "${package}/lib/libslang-compiler${suffix}")
    if(WIN32)
        file(GLOB runtime "${built}/Release/bin/*.dll")
        file(COPY ${runtime} DESTINATION "${package}/bin")
        file(MAKE_DIRECTORY "${package}/lib")
        file(COPY_FILE "${built}/Release/lib/libslang-compiler.dll.a"
            "${package}/lib/slang-compiler.lib")
        set(required "${package}/bin/slang-compiler.dll")
    endif()
    if(NOT EXISTS "${required}")
        message(FATAL_ERROR "The Slang build produced no ${required}. See ${root}/build.log")
    endif()
    file(TOUCH "${package}/complete")
    file(REMOVE_RECURSE "${source}")
endfunction()
