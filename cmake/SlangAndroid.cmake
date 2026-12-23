include_guard(GLOBAL)

set(STRATUS_SLANG_BUILD_JOBS "8" CACHE STRING "Parallel jobs when building Slang for Android")

function(_stratus_slang_step log directory)
    execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env --unset=CC --unset=CXX --unset=CFLAGS --unset=CXXFLAGS
                --unset=LDFLAGS "ANDROID_NDK_HOME=${ANDROID_NDK}" ${ARGN}
        WORKING_DIRECTORY "${directory}"
        OUTPUT_FILE "${log}"
        ERROR_FILE "${log}"
        RESULT_VARIABLE result)
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "Building Slang for Android failed (${result}). See ${log}")
    endif()
endfunction()

function(stratus_build_slang_android out)
    if(ANDROID_ABI STREQUAL "arm64-v8a")
        set(preset android-arm64)
    elseif(ANDROID_ABI STREQUAL "x86_64")
        set(preset android-x86_64)
    else()
        message(FATAL_ERROR "Slang cannot be built for ${ANDROID_ABI}. Set STRATUS_SLANG=OFF")
    endif()

    set(cache "${CPM_SOURCE_CACHE}")
    if(NOT cache)
        set(cache "${CMAKE_BINARY_DIR}")
    endif()
    set(root "${cache}/slang-android/${STRATUS_SLANG_VERSION}-${ANDROID_ABI}-${ANDROID_PLATFORM}")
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
    message(STATUS "Stratus: building Slang ${STRATUS_SLANG_VERSION} for ${ANDROID_ABI}. "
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
    _stratus_slang_step("${root}/configure.log" "${source}"
        "${CMAKE_COMMAND}" --preset ${preset}
        "-DSLANG_GENERATORS_PATH=${source}/generators-out/bin"
        "-DANDROID_PLATFORM=${ANDROID_PLATFORM}"
        -DSLANG_ENABLE_DXIL=OFF -DSLANG_ENABLE_SLANGC=OFF -DSLANG_ENABLE_SLANGI=OFF
        -DSLANG_ENABLE_SLANGRT=OFF)
    _stratus_slang_step("${root}/build.log" "${source}"
        "${CMAKE_COMMAND}" --build --preset ${preset}-release
        --parallel ${STRATUS_SLANG_BUILD_JOBS}
        --target slang slang-glslang slang-glsl-module)

    set(built "${source}/build-android-${ANDROID_ABI}")
    file(GLOB headers "${source}/include/*.h")
    file(GLOB_RECURSE version_header "${built}/*slang-tag-version.h")
    file(COPY ${headers} ${version_header} DESTINATION "${package}/include")
    file(COPY "${source}/LICENSE" DESTINATION "${package}")
    file(GLOB libraries "${built}/Release/lib/*.so")
    foreach(library ${libraries})
        if(NOT IS_SYMLINK "${library}")
            file(COPY "${library}" DESTINATION "${package}/lib")
            get_filename_component(name "${library}" NAME)
            execute_process(COMMAND "${CMAKE_STRIP}" --strip-unneeded "${package}/lib/${name}"
                RESULT_VARIABLE result)
            if(NOT result EQUAL 0)
                message(FATAL_ERROR "Could not strip ${name}")
            endif()
        endif()
    endforeach()
    if(NOT EXISTS "${package}/lib/libslang-compiler.so")
        message(FATAL_ERROR "The Slang build produced no libslang-compiler.so. See ${root}/build.log")
    endif()
    file(TOUCH "${package}/complete")
    file(REMOVE_RECURSE "${source}")
endfunction()
