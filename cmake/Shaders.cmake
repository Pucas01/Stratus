find_program(STRATUS_DXC dxc REQUIRED)

function(stratus_add_shader target source profile entry output)
    set(input "${PROJECT_SOURCE_DIR}/${source}")
    set(result "${CMAKE_CURRENT_BINARY_DIR}/shaders/${output}")
    add_custom_command(
        OUTPUT "${result}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
        COMMAND "${STRATUS_DXC}" -spirv -fspv-target-env=vulkan1.3 -T ${profile} -E ${entry}
                -Fo "${result}" "${input}"
        DEPENDS "${input}"
        VERBATIM)
    target_sources(${target} PRIVATE "${result}")
endfunction()
