if(NOT STRATUS_SLANGC)
    message(FATAL_ERROR "The Stratus examples need STRATUS_SLANG=ON")
endif()

function(stratus_add_shader target source profile entry output)
    set(input "${PROJECT_SOURCE_DIR}/${source}")
    set(result "${CMAKE_CURRENT_BINARY_DIR}/shaders/${output}")
    if(profile MATCHES "^vs_")
        set(stage vertex)
    elseif(profile MATCHES "^cs_")
        set(stage compute)
    else()
        set(stage fragment)
    endif()
    add_custom_command(
        OUTPUT "${result}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
        COMMAND "${STRATUS_SLANGC}" "${input}" -target spirv -profile spirv_1_5
                -entry ${entry} -stage ${stage} -fvk-use-entrypoint-name -matrix-layout-column-major
                -DSV_VertexID=SV_VulkanVertexID -DSV_InstanceID=SV_VulkanInstanceID
                -DPSIZE=SV_PointSize -o "${result}"
        DEPENDS "${input}"
        VERBATIM)
    target_sources(${target} PRIVATE "${result}")
endfunction()
