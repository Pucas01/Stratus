if(NOT STRATUS_SLANGC)
    message(FATAL_ERROR "The Stratus examples need slangc: STRATUS_SLANG=ON or STRATUS_SLANG_DIR")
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
    set(shader_target -target spirv -profile spirv_1_5 -fvk-use-entrypoint-name
        -DSV_VertexID=SV_VulkanVertexID -DSV_InstanceID=SV_VulkanInstanceID -DPSIZE=SV_PointSize)
    if(EMSCRIPTEN)
        string(REPLACE ".spv" ".wgsl" result "${result}")
        set(shader_target -target wgsl -DPSIZE=PSIZE)
    endif()
    add_custom_command(
        OUTPUT "${result}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
        COMMAND "${STRATUS_SLANGC}" "${input}" ${shader_target}
                -entry ${entry} -stage ${stage} -matrix-layout-column-major
                -o "${result}"
        DEPENDS "${input}"
        VERBATIM)
    target_sources(${target} PRIVATE "${result}")
endfunction()
