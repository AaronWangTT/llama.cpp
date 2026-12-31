find_package(Threads REQUIRED)

llama_add_compile_flags()

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

if (NOT WIN32)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    if (NOT WIN32)
        # runs each path in a forked child (fork/pipe), like test-kperf
        llama_build_and_test(test-kpool-inc.cpp LABEL behavior)
        target_include_directories(test-kpool-inc PRIVATE ${PROJECT_SOURCE_DIR}/src)
        llama_build_and_test(test-qwen4-kpool-layout.cpp LABEL behavior)
        target_include_directories(test-qwen4-kpool-layout PRIVATE ${PROJECT_SOURCE_DIR}/src)
        # CPU only: in a CUDA or HIP build the GPU backend is not registered (GGML_DISABLE_CUDA)
        set_property(TEST test-qwen4-kpool-layout APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
        llama_build_and_test(test-qwen4-kpool-mode.cpp LABEL behavior)
        target_include_directories(test-qwen4-kpool-mode PRIVATE ${PROJECT_SOURCE_DIR}/src)
        set_property(TEST test-qwen4-kpool-mode APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
        # the class of a qwen4exp ubatch (class F: the per-token attention qwen4.qsa_tok), on the CPU
        llama_build_and_test(test-qwen4-qsa-tok-class.cpp LABEL behavior)
        target_include_directories(test-qwen4-qsa-tok-class PRIVATE ${PROJECT_SOURCE_DIR}/src)
        # the route counters of qwen4.qsa_tok and their lines (src/llama-qsa-tok-route.h), on the CPU
        llama_build_and_test(test-qwen4-qsa-tok-route.cpp LABEL behavior)
        target_include_directories(test-qwen4-qsa-tok-route PRIVATE ${PROJECT_SOURCE_DIR}/src)
        # the list-fault kind and the QWEN4_QSA_TOK_LIST lines of a qwen4exp context (src/llama-qsa-tok-list.h) with fake getters
        llama_build_and_test(test-qwen4-qsa-tok-list.cpp LABEL behavior)
        target_include_directories(test-qwen4-qsa-tok-list PRIVATE ${PROJECT_SOURCE_DIR}/src)
        # the class-F topologies of the reserve and the class pin of their reserve states (src/llama-qsa-tok-reserve.h), and their
        # coverage of the class-F calls (the sizes of the op from the host plan of its launch, ggml-cuda/qwen4-qsa-tok-op.h), on the CPU
        llama_build_and_test(test-qwen4-qsa-tok-reserve.cpp LABEL behavior)
        target_include_directories(test-qwen4-qsa-tok-reserve PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
        # the selection of class F with the stock selector (lightning indexer + TOP_K on the F16 pool mask) and the own pool range of
        # qwen4.qsa_tok, against the range rule of the builders (a host header of the HIP backend), on the CPU
        llama_build_and_test(test-qwen4-qsa-tok-stock.cpp LABEL behavior)
        target_include_directories(test-qwen4-qsa-tok-stock PRIVATE ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/ggml/src)
        set_property(TEST test-qwen4-qsa-tok-stock APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
    endif()
    # the limits of the own-list builders of the HIP backend (a host header), on the CPU
    llama_build_and_test(test-qwen4-qsa-tok-limits.cpp LABEL behavior)
    target_include_directories(test-qwen4-qsa-tok-limits PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    # the three outcomes of a device fixture check (hip-fixture-verdict.h, used by hip-wmma-facts); host only
    llama_build_and_test(test-hip-fixture-verdict.cpp LABEL behavior)
    llama_build_and_test(test-qwen4-qsa-tok-fy-limits.cpp LABEL behavior)
    target_include_directories(test-qwen4-qsa-tok-fy-limits PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    # the limits of the body forms of the per-token attention of the HIP backend (a host header), on the CPU
    llama_build_and_test(test-qwen4-qsa-tok-body-limits.cpp LABEL behavior)
    target_include_directories(test-qwen4-qsa-tok-body-limits PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    # the limits of the d0 parts of the per-token attention of the HIP backend (a host header), on the CPU
    llama_build_and_test(test-qwen4-qsa-tok-d0.cpp LABEL behavior)
    target_include_directories(test-qwen4-qsa-tok-d0 PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    # one table of the form ids of the per-token attention: the global ids and the local ids of the family headers, on the CPU
    llama_build_and_test(test-qwen4-qsa-tok-form-ids.cpp LABEL behavior)
    target_include_directories(test-qwen4-qsa-tok-form-ids PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    # the workspace plan of the per-token attention qwen4.qsa_tok (a host header), on the CPU
    llama_build_and_test(test-qwen4-qsa-tok-ws.cpp LABEL behavior)
    target_include_directories(test-qwen4-qsa-tok-ws PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    # the op qwen4.qsa_tok and the plan of its HIP launch (a host header), on the CPU; and with the entry off, no op
    llama_build_and_test(test-qwen4-qsa-tok-op.cpp LABEL behavior)
    target_include_directories(test-qwen4-qsa-tok-op PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_test(test-qwen4-qsa-tok-op NAME test-qwen4-qsa-tok-op-off LABEL behavior ARGS --off)
    set_property(TEST test-qwen4-qsa-tok-op-off APPEND PROPERTY ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_tok")
    llama_test(test-qwen4-qsa-tok-op NAME test-qwen4-qsa-tok-op-ws-off LABEL behavior ARGS --ws-off)
    set_property(TEST test-qwen4-qsa-tok-op-ws-off APPEND PROPERTY ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_ws_alloc")
    # the grant of a QSA workspace and the check of a launch against it (a host header), on the CPU
    llama_build_and_test(test-qwen4-qsa-ws-grant.cpp LABEL behavior)
    target_include_directories(test-qwen4-qsa-ws-grant PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
    llama_build_and_test(test-kpool-cmp.cpp LABEL behavior)
    target_include_directories(test-kpool-cmp PRIVATE ${PROJECT_SOURCE_DIR}/src)
    # the QSA mask of qwen4exp without TOP_K_MASK on fixed picks; the CPU here, the GPU (ROCm0, required) under the label hip-gfx1103
    llama_build_and_test(test-qwen4-qsa-mask.cpp LABEL behavior LINK llama)
    target_include_directories(test-qwen4-qsa-mask PRIVATE ${PROJECT_SOURCE_DIR}/src)
    set_property(TEST test-qwen4-qsa-mask APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)
    # needs a model with an MTP head: test-speculative-mtp -m MODEL; ctest runs it on a generated one (below)
    llama_build(test-speculative-mtp.cpp)
    # the draft shortlist of draft-mtp on the device: test-speculative-shortlist-mtp -m MODEL (an MTP head, a ROCm device; it fails without a row list)
    llama_build(test-speculative-shortlist-mtp.cpp)
    # host.graph_cache; needs a model that keeps recurrent-state snapshots (qwen35, qwen35moe, qwen4exp):
    # test-graph-cache -m MODEL [-ngl N]; ctest runs it on generated ones (below)
    llama_build(test-graph-cache.cpp)
    target_include_directories(test-speculative-mtp PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-speculative-mtp PRIVATE server-context)
    # context checkpoints and the slot state of a server context in this process: test-server-ckpt -m MODEL [--mtp-model MTP_MODEL]
    llama_build(test-server-ckpt.cpp)
    target_include_directories(test-server-ckpt PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-ckpt PRIVATE server-context)
    if (NOT WIN32)
        # the decode calls of a server context in this process next to other requests: test-server-sched -m MODEL (an MTP head)
        # (POSIX: setenv, getpid, unlink; its CTest entry below is registered only when the target exists)
        llama_build(test-server-sched.cpp)
        target_include_directories(test-server-sched PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
        target_link_libraries(test-server-sched PRIVATE server-context)
    endif()
    # a terminate() of the server queue before its loop began is kept
    llama_build_and_test(test-server-queue-stop.cpp  LABEL behavior)
    target_include_directories(test-server-queue-stop PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-queue-stop PRIVATE server-context)
    if (NOT WIN32)
        # the evidence lines of libllama in the log of llama-server at the default verbosity: test-server-log-evidence -m MODEL (POSIX)
        llama_build(test-server-log-evidence.cpp)
        target_include_directories(test-server-log-evidence PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
        target_link_libraries(test-server-log-evidence PRIVATE server-context)
    endif()
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

endif()

llama_build(test-llama-archs.cpp)
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-models)
endif()

set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
file(MAKE_DIRECTORY "${MODEL_DIR}")

llama_test(
    test-llama-archs
    NAME test-generate-models
    LABEL "main behavior backend"
    ARGS -o "${MODEL_DIR}"
)
set_tests_properties(test-generate-models PROPERTIES
    FIXTURES_SETUP generate-models
)
# the generators of the models write them from the CPU: in a CUDA or HIP build the GPU backend is not registered (GGML_DISABLE_CUDA),
# the GPU runtime is not started; the same for the CPU tests of these models below
set_property(TEST test-generate-models APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")

# the abort callback of a context with a device backend that does not poll it: decode polls it before each ubatch (a fake device)
llama_build_and_test(test-abort-poll.cpp LABEL behavior ARGS -m "${MODEL_DIR}/llama-dense.gguf")
target_include_directories(test-abort-poll PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
set_tests_properties(test-abort-poll PROPERTIES FIXTURES_REQUIRED generate-models)
set_property(TEST test-abort-poll APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")

# Target model for test-speculative-rejection-sampling
set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-speculative-target
    LABEL main
    ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
)
set_tests_properties(
    test-generate-speculative-target
    PROPERTIES FIXTURES_SETUP speculative-model
)

# To avoid recreating the model use the fixture exclude any option:
# -FA "^speculative-model$"
# the dummy vocab has no EOG token, the EOG cases of the test take token 100 as EOS
llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
    -m "${SPEC_TARGET_DIR}/llama-dense.gguf" --override-kv tokenizer.ggml.eos_token_id=int:100)
set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)

# Model for test-recurrent-rollback: with this weight scale a wrong recurrent state moves the logits by 1 or more
set(RS_ROLLBACK_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-recurrent-rollback-models")
file(MAKE_DIRECTORY "${RS_ROLLBACK_DIR}")
llama_test(
    test-llama-archs
    NAME test-generate-recurrent-rollback-model
    LABEL main
    ARGS -a qwen35moe -s 4711 -d 0.5 -o "${RS_ROLLBACK_DIR}"
)
set_tests_properties(
    test-generate-recurrent-rollback-model
    PROPERTIES FIXTURES_SETUP recurrent-rollback-model
)
set_property(TEST test-generate-recurrent-rollback-model APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")

llama_build_and_test(test-recurrent-rollback.cpp LINK llama ARGS
    -m "${RS_ROLLBACK_DIR}/qwen35moe-moe.gguf")
set_tests_properties(test-recurrent-rollback PROPERTIES FIXTURES_REQUIRED recurrent-rollback-model)
# CPU only: the test asks for no device, the GPU backend is not registered either
set_property(TEST test-recurrent-rollback APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")

# host.graph_cache on the generated recurrent models of qwen35moe and qwen4exp
if (TARGET test-graph-cache)
    llama_test(test-graph-cache LABEL behavior ARGS -m "${RS_ROLLBACK_DIR}/qwen35moe-moe.gguf")
    set_tests_properties(test-graph-cache PROPERTIES FIXTURES_REQUIRED recurrent-rollback-model)
    llama_test(test-graph-cache NAME test-graph-cache-qwen4 LABEL behavior ARGS -m "${MODEL_DIR}/qwen4exp-moe.gguf")
    set_tests_properties(test-graph-cache-qwen4 PROPERTIES FIXTURES_REQUIRED generate-models)
    # with the entry off no context keeps graphs: the outputs and the graph reuse of cache off
    llama_test(test-graph-cache NAME test-graph-cache-off LABEL behavior ARGS -m "${RS_ROLLBACK_DIR}/qwen35moe-moe.gguf")
    set_tests_properties(test-graph-cache-off PROPERTIES FIXTURES_REQUIRED recurrent-rollback-model ENVIRONMENT "GGML_KPERF_OFF=host.graph_cache")
    set_property(TEST test-graph-cache test-graph-cache-qwen4 test-graph-cache-off APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
endif()

# llama_bench() called several times in one process (its witness sink, the host's two loggers): test-llama-bench-reuse -m MODEL (a model
# without an MTP head; not a ctest)
if (LLAMA_BUILD_TOOLS AND NOT WIN32)
    llama_build(test-llama-bench-reuse.cpp LINK llama-bench-impl llama-common)
endif()

# the MTP draft of generated qwen35moe and qwen4exp models with one MTP layer
if (TARGET test-speculative-mtp)
    set(MTP_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-mtp-models")
    file(MAKE_DIRECTORY "${MTP_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-mtp-models LABEL main ARGS -a "^(qwen35moe|qwen4exp)$" -s 4711 -d 0.5 --mtp -o "${MTP_MODEL_DIR}")
    set_tests_properties(test-generate-mtp-models PROPERTIES FIXTURES_SETUP mtp-models)
    llama_test(test-speculative-mtp LABEL behavior ARGS -m "${MTP_MODEL_DIR}/qwen35moe-moe-mtp.gguf")
    llama_test(test-speculative-mtp NAME test-speculative-mtp-qwen4 LABEL behavior ARGS -m "${MTP_MODEL_DIR}/qwen4exp-moe-mtp.gguf")
    set_tests_properties(test-speculative-mtp test-speculative-mtp-qwen4 PROPERTIES FIXTURES_REQUIRED mtp-models)
    # the iswa case of test-speculative-mtp: the prompt checks of the server on the iSWA cache of a generated gemma3 model (no MTP head)
    llama_test(test-llama-archs NAME test-generate-iswa-model LABEL main ARGS -a "^gemma3$" -s 4711 -d 0.5 -o "${MTP_MODEL_DIR}")
    set_tests_properties(test-generate-iswa-model PROPERTIES FIXTURES_SETUP mtp-models)
    llama_test(test-speculative-mtp NAME test-speculative-mtp-iswa LABEL behavior ARGS -m "${MTP_MODEL_DIR}/gemma3-dense.gguf")
    set_tests_properties(test-speculative-mtp-iswa PROPERTIES FIXTURES_REQUIRED mtp-models)
    set_property(TEST test-speculative-mtp-iswa APPEND PROPERTY ENVIRONMENT "LLAMA_TEST_MTP_CASES=iswa")
    set_property(TEST test-generate-mtp-models test-generate-iswa-model test-speculative-mtp test-speculative-mtp-qwen4 test-speculative-mtp-iswa
        APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
    if (TARGET test-server-ckpt)
        llama_test(test-server-ckpt LABEL behavior ARGS -m "${RS_ROLLBACK_DIR}/qwen35moe-moe.gguf" --mtp-model "${MTP_MODEL_DIR}/qwen35moe-moe-mtp.gguf")
        set_tests_properties(test-server-ckpt PROPERTIES FIXTURES_REQUIRED "recurrent-rollback-model;mtp-models")
        # CPU only: in a CUDA or HIP build the GPU backend is not registered (GGML_DISABLE_CUDA), the test also asks for no device
        set_property(TEST test-server-ckpt APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
    endif()
    if (TARGET test-speculative-shortlist-mtp)
        # the checks of a head read on tensors of the CPU backend, no model (the device run needs a model, see the hip-gfx1103 entries)
        llama_test(test-speculative-shortlist-mtp NAME test-speculative-shortlist-mtp-self LABEL behavior ARGS --self-test)
        set_property(TEST test-speculative-shortlist-mtp-self APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
    endif()
    if (TARGET test-server-sched)
        llama_test(test-server-sched LABEL behavior ARGS -m "${MTP_MODEL_DIR}/qwen4exp-moe-mtp.gguf")
        set_tests_properties(test-server-sched PROPERTIES FIXTURES_REQUIRED mtp-models)
        # the qwen4exp contexts under sched_invariant on the CPU: the scheduler-only test arm (scheduler semantics, never Qwen4 output);
        # LLAMA_TEST_SCHED_OTHER_MODEL: a model of another architecture than qwen4exp, for the rules of --sched-invariant that are those of qwen4exp
        set_property(TEST test-server-sched APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1;LLAMA_ARG_SCHED_INVARIANT=1"
            "LLAMA_TEST_FLAG=1" "LLAMA_TEST_SCHED_ARM=sched-only" "LLAMA_TEST_SCHED_OTHER_MODEL=${MTP_MODEL_DIR}/qwen35moe-moe-mtp.gguf")
    endif()
    if (TARGET test-server-log-evidence)
        llama_test(test-server-log-evidence LABEL behavior ARGS -m "${MTP_MODEL_DIR}/qwen4exp-moe-mtp.gguf")
        set_tests_properties(test-server-log-evidence PROPERTIES FIXTURES_REQUIRED mtp-models)
        set_property(TEST test-server-log-evidence APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
    endif()
endif()

# a qwen4exp MTP draft model without token embedding and output head (--spec-draft-target-io): the contexts that cannot take those of
# ctx_other are refused with an error, the one that can is made; --fit measures the draft next to a context of the target
llama_test(test-llama-archs NAME test-qwen4-target-io LABEL behavior ARGS -s 1 --target-io)
set_property(TEST test-qwen4-target-io APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")

# the warning of the context constructor for attention without flash attention on an F16/BF16 V cache on AMD WMMA: a copy of the CPU
# device under a registry named "ROCm" stands for a ROCm device
llama_test(test-llama-archs NAME test-kqv-wmma-warn LABEL behavior ARGS -s 1 --kqv-wmma-warn)
set_property(TEST test-kqv-wmma-warn APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")

if (NOT WIN32 AND LLAMA_BUILD_COMMON AND LLAMA_BUILD_TOOLS)
    # llama-mtp-graft (tools/mtp-graft, configured after this directory) on generated files: the output, the links to the other
    # shards, the refusals; one case writes tensors of 64 MiB + 64 KiB in the build directory
    llama_build(test-mtp-graft.cpp LINK ggml-base)
    add_dependencies(test-mtp-graft llama-mtp-graft)
    llama_test(test-mtp-graft LABEL behavior ARGS $<TARGET_FILE:llama-mtp-graft> ${CMAKE_CURRENT_BINARY_DIR})
endif()

if (NOT WIN32)
    # qwen4.fill_noleaf: the qwen4exp graphs read no leaf from a compute buffer and give the logits of GGML_KPERF_OFF=qwen4.fill_noleaf
    # (each setting in a child process of its own)
    llama_test(test-llama-archs NAME test-qwen4-fill-noleaf LABEL behavior ARGS -s 1 --leaves)
    set_property(TEST test-qwen4-fill-noleaf APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
endif()

if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # qwen4.ple_mlock: the PLE table and the token embedding table of a qwen4exp model are locked in RAM after the load, only in an
    # anonymous CPU buffer, with one warning when RLIMIT_MEMLOCK is too low, and unlocked before the model frees them (each setting in a
    # child process of its own)
    llama_test(test-llama-archs NAME test-qwen4-ple-mlock LABEL behavior ARGS -s 1 --ple-mlock)
    set_property(TEST test-qwen4-ple-mlock APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
endif()

# qwen35moe.mtpstore_reserve: the compute buffers of an MTP draft context (qwen35moe, qwen4exp) and of its target do not grow in the
# steps of the server, and decode names the ubatch of a graph that grows them, not a growth in a memory update (CPU); the reserves
# take the prompt graph of one sequence and the dense attention of a shallow qwen4exp prompt (seen in the trace of qwen4.qsa_dense_shallow)
llama_test(test-llama-archs NAME test-mtp-reserve LABEL behavior ARGS -s 1 --mtp-reserve)
set_property(TEST test-mtp-reserve APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1" "GGML_KPERF_TRACE=qwen4.qsa_dense_shallow")

# qwen4.qsa_kv_window: a qwen4exp request gives the same logits alone and next to another sequence of a unified cache, and takes the
# window of the cells of its sequence only next to the other one (seen in the trace)
llama_test(test-llama-archs NAME test-qwen4-qsa-window LABEL behavior ARGS -s 1 --qsa-window)
set_property(TEST test-qwen4-qsa-window APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1" "GGML_KPERF_TRACE=qwen4.qsa_kv_window")
# the route counters of qwen4.qsa_tok: a ubatch whose eval callback cancels the compute counts as failed, not as computed
llama_test(test-llama-archs NAME test-qwen4-qsa-tok-settle LABEL behavior ARGS -s 1 --qsa-tok-settle)
set_property(TEST test-qwen4-qsa-tok-settle APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
# qwen4exp marks the SUM_ROWS of its PLE query (ggml_q35moe_mark_fixed_order) in the graphs it builds
llama_test(test-llama-archs NAME test-qwen4-ple-order LABEL behavior ARGS -s 1 --ple-order)
set_property(TEST test-qwen4-ple-order APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")

if (NOT WIN32)
    # qwen4exp seq_rm takes only a suffix or all of a sequence: a middle range of a forked sequence is refused and leaves the memory
    # (P's pooled keys in the cells it shares with the fork) as it was; rollbacks, whole sequences, an empty-child fork and ranges
    # without a position of the sequence still work; seq_cp into a sequence with cells of its own aborts before any cache changes
    # (it reads the parts of the memory through the internal memory types, and the seq_cp case runs in a child process)
    llama_test(test-llama-archs NAME test-qwen4-poolshare LABEL behavior ARGS -s 1 --poolshare)
    set_property(TEST test-qwen4-poolshare APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
endif()
# the output rows of a qwen4exp call split per sequence (ubatch_one_seq), read by batch index
llama_test(test-llama-archs NAME test-qwen4-one-seq-rows LABEL behavior ARGS -s 1 --one-seq-rows)
set_property(TEST test-qwen4-one-seq-rows APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
# a qwen4exp context under sched_invariant refuses a token of two sequences and a repeated position, its memory unchanged
llama_test(test-llama-archs NAME test-qwen4-one-owner LABEL behavior ARGS -s 1 --one-owner)
set_property(TEST test-qwen4-one-owner APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
if (NOT WIN32)
    # the creation check of a qwen4exp context under sched_invariant: one case per reason, the test arms and their flag
    llama_test(test-llama-archs NAME test-qwen4-sched-check LABEL behavior ARGS -s 1 --sched-check)
    set_property(TEST test-qwen4-sched-check APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
    # the scheduler-only fixture arm makes every qwen4exp ubatch class U with the one reason sched_only: witness and route lines together
    llama_test(test-llama-archs NAME test-qwen4-qsa-tok-sched-only LABEL behavior ARGS -s 1 --qsa-tok-sched-only)
    set_property(TEST test-qwen4-qsa-tok-sched-only APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
endif()
# the STORE_ONLY witness of the qwen4exp MTP mirror graphs, exact against the stores of their graphs (CPU)
llama_test(test-llama-archs NAME test-qwen4-store-only-count LABEL behavior ARGS -s 1 --qsa-store-only-count)
set_property(TEST test-qwen4-store-only-count APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
# a qwen4exp request after a prior occupant of its cells == the request on fresh cells, poisoned leftovers unread (CPU)
llama_test(test-llama-archs NAME test-qwen4-h13 LABEL behavior ARGS -s 1 --kpool-h13)
set_property(TEST test-qwen4-h13 APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
# the padded new pools of a qwen4exp call take empty cells only, also next to another sequence, and no non-rep pooled slot feeds a request (CPU)
llama_test(test-llama-archs NAME test-qwen4-pad1 LABEL behavior ARGS -s 1 --kpool-pad1)
set_property(TEST test-qwen4-pad1 APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
# a visible non-finite indexer score fails its decode call and leaves no state of it (CPU)
llama_test(test-llama-archs NAME test-qwen4-qsa-checks LABEL behavior ARGS -s 1 --qsa-checks)
set_property(TEST test-qwen4-qsa-checks APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
# a failed score check whose removal fails or throws leaves the context unusable with the latch of a failed decode (CPU)
llama_test(test-llama-archs NAME test-qwen4-qsa-checks-poison LABEL behavior ARGS -s 1 --qsa-checks-poison)
set_property(TEST test-qwen4-qsa-checks-poison APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
# a visible NaN in the scores the selection reads fails its decode call too (CPU; the CPU TOP_K sorts one integer key per column, a NaN
# has a place by its bits)
llama_test(test-llama-archs NAME test-qwen4-qsa-checks-nan LABEL behavior ARGS -s 1 --qsa-checks-nan)
set_property(TEST test-qwen4-qsa-checks-nan APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
# the padded new pools of a qwen4exp / glm5-next call take empty cells only: a full cache pads none, no row of a sequence changes (CPU)
llama_test(test-llama-archs NAME test-qwen4-kpool-pad-full LABEL behavior ARGS -s 1 --kpool-pad-full)
set_property(TEST test-qwen4-kpool-pad-full APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1" "GGML_KPERF_TRACE=qwen4.kpool_inc")
if (NOT WIN32)
    # a qwen4exp context (not an MTP draft) with embeddings is refused at creation with one error line, for every pooling type, and
    # llama_set_embeddings(true) on one without is refused with one line, the context unchanged (same logits, no extra reserve,
    # getters NULL); the context without embeddings decodes, a llama context still turns embeddings on (each case in a child process
    # of its own, as a case aborted in decode before)
    llama_test(test-llama-archs NAME test-qwen4-embd-refusal LABEL behavior ARGS -s 1 --embd-refusal)
    set_property(TEST test-qwen4-embd-refusal APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
endif()
# a padded new pool of a glm5-next / qwen4exp call gathers no row of the released cell it writes: NaN left there by a released sequence
# does not reach its pooled key (CPU)
llama_test(test-llama-archs NAME test-kpool-pad-residual LABEL behavior ARGS -s 1 --kpool-pad-residual)
set_property(TEST test-kpool-pad-residual APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")

if (NOT WIN32)
    # host.ckpt_staged: context checkpoints in pageable memory are copied with LLAMA_STATE_SEQ_FLAGS_STAGED, pinned ones without it; the
    # same bytes and restored states as with GGML_KPERF_OFF=host.ckpt_staged (each setting in a child process of its own)
    llama_test(test-llama-archs NAME test-ckpt-staged LABEL behavior ARGS -s 1 --ckpt-staged)
    # host.prewarm: the warm-up of one full ubatch (at most the context of a sequence) leaves no state behind: the same logits, sampled
    # tokens and warm-up state size as the default warm-up (each setting in a child process of its own)
    llama_test(test-llama-archs NAME test-prewarm LABEL behavior ARGS -s 1 --prewarm)
    # qwen4.mtp_eh_pairs: a qwen4exp MTP model with hc 16, an F16 eh_proj, an eval callback or a LoRA adapter keeps the eh_proj product
    # per token (no trace line) and gives the draft logits of GGML_KPERF_OFF=qwen4.mtp_eh_pairs; on the CPU no case takes the products of
    # 2 tokens, the hip-gfx1103 run below checks the guards on the device (each setting in a child process of its own)
    llama_test(test-llama-archs NAME test-qwen4-eh-pairs LABEL behavior ARGS -s 1 --eh-pairs)
    set_property(TEST test-ckpt-staged test-prewarm test-qwen4-eh-pairs APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
    # when a qwen4exp context splits its calls per sequence (requested, sched_invariant, not forced on the CPU) and the test override
    llama_test(test-llama-archs NAME test-qwen4-one-seq-split LABEL behavior ARGS -s 1 --one-seq-split)
    set_property(TEST test-qwen4-one-seq-split APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
endif()

# Test context state handling across all architectures, using the generated dummy models
llama_test(
    test-llama-context
    LABEL "main behavior backend"
    ARGS --models "${MODEL_DIR}"
)
# abort on graph reallocations that the initial reserve should have covered
set_tests_properties(test-llama-context PROPERTIES
    FIXTURES_REQUIRED generate-models
    ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
)
# CPU only, as test-recurrent-rollback: in a CUDA or HIP build the GPU backend is not registered
set_property(TEST test-llama-context APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")

if (NOT WIN32)
    # host.prewarm in llama-server: the server asks for the staging buffers of its state copies at load (prompt cache without context
    # checkpoints, context checkpoints without prompt cache), not without such copies (CPU, a generated model)
    llama_build_and_test(test-server-prewarm.cpp LABEL behavior ARGS -m "${MODEL_DIR}/qwen35-dense.gguf")
    target_include_directories(test-server-prewarm PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-prewarm PRIVATE server-context)
    set_tests_properties(test-server-prewarm PROPERTIES
        FIXTURES_REQUIRED generate-models
        ENVIRONMENT "GGML_KPERF_ON=host.prewarm"
    )
    set_property(TEST test-server-prewarm APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
    # the same with a qwen4exp model: its kperf line is longer than 2 KiB and must be logged whole
    llama_test(test-server-prewarm NAME test-server-prewarm-qwen4 LABEL behavior ARGS -m "${MODEL_DIR}/qwen4exp-moe.gguf")
    set_tests_properties(test-server-prewarm-qwen4 PROPERTIES
        FIXTURES_REQUIRED generate-models
        ENVIRONMENT "GGML_KPERF_ON=host.prewarm"
    )
    set_property(TEST test-server-prewarm-qwen4 APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
    # --sched-invariant refuses backend sampling of the target: a request that asks for it at parse, --backend-sampling at the start,
    # and no backend sampler is set (CPU, a generated model)
    llama_build_and_test(test-server-backend-sampling.cpp LABEL behavior ARGS -m "${MODEL_DIR}/qwen35-dense.gguf")
    target_include_directories(test-server-backend-sampling PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-backend-sampling PRIVATE server-context)
    set_tests_properties(test-server-backend-sampling PROPERTIES FIXTURES_REQUIRED generate-models)
    set_property(TEST test-server-backend-sampling APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
endif()

# GGML_DISPATCH_WITNESS: the record of a ubatch is closed on every exit of its graph compute (a status, an abort, an exception of an eval
# callback), and a log callback that throws does not fail the ubatch; with another value than "1" no line is written (CPU, a generated
# model)
llama_build_and_test(test-dispatch-witness.cpp LABEL behavior ARGS -m "${MODEL_DIR}/qwen4exp-moe.gguf")
llama_test(test-dispatch-witness NAME test-dispatch-witness-off LABEL behavior ARGS -m "${MODEL_DIR}/qwen4exp-moe.gguf" --off)
set_tests_properties(test-dispatch-witness test-dispatch-witness-off PROPERTIES FIXTURES_REQUIRED generate-models)
set_property(TEST test-dispatch-witness APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1" "GGML_DISPATCH_WITNESS=1")
set_property(TEST test-dispatch-witness-off APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1" "GGML_DISPATCH_WITNESS=yes")

# GGML_DISPATCH_WITNESS: the topo digest of a graph with custom ops (their op params keep the addresses of a function and of user data)
# is the same in two processes of one build, and still tells apart the function, the task count, the user data and the parameters of the
# op (no model, no backend: the digest of llama-witness.cpp on graphs that are not allocated; the program runs itself as the second
# process)
if (NOT WIN32)
    llama_build_and_test(test-dispatch-witness-topo.cpp ${PROJECT_SOURCE_DIR}/src/llama-witness.cpp LABEL behavior
                         LINK ggml-base ${CMAKE_DL_LIBS})
    target_include_directories(test-dispatch-witness-topo PRIVATE ${PROJECT_SOURCE_DIR}/src)
    set_tests_properties(test-dispatch-witness-topo PROPERTIES SKIP_RETURN_CODE 77)
endif()

# the loggers of libllama and ggml free the heap buffer of a long line also when the log callback throws (CPU, no model); the test reads
# the heap in use with mallinfo2 (glibc 2.33 and later), so it is built only where a program that calls it compiles and links
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("#include <malloc.h>
int main() { return (int) mallinfo2().uordblks; }" LLAMA_TEST_HAVE_MALLINFO2)
if (LLAMA_TEST_HAVE_MALLINFO2)
    llama_build_and_test(test-log-throw.cpp LABEL behavior)
    target_include_directories(test-log-throw PRIVATE ${PROJECT_SOURCE_DIR}/src)
    set_property(TEST test-log-throw APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
else()
    message(STATUS "test-log-throw is not built: mallinfo2 is not available")
endif()

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
# without the Python packages of the conversion code (numpy, torch, safetensors, transformers) these two are skipped, not failed
set_tests_properties(test-conversion-fp8 test-kv-cache-scales PROPERTIES
    SKIP_REGULAR_EXPRESSION "ModuleNotFoundError: No module named '(numpy|torch|safetensors|transformers)'")
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(test-log-pause.cpp  LABEL behavior)
llama_build_and_test(test-speculative-shortlist.cpp  LABEL behavior)
llama_build_and_test(test-tok-cache.cpp  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_build_and_test(test-backend-staged.cpp  LABEL behavior LINK ggml-base)
# the copy paths of the CUDA / HIP backend (ggml/src/ggml-cuda/cpy-path.h) on the host
llama_build_and_test(test-cuda-cpy-path.cpp  LABEL behavior LINK ggml-base)
if (NOT WIN32)
    # the table reads the environment once per process: every case runs in a forked child
    llama_build_and_test(test-kperf.cpp  LABEL behavior LINK ggml-base)
    # the refusal of GGML_KPERF_OFF with every hip.* entry off: the query and the refusal in forked children (every build); in a gfx1103
    # HIP build also the start of the registry with GGML_DISABLE_CUDA=1 (it refuses before the backend, so no run starts the GPU runtime)
    llama_build_and_test(test-kperf-hip-off.cpp  LABEL behavior LINK ggml ggml-base)
    if (TARGET ggml-hip)
        get_target_property(KPERF_HIP_OFF_GFX1103 ggml-hip GGML_HIP_GFX1103_FAST)
        if (KPERF_HIP_OFF_GFX1103 AND NOT GGML_BACKEND_DL)
            target_compile_definitions(test-kperf-hip-off PRIVATE GGML_KPERF_REFUSE_HIP_OFF)
        endif()
    endif()
    # TOP_K / ARGSORT ties on the CPU backend; the GPU run is registered with the gfx1103 fixtures below
    llama_build_and_test(test-sort-ties.cpp  LABEL behavior LINK ggml ggml-base)
    set_property(TEST test-sort-ties APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
    # the loaded-module check of hip-memcpy-2d on synthetic /proc/<pid>/maps text (host only; Linux: /proc, sys/sysmacros.h)
    if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
        llama_build_and_test(test-hip-memcpy-2d-module.cpp  LABEL behavior LINK vendor::hash)
    endif()
endif()
if (GGML_HIP AND GGML_CUDA_FA AND TARGET ggml-hip AND NOT WIN32)
    # Reads the gfx1103 code objects in the built library: needs no GPU and links no library of the project.
    # Only for builds with gfx1103 among the device targets, a library for other targets has no such code object.
    # Only with GGML_CUDA_FA: without it (GGML_CUDA_NO_FA) these kernels are stubs that print an error, and the test fails on them.
    # The targets are the ones the compiler gets (ggml/src/ggml-hip/CMakeLists.txt): the HIP architectures of the library, or GPU_TARGETS with hipcc.
    if (CMAKE_CXX_COMPILER MATCHES "hipcc(\\.bat)?$")
        set(LLAMA_TEST_HIP_TARGETS ${GPU_TARGETS})
    else()
        get_target_property(LLAMA_TEST_HIP_TARGETS ggml-hip HIP_ARCHITECTURES)
    endif()
    if ("gfx1103" IN_LIST LLAMA_TEST_HIP_TARGETS)
        add_executable(test-hip-kernel-scratch test-hip-kernel-scratch.cpp)
        target_compile_features(test-hip-kernel-scratch PRIVATE cxx_std_17)
        # the test reads the file of the library and does not link it: building the test builds the library first
        add_dependencies(test-hip-kernel-scratch ggml-hip)
        # the kernels of the MMQ code that the test checks are in the library only with GGML_HIP_GFX1103_FAST (ggml/src/ggml-hip/CMakeLists.txt)
        get_target_property(LLAMA_TEST_HIP_GFX1103_FAST ggml-hip GGML_HIP_GFX1103_FAST)
        if (LLAMA_TEST_HIP_GFX1103_FAST)
            target_compile_definitions(test-hip-kernel-scratch PRIVATE GGML_HIP_GFX1103_FAST)
            # Standalone gfx1103 HIP GPU kernel fixtures: always built so compile regressions are caught;
            # opt-in for ctest (LLAMA_CTEST_HIP_GFX1103=ON, run via ctest -L hip-gfx1103) so plain ctest does not grab the GPU.
            # ctest -L takes a regular expression: -L hip-gfx1103 also matches the label hip-gfx1103-shared below and runs both sets;
            # use -L '^hip-gfx1103$' for these fixtures alone and -L '^hip-gfx1103-shared$' for the shared ones alone.
            option(LLAMA_CTEST_HIP_GFX1103 "Register gfx1103 GPU hip-* kernel fixtures with ctest (claims the GPU)" OFF)
            foreach(hip_fixture hip-fasparse-dec hip-qsa-dec hip-qsa-pfattn hip-qsa-indexer hip-qsa-indexer-iso hip-qsa-ws hip-qwen4-gdn hip-qwen4-ffn hip-qwen4-hc-ple hip-mmq-dense-pipe hip-topk-rows hip-fa-rows hip-mmvq-cols hip-qwen4-mtp-eh hip-fa-masked-v hip-qsa-tok hip-qsa-tok-f hip-wmma-facts hip-qsa-tok-fy hip-qsa-tok-body hip-qsa-tok-d0 hip-qsa-tok-op)
                add_executable(${hip_fixture} ${hip_fixture}.cpp)
                target_compile_features(${hip_fixture} PRIVATE cxx_std_17)
                target_include_directories(${hip_fixture} PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
                target_link_libraries(${hip_fixture} PRIVATE ggml ggml-base)
                add_dependencies(${hip_fixture} ggml-hip)
                if (LLAMA_CTEST_HIP_GFX1103)
                    llama_test(${hip_fixture} LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip>)
                endif()
            endforeach()
            # the qwen4.qsa_* ops of the QSA part of test-sort-ties
            if (TARGET test-sort-ties)
                target_compile_definitions(test-sort-ties PRIVATE GGML_HIP_GFX1103_FAST)
                if (LLAMA_CTEST_HIP_GFX1103)
                    llama_test(test-sort-ties NAME test-sort-ties-rocm LABEL hip-gfx1103 ARGS ROCm0)
                endif()
            endif()
            # the 2D device copy (ggml_cuda_memcpy_2d_d2d) and the 1D device copies inside graph ops (same-type contiguous CPY / CONT / DUP,
            # CONCAT on dim 3): each fixture gets the directory and the SHA-256 of the libggml-hip.so it must load
            foreach(hip_fixture hip-memcpy-2d hip-memcpy-1d)
                add_executable(${hip_fixture} ${hip_fixture}.cpp)
                target_compile_features(${hip_fixture} PRIVATE cxx_std_17)
                target_include_directories(${hip_fixture} PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
                target_link_libraries(${hip_fixture} PRIVATE ggml ggml-base vendor::hash)
                add_dependencies(${hip_fixture} ggml-hip)
                if (LLAMA_CTEST_HIP_GFX1103)
                    llama_test_cmd(${CMAKE_CURRENT_SOURCE_DIR}/hip-memcpy-2d.sh NAME ${hip_fixture} LABEL hip-gfx1103
                        ARGS $<TARGET_FILE:${hip_fixture}> $<TARGET_FILE:ggml-hip>)
                endif()
            endforeach()
            # T-A10: the content-dependent dispatch switches of the class-F path cross for an earlier row when only later rows change;
            # one process per case (the sensitivity build of the library sets TA10_SENS to the case and passes --sens)
            add_executable(hip-qwen4-ta10 hip-qwen4-ta10.cpp)
            target_compile_features(hip-qwen4-ta10 PRIVATE cxx_std_17)
            target_include_directories(hip-qwen4-ta10 PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
            target_link_libraries(hip-qwen4-ta10 PRIVATE ggml ggml-base)
            add_dependencies(hip-qwen4-ta10 ggml-hip)
            if (LLAMA_CTEST_HIP_GFX1103)
                foreach(ta10_case S1 S3 S4 S5a S5b S6)
                    llama_test(hip-qwen4-ta10 NAME hip-qwen4-ta10-${ta10_case} LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip> --case ${ta10_case})
                    set_tests_properties(hip-qwen4-ta10-${ta10_case} PROPERTIES ENVIRONMENT
                        "GGML_KPERF_TRACE=qwen35moe.exptail,qwen35moe.mmids,qwen35moe.ffnm,qwen4.qsa_indexer_topk,qwen4.qsa_topk_stream2")
                endforeach()
                # the streaming refine alone (its capture overflow and rescan)
                set_property(TEST hip-qwen4-ta10-S5a APPEND PROPERTY ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_topk_stream2")
            endif()
            # the host part of hip-qsa-tok-body (no device): the reader of the kernel log, the lists of the cases, unique check names
            llama_test(hip-qsa-tok-body NAME hip-qsa-tok-body-self LABEL behavior ARGS --self-check)
            # the host part of hip-qsa-tok-d0 (no device): its inputs and the host model of the dz list against the oracle
            llama_test(hip-qsa-tok-d0 NAME hip-qsa-tok-d0-self LABEL behavior ARGS --self-check)
            # the host part of hip-qsa-tok-op (no device): the grid, its inputs, the plan of the launch against the contract of each form
            llama_test(hip-qsa-tok-op NAME hip-qsa-tok-op-self LABEL behavior ARGS --self-check)
            # the scan of the thresholds of the form choice of qwen4.qsa_tok: one part per run (--part), report-only times after == Om, so
            # not in the hip-gfx1103 list above; its host part (the grid, the inputs) without a device
            add_executable(hip-qsa-tok-scan hip-qsa-tok-scan.cpp)
            target_compile_features(hip-qsa-tok-scan PRIVATE cxx_std_17)
            target_include_directories(hip-qsa-tok-scan PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
            target_link_libraries(hip-qsa-tok-scan PRIVATE ggml ggml-base)
            add_dependencies(hip-qsa-tok-scan ggml-hip)
            llama_test(hip-qsa-tok-scan NAME hip-qsa-tok-scan-self LABEL behavior ARGS --self-check)
            # the device premise of the gfx1103 fixtures on the host: a backend without device code (GGML_BACKEND_PATH) answers the
            # property query; the script sets GGML_DISABLE_CUDA=1, so the HIP backend is not registered and no run opens the GPU
            add_library(hip-fixture-premise-backend MODULE hip-fixture-premise-backend.cpp)
            target_include_directories(hip-fixture-premise-backend PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
            target_link_libraries(hip-fixture-premise-backend PRIVATE ggml-base)
            llama_test_cmd(${CMAKE_CURRENT_SOURCE_DIR}/hip-fixture-premise.sh NAME hip-fixture-premise LABEL behavior
                ARGS $<TARGET_FILE_DIR:hip-qsa-tok-f> $<TARGET_FILE:hip-fixture-premise-backend>)
            # qwen4.qsa_kcompact invariant driver: libllama internals and a real Qwen4 model (LLAMA_KCMP_MODEL, skipped without it)
            add_executable(hip-qwen4-kcmp hip-qwen4-kcmp.cpp)
            target_compile_features(hip-qwen4-kcmp PRIVATE cxx_std_17)
            target_include_directories(hip-qwen4-kcmp PRIVATE ${PROJECT_SOURCE_DIR}/src)
            target_link_libraries(hip-qwen4-kcmp PRIVATE llama ggml)
            # qwen4.qsa_ws_alloc with the per-sequence split (within the reserve) and with its test override (a graph with more pools
            # than the reserve): libllama internals and the model of LLAMA_KCMP_MODEL
            add_executable(hip-qwen4-ws-grow hip-qwen4-ws-grow.cpp)
            target_compile_features(hip-qwen4-ws-grow PRIVATE cxx_std_17)
            target_include_directories(hip-qwen4-ws-grow PRIVATE ${PROJECT_SOURCE_DIR}/src)
            target_link_libraries(hip-qwen4-ws-grow PRIVATE llama ggml)
            if (LLAMA_CTEST_HIP_GFX1103)
                llama_test(test-lightning-indexer-mask NAME test-lightning-indexer-mask-hip LABEL hip-gfx1103 ARGS ROCm0)
                llama_test(test-qwen4-qsa-mask NAME test-qwen4-qsa-mask-hip LABEL hip-gfx1103 ARGS ROCm0)
                llama_test(hip-qsa-indexer NAME hip-qsa-indexer-wmma LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip>)
                set_tests_properties(hip-qsa-indexer-wmma PROPERTIES ENVIRONMENT "GGML_QWEN4_INDEXER_WMMA=1")
                # the isolation checks with the opt-in WMMA indexer; without it hip-qsa-indexer-iso checks that the op is refused
                llama_test(hip-qsa-indexer-iso NAME hip-qsa-indexer-iso-wmma LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip>)
                set_tests_properties(hip-qsa-indexer-iso-wmma PROPERTIES ENVIRONMENT "GGML_QWEN4_INDEXER_WMMA=1")
                # with qwen4.qsa_kcompact off (also through qwen4.qsa_indexer, which it needs) the compact op must be refused
                llama_test(hip-qsa-indexer NAME hip-qsa-indexer-kcmp-off LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip>)
                set_tests_properties(hip-qsa-indexer-kcmp-off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_kcompact")
                llama_test(hip-qsa-indexer NAME hip-qsa-indexer-f16-compact LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip> --check-f16-compact)
                set_tests_properties(hip-qsa-indexer-f16-compact PROPERTIES ENVIRONMENT "GGML_KPERF_TRACE=qwen4.qsa_indexer,qwen4.qsa_kcompact")
                llama_test(hip-qsa-indexer NAME hip-qsa-indexer-idx-off LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip>)
                set_tests_properties(hip-qsa-indexer-idx-off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_indexer")
                # the trace of the certified top-k with HIP graphs on: no readback under capture, stats from the other launches
                llama_test(hip-qsa-indexer NAME hip-qsa-indexer-topk-trace LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip>)
                set_tests_properties(hip-qsa-indexer-topk-trace PROPERTIES ENVIRONMENT "GGML_KPERF_TRACE=qwen4.qsa_indexer_topk")
                # the same through the trace of qwen4.qsa_topk_stream2 alone; its HIT lines end with stream2=1
                llama_test(hip-qsa-indexer NAME hip-qsa-indexer-s2-trace LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip>)
                set_tests_properties(hip-qsa-indexer-s2-trace PROPERTIES ENVIRONMENT "GGML_KPERF_TRACE=qwen4.qsa_topk_stream2")
                llama_test(hip-qsa-indexer NAME hip-qsa-indexer-pp LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip> --pp-check)
                llama_test(hip-qsa-indexer NAME hip-qsa-indexer-pp-off LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip> --pp-check-off)
                set_tests_properties(hip-qsa-indexer-pp hip-qsa-indexer-pp-off PROPERTIES ENVIRONMENT "GGML_KPERF_TRACE=qwen4.qsa_topk_stream2,qwen4.qsa_pa32,qwen4.qsa_coarse_pair")
                set_property(TEST hip-qsa-indexer-pp-off APPEND PROPERTY ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_pa32,qwen4.qsa_coarse_pair")
                llama_test(hip-qsa-tok-op NAME hip-qsa-tok-op-pp LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip> --part pp)
                llama_test(hip-qsa-tok-op NAME hip-qsa-tok-op-pp-off LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip> --part pp-off)
                set_tests_properties(hip-qsa-tok-op-pp hip-qsa-tok-op-pp-off PROPERTIES ENVIRONMENT "GGML_KPERF_TRACE=qwen4.qsa_pw_pair")
                set_property(TEST hip-qsa-tok-op-pp-off APPEND PROPERTY ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_pw_pair")
                llama_test(hip-qsa-tok-body NAME hip-qsa-tok-body-pw-off LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip> --part loads-off)
                set_tests_properties(hip-qsa-tok-body-pw-off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_pw_pair;GGML_KPERF_TRACE=qwen4.qsa_pw_pair")
                # graph runs with v3 and the cert_v2 epilogue only (the v3e lines still compare qwen4.qsa_coarse_epi through the debug hook)
                llama_test(hip-qsa-indexer NAME hip-qsa-indexer-epi-off LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip>)
                set_tests_properties(hip-qsa-indexer-epi-off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_coarse_epi")
                # qwen4.qsa_coarse_epi without qwen4.qsa_coarse_gmax2 (its reference)
                llama_test(hip-qsa-indexer NAME hip-qsa-indexer-gmax2-off LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip>)
                set_tests_properties(hip-qsa-indexer-gmax2-off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_coarse_gmax2")
                # qwen4.qsa_coarse_gmax2 without qwen4.qsa_coarse_hloop (its reference)
                llama_test(hip-qsa-indexer NAME hip-qsa-indexer-hloop-off LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip>)
                set_tests_properties(hip-qsa-indexer-hloop-off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_coarse_hloop")
                # raw top-k of every cert case with qwen4.qsa_topk_stream2 off; hip-qsa-indexer compares its output against it
                llama_test(hip-qsa-indexer NAME hip-qsa-indexer-topk-s2-ref LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip>)
                set_tests_properties(hip-qsa-indexer-topk-s2-ref PROPERTIES FIXTURES_SETUP qsa_topk_s2_ref
                    ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_topk_stream2;HIP_QSA_TOPK_RAW_OUT=${CMAKE_CURRENT_BINARY_DIR}/hip-qsa-topk-s2-ref.bin")
                set_tests_properties(hip-qsa-indexer PROPERTIES FIXTURES_REQUIRED qsa_topk_s2_ref
                    ENVIRONMENT "HIP_QSA_TOPK_RAW_REF=${CMAKE_CURRENT_BINARY_DIR}/hip-qsa-topk-s2-ref.bin")
                # skipped (77) without the model of LLAMA_KCMP_MODEL: ctest lists it as not run, not as passed
                llama_test(hip-qwen4-kcmp LABEL hip-gfx1103)
                set_tests_properties(hip-qwen4-kcmp PROPERTIES SKIP_RETURN_CODE 77)
                # the same hashes with qwen4.qsa_ws_alloc on (traced) and off; skipped (77) without the model of LLAMA_KCMP_MODEL
                # runs about 7 minutes: own label, ctest -L hip-ws-grow (no hip-gfx1103 in the name, so -L hip-gfx1103 does not run it)
                llama_test_cmd(${CMAKE_CURRENT_SOURCE_DIR}/hip-qwen4-ws-grow-ab.sh NAME hip-qwen4-ws-grow LABEL hip-ws-grow
                    ARGS $<TARGET_FILE:hip-qwen4-ws-grow>)
                set_tests_properties(hip-qwen4-ws-grow PROPERTIES SKIP_RETURN_CODE 77)
                # the loop of qwen4.qsa_pfattn for Q8_0 K/V (the reference of qwen4.qsa_pfattn_pipe), also 0-ULP vs hip.sparse_wmma
                llama_test(hip-qsa-pfattn NAME hip-qsa-pfattn-pipe-off LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip>)
                set_tests_properties(hip-qsa-pfattn-pipe-off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_pfattn_pipe")
                # qwen4.qsa_ws_alloc: the allocation keeps the top-k workspace of qwen4.qsa_topk_stream2 when the launch does not use it,
                # and with the entry off the ops are made without the flag
                llama_test(hip-qsa-ws NAME hip-qsa-ws-s2-off LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip>)
                set_tests_properties(hip-qsa-ws-s2-off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_topk_stream2")
                llama_test(hip-qsa-ws NAME hip-qsa-ws-off LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip>)
                set_tests_properties(hip-qsa-ws-off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_ws_alloc")
                # Check the same column sums with the stock MMVQ launch shapes.
                llama_test(hip-mmvq-cols NAME hip-mmvq-cols-rdna3-off LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip>)
                set_tests_properties(hip-mmvq-cols-rdna3-off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=hip.mmvq_rdna3")
                foreach(mode resident-gdn resident-off)
                    llama_test(hip-mmvq-cols NAME hip-mmvq-cols-${mode} LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip> ${mode})
                endforeach()
                set_tests_properties(hip-mmvq-cols-resident-off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen4.gdn_q8")
                foreach(mode router16 routerbad router16off)
                    llama_test(hip-qwen4-ffn NAME hip-qwen4-ffn-${mode} LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip> ${mode})
                endforeach()
                set_tests_properties(hip-qwen4-ffn-router16off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen4.router16")
                # the guards of qwen4.mtp_eh_pairs on the device (test-qwen4-eh-pairs): the Q8_0 reference case takes the products of
                # 2 tokens, the others do not, every case gives the draft logits of GGML_KPERF_OFF=qwen4.mtp_eh_pairs
                llama_test(test-llama-archs NAME test-qwen4-eh-pairs-gfx1103 LABEL hip-gfx1103 ARGS -s 1 --eh-pairs-gpu)
                # the padded new-pool lists of test-qwen4-kpool-pad-full on the device (one ubatch: 0 in a full cache, 5 with free cells;
                # per sequence: 1, 1, 1, 0 and 1, 1, 1, 1), every qwen4exp indexer K cache in a device buffer
                llama_test(test-llama-archs NAME test-qwen4-kpool-pad-full-gfx1103 LABEL hip-gfx1103 ARGS -s 1 --kpool-pad-full-gpu)
                set_tests_properties(test-qwen4-kpool-pad-full-gfx1103 PROPERTIES ENVIRONMENT "GGML_KPERF_TRACE=qwen4.kpool_inc")
            endif()
            # Standalone fixtures of the shared Qwen3.5 / Qwen3.6 kernels (q35moe-hip-*, qwen35-hip-*): built and registered like the hip-* fixtures,
            # ctest -L hip-gfx1103-shared. Each one gets the directory of the backend libraries.
            set(LLAMA_TEST_HIP_SHARED
                q35moe-hip-actq8 q35moe-hip-attnpre q35moe-hip-fa4pipe q35moe-hip-fa4valu q35moe-hip-fa8q8 q35moe-hip-ffn q35moe-hip-gdnpf
                q35moe-hip-lfuse q35moe-hip-pffuse q35moe-hip-pffuse2 q35moe-hip-pfkeep q35moe-hip-pfmmn q35moe-hip-pfplanar q35moe-hip-pfslice
                q35moe-hip-qshare q35moe-hip-upq8 qwen35-hip-decode qwen35-hip-fagqa4 qwen35-hip-pffuse qwen35-hip-pfqpre)
            foreach(hip_fixture ${LLAMA_TEST_HIP_SHARED} q35moe-hip-memops)
                add_executable(${hip_fixture} ${hip_fixture}.cpp)
                target_compile_features(${hip_fixture} PRIVATE cxx_std_17)
                target_include_directories(${hip_fixture} PRIVATE ${PROJECT_SOURCE_DIR}/ggml/include ${PROJECT_SOURCE_DIR}/ggml/src)
                target_link_libraries(${hip_fixture} PRIVATE ggml ggml-base)
                add_dependencies(${hip_fixture} ggml-hip)
            endforeach()
            # q35moe-hip-memops runs a real Qwen3.6-35B-A3B model through the llama API
            target_link_libraries(q35moe-hip-memops PRIVATE llama)
            set(LLAMA_CTEST_HIP_QWEN35MOE_MODEL "" CACHE FILEPATH "Qwen3.6-35B-A3B GGUF for the q35moe-hip-memops test (skipped without it)")
            set(LLAMA_CTEST_HIP_CORPUS          "" CACHE FILEPATH "text of 4000 or more tokens for the q35moe-hip-memops test (skipped without it)")
            # hip-qwen4-integ: Qwen4 and Qwen3.5-4B in one process (real models through the llama API, skipped without
            # them; the corpus must give 16000 or more Qwen4 tokens). Empty cache paths leave the LLAMA_INTEG_* variables of the caller.
            add_executable(hip-qwen4-integ hip-qwen4-integ.cpp)
            target_compile_features(hip-qwen4-integ PRIVATE cxx_std_17)
            target_link_libraries(hip-qwen4-integ PRIVATE llama)
            set(LLAMA_CTEST_HIP_QWEN4_MODEL "" CACHE FILEPATH "Qwen4-35B-A3B GGUF (first shard) for the hip-qwen4-integ test (skipped without it)")
            set(LLAMA_CTEST_HIP_CLS_MODEL   "" CACHE FILEPATH "Qwen3.5-4B GGUF for the hip-qwen4-integ test (skipped without it)")
            # test-qwen4-cob: the rows of a request co-batched with other requests vs in calls of their own, on Qwen4 with an MTP head
            # (registered only with the model and the corpus; the test fails, it does not skip, when the model, the corpus or the GPU is missing)
            llama_build(test-qwen4-cob.cpp)
            # test-qwen4-isoc: the X12 checkpoint and ISO-ROUTE-1 p-min contract checks on Qwen4 with an MTP head (a model run on the GPU,
            # not registered: requires a model and test inputs)
            llama_build(test-qwen4-isoc.cpp)
            set(LLAMA_CTEST_HIP_QWEN4_MTP_MODEL "" CACHE FILEPATH "Qwen4-35B-A3B GGUF with an MTP head (first shard) for test-qwen4-cob and test-speculative-shortlist-mtp (each not registered without it)")
            set(LLAMA_CTEST_HIP_QWEN4_SHORTLIST "" CACHE FILEPATH "MTP draft shortlist of the Qwen4 preset for test-qwen4-cob (the full draft head without it)")
            set(LLAMA_CTEST_HIP_QWEN4_SHORTLIST_N "32768" CACHE STRING "rows of LLAMA_CTEST_HIP_QWEN4_SHORTLIST that test-qwen4-cob uses")
            if (LLAMA_CTEST_HIP_GFX1103)
                foreach(hip_fixture ${LLAMA_TEST_HIP_SHARED})
                    llama_test(${hip_fixture} LABEL hip-gfx1103-shared ARGS $<TARGET_FILE_DIR:ggml-hip>)
                endforeach()
                llama_test(hip-qwen4-ffn NAME hip-qwen4-q6-verify LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip> q6planes)
                llama_test(q35moe-hip-actq8 NAME hip-qwen4-q6-prefill LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip> --q6planes)
                llama_test(q35moe-hip-actq8 NAME hip-qwen4-q6-fallback LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip> --q6planes 63 64)
                set_tests_properties(hip-qwen4-q6-fallback PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen35moe.exptail")
                llama_test(q35moe-hip-actq8 NAME hip-qwen4-moe-rows LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip> --qwen4)
                llama_test(q35moe-hip-actq8 NAME hip-qwen4-moe-rows-off LABEL hip-gfx1103 ARGS $<TARGET_FILE_DIR:ggml-hip> --qwen4 257 1024)
                set_tests_properties(hip-qwen4-moe-rows-off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen4.moe_rows")
                foreach(tag IN ITEMS on off)
                    set(off "qwen35.xs_pack")
                    if(tag STREQUAL "off")
                        set(off "qwen35.xs_pack,qwen35.xs_short")
                    endif()
                    llama_test(qwen35-hip-pffuse NAME qwen35-hip-pffuse-short-${tag} LABEL hip-gfx1103-shared ARGS $<TARGET_FILE_DIR:ggml-hip> --short)
                    set_tests_properties(qwen35-hip-pffuse-short-${tag} PROPERTIES ENVIRONMENT "GGML_QWEN35_Q6K_MMQ=1;GGML_KPERF_OFF=${off}")
                endforeach()
                llama_test(qwen35-hip-pffuse NAME qwen35-hip-pffuse-xs LABEL hip-gfx1103-shared ARGS $<TARGET_FILE_DIR:ggml-hip> --xs)
                set_tests_properties(qwen35-hip-pffuse-xs PROPERTIES ENVIRONMENT "GGML_QWEN35_Q6K_MMQ=1")
                llama_test(qwen35-hip-pffuse NAME qwen35-hip-pffuse-scales LABEL hip-gfx1103-shared ARGS $<TARGET_FILE_DIR:ggml-hip> --scales)
                set_tests_properties(qwen35-hip-pffuse-scales PROPERTIES ENVIRONMENT "GGML_QWEN35_Q6K_MMQ=1")
                foreach(mode "base=qwen35.normq_ffn,qwen35.normq_attn" "ffn=qwen35.normq_attn" "attn=qwen35.normq_ffn" "both=qwen35.xs_pack")
                    string(REPLACE "=" ";" fields "${mode}")
                    list(GET fields 0 tag)
                    list(GET fields 1 off)
                    llama_test(qwen35-hip-pffuse NAME qwen35-hip-pffuse-normq-${tag} LABEL hip-gfx1103-shared ARGS $<TARGET_FILE_DIR:ggml-hip> --normq)
                    set_tests_properties(qwen35-hip-pffuse-normq-${tag} PROPERTIES ENVIRONMENT "GGML_QWEN35_Q6K_MMQ=1;GGML_KPERF_OFF=${off}")
                endforeach()
                llama_test(qwen35-hip-pffuse NAME qwen35-hip-pffuse-gnorm LABEL hip-gfx1103-shared ARGS $<TARGET_FILE_DIR:ggml-hip> --gnorm)
                set_tests_properties(qwen35-hip-pffuse-gnorm PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen35.xs_pack")
                llama_test(qwen35-hip-pffuse NAME qwen35-hip-pffuse-gnorm-off LABEL hip-gfx1103-shared ARGS $<TARGET_FILE_DIR:ggml-hip> --gnorm)
                set_tests_properties(qwen35-hip-pffuse-gnorm-off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen35.xs_pack,qwen35.gnorm_ds4")
                llama_test(qwen35-hip-pffuse NAME qwen35-hip-pffuse-agate LABEL hip-gfx1103-shared ARGS $<TARGET_FILE_DIR:ggml-hip> --agate)
                set_tests_properties(qwen35-hip-pffuse-agate PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen35.xs_pack")
                llama_test(qwen35-hip-pffuse NAME qwen35-hip-pffuse-agate-off LABEL hip-gfx1103-shared ARGS $<TARGET_FILE_DIR:ggml-hip> --agate)
                set_tests_properties(qwen35-hip-pffuse-agate-off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen35.xs_pack,qwen35.agate_ds4")
                llama_test(q35moe-hip-gdnpf NAME q35moe-hip-gdnpf-dense-guard LABEL hip-gfx1103-shared ARGS --dense-guard)
                llama_test(q35moe-hip-gdnpf NAME q35moe-hip-gdnpf-dense LABEL hip-gfx1103-shared ARGS $<TARGET_FILE_DIR:ggml-hip> --dense)
                llama_test(q35moe-hip-gdnpf NAME q35moe-hip-gdnpf-dense-small LABEL hip-gfx1103-shared ARGS $<TARGET_FILE_DIR:ggml-hip> --dense-small)
                llama_test(q35moe-hip-gdnpf NAME q35moe-hip-gdnpf-dense-small-off LABEL hip-gfx1103-shared ARGS $<TARGET_FILE_DIR:ggml-hip> --dense-small)
                set_tests_properties(q35moe-hip-gdnpf-dense-small-off PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=qwen35.gdnpf_small")
                foreach(variant "sync=qwen35.gdnpf_lds4" "lds4=qwen35.gdnpf_conv")
                    string(REPLACE "=" ";" pair "${variant}")
                    list(GET pair 0 variant_name)
                    list(GET pair 1 variant_off)
                    llama_test(q35moe-hip-gdnpf NAME q35moe-hip-gdnpf-dense-${variant_name} LABEL hip-gfx1103-shared ARGS $<TARGET_FILE_DIR:ggml-hip> --dense)
                    set_tests_properties(q35moe-hip-gdnpf-dense-${variant_name} PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=${variant_off}")
                endforeach()
                # the runs that the header of q35moe-hip-gdnpf asks for: both sync kernels off, and each entry off alone
                foreach(variant
                        "sync-off=qwen35moe.gdnpf_sync,qwen35.gdnpf_sync" "q35moe-sync-off=qwen35moe.gdnpf_sync" "qwen35-sync-off=qwen35.gdnpf_sync"
                        "qwen35-lds4-off=qwen35.gdnpf_lds4" "qwen35-conv-off=qwen35.gdnpf_conv"
                        "lds-off=qwen35moe.gdnpf_lds" "lds4-off=qwen35moe.gdnpf_lds4" "conv-off=qwen35moe.gdnpf_conv")
                    string(REPLACE "=" ";" variant "${variant}")
                    list(GET variant 0 variant_name)
                    list(GET variant 1 variant_off)
                    llama_test(q35moe-hip-gdnpf NAME q35moe-hip-gdnpf-${variant_name} LABEL hip-gfx1103-shared ARGS $<TARGET_FILE_DIR:ggml-hip>)
                    set_tests_properties(q35moe-hip-gdnpf-${variant_name} PROPERTIES ENVIRONMENT "GGML_KPERF_OFF=${variant_off}")
                endforeach()
                # without HIP graphs the second run of a graph runs node by node and must not see the copy that the first run kept
                llama_test(q35moe-hip-qshare NAME q35moe-hip-qshare-nographs LABEL hip-gfx1103-shared ARGS $<TARGET_FILE_DIR:ggml-hip>)
                set_tests_properties(q35moe-hip-qshare-nographs PROPERTIES ENVIRONMENT "GGML_CUDA_DISABLE_GRAPHS=1")
                # the hashes of all scenarios with qwen35moe.gdn_replay on and off must be the same
                llama_test_cmd(${CMAKE_CURRENT_SOURCE_DIR}/q35moe-hip-memops-ab.sh NAME q35moe-hip-memops LABEL hip-gfx1103-shared
                    ARGS $<TARGET_FILE:q35moe-hip-memops> $<TARGET_FILE_DIR:ggml-hip> "${LLAMA_CTEST_HIP_QWEN35MOE_MODEL}" "${LLAMA_CTEST_HIP_CORPUS}")
                set_tests_properties(q35moe-hip-memops PROPERTIES SKIP_RETURN_CODE 77)
                llama_test(hip-qwen4-integ LABEL hip-gfx1103-shared)
                set_tests_properties(hip-qwen4-integ PROPERTIES SKIP_RETURN_CODE 77)
                # the draft head of the model reads the row list: a file with the MTP head
                if (TARGET test-speculative-shortlist-mtp AND LLAMA_CTEST_HIP_QWEN4_MTP_MODEL)
                    llama_test(test-speculative-shortlist-mtp LABEL hip-gfx1103-shared ARGS -m "${LLAMA_CTEST_HIP_QWEN4_MTP_MODEL}")
                endif()
                foreach(integ_var "LLAMA_INTEG_QWEN4_MODEL=${LLAMA_CTEST_HIP_QWEN4_MODEL}" "LLAMA_INTEG_CLS_MODEL=${LLAMA_CTEST_HIP_CLS_MODEL}"
                        "LLAMA_INTEG_CORPUS=${LLAMA_CTEST_HIP_CORPUS}")
                    if (NOT integ_var MATCHES "=$")
                        set_property(TEST hip-qwen4-integ APPEND PROPERTY ENVIRONMENT "${integ_var}")
                    endif()
                endforeach()
                # the comparator and the state parser of test-qwen4-cob on built records (no model)
                llama_test(test-qwen4-cob NAME qwen4-cob-oracle LABEL hip-gfx1103 ARGS --self-test)
                if (LLAMA_CTEST_HIP_QWEN4_MTP_MODEL AND LLAMA_CTEST_HIP_CORPUS)
                    # the states of the four sequences come from a producer process of this ctest run (one per cache layout); every
                    # entry runs B alone in two fresh processes first (--fresh-pair); the manual runs use the same arguments
                    set(COB_DIR ${CMAKE_CURRENT_BINARY_DIR}/qwen4-cob)
                    # the device set of the attention layers of each role, locked: one gfx1103 device (ROCm0)
                    set(COB_ARGS -m "${LLAMA_CTEST_HIP_QWEN4_MTP_MODEL}" --corpus "${LLAMA_CTEST_HIP_CORPUS}" --expect-attn-devs "ROCm0(gfx1103)")
                    if (LLAMA_CTEST_HIP_QWEN4_SHORTLIST)
                        list(APPEND COB_ARGS --shortlist "${LLAMA_CTEST_HIP_QWEN4_SHORTLIST}" --shortlist-n "${LLAMA_CTEST_HIP_QWEN4_SHORTLIST_N}")
                        foreach(suite grid unequal multi2 multi4)
                            llama_test(test-qwen4-cob NAME qwen4-pieces-${suite} LABEL hip-gfx1103-model
                                ARGS --check-pieces "${LLAMA_CTEST_HIP_QWEN4_MTP_MODEL}" "${LLAMA_CTEST_HIP_QWEN4_SHORTLIST}" "${LLAMA_CTEST_HIP_CORPUS}" 16384 ${suite} --corpus)
                            set_tests_properties(qwen4-pieces-${suite} PROPERTIES TIMEOUT 1200)
                            set_property(TEST qwen4-pieces-${suite} APPEND PROPERTY ENVIRONMENT "GGML_DISPATCH_WITNESS=1" "GGML_KPERF_TRACE=qwen4.gdn_ring,qwen4.down_q6")
                        endforeach()
                    endif()
                    foreach(cob_dir states unified split checked off forced)
                        file(MAKE_DIRECTORY ${COB_DIR}/${cob_dir})
                    endforeach()
                    llama_test(test-qwen4-cob NAME qwen4-cob-states LABEL hip-gfx1103-model ARGS ${COB_ARGS} --write-states ${COB_DIR}/states)
                    set_tests_properties(qwen4-cob-states PROPERTIES FIXTURES_SETUP qwen4-cob-states)
                    # the whole contract in the unified cache: B's rows, target and draft state, proposals and next proposal equal
                    # co-batched, separate and alone
                    llama_test(test-qwen4-cob NAME qwen4-cob LABEL hip-gfx1103-model
                        ARGS ${COB_ARGS} --states ${COB_DIR}/states --fresh-pair --dump-dir ${COB_DIR}/unified)
                    # the same-layout part (co-batched vs separate: target rows and state, draft state and next proposal)
                    llama_test(test-qwen4-cob NAME qwen4-cob-split LABEL hip-gfx1103-model
                        ARGS ${COB_ARGS} --states ${COB_DIR}/states --fresh-pair --dump-dir ${COB_DIR}/split --scope split)
                    # observation arm of qwen4-cob-split: the cells are also checked after every removal (reading a state changes the path)
                    llama_test(test-qwen4-cob NAME qwen4-cob-split-checked LABEL hip-gfx1103-model
                        ARGS ${COB_ARGS} --states ${COB_DIR}/states --fresh-pair --dump-dir ${COB_DIR}/checked --scope split --check-states)
                    # the positive controls of the state check: a lost cell of B (a real removal) and a moved position of B with the same
                    # cell count (in the state bytes read by the check) must each be reported as exactly that fault (rc 0 when it is)
                    llama_test(test-qwen4-cob NAME qwen4-cob-planted LABEL hip-gfx1103-model
                        ARGS ${COB_ARGS} --states ${COB_DIR}/states --scope split --plant-fault count)
                    llama_test(test-qwen4-cob NAME qwen4-cob-planted-pos LABEL hip-gfx1103-model
                        ARGS ${COB_ARGS} --states ${COB_DIR}/states --scope split --plant-fault pos)
                    # without one sequence per ubatch every co-batched vs separate check must differ: the switch off and the forced split
                    # of qwen4exp on gfx1103 turned off by the test override
                    llama_test(test-qwen4-cob NAME qwen4-cob-off LABEL hip-gfx1103-model
                        ARGS ${COB_ARGS} --states ${COB_DIR}/states --fresh-pair --dump-dir ${COB_DIR}/off --no-sched-invariant --expect-diff)
                    set_property(TEST qwen4-cob-off APPEND PROPERTY ENVIRONMENT "LLAMA_TEST_FLAG=1" "LLAMA_TEST_ONE_SEQ_OFF=1")
                    # the switch off: libllama still splits the qwen4exp contexts on gfx1103 per sequence (the same-layout part must hold)
                    llama_test(test-qwen4-cob NAME qwen4-cob-forced LABEL hip-gfx1103-model
                        ARGS ${COB_ARGS} --states ${COB_DIR}/states --fresh-pair --dump-dir ${COB_DIR}/forced --scope split --no-sched-invariant)
                    # one KV stream per sequence under the switch: the creation of the contexts is refused (n_stream > 1)
                    llama_test(test-qwen4-cob NAME qwen4-cob-streams LABEL hip-gfx1103-model
                        ARGS ${COB_ARGS} --no-kv-unified --expect-refusal "n_stream > 1")
                    set_tests_properties(qwen4-cob qwen4-cob-split qwen4-cob-split-checked qwen4-cob-planted qwen4-cob-planted-pos qwen4-cob-off
                        qwen4-cob-forced PROPERTIES FIXTURES_REQUIRED qwen4-cob-states)
                endif()
                # the class-F repeat of the prompt cache loaded into another slot (restore-xslot of test-server-sched, LLAMA_TEST_SCHED_GPU):
                # C must now equal the reference; every server binds its witness and route lines; no file of the model is written
                if (TARGET test-server-sched AND LLAMA_CTEST_HIP_QWEN4_MTP_MODEL)
                    set(SCHED_GPU_ARGS -m "${LLAMA_CTEST_HIP_QWEN4_MTP_MODEL}" -ngl 999 -fa on -ctk q8_0 -ctv q8_0)
                    set(SCHED_GPU_ENV "LLAMA_TEST_FLAG=1" "LLAMA_TEST_SCHED_GPU=1" "LLAMA_ARG_SCHED_INVARIANT=1" "LLAMA_TEST_SCHED_CASES=restore-xslot")
                    llama_test(test-server-sched NAME test-server-sched-gpu-xslot LABEL hip-gfx1103-model ARGS ${SCHED_GPU_ARGS})
                    set_property(TEST test-server-sched-gpu-xslot APPEND PROPERTY ENVIRONMENT ${SCHED_GPU_ENV})
                    # the same with qwen4.qsa_tok off (class U on the device): a recorded calibration, its own label (not a gate count)
                    llama_test(test-server-sched NAME test-server-sched-gpu-xslot-u25off LABEL hip-gfx1103-calib ARGS ${SCHED_GPU_ARGS})
                    set_property(TEST test-server-sched-gpu-xslot-u25off APPEND PROPERTY ENVIRONMENT ${SCHED_GPU_ENV} "GGML_KPERF_OFF=qwen4.qsa_tok")
                    # O2 on the device: the faults of fail-tail and fail-group stop a call of a device context at a ubatch boundary
                    set(SCHED_GPU_O2_ENV "LLAMA_TEST_FLAG=1" "LLAMA_TEST_SCHED_GPU=1" "LLAMA_ARG_SCHED_INVARIANT=1" "LLAMA_TEST_SCHED_CASES=fail-tail,fail-group")
                    llama_test(test-server-sched NAME test-server-sched-gpu-o2 LABEL hip-gfx1103-model ARGS ${SCHED_GPU_ARGS})
                    set_property(TEST test-server-sched-gpu-o2 APPEND PROPERTY ENVIRONMENT ${SCHED_GPU_O2_ENV})
                    llama_test(test-server-sched NAME test-server-sched-gpu-o2-u25off LABEL hip-gfx1103-calib ARGS ${SCHED_GPU_ARGS})
                    set_property(TEST test-server-sched-gpu-o2-u25off APPEND PROPERTY ENVIRONMENT ${SCHED_GPU_O2_ENV} "GGML_KPERF_OFF=qwen4.qsa_tok")
                endif()
                # the fixtures that keep the results of a reference run in files write them to TMPDIR (q35moe-hip-pfplanar about 2.4 GB):
                # a directory of the build, not /tmp (often a tmpfs in RAM)
                set(LLAMA_TEST_HIP_TMPDIR ${CMAKE_CURRENT_BINARY_DIR}/hip-tmp)
                file(MAKE_DIRECTORY ${LLAMA_TEST_HIP_TMPDIR})
                foreach(hip_fixture hip-topk-rows hip-fa-rows q35moe-hip-fa4pipe q35moe-hip-fa4valu q35moe-hip-fa8q8 q35moe-hip-pfkeep
                        q35moe-hip-pfplanar q35moe-hip-pfslice qwen35-hip-fagqa4 qwen35-hip-pfqpre)
                    set_property(TEST ${hip_fixture} APPEND PROPERTY ENVIRONMENT "TMPDIR=${LLAMA_TEST_HIP_TMPDIR}")
                endforeach()
            endif()
        endif()
        llama_test(test-hip-kernel-scratch LABEL behavior ARGS $<TARGET_FILE:ggml-hip>)
    endif()
endif()
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
llama_build_and_test(test-preset-profile.cpp  LABEL behavior)
llama_build_and_test(test-quantize-target.cpp  LABEL "main behavior backend"  LINK llama)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

llama_build(test-backend-ops.cpp LINK ggml Threads::Threads)

llama_build_and_test(test-backend-tensor.cpp LINK ggml)
llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)
# ggml_lightning_indexer: a masked key scores -inf whatever its product; the CPU here, the GPU (ROCm0, required) under the label hip-gfx1103
llama_build_and_test(test-lightning-indexer-mask.cpp  LABEL "main backend"  LINK ggml)
set_property(TEST test-lightning-indexer-mask APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
# the fault counters of a qwen4exp decode call (src/llama-score-checks.h) with fake getters
llama_build_and_test(test-llama-score-checks.cpp LABEL behavior LINK ggml-base)
# the sum of the score-check counters of the CUDA / HIP backend (a host header), on the CPU
llama_build_and_test(test-score-check-sum.cpp LABEL behavior LINK ggml-base)
target_include_directories(test-score-check-sum PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
# the concurrent regions of the CUDA / HIP backend against the graphs an eval callback submits (a host header), on the CPU
llama_build_and_test(test-cuda-region-filter.cpp LABEL behavior LINK ggml)
target_include_directories(test-cuda-region-filter PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
set_property(TEST test-cuda-region-filter APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
# the CUDA graph choices of the CUDA / HIP backend (a host header): direct run, capture or replay per key, and no executable update on HIP
# while hip.graph_reinst is on; on the CPU
llama_build_and_test(test-cuda-graph-exec.cpp LABEL behavior LINK ggml-base)
target_include_directories(test-cuda-graph-exec PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(test-qwen35-xs-plan.cpp LABEL behavior LINK ggml-base)
target_include_directories(test-qwen35-xs-plan PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
llama_build_and_test(test-qwen4-q8-layout.cpp LABEL behavior LINK ggml-base)
target_include_directories(test-qwen4-q8-layout PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src)
# the score checks of the lightning indexer op, on the CPU backend
llama_build_and_test(test-lightning-indexer-checks.cpp LABEL behavior LINK ggml)
# the locked counts of its device arms against a host model of the scores (no backend computes; the device arms run on gfx1103 only)
llama_test(test-lightning-indexer-checks NAME test-lightning-indexer-checks-selfcheck LABEL behavior ARGS --arm selfcheck)
set_property(TEST test-lightning-indexer-checks test-lightning-indexer-checks-selfcheck APPEND PROPERTY ENVIRONMENT "GGML_DISABLE_CUDA=1")
# its qwen4.qsa_* arms (e2, e3, e5, e4) build the ops, which the library has only in a gfx1103 HIP build (ggml/src/ggml-hip/CMakeLists.txt)
if (TARGET ggml-hip)
    get_target_property(LLAMA_TEST_LIC_GFX1103_FAST ggml-hip GGML_HIP_GFX1103_FAST)
    if (LLAMA_TEST_LIC_GFX1103_FAST)
        target_compile_definitions(test-lightning-indexer-checks PRIVATE GGML_HIP_GFX1103_FAST)
    endif()
endif()

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)

    # Needs non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

# qwen4-dvd: the shape-matched verify check of Qwen4 with its MTP head; qwen4-gate-lines.h: the witness and route lines it binds.
# The host parts run in every build. The model arms only with LLAMA_CTEST_HIP_GFX1103 and LLAMA_CTEST_HIP_QWEN4_MTP_MODEL on a HIP build:
# without the model they are not registered, a registered arm without the model or the GPU fails (it never skips).
llama_build_and_test(test-qwen4-gate-lines.cpp LABEL behavior)
llama_build(qwen4-dvd.cpp)
llama_test(qwen4-dvd NAME qwen4-dvd-self LABEL behavior ARGS --self-test)
if (TARGET ggml-hip AND LLAMA_CTEST_HIP_GFX1103 AND LLAMA_CTEST_HIP_QWEN4_MTP_MODEL)
    set(QWEN4_DVD_ARGS -m "${LLAMA_CTEST_HIP_QWEN4_MTP_MODEL}" -ngl 999 -fa on -ctk q8_0 -ctv q8_0)
    # class F: every taken row, state and next draft equal with the rolled back drafts replaced
    llama_test(qwen4-dvd LABEL hip-gfx1103-model ARGS --arm on ${QWEN4_DVD_ARGS})
    set_property(TEST qwen4-dvd APPEND PROPERTY ENVIRONMENT "LLAMA_TEST_FLAG=1")
    # the fail-before: qwen4.qsa_tok off (class U) differs as the record of the driver says
    llama_test(qwen4-dvd NAME qwen4-dvd-off LABEL hip-gfx1103-model ARGS --arm off ${QWEN4_DVD_ARGS})
    set_property(TEST qwen4-dvd-off APPEND PROPERTY ENVIRONMENT "LLAMA_TEST_FLAG=1" "GGML_KPERF_OFF=qwen4.qsa_tok")
endif()

# qwen4-iso: the isolation driver of Qwen4 with its MTP head (the pinned driver qwen4-iso8 with its case lines), on the real per-token
# attention and the real one-owner split, the gate lines bound per role (qwen4-gate-lines.h). Built in every build; the arms only with
# LLAMA_CTEST_HIP_GFX1103, the model, the corpus and the MTP shortlist on a HIP build (unset: not registered, never a skip).
llama_build(qwen4-iso.cpp)
# the verdict of a fail-before arm (exit 1 with the locked differences, controls equal, gate and input bound); its host cases everywhere
if (NOT WIN32)
    llama_build_and_test(qwen4-iso-judge.cpp LABEL behavior ARGS --self-test)
endif()
if (TARGET ggml-hip AND LLAMA_CTEST_HIP_GFX1103 AND LLAMA_CTEST_HIP_QWEN4_MTP_MODEL AND LLAMA_CTEST_HIP_CORPUS AND LLAMA_CTEST_HIP_QWEN4_SHORTLIST)
    set(QWEN4_ISO_ARGS -m "${LLAMA_CTEST_HIP_QWEN4_MTP_MODEL}" --corpus "${LLAMA_CTEST_HIP_CORPUS}" --shortlist "${LLAMA_CTEST_HIP_QWEN4_SHORTLIST}")
    set(QWEN4_ISO_OLD  --groups cut,frag,deep,ckpt,cob)
    set(QWEN4_ISO_SPEC --batched --groups spec,a5)
    set(QWEN4_ISO_PMIN --batched --groups pmin --pmin 0.6)
    # class F with the one-owner split: every counted check equal, the gate lines of the on arm
    llama_test(qwen4-iso NAME qwen4-iso-old  LABEL hip-gfx1103-model ARGS ${QWEN4_ISO_ARGS} --arm on ${QWEN4_ISO_OLD})
    llama_test(qwen4-iso NAME qwen4-iso-spec LABEL hip-gfx1103-model ARGS ${QWEN4_ISO_ARGS} --arm on ${QWEN4_ISO_SPEC})
    llama_test(qwen4-iso NAME qwen4-iso-pmin LABEL hip-gfx1103-model ARGS ${QWEN4_ISO_ARGS} --arm on ${QWEN4_ISO_PMIN})
    # the calibrations of the fail-before arms: recorded, not gate counts (their verdict with the locked differences comes after them)
    llama_test(qwen4-iso NAME qwen4-iso-old-u25off-cal  LABEL hip-gfx1103-calib ARGS ${QWEN4_ISO_ARGS} --arm u25-off ${QWEN4_ISO_OLD})
    llama_test(qwen4-iso NAME qwen4-iso-spec-split-cal  LABEL hip-gfx1103-calib ARGS ${QWEN4_ISO_ARGS} --arm split-off ${QWEN4_ISO_SPEC})
    llama_test(qwen4-iso NAME qwen4-iso-pmin-split-cal  LABEL hip-gfx1103-calib ARGS ${QWEN4_ISO_ARGS} --arm split-off ${QWEN4_ISO_PMIN})
    foreach(t qwen4-iso-old qwen4-iso-spec qwen4-iso-pmin qwen4-iso-old-u25off-cal qwen4-iso-spec-split-cal qwen4-iso-pmin-split-cal)
        set_tests_properties(${t} PROPERTIES TIMEOUT 1200)
        set_property(TEST ${t} APPEND PROPERTY ENVIRONMENT "LLAMA_TEST_FLAG=1")
    endforeach()
    set_property(TEST qwen4-iso-old-u25off-cal APPEND PROPERTY ENVIRONMENT "GGML_KPERF_OFF=qwen4.qsa_tok")
    set_property(TEST qwen4-iso-spec-split-cal qwen4-iso-pmin-split-cal APPEND PROPERTY ENVIRONMENT "LLAMA_TEST_ONE_SEQ_OFF=1")
endif()
