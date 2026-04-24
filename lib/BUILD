cc_library(
    name = "matrix_ops",
    hdrs = ["matrix_ops.h"],
    srcs = ["matrix_ops.cc"],
    visibility = ["//visibility:public"],
)

cc_test(
    name = "matrix_ops_test",
    srcs = ["matrix_ops_test.cc"],
    deps = [
        ":matrix_ops",
        "@googletest//:gtest_main",
    ],
)
