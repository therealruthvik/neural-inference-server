load("@rules_python//python:defs.bzl", "py_library", "py_test")

py_library(
    name = "model",
    srcs = ["model.py"],
    visibility = ["//visibility:public"],
)

py_library(
    name = "runner",
    srcs = ["runner.py"],
    deps = [":model"],
    visibility = ["//visibility:public"],
)

py_test(
    name = "runner_test",
    srcs = ["runner_test.py"],
    deps = [":runner"],
)
