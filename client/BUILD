load("@rules_python//python:defs.bzl", "py_binary", "py_library")

py_library(
    name = "sdk",
    srcs = ["client.py"],
    visibility = ["//visibility:public"],
)

py_binary(
    name = "demo",
    srcs = ["demo.py"],
    main = "demo.py",
    deps = [":sdk"],
    visibility = ["//visibility:public"],
)
