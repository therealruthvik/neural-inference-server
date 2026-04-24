load("@rules_python//python:defs.bzl", "py_binary")

py_binary(
    name = "bench",
    srcs = ["bench.py"],
    main = "bench.py",
    deps = ["//client:sdk"],
    visibility = ["//visibility:public"],
)
