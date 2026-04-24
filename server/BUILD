load("@rules_python//python:defs.bzl", "py_binary")

py_binary(
    name = "server",
    srcs = ["server.py"],
    main = "server.py",
    deps = ["//engine:runner"],
    visibility = ["//visibility:public"],
)
