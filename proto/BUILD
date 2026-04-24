# inference.proto is the canonical API contract — read it as documentation.
#
# proto_library is intentionally omitted: Bazel's bundled zlib has a macro
# conflict with macOS SDK headers (fdopen redefinition) that breaks protoc
# compilation on Apple Clang. Add proto_library + grpc deps once targeting
# Linux CI or when the upstream zlib issue is resolved.
exports_files(["inference.proto"], visibility = ["//visibility:public"])
