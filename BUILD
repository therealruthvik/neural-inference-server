# Root BUILD — convenience aliases so common targets have short labels.
#
#   bazel run //:server          start inference server (port 8080)
#   bazel run //:demo            run demo client
#   bazel run //:bench           run latency benchmark
#   bazel test //...             run all tests (Python + C++)

alias(name = "server", actual = "//server:server")
alias(name = "demo",   actual = "//client:demo")
alias(name = "bench",  actual = "//benchmarks:bench")
