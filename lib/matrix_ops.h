#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace inference {

// Row-major dense matrix. Layout mirrors what CUDA kernels expect so a future
// GPU port only needs to swap the storage pointer, not the index math.
class Matrix {
 public:
  Matrix(size_t rows, size_t cols, float fill = 0.0f);

  float&       at(size_t r, size_t c);
  float        at(size_t r, size_t c) const;

  size_t rows() const { return rows_; }
  size_t cols() const { return cols_; }

  std::vector<float>&       data()       { return data_; }
  const std::vector<float>& data() const { return data_; }

 private:
  std::vector<float> data_;
  size_t rows_, cols_;
};

// GEMM: returns C = A * B  (naive O(n³); swap for cuBLAS on GPU path)
Matrix matmul(const Matrix& A, const Matrix& B);

// In-place ReLU: x = max(0, x)
void relu(Matrix& m);

// In-place per-row softmax with numerical stability (subtract row max before exp)
void softmax(Matrix& m);

// In-place element-wise add: A += B  (shapes must match)
void add(Matrix& A, const Matrix& B);

}  // namespace inference
