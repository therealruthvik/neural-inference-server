#include "lib/matrix_ops.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace inference {

Matrix::Matrix(size_t rows, size_t cols, float fill)
    : data_(rows * cols, fill), rows_(rows), cols_(cols) {}

float& Matrix::at(size_t r, size_t c) {
  return data_[r * cols_ + c];
}

float Matrix::at(size_t r, size_t c) const {
  return data_[r * cols_ + c];
}

Matrix matmul(const Matrix& A, const Matrix& B) {
  if (A.cols() != B.rows()) {
    throw std::invalid_argument(
        "matmul: incompatible shapes (" + std::to_string(A.rows()) + "x" +
        std::to_string(A.cols()) + ") * (" + std::to_string(B.rows()) + "x" +
        std::to_string(B.cols()) + ")");
  }
  Matrix C(A.rows(), B.cols(), 0.0f);
  // i-k-j loop order improves cache locality on the inner B access pattern
  for (size_t i = 0; i < A.rows(); ++i) {
    for (size_t k = 0; k < A.cols(); ++k) {
      const float a_ik = A.at(i, k);
      for (size_t j = 0; j < B.cols(); ++j) {
        C.at(i, j) += a_ik * B.at(k, j);
      }
    }
  }
  return C;
}

void relu(Matrix& m) {
  for (float& v : m.data()) {
    v = std::max(0.0f, v);
  }
}

void softmax(Matrix& m) {
  for (size_t r = 0; r < m.rows(); ++r) {
    // Subtract row max before exp to prevent overflow (numerically stable)
    float max_v = m.at(r, 0);
    for (size_t c = 1; c < m.cols(); ++c) {
      max_v = std::max(max_v, m.at(r, c));
    }
    float sum = 0.0f;
    for (size_t c = 0; c < m.cols(); ++c) {
      m.at(r, c) = std::exp(m.at(r, c) - max_v);
      sum += m.at(r, c);
    }
    for (size_t c = 0; c < m.cols(); ++c) {
      m.at(r, c) /= sum;
    }
  }
}

void add(Matrix& A, const Matrix& B) {
  if (A.rows() != B.rows() || A.cols() != B.cols()) {
    throw std::invalid_argument("add: shape mismatch");
  }
  for (size_t i = 0; i < A.data().size(); ++i) {
    A.data()[i] += B.data()[i];
  }
}

}  // namespace inference
