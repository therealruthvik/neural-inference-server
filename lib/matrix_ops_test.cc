#include "lib/matrix_ops.h"

#include <cmath>
#include <stdexcept>

#include "gtest/gtest.h"

namespace inference {

// ── matmul ────────────────────────────────────────────────────────────────────

TEST(MatmulTest, Square2x2) {
  Matrix A(2, 2);
  A.at(0,0) = 1; A.at(0,1) = 2;
  A.at(1,0) = 3; A.at(1,1) = 4;

  Matrix B(2, 2);
  B.at(0,0) = 5; B.at(0,1) = 6;
  B.at(1,0) = 7; B.at(1,1) = 8;

  Matrix C = matmul(A, B);
  EXPECT_FLOAT_EQ(C.at(0,0), 19.0f);
  EXPECT_FLOAT_EQ(C.at(0,1), 22.0f);
  EXPECT_FLOAT_EQ(C.at(1,0), 43.0f);
  EXPECT_FLOAT_EQ(C.at(1,1), 50.0f);
}

TEST(MatmulTest, Rectangular2x3_3x1) {
  Matrix A(2, 3);
  A.at(0,0) = 1; A.at(0,1) = 2; A.at(0,2) = 3;
  A.at(1,0) = 4; A.at(1,1) = 5; A.at(1,2) = 6;

  Matrix B(3, 1);
  B.at(0,0) =  1;
  B.at(1,0) =  0;
  B.at(2,0) = -1;

  Matrix C = matmul(A, B);
  EXPECT_FLOAT_EQ(C.at(0,0), -2.0f);  // 1 + 0 - 3
  EXPECT_FLOAT_EQ(C.at(1,0), -2.0f);  // 4 + 0 - 6
}

TEST(MatmulTest, IdentityMatrix) {
  Matrix A(3, 3);
  Matrix I(3, 3);
  for (size_t i = 0; i < 3; ++i) {
    for (size_t j = 0; j < 3; ++j) A.at(i,j) = static_cast<float>(i * 3 + j);
    I.at(i, i) = 1.0f;
  }
  Matrix C = matmul(A, I);
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 3; ++j)
      EXPECT_FLOAT_EQ(C.at(i,j), A.at(i,j));
}

TEST(MatmulTest, ShapeMismatchThrows) {
  Matrix A(2, 3), B(2, 2);
  EXPECT_THROW(matmul(A, B), std::invalid_argument);
}

// ── relu ──────────────────────────────────────────────────────────────────────

TEST(ReluTest, ClampsNegativeAndZero) {
  Matrix m(1, 5);
  m.at(0,0) = -3.0f;
  m.at(0,1) = -0.001f;
  m.at(0,2) =  0.0f;
  m.at(0,3) =  1.5f;
  m.at(0,4) =  100.0f;

  relu(m);

  EXPECT_FLOAT_EQ(m.at(0,0), 0.0f);
  EXPECT_FLOAT_EQ(m.at(0,1), 0.0f);
  EXPECT_FLOAT_EQ(m.at(0,2), 0.0f);
  EXPECT_FLOAT_EQ(m.at(0,3), 1.5f);
  EXPECT_FLOAT_EQ(m.at(0,4), 100.0f);
}

// ── softmax ───────────────────────────────────────────────────────────────────

TEST(SoftmaxTest, SumsToOne) {
  Matrix m(1, 4);
  m.at(0,0) = 1.0f; m.at(0,1) = 2.0f;
  m.at(0,2) = 3.0f; m.at(0,3) = 4.0f;

  softmax(m);

  float sum = 0.0f;
  for (size_t c = 0; c < m.cols(); ++c) sum += m.at(0, c);
  EXPECT_NEAR(sum, 1.0f, 1e-6f);
}

TEST(SoftmaxTest, MonotonicallyOrdered) {
  Matrix m(1, 4);
  m.at(0,0) = 1.0f; m.at(0,1) = 2.0f;
  m.at(0,2) = 3.0f; m.at(0,3) = 4.0f;
  softmax(m);
  EXPECT_GT(m.at(0,3), m.at(0,2));
  EXPECT_GT(m.at(0,2), m.at(0,1));
  EXPECT_GT(m.at(0,1), m.at(0,0));
}

TEST(SoftmaxTest, NumericallyStableWithLargeInputs) {
  Matrix m(1, 3);
  m.at(0,0) = 1000.0f; m.at(0,1) = 1001.0f; m.at(0,2) = 1002.0f;
  EXPECT_NO_THROW(softmax(m));

  float sum = 0.0f;
  for (size_t c = 0; c < m.cols(); ++c) sum += m.at(0, c);
  EXPECT_NEAR(sum, 1.0f, 1e-6f);
}

TEST(SoftmaxTest, MultiBatchRowsIndependent) {
  Matrix m(3, 4, 1.0f);  // three identical rows
  softmax(m);
  // All rows should produce the same distribution
  for (size_t r = 1; r < 3; ++r)
    for (size_t c = 0; c < 4; ++c)
      EXPECT_FLOAT_EQ(m.at(r, c), m.at(0, c));
}

// ── add ───────────────────────────────────────────────────────────────────────

TEST(AddTest, ElementWise) {
  Matrix A(2, 2);
  A.at(0,0) = 1; A.at(0,1) = 2;
  A.at(1,0) = 3; A.at(1,1) = 4;

  Matrix B(2, 2);
  B.at(0,0) = 10; B.at(0,1) = 20;
  B.at(1,0) = 30; B.at(1,1) = 40;

  add(A, B);
  EXPECT_FLOAT_EQ(A.at(0,0), 11.0f);
  EXPECT_FLOAT_EQ(A.at(0,1), 22.0f);
  EXPECT_FLOAT_EQ(A.at(1,0), 33.0f);
  EXPECT_FLOAT_EQ(A.at(1,1), 44.0f);
}

TEST(AddTest, ShapeMismatchThrows) {
  Matrix A(2, 3), B(3, 2);
  EXPECT_THROW(add(A, B), std::invalid_argument);
}

}  // namespace inference
