// Records tests/data/ik/eigen_jacobi_svd.txt: g++ -O2 -march=x86-64-v2 -std=c++17 -I/usr/include/eigen3 eigen_jacobi_svd.cpp
// (Eigen 5.0.1, as Arch builds Blender 5.2.3), then: paste -d"|" inputs <(./a.out < inputs).
// Ground truth: Eigen's JacobiSVD as Blender's IK_QJacobian::Invert calls it on its m x n Jacobian J
// (J itself when m >= n, else Jᵀ with U and V exchanged), thin U and V, the default ColPivHouseholderQR.
// Input lines: "m n h..." (J row-major, f64 bits as hex). Output: "u... | w... | v..." (Blender's m_svd_u
// (m x k), m_svd_w (k), m_svd_v (n x k), row-major hex).
#include <Eigen/Dense>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
using namespace Eigen;
static double h2d(const std::string& s) { uint64_t u = std::stoull(s, nullptr, 16); double d; memcpy(&d, &u, 8); return d; }
static void pr(double d) { uint64_t u; memcpy(&u, &d, 8); printf(" %016llx", (unsigned long long)u); }
static void prm(const MatrixXd& m) { for (int i = 0; i < m.rows(); i++) for (int j = 0; j < m.cols(); j++) pr(m(i, j)); }
int main() {
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream is(line);
    int m, n; is >> m >> n;
    MatrixXd J(m, n);
    for (int i = 0; i < m; i++) for (int j = 0; j < n; j++) { std::string h; is >> h; J(i, j) = h2d(h); }
    MatrixXd u, v; VectorXd w;
    if (m < n) {
      JacobiSVD<MatrixXd> svd(J.transpose(), ComputeThinU | ComputeThinV);
      u = svd.matrixV(); w = svd.singularValues(); v = svd.matrixU();
    } else {
      JacobiSVD<MatrixXd> svd(J, ComputeThinU | ComputeThinV);
      u = svd.matrixU(); w = svd.singularValues(); v = svd.matrixV();
    }
    prm(u); printf(" |"); for (int i = 0; i < w.size(); i++) pr(w(i)); printf(" |"); prm(v); printf("\n");
  }
}
