module;

#include <cassert>

module Dense;

Dense::Dense(int n, ActivationFunction *activationFunction) : Layer(n), b(n), activationFunction(activationFunction) {}

void Dense::randomise(MyRandom &rng) {
    activationFunction->initialise(w, b, rng);
}

void Dense::read(std::ifstream &file) {
    std::uint32_t n, m;
    file.read(reinterpret_cast<char*>(&n), sizeof n);
    assert(n == this->n);
    file.read(reinterpret_cast<char*>(&m), sizeof m);
    assert(m == this->m);
    for (auto &row: w) {
        file.read(reinterpret_cast<char*>(row.data()), sizeof row[0] * m);
    }
    file.read(reinterpret_cast<char*>(b.data()), sizeof b[0] * n);
}

void Dense::write(std::ofstream &file) const {
    file.write(reinterpret_cast<const char*>(&n), sizeof n);
    file.write(reinterpret_cast<const char*>(&m), sizeof m);
    for (auto &row: w) {
        file.write(reinterpret_cast<const char*>(row.data()), sizeof row[0] * m);
    }
    file.write(reinterpret_cast<const char*>(b.data()), sizeof b[0] * n);
}

void Dense::resize(int m) {
    this->m = m;
    w.assign(n, std::vector<double>(m));
}

int Dense::nParameters() const {
    return n * (m + 1);
}

[[nodiscard]] std::vector<double> Dense::computeZ(const std::vector<double> &activations) const {
    std::vector<double> z = b;
    for (int i = 0; i < n; ++i) {
        double s = 0;
        auto wi = w[i].data();
#pragma omp simd reduction(+:s)
        for (int j = 0; j < m; ++j) {
            s += wi[j] * activations[j];
        }
        z[i] += s;
    }
    return z;
}

[[nodiscard]] std::vector<double> Dense::predict(const std::vector<double> &activations) const {
    return (*activationFunction)(computeZ(activations));
}

[[nodiscard]] std::vector<double> Dense::derivative(std::vector<double> &dJ_da, const std::vector<double> &z, const std::vector<double> &a) const {
    std::vector<double> dJ_dz = activationFunction->gradient(dJ_da, z, a);
    dJ_da.assign(m, 0);
    for (int k = 0; k < n; ++k) {
        double dJ_dz_k = dJ_dz[k];
        auto wk = w[k].data();
#pragma omp simd
        for (int j = 0; j < m; ++j) {
            dJ_da[j] += dJ_dz_k * wk[j];
        }
    }
    return dJ_dz;
}
