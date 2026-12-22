export module Softmax;

import ActivationFunction;
import linalg;
import MyRandom;
import std;

export struct Softmax : ActivationFunction {
    using ActivationFunction::operator();

    [[nodiscard]] std::vector<double> operator()(const std::vector<double> &z) const override {
        double mx = *std::max_element(z.begin(), z.end());
        std::vector<double> e = exp(z - mx);
        return e / sum(e);
    }

    using ActivationFunction::gradient;

    [[nodiscard]] std::vector<double> gradient(const std::vector<double> &dJ_da, const std::vector<double> &z, const std::vector<double> &a) const override {
        int n = dJ_da.size();
        std::vector<double> ret(n);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                ret[i] += dJ_da[j] * a[j] * ((i == j) - a[i]);
            }
        }
        return ret;
    }

    void initialise(std::vector<std::vector<double>> &w, std::vector<double> &b, MyRandom &rng) const override {
        double stddev = std::sqrt(2. / (w[0].size() + w.size()));
        for (auto &row: w) {
            for (auto &wi: row) {
                wi = rng.normal(0, stddev);
            }
        }
    }
};
