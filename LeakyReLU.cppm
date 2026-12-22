export module LeakyReLU;

import ActivationFunction;
import MyRandom;
import std;

export struct LeakyReLU : ActivationFunction {
    using ActivationFunction::operator();

    [[nodiscard]] std::vector<double> operator()(const std::vector<double> &z) const override {
        std::vector<double> ret;
        for (auto &zi: z) {
            ret.push_back(zi >= 0 ? zi : zi * 0.01);
        }
        return ret;
    }

    using ActivationFunction::gradient;

    [[nodiscard]] std::vector<double> gradient(const std::vector<double> &dJ_da, const std::vector<double> &z, const std::vector<double> &a) const override {
        int n = dJ_da.size();
        std::vector<double> ret(n);
        for (int i = 0; i < n; ++i) {
            ret[i] = z[i] >= 0 ? dJ_da[i] : dJ_da[i] * 0.01;
        }
        return ret;
    }

    void initialise(std::vector<std::vector<double>> &w, std::vector<double> &b, MyRandom &rng) const override {
        int m = w[0].size();
        double stddev = std::sqrt(2. / m);
        for (auto &row: w) {
            for (auto &wi: row) {
                wi = rng.normal(0, stddev);
            }
        }
        b.assign(b.size(), 0.01);
    }
};
