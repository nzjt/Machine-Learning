export module Linear;

import ActivationFunction;
import MyRandom;
import std;

export struct Linear : ActivationFunction {
    using ActivationFunction::operator();

    [[nodiscard]] std::vector<double> operator()(const std::vector<double> &z) const override {
        return z;
    }

    using ActivationFunction::gradient;

    [[nodiscard]] std::vector<double> gradient(const std::vector<double> &dJ_da, const std::vector<double> &z, const std::vector<double> &a) const override {
        return dJ_da;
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
