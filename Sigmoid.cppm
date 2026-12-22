export module Sigmoid;

import ActivationFunction;
import linalg;
import MyRandom;
import std;

export struct Sigmoid : ActivationFunction {
    using ActivationFunction::operator();

    using ActivationFunction::gradient;

    std::vector<double> operator()(const std::vector<double> &z) const override {
        std::vector<double> ret;
        for (auto &zi: z) {
            ret.push_back(1 / (1 + std::exp(-zi)));
        }
        return ret;
    }

    [[nodiscard]] std::vector<double> gradient(const std::vector<double> &dJ_da, const std::vector<double> &z, const std::vector<double> &a) const override {
        return dJ_da * a * (1. - a);
    }

    void initialise(std::vector<std::vector<double> > &w, std::vector<double> &b, MyRandom &rng) const override {
        double stddev = std::sqrt(2. / (w[0].size() + w.size()));
        for (auto &row: w) {
            for (auto &wi: row) {
                wi = rng.normal(0, stddev);
            }
        }
    }
};
