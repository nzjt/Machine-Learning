export module MeanSquaredError;

import LossFunction;
import linalg;
import std;

export struct MeanSquaredError : LossFunction {
    [[nodiscard]] double operator()(const std::vector<double> &y, const std::vector<double> &yhat) const override {
        int m = y.size();
        auto diff = yhat - y;
        return dot(diff, diff) / 2 / m;
    }

    [[nodiscard]] std::vector<double> gradient(const std::vector<double> &y, const std::vector<double> &yhat) const override {
        int m = y.size();
        return (yhat - y) / m;
    }
};
