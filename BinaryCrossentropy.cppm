export module BinaryCrossentropy;

import linalg;
import LossFunction;
import Sigmoid;
import std;

export template <bool fromLogits = false>
struct BinaryCrossentropy : LossFunction {
    [[nodiscard]] double operator()(const std::vector<double> &y, const std::vector<double> &yhat) const override {
        int m = y.size();
        double loss = 0;
        if constexpr (fromLogits) {
            for (int i = 0; i < m; ++i) {
                loss += std::max(yhat[i], 0.) - y[i] * yhat[i] + std::log1p(std::exp(-std::abs(yhat[i])));
            }
            return loss / m;
        } else {
            for (int i = 0; i < m; ++i) {
                loss += y[i] * std::log(yhat[i]) + (1 - y[i]) * std::log(1 - yhat[i]);
            }
            return loss / -m;
        }
    }

    [[nodiscard]] std::vector<double> gradient(const std::vector<double> &y, const std::vector<double> &yhat) const override {
        int m = y.size();
        std::vector<double> ret(m);
        if constexpr (fromLogits) {
            return (Sigmoid()(yhat) - y) / m;
        } else {
            for (int i = 0; i < m; ++i) {
                ret[i] = -y[i] / yhat[i] + (1 - y[i]) / (1 - yhat[i]);
            }
        }
        return ret / m;
    }
};
