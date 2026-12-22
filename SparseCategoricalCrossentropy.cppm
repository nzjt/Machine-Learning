export module SparseCategoricalCrossEntropy;

import LossFunction;
import Softmax;
import std;

export template <bool fromLogits = false>
struct SparseCategoricalCrossEntropy : LossFunction {
    [[nodiscard]] double operator()(const std::vector<double> &y, const std::vector<double> &yhat) const override {
        if constexpr (fromLogits) {
            return -std::log(Softmax()(yhat)[(int) y[0]]);
        } else {
            return -std::log(yhat[(int) y[0]]);
        }
    }

    [[nodiscard]] std::vector<double> gradient(const std::vector<double> &y, const std::vector<double> &yhat) const override {
        int m = yhat.size();
        std::vector<double> ret;
        int i = y[0];
        if constexpr (fromLogits) {
            ret = Softmax()(yhat);
            --ret[i];
        } else {
            ret.resize(m);
            ret[i] = -1 / yhat[i];
        }
        return ret;
    }
};
