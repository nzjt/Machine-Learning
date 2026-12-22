export module LossFunction;

import linalg;
import std;

export struct LossFunction {
    [[nodiscard]] virtual double operator()(const std::vector<double> &y, const std::vector<double> &yhat) const = 0;

    template <class T>
    double operator()(const std::vector<T> &y, const std::vector<T> &yhat) const {
        int m = y.size();
        double loss = 0;
        for (int i = 0; i < m; ++i) {
            loss += (*this)(y[i], yhat[i]);
        }
        return loss / m;
    }

    [[nodiscard]] virtual std::vector<double> gradient(const std::vector<double> &y, const std::vector<double> &yhat) const = 0;

    template <class T>
    std::vector<double> gradient(const std::vector<T> &y, const std::vector<T> &yhat) const {
        int m = yhat.size();
        std::vector<double> ret = gradient(y[0], yhat[0]);
        for (int i = 1; i < m; ++i) {
            ret += gradient(y[i], yhat[i]);
        }
        return ret / m;
    }

    virtual ~LossFunction() = default;
};
