export module Model;

import Dense;
import LossFunction;
import linalg;
import MyRandom;
import std;

export struct Model {
    struct Derivatives {
        std::vector<std::vector<std::vector<double>>> dJ_dw;
        std::vector<std::vector<double>> dJ_db;
    };

    using Parameters = std::vector<double>;

    std::vector<Dense*> layers;
    LossFunction *lossFunction = nullptr;
    double regularisation = 0;

    Model(int inputSize, const std::vector<Dense*> &layers);

    void setLossFunction(LossFunction *lossFunction);

    void setRegularisation(double regularisation);

    void randomise(MyRandom &rng);

    void read(std::ifstream &file);

    void write(std::ofstream &file) const;

    [[nodiscard]] std::vector<double> predict(const std::vector<double> &x) const;

    template <class T>
    std::vector<T> predict(const std::vector<T> &x) const {
        std::vector<T> ret;
        for (const auto &xi: x) {
            ret.push_back(predict(xi));
        }
        return ret;
    }

    template <class T>
    [[nodiscard]] double loss(const std::vector<std::vector<T>> &x, const std::vector<std::vector<T>> &y) const {
        double loss = (*lossFunction)(y, predict(x));
        double L2 = 0;
        for (const auto &layer : layers) {
            for (const auto &row: layer->w) {
                L2 += dot(row, row);
            }
            L2 += dot(layer->b, layer->b);
        }
        return loss + L2 * regularisation / x.size() / 2;
    }

    [[nodiscard]] int nParameters() const;

    void computeDerivatives(const std::vector<double> &x, const std::vector<double> &y, Derivatives &accumulator) const;

    Parameters computeDerivatives(int m, const std::vector<std::vector<double>> &x, const std::vector<std::vector<double>> &y, const std::vector<bool> &doSample) const;

    void operator+=(const Parameters &parameters);
};
