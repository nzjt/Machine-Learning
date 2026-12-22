export module Layer;

import std;

export struct Layer {
    int n, m;

    Layer(int n) : Layer(n, 1) {}

    Layer(int n, int m) : n(n), m(m) {}

    virtual void resize(int) {}

    [[nodiscard]] virtual int nParameters() const = 0;

    [[nodiscard]] virtual std::vector<double> predict(const std::vector<double> &activation) const = 0;

    template <class T>
    [[nodiscard]] std::vector<T> predict(const std::vector<T> &activations) const {
        std::vector<T> ret;
        for (const auto &t: activations) {
            ret.push_back(predict(t));
        }
        return ret;
    }

    [[nodiscard]] virtual std::vector<double> derivative(std::vector<double> &dJ_da, const std::vector<double> &z, const std::vector<double> &a) const = 0;

    virtual ~Layer() = default;
};
