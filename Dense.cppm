export module Dense;

import ActivationFunction;
import Layer;
import MyRandom;
import std;

export struct Dense : Layer {
    std::vector<std::vector<double>> w;
    std::vector<double> b;
    ActivationFunction *activationFunction;

    Dense(int n, ActivationFunction *activationFunction);

    void randomise(MyRandom &rng);

    void read(std::ifstream &file);

    void write(std::ofstream &file) const;

    void resize(int m) override;

    [[nodiscard]] int nParameters() const override;

    [[nodiscard]] std::vector<double> computeZ(const std::vector<double> &activations) const;

    [[nodiscard]] std::vector<double> predict(const std::vector<double> &activations) const override;

    [[nodiscard]] std::vector<double> derivative(std::vector<double> &dJ_da, const std::vector<double> &z, const std::vector<double> &a) const override;
};
