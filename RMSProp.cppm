export module RMSProp;

import linalg;
import Model;
import Optimiser;
import std;

export struct RMSProp : Optimiser {
    double learningRate, rho, epsilon;
    Model::Parameters v;

    RMSProp(double learningRate, double rho = 0.9, double epsilon = 1e-8) : learningRate(learningRate), rho(rho), epsilon(epsilon) {}

    void step(Model &model, const std::function<Model::Parameters(const Model&)> &computeDerivatives) override {
        auto gradient = computeDerivatives(model);
        if (v.empty()) {
            v = gradient * gradient;
        } else {
            v *= rho;
            v += gradient * gradient * (1 - rho);
        }
        model += gradient * -learningRate / (sqrt(v) + epsilon);
    }
};
