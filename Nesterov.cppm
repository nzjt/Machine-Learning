export module Nesterov;

import linalg;
import Model;
import Optimiser;
import std;

export struct Nesterov : Optimiser {
    double learningRate, mu;
    Model::Parameters v;

    Nesterov(double learningRate, double mu = 0.9) : learningRate(learningRate), mu(mu) {}

    void step(Model &model, const std::function<Model::Parameters(const Model&)> &computeDerivatives) override {
        if (v.empty()) {
            v = computeDerivatives(model) * -learningRate;
        } else {
            v *= mu;
            model += v;
            auto temp = -v;
            v += computeDerivatives(model) * -learningRate;
            model += temp;
        }
        model += v;
    }
};
