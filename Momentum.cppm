export module Momentum;

import linalg;
import Model;
import Optimiser;
import std;

export struct Momentum : Optimiser {
    double learningRate, mu;
    Model::Parameters v;

    Momentum(double learningRate, double mu = 0.9) : learningRate(learningRate), mu(mu) {}
    
    void step(Model &model, const std::function<Model::Parameters(const Model&)> &computeDerivatives) override {
        if (v.empty()) {
            v = computeDerivatives(model) * -learningRate;
        } else {
            v *= mu;
            v += computeDerivatives(model) * -learningRate;
        }
        model += v;
    }
};
