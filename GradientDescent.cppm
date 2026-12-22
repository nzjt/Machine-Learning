export module GradientDescent;

import linalg;
import Model;
import Optimiser;
import std;

export struct GradientDescent : Optimiser {
    double learningRate;

    GradientDescent(double learningRate) : learningRate(learningRate) {}

    void step(Model &model, const std::function<Model::Parameters(const Model&)> &computeDerivatives) override {
        model += computeDerivatives(model) * -learningRate;
    }
};
