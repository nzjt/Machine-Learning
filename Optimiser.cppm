export module Optimiser;

import Model;
import MyRandom;
import std;

export struct Optimiser {
    virtual void step(Model &model, const std::function<Model::Parameters(const Model&)> &computeDerivatives) = 0;

    void fit(const std::vector<std::vector<double>> &x, const std::vector<std::vector<double>> &y, int epochs, Model &model, MyRandom &rng, double sample) {
        int M = x.size();
        for (int t = epochs; t--;) {
            std::cerr << t << std::endl;
            std::vector<bool> doSample(M);
            int m = 0;
            for (int i = 0; i < M; ++i) {
                if (rng(0, 1) <= sample) {
                    doSample[i] = true;
                    ++m;
                }
            }
            step(model, [&] (const Model &model) { return model.computeDerivatives(m, x, y, doSample); });
        }
        std::cerr << model.loss(x, y) << std::endl;
    }

    virtual ~Optimiser() = default;
};
