            void RandomGeometricGraph::ddpgRefresh() const
            {
                if (ddpgReady_ && ddpgTag_ == tag_ && ddpgValidSize_ == samples_.size() &&
                    ddpgInvalidSize_ == invalidSamples_.size() && ddpgCost_ == solutionCost_.value()) return;
                ddpgValid_.clear(); ddpgInvalid_.clear();
                samples_.list(ddpgValid_); invalidSamples_.list(ddpgInvalid_);
                const auto discard = [this](const std::shared_ptr<State> &s) {
                    return !s->ddpgRandom_ || canBePruned(s);
                };
                ddpgValid_.erase(std::remove_if(ddpgValid_.begin(), ddpgValid_.end(), discard), ddpgValid_.end());
                ddpgInvalid_.erase(std::remove_if(ddpgInvalid_.begin(), ddpgInvalid_.end(), discard), ddpgInvalid_.end());
                ddpgTag_ = tag_; ddpgValidSize_ = samples_.size(); ddpgInvalidSize_ = invalidSamples_.size();
                ddpgCost_ = solutionCost_.value(); ddpgReady_ = true;
            }

            std::vector<double> RandomGeometricGraph::paperObservation(const base::State *center) const
            {
                ddpgRefresh();
                const double total = ddpgValid_.size() + ddpgInvalid_.size();
                const double global = total ? ddpgInvalid_.size() / total : 0.0;
                const double q = std::max(2.0, double(ddpgValid_.size()));
                const double radius = ddpgEta_ * std::pow(2.0 * (1.0 + 1.0 / dimension_) *
                    ddpgFreeVolume_ / unitNBallMeasure_ * std::log(q) / q, 1.0 / dimension_);
                std::vector<const base::State *> centers;
                if (center) centers.push_back(center);
                else if (problem_->hasExactSolution()) {
                    const auto path = std::dynamic_pointer_cast<PathGeometric>(problem_->getSolutionPath());
                    if (path) for (auto *s : path->getStates()) centers.push_back(s);
                }
                if (centers.empty()) for (const auto &s : startStates_) centers.push_back(s->raw());
                double local = 0;
                for (const auto *c : centers) {
                    std::size_t v = 0, i = 0;
                    for (const auto &s : ddpgValid_) v += spaceInfo_->distance(c, s->raw()) <= radius;
                    for (const auto &s : ddpgInvalid_) i += spaceInfo_->distance(c, s->raw()) <= radius;
                    local += v+i ? double(i)/(v+i) : global;
                }
                const double measure = sampler_->getInformedMeasure(solutionCost_);
                if (!std::isfinite(measure) || measure < -1e-12 || measure > 1+1e-12)
                    throw std::runtime_error("Invalid informed measure");
                ddpgLastStats_ = {double(ddpgValid_.size()), double(ddpgInvalid_.size()), radius, double(tag_), double(samples_.size())};
                return {global, centers.empty() ? global : local/centers.size(), std::clamp(measure, 0.0, 1.0)};
            }
