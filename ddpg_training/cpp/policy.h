#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace ddpg {
// Versioned, little-endian, continuous float32 B/psi tables. No legacy fallback.
class Policy {
public:
    explicit Policy(const std::string &path) {
        std::ifstream meta(path+".json");
        if (!meta) throw std::runtime_error("Missing DDPG tensor metadata");
        meta >> metadata_;
        const bool legacy = metadata_.at("kind") == "pa8_fuzzy_ddpg_table_v1" &&
            metadata_.at("version") == "pa8_fuzzy_ddpg_v3_5" &&
            metadata_.at("observation_version") == "pa8_observation_v1";
        const bool compatible = metadata_.at("kind") == "flit_fuzzy_ddpg_table_v1" &&
            metadata_.value("inference_contract", "") == "fuzzy_ddpg_v1" &&
            metadata_.at("observation_version") == "flit_observation_v1";
        const bool expanded = metadata_.at("kind") == "flit_fuzzy_ddpg_table_v2" &&
            metadata_.value("inference_contract", "") == "fuzzy_ddpg_v2" &&
            metadata_.at("observation_version") == "flit_observation_v1" &&
            metadata_.at("action_bounds") == nlohmann::json({{"B",{20,200}},{"K",{1,15}}});
        psiMinimum_ = expanded ? 1.0 : 3.0;
        if (!legacy && !compatible && !expanded)
            throw std::runtime_error("Unsupported DDPG model identity");
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error("Cannot open DDPG tensor: " + path);
        const auto size = in.tellg(); in.seekg(0);
        char magic[8]; in.read(magic, 8);
        if (!in || std::string(magic, 8) != "FLITDP01")
            throw std::runtime_error("Wrong DDPG table format");
        unsigned char bytes[4]; in.read(reinterpret_cast<char *>(bytes), 4);
        bins_ = bytes[0] | (unsigned(bytes[1]) << 8u) | (unsigned(bytes[2]) << 16u) | (unsigned(bytes[3]) << 24u);
        if (bins_ != 201u) throw std::runtime_error("DDPG tables require 201 bins");
        const std::size_t n = std::size_t(bins_) * bins_ * bins_;
        if (size != std::streamoff(12 + 8 * n)) throw std::runtime_error("Wrong DDPG table length");
        const std::uint32_t one = 1;
        if (*reinterpret_cast<const unsigned char *>(&one) != 1u)
            throw std::runtime_error("DDPG reader requires little endian host");
        for (unsigned h = 0; h < 2; ++h) {
            data_[h].resize(n);
            in.read(reinterpret_cast<char *>(data_[h].data()), 4 * n);
            const double lo = h ? psiMinimum_ : 20.0, hi = h ? 15.0 : 200.0;
            for (float x : data_[h])
                if (!std::isfinite(x) || x < lo - 1e-5 || x > hi + 1e-4)
                    throw std::runtime_error("Invalid DDPG table value");
        }
        if (!in) throw std::runtime_error("Truncated DDPG table");
    }
    double continuous(const std::string &kind, const std::vector<double> &obs) const {
        if (obs.size() != 3 || (kind != "B" && kind != "K"))
            throw std::runtime_error("Invalid DDPG lookup request");
        std::array<std::size_t, 3> ix; std::array<double, 3> f;
        for (unsigned j = 0; j < 3; ++j) {
            if (!std::isfinite(obs[j]) || obs[j] < -1e-12 || obs[j] > 1 + 1e-12)
                throw std::runtime_error("DDPG observation outside [0,1]");
            const double x = std::clamp(obs[j], 0.0, 1.0) * (bins_ - 1);
            ix[j] = std::min<std::size_t>(std::size_t(std::floor(x)), bins_ - 2);
            f[j] = x - ix[j];
        }
        const auto &table = data_[kind == "K"];
        double value = 0;
        for (unsigned a = 0; a < 2; ++a) for (unsigned b = 0; b < 2; ++b) for (unsigned c = 0; c < 2; ++c)
            value += (a ? f[0] : 1-f[0]) * (b ? f[1] : 1-f[1]) * (c ? f[2] : 1-f[2]) *
                table[((ix[0]+a)*bins_ + ix[1]+b)*bins_ + ix[2]+c];
        return std::clamp(value, kind == "K" ? psiMinimum_ : 20.0, kind == "K" ? 15.0 : 200.0);
    }
    double action(const std::string &kind, const std::vector<double> &obs) const {
        const double value = continuous(kind, obs);
        return kind == "B" ? std::floor(value + .5) : value;
    }
    const nlohmann::json &metadata() const { return metadata_; }
private:
    double psiMinimum_{3.0};
    nlohmann::json metadata_;
    std::uint32_t bins_{0};
    std::vector<float> data_[2];
};
}
