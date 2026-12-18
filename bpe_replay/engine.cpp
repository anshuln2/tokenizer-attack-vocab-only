// Incremental counts over distinct pretoken strings. Python controls the replay order.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
namespace py = pybind11;
using Text = std::u32string;
using Pair = std::pair<Text,Text>;
using Counts = std::array<int,3>;
using Matrix = py::array_t<int, py::array::c_style | py::array::forcecast>;
using Key = uint64_t;

static Key key(int a, int b) { return (Key(a) << 32) | uint32_t(b); }
static int left(Key p) { return int(p >> 32); }
static int right(Key p) { return int(uint32_t(p)); }

struct Entry {
    Counts frequency{};
    std::vector<int> postings;
    bool observed = false;
};

struct State {
    std::vector<std::vector<int>> words;
    std::vector<Counts> weights;
    std::vector<Text> spelling;
    std::unordered_map<Text,int> ids;
    std::unordered_map<Key,Entry> pairs;
    std::vector<Key> active;
    const std::unordered_set<Text>* observed = nullptr;

    void initialize(const std::vector<std::vector<int>>& dictionary, const Matrix& columns) {
        auto weight = columns.unchecked<2>();
        if (size_t(weight.shape(0)) != dictionary.size() || weight.shape(1) != 3)
            throw std::invalid_argument("Expected one three-source weight per pretoken");
        for (size_t j=0; j<dictionary.size(); ++j) {
            Counts counts{weight(j,0),weight(j,1),weight(j,2)};
            if (dictionary[j].size() < 2 || counts == Counts{}) continue;
            int i = words.size();
            words.push_back(dictionary[j]);
            weights.push_back(counts);
            adjust(i, 1);
        }
    }

    void adjust(int i, int direction) {
        const auto& word = words[i];
        for (size_t j=1; j<word.size(); ++j) {
            Key p = key(word[j-1], word[j]);
            auto [it, created] = pairs.try_emplace(p);
            auto& entry = it->second;
            if (created) {
                active.push_back(p);
                if (observed) entry.observed = observed->count(spelling[left(p)] + spelling[right(p)]);
            }
            if (direction > 0 && (entry.postings.empty() || entry.postings.back() != i))
                entry.postings.push_back(i);
            for (int k=0; k<3; ++k) entry.frequency[k] += direction*weights[i][k];
        }
    }

    // Only words containing the chosen adjacency can change. Old postings can
    // repeat when nearby pairs move. Check current adjacency before updating.
    void merge(Key p) {
        int a = left(p), b = right(p), product = spelling.size();
        spelling.push_back(spelling[a] + spelling[b]);
        if (!ids.emplace(spelling.back(), product).second)
            throw std::runtime_error("Duplicate merge product");
        auto it = pairs.find(p);
        if (it == pairs.end()) return;
        auto affected = std::move(it->second.postings);
        for (int i : affected) {
            auto& word = words[i];
            size_t first = 0;
            while (first+1 < word.size() && (word[first]!=a || word[first+1]!=b)) ++first;
            if (first+1 >= word.size()) continue;
            adjust(i, -1);
            size_t write = first;
            for (size_t j=first; j<word.size();) {
                if (j+1 < word.size() && word[j]==a && word[j+1]==b) {
                    word[write++] = product;
                    j += 2;
                } else {
                    word[write++] = word[j++];
                }
            }
            word.resize(write);
            adjust(i, 1);
        }
    }

    Key best() const {
        int score=0;
        Key winner=0;
        for (Key p: active) {
            const auto& counts=pairs.at(p).frequency;
            int n=counts[0]+counts[1]+counts[2];
            if (!n) continue;
            if (n>score || (n==score &&
                std::tie(spelling[left(p)],spelling[right(p)]) <
                std::tie(spelling[left(winner)],spelling[right(winner)]))) {
                score=n;
                winner=p;
            }
        }
        if (score==0) throw std::runtime_error("Exhausted all byte pairs");
        return winner;
    }
};

class Engine {
    State base;
    std::vector<std::vector<int>> dictionary;
public:
    Engine(const std::vector<Text>& alphabet,const std::vector<Text>& words) {
        base.spelling=alphabet;
        for (size_t i=0;i<alphabet.size();++i) base.ids[alphabet[i]]=i;
        for (const auto& word:words) {
            std::vector<int> encoded;
            for (auto symbol:word) encoded.push_back(base.ids.at(Text(1,symbol)));
            dictionary.push_back(std::move(encoded));
        }
    }

    std::vector<Pair> train(const Matrix& weights, int budget) const {
        State s=base;
        s.initialize(dictionary, weights);
        std::vector<Pair> order;
        for (int r=0;r<budget;++r) {
            auto p=s.best();
            order.emplace_back(s.spelling[left(p)], s.spelling[right(p)]);
            s.merge(p);
        }
        return order;
    }

    py::tuple compare(const Matrix& weights,const std::vector<Pair>& order,
                      const std::unordered_set<Text>& observed,bool reverse) const {
        State s=base;
        s.observed=&observed;
        s.initialize(dictionary,weights);
        std::vector<std::array<int,5>> rows;
        std::unordered_map<Key,int> rival_id;
        std::vector<int> absent;
        int total=0, flipped=0;
        for (size_t r=0; r<order.size(); ++r) {
            const auto& [a,b]=order[r];
            Key win=key(s.ids.at(a),s.ids.at(b));
            Counts chosen{};
            if (s.pairs.count(win)) chosen=s.pairs.at(win).frequency;
            if (chosen==Counts{}) absent.push_back(r+1);
            bool invert=reverse && !observed.count(a+b);
            for (Key p:s.active) {
                if (p==win) continue;
                const auto& entry=s.pairs.at(p);
                if (entry.frequency==Counts{}) continue;
                ++total;
                int sign=(invert && entry.observed) ? -1 : 1;
                flipped += sign<0;
                Counts delta;
                for (int k=0; k<3; ++k) delta[k]=sign*(entry.frequency[k]-chosen[k]);
                // Equal panel sizes make this dominance check exact on the simplex.
                if (std::max({delta[0],delta[1],delta[2]}) <= 0) continue;
                int id=rival_id.emplace(p,rival_id.size()).first->second;
                rows.push_back({int(r),id,delta[0],delta[1],delta[2]});
            }
            s.merge(win);
        }
        Matrix out({int(rows.size()),5});
        if (!rows.empty()) std::memcpy(out.mutable_data(),rows.data(),rows.size()*sizeof(rows.front()));
        return py::make_tuple(out,total,flipped,absent);
    }
};

PYBIND11_MODULE(_engine,m) {
    py::class_<Engine>(m,"Engine")
        .def(py::init<const std::vector<Text>&,const std::vector<Text>&>())
        .def("train",&Engine::train)
        .def("compare",&Engine::compare);
}
