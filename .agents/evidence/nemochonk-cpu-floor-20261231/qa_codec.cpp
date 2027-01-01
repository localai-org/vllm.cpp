// qa_codec — SCRATCH measurement tool, NOT part of the repository.
// Purpose: drive vllm.cpp's Tekken-v15 tokenizer for the nemochonk CPU-floor
// measurement (tokenizer-divergence evidence + decoding vllm-bench output ids).
//   qa_codec encode <tekken.json> <corpus.txt>   # per line: space-separated ids
//   qa_codec decode <tekken.json>                # ids on stdin, prints text
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "vllm/tokenizer/tokenizer.h"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: qa_codec encode|decode <tekken.json> [corpus.txt]\n";
    return 2;
  }
  const std::string mode = argv[1];
  auto tok = vllm::tok::Tokenizer::FromTekkenJson(argv[2]);
  if (mode == "encode") {
    std::ifstream in(argv[3]);
    if (!in) { std::cerr << "cannot open " << argv[3] << "\n"; return 2; }
    std::string line;
    while (std::getline(in, line)) {
      if (!line.empty() && line[0] == '#') continue;
      const auto ids = tok.Encode(line);
      for (size_t i = 0; i < ids.size(); ++i)
        std::cout << (i ? " " : "") << ids[i];
      std::cout << "\n";
    }
  } else if (mode == "decode") {
    std::vector<int32_t> ids;
    int32_t v;
    while (std::cin >> v) ids.push_back(v);
    std::cout << tok.Decode(ids) << "\n";
  } else {
    std::cerr << "unknown mode " << mode << "\n";
    return 2;
  }
  return 0;
}
