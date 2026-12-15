// Replays a command stream through the C++ SafetyFilter (used by the parity test).
// stdin, one tick per line:  t v w send(0/1) tag_range estop(0/1) reset(0/1)
// ("nan"/"inf" accepted for v, w, tag_range). stdout: v w per line.
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

#include "minicar_safety/safety_filter.hpp"

static double parse(const std::string & s) {return std::strtod(s.c_str(), nullptr);}

int main()
{
  minicar_safety::SafetyFilter f;
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream is(line);
    std::string t, v, w, send, rng, es, rs;
    if (!(is >> t >> v >> w >> send >> rng >> es >> rs)) {continue;}
    if (es == "1") {f.estop();}
    if (rs == "1") {f.reset_estop();}
    if (send == "1") {f.propose(parse(v), parse(w), parse(t));}
    auto out = f.update(parse(t), parse(rng));
    std::printf("%.17g %.17g\n", out.first, out.second);
  }
  return 0;
}
