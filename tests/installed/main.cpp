#include <smooth/feedback/pid.hpp>

int main()
{
  const smooth::feedback::PIDParams params;
  return params.windup_limit > 0 ? 0 : 1;
}
