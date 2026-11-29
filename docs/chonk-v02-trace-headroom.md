# How much can earlier first tokens shorten the historical v0.2 rounds?

We will reconstruct all 256 finish times in each of eight high-thinking rounds on SFT v0.2 for the plain baseline, stale v0.1 drafter, quarter-set v0.2 drafter and full-set v0.2 drafter. Within each arm, remove a uniform fraction of each request’s measured time to first token (TTFT). Preserve its dispatch time, post-first-token generation duration and the client’s round-closing overhead. The outcome is the maximum finish time across the 256 requests and across the eight rounds. Track the identity of the limiting request as the fraction varies.

We expect the earlier last-finisher-only chart to overstate the saving as another request becomes limiting. This is an exploratory timing sensitivity on completed runs. It does not price cache conversion, verify that admission can reclaim the specified time, or establish the paper’s threshold against tuned compact replay with adaptive draft length.
