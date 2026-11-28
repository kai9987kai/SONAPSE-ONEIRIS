# Negative results

- Reactive control reached the goal in 96/96 episodes and the learned planner in 55/96. Every seed favored the reactive policy on both goal hits and cumulative reward. Three constant actions per imagined branch, inertia and model bias are possible explanations. The pilot does not distinguish them.
- The five-population architecture lost to a single GRU on mean position error in the matched-update short training run.
- The original pulse bank lost one stream at 16 carriers and 16 samples. Its highest cosine is zero on the half-sample grid. Learning a demixer cannot reconstruct that lost component.
- Longer rollouts accumulated substantial spatial error despite bounded numerical state. Numerical stability does not establish spatial consistency.
- Error-prioritized replay and synthetic replay did not consistently improve the secondary reservoir. All condition values and per-seed effects remain in the evidence registry.

